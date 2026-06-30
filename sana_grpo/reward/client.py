"""P1 reward 客户端 —— 忠实复用 World-R1 的 reward,支持两种接线(分数完全一致):

  in-process(默认,推荐单卡):直接 import World-R1 的后端 manager 在本进程算,无 server/无端口。
  http(开关):连 World-R1 的 reward server(多卡/分离部署时用)。

两者用的都是同一套 DA3-GIANT + Qwen3-VL scorer + HPSv2.1 + 同一份打分代码,不改 reward 逻辑。
唯一适配:把 Sana 的 (F,4,4) c2w 转成 reward server 期望的 {frameN: 矩阵字符串}。
"""
import io
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "World-R1"), str(_ROOT / "Sana"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

def _format_matrix(mat: np.ndarray) -> str:
    """与 World-R1 camera_trajectory_utils.format_matrix 逐字符一致(按列写)。
    内联以避免 import 那个模块(它顶部 `import rp`,是噪声包裹用的、我们不需要)。
    reward server 的 _parse_camera_matrix 按 '] [' 切分再转置还原 → 必须按列。"""
    cols = []
    for i in range(4):
        c = mat[:, i]
        cols.append(f"[{c[0]:.6g} {c[1]:.6g} {c[2]:.6g} {c[3]:.6g}]")
    return " ".join(cols) + " "


def c2w_to_world_r1_traj(c2w: np.ndarray) -> dict:
    """(F,4,4) c2w -> {frameN: 矩阵字符串}(编码与 World-R1 一致)。"""
    c2w = np.asarray(c2w, dtype=float)
    return {f"frame{i}": _format_matrix(c2w[i]) for i in range(c2w.shape[0])}


def _jpeg(frame: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# in-process(默认):直接调 World-R1 后端 manager,无 server
# ----------------------------------------------------------------------------
class InProcessReward:
    """进程内 reward:与 serve_reward_3d.py / serve_general_reward.py 调同样的 manager。"""

    def __init__(self, scorer_type: str = "qwen", use_lpips: bool = True, use_general: bool = True):
        import multiprocessing as mp
        try:
            mp.set_start_method("spawn")     # CUDA 多进程必须 spawn(与 serve_reward_3d 一致)
        except RuntimeError:
            pass                              # 已设过
        from reward_server.reward_3d import MultiGPUReward3DManager
        print("[reward] 启动 3D reward worker(DA3-GIANT + Qwen scorer)... 首次较慢")
        self.m3d = MultiGPUReward3DManager(scorer_type=scorer_type, use_lpips=use_lpips)
        self.m3d.initialize()                # ★ 关键:启动 worker 进程(之前漏了)
        self.gm = None
        if use_general:
            from reward_server.general_reward import MultiGPUGeneralRewardManager
            print("[reward] 启动 general reward worker(HPSv2.1)...")
            self.gm = MultiGPUGeneralRewardManager()
            self.gm.initialize()

    def score(self, frames: np.ndarray, prompt: str, c2w: np.ndarray, is_dynamic: bool = False) -> dict:
        """frames:(F,H,W,3) uint8;c2w:(>=F,4,4)。返回与 HTTP 版同结构的 results。"""
        F = frames.shape[0]
        video_jpegs = [_jpeg(frames[i]) for i in range(F)]
        traj = c2w_to_world_r1_traj(np.asarray(c2w)[:F])

        out3d = self.m3d.compute_batch_scores([video_jpegs], [prompt], camera_trajectories=[traj])
        det = (getattr(self.m3d, "last_results", {}) or {}).get("per_video_results") or [{}]
        d0 = det[0] if det else {}
        res = {
            "reward_3d": float(out3d[0]),
            "score_meta_view": _f(d0.get("meta_score")),
            "score_reconstruction": _f(d0.get("gs_score")),
            "score_trajectory_alignment": _f(d0.get("camera_motion_score")),
        }
        if self.gm is not None:
            mid = video_jpegs[F // 2]                      # 取中间帧打 R_gen(与 World-R1 单帧一致)
            outg = self.gm.compute_batch_scores([mid], [prompt])
            res["reward_general"] = float(outg[0])
        # World-R1 组合:加权求和(权重 1.0/1.0)
        res["reward_total"] = res["reward_3d"] + res.get("reward_general", 0.0)
        return res

    def shutdown(self):
        """关掉 spawn 出来的 reward worker,避免进程退出时挂住。"""
        for m in (getattr(self, "m3d", None), getattr(self, "gm", None)):
            try:
                if m is not None and hasattr(m, "shutdown"):
                    m.shutdown()
            except Exception:
                pass


def _f(x):
    return float(x) if x is not None else None


# ----------------------------------------------------------------------------
# http(开关):连 World-R1 reward server(多卡分离部署时用)
# ----------------------------------------------------------------------------
def build_http_reward_fn(weights: dict | None = None, device: str = "cuda"):
    from flow_grpo.rewards import multi_score
    return multi_score(device, weights or {"reward_3d": 1.0, "reward_general": 1.0})


def score_video_http(reward_fn, frames, prompt, c2w, is_dynamic=False):
    import torch
    F = frames.shape[0]
    vid = (torch.from_numpy(np.ascontiguousarray(frames)).float().div(255.0)
           .permute(0, 3, 1, 2).unsqueeze(0))
    meta = [{"camera_trajectory": c2w_to_world_r1_traj(np.asarray(c2w)[:F]), "is_dynamic": bool(is_dynamic)}]
    results, _ = reward_fn(vid, [prompt], meta)
    return results


class HttpReward:
    """与 InProcessReward 同接口(.score / .shutdown),但 reward 在【独立 server 进程】算,
    训练进程内不 spawn worker → 避开「父进程已初始化 CUDA 后再 spawn」的死锁。
    需先起 World-R1 的 reward server(localhost),env 设 REWARD_3D_SERVER_URL 等。"""

    def __init__(self, weights: dict | None = None, use_general: bool = True):
        if weights is None:
            weights = {"reward_3d": 1.0, "reward_general": 1.0} if use_general else {"reward_3d": 1.0}
        self.fn = build_http_reward_fn(weights)

    def score(self, frames, prompt, c2w, is_dynamic: bool = False) -> dict:
        res = score_video_http(self.fn, frames, prompt, c2w, is_dynamic)

        def g(k):
            v = res.get(k)
            if isinstance(v, list):
                return float(v[0]) if v else None
            return float(v) if v is not None else None
        out = {k: g(k) for k in ("reward_3d", "score_meta_view", "score_reconstruction",
                                 "score_trajectory_alignment", "reward_general", "reward_total")}
        if out.get("reward_total") is None:   # 兜底
            out["reward_total"] = (out.get("reward_3d") or 0.0) + (out.get("reward_general") or 0.0)
        return out

    def shutdown(self):
        pass

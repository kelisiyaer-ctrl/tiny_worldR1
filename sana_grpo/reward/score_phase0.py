"""P1 baseline:给 Phase 0 视频打 World-R1 3D 分,建立基线(填报告 §7.2 那张表)。

默认 in-process(无 server / 无端口,适合单卡单容器顺序跑)。

用法(单条,服务器 sana env):
  export ROOT=/data3/home/jxie/experiment/sana_WorldR1
  export HF_HOME=$ROOT/hf_cache HUGGINGFACE_HUB_CACHE=$ROOT/hf_cache/hub
  CUDA_VISIBLE_DEVICES=1 python sana_grpo/reward/score_phase0.py \
      --video $ROOT/phase0_camtest/000002_panR_generated.mp4 \
      --prompt $ROOT/phase0/000002/prompt.txt --action "d-48"

注:phase0 那些 mp4 烤了 WASD 叠加层,会轻微影响分;要干净基线用 --no_action_overlay 重生成后再打。
   首次会在本进程加载 DA3-GIANT + Qwen + HPS(几分钟),HF_HOME 要指向已下权重的缓存。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "Sana"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inference_video_scripts.wm.inference_sana_wm import action_string_to_c2w  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="待打分 mp4")
    ap.add_argument("--prompt", required=True, help="场景文本 txt(phase0/<id>/prompt.txt)")
    ap.add_argument("--action", required=True, help="生成时用的相机 action(如 d-48 / none-160)")
    ap.add_argument("--is_dynamic", action="store_true")
    ap.add_argument("--reward-mode", choices=["inproc", "http"], default="inproc")
    ap.add_argument("--no-general", action="store_true", help="只算 R_3D(省显存,先验证 3D 链路)")
    args = ap.parse_args()

    import imageio.v3 as iio
    frames = np.asarray(iio.imread(args.video))
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise SystemExit(f"视频帧形状异常: {frames.shape}")
    prompt = Path(args.prompt).read_text(encoding="utf-8").strip()
    c2w = action_string_to_c2w(args.action)
    print(f"[in] frames={frames.shape}  c2w={c2w.shape}  action='{args.action}'  mode={args.reward_mode}")
    print(f"[in] prompt: {prompt[:70]}...")

    if args.reward_mode == "inproc":
        from sana_grpo.reward.client import InProcessReward
        rw = InProcessReward(use_general=not args.no_general)
        try:
            res = rw.score(frames, prompt, c2w, is_dynamic=args.is_dynamic)
        finally:
            rw.shutdown()                     # 干净关 worker,避免退出卡住
    else:
        from sana_grpo.reward.client import build_http_reward_fn, score_video_http
        fn = build_http_reward_fn()
        res = score_video_http(fn, frames, prompt, c2w, is_dynamic=args.is_dynamic)

    def g(k):
        v = res.get(k)
        return (v[0] if isinstance(v, list) else v) if v is not None else None
    print("\n==== Phase 0 reward 基线(单条)====")
    print(f"  S_meta  (meta_view)      = {g('score_meta_view')}")
    print(f"  S_recon (reconstruction) = {g('score_reconstruction')}")
    print(f"  S_traj  (traj_align)     = {g('score_trajectory_alignment')}")
    print(f"  R_3D                     = {g('reward_3d')}")
    print(f"  R_gen   (HPSv2.1)        = {g('reward_general')}")
    print(f"  R_total                  = {g('reward_total')}")


if __name__ == "__main__":
    main()

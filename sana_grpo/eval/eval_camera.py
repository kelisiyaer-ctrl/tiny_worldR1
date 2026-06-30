#!/usr/bin/env python3
"""World-R1 标准评估:相机控制(RotErr/TransErr/CamMC)+ 重建自一致(PSNR/SSIM/LPIPS)。

复用 World-R1 reward backend 的 DA3 位姿估计 + gsplat 重建(= 忠实 World-R1 位姿管线),
通过 monkeypatch 取出 pred_pose_rel / target_pose_rel,再算论文那套相机指标。

注意:
 - recon 的 PSNR/SSIM/LPIPS 是"重建-重渲染 vs 生成帧"的【自一致性】(本任务没有 GT 目标视频)。
 - 需要一张空 GPU(DA3 ~25G + Sana ~19G);建议训练结束后在 GPU1 上跑;不要和正在跑的 reward server 抢。

用法(对每个 checkpoint 各跑一次,对照 base):
  cd $ROOT && source env_reward.sh
  W=$ROOT/SANA-WM_bidirectional
  CUDA_VISIBLE_DEVICES=1 python sana_grpo/eval/eval_camera.py \
    --config $W/config.yaml --model_path $W/dit/sana_wm_1600m_720p.safetensors \
    --manifest $ROOT/dataset_grpo/manifest_heldout.jsonl --data_root $ROOT/dataset_grpo \
    --limit 10 --tag base
  # 加 --lora $ROOT/logs/lora_grpo_v1/step_000500 --tag step500 比较
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch

_here = Path(__file__).resolve()
# 自动找 repo root(含 Sana/ 和 World-R1/)——脚本放仓库根或 sana_grpo/eval/ 都能跑
_ROOT = next((p for p in (_here.parent, *_here.parents)
              if (p / "Sana").exists() and (p / "World-R1").exists()), _here.parents[2])
for _p in (str(_ROOT / "Sana"), str(_ROOT / "World-R1"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------- 指标 ----------------
def _rot_trans_cammc(pred_rel, target_rel):
    """pred_rel/target_rel: (N,4,4) 相对 cam2world(已 Umeyama 对齐)。跳过 frame0(=单位阵)。"""
    n = min(len(pred_rel), len(target_rel))
    rot, trans, cammc = [], [], []
    for i in range(1, n):
        Rp, Rg = pred_rel[i][:3, :3], target_rel[i][:3, :3]
        tp, tg = pred_rel[i][:3, 3], target_rel[i][:3, 3]
        c = (np.trace(Rp.T @ Rg) - 1.0) / 2.0
        rot.append(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
        trans.append(float(np.linalg.norm(tp - tg)))
        cammc.append(float(np.linalg.norm(pred_rel[i][:3, :4] - target_rel[i][:3, :4])))
    if not rot:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(rot)), float(np.mean(trans)), float(np.mean(cammc))


def _recon_metrics(gs_video, gen_frames, lpips_fn=None):
    """gs_video: (T,3,h,w) torch [0,1];gen_frames: (T,H,W,3) uint8。返回 (psnr, ssim, lpips|nan)。"""
    import torch.nn.functional as F
    try:
        from skimage.metrics import structural_similarity as ssim
    except Exception:
        ssim = None
    gs = gs_video.detach().cpu().float()
    if gs.dim() == 4 and gs.shape[1] != 3 and gs.shape[-1] == 3:  # (T,h,w,3) 容错
        gs = gs.permute(0, 3, 1, 2)
    T = min(gs.shape[0], gen_frames.shape[0])
    h, w = gs.shape[2], gs.shape[3]
    gen = torch.from_numpy(gen_frames[:T]).float().permute(0, 3, 1, 2) / 255.0
    gen = F.interpolate(gen, size=(h, w), mode="bilinear", align_corners=False)
    gs = gs[:T].clamp(0, 1)
    mse = ((gs - gen) ** 2).mean().item()
    psnr = float(-10.0 * np.log10(mse + 1e-10))
    ssim_v = float("nan")
    if ssim is not None:
        vals = []
        for t in range(T):
            a = gs[t].permute(1, 2, 0).numpy(); b = gen[t].permute(1, 2, 0).numpy()
            try:
                v = ssim(a, b, channel_axis=2, data_range=1.0)
            except TypeError:
                v = ssim(a, b, multichannel=True, data_range=1.0)
            except Exception:
                v = float("nan")
            if np.isfinite(v):
                vals.append(float(v))
        ssim_v = float(np.mean(vals)) if vals else float("nan")
    lp = float("nan")
    if lpips_fn is not None:
        _dev = next(lpips_fn.parameters()).device
        with torch.no_grad():
            d = lpips_fn((gs * 2 - 1).to(_dev), (gen * 2 - 1).to(_dev))
        lp = float(d.mean().item())
    return psnr, ssim_v, lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--intrinsics", default=None)
    ap.add_argument("--num_frames", type=int, default=49)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--cfg_scale", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import inference_video_scripts.wm.inference_sana_wm as M
    from sana.tools import resolve_hf_path
    from diffusion.utils.logger import get_root_logger
    import pyrallis
    from sana_grpo.reward.client import c2w_to_world_r1_traj
    from reward_server.reward_3d_backend import Reward3DBackend

    logger = get_root_logger()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- Sana pipeline ----
    config = pyrallis.parse(config_class=M.InferenceConfig,
                            config_path=resolve_hf_path(args.config), args=[])
    pipeline = M.SanaWMPipeline(config=config, model_path=resolve_hf_path(args.model_path),
                                device=device, refiner=None, offload_vae=False,
                                offload_refiner=False, logger=logger)
    if args.lora:
        from peft import PeftModel
        pipeline.model = PeftModel.from_pretrained(pipeline.model, args.lora).eval()
        logger.info(f"[eval-cam] LoRA: {args.lora}")
    else:
        logger.info("[eval-cam] base (no LoRA)")

    # ---- DA3 backend + monkeypatch 取 rel 位姿 ----
    backend = Reward3DBackend(device=str(device))
    _orig = backend._compute_camera_motion_score
    def _patched(prediction, camera_trajectory=None):
        score, pred_rel, target_rel = _orig(prediction, camera_trajectory)
        backend._last_pred_rel = pred_rel
        backend._last_target_rel = target_rel
        return score, pred_rel, target_rel
    backend._compute_camera_motion_score = _patched

    # ---- LPIPS(可选)----
    lpips_fn = None
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    except Exception as e:
        logger.info(f"[eval-cam] LPIPS 不可用(跳过): {e}")

    data_root = Path(args.data_root)
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    if args.limit > 0:
        rows = rows[:args.limit]

    agg = defaultdict(list)
    for i, r in enumerate(rows):
        img_path = data_root / r["image"]
        if not img_path.exists():
            logger.info(f"[skip] 缺图 {img_path}"); continue
        scene = r.get("scene_text", "")
        action = r.get("action_161") or "none-160"
        img = Image.open(img_path).convert("RGB")
        c2w_full = M.action_string_to_c2w(action)
        nf = M._snap_num_frames(min(args.num_frames, c2w_full.shape[0]), stride=8, upper_bound=c2w_full.shape[0])
        c2w = c2w_full[:nf]
        cropped, src_size, resized_size, crop_offset = M.resize_and_center_crop(img)
        if not args.intrinsics:
            W0, H0 = src_size[0], src_size[1]
            f = W0 / (2 * np.tan(np.radians(30)))
            _tmp = Path("/tmp/_evalcam_intr.npy")
            np.save(_tmp, np.array([f, f, W0 / 2, H0 / 2], dtype=np.float32))
            args.intrinsics = str(_tmp)
        intr_src = M.load_intrinsics(Path(args.intrinsics), nf)
        intr = M.transform_intrinsics_for_crop(intr_src, src_size, resized_size, crop_offset)

        params = M.GenerationParams(num_frames=nf, step=args.step, cfg_scale=args.cfg_scale,
                                    seed=args.seed, sampling_algo="flow_euler_ltx")
        with torch.no_grad():
            out = pipeline.generate(cropped, scene, c2w, intr, params)
        video = np.asarray(out["video"])                      # (T,H,W,3) uint8
        video_tensor = torch.from_numpy(video).float().permute(0, 3, 1, 2) / 255.0  # (T,3,H,W)

        traj = c2w_to_world_r1_traj(np.asarray(c2w))
        backend._last_pred_rel = backend._last_target_rel = None
        try:
            with torch.no_grad():
                gs_video, _meta, cam_score, _img = backend(video_tensor.to(device), camera_trajectory=traj)
        except Exception as e:
            logger.info(f"[{args.tag} {i+1}] backend 失败,跳过: {type(e).__name__}: {e}")
            continue

        pred_rel, target_rel = backend._last_pred_rel, backend._last_target_rel
        if pred_rel is None or target_rel is None:
            logger.info(f"[{args.tag} {i+1}] 没取到 rel 位姿,跳过")
            continue
        rot, trans, cammc = _rot_trans_cammc(np.asarray(pred_rel), np.asarray(target_rel))
        psnr, ssim_v, lp = _recon_metrics(gs_video, video, lpips_fn)
        for k, v in (("RotErr", rot), ("TransErr", trans), ("CamMC", cammc),
                     ("PSNR", psnr), ("SSIM", ssim_v), ("LPIPS", lp), ("cam_score", float(cam_score))):
            if v == v:  # not nan
                agg[k].append(v)
        logger.info(f"[{args.tag} {i+1}/{len(rows)}] {r.get('id')} "
                    f"RotErr={rot:.2f}° TransErr={trans:.3f} CamMC={cammc:.3f} "
                    f"PSNR={psnr:.2f} SSIM={ssim_v:.3f}")

    print(f"\n==== World-R1 标准评估 [{args.tag}] n={len(agg.get('RotErr', []))} ====")
    for k in ("RotErr", "TransErr", "CamMC", "PSNR", "SSIM", "LPIPS", "cam_score"):
        if agg.get(k):
            v = np.array(agg[k])
            arrow = "↓越小越好" if k in ("RotErr", "TransErr", "CamMC", "LPIPS") else "↑越大越好"
            print(f"  {k:10s} mean={v.mean():.4f}  std={v.std():.4f}   ({arrow})")


if __name__ == "__main__":
    main()

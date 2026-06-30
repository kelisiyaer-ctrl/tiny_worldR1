#!/usr/bin/env python3
"""评估:base vs 训练后(LoRA)在 held-out 集上的 3D reward 指标对比。
跑两次对比:base(不加 --lora)与 trained(--lora <ckpt 目录>)。
前置:reward server 已起(REWARD_3D_SERVER_URL),env_reward.sh 已 source。
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT / "Sana"), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--lora", default=None, help="LoRA adapter 目录;不给=评估 base")
    ap.add_argument("--intrinsics", default=None)
    ap.add_argument("--num_frames", type=int, default=49)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--cfg_scale", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--no-general", dest="use_general", action="store_false")
    ap.add_argument("--use-general", dest="use_general", action="store_true")
    ap.set_defaults(use_general=False)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import inference_video_scripts.wm.inference_sana_wm as M
    from sana.tools import resolve_hf_path
    from diffusion.utils.logger import get_root_logger
    import pyrallis
    from sana_grpo.reward.client import HttpReward

    logger = get_root_logger()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    config = pyrallis.parse(config_class=M.InferenceConfig,
                            config_path=resolve_hf_path(args.config), args=[])
    pipeline = M.SanaWMPipeline(config=config, model_path=resolve_hf_path(args.model_path),
                                device=device, refiner=None, offload_vae=False,
                                offload_refiner=False, logger=logger)
    if args.lora:
        from peft import PeftModel
        pipeline.model = PeftModel.from_pretrained(pipeline.model, args.lora).eval()
        logger.info(f"[eval] loaded LoRA: {args.lora}")
    else:
        logger.info("[eval] base (no LoRA)")

    reward = HttpReward(use_general=args.use_general)
    data_root = Path(args.data_root)
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    if args.limit > 0:
        rows = rows[:args.limit]

    agg = defaultdict(list)
    try:
        for i, r in enumerate(rows):
            img_path = data_root / r["image"]
            if not img_path.exists():
                logger.info(f"[skip] missing {img_path}"); continue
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
                _tmp = Path("/tmp/_eval_intr.npy")
                np.save(_tmp, np.array([f, f, W0 / 2, H0 / 2], dtype=np.float32))
                args.intrinsics = str(_tmp)
            intr_src = M.load_intrinsics(Path(args.intrinsics), nf)
            intr = M.transform_intrinsics_for_crop(intr_src, src_size, resized_size, crop_offset)
            params = M.GenerationParams(num_frames=nf, step=args.step, cfg_scale=args.cfg_scale,
                                        seed=args.seed, sampling_algo="flow_euler_ltx")
            with torch.no_grad():
                out = pipeline.generate(cropped, scene, c2w, intr, params)
            video = np.asarray(out["video"])
            res = reward.score(video, scene, c2w, is_dynamic=bool(r.get("is_dynamic", False)))
            for k in ("score_meta_view", "score_reconstruction", "score_trajectory_alignment",
                      "reward_3d", "reward_general", "reward_total"):
                if res.get(k) is not None:
                    agg[k].append(float(res[k]))
            logger.info(f"[{args.tag} {i+1}/{len(rows)}] {r.get('id')} "
                        f"R3D={res.get('reward_3d')} meta={res.get('score_meta_view')} "
                        f"recon={res.get('score_reconstruction')} traj={res.get('score_trajectory_alignment')}")
    finally:
        reward.shutdown()

    print(f"\n==== eval summary [{args.tag}] n={len(agg.get('reward_3d', []))} ====")
    for k in ("score_meta_view", "score_reconstruction", "score_trajectory_alignment",
              "reward_3d", "reward_general", "reward_total"):
        if agg.get(k):
            v = np.array(agg[k])
            print(f"  {k:28s} mean={v.mean():.4f}  std={v.std():.4f}")


if __name__ == "__main__":
    main()

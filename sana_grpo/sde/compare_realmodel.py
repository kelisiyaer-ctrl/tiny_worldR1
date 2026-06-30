"""P2b-full:把 sde_step 接进**真实 Sana 模型**的采样,做一次 rollout 并验证
「训练/推理 log-prob 一致(ratio≈1)」。

流程:
  1. 仿照 inference_sana_wm.main() 最小搭建 SanaWMPipeline(--no_refiner,本地权重)。
  2. monkeypatch:让 generate 内部用 LTXFlowEulerGRPO(只在 sampled_index 注入 SDE)。
  3. 跑一次 generate(短:num_frames 默认 49 省时),取 sampler.records[0]。
  4. recompute_logprob 重算同一步的 log-prob;算 ratio = exp(logp_new - logp_old)。
  5. 验收:|ratio-1| < 1e-2 且 logp 有限 且 视频成功解码 → PASS。

⚠️ 需要 GPU + 本地权重,本机不能跑。服务器运行命令见文件末尾 / 任务说明。

依赖路径:本脚本假定从 Sana/ 目录运行(import inference_video_scripts.wm... 能解析),
且 sana_grpo 仓库根在 Sana 的上一级(用 --grpo_root 覆盖)。
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _add_grpo_to_path(grpo_root: str | None):
    """把 sana_grpo 的父目录(仓库根)加进 sys.path,以便 `import sana_grpo...`。"""
    if grpo_root:
        root = Path(grpo_root).resolve()
    else:
        # 默认:本文件位于 <repo>/sana_grpo/sde/compare_realmodel.py → repo = parent.parent.parent
        root = Path(__file__).resolve().parent.parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # 同时把 Sana/ 加进 path,使 `import inference_video_scripts...` / `diffusion...` 不依赖 cwd
    sana_dir = root / "Sana"
    if sana_dir.is_dir() and str(sana_dir) not in sys.path:
        sys.path.insert(0, str(sana_dir))
    return root


def main():
    ap = argparse.ArgumentParser(description="P2b-full: 真实 Sana 模型 rollout + logprob 一致性")
    # 复用 run_phase0_infer.sh 的本地权重布局
    ap.add_argument("--config", required=True, help="$W/config.yaml")
    ap.add_argument("--model_path", required=True, help="$W/dit/sana_wm_1600m_720p.safetensors")
    ap.add_argument("--image", required=True, help="phase0/000002/image.png")
    ap.add_argument("--prompt", required=True, help="phase0/000002/prompt.txt")
    ap.add_argument("--intrinsics", required=True, help="phase0_intrinsics.npy (fx,fy,cx,cy)")
    ap.add_argument("--action", default="none-48", help="相机动作 DSL(短一点省时)")
    ap.add_argument("--num_frames", type=int, default=49, help="49 或 81(8k+1);越小越快")
    ap.add_argument("--step", type=int, default=20, help="DiT 采样步数(测试用小一点)")
    ap.add_argument("--cfg_scale", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sampled_index", type=int, default=5, help="在哪一步注入 SDE")
    ap.add_argument("--grpo_root", default=None, help="sana_grpo 仓库根(默认自动推断)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    _add_grpo_to_path(args.grpo_root)

    # ---- import inference 模块 + 我们的子类 ----
    import inference_video_scripts.wm.inference_sana_wm as M
    from sana_grpo.pipeline.rollout_logprob import LTXFlowEulerGRPO

    from diffusion.utils.logger import get_root_logger
    from sana.tools import resolve_hf_path
    import pyrallis

    logger = get_root_logger()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ---- monkeypatch:让 _dispatch_solver 里的 LTXFlowEuler 名解析到我们的子类 ----
    # _dispatch_solver 用模块全局名 `LTXFlowEuler`,运行时解析 → 改 M.LTXFlowEuler 即可。
    LTXFlowEulerGRPO.sampled_index = args.sampled_index
    LTXFlowEulerGRPO.last_instance = None
    M.LTXFlowEuler = LTXFlowEulerGRPO
    logger.info(f"[grpo] patched M.LTXFlowEuler -> LTXFlowEulerGRPO, sampled_index={args.sampled_index}")

    # ---- 准备输入(仿 main():相机/内参/裁剪)----
    image = Image.open(args.image).convert("RGB")
    prompt = Path(args.prompt).read_text(encoding="utf-8", errors="replace").strip()
    if not prompt:
        raise SystemExit(f"Prompt file is empty: {args.prompt}")

    c2w_full = M.action_string_to_c2w(args.action)
    num_frames = min(args.num_frames, c2w_full.shape[0])
    num_frames = M._snap_num_frames(num_frames, stride=8, upper_bound=c2w_full.shape[0])
    c2w = c2w_full[:num_frames]
    logger.info(f"[grpo] num_frames(snapped)={num_frames}, trajectory={c2w_full.shape[0]}")

    cropped, src_size, resized_size, crop_offset = M.resize_and_center_crop(image)
    intr_src = M.load_intrinsics(Path(args.intrinsics), num_frames)
    intrinsics_vec4 = M.transform_intrinsics_for_crop(intr_src, src_size, resized_size, crop_offset)

    # ---- 搭 pipeline(--no_refiner)----
    config = pyrallis.parse(
        config_class=M.InferenceConfig, config_path=resolve_hf_path(args.config), args=[]
    )
    pipeline = M.SanaWMPipeline(
        config=config,
        model_path=resolve_hf_path(args.model_path),
        device=device,
        refiner=None,            # --no_refiner
        offload_vae=False,
        offload_refiner=False,
        logger=logger,
    )

    params = M.GenerationParams(
        num_frames=num_frames,
        step=args.step,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
        sampling_algo="flow_euler_ltx",   # 必须走 LTXFlowEuler 路径(被我们 patch)
    )

    # ---- 跑一次 rollout ----
    logger.info("[grpo] running generate() (rollout)...")
    out = pipeline.generate(cropped, prompt, c2w, intrinsics_vec4, params)
    video = out["video"]
    video_ok = video is not None and getattr(video, "size", 0) > 0
    logger.info(f"[grpo] generate done. video shape={getattr(video, 'shape', None)} decoded_ok={video_ok}")

    # ---- 取记录 ----
    sampler = LTXFlowEulerGRPO.last_instance
    if sampler is None or not sampler.records:
        raise SystemExit(
            "❌ 没拿到 sampler.records。可能 sampling_algo 没走 LTXFlowEuler 路径,"
            "或 monkeypatch 没生效(检查 _dispatch_solver 是否用全局名 LTXFlowEuler)。"
        )
    rec = sampler.records[0]
    logp_old = float(rec.logp)
    logger.info(f"[grpo] got record: step_index={rec.step_index} t={float(rec.t):.2f} std={float(rec.std):.4f}")

    # ---- 重算 log-prob(同模型前向,评分 rec.lat_after)----
    logger.info("[grpo] recompute_logprob (train-side)...")
    with torch.no_grad():
        logp_new = float(sampler.recompute_logprob(rec))

    ratio = math.exp(logp_new - logp_old)
    finite = math.isfinite(logp_old) and math.isfinite(logp_new)

    print("\n================ P2b-full 结果 ================")
    print(f"  sampled_index = {rec.step_index}   t = {float(rec.t):.2f}")
    print(f"  logp_old (rollout)   = {logp_old:.6f}")
    print(f"  logp_new (recompute) = {logp_new:.6f}")
    print(f"  ratio = exp(new-old) = {ratio:.6f}   |ratio-1| = {abs(ratio - 1):.3e}")
    print(f"  logp finite = {finite}   video decoded = {video_ok}")

    ok = abs(ratio - 1) < 1e-2 and finite and video_ok
    if ok:
        print("✅ PASS:训练/推理 logprob 一致(ratio≈1),sde_step 已正确接入真实 Sana 采样。")
    else:
        print("❌ FAIL:")
        if abs(ratio - 1) >= 1e-2:
            print("   - |ratio-1| 偏大:可能是 bf16/flash-attn 前向非确定,或 step_index/sigmas 不对齐。")
        if not finite:
            print("   - logp 非有限:检查 denoise_mask 是否把条件帧排除干净(sigma=0)。")
        if not video_ok:
            print("   - 视频未成功解码。")
        sys.exit(1)


if __name__ == "__main__":
    main()


# ============================================================================
# 服务器运行命令(sana env, 有 GPU + 本地权重):
#
#   ROOT=/data3/home/jxie/experiment/sana_WorldR1
#   W=$ROOT/SANA-WM_bidirectional
#   cd $ROOT/Sana
#   CUDA_VISIBLE_DEVICES=1 DISABLE_XFORMERS=1 python \
#     sana_grpo/sde/compare_realmodel.py \
#     --config       $W/config.yaml \
#     --model_path   $W/dit/sana_wm_1600m_720p.safetensors \
#     --image        $ROOT/phase0/000002/image.png \
#     --prompt       $ROOT/phase0/000002/prompt.txt \
#     --intrinsics   $ROOT/phase0_intrinsics.npy \
#     --action       "none-48" \
#     --num_frames   49 \
#     --step         20 \
#     --sampled_index 5
#
# 若 phase0_intrinsics.npy 不存在,先按 run_phase0_infer.sh 生成:
#   python -c "import numpy as np,sys; W,H=1536,1024; \
#     f=W/(2*np.tan(np.radians(30))); \
#     np.save(sys.argv[1], np.array([f,f,W/2,H/2]))" $ROOT/phase0_intrinsics.npy
# ============================================================================

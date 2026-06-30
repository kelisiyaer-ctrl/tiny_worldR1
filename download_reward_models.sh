#!/usr/bin/env bash
# ============================================================================
# 全量预下载 World-R1 (sana_WorldR1) 训练 + 推理「确定会用到、能下载」的全部权重。
#
# 基模不在此列(本地已齐,不再下):
#   - SANA-WM_bidirectional  (DiT / VAE / refiner / refiner 文本编码器)
#   - gemma-2-2b-it          (Stage-1 文本编码)
#
# 本脚本下载(均已核对代码引用 + HF repo 存在):
#   [1] depth-anything/DA3-GIANT        R_3D 几何重建   reward_3d_backend.py:31,48
#   [2] Qwen/Qwen3-VL-4B-Instruct       R_3D 打分器     reward_3d.py:55,65 (默认 scorer=qwen)
#   [3] xswu/HPSv2 (+ 底层 CLIP ViT-H)  R_gen 画质      general_reward.py:43,53
#   [4] yyfz233/Pi3X                    推理内参估计    inference_sana_wm.py:709
#   [5] LPIPS (AlexNet)                 R_3D GS 打分    reward_3d.py:402 (use_lpips 默认开)
#
# 设计: HF / torch 缓存全部指到 /data3 下,既"落在本地",又能让代码里的
#       from_pretrained("<repo-id>") 直接命中缓存、无需改任何代码。
# ★ 训练 / 起 reward server / 推理前,务必 export 与本脚本一致的:
#       HF_HOME, HPS_ROOT, TORCH_HOME   (脚本结尾会再打印一次)
#
# 用法:  bash download_reward_models.sh
# 说明:  单步失败不会中断,结尾汇总成功/失败,便于重跑补齐。
# ============================================================================

ROOT=/data3/home/jxie/experiment/sana_WorldR1

# ---- 所有缓存落到 /data3 ----
export HF_HOME="$ROOT/hf_cache"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HPS_ROOT="$HF_HOME/hpsv2"
export TORCH_HOME="$HF_HOME/torch"
mkdir -p "$HUGGINGFACE_HUB_CACHE" "$HPS_ROOT" "$TORCH_HOME"

# ---- 代理(沿用你之前用的);如不需要可注释掉 ----
export http_proxy="http://192.168.0.29:1082"
export https_proxy="http://192.168.0.29:1082"

# ---- 可选加速: 装了 hf_transfer 才开启,避免缺包报错 ----
if python -c "import hf_transfer" 2>/dev/null; then
  export HF_HUB_ENABLE_HF_TRANSFER=1
  echo "[info] hf_transfer 已启用(多线程加速)"
else
  echo "[info] 未装 hf_transfer,普通下载(可 'pip install hf_transfer' 提速)"
fi

echo ""
echo "========================================================"
echo " HF_HOME    = $HF_HOME"
echo " HPS_ROOT   = $HPS_ROOT"
echo " TORCH_HOME = $TORCH_HOME"
echo "========================================================"

# 记录每步结果
declare -a RESULTS=()
mark() { RESULTS+=("$1"); }

# ------------------------------------------------------------
# [1/5] R_3D 几何重建: depth-anything/DA3-GIANT (~5.4G)
#   注: 官方有修了训练 bug 的 DA3-GIANT-1.1。若想换,需同步改
#       reward_3d_backend.py:31 的 repo 名,并把这里改成 DA3-GIANT-1.1。
# ------------------------------------------------------------
echo ""
echo "==> [1/5] depth-anything/DA3-GIANT"
if huggingface-cli download depth-anything/DA3-GIANT --repo-type model; then
  mark "[OK]   DA3-GIANT"
else
  mark "[FAIL] DA3-GIANT"
fi

# ------------------------------------------------------------
# [2/5] R_3D 打分器: Qwen/Qwen3-VL-4B-Instruct (~9G)
#   默认 scorer=qwen 时加载。若训练改用 --scorer openai / 纯 --lpips 可不需要。
# ------------------------------------------------------------
echo ""
echo "==> [2/5] Qwen/Qwen3-VL-4B-Instruct"
if huggingface-cli download Qwen/Qwen3-VL-4B-Instruct --repo-type model; then
  mark "[OK]   Qwen3-VL-4B-Instruct"
else
  mark "[FAIL] Qwen3-VL-4B-Instruct"
fi

# ------------------------------------------------------------
# [3/5] R_gen 画质: HPSv2.1 主权重 (1.97G) + 底层 CLIP ViT-H (~3.9G)
# ------------------------------------------------------------
echo ""
echo "==> [3/5a] xswu/HPSv2 (HPS_v2.1_compressed.pt)"
if huggingface-cli download xswu/HPSv2 HPS_v2.1_compressed.pt \
     --repo-type model --local-dir "$HPS_ROOT"; then
  mark "[OK]   HPS_v2.1_compressed.pt"
else
  mark "[FAIL] HPS_v2.1_compressed.pt"
fi

echo "==> [3/5b] 预热 hpsv2 → 补齐底层 CLIP ViT-H"
if python -c "import hpsv2" 2>/dev/null; then
  if python - <<'PY'
import numpy as np
from PIL import Image
import hpsv2
img = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
print("[ok] hpsv2 warmup score:", hpsv2.score([img], "a warmup prompt", hps_version="v2.1"))
PY
  then
    mark "[OK]   CLIP ViT-H (hpsv2 warmup)"
  else
    mark "[FAIL] CLIP ViT-H (hpsv2 warmup)"
  fi
else
  echo "[warn] 当前环境未装 hpsv2,跳过。底层 CLIP ViT-H 会在首次起 general reward server 时自动下。"
  mark "[SKIP] CLIP ViT-H (未装 hpsv2)"
fi

# ------------------------------------------------------------
# [4/5] 推理内参估计: yyfz233/Pi3X (~5.4G)
#   推理不传 --intrinsics 时用;传了就用不上。下了不亏。
# ------------------------------------------------------------
echo ""
echo "==> [4/5] yyfz233/Pi3X"
if huggingface-cli download yyfz233/Pi3X --repo-type model; then
  mark "[OK]   Pi3X"
else
  mark "[FAIL] Pi3X"
fi

# ------------------------------------------------------------
# [5/5] R_3D GS 打分: LPIPS (AlexNet backbone)
#   use_lpips 默认开。lpips 包自带线性层权重,这里预热以补 AlexNet 主干。
# ------------------------------------------------------------
echo ""
echo "==> [5/5] LPIPS (AlexNet) 预热"
if python -c "import lpips" 2>/dev/null; then
  if python - <<'PY'
import lpips
m = lpips.LPIPS(net="alex")
print("[ok] LPIPS(net='alex') 加载成功")
PY
  then
    mark "[OK]   LPIPS alex"
  else
    mark "[FAIL] LPIPS alex"
  fi
else
  echo "[warn] 当前环境未装 lpips,跳过。首次起 reward server 时会自动下。"
  mark "[SKIP] LPIPS alex (未装 lpips)"
fi

# ------------------------------------------------------------
# 汇总
# ------------------------------------------------------------
echo ""
echo "========================================================"
echo " 下载汇总:"
for r in "${RESULTS[@]}"; do echo "   $r"; done
echo "========================================================"
echo " 训练 / 起 reward server / 推理前,请先 export:"
echo "   export HF_HOME=$HF_HOME"
echo "   export HPS_ROOT=$HPS_ROOT"
echo "   export TORCH_HOME=$TORCH_HOME"
echo "========================================================"
echo " 有 [FAIL] 的直接重跑本脚本即可断点续传补齐。"

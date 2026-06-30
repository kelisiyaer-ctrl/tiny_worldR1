#!/usr/bin/env bash
# ============================================================================
# GRPO 训练(v2:梯度累积,对齐 World-R1)。与正式跑用的命令一致。
# 前置:
#   1) 两个 reward server 已起(见 scripts/start_reward_servers.sh):8089 / 8090
#   2) 已 clone NVlabs/Sana 到 $ROOT/Sana,SANA-WM 权重在 $ROOT/SANA-WM_bidirectional
#   3) conda activate sana && source env_reward.sh
# 训练卡与 reward 卡要分开(reward server 占 GPU0 时,训练用别的卡)。
# ============================================================================
set -u
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
W=${W:-$ROOT/SANA-WM_bidirectional}
TRAIN_GPU=${TRAIN_GPU:-0}
DATA_ROOT=${DATA_ROOT:-$ROOT/dataset_grpo}
MANIFEST=${MANIFEST:-$DATA_ROOT/manifest_train.jsonl}
SAVE=${SAVE:-$ROOT/logs/lora_grpo_v2}

export no_proxy=${no_proxy:-127.0.0.1,localhost}
export NO_PROXY=${NO_PROXY:-127.0.0.1,localhost}

REWARD_3D_SERVER_URL=${REWARD_3D_SERVER_URL:-http://127.0.0.1:8089} \
GENERAL_REWARD_SERVER_URL=${GENERAL_REWARD_SERVER_URL:-http://127.0.0.1:8090} \
CUDA_VISIBLE_DEVICES=$TRAIN_GPU DISABLE_XFORMERS=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
python sana_grpo/train/train_sana_grpo.py \
  --config "$W/config.yaml" --model_path "$W/dit/sana_wm_1600m_720p.safetensors" \
  --manifest "$MANIFEST" --data_root "$DATA_ROOT" \
  --num_updates 80 --grad_accum 24 --group 2 --num_frames 49 --sample_steps 20 \
  --lora_r 32 --lora_alpha 64 --use-general --shuffle --beta 0.004 --lr 5e-4 \
  --save_lora "$SAVE" --save_every 10 2>&1 | tee "$ROOT/train_v2.log"

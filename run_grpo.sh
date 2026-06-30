#!/usr/bin/env bash
# GPU0=reward server, GPU1=training. 用法: bash run_grpo.sh
set -u
ROOT=/data3/home/jxie/experiment/sana_WorldR1
W=$ROOT/SANA-WM_bidirectional
REWARD_GPU=${REWARD_GPU:-0}        # 打分卡
TRAIN_GPU=${TRAIN_GPU:-1}          # 训练卡
PORT=${PORT:-8089}
STEPS=${STEPS:-3}; GROUP=${GROUP:-4}; NF=${NF:-49}; SS=${SS:-20}

cd $ROOT && source env_reward.sh

# 0) 清掉我们自己的旧进程(不动别人的)
pkill -9 -f train_sana_grpo 2>/dev/null
pkill -9 -f serve_reward_3d 2>/dev/null
sleep 3

# 1) reward server -> REWARD_GPU
echo "[run] 起 reward server @GPU$REWARD_GPU ..."
cd $ROOT/World-R1
CUDA_VISIBLE_DEVICES=$REWARD_GPU nohup bash scripts/run_reward_3d_server.sh > $ROOT/reward_3d.log 2>&1 &
echo "[run] reward server PID=$!"

# 2) 等端口就绪(DA3+Qwen 加载几分钟)
cd $ROOT
until python -c "import socket;socket.create_connection(('127.0.0.1',$PORT),2)" 2>/dev/null; do
  echo "[run] 等 reward server 加载..."; sleep 5
done
echo "[run] ✅ reward server ready @GPU$REWARD_GPU:$PORT"

# 3) 训练 -> TRAIN_GPU
echo "[run] 起训练 @GPU$TRAIN_GPU ..."
REWARD_3D_SERVER_URL=http://127.0.0.1:$PORT \
CUDA_VISIBLE_DEVICES=$TRAIN_GPU DISABLE_XFORMERS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python sana_grpo/train/train_sana_grpo.py \
  --config $W/config.yaml --model_path $W/dit/sana_wm_1600m_720p.safetensors \
  --manifest $ROOT/dataset_grpo/manifest_mock.jsonl --data_root $ROOT \
  --steps $STEPS --group $GROUP --num_frames $NF --sample_steps $SS --no-general \
  2>&1 | tee $ROOT/p3_run.log

echo "[run] 训练结束。reward server 仍在后台(pkill -f serve_reward_3d 可关)。"

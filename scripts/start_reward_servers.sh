#!/usr/bin/env bash
# ============================================================================
# 启动两个 reward server(供 GRPO 训练通过 HTTP 调分)。
#   - R_3D   server: World-R1/scripts/run_reward_3d_server.sh        -> :8089
#   - R_gen  server: World-R1/scripts/run_general_reward_server.sh   -> :8090
#
# 这两个 server 本体属于 microsoft/World-R1(reward_server/ + flow_grpo/),
# 本仓库不再 vendor 一份,只给出启动方式。先 clone World-R1 并 source env。
#
# 用法:
#   export ROOT=/path/to/sana_WorldR1          # 你的工作根(含 World-R1/)
#   export WORLD_R1=$ROOT/World-R1             # 默认 = $ROOT/World-R1
#   export REWARD_GPU=0                         # reward 用哪张卡(与训练卡分开)
#   bash scripts/start_reward_servers.sh
# ============================================================================
set -u

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
WORLD_R1=${WORLD_R1:-$ROOT/World-R1}
REWARD_GPU=${REWARD_GPU:-0}
PORT_3D=${REWARD_3D_PORT:-8089}
PORT_GEN=${GENERAL_REWARD_PORT:-8090}
USE_GENERAL=${USE_GENERAL:-1}          # 1=同时起 R_gen(HPSv2.1);0=只起 R_3D

export no_proxy=${no_proxy:-127.0.0.1,localhost}
export NO_PROXY=${NO_PROXY:-127.0.0.1,localhost}

if [ ! -d "$WORLD_R1/scripts" ]; then
  echo "[err] 找不到 World-R1: $WORLD_R1 —— 先 git clone https://github.com/microsoft/World-R1.git" >&2
  exit 1
fi

mkdir -p "$ROOT/logs"

echo "[reward] 起 R_3D server @GPU$REWARD_GPU:$PORT_3D ..."
cd "$WORLD_R1"
REWARD_3D_PORT=$PORT_3D CUDA_VISIBLE_DEVICES=$REWARD_GPU \
  nohup bash scripts/run_reward_3d_server.sh > "$ROOT/logs/reward_3d.log" 2>&1 &
echo "[reward] R_3D PID=$!  log=$ROOT/logs/reward_3d.log"

if [ "$USE_GENERAL" = "1" ]; then
  echo "[reward] 起 R_gen server @GPU$REWARD_GPU:$PORT_GEN ..."
  GENERAL_REWARD_PORT=$PORT_GEN CUDA_VISIBLE_DEVICES=$REWARD_GPU \
    nohup bash scripts/run_general_reward_server.sh > "$ROOT/logs/reward_gen.log" 2>&1 &
  echo "[reward] R_gen PID=$!  log=$ROOT/logs/reward_gen.log"
fi

# 等端口就绪(DA3-GIANT + Qwen3-VL 首次加载需要几分钟)
wait_port() {
  local p=$1
  until python -c "import socket;socket.create_connection(('127.0.0.1',$p),2)" 2>/dev/null; do
    echo "[reward] 等 server :$p 加载..."; sleep 5
  done
  echo "[reward] ✅ ready @127.0.0.1:$p"
}
wait_port "$PORT_3D"
[ "$USE_GENERAL" = "1" ] && wait_port "$PORT_GEN"

echo "[reward] 全部就绪。关闭: pkill -f serve_reward_3d ; pkill -f serve_general_reward"

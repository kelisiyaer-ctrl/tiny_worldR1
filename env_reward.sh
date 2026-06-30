# 跑 reward / 训练前 source 一下: source env_reward.sh  (需先 conda activate sana)
export ROOT=/data3/home/jxie/experiment/sana_WorldR1
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CONDA_PREFIX/include:$CPATH
export HF_HOME=$ROOT/hf_cache
export HUGGINGFACE_HUB_CACHE=$ROOT/hf_cache/hub
echo "[env] ready: CUDA_HOME=$CUDA_HOME  HF_HOME=$HF_HOME  nvcc=$(nvcc --version 2>/dev/null | tail -1)"

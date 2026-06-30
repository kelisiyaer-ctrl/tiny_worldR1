# tiny_worldR1 — SANA-WM 单步 GRPO 训练核心代码

把 **SANA-WM**(图生视频 + 6-DoF 相机控制的世界模型)用 **GRPO** 在
**World-R1 reward**(3D 几何重建 R_3D + 画质 R_gen)上做 LoRA 微调的最小核心代码。

本仓库只包含**能把训练跑起来的核心代码**(训练主循环、SDE log-prob、GRPO rollout、
reward 客户端、启服务/训练脚本、配置)。**模型权重、数据集图片、第三方大仓库不入库**,
只在下面给出获取地址与目录约定。

---

## 1. 仓库结构

```
tiny_worldR1/
├── sana_grpo/                     # ★ 核心:GRPO 训练包(本项目原创)
│   ├── train/train_sana_grpo.py   #   训练主循环:rollout→reward→advantage→单步GRPO→更新LoRA
│   ├── pipeline/rollout_logprob.py#   LTXFlowEulerGRPO:在某一步注入可算 logprob 的 SDE 步
│   ├── sde/sde_step.py            #   sana_sde_step_with_logprob:flow-matching 一步 → 高斯 logprob
│   ├── reward/client.py           #   HttpReward / InProcessReward:对接 World-R1 reward
│   └── eval/                      #   eval_grpo / eval_camera / monitor / plot_metrics
├── scripts/
│   ├── start_reward_servers.sh    # 启动 R_3D(:8089) + R_gen(:8090) 两个 reward server
│   └── train_grpo_v2.sh           # 训练启动脚本(= 下面正式命令)
├── configs/config.yaml            # SANA-WM 推理/模型配置(注意内含本地路径,需改)
├── data/
│   ├── manifest_mock.jsonl        # 数据格式样例(图片路径需自备)
│   └── manifest_heldout.jsonl     # 评测样例
├── env_reward.sh                  # 环境变量(ROOT / CUDA_HOME / HF_HOME ...)
├── download_reward_models.sh      # 下载 reward 用到的全部权重(DA3 / Qwen3-VL / HPSv2 / Pi3X / LPIPS)
├── run_grpo.sh                    # 一键:起 reward server + 训练(mock 走通版)
└── README.md
```

---

## 2. 外部依赖(不入库,需自行获取)

把下列内容放到同一个工作根 `$ROOT`(本仓库 clone 到 `$ROOT/tiny_worldR1` 即可):

| 依赖 | 地址 | 放置位置 | 用途 |
|---|---|---|---|
| **NVlabs/Sana** | https://github.com/NVlabs/Sana | `$ROOT/Sana` | DiT 模型 / 采样器 / `inference_video_scripts/wm/inference_sana_wm.py` |
| **microsoft/World-R1** | https://github.com/microsoft/World-R1 | `$ROOT/World-R1` | reward server 本体(`reward_server/`、`flow_grpo/`、`scripts/serve_*.py`) |
| **SANA-WM 权重(bidirectional)** | SANA-WM 官方发布(apache-2.0,arXiv:2605.15178) | `$ROOT/SANA-WM_bidirectional/`(含 `dit/sana_wm_1600m_720p.safetensors`、`vae/`、`refiner/`、`config.yaml`) | 待微调的基模 |
| **gemma-2-2b-it** | `Efficient-Large-Model/gemma-2-2b-it`(HF) | HF 缓存或本地目录 | Stage-1 文本编码 |
| **reward 权重** | 见 `download_reward_models.sh` | `$ROOT/hf_cache` | DA3-GIANT / Qwen3-VL-4B / HPSv2.1 / Pi3X / LPIPS |
| **训练数据图片** | 自备(I2V 首帧 + scene_text + 相机 action) | `$ROOT/dataset_grpo/images/`,manifest 见 `data/` | rollout 输入 |

> **Sana 小改**:`Sana/diffusion/model/builder.py` 里 `gemma-2-2b-it` 的映射默认为
> `Efficient-Large-Model/gemma-2-2b-it`。如想用本地 gemma 目录,把该行改成你的本地路径即可
> (上游默认值可直接用,无需改动)。

最终工作根布局:

```
$ROOT/
├── tiny_worldR1/              # 本仓库
├── Sana/                      # NVlabs/Sana
├── World-R1/                  # microsoft/World-R1
├── SANA-WM_bidirectional/     # SANA-WM 权重 + config.yaml
├── hf_cache/                  # reward / gemma 权重缓存
└── dataset_grpo/
    ├── images/                # 自备
    └── manifest_train.jsonl   # 训练 manifest(格式见 data/manifest_mock.jsonl)
```

---

## 3. 环境

```bash
conda activate sana            # Sana 官方环境(torch / diffusers / peft / pyrallis ...)
# reward server 额外依赖:flask、transformers(Qwen3-VL)、lpips、hpsv2、depth-anything 等
pip install flask peft pyrallis lpips hpsv2

export ROOT=/path/to/your/workroot
cd $ROOT/tiny_worldR1
source env_reward.sh           # 设 ROOT / CUDA_HOME / HF_HOME / HUGGINGFACE_HUB_CACHE
```

> `env_reward.sh` 与 `download_reward_models.sh` 里写死了 `ROOT=/data3/.../sana_WorldR1`,
> 用前把 `ROOT` 改成你的工作根(或先 `export ROOT=...` 再 source)。

---

## 4. 下载 reward 权重

```bash
bash download_reward_models.sh   # DA3-GIANT(~5.4G) / Qwen3-VL-4B(~9G) / HPSv2.1 / Pi3X / LPIPS
```

按需删减:只用 `--lpips` 重建打分、不打 Qwen meta-view 时可不下 Qwen3-VL;不开 `--use-general` 时不需要 HPSv2.1。

---

## 5. 启动 reward 服务(:8089 / :8090)

reward server 跑在 World-R1 里,本仓库只负责拉起它们:

```bash
export ROOT=/path/to/your/workroot
export WORLD_R1=$ROOT/World-R1
export REWARD_GPU=0              # reward 占的卡(要与训练卡分开)
bash scripts/start_reward_servers.sh
```

- `R_3D` server → `http://127.0.0.1:8089`(DA3-GIANT 几何重建 + Qwen3-VL 打分 + LPIPS)
- `R_gen` server → `http://127.0.0.1:8090`(HPSv2.1 画质)
- 首次加载 DA3 + Qwen 需要几分钟,脚本会等端口就绪。
- 关闭:`pkill -f serve_reward_3d ; pkill -f serve_general_reward`

只想要 R_3D:`USE_GENERAL=0 bash scripts/start_reward_servers.sh`,训练时去掉 `--use-general`。

---

## 6. 训练

reward server 就绪后,在**另一张卡**上起训练。正式命令(= `scripts/train_grpo_v2.sh`):

```bash
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
W=$ROOT/SANA-WM_bidirectional
REWARD_3D_SERVER_URL=http://127.0.0.1:8089 GENERAL_REWARD_SERVER_URL=http://127.0.0.1:8090 \
CUDA_VISIBLE_DEVICES=0 DISABLE_XFORMERS=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
python sana_grpo/train/train_sana_grpo.py \
  --config $W/config.yaml --model_path $W/dit/sana_wm_1600m_720p.safetensors \
  --manifest $ROOT/dataset_grpo/manifest_train.jsonl --data_root $ROOT/dataset_grpo \
  --num_updates 80 --grad_accum 24 --group 2 --num_frames 49 --sample_steps 20 \
  --lora_r 32 --lora_alpha 64 --use-general --shuffle --beta 0.004 --lr 5e-4 \
  --save_lora $ROOT/logs/lora_grpo_v2 --save_every 10 2>&1 | tee $ROOT/train_v2.log
```

或直接:

```bash
TRAIN_GPU=1 bash scripts/train_grpo_v2.sh
```

关键参数:

| 参数 | 含义 |
|---|---|
| `--num_updates 80 --grad_accum 24` | 共 80 次优化器更新,每次累积 24 个 prompt 的梯度(总 step = 80×24) |
| `--group 2` | 每个 prompt rollout G=2 个样本做组内 advantage(GRPO) |
| `--num_frames 49 --sample_steps 20` | 49 帧短 clip、20 步 DiT 采样(省显存) |
| `--lora_r 32 --lora_alpha 64` | LoRA 秩 / alpha(只训注意力投影层) |
| `--use-general` | 同时用 R_gen(HPSv2.1);去掉则只用 R_3D |
| `--beta 0.004` | KL 正则系数(ref = LoRA 禁用的 base 前向,对齐 World-R1) |
| `--save_lora ... --save_every 10` | LoRA 存到该目录,每 10 次更新存一次 + 写 `metrics.csv` |

显存不够的退路:`--group 2 → 关掉 --use-general`、`--num_frames 25`、`--sample_steps 12`。

> 一键 mock 走通(自动起 reward server + 训练,小步快验):`bash run_grpo.sh`

---

## 7. 评测 / 监控

```bash
# base vs LoRA 在 held-out 上的 R_3D 指标对比(需 reward server 在线)
python sana_grpo/eval/eval_grpo.py --manifest data/manifest_heldout.jsonl --lora $ROOT/logs/lora_grpo_v2/step_000080

# 训练曲线
python sana_grpo/eval/plot_metrics.py $ROOT/logs/lora_grpo_v2/metrics.csv
```

---

## 8. 数据格式(manifest)

每行一个 JSON(见 `data/manifest_mock.jsonl`),关键字段:

- `id` / `split` / `is_dynamic`
- `image`:首帧图片相对 `--data_root` 的路径(rollout 的 I2V 输入)
- `scene_text`:场景文本(喂 DiT + reward 打分)
- `action_161`:相机动作串(`action_string_to_c2w` 转成逐帧 c2w 轨迹)

---

## 致谢 / 许可

- 模型:SANA-WM(NVlabs/Sana,apache-2.0)
- Reward:[microsoft/World-R1](https://github.com/microsoft/World-R1)
- GRPO 数学:Flow-GRPO / World-R1 单步 iso-temporal GRPO

本仓库 `sana_grpo/` 为原创训练代码;Sana 与 World-R1 请遵循各自仓库的许可证。

"""P3 — Sana-WM GRPO 训练主循环(mock 走通版)。

把 P1/P2 已建好的组件串成单步 iso-temporal GRPO:
    rollout (G 个样本) → decode → reward(R_3D[+R_gen]) → 组内 advantage
    → 单步 GRPO loss(**带 grad** 重算 logp)→ backward → 只更新 LoRA。

忠实对齐:
  * Flash-GRPO/scripts/train_wan2_1_flash_1node.py 的单步 iso-temporal GRPO
    主循环(PPO clip、w=1/mean(coe)、advantage clamp、EMA)。
  * World-R1/flow_grpo/stat_tracking.py 的 PerPromptStatTracker(组内归一)。

P3 与 P2b 的关键区别:P2b 的 recompute_logprob 是 no_grad,只验证 ratio≈1;
P3 必须让 logp_new 带 grad —— 用 **LoRA 可训** 的 model 在 record.lat_before/record.t
重跑一次 `_forward_noise_pred`(开 grad),再走 sde_step(prev_sample=record.lat_after)
拿 masked logp_new,grad 由此穿过 Sana DiT 的 LoRA 注意力线性层。

⚠️ 需要 GPU + 本地 Sana-WM 权重 + World-R1 reward 后端。本机不能跑;只做语法自检。
服务器运行命令见文件末尾。

数学/接线全部复用现成函数,不重写 Sana 模型/采样器/sde_step/reward。
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


# ----------------------------------------------------------------------------
# 路径装配:同 compare_realmodel,把仓库根 + Sana/ 加进 sys.path,
# 使 `import sana_grpo...` / `import inference_video_scripts...` 不依赖 cwd。
# ----------------------------------------------------------------------------
def _add_paths(grpo_root: str | None):
    if grpo_root:
        root = Path(grpo_root).resolve()
    else:
        # 本文件: <repo>/sana_grpo/train/train_sana_grpo.py → repo = parent.parent.parent
        root = Path(__file__).resolve().parent.parent.parent
    for p in (str(root), str(root / "Sana")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return root


# ----------------------------------------------------------------------------
# manifest 读取
# ----------------------------------------------------------------------------
def _load_manifest(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"manifest 为空: {path}")
    return rows


# ----------------------------------------------------------------------------
# 近似内参:同 run_phase0_infer.sh(~60° HFOV),从实际图片尺寸现算,
# 避免依赖预生成的 phase0_intrinsics.npy。返回 [fx, fy, cx, cy]。
# ----------------------------------------------------------------------------
def _approx_intrinsics_vec4(src_w: int, src_h: int, hfov_deg: float = 60.0) -> np.ndarray:
    f = src_w / (2.0 * np.tan(np.radians(hfov_deg / 2.0)))
    return np.array([f, f, src_w / 2.0, src_h / 2.0], dtype=np.float32)


# ----------------------------------------------------------------------------
# LoRA target_modules:Sana DiT 注意力投影层。
#   自注意(sana_blocks.py FlashAttention/LiteLA 系列):`qkv` + `proj`
#   交叉注意:`q_linear` + `kv_linear`(+ `image_kv_linear`)+ `proj`
# 这些是“后缀名”,PEFT 会匹配任何以之结尾的 nn.Linear(各 block 都有)。
# 若服务器报 "Target modules ... not found",按下方 _discover_lora_targets
# 打印的真实层名微调(见 README 注释 / 假设清单)。
# ----------------------------------------------------------------------------
DEFAULT_LORA_TARGETS = ["qkv", "proj", "q_linear", "kv_linear", "image_kv_linear"]


def _discover_lora_targets(model) -> list[str]:
    """诊断用:列出所有 'attn' 路径下的 nn.Linear 叶子名(去重的最后一段)。
    打印出来给用户核对 target_modules;不参与默认流程,只在 --print_lora_targets 时调用。"""
    import torch.nn as nn

    names = set()
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear) and "attn" in n.lower():
            names.add(n.split(".")[-1])
    return sorted(names)


def _build_lora_model(model, targets, r, alpha, grad_ckpt=True, resume_lora=None):
    """冻结全部参数,挂 PEFT LoRA,返回 peft_model。

    resume_lora=None  → 全新 gaussian 初始化;
    resume_lora=<dir> → 从已存 LoRA 续训(r/alpha 取自该 ckpt 的 adapter_config,
                        只 warm-start 权重;优化器/step 计数仍从 0 起)。
    """
    from peft import LoraConfig, get_peft_model, PeftModel

    model.requires_grad_(False)
    if resume_lora:
        peft_model = PeftModel.from_pretrained(model, resume_lora, is_trainable=True)
        print(f"[lora] 续训:从 {resume_lora} 加载 LoRA 权重(r/alpha 取自该 ckpt,--lora_r/alpha 忽略)")
    else:
        cfg = LoraConfig(
            r=r,
            lora_alpha=alpha,
            init_lora_weights="gaussian",
            target_modules=list(targets),
        )
        peft_model = get_peft_model(model, cfg)
    # ★ Sana 原生梯度检查点(省显存;显存够时可 --no_grad_ckpt 关掉换速度)
    if grad_ckpt:
        try:
            from diffusion.model.utils import set_grad_checkpoint
            set_grad_checkpoint(model, gc_step=1)        # 给所有 block 设 grad_checkpointing=True
            # checkpointing + 冻结base+LoRA:必须让输入 require_grad,否则梯度不回传到 adapter
            if hasattr(peft_model, "enable_input_require_grads"):
                peft_model.enable_input_require_grads()
            print("[lora] 已开启 Sana 梯度检查点(set_grad_checkpoint + enable_input_require_grads)")
        except Exception as e:  # noqa: BLE001
            print(f"[lora] 梯度检查点开启失败(显存会偏高): {e}")
    else:
        # 默认不调 set_grad_checkpoint = block 保持 grad_checkpointing=False(不重算激活,更快、更费显存)
        if hasattr(peft_model, "enable_input_require_grads"):
            peft_model.enable_input_require_grads()   # 无害,保险
        print("[lora] 梯度检查点已关闭(--no_grad_ckpt):换速度,显存升高")
    return peft_model


# ----------------------------------------------------------------------------
# EMA(轻量内联,等价 Flash-GRPO EMAModuleWrapper 的核心:对可训参数做指数滑动)
# ----------------------------------------------------------------------------
class EMA:
    def __init__(self, params, decay=0.9, update_step_interval=1):
        self.decay = decay
        self.interval = update_step_interval
        self.shadow = [p.detach().clone() for p in params]

    @torch.no_grad()
    def step(self, params, global_step):
        if global_step % self.interval != 0:
            return
        for s, p in zip(self.shadow, params):
            s.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)


# ----------------------------------------------------------------------------
# 单条样本 rollout:复用 compare_realmodel 的写法,跑一次 generate,取 record + video。
# iso-temporal:同一组 G 个样本共用同一 sampled_index(外部传入,组内固定)。
# 不同采样噪声 = 不同 seed(同 image+scene_text+action)。
# ----------------------------------------------------------------------------
def _rollout_one(pipeline, M, GRPO_cls, cropped, prompt, c2w, intrinsics_vec4,
                 params_cls, num_frames, step, cfg_scale, seed, sampled_index):
    """跑一次 rollout。返回 (record, video[(T,H,W,3) uint8])。

    monkeypatch 已在外部设好(M.LTXFlowEuler = GRPO_cls)。这里每次设
    sampled_index + 清 last_instance,再 generate,然后从 last_instance.records 取记录。
    """
    GRPO_cls.sampled_index = sampled_index
    GRPO_cls.last_instance = None

    params = params_cls(
        num_frames=num_frames,
        step=step,
        cfg_scale=cfg_scale,
        seed=seed,                     # 不同 seed = 组内不同采样噪声
        sampling_algo="flow_euler_ltx",  # 必须走被 patch 的 LTXFlowEuler 路径
    )
    # rollout 本身不需要 grad(record 全 detach);训练用的 grad 在 loss 阶段重算。
    with torch.no_grad():
        out = pipeline.generate(cropped, prompt, c2w, intrinsics_vec4, params)
    video = out["video"]  # (T,H,W,3) uint8

    sampler = GRPO_cls.last_instance
    if sampler is None or not sampler.records:
        raise SystemExit(
            "❌ 没拿到 sampler.records:sampling_algo 未走 LTXFlowEuler,"
            "或 monkeypatch 未生效(_dispatch_solver 是否用全局名 LTXFlowEuler)。"
        )
    return sampler.records[0], video, sampler


# ----------------------------------------------------------------------------
# 单步 GRPO loss(带 grad)—— P3 核心。
# 复用 sampler._forward_noise_pred(开 grad)+ sana_sde_step_with_logprob。
# ----------------------------------------------------------------------------
def _grpo_loss_single(sampler, record, advantage, sde_step_fn, masked_logprob_fn,
                      clip_eps=1e-3, peft_model=None, beta=0.0):
    """对单条样本算单步 GRPO loss(标量,带 grad)。对齐 World-R1:裸 PPO-clip + β·KL,无 coe。

      1. 用 LoRA 可训 model 在 record.lat_before / record.t 重跑 _forward_noise_pred(开 grad)→ v=+noise_pred。
      2. sde_step(prev_sample=record.lat_after) → prev_mean/std,masked_logprob 算 logp_new(非条件帧,带 grad)。
      3. ratio = exp(logp_new - logp_old.detach());policy_loss = max(-adv·ratio, -adv·clamp(ratio,1±eps))。
      4. KL(World-R1):ref = LoRA 禁用的 base 前向 → prev_mean_ref;kl=(μ-μ_ref)²/(2σ²) 非条件帧均值;
         loss = policy_loss + beta·kl。beta=0 时退化为纯 policy(向后兼容)。
    """
    do_cfg = sampler.cfg_scale > 1
    prompt_embeds = sampler.condition
    if do_cfg:
        prompt_embeds = torch.cat([sampler.uncondition, sampler.condition], dim=0)

    # records 是在 generate() 的 @inference_mode 下存的(inference tensor),
    # 不能直接进 autograd → 用 empty_like+copy_ 拷成普通张量。
    def _normal(x):
        return torch.empty_like(x).copy_(x)
    lat_before = _normal(record.lat_before)
    lat_after = _normal(record.lat_after)
    condition_mask = _normal(record.condition_mask)
    denoise_mask = _normal(record.denoise_mask)
    t = record.t

    # 1) 带 grad 的模型前向(LoRA adapter 在此参与计算图)
    noise_pred, _ = sampler._forward_noise_pred(lat_before, condition_mask, prompt_embeds, t, do_cfg)
    v = noise_pred  # +noise_pred,与 rollout 同符号约定

    # 2) sde_step 评分 record.lat_after,拿 mean/std/coe(带 grad)
    prev, _logp_full, prev_mean, std, coe = sde_step_fn(
        sampler.scheduler,
        v,
        t.expand(lat_before.shape[0]),
        lat_before,
        step_index=record.step_index,
        prev_sample=lat_after,
        determistic=False,
        generator=None,
    )
    logp_new = masked_logprob_fn(prev, prev_mean, std, denoise_mask)  # 标量,带 grad
    logp_old = record.logp.detach()  # rollout 时的 logp(no_grad)

    # 3) ratio + 裸 PPO-clip(World-R1 原版,无 coe)
    ratio = torch.exp(logp_new - logp_old)
    adv = float(advantage)
    unclipped = -adv * ratio
    clipped = -adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    policy_loss = torch.maximum(unclipped, clipped).mean()

    # 4) KL 正则(对齐 World-R1:ref = LoRA 禁用的 base,kl=(μ-μ_ref)²/(2σ²) 非条件帧均值)
    kl_val = 0.0
    if beta > 0.0 and peft_model is not None:
        with torch.no_grad():
            with peft_model.disable_adapter():
                noise_pred_ref, _ = sampler._forward_noise_pred(
                    lat_before, condition_mask, prompt_embeds, t, do_cfg)
            _pr, _lr, prev_mean_ref, _sr, _cr = sde_step_fn(
                sampler.scheduler, noise_pred_ref, t.expand(lat_before.shape[0]), lat_before,
                step_index=record.step_index, prev_sample=lat_after, determistic=False, generator=None,
            )
        kl = ((prev_mean - prev_mean_ref) ** 2 / (2.0 * std.detach() ** 2))[denoise_mask].mean()
        loss = policy_loss + beta * kl
        kl_val = float(kl.detach())
    else:
        loss = policy_loss
    return loss, float(ratio.detach()), float(logp_new.detach()), kl_val


def main():
    ap = argparse.ArgumentParser(description="P3: Sana-WM GRPO 训练主循环(mock 走通)")
    # 权重 / 配置(同 compare_realmodel / run_phase0_infer.sh 的本地布局)
    ap.add_argument("--config", required=True, help="$W/config.yaml")
    ap.add_argument("--model_path", required=True, help="$W/dit/sana_wm_1600m_720p.safetensors")
    ap.add_argument("--manifest", required=True, help="dataset_grpo/manifest_mock.jsonl")
    ap.add_argument("--data_root", default=None,
                    help="manifest 内 image 相对路径的根(默认 = 仓库根)")
    # GRPO / rollout 超参(mock 默认:小而快)
    ap.add_argument("--steps", type=int, default=3, help="训练 step 数(每 step 取 1 个 prompt)")
    ap.add_argument("--group", type=int, default=4, help="G:每个 prompt rollout 的样本数")
    ap.add_argument("--num_frames", type=int, default=49, help="短 clip 省显存(49=6*8+1)")
    ap.add_argument("--sample_steps", type=int, default=20, help="DiT 采样步数")
    ap.add_argument("--cfg_scale", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sde_first_k", type=int, default=10,
                    help="iso-temporal:从前 k 步里随机选一个 sampled_index 注入 SDE")
    # 优化
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--adv_clip", type=float, default=5.0)
    ap.add_argument("--clip_eps", type=float, default=1e-3, help="PPO ratio clip 半径")
    ap.add_argument("--beta", type=float, default=0.004,
                    help="KL 系数(对齐 World-R1=0.004;ref=LoRA禁用base 前向;0=关闭 KL)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--no_grad_ckpt", action="store_true",
                    help="关掉梯度检查点(显存够时换速度;不重算激活,backward 更快、显存更高)")
    ap.add_argument("--resume_lora", default=None,
                    help="从已存 LoRA 目录续训(warm-start 权重,如 logs/lora_grpo_v1/step_000300);不给=全新初始化")
    # ---- v2:梯度累积(对齐 World-R1 的多 prompt/更新)----
    ap.add_argument("--num_updates", type=int, default=0,
                    help="优化器更新次数;>0 时总步数=num_updates*grad_accum,覆盖 --steps(v2 用 80)")
    ap.add_argument("--grad_accum", type=int, default=1,
                    help="每次优化器更新累积多少个 prompt 的梯度(v2 对齐 World-R1=24;=1 等价 v1)")
    ap.add_argument("--shuffle", action="store_true", help="打乱 manifest 顺序(v2 推荐)")
    ap.add_argument("--lora_targets", default=None,
                    help="逗号分隔覆盖默认 target_modules(报错时按 --print_lora_targets 微调)")
    ap.add_argument("--ema_decay", type=float, default=0.9)
    # reward
    ap.add_argument("--no-general", dest="use_general", action="store_false",
                    help="只用 R_3D(默认),省显存;加 --use-general 开 R_gen")
    ap.add_argument("--use-general", dest="use_general", action="store_true")
    ap.set_defaults(use_general=False)
    ap.add_argument("--reward-mode", dest="reward_mode", choices=["http", "inproc"], default="http",
                    help="http=reward 独立 server(默认,避开训练进程内 spawn 死锁);inproc=进程内(单跑可用,与训练同进程易死锁)")
    ap.add_argument("--global_std", action="store_true",
                    help="PerPromptStatTracker 用全局 std(默认组内 std)")
    # 杂项
    ap.add_argument("--grpo_root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save_lora", default=None, help="保存 LoRA 的根目录(也写 metrics.csv);长跑必填")
    ap.add_argument("--save_every", type=int, default=0, help="每 N 步存一次 LoRA 到 <save_lora>/step_XXXXXX(0=只结束存)")
    ap.add_argument("--print_lora_targets", action="store_true",
                    help="只打印模型里 attn 下的 Linear 层名后退出(用于核对 target_modules)")
    args = ap.parse_args()

    root = _add_paths(args.grpo_root)
    data_root = Path(args.data_root).resolve() if args.data_root else root

    # ---- import:inference 模块 + 我们的子类 + sde + reward + stat tracker ----
    import inference_video_scripts.wm.inference_sana_wm as M
    from sana_grpo.pipeline.rollout_logprob import (
        LTXFlowEulerGRPO,
        _masked_logprob,
    )
    from sana_grpo.sde.sde_step import sana_sde_step_with_logprob
    from sana_grpo.reward.client import InProcessReward

    # World-R1 组内归一(PerPromptStatTracker);拿不到就退化为纯组内 (r-mean)/std。
    try:
        from flow_grpo.stat_tracking import PerPromptStatTracker
        _have_tracker = True
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 未能 import PerPromptStatTracker({e}),用纯组内归一兜底。")
        _have_tracker = False

    from diffusion.utils.logger import get_root_logger
    from sana.tools import resolve_hf_path
    import pyrallis

    logger = get_root_logger()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- monkeypatch:让 _dispatch_solver 里全局名 LTXFlowEuler 解析到子类 ----
    M.LTXFlowEuler = LTXFlowEulerGRPO
    logger.info("[grpo] patched M.LTXFlowEuler -> LTXFlowEulerGRPO")

    # ---- 搭 pipeline(--no_refiner)----
    config = pyrallis.parse(
        config_class=M.InferenceConfig, config_path=resolve_hf_path(args.config), args=[]
    )
    pipeline = M.SanaWMPipeline(
        config=config,
        model_path=resolve_hf_path(args.model_path),
        device=device,
        refiner=None,           # --no_refiner:用 Sana VAE 直接解码,reward 拿全 num_frames 帧
        offload_vae=False,
        offload_refiner=False,
        logger=logger,
    )

    # ---- 诊断模式:打印 attn Linear 层名,核对 target_modules ----
    if args.print_lora_targets:
        names = _discover_lora_targets(pipeline.model)
        print("\n[lora] attn 下的 nn.Linear 叶子名(供核对 target_modules):")
        for n in names:
            print("   ", n)
        print(f"\n默认使用: {DEFAULT_LORA_TARGETS}")
        return

    # ---- 挂 LoRA(只优化 adapter)----
    targets = (
        [s.strip() for s in args.lora_targets.split(",") if s.strip()]
        if args.lora_targets else DEFAULT_LORA_TARGETS
    )
    logger.info(f"[lora] target_modules = {targets}")
    peft_model = _build_lora_model(pipeline.model, targets, args.lora_r, args.lora_alpha,
                                   grad_ckpt=not args.no_grad_ckpt, resume_lora=args.resume_lora)
    # get_peft_model 原地包装,但保险起见把 pipeline.model 指向 peft_model,
    # 使 LTXFlowEuler(self.model,...) 用到带 adapter 的 forward。
    pipeline.model = peft_model

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    logger.info(f"[lora] 可训练参数: {n_train/1e6:.3f}M (共 {len(trainable)} 个张量)")
    if n_train == 0:
        raise SystemExit(
            "❌ LoRA 可训练参数为 0:target_modules 没匹配到任何 Linear。"
            "用 --print_lora_targets 看真实层名后用 --lora_targets 覆盖。"
        )

    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    ema = EMA(trainable, decay=args.ema_decay, update_step_interval=1)

    # ---- reward 后端 ----
    if args.reward_mode == "http":
        from sana_grpo.reward.client import HttpReward
        logger.info(f"[reward] HttpReward(use_general={args.use_general}) —— 连独立 reward server(localhost)")
        reward = HttpReward(use_general=args.use_general)   # 训练进程内不 spawn,避开死锁
    else:
        logger.info(f"[reward] InProcessReward(use_general={args.use_general}) —— 进程内(与训练同进程,可能死锁)")
        reward = InProcessReward(use_general=args.use_general)

    stat_tracker = PerPromptStatTracker(args.global_std) if _have_tracker else None

    # ---- manifest ----
    rows = _load_manifest(Path(args.manifest))
    logger.info(f"[data] manifest 共 {len(rows)} 条")

    # v2 梯度累积:total_steps = num_updates * grad_accum(覆盖 --steps);否则退回 --steps。
    # accum=1 时 is_win_start/end 恒 True → 与 v1 逐步更新完全等价(向后兼容)。
    accum = max(1, args.grad_accum)
    total_steps = args.num_updates * accum if args.num_updates > 0 else args.steps
    order = list(range(len(rows)))
    if args.shuffle:
        random.shuffle(order)
    logger.info(f"[v2] total_steps={total_steps} grad_accum={accum} "
                f"updates={total_steps // accum} shuffle={args.shuffle}")

    try:
        global_step = 0
        win = {"loss": [], "ratio": [], "kl": [], "reward": [], "r3d": [], "gen": [],
               "meta": [], "recon": [], "traj": []}   # 累积窗口内逐 prompt 指标
        for step in range(total_steps):
            row = rows[order[step % len(rows)]]        # v2:按(可打乱的)order 循环取 prompt
            scene_text = row["scene_text"]
            action = row["action_161"]
            is_dynamic = bool(row.get("is_dynamic", False))
            img_path = (data_root / row["image"]).resolve()
            if not img_path.is_file():
                raise SystemExit(f"图片不存在: {img_path}(检查 --data_root)")

            logger.info(f"\n==== step {step} | id={row.get('id')} | action={action} ====")

            # 相机轨迹(和喂 UCPE 的同一条):action_string_to_c2w(action),按 rollout 帧数。
            c2w_full = M.action_string_to_c2w(action)
            num_frames = min(args.num_frames, c2w_full.shape[0])
            num_frames = M._snap_num_frames(num_frames, stride=8, upper_bound=c2w_full.shape[0])
            c2w = c2w_full[:num_frames]

            # 图像预处理 + 内参(同 compare_realmodel;内参从实际图尺寸现算)
            image = Image.open(img_path).convert("RGB")
            cropped, src_size, resized_size, crop_offset = M.resize_and_center_crop(image)
            intr_src = np.broadcast_to(
                _approx_intrinsics_vec4(src_size[0], src_size[1]), (num_frames, 4)
            ).copy()
            intrinsics_vec4 = M.transform_intrinsics_for_crop(
                intr_src, src_size, resized_size, crop_offset
            )

            # iso-temporal:一组共用同一 sampled_index(从前 sde_first_k 步随机选一次)
            k = min(args.sde_first_k, max(1, args.sample_steps - 1))
            # 跳过第 0 步:i=0(最高噪声)sigma/dt 边界会让 logp=nan,污染训练
            sampled_index = random.randrange(1, max(2, k))
            logger.info(f"[grpo] iso-temporal sampled_index={sampled_index} (前 {k} 步内)")

            # ---- rollout(GPU1)+ 异步 reward(走 server 在 GPU0,单后台线程串行,与 rollout 重叠)----
            from concurrent.futures import ThreadPoolExecutor
            c2w_np = np.asarray(c2w)
            records, reward_futs = [], []
            sampler = None
            _ex = ThreadPoolExecutor(max_workers=1)   # 1 个后台线程:与 server 单 worker 匹配,避免并发
            for g in range(args.group):
                g_seed = args.seed + 1000 * step + g  # 组内不同噪声
                rec, video, sampler = _rollout_one(
                    pipeline, M, LTXFlowEulerGRPO, cropped, scene_text, c2w, intrinsics_vec4,
                    M.GenerationParams, num_frames, args.sample_steps, args.cfg_scale,
                    g_seed, sampled_index,
                )
                records.append(rec)
                logger.info(f"  [rollout {g}] seed={g_seed} video={video.shape} "
                            f"step_index={rec.step_index} logp_old={float(rec.logp):.4f}")
                # 这条 reward 丢后台:在下一条 rollout 跑的同时算(GPU0 ∥ GPU1)
                reward_futs.append(_ex.submit(reward.score, video, scene_text, c2w_np, is_dynamic))

            # ---- 收集 reward(大部分已与 rollout 重叠完成)----
            rewards = []
            comp = {"reward_3d": [], "reward_general": [], "score_meta_view": [],
                    "score_reconstruction": [], "score_trajectory_alignment": []}
            for g, fut in enumerate(reward_futs):
                res = fut.result()
                rewards.append(float(res["reward_total"]))
                for _k in comp:
                    _v = res.get(_k)
                    if _v is not None:
                        comp[_k].append(float(_v))
                logger.info(f"  [reward {g}] total={res['reward_total']:.4f} "
                            f"3d={res.get('reward_3d')} gen={res.get('reward_general')}")
            _ex.shutdown(wait=True)
            rewards = np.asarray(rewards, dtype=np.float64)
            cmean = {k: (float(np.mean(v)) if v else float("nan")) for k, v in comp.items()}

            # ---- advantage:组内归一(PerPromptStatTracker 或纯组内)----
            if stat_tracker is not None:
                # 同一 step 的 G 个样本都属于同一个 prompt(scene_text),按 prompt 归一。
                adv = stat_tracker.update([scene_text] * len(rewards), rewards)
                stat_tracker.clear()  # mock:每 step 独立,不跨 step 累计统计
            else:
                adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
            adv = np.clip(adv, -args.adv_clip, args.adv_clip)
            logger.info(f"[grpo] rewards={np.round(rewards,4).tolist()} "
                        f"adv={np.round(adv,4).tolist()}")

            # ---- GRPO loss(逐样本 backward,按 group*accum 缩放 → 累积梯度=整体平均)----
            peft_model.train()
            is_win_start = (step % accum == 0)
            is_win_end = (step % accum == accum - 1)
            if is_win_start:
                optimizer.zero_grad()
            losses, ratios, kls = [], [], []
            for g in range(args.group):
                loss_g, ratio_g, logp_new_g, kl_g = _grpo_loss_single(
                    sampler, records[g], adv[g],
                    sana_sde_step_with_logprob, _masked_logprob,
                    clip_eps=args.clip_eps, peft_model=peft_model, beta=args.beta,
                )
                (loss_g / (args.group * accum)).backward()  # 缩放:整个累积窗口求平均
                losses.append(float(loss_g.detach()))
                ratios.append(ratio_g); kls.append(kl_g)
                logger.info(f"  [loss {g}] loss={float(loss_g.detach()):.6f} "
                            f"ratio={ratio_g:.6f} kl={kl_g:.6f} logp_new={logp_new_g:.4f}")

            # 把这个 prompt 的指标塞进累积窗口
            win["loss"].append(float(np.mean(losses))); win["ratio"].append(float(np.mean(ratios)))
            win["kl"].append(float(np.mean(kls)))
            win["reward"].append(float(rewards.mean()))
            win["r3d"].append(cmean["reward_3d"]); win["gen"].append(cmean["reward_general"])
            win["meta"].append(cmean["score_meta_view"]); win["recon"].append(cmean["score_reconstruction"])
            win["traj"].append(cmean["score_trajectory_alignment"])
            logger.info(f"  [accum {step % accum + 1}/{accum}] id={row.get('id')} reward={rewards.mean():.4f}")

            if not is_win_end:
                continue   # 窗口没攒满:不 step、不 log、不存档,继续下一个 prompt

            # ---- 窗口结束:一次优化器更新 ----
            update_idx = step // accum
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            optimizer.step()
            global_step += 1
            ema.step(trainable, global_step)

            def _wm(_k):  # 窗口内均值(忽略 nan)
                _v = [x for x in win[_k] if x == x]
                return float(np.mean(_v)) if _v else float("nan")

            logger.info(
                f"[update {update_idx}] loss_mean={_wm('loss'):.6f} "
                f"ratio_mean={_wm('ratio'):.6f} kl_mean={_wm('kl'):.6f} grad_norm={float(grad_norm):.4f} "
                f"reward_mean={_wm('reward'):.4f}  (累积 {accum} 题)"
            )
            logger.info(
                f"[comp {update_idx}] R3D={_wm('r3d'):.4f} gen={_wm('gen'):.4f} "
                f"meta={_wm('meta'):.4f} recon={_wm('recon'):.4f} traj={_wm('traj'):.4f}"
            )
            if torch.cuda.is_available():
                logger.info(
                    f"[mem] update {update_idx} peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
                    f"now={torch.cuda.memory_allocated()/1e9:.2f}GB"
                )

            # ---- metrics.csv(每次更新一行,step 列=更新序号)+ 每 N 次更新存档 ----
            if args.save_lora:
                import csv as _csv
                base = Path(args.save_lora); base.mkdir(parents=True, exist_ok=True)
                csv_path = base / "metrics.csv"
                _new = not csv_path.exists()
                with open(csv_path, "a", newline="") as _cf:
                    _w = _csv.writer(_cf)
                    if _new:
                        _w.writerow(["step", "reward_mean", "r3d_mean", "gen_mean",
                                     "meta_mean", "recon_mean", "traj_mean",
                                     "loss_mean", "ratio_mean", "grad_norm", "peak_mem_gb"])
                    _pk = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                    _w.writerow([update_idx, f"{_wm('reward'):.6f}",
                                 f"{_wm('r3d'):.6f}", f"{_wm('gen'):.6f}",
                                 f"{_wm('meta'):.6f}", f"{_wm('recon'):.6f}", f"{_wm('traj'):.6f}",
                                 f"{_wm('loss'):.6f}", f"{_wm('ratio'):.6f}",
                                 f"{float(grad_norm):.6f}", f"{_pk:.2f}"])
                if args.save_every and (update_idx + 1) % args.save_every == 0:
                    ck = base / f"step_{update_idx+1:06d}"; ck.mkdir(parents=True, exist_ok=True)
                    peft_model.save_pretrained(str(ck))
                    logger.info(f"[ckpt] update {update_idx+1} -> {ck}")
            for _k in win:
                win[_k].clear()   # 清空窗口,准备下一次更新

        # ---- 结束:保存最终 LoRA ----
        if args.save_lora:
            out_dir = Path(args.save_lora)
            out_dir.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(out_dir))
            logger.info(f"[save] LoRA -> {out_dir}")

        print("\n✅ P3 mock 走通:rollout→reward→advantage→单步GRPO loss→更新LoRA 全链路跑完。")

    finally:
        # 干净关闭 reward worker(避免进程退出挂住)
        try:
            reward.shutdown()
        except Exception as e:  # noqa: BLE001
            print(f"[reward] shutdown 异常(忽略): {e}")


if __name__ == "__main__":
    main()


# ============================================================================
# 服务器运行命令(sana env, 有 GPU + 本地权重 + World-R1 reward 后端):
#
#   conda activate sana
#   cd /data3/home/jxie/experiment/sana_WorldR1
#   source env_reward.sh                       # 设 ROOT / HF_HOME 等
#   W=$ROOT/SANA-WM_bidirectional
#
#   # 先核对 LoRA target_modules 真实层名(可选,排查 "Target modules not found"):
#   CUDA_VISIBLE_DEVICES=1 DISABLE_XFORMERS=1 python \
#     sana_grpo/train/train_sana_grpo.py \
#     --config $W/config.yaml --model_path $W/dit/sana_wm_1600m_720p.safetensors \
#     --manifest $ROOT/dataset_grpo/manifest_mock.jsonl --data_root $ROOT \
#     --print_lora_targets
#
#   # 正式 mock 走通(只 R_3D,G=4,3 step,短 clip):
#   CUDA_VISIBLE_DEVICES=1 DISABLE_XFORMERS=1 python \
#     sana_grpo/train/train_sana_grpo.py \
#     --config       $W/config.yaml \
#     --model_path   $W/dit/sana_wm_1600m_720p.safetensors \
#     --manifest     $ROOT/dataset_grpo/manifest_mock.jsonl \
#     --data_root    $ROOT \
#     --steps 3 --group 4 --num_frames 49 --sample_steps 20 \
#     --no-general
#
# OOM 退路:--group 2 / --num_frames 25 / --sample_steps 12;仍 OOM 再去掉 reward worker
# 同卡(改 --use-general 关、或把 reward 放到另一张卡 / HTTP 后端)。
# ============================================================================

"""P2b-lite:把 sde_step 对齐 Sana 真实采样那一行(flow_euler_sampler.py:179-186)。

P2a 验的是标准 scheduler.step(+v,无 per-token)。本测试补齐 Sana LTX 路径的三个真实细节:
  ① 速度符号 = -noise_pred         (line 180)
  ② per_token_timesteps(首帧钉 0) (line 183)
  ③ (b,fhw,c) 布局 + 首帧 mask     (line 180-188)

做法:随机 latents/noise_pred,分别走「真实 scheduler.step(那一行原样)」和「我们的 sde_step」,
在**非条件帧**上比较,应逐元素一致(<1e-4)。不需要 GPU / 不加载模型。

服务器(sana env)跑:
  python sana_grpo/sde/compare_realstep.py --config SANA-WM_bidirectional/config.yaml --num_steps 50
"""
import argparse, sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sde_step import sana_sde_step_with_logprob  # noqa: E402


def get_shift(config_path):
    if not config_path:
        return 9.8
    try:
        import yaml
        sch = yaml.safe_load(open(config_path, encoding="utf-8")).get("scheduler", {})
        return float(sch.get("inference_flow_shift", sch.get("flow_shift", 9.8)))
    except Exception:
        return 9.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--num_steps", type=int, default=50)
    ap.add_argument("--shift", type=float, default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    shift = args.shift if args.shift is not None else get_shift(args.config)

    from diffusers import FlowMatchEulerDiscreteScheduler
    sched = FlowMatchEulerDiscreteScheduler(shift=shift)
    sched.set_timesteps(args.num_steps, device=args.device)
    print(f"[cfg] flow_shift={shift} num_steps={args.num_steps}")

    # 先确认这个 diffusers 版本支持 per_token_timesteps(Sana 必需)
    import inspect
    if "per_token_timesteps" not in inspect.signature(sched.step).parameters:
        print("❌ 当前 diffusers 的 FlowMatchEulerDiscreteScheduler.step 不支持 per_token_timesteps。"
              "Sana 推理却用到它 —— 说明你跑推理的 diffusers 版本与此处不一致。"
              "请在 sana 环境里跑本脚本。")
        sys.exit(1)

    torch.manual_seed(0)
    B, C, F, H, W = 1, 128, 7, 22, 40          # 仿 Sana latent:128ch, 7 latent 帧
    latents = torch.randn(B, C, F, H, W, device=args.device)
    noise_pred = torch.randn(B, C, F, H, W, device=args.device)

    # 首帧条件(timestep 钉 0),与 LTXFlowEuler.sample 一致
    condition_mask = torch.zeros_like(latents)
    condition_mask[:, :, 0] = 1.0

    print("\n=== 真实 scheduler.step(-noise_pred, per_token) vs 我们的 sde_step(在非条件帧上)===")
    max_err = 0.0
    for i in [0, 1, 3, 5, 9]:
        t = sched.timesteps[i]
        timestep = t.expand(condition_mask.shape).float()
        timestep = torch.min(timestep, (1.0 - condition_mask) * 1000.0)

        # ---- 真实那一行(flow_euler_sampler.py:179-188 原样)----
        sched._step_index = i
        ref = sched.step(
            -noise_pred.reshape(B, C, -1).transpose(1, 2),   # b,fhw,c
            t,
            latents.reshape(B, C, -1).transpose(1, 2),       # b,fhw,c
            per_token_timesteps=timestep.reshape(B, C, -1)[:, 0],  # b,fhw
            return_dict=False,
        )[0].transpose(1, 2).reshape(latents.shape)
        denoise_mask = (t / 1000 - 1e-6) < (1.0 - condition_mask)
        ref_latents = torch.where(denoise_mask, ref, latents)

        # ---- 我们的 sde_step(确定性)----
        # 注意符号:LTX 用「翻转 dt(正)+ -noise_pred」的等价改写;我们用标准 dt(负),
        # 故等价于喂 +noise_pred。real_prev = sample + (sigma_next-sigma)·noise_pred。
        prev, logp, mean, std, coe = sana_sde_step_with_logprob(
            sched, noise_pred, t.expand(B), latents, step_index=i, determistic=True)
        ours_latents = torch.where(denoise_mask, prev, latents)

        # 只在非条件帧比较
        sel = denoise_mask
        err = (ref_latents[sel] - ours_latents[sel]).abs().max().item()
        max_err = max(max_err, err)
        print(f"  step {i:2d} (t={float(t):7.2f})  非条件帧 max|Δ|={err:.2e}  std={float(std):.4f}")

    ok1 = max_err < 1e-4
    print(f"  -> 最大误差 {max_err:.2e}  {'✅ PASS(符号/per-token/布局对齐)' if ok1 else '❌ FAIL'}")

    # logprob 在非条件帧上有限、可用
    print("\n=== 随机步 logprob 在非条件帧上应有限 ===")
    i = 5; t = sched.timesteps[i]
    prev, logp, mean, std, coe = sana_sde_step_with_logprob(
        sched, noise_pred, t.expand(B), latents, step_index=i, determistic=False)
    denoise_mask = (t / 1000 - 1e-6) < (1.0 - condition_mask)
    per_elem = (-((prev - mean) ** 2) / (2 * std**2) - torch.log(std)
                - 0.5 * torch.log(torch.tensor(2 * torch.pi)))
    masked_logp = per_elem[denoise_mask].mean()
    ok2 = torch.isfinite(masked_logp).item()
    print(f"  非条件帧 masked logprob = {float(masked_logp):.3f}  finite={ok2}  {'✅' if ok2 else '❌'}")

    print("\n================ 结论 ================")
    if ok1 and ok2:
        print("✅ sde_step 与 Sana 真实采样行对齐(符号+per-token+布局)。可以写 P2b 完整 rollout 接真模型。")
    else:
        print("❌ 有 FAIL,贴输出我对着 flow_euler_sampler.py 调。")
        sys.exit(1)


if __name__ == "__main__":
    main()

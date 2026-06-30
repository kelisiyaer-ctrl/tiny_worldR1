"""sana_sde_step_with_logprob —— GRPO 关键路径。

把 Sana flow-matching 的一步确定性 Euler 更新,改写成「可采样 + 可算高斯 log-prob」的 SDE 步。
数学形式直接移植自 Flow-GRPO(rectified-flow / SD3 风格),与具体模型无关,只依赖
scheduler 的 sigma 调度 + 预测速度 v。

注入对应:Sana/diffusion/scheduler/flow_euler_sampler.py:179-186 处 scheduler.step(...) 的替身。

⚠️ 符号约定(已用 compare_realstep.py 实测确认):本函数用【标准 dt = sigma_next - sigma(负)】,
   所以应喂 **+noise_pred**(DiT 原始输出),不要取负。
   原因:Sana 推理走 diffusers per_token 分支,它用「翻转 dt(正)+ model_output=-noise_pred」的
   等价改写;两次翻转抵消 → real_prev = sample + (sigma_next - sigma)·noise_pred。我们用标准 dt,
   故等价于 v = +noise_pred。确定性分支 x_prev = x + dt·v 与真实 scheduler.step 逐元素一致(<1e-4)。
"""
import math
import torch


def index_for_timestep(scheduler, timestep) -> int:
    """在 scheduler.timesteps 里定位当前 timestep 的下标。"""
    ts = scheduler.timesteps
    t = timestep
    if torch.is_tensor(t):
        t = t.flatten()[0]
    hits = (ts == t).nonzero()
    if hits.numel() == 0:
        # 容错:取最接近的
        return int(torch.argmin((ts - t).abs()).item())
    return int(hits[0].item())


def sana_sde_step_with_logprob(
    scheduler,
    model_output: torch.Tensor,   # 速度 v,(B,C,T,H,W),符号见模块 docstring
    timestep,                     # 标量或 (B,) 的 timestep
    sample: torch.Tensor,         # 当前 latent x_t,(B,C,T,H,W)
    *,
    step_index: int = None,       # 显式下标(优先);None 则按 timestep 匹配
    prev_sample: torch.Tensor = None,  # 训练时传「已采样的下一步」评分;rollout 时 None=现采
    determistic: bool = False,
    generator: torch.Generator = None,
    eps: float = 1e-6,
):
    """返回 (prev_sample, log_prob[B], prev_mean, std, coe[B])。

    - prev_mean:SDE 漂移均值
    - std:转移高斯标准差(标量张量)
    - coe:temporal gradient rectification 系数(训练时按 batch 现算 coe/mean(coe))
    """
    if step_index is None:
        step_index = index_for_timestep(scheduler, timestep)

    sigmas = scheduler.sigmas.to(device=sample.device, dtype=sample.dtype)
    sigma = sigmas[step_index]
    sigma_next = sigmas[step_index + 1]
    sigma_max = sigmas[0]
    sigma_min = sigmas[-1]
    sigma = sigma.clamp_min(eps)                 # 末步 sigma→0 会除零;训练步取自前段,安全

    dt = sigma_next - sigma                       # < 0
    std_dev_t = sigma_min + (sigma_max - sigma_min) * sigma

    prev_mean = (
        sample * (1.0 + std_dev_t**2 / (2.0 * sigma) * dt)
        + model_output * (1.0 + std_dev_t**2 * (1.0 - sigma) / (2.0 * sigma)) * dt
    )
    neg_dt = (-dt).clamp_min(eps)
    sqrt_neg_dt = torch.sqrt(neg_dt)
    std = std_dev_t * sqrt_neg_dt
    std = std.clamp_min(eps)

    if determistic:
        prev = sample + dt * model_output         # 纯 ODE,必须 == 原 scheduler.step
    elif prev_sample is None:
        noise = torch.randn(
            sample.shape, generator=generator, device=sample.device, dtype=sample.dtype
        )
        prev = prev_mean + std * noise
    else:
        prev = prev_sample

    # 对角高斯 log-prob,对非 batch 维取均值(与 flow_grpo 一致:mean 而非 sum)
    var = std**2
    log_prob = (
        -((prev - prev_mean) ** 2) / (2.0 * var)
        - torch.log(std)
        - 0.5 * math.log(2.0 * math.pi)
    )
    log_prob = log_prob.mean(dim=tuple(range(1, prev.ndim)))

    coe = 1.0 / (
        sqrt_neg_dt / std_dev_t
        + std_dev_t * sqrt_neg_dt * (1.0 - sigma) / (2.0 * sigma)
    )
    return prev, log_prob, prev_mean, std, coe

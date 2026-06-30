"""P2b-full:把 sana_sde_step_with_logprob 接进真实 Sana 采样,做 GRPO rollout。

`LTXFlowEulerGRPO` 继承 `LTXFlowEuler`(diffusion/scheduler/flow_euler_sampler.py:86),
逐行复刻父类 `sample` 的循环,只在一个随机选中的 step(`sampled_index`)把那一步的
`scheduler.step(...)`(确定性 ODE)换成 `sana_sde_step_with_logprob(...)`(可采样 + 可算
log-prob 的 SDE 步)。其余步走父类原生确定性 step,保证输出 ≈ 原生推理(视频不跑偏)。

关键约定(均来自 compare_realstep.py 已实测对齐):
  * 喂给 sde_step 的 `model_output = +noise_pred`(CFG 合并后、**未取负**的那个)。
    父类那一行用 `-noise_pred + per_token 翻转 dt`,等价于「标准 dt + 正 noise_pred」。
  * log-prob 只在**非条件帧**上算:`denoise_mask = (t/1000 - 1e-6) < (1 - condition_mask)`。
    条件帧 sigma=0 → std clamp 后仍会让 per-element logprob 失真,必须排除。
  * `condition_mask` 的构造与父类 sample 完全一致(从 model_kwargs.data_info.condition_frame_info)。
"""
import os
from dataclasses import dataclass, field

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps
from tqdm import tqdm

from diffusion.scheduler.flow_euler_sampler import LTXFlowEuler

# sde_step.py 与本文件在 sana_grpo/ 包内,但 sana_grpo 通常不是已安装包。
# 用相对于本文件的路径导入,避免依赖 sys.path 里有 sana_grpo 根。
import sys
from pathlib import Path

_SDE_DIR = Path(__file__).resolve().parent.parent / "sde"
if str(_SDE_DIR) not in sys.path:
    sys.path.insert(0, str(_SDE_DIR))
from sde_step import sana_sde_step_with_logprob  # noqa: E402


@dataclass
class SDERecord:
    """单步 SDE 注入的全部 rollout 信息,供 GRPO 训练时重算 log-prob / 算 advantage。"""

    step_index: int                    # 注入步在 scheduler.timesteps 里的下标
    t: torch.Tensor                    # 该步的标量 timestep(scheduler.timesteps[i])
    lat_before: torch.Tensor           # step 前的 latent x_t (1,C,F,H,W),已 detach+clone
    lat_after: torch.Tensor            # SDE 采样得到的 step 后 latent x_{t-1}(未过首帧 mask)
    logp: torch.Tensor                 # 标量:非条件帧上的 masked gaussian log-prob(rollout 时)
    coe: torch.Tensor                  # temporal gradient rectification 系数(sde_step 返回)
    std: torch.Tensor                  # 转移高斯 std(标量)
    condition_mask: torch.Tensor       # (1,C,F,H,W) 条件帧 mask,recompute 时重建 denoise_mask 用
    denoise_mask: torch.Tensor         # (1,C,F,H,W) bool,非条件帧 = True


def _masked_logprob(prev, prev_mean, std, denoise_mask):
    """只在 denoise_mask(非条件帧)上算对角高斯 per-element log-prob 的均值(标量)。

    与 sde_step 内部公式一致,但这里手动算是为了能 **mask 到非条件帧**:
    sde_step 返回的 log_prob 是对**全部**元素取均值(含条件帧),条件帧 sigma→0
    会污染结果,所以训练/重算都用这个 masked 版本。
    """
    import math

    var = std ** 2
    per_elem = (
        -((prev - prev_mean) ** 2) / (2.0 * var)
        - torch.log(std)
        - 0.5 * math.log(2.0 * math.pi)
    )
    return per_elem[denoise_mask].mean()


class LTXFlowEulerGRPO(LTXFlowEuler):
    """LTXFlowEuler + 单步 SDE 注入 + log-prob 记录。

    用法(monkeypatch):
        import inference_video_scripts.wm.inference_sana_wm as M
        from sana_grpo.pipeline.rollout_logprob import LTXFlowEulerGRPO
        LTXFlowEulerGRPO.sampled_index = 5            # 选哪一步注入 SDE
        M.LTXFlowEuler = LTXFlowEulerGRPO             # _dispatch_solver 走全局名解析
        ... pipeline.generate(...) ...
        rec = M.LTXFlowEuler.last_instance.records[0] # 取这次 rollout 的记录

    `last_instance` 让外部测试拿到 generate 内部 new 出来的采样器实例
    (`_dispatch_solver` 不会把实例存到 pipeline 上)。
    """

    # 默认注入步;测试可在 class 上覆盖,或 __init__ 后改 self.sampled_index。
    sampled_index: int = 5
    # 最近一次 new 出来的实例(供 monkeypatch 后取 records)。
    last_instance: "LTXFlowEulerGRPO" = None

    def __init__(self, *args, **kwargs):
        # 允许通过 kwargs 传 sampled_index;否则用 class 属性。
        sampled_index = kwargs.pop("sampled_index", None)
        super().__init__(*args, **kwargs)
        if sampled_index is not None:
            self.sampled_index = sampled_index
        self.records = []
        type(self).last_instance = self

    # ---------------- 公共:复刻父类的一步模型前向 + CFG 合并 ----------------

    def _forward_noise_pred(self, latents, condition_mask, prompt_embeds, t, do_cfg):
        """复刻父类 sample 循环里 line 149-171 的「前向 + CFG 合并」。

        返回 (noise_pred_merged, timestep_single)。
        noise_pred_merged: CFG 合并后的 +noise_pred(单 batch,1,C,F,H,W),即喂 sde_step 的 v。
        timestep_single:   单 batch 的 per-token timestep(已对条件帧钉 0),sde 不用,debug 备查。
        """
        condition_mask_input = torch.cat([condition_mask] * 2) if do_cfg else condition_mask
        latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
        timestep = t.expand(condition_mask_input.shape).float()
        timestep = torch.min(timestep, (1 - condition_mask_input) * 1000.0)

        noise_pred = self.model(
            latent_model_input,
            timestep[:, :1, :, 0, 0],  # b,c,f,h,w -> b,1,f
            prompt_embeds,
            **self.model_kwargs,
        )
        if isinstance(noise_pred, Transformer2DModelOutput):
            noise_pred = noise_pred[0]

        if do_cfg:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.cfg_scale * (noise_pred_text - noise_pred_uncond)
            timestep = timestep.chunk(2)[0]
        return noise_pred, timestep

    def _deterministic_step(self, noise_pred, latents, condition_mask, t):
        """复刻父类 line 173-191 的确定性 scheduler.step + 首帧 mask。逐元素 == 原生推理。"""
        latents_dtype = latents.dtype
        latents_shape = latents.shape
        batch_size, num_latent_channels, num_frames, height, width = latents_shape

        denoised_latents = self.scheduler.step(
            -noise_pred.reshape(batch_size, num_latent_channels, -1).transpose(1, 2),
            t,
            latents.reshape(batch_size, num_latent_channels, -1).transpose(1, 2),
            per_token_timesteps=self._per_token_timestep(condition_mask, t).reshape(
                batch_size, num_latent_channels, -1
            )[:, 0],
            return_dict=False,
        )[0]
        denoised_latents = denoised_latents.transpose(1, 2).reshape(latents_shape)
        tokens_to_denoise_mask = t / 1000 - 1e-6 < (1.0 - condition_mask)
        latents = torch.where(tokens_to_denoise_mask, denoised_latents, latents)
        if latents.dtype != latents_dtype:
            latents = latents.to(latents_dtype)
        return latents

    @staticmethod
    def _per_token_timestep(condition_mask, t):
        """单 batch 的 per-token timestep(条件帧钉 0),与父类 line 153-154 同公式。"""
        timestep = t.expand(condition_mask.shape).float()
        return torch.min(timestep, (1 - condition_mask) * 1000.0)

    # ---------------- override sample ----------------

    def sample(self, latents, steps=28, generator=None, sampled_index=None):
        """逐行复刻父类 sample,只在 i == sampled_index 注入 SDE。"""
        if sampled_index is None:
            sampled_index = self.sampled_index

        device = self.condition.device
        timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, steps, device, None)
        do_cfg = self.cfg_scale > 1

        condition_frame_info = self.model_kwargs["data_info"].pop("condition_frame_info", {})
        condition_mask = torch.zeros_like(latents)  # 1,C,F,H,W
        image_cond_noise_scale = 0.0
        for frame_idx, frame_weight in condition_frame_info.items():
            condition_mask[:, :, frame_idx] = 1
            image_cond_noise_scale = max(image_cond_noise_scale, frame_weight)

        prompt_embeds = self.condition
        if do_cfg:
            prompt_embeds = torch.cat([self.uncondition, self.condition], dim=0)

        init_latents = latents.clone()

        for i, t in tqdm(list(enumerate(timesteps)), disable=os.getenv("DPM_TQDM", "False") == "True"):
            if image_cond_noise_scale > 0:
                latents = self.add_noise_to_image_conditioning_latents(
                    t / 1000.0, init_latents, latents, image_cond_noise_scale, condition_mask, generator
                )

            noise_pred, _ = self._forward_noise_pred(latents, condition_mask, prompt_embeds, t, do_cfg)

            if i == sampled_index:
                # ---- SDE 注入步 ----
                # v = +noise_pred(CFG 合并后,未取负)。见模块 docstring。
                v = noise_pred
                lat_before = latents
                prev, logp_full, prev_mean, std, coe = sana_sde_step_with_logprob(
                    self.scheduler,
                    v,
                    t.expand(latents.shape[0]),
                    latents,
                    step_index=i,
                    prev_sample=None,        # rollout:现采
                    determistic=False,
                    generator=generator,
                )
                # masked 到非条件帧的 log-prob(条件帧 sigma→0 必须排除)
                denoise_mask = (t / 1000 - 1e-6) < (1.0 - condition_mask)
                logp = _masked_logprob(prev, prev_mean, std, denoise_mask)

                self.records.append(
                    SDERecord(
                        step_index=i,
                        t=t.detach().clone(),
                        lat_before=lat_before.detach().clone(),
                        lat_after=prev.detach().clone(),
                        logp=logp.detach().clone(),
                        coe=coe.detach().clone(),
                        std=std.detach().clone(),
                        condition_mask=condition_mask.detach().clone(),
                        denoise_mask=denoise_mask.detach().clone(),
                    )
                )

                # 用 SDE 采到的 prev 经首帧 mask 更新 latents(条件帧保持干净)。
                latents_dtype = latents.dtype
                latents = torch.where(denoise_mask, prev, latents)
                if latents.dtype != latents_dtype:
                    latents = latents.to(latents_dtype)
            else:
                # ---- 其余步:与父类一致(确定性 step + mask)----
                latents = self._deterministic_step(noise_pred, latents, condition_mask, t)

        return latents

    # ---------------- 训练时重算 log-prob ----------------

    def recompute_logprob(self, record: SDERecord):
        """用 record.lat_before 在 record.t 重跑一次模型前向(同 CFG),把
        record.lat_after 当「已采样的下一步」评分,返回非条件帧上的 masked log-prob(标量)。

        训练/推理一致性测试:exp(recompute - rollout) 应 ≈ 1(模型前向确定性)。
        注意:这里必须重建 prompt_embeds / condition_mask_input —— 它们在 sample() 里是局部量。
        """
        do_cfg = self.cfg_scale > 1
        prompt_embeds = self.condition
        if do_cfg:
            prompt_embeds = torch.cat([self.uncondition, self.condition], dim=0)

        lat_before = record.lat_before
        condition_mask = record.condition_mask
        t = record.t

        noise_pred, _ = self._forward_noise_pred(lat_before, condition_mask, prompt_embeds, t, do_cfg)
        v = noise_pred  # +noise_pred,与 rollout 同

        # 传 prev_sample = lat_after 来评分(不再采样),拿到 prev_mean/std。
        prev, logp_full, prev_mean, std, coe = sana_sde_step_with_logprob(
            self.scheduler,
            v,
            t.expand(lat_before.shape[0]),
            lat_before,
            step_index=record.step_index,
            prev_sample=record.lat_after,
            determistic=False,
            generator=None,
        )
        logp_new = _masked_logprob(prev, prev_mean, std, record.denoise_mask)
        return logp_new

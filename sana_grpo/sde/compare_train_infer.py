"""P2a 验收测试:证明 sana_sde_step_with_logprob 数学正确。

两项检查:
  (1) 确定性等价:determistic=True 的输出必须与原 scheduler.step 逐元素一致(<1e-4)。
      —— 这是「SDE 包装没破坏底层 flow-matching」的硬证据。
  (2) 随机一致:对同一步随机采样 N 次,均值 ≈ prev_mean,std ≈ 返回的 std。
      —— 这是「采样分布 = 我们写的高斯」的证据,log-prob 才有意义。

在服务器(sana 环境)跑:
  cd /data3/home/jxie/experiment/sana_WorldR1
  python sana_grpo/sde/compare_train_infer.py \
      --config SANA-WM_bidirectional/config.yaml --num_steps 50

不传 --config 也行,会用默认 shift。纯 CPU 几秒,不需要 GPU/权重。
"""
import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sde_step import sana_sde_step_with_logprob  # noqa: E402


def get_shift(config_path):
    if not config_path:
        return 9.8
    try:
        import yaml
        cfg = yaml.safe_load(open(config_path, encoding="utf-8"))
        sch = cfg.get("scheduler", {})
        return float(sch.get("inference_flow_shift", sch.get("flow_shift", 9.8)))
    except Exception as e:
        print(f"[warn] 读 config 失败({e}),用默认 shift=9.8")
        return 9.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Sana config.yaml(取 inference_flow_shift)")
    ap.add_argument("--num_steps", type=int, default=50)
    ap.add_argument("--shift", type=float, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--N", type=int, default=4000, help="随机采样次数(检查均值)")
    args = ap.parse_args()

    shift = args.shift if args.shift is not None else get_shift(args.config)
    print(f"[cfg] flow_shift={shift}  num_steps={args.num_steps}  device={args.device}")

    from diffusers import FlowMatchEulerDiscreteScheduler
    sched = FlowMatchEulerDiscreteScheduler(shift=shift)
    sched.set_timesteps(args.num_steps, device=args.device)

    torch.manual_seed(0)
    # 小张量即可验证数学(形状仿 Sana latent: 128ch, 短 clip)
    B, C, T, H, W = 2, 128, 7, 22, 40
    x = torch.randn(B, C, T, H, W, device=args.device)
    v = torch.randn(B, C, T, H, W, device=args.device)

    # ---------- 检查(1):确定性等价 ----------
    print("\n=== (1) 确定性 SDE 步 vs 原 scheduler.step ===")
    test_indices = [0, 1, 3, 5, 9]
    max_err_all = 0.0
    for i in test_indices:
        t = sched.timesteps[i]
        # 对齐原 scheduler 的内部步下标
        sched._step_index = i
        ref = sched.step(v, t, x, return_dict=False)[0]
        prev, logp, mean, std, coe = sana_sde_step_with_logprob(
            sched, v, t.expand(B), x, step_index=i, determistic=True
        )
        err = (ref - prev).abs().max().item()
        max_err_all = max(max_err_all, err)
        print(f"  step {i:2d} (t={float(t):7.2f})  max|Δ|={err:.2e}  "
              f"std={float(std):.4f}  coe={float(coe.mean()):.4f}  logp(det)={float(logp.mean()):.2f}")
    ok1 = max_err_all < 1e-4
    print(f"  -> 最大误差 {max_err_all:.2e}  {'✅ PASS' if ok1 else '❌ FAIL(符号/调度对不上)'}")

    # ---------- 检查(2):随机采样的均值/方差 ----------
    print(f"\n=== (2) 随机步采样 N={args.N} 次,均值/std 应吻合 ===")
    i = 5
    t = sched.timesteps[i]
    _, _, mean, std, _ = sana_sde_step_with_logprob(
        sched, v, t.expand(B), x, step_index=i, determistic=False
    )
    g = torch.Generator(device=args.device).manual_seed(123)
    acc = torch.zeros_like(x)
    acc2 = torch.zeros_like(x)
    for _ in range(args.N):
        prev, _, _, _, _ = sana_sde_step_with_logprob(
            sched, v, t.expand(B), x, step_index=i, determistic=False, generator=g
        )
        acc += prev
        acc2 += prev**2
    emp_mean = acc / args.N
    emp_std = (acc2 / args.N - emp_mean**2).clamp_min(0).sqrt()
    mean_err = (emp_mean - mean).abs().mean().item()
    std_err = (emp_std.mean() - std).abs().item()
    # 容差 ~ std/sqrt(N) 量级
    tol_mean = 5.0 * float(std) / math.sqrt(args.N)
    ok2 = mean_err < tol_mean and std_err < 0.05 * float(std) + 1e-3
    print(f"  经验均值偏差={mean_err:.2e} (容差≈{tol_mean:.2e}) | "
          f"经验std={float(emp_std.mean()):.4f} vs 解析std={float(std):.4f}")
    print(f"  -> {'✅ PASS' if ok2 else '❌ FAIL'}")

    print("\n================ 结论 ================")
    if ok1 and ok2:
        print("✅ sde_step 数学正确,可以进 P2b(rollout pipeline)。")
    else:
        print("❌ 有 FAIL。先查:① model_output 符号(LTX 喂的是 -noise_pred);"
              "② Sana 用的 scheduler 是否真是 FlowMatchEulerDiscreteScheduler;"
              "③ sigma 下标对齐(scheduler._step_index)。把本脚本输出贴回来一起看。")
        sys.exit(1)


if __name__ == "__main__":
    main()

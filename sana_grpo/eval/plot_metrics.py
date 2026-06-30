#!/usr/bin/env python3
"""画训练 reward/loss/grad 曲线(读 train 写的 metrics.csv)。
用法: python sana_grpo/eval/plot_metrics.py --csv logs/lora_grpo_v1/metrics.csv --out logs/lora_grpo_v1/curve.png
"""
import argparse, csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    if not rows:
        raise SystemExit("metrics.csv 为空")
    step = [int(r["step"]) for r in rows]
    cols = ["reward_mean", "r3d_mean", "gen_mean", "meta_mean", "recon_mean",
            "traj_mean", "loss_mean", "grad_norm"]
    data = {c: [float(r[c]) for r in rows] for c in cols if c in rows[0]}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(data)
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.4 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, (c, v) in zip(axes, data.items()):
        ax.plot(step, v, marker=".", ms=3, lw=1)
        ax.set_ylabel(c); ax.grid(alpha=0.3)
    axes[-1].set_xlabel("step")
    axes[0].set_title(f"GRPO training curves ({len(rows)} steps)")
    out = args.out or str(Path(args.csv).with_suffix(".png"))
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"saved -> {out}")
    # 趋势打印:total + 关键分量(recon/meta 是防 reward-hacking 的核心信号)
    def trend(name):
        v = data.get(name, [])
        if len(v) >= 2:
            print(f"  {name:12s} first={v[0]:.4f}  last={v[-1]:.4f}  max={max(v):.4f}  "
                  f"Δ={v[-1]-v[0]:+.4f}")
    print(f"\n趋势({len(rows)} steps):")
    for c in ("reward_mean", "r3d_mean", "recon_mean", "meta_mean", "traj_mean", "gen_mean"):
        trend(c)
    print("  注:total/R3D 涨但 recon/meta 不涨 → 可能 reward hacking,需看视频确认。")


if __name__ == "__main__":
    main()

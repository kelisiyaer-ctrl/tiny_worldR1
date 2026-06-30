#!/usr/bin/env python3
"""长跑实时监控:读 metrics.csv,打印 dashboard + 健康检查,每 --interval 秒刷新。
用法: python sana_grpo/eval/monitor.py --csv logs/lora_grpo_v1/metrics.csv
      python sana_grpo/eval/monitor.py --csv ... --once   # 只打一次
"""
import argparse, csv, math, os, time
from pathlib import Path


def load(p):
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def series(rows, k):
    out = []
    for r in rows:
        v = r.get(k, "")
        if v not in ("", "nan"):
            try:
                out.append(float(v))
            except ValueError:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    p = Path(args.csv)

    while True:
        rows = load(p)
        if not args.once:
            os.system("clear")
        print(f"=== GRPO 监控 {time.strftime('%H:%M:%S')}  {p} ===")
        if not rows:
            print("等 metrics.csv …(训练还没写第一步)")
        else:
            last = rows[-1]
            def f(k):
                v = last.get(k, "")
                try:
                    return float(v)
                except (ValueError, TypeError):
                    return float("nan")
            print(f"step={last.get('step')}   已记录 {len(rows)} 步")
            print(f"  reward={f('reward_mean'):.4f}  R3D={f('r3d_mean'):.4f}  gen={f('gen_mean'):.4f}")
            print(f"  meta={f('meta_mean'):.4f}  recon={f('recon_mean'):.4f}  traj={f('traj_mean'):.4f}")
            print(f"  loss={f('loss_mean'):.4f}  grad={f('grad_norm'):.4f}  peak_mem={f('peak_mem_gb'):.1f}G")
            rm = series(rows, "reward_mean")
            if len(rm) >= 2:
                print(f"  reward 趋势: first={rm[0]:.3f} last={rm[-1]:.3f} max={max(rm):.3f} Δ={rm[-1]-rm[0]:+.3f}")

            # ---- 健康检查 ----
            warns = []
            if math.isnan(f("grad_norm")) or math.isnan(f("loss_mean")):
                warns.append("⚠️ grad/loss = nan!")
            if rm and rm[-1] < max(rm) * 0.7:
                warns.append("⚠️ reward 从峰值跌 >30%(疑似 collapse)")
            age = time.time() - p.stat().st_mtime
            if age > 900:
                warns.append(f"⚠️ metrics {int(age//60)} 分钟没更新(训练卡住/挂了?)")
            rc, mt = series(rows, "recon_mean"), series(rows, "meta_mean")
            if len(rm) >= 20 and rm[-1] > rm[0] and rc and rc[-1] <= rc[0] and mt and mt[-1] <= mt[0]:
                warns.append("⚠️ total 涨但 recon/meta 没涨 → 疑似 reward hacking,看视频确认")
            print("\n健康: " + (" | ".join(warns) if warns else "✅ 正常"))
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""测 R_gen(HPSv2.1)是否真生效。
用法(服务器,general server 已起在 8090):
  python sana_grpo/reward/test_rgen.py
  python sana_grpo/reward/test_rgen.py --images a.png b.png c.png
判读:① hpsv2 直接调能打出真数(无报错);② server 对多张不同图返回的分数【各不相同】
      → R_gen 修好。若全是 0.5 / 报错 → 还没修好(多半 bpe 文件缺或 HPS 权重没下)。
"""
import argparse, glob, io, pickle, sys
from pathlib import Path

import requests
from PIL import Image

PROMPT = "a high quality, detailed, realistic photo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*", default=None, help="几张不同的图;默认自动取 dataset_grpo 里 4 张")
    ap.add_argument("--url", default="http://127.0.0.1:8090/", help="general reward server")
    args = ap.parse_args()

    # 默认取 4 张不同的真实图
    if not args.images:
        cands = sorted(glob.glob("dataset_grpo/images/train/*.png"))[:4] \
            or sorted(glob.glob("phase0/*/image.png"))[:4] \
            or sorted(glob.glob("dataset_grpo/images/dynamic/*.png"))[:4]
        args.images = cands
    if not args.images:
        sys.exit("没找到测试图,请用 --images 指定几张 .png")
    imgs = [Image.open(p).convert("RGB") for p in args.images]
    print(f"测试图 {len(imgs)} 张: {args.images}\n")

    # ---- ① 直接调 hpsv2(确认 bpe / 权重 OK)----
    print("== ① hpsv2 直接调 ==")
    try:
        import hpsv2
        for p, im in zip(args.images, imgs):
            s = hpsv2.score([im], PROMPT, hps_version="v2.1")
            print(f"  {Path(p).name}: {float(s[0]):.4f}")
        print("  ✅ hpsv2 能打分(无报错)")
    except Exception as e:
        print(f"  ❌ hpsv2 直接调失败: {type(e).__name__}: {e}")
        print("     → bpe 文件或 HPS 权重没就位,R_gen 不会生效。")

    # ---- ② 走 general server(训练实际用的路径)----
    print("\n== ② general server (8090) ==")
    def enc(im):
        b = io.BytesIO(); im.save(b, format="PNG"); return b.getvalue()
    payload = {"images": [enc(im) for im in imgs], "prompts": [PROMPT] * len(imgs)}
    try:
        sess = requests.Session(); sess.trust_env = False   # 绕过 http_proxy:127.0.0.1 不该走代理
        r = sess.post(args.url, data=pickle.dumps(payload), timeout=120)
        if r.status_code != 200:
            print(f"  ❌ server {r.status_code}: {r.text[:300]}"); return
        outs = pickle.loads(r.content)["outputs"]
        for p, s in zip(args.images, outs):
            print(f"  {Path(p).name}: {float(s):.4f}")
        uniq = len(set(round(float(x), 4) for x in outs))
        all_half = all(abs(float(x) - 0.5) < 1e-6 for x in outs)
        print()
        if all_half:
            print("  ❌ 全是 0.5 → R_gen 还坏(hpsv2 在 server 内被 except 兜底)。先修 hpsv2。")
        elif uniq == 1:
            print("  ⚠️ 分数相同但非 0.5 → 可疑,贴我看(可能图太像或又有兜底)。")
        else:
            print("  ✅ 分数各不相同 → R_gen 真生效!训练可带 --use-general。")
    except Exception as e:
        print(f"  ❌ 连 server 失败: {type(e).__name__}: {e}(general server 起了吗?)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""表 7：把各裁判的答案来源效应分解为「长度通道」和「残差」（补判后数据）。

方法（与正文一致）：
  effect_j   裁判 j 的 R-O 效应，按题配对（think 五组）
  slope_j    裁判 j 在格内对 log10(答案长度) 的回归斜率（40 个格内去均值）
  dL         R 格与 O 格的 log10 长度差
  neutral    中立裁判（qwen4 + kimi）的 effect 与 slope 均值
  channel_j  = (slope_j - slope_neutral) * dL
  residual_j = (effect_j - effect_neutral) - channel_j

不确定度：按题（group, sub, idx）bootstrap。
"""
import collections
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FEAT = os.path.join(REPO, "data", "style_features.csv")
JOUT = os.path.join(REPO, "data", "judge_outputs", "main_grid")

THINK = ["g1_think_official", "g2_think_t0", "g3_think_presence0", "g4_think_old", "g7_think_t06"]
CELLS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
JUDGES = ["deepseek-v4.1-flash-1017", "qwen3.8-max", "qwen4-max", "kimi-k3.1-pro"]
NEUTRAL = ["qwen4-max", "kimi-k3.1-pro"]
ANS_R = {"s0_or", "s0_rr", "s1_or", "s1_rr"}


def load():
    feat = {}
    with open(FEAT, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["mode"] != "think":
                continue
            feat[(r["group"], r["cell"], r["sub"], int(r["idx"]))] = float(r["n_char"])

    score = collections.defaultdict(dict)
    for g in THINK:
        for c in CELLS:
            p = os.path.join(JOUT, f"{g}_{c}.jsonl")
            if not os.path.exists(p):
                continue
            for line in open(p, encoding="utf-8", errors="replace"):
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if not d.get("dims"):
                    continue
                score[(g, c, d["sub"], int(d["idx"]))][d["judge"]] = d["dims"]["overall"]

    rows, qkeys = [], []
    qmap, qlist = {}, []
    for key, nchar in feat.items():
        m = score.get(key)
        if not m:
            continue
        g, c, sub, idx = key
        y = [m.get(j, np.nan) for j in JUDGES]
        if all(np.isnan(v) for v in y):
            continue
        qk = (g, sub, idx)
        if qk not in qmap:
            qmap[qk] = len(qlist)
            qlist.append(qk)
        rows.append((qmap[qk], THINK.index(g) * 8 + CELLS.index(c), c in ANS_R,
                     np.log10(max(nchar, 1.0)), y))
    return rows, len(qlist)


def estimate(rows, qid, cid, isr, x, Y, wq):
    """wq: 每个题的 bootstrap 权重（多重数）。"""
    n = len(qid)
    nj = Y.shape[1]
    w = wq[qid]

    # effect：按题配对
    cnt = np.bincount(qid, weights=w, minlength=len(wq))
    eff = np.zeros(nj)
    for j in range(nj):
        y = Y[:, j]
        ok = ~np.isnan(y)
        m_r = np.bincount(qid[ok & isr], weights=(w * y)[ok & isr], minlength=len(wq))
        n_r = np.bincount(qid[ok & isr], weights=w[ok & isr], minlength=len(wq))
        m_o = np.bincount(qid[ok & ~isr], weights=(w * y)[ok & ~isr], minlength=len(wq))
        n_o = np.bincount(qid[ok & ~isr], weights=w[ok & ~isr], minlength=len(wq))
        good = (n_r > 0) & (n_o > 0)
        if good.sum() < 30:
            eff[j] = np.nan
        else:
            eff[j] = np.sum(wq[good] * (m_r[good] / n_r[good] - m_o[good] / n_o[good])) / np.sum(wq[good])

    # 格内去均值的斜率
    nc = cid.max() + 1
    slope = np.zeros(nj)
    wc = np.bincount(cid, weights=w, minlength=nc)
    xm = np.bincount(cid, weights=w * x, minlength=nc) / np.maximum(wc, 1e-9)
    xd = x - xm[cid]
    for j in range(nj):
        y = Y[:, j]
        ok = ~np.isnan(y)
        ym = np.bincount(cid[ok], weights=(w * y)[ok], minlength=nc) / np.maximum(
            np.bincount(cid[ok], weights=w[ok], minlength=nc), 1e-9)
        yd = y - ym[cid]
        num = np.sum(w[ok] * xd[ok] * yd[ok])
        den = np.sum(w[ok] * xd[ok] ** 2)
        slope[j] = num / den if den > 0 else np.nan

    # dL：R 行与 O 行的 log10 长度均值差
    dL = np.sum(w[isr] * x[isr]) / np.sum(w[isr]) - np.sum(w[~isr] * x[~isr]) / np.sum(w[~isr])
    return eff, slope, dL


def main():
    rows, nq = load()
    qid = np.array([r[0] for r in rows])
    cid = np.array([r[1] for r in rows])
    isr = np.array([r[2] for r in rows])
    x = np.array([r[3] for r in rows])
    Y = np.array([r[4] for r in rows], dtype=float)
    print(f"行数 {len(rows)}，题目 {nq}")

    wq = np.ones(nq)
    eff, slope, dL = estimate(rows, qid, cid, isr, x, Y, wq)
    ni = [JUDGES.index(j) for j in NEUTRAL]
    eff_n = np.mean(eff[ni])
    slope_n = np.mean(slope[ni])
    channel = (slope - slope_n) * dL
    resid = (eff - eff_n) - channel

    B = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(B):
        pick = rng.integers(0, nq, nq)
        w = np.bincount(pick, minlength=nq).astype(float)
        e, s, d = estimate(rows, qid, cid, isr, x, Y, w)
        if np.isnan(e).any():
            continue
        en, sn = np.mean(e[ni]), np.mean(s[ni])
        boots.append((e - en) - (s - sn) * d)
    boots = np.array(boots)
    lo = np.percentile(boots, 2.5, axis=0)
    hi = np.percentile(boots, 97.5, axis=0)

    print(f"\ndL = {dL:.4f}  (长度倍数 {10**dL:.2f}x)")
    print(f"中立裁判：effect {eff_n:+.3f}  slope {slope_n:+.3f}\n")
    print("%-28s %8s %8s %8s %10s" % ("judge", "effect", "slope", "channel", "residual [95% CI]"))
    for j, name in enumerate(JUDGES):
        sig = "" if lo[j] <= 0 <= hi[j] else "  *"
        print("%-28s %+8.3f %+8.3f %+8.3f   %+.3f [%+.3f, %+.3f]%s"
              % (name, eff[j], slope[j], channel[j], resid[j], lo[j], hi[j], sig))
    print(f"\nbootstrap 次数 {len(boots)}")


if __name__ == "__main__":
    main()

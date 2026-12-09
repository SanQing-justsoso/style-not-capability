#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四个细维度（faithfulness / correctness / completeness / professionalism）
在 2x2x2 三个因子、两种解码模式下的主效应。

估计量与表 2 一致：按题（group, sub, idx）配对，先在模式内对条件求平均，
再取因子两个水平的均值差，最后对题目求平均。CI 用按题 bootstrap。

先用 overall 维度验证能复现表 2，再报告四个细维度。
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
JOUT = os.path.join(REPO, "data", "judge_outputs", "main_grid")

THINK = ["g1_think_official", "g2_think_t0", "g3_think_presence0", "g4_think_old", "g7_think_t06"]
NOTH = ["g5_nothink_general", "g6_nothink_reasoning", "g8_nothink_t0"]
CELLS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
JUDGES = ["deepseek-v4.1-flash-1017", "qwen3.8-max", "qwen4-max", "kimi-k3.1-pro"]
DIMS = ["faithfulness", "correctness", "completeness", "professionalism", "overall"]
# cell 形如 s0_ro：c[0]=s, c[1]=SFT 背景, c[3]=CoT 来源, c[4]=答案来源
FACTORS = {"SFT background": lambda c: c.startswith("s1"),
           "answer source": lambda c: c[4] == "r",
           "CoT source": lambda c: c[3] == "r"}


def load():
    recs = {}
    for g in THINK + NOTH:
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
                k = (g, c, d["judge"], d["sub"], d["idx"])
                if k in recs:
                    continue
                recs[k] = d["dims"]
    return recs


def build(recs):
    """返回按 (judge, mode, dim) 组织的题目级配对差。"""
    qmap, qlist = {}, []
    rows = []
    for (g, c, j, sub, idx), dims in recs.items():
        mode = "think" if g in THINK else "nothink"
        qk = (g, sub, idx)
        if qk not in qmap:
            qmap[qk] = len(qlist)
            qlist.append(qk)
        rows.append((qmap[qk], j, mode, c, [dims.get(d, np.nan) for d in DIMS]))
    return rows, len(qlist)


def effects(rows, nq, dim_index):
    """返回 {(judge, mode, factor): (effect, n_questions)}"""
    qid = np.array([r[0] for r in rows])
    judge = np.array([JUDGES.index(r[1]) for r in rows])
    mode = np.array([r[2] == "think" for r in rows])
    cell = [r[3] for r in rows]
    y = np.array([r[4][dim_index] for r in rows], dtype=float)

    out = {}
    for fname, f in FACTORS.items():
        lvl = np.array([1 if f(c) else 0 for c in cell])
        for ji, jname in enumerate(JUDGES):
            for mi, mname in ((True, "think"), (False, "nothink")):
                sel = (judge == ji) & (mode == mi) & ~np.isnan(y)
                qq, yy, ll = qid[sel], y[sel], lvl[sel]
                n1 = np.bincount(qq[ll == 1], minlength=nq)
                s1 = np.bincount(qq[ll == 1], weights=yy[ll == 1], minlength=nq)
                n0 = np.bincount(qq[ll == 0], minlength=nq)
                s0 = np.bincount(qq[ll == 0], weights=yy[ll == 0], minlength=nq)
                good = (n1 > 0) & (n0 > 0)
                d = np.zeros(nq)
                d[good] = s1[good] / n1[good] - s0[good] / n0[good]
                out[(jname, mname, fname)] = (float(d[good].mean()), int(good.sum()), d, good)
    return out


def boot_ci(d, good, B, rng):
    v = d[good]
    n = len(v)
    idx = rng.integers(0, n, (B, n))
    means = v[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    recs = load()
    rows, nq = build(recs)
    print(f"记录 {len(recs)}，题目 {nq}\n")

    rng = np.random.default_rng(0)
    for di, dim in enumerate(DIMS):
        res = effects(rows, nq, di)
        print(f"=== {dim} ===")
        print("%-16s %-16s %s" % ("mode", "factor",
                                  "  ".join("%-14s" % j.split("-")[0] for j in JUDGES)))
        for mname in ("think", "nothink"):
            for fname in FACTORS:
                cells = []
                for jname in JUDGES:
                    e, n, d, good = res[(jname, mname, fname)]
                    lo, hi = boot_ci(d, good, B, rng)
                    cells.append("%+.3f (%.3f)" % (e, (hi - lo) / 2))
                print("%-16s %-16s %s" % (mname, fname, "  ".join("%-14s" % c for c in cells)))
        print()


if __name__ == "__main__":
    main()

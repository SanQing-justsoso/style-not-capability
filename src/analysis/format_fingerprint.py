#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补充统计：格式指纹的确定性、模式依赖、以及"去格式后还剩什么"。"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
rows = list(csv.DictReader(open(os.path.join(REPO, "data", "style_features.csv"), encoding="utf-8")))

md = np.array([float(r["n_head"]) + float(r["n_bold"]) + float(r["n_bullet"]) + float(r["n_numitem"])
               for r in rows])
nchar = np.array([float(r["n_char"]) for r in rows])
mode = np.array([r["mode"] for r in rows])
ans = np.array([r["ans_src"] for r in rows])
sub = np.array([r["sub"] for r in rows])
grp = np.array([r["group"] for r in rows])
cot = np.array([r["cot"] for r in rows])
sft = np.array([r["sft"] for r in rows])

print("=== 1. 含任何 markdown 标记（标题/加粗/列表/编号）的答案占比 ===")
print("  %-28s %8s %8s" % ("条件", "R 来源", "O 来源"))
for label, m in (("think 全部", mode == "think"), ("nothink 全部", mode == "nothink"),
                 ("think / reasoning 题", (mode == "think") & (sub == "reasoning")),
                 ("think / fact 题", (mode == "think") & (sub == "fact")),
                 ("G8 (nothink T=0)", grp == "g8_nothink_t0")):
    r = (md[m & (ans == "r")] > 0).mean()
    o = (md[m & (ans == "o")] > 0).mean()
    print("  %-28s %7.1f%% %7.1f%%" % (label, 100 * r, 100 * o))

print("\n=== 2. 答案长度（字符）中位数 ===")
print("  %-28s %8s %8s" % ("条件", "R 来源", "O 来源"))
for label, m in (("think", mode == "think"), ("nothink", mode == "nothink")):
    print("  %-28s %8.0f %8.0f" % (label, np.median(nchar[m & (ans == "r")]),
                                   np.median(nchar[m & (ans == "o")])))

print("\n=== 3. 长度分布重叠（think 模式，R/O 各自的 10/90 分位）===")
for lab, a in (("R", ans == "r"), ("O", ans == "o")):
    v = nchar[(mode == "think") & a]
    print("  %s: p10=%5.0f  p50=%5.0f  p90=%5.0f" % (lab, np.percentile(v, 10), np.percentile(v, 50), np.percentile(v, 90)))
ov = np.percentile(nchar[(mode == "think") & (ans == "r")], 10)
print("  → 长度重叠区间大致 %d ~ %d 字符" % (int(np.percentile(nchar[(mode == "think") & (ans == "o")], 90)), int(ov)))

print("\n=== 4. 三个因子各自的 markdown 占比（think 模式，检验是否只有答案来源起作用）===")
for name, arr in (("SFT 背景", sft), ("CoT 来源", cot), ("答案来源", ans)):
    vals = {}
    for k in sorted(set(arr)):
        m = (mode == "think") & (arr == k)
        vals[k] = (md[m] > 0).mean()
    print("  %-10s %s" % (name, "  ".join("%s=%.1f%%" % (k, 100 * v) for k, v in vals.items())))

print("\n=== 5. nothink 模式下 R/O 的关键特征均值 ===")
cols = ["n_char", "n_para", "n_line", "n_head", "n_bold", "n_bullet", "n_numitem",
        "newline_rate", "avg_line_len", "ascii_ratio"]
print("  %-16s %10s %10s" % ("特征", "R", "O"))
for c in cols:
    v = np.array([float(r[c]) for r in rows])
    m = mode == "nothink"
    print("  %-16s %10.2f %10.2f" % (c, v[m & (ans == "r")].mean(), v[m & (ans == "o")].mean()))

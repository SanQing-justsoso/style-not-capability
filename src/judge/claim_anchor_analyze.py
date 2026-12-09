#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分析 correctness 锚点：逐条事实陈述的支撑率，R 答案 vs O 答案。"""
import json, math, collections, sys

OUT = "./data/claim_anchor_out.jsonl"
rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
rows = [r for r in rows if r.get("n_claims") is not None]
print("有效记录 %d / %d" % (len(rows), sum(1 for _ in open(OUT, encoding="utf-8"))))

D = collections.defaultdict(dict)
for r in rows:
    D[(r["verifier"], r["fmt"], r["idx"])][r["cell"]] = (r["n_claims"], r["n_supported"])

for v in sorted({r["verifier"] for r in rows}):
    for fmt in ("asis", "demd"):
        ds_ratio, ds_n, ro, rr = [], [], [], []
        for (vv, ff, i), m in D.items():
            if vv != v or ff != fmt: continue
            if "s0_oo" not in m or "s0_or" not in m: continue
            co, so = m["s0_oo"]; cr, sr = m["s0_or"]
            if co == 0 or cr == 0: continue
            ro.append(so/co); rr.append(sr/cr)
            ds_ratio.append(sr/cr - so/co); ds_n.append(cr - co)
        if not ds_ratio: continue
        n = len(ds_ratio)
        def ci(x):
            mu = sum(x)/n; var = sum((t-mu)**2 for t in x)/(n-1) if n > 1 else 0
            return mu, 1.96*math.sqrt(var/n)
        mr, cr_ = ci(ds_ratio); mn, cn = ci(ds_n)
        print("%-12s %-5s n=%3d | 支撑率 O %.3f  R %.3f  差 %+.3f ± %.3f | 陈述数 O %.1f  R %.1f  差 %+.1f ± %.1f"
              % (v, fmt, n, sum(ro)/n, sum(rr)/n, mr, cr_,
                 sum(m["s0_oo"][0] for (vv,ff,i),m in D.items() if vv==v and ff==fmt and "s0_oo" in m)/n,
                 sum(m["s0_or"][0] for (vv,ff,i),m in D.items() if vv==v and ff==fmt and "s0_or" in m)/n,
                 mn, cn))

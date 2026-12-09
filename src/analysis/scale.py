import json, os, collections, statistics
JOUT="data/judge_outputs/main_grid"
JUDGES=["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max","kimi-k3.1-pro"]
G=["g5_nothink_general","g6_nothink_reasoning","g1_think_official","g2_think_t0",
   "g3_think_presence0","g4_think_old","g7_think_t06","g8_nothink_t0"]
C=["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
S=collections.defaultdict(dict)
for g in G:
    for c in C:
        p=f"{JOUT}/{g}_{c}.jsonl"
        if not os.path.exists(p): continue
        for l in open(p,encoding="utf-8",errors="replace"):
            try: d=json.loads(l)
            except: continue
            if not d.get("dims"): continue
            S[(g,c,d["sub"],d["idx"])][d["judge"]]=d["dims"]["overall"]
common=[k for k,m in S.items() if len(m)==4]
print("四裁判共同覆盖的条目:",len(common))
print("=== 同一条目上的裁判均值（量表不可移植）===")
means={}
for j in JUDGES:
    v=[S[k][j] for k in common]; means[j]=statistics.mean(v)
    print("  %-28s %.3f"%(j,means[j]))
print("  极差 %.3f"%(max(means.values())-min(means.values())))
print("=== 同一批条目上 S1-S0 效应的符号是否一致 ===")
for j in JUDGES:
    per=collections.defaultdict(lambda:([],[]))
    for (g,c,s,idx),m in S.items():
        if j not in m: continue
        (per[(g,idx)][0] if c.startswith("s1") else per[(g,idx)][1]).append(m[j])
    ds=[sum(a)/len(a)-sum(b)/len(b) for a,b in per.values() if a and b]
    m=statistics.mean(ds)
    print("  %-28s S1-S0 = %+.3f"%(j,m))

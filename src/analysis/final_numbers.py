import json, os, collections, math
JOUT="data/judge_outputs/main_grid"
THINK=["g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
NOTHINK=["g5_nothink_general","g6_nothink_reasoning","g8_nothink_t0"]
JUDGES=["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max","kimi-k3.1-pro"]
S=collections.defaultdict(dict)
for g in THINK+NOTHINK:
    for c in ["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]:
        p=f"{JOUT}/{g}_{c}.jsonl"
        if not os.path.exists(p): continue
        for l in open(p,encoding="utf-8",errors="replace"):
            try: d=json.loads(l)
            except: continue
            if not d.get("dims"): continue
            S[(g,c,d["sub"],d["idx"])][d["judge"]]=d["dims"]["overall"]
AX={"SFT":(["s1_oo","s1_ro","s1_or","s1_rr"],["s0_oo","s0_ro","s0_or","s0_rr"]),
    "Ans":(["s0_or","s0_rr","s1_or","s1_rr"],["s0_oo","s0_ro","s1_oo","s1_ro"]),
    "CoT":(["s0_ro","s0_rr","s1_ro","s1_rr"],["s0_oo","s0_or","s1_oo","s1_or"])}
def contrast(groups,sub,judge,A,B):
    per=collections.defaultdict(lambda:([],[]))
    for (g,c,s,idx),m in S.items():
        if g not in groups or judge not in m: continue
        if sub and s!=sub: continue
        (per[(g,s,idx)][0] if c in A else per[(g,s,idx)][1]).append(m[judge])
    ds=[sum(a)/len(a)-sum(b)/len(b) for a,b in per.values() if a and b]
    n=len(ds)
    if n<30: return None
    m=sum(ds)/n; v=sum((x-m)**2 for x in ds)/(n-1)
    return m,1.96*math.sqrt(v/n),n
print("=== 主效应（补判后，4 裁判，全 1000 题）===")
for lab,gs in (("THINK",THINK),("NOTHINK",NOTHINK)):
    for ax,(A,B) in AX.items():
        row=[]
        for j in JUDGES:
            r=contrast(gs,None,j,A,B)
            row.append("%+.3f (%.3f)"%(r[0],r[1]) if r else "n/a")
        print("  %-8s %-4s %s"%(lab,ax,"  ".join(row)))
print()
print("=== 题型分层（THINK）===")
for ax,(A,B) in AX.items():
    for sub in ("reasoning","fact"):
        row=[]
        for j in JUDGES:
            r=contrast(THINK,sub,j,A,B)
            row.append("%+.3f (%.3f)"%(r[0],r[1]) if r else "n/a")
        print("  %-4s %-9s %s"%(ax,sub,"  ".join(row)))

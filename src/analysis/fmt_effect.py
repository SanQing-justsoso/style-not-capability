import json, os, glob, collections, math
MAIN="data/judge_outputs/main_grid"
NORM="data/judge_outputs/formatnorm"
GROUPS=["g1_think_official","g3_think_presence0"]
JUDGES=["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max"]
def load(path):
    out=collections.defaultdict(dict)
    if not os.path.exists(path): return out
    for l in open(path,encoding="utf-8",errors="replace"):
        try: d=json.loads(l)
        except: continue
        if not d.get("dims"): continue
        out[d["judge"]][(d["sub"],d["idx"])]=d["dims"]["overall"]
    return out
S={}
for g in GROUPS:
    for c in ["s0_oo","s1_oo","s0_or","s1_or"]:
        S[(g,c,"main")]=load(f"{MAIN}/{g}_{c}.jsonl")
        S[(g,c,"norm")]=load(f"{NORM}/{g}_{c}.jsonl")
def eff(g,judge,cond):
    """R-O 效应：R 格用 cond 指定的判分，O 格一律用 main（去格式后一字不变）"""
    per=collections.defaultdict(lambda:([],[]))
    for c in ["s0_or","s1_or"]:
        for k,v in S[(g,c,cond)].get(judge,{}).items(): per[k][0].append(v)
    for c in ["s0_oo","s1_oo"]:
        for k,v in S[(g,c,"main")].get(judge,{}).items(): per[k][1].append(v)
    ds=[sum(a)/len(a)-sum(b)/len(b) for a,b in per.values() if a and b]
    n=len(ds)
    if n<30: return None
    m=sum(ds)/n; v=sum((x-m)**2 for x in ds)/(n-1)
    return m,1.96*math.sqrt(v/n),n
def pooled(gs,judge,cond):
    ds=[]
    for g in gs:
        per=collections.defaultdict(lambda:([],[]))
        for c in ["s0_or","s1_or"]:
            for k,v in S[(g,c,cond)].get(judge,{}).items(): per[(g,k)][0].append(v)
        for c in ["s0_oo","s1_oo"]:
            for k,v in S[(g,c,"main")].get(judge,{}).items(): per[(g,k)][1].append(v)
        ds += [sum(a)/len(a)-sum(b)/len(b) for a,b in per.values() if a and b]
    n=len(ds); m=sum(ds)/n; v=sum((x-m)**2 for x in ds)/(n-1)
    return m,1.96*math.sqrt(v/n),n
print("=== R−O 效应：去格式前 vs 去格式后（O 格复用原判分）===")
print("%-10s %-28s %-20s %-20s %-16s" % ("组","裁判","去格式前","去格式后","变化"))
for g in GROUPS:
    for j in JUDGES:
        a=eff(g,j,"main"); b=eff(g,j,"norm")
        if not a or not b: continue
        print("%-10s %-28s %+.3f±%.3f          %+.3f±%.3f          %+.3f" % (g.split("_")[0], j, a[0],a[1], b[0],b[1], b[0]-a[0]))
    print()
print("=== 两组合并 ===")
res={}
for j in JUDGES:
    a=pooled(GROUPS,j,"main"); b=pooled(GROUPS,j,"norm")
    res[j]=(a,b)
    print("  %-28s 前 %+.3f±%.3f   后 %+.3f±%.3f   变化 %+.3f  (n=%d)" % (j,a[0],a[1],b[0],b[1],b[0]-a[0],a[2]))
print()
print("=== 裁判膨胀（qwen3.8 − qwen4）===")
for cond,lab in (("main","去格式前"),("norm","去格式后")):
    a=pooled(GROUPS,"qwen3.8-max",cond); b=pooled(GROUPS,"qwen4-max",cond)
    print("  %s: qwen3.8 %+.3f  qwen4 %+.3f  膨胀 %+.3f" % (lab,a[0],b[0],a[0]-b[0]))
print()
print("=== 裁判膨胀（qwen3.8 − deepseek）===")
for cond,lab in (("main","去格式前"),("norm","去格式后")):
    a=pooled(GROUPS,"qwen3.8-max",cond); b=pooled(GROUPS,"deepseek-v4.1-flash-1017",cond)
    print("  %s: qwen3.8 %+.3f  deepseek %+.3f  膨胀 %+.3f" % (lab,a[0],b[0],a[0]-b[0]))

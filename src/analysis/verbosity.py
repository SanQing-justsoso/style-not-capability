import glob, json, os, collections, math
POUT = "data/generations"
JOUT = "data/judge_outputs/main_grid"
THINK = ["g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
CELLS = ["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
def strip(c): return c.split("</think>")[-1] if "</think>" in c else c
L = collections.defaultdict(dict)
for g in THINK:
    for c in CELLS:
        for sub in ("fact","reasoning"):
            p = f"{POUT}/{c}_{g}/general_qa_{sub}.jsonl"
            if not os.path.exists(p): continue
            for line in open(p, encoding="utf-8", errors="replace"):
                try: r = json.loads(line)
                except: continue
                ch = ((r.get("model_output") or {}).get("choices") or [{}])[0]
                if ch.get("finish_reason") == "length": continue
                L[(g,c)][(sub, r["index"])] = len(strip((ch.get("message") or {}).get("content") or ""))
S = collections.defaultdict(lambda: collections.defaultdict(dict))
for f in glob.glob(os.path.join(JOUT, "*.jsonl")):
    b = os.path.basename(f)[:-6]
    if b.startswith("base9b"): continue
    parts = b.split("_"); cell = "_".join(parts[-2:]); group = "_".join(parts[:-2])
    if group not in THINK or cell not in CELLS: continue
    for line in open(f, encoding="utf-8", errors="replace"):
        try: d = json.loads(line)
        except: continue
        if not d.get("dims"): continue
        S[(group, d["judge"])][cell][(d["sub"], d["idx"])] = d["dims"]["overall"]

def ols_slope(xs, ys):
    n=len(xs)
    if n<50: return None
    mx=sum(xs)/n; my=sum(ys)/n
    sxx=sum((x-mx)**2 for x in xs); sxy=sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    if sxx<=0: return None
    b=sxy/sxx
    res=[y-my-b*(x-mx) for x,y in zip(xs,ys)]
    s2=sum(r*r for r in res)/(n-2)
    return b, math.sqrt(s2/sxx), n

print("=== 裁判冗长偏好：cell 内 overall 对 log10(答案长度) 的斜率（THINK 组，40 个 cell-group 单元）===")
for j in ["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max"]:
    slopes=[]
    for g in THINK:
        gd = S.get((g,j),{})
        for c in CELLS:
            d = gd.get(c,{}); ls = L[(g,c)]
            xs=[]; ys=[]
            for k,v in d.items():
                if k in ls and ls[k]>0:
                    xs.append(math.log10(ls[k])); ys.append(v)
            r = ols_slope(xs,ys)
            if r: slopes.append(r)
    bs=[s[0] for s in slopes]
    m=sum(bs)/len(bs); sd=(sum((x-m)**2 for x in bs)/(len(bs)-1))**0.5
    print("  %-28s 斜率均值=%+.3f ±%.3f (单元数 %d, 平均n=%d)" % (j, m, 1.96*sd/len(bs)**0.5, len(bs), sum(s[2] for s in slopes)/len(slopes)))
    print("     解读: 每 10× 长度变化带来的 overall 变化 %+.2f 分" % (m*1.0))

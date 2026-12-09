import glob, json, os, collections, math
POUT = "data/generations"
JOUT = "data/judge_outputs/main_grid"
THINK = ["g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
CELLS = ["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
def strip(c): return c.split("</think>")[-1] if "</think>" in c else c

L = collections.defaultdict(dict)   # (g,cell)[(sub,idx)] = len
for g in THINK:
    for c in CELLS:
        for sub in ("fact","reasoning"):
            p = f"{POUT}/{c}_{g}/general_qa_{sub}.jsonl"
            if not os.path.exists(p): continue
            for line in open(p, encoding="utf-8", errors="replace"):
                try: r = json.loads(line)
                except: continue
                ch = (r.get("model_output") or {}).get("choices") or [{}]
                ch = ch[0] if ch else {}
                if ch.get("finish_reason") == "length": continue
                content = (ch.get("message") or {}).get("content") or ""
                L[(g,c)][(sub, r["index"])] = len(strip(content))

print("=== 答案长度（字符，剥离思考后）THINK 组 ===")
for g in THINK:
    row = []
    for c in CELLS:
        v = list(L[(g,c)].values())
        row.append("%7.0f" % (sum(v)/len(v)) if v else "    n/a")
    print("%-20s %s" % (g, " ".join(row)))
print("%-20s %s" % ("cell", " ".join("%7s" % c for c in CELLS)))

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

A = ["s0_or","s0_rr","s1_or","s1_rr"]; B = ["s0_oo","s0_ro","s1_oo","s1_ro"]
def mean_ci(xs):
    n=len(xs)
    if n<30: return None
    m=sum(xs)/n; v=sum((x-m)**2 for x in xs)/(n-1); return m, 1.96*math.sqrt(v/n), n

print()
print("=== 长度控制：Ans R-O 效应，按 |Δ长度| 分层 ===")
for j in ["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max"]:
    print(" [%s]" % j)
    for lo, hi, name in ((0.0,0.5,"长度接近(Δlen后50%)"),(0.5,1.01,"长度差异大(Δlen前50%)")):
        ds=[]; dl=[]
        for g in THINK:
            gd = S.get((g,j),{})
            for k in set(gd.get("s0_or",{})) | set(gd.get("s0_rr",{})):
                pass
            keys = None
            for c in A+B:
                ks=set(gd.get(c,{})); keys = ks if keys is None else keys & ks
            for k in (keys or []):
                la=[L[(g,c)].get(k) for c in A]; lb=[L[(g,c)].get(k) for c in B]
                if any(x is None for x in la+lb): continue
                dlen = sum(la)/4 - sum(lb)/4
                sa=[gd[c][k] for c in A if k in gd.get(c,{})]; sb=[gd[c][k] for c in B if k in gd.get(c,{})]
                if not sa or not sb: continue
                ds.append((sum(sa)/len(sa) - sum(sb)/len(sb), dlen))
        # rank by |dlen| within pool
        ds.sort(key=lambda x: abs(x[1]))
        n=len(ds); half=n//2
        sel = ds[:half] if lo==0.0 else ds[half:]
        r = mean_ci([x[0] for x in sel]); lr = mean_ci([x[1] for x in sel])
        if r: print("   %-22s 效应=%+.3f±%.3f  平均Δlen=%+7.0f  n=%d" % (name, r[0], r[1], lr[0], r[2]))

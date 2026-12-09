import glob, json, os, collections, math
POUT = "data/generations"
JOUT = "data/judge_outputs/main_grid"
THINK = ["g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
CELLS = ["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
JUDGES = ["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max","kimi-k3.1-pro"]
def strip(c): return c.split("</think>")[-1] if "</think>" in c else c
L = {}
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
                n = len(strip((ch.get("message") or {}).get("content") or ""))
                if n > 0: L[(g,c,sub,r["index"])] = n
S = collections.defaultdict(dict)
for f in glob.glob(os.path.join(JOUT, "*.jsonl")):
    b = os.path.basename(f)[:-6]
    parts = b.split("_"); cell = "_".join(parts[-2:]); group = "_".join(parts[:-2])
    if group not in THINK or cell not in CELLS: continue
    for line in open(f, encoding="utf-8", errors="replace"):
        try: d = json.loads(line)
        except: continue
        if not d.get("dims"): continue
        S[(group,cell,d["sub"],d["idx"])][d["judge"]] = d["dims"]["overall"]

# 1) 答案来源 R-O 效应（配对，同题）
A = ["s0_or","s0_rr","s1_or","s1_rr"]; B = ["s0_oo","s0_ro","s1_oo","s1_ro"]
def effect(judge):
    per_q = collections.defaultdict(lambda: ([], []))
    for (g,c,sub,idx), m in S.items():
        if judge not in m: continue
        (per_q[(g,sub,idx)][0] if c in A else per_q[(g,sub,idx)][1]).append(m[judge])
    ds = [sum(a)/len(a) - sum(b)/len(b) for a, b in per_q.values() if a and b]
    n = len(ds); mm = sum(ds)/n
    v = sum((x-mm)**2 for x in ds)/(n-1)
    return mm, 1.96*math.sqrt(v/n), n
eff = {j: effect(j) for j in JUDGES}

# 2) 长度差
R = [math.log10(v) for k, v in L.items() if k[1] in A]
O = [math.log10(v) for k, v in L.items() if k[1] in B]
dL = sum(R)/len(R) - sum(O)/len(O)

# 3) cell 内长度斜率（各裁判）
def ols(xs, ys):
    n = len(xs)
    if n < 60: return None
    mx = sum(xs)/n; my = sum(ys)/n
    sxx = sum((x-mx)**2 for x in xs)
    if sxx <= 0: return None
    b = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sxx
    res = [y-my-b*(x-mx) for x, y in zip(xs, ys)]
    s2 = sum(r*r for r in res)/(n-2)
    return b, math.sqrt(s2/sxx), n
units = collections.defaultdict(dict)
for g in THINK:
    for c in CELLS:
        for j in JUDGES:
            xs = []; ys = []
            for (gg,cc,sub,idx), m in S.items():
                if gg != g or cc != c or j not in m: continue
                ln = L.get((g,c,sub,idx))
                if ln: xs.append(math.log10(ln)); ys.append(m[j])
            r = ols(xs, ys)
            if r: units[(g,c)][j] = r
def pool(vals):
    w = [1/(v[1]**2) for v in vals]; sw = sum(w)
    return sum(wi*v[0] for wi, v in zip(w, vals))/sw, 1.96/math.sqrt(sw)
slope = {j: pool([u[j] for u in units.values() if j in u]) for j in JUDGES}
NEU = ["qwen4-max","kimi-k3.1-pro"]
neu_eff = sum(eff[j][0] for j in NEU)/2
neu_slope = sum(slope[j][0] for j in NEU)/2

print("ΔL（平均 log10 长度差，R−O）= %.3f  → %.2f 倍" % (dL, 10**dL))
print("中立二裁判：R−O 效应 = %+.3f，长度斜率 = %+.3f\n" % (neu_eff, neu_slope))
print("%-26s %14s %14s %16s %16s" % ("裁判", "R−O 效应", "长度斜率", "长度通道预测", "残差(真实偏向)"))
for j in JUDGES:
    e = eff[j][0]; s = slope[j][0]
    pred = (s - neu_slope) * dL
    resid = (e - neu_eff) - pred
    print("%-26s %+8.3f±%.3f %+8.3f±%.3f %+16.3f %+16.3f" % (j, e, eff[j][1], s, slope[j][1], pred, resid))

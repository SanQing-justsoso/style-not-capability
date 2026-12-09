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
                L[(g,c,sub,r["index"])] = len(strip((ch.get("message") or {}).get("content") or ""))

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

def ols(xs, ys):
    n = len(xs)
    if n < 60: return None
    mx = sum(xs)/n; my = sum(ys)/n
    sxx = sum((x-mx)**2 for x in xs)
    if sxx <= 0: return None
    sxy = sum((x-mx)*(y-my) for x, y in zip(xs, ys))
    b = sxy/sxx
    res = [y-my-b*(x-mx) for x, y in zip(xs, ys)]
    s2 = sum(r*r for r in res)/(n-2)
    return b, math.sqrt(s2/sxx), n

# 每个 (group,cell) 单元内，各裁判的 overall 对 log10(长度) 斜率
units = collections.defaultdict(dict)
for g in THINK:
    for c in CELLS:
        for j in JUDGES:
            xs = []; ys = []
            for (gg, cc, sub, idx), m in S.items():
                if gg != g or cc != c: continue
                if j not in m: continue
                ln = L.get((g, c, sub, idx))
                if not ln or ln <= 0: continue
                xs.append(math.log10(ln)); ys.append(m[j])
            r = ols(xs, ys)
            if r: units[(g,c)][j] = r

def pool(vals):
    w = [1/(v[1]**2) for v in vals]
    sw = sum(w); m = sum(wi*v[0] for wi, v in zip(w, vals))/sw
    return m, 1.96/math.sqrt(sw), len(vals)

print("=== cell 内 overall 对 log10(答案长度) 的斜率（THINK 5 组 × 8 格 = 40 单元）===")
for j in JUDGES:
    vs = [u[j] for u in units.values() if j in u]
    m, ci, k = pool(vs)
    print("  %-28s 斜率=%+.3f ±%.3f  (单元 %d)" % (j, m, ci, k))

print("\n=== 斜率差（教师 − 中立二裁判）===")
diffs = []
for (g,c), u in units.items():
    if not all(j in u for j in ("qwen3.8-max","qwen4-max","kimi-k3.1-pro")): continue
    b1, se1, _ = u["qwen3.8-max"]; b2, se2, _ = u["qwen4-max"]; b3, se3, _ = u["kimi-k3.1-pro"]
    d = b1 - (b2+b3)/2
    se = math.sqrt(se1**2 + (se2**2 + se3**2)/4)
    diffs.append((d, se, 1))
m, ci, k = pool(diffs)
print("  qwen3.8 − 中立: %+.3f ±%.3f  (单元 %d)" % (m, ci, k))

print("\n=== 冗长解释需要的斜率差 ===")
R = [math.log10(L[k]) for k in L if k[1][-1] == "r"]
O = [math.log10(L[k]) for k in L if k[1][-1] == "o"]
dL = sum(R)/len(R) - sum(O)/len(O)
print("  平均 log10 长度差 ΔL = %.3f  (即 %.2f 倍)" % (dL, 10**dL))
print("  观测到的教师偏差 R−O 差 = +0.0905")
print("  → 冗长解释要求斜率差 ≈ 0.0905 / ΔL = %+.3f" % (0.0905/dL))

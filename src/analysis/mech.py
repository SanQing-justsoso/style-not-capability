import glob, json, os, collections, math
POUT = "data/generations"
JOUT = "data/judge_outputs/main_grid"
THINK = ["g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
CELLS = ["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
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

rows = []
for key, m in S.items():
    if "qwen3.8-max" not in m or "qwen4-max" not in m or "kimi-k3.1-pro" not in m: continue
    if key not in L or L[key] <= 0: continue
    g, c, sub, idx = key
    y = m["qwen3.8-max"] - (m["qwen4-max"] + m["kimi-k3.1-pro"]) / 2
    rows.append((math.log10(L[key]), c[-1] == "r", y))   # c[-1]: 答案来源 O/r

print("样本量", len(rows))
def wmean_ci(vals):
    n = len(vals)
    if n < 20: return None
    m = sum(vals)/n; v = sum((x-m)**2 for x in vals)/(n-1)
    return m, 1.96*math.sqrt(v/n), n

R = [y for _, r, y in rows if r]; O = [y for _, r, y in rows if not r]
a, b = wmean_ci(R), wmean_ci(O)
print("\n=== 未调整：教师偏差（qwen3.8 − 中立二裁判均值）===")
print("  R 答案格: %+.4f ± %.4f (n=%d)" % a)
print("  O 答案格: %+.4f ± %.4f (n=%d)" % b)
print("  R−O 差 : %+.4f" % (a[0]-b[0]))

# 长度分位分箱（合并样本）
srt = sorted(x for x, _, _ in rows)
NB = 10
edges = [srt[int(len(srt)*i/NB)] for i in range(NB)] + [srt[-1]+1e-9]
bins = collections.defaultdict(lambda: {"R": [], "O": []})
for x, r, y in rows:
    for i in range(NB):
        if edges[i] <= x < edges[i+1]:
            bins[i]["R" if r else "O"].append(y); break

print("\n=== 按答案长度 10 分位分层 ===")
print("%-14s %8s %8s %8s %10s" % ("长度区间(字符)", "n_R", "n_O", "R偏差", "O偏差"))
num = den = 0.0; var = 0.0
for i in range(NB):
    rr, oo = bins[i]["R"], bins[i]["O"]
    if len(rr) < 20 or len(oo) < 20: continue
    mr = sum(rr)/len(rr); mo = sum(oo)/len(oo)
    vr = sum((x-mr)**2 for x in rr)/(len(rr)-1); vo = sum((x-mo)**2 for x in oo)/(len(oo)-1)
    lo = 10**edges[i]; hi = 10**edges[i+1]
    print("%5.0f-%-8.0f %8d %8d %+8.4f %+10.4f" % (lo, hi, len(rr), len(oo), mr, mo))
    w = len(rr)*len(oo)/(len(rr)+len(oo))
    d = mr - mo
    se2 = vr/len(rr) + vo/len(oo)
    num += w*d; den += w; var += (w**2)*se2
adj = num/den; se = math.sqrt(var)/den
print("\n=== 长度调整后的 R−O 教师偏差差值 ===")
print("  %+.4f ± %.4f" % (adj, 1.96*se))
print("  （未调整 %+.4f）" % (a[0]-b[0]))

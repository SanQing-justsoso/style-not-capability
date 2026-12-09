import glob, json, os, collections, math
D = "data/judge_outputs/main_grid"
JUDGES = ["deepseek-v4.1-flash-1017", "qwen3.8-max", "qwen4-max", "kimi-k3.1-pro"]
SHORT = {"deepseek-v4.1-flash-1017":"deepseek","qwen3.8-max":"qwen3.8","qwen4-max":"qwen4","kimi-k3.1-pro":"kimi"}
# data[(group, judge)][cell][(sub,idx)] = overall
data = collections.defaultdict(lambda: collections.defaultdict(dict))
for f in glob.glob(os.path.join(D, "*.jsonl")):
    b = os.path.basename(f)[:-6]
    if b.startswith("base9b"): continue
    parts = b.split("_")
    cell = "_".join(parts[-2:])
    group = "_".join(parts[:-2])
    if cell not in ("s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"): continue
    for l in open(f, encoding="utf-8", errors="replace"):
        try: d = json.loads(l)
        except: continue
        dims = d.get("dims")
        if not dims: continue
        data[(group, d["judge"])][cell][(d["sub"], d["idx"])] = dims["overall"]

def contrast(gd, cells_a, cells_b):
    # paired: mean over questions of (mean_a - mean_b)
    keys = None
    for c in cells_a + cells_b:
        ks = set(gd.get(c, {}))
        keys = ks if keys is None else (keys & ks)
    if not keys: return None
    diffs = []
    for k in keys:
        a = [gd[c][k] for c in cells_a if k in gd.get(c, {})]
        b = [gd[c][k] for c in cells_b if k in gd.get(c, {})]
        if not a or not b: continue
        diffs.append(sum(a)/len(a) - sum(b)/len(b))
    n = len(diffs)
    if n < 30: return None
    m = sum(diffs)/n
    var = sum((x-m)**2 for x in diffs)/(n-1)
    se = math.sqrt(var/n)
    return m, 1.96*se, n

S0 = ["s0_oo","s0_ro","s0_or","s0_rr"]; S1 = ["s1_oo","s1_ro","s1_or","s1_rr"]
CoT_R = ["s0_ro","s0_rr","s1_ro","s1_rr"]; CoT_O = ["s0_oo","s0_or","s1_oo","s1_or"]
ANS_R = ["s0_or","s0_rr","s1_or","s1_rr"]; ANS_O = ["s0_oo","s0_ro","s1_oo","s1_ro"]
RR = ["s0_rr","s1_rr"]; OO = ["s0_oo","s1_oo"]

groups = sorted({g for (g, j) in data})
print("=== 主效应对比（overall，配对，95%CI） ===")
hdr = "%-22s %-9s %-22s %-22s %-22s %-22s" % ("group","judge","SFT S1-S0","CoT R-O","Ans R-O","RR-OO")
print(hdr)
for g in groups:
    for j in JUDGES:
        gd = data.get((g, j))
        if not gd: continue
        row = []
        for a, b in ((S1,S0),(CoT_R,CoT_O),(ANS_R,ANS_O),(RR,OO)):
            r = contrast(gd, a, b)
            row.append("   n/a" if r is None else "%+.3f±%.3f" % (r[0], r[1]))
        print("%-22s %-9s %-22s %-22s %-22s %-22s" % (g, SHORT[j], *row))
    print()

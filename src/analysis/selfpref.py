import glob, json, os, collections, math
D = "data/judge_outputs/main_grid"
JUDGES = ["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max","kimi-k3.1-pro"]
SHORT = {"deepseek-v4.1-flash-1017":"deepseek","qwen3.8-max":"qwen3.8","qwen4-max":"qwen4","kimi-k3.1-pro":"kimi"}
data = collections.defaultdict(lambda: collections.defaultdict(dict))
for f in glob.glob(os.path.join(D, "*.jsonl")):
    b = os.path.basename(f)[:-6]
    if b.startswith("base9b"): continue
    parts = b.split("_"); cell = "_".join(parts[-2:]); group = "_".join(parts[:-2])
    if cell not in ("s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"): continue
    for l in open(f, encoding="utf-8", errors="replace"):
        try: d = json.loads(l)
        except: continue
        if not d.get("dims"): continue
        data[(group, d["judge"])][cell][(d["sub"], d["idx"])] = d["dims"]["overall"]

THINK = ["g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
NOTHINK = ["g5_nothink_general","g6_nothink_reasoning","g8_nothink_t0"]
AXES = {
  "Ans R-O": (["s0_or","s0_rr","s1_or","s1_rr"], ["s0_oo","s0_ro","s1_oo","s1_ro"]),
  "CoT R-O": (["s0_ro","s0_rr","s1_ro","s1_rr"], ["s0_oo","s0_or","s1_oo","s1_or"]),
}
def per_q(gd, A, B):
    keys = None
    for c in A+B:
        ks = set(gd.get(c, {})); keys = ks if keys is None else keys & ks
    out = {}
    for k in (keys or []):
        a = [gd[c][k] for c in A if k in gd.get(c,{})]
        b = [gd[c][k] for c in B if k in gd.get(c,{})]
        if a and b: out[k] = sum(a)/len(a) - sum(b)/len(b)
    return out

def mean_ci(xs):
    n = len(xs)
    if n < 30: return None
    m = sum(xs)/n; v = sum((x-m)**2 for x in xs)/(n-1)
    return m, 1.96*math.sqrt(v/n), n

for axis, (A,B) in AXES.items():
    print("### 轴:", axis)
    for label, gs in (("THINK", THINK), ("NOTHINK", NOTHINK)):
        print("  [%s]" % label)
        for j in JUDGES:
            vals = []; base = []
            for g in gs:
                dj = per_q(data.get((g,j),{}), A, B)
                dn = per_q(data.get((g,"qwen4-max"),{}), A, B)
                for k in dj:
                    if k in dn:
                        vals.append(dj[k]); base.append(dj[k]-dn[k])
            r = mean_ci(vals); b = mean_ci(base)
            if r is None: continue
            print("    %-9s 效应=%+.3f±%.3f   相对qwen4=%+.3f±%.3f  (n=%d)" % (SHORT[j], r[0], r[1], b[0], b[1], r[2]))
    print()

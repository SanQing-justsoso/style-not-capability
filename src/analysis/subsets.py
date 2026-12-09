import glob, json, os, collections, math
JOUT = "data/judge_outputs/main_grid"
THINK = ["g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
NOTHINK = ["g5_nothink_general","g6_nothink_reasoning"]
CELLS = ["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
JUDGES = ["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max","kimi-k3.1-pro"]
S = collections.defaultdict(dict)
for f in glob.glob(os.path.join(JOUT, "*.jsonl")):
    b = os.path.basename(f)[:-6]
    parts = b.split("_"); cell = "_".join(parts[-2:]); group = "_".join(parts[:-2])
    if cell not in CELLS: continue
    for line in open(f, encoding="utf-8", errors="replace"):
        try: d = json.loads(line)
        except: continue
        if not d.get("dims"): continue
        S[(group,cell,d["sub"],d["idx"])][d["judge"]] = d["dims"]["overall"]

AX = {
 "SFT S1-S0": (["s1_oo","s1_ro","s1_or","s1_rr"], ["s0_oo","s0_ro","s0_or","s0_rr"]),
 "Ans R-O":   (["s0_or","s0_rr","s1_or","s1_rr"], ["s0_oo","s0_ro","s1_oo","s1_ro"]),
 "CoT R-O":   (["s0_ro","s0_rr","s1_ro","s1_rr"], ["s0_oo","s0_or","s1_oo","s1_or"]),
}
def contrast(groups, sub, judge, A, B):
    per = collections.defaultdict(lambda: ([], []))
    for (g,c,s,idx), m in S.items():
        if g not in groups or s != sub or judge not in m: continue
        (per[(g,idx)][0] if c in A else per[(g,idx)][1]).append(m[judge])
    ds = [sum(a)/len(a)-sum(b)/len(b) for a,b in per.values() if a and b]
    n = len(ds)
    if n < 30: return None
    m = sum(ds)/n; v = sum((x-m)**2 for x in ds)/(n-1)
    return m, 1.96*math.sqrt(v/n), n

for label, gs in (("THINK", THINK), ("NOTHINK", NOTHINK)):
    print("### %s 组" % label)
    for axis, (A,B) in AX.items():
        print("  [%s]" % axis)
        for sub in ("reasoning","fact"):
            row = []
            for j in JUDGES:
                r = contrast(gs, sub, j, A, B)
                row.append("%+.3f±%.3f" % (r[0], r[1]) if r else "   n/a")
            print("    %-9s %s" % (sub, "  ".join(row)))
    print()

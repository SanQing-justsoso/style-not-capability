import json, collections
S = json.load(open("data/judge_outputs/main_grid/JUDGE_SUMMARY.json", encoding="utf-8"))
cells = S["cells"]
groups = ["g5_nothink_general","g6_nothink_reasoning","g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
models = ["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
print("=== 四裁判共识 overall（截断调整前，判分集口径）===")
print("%-22s %s" % ("group", " ".join("%7s" % m for m in models)))
for g in groups:
    row = []
    for m in models:
        c = cells.get(f"{g}|{m}")
        v = c.get("four_judge_consensus_mean") if c else None
        row.append("%7.3f" % v if v else "    n/a")
    print("%-22s %s" % (g, " ".join(row)))
print()
print("=== qwen3.8 教师偏差（qwen3.8 − 其余三裁判均值）===")
print("%-22s %s" % ("group", " ".join("%7s" % m for m in models)))
for g in groups:
    row = []
    for m in models:
        c = cells.get(f"{g}|{m}")
        v = c.get("qwen38_teacher_bias") if c else None
        row.append("%+7.3f" % v if v is not None else "    n/a")
    print("%-22s %s" % (g, " ".join(row)))
print()
print("=== 截断条数（length）===")
for g in groups:
    row = []
    for m in models:
        c = cells.get(f"{g}|{m}")
        row.append("%7d" % c.get("length", 0) if c else "    n/a")
    print("%-22s %s" % (g, " ".join(row)))

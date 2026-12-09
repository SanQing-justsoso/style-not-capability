import csv, collections
rows = list(csv.DictReader(open("data/judge_outputs/main_grid/G8_JUDGE_SUMMARY.csv")))
J = ["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max","kimi-k3.1-pro"]
S = ["deepseek","qwen3.8","qwen4","kimi"]
cells = ["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
d = {(r["model"], r["judge"]): r for r in rows}
print("%-7s %s %9s %9s" % ("cell", " ".join("%8s" % s for s in S), "四裁判均值", ">=4%"))
for c in cells:
    vals = [float(d[(c,j)]["overall_mean"]) for j in J]
    g4 = [float(d[(c,j)]["overall_ge4_all1000"])*100 for j in J]
    print("%-7s %s %9.3f %9.1f" % (c, " ".join("%8.3f" % v for v in vals), sum(vals)/4, sum(g4)/4))
print()
for grp, cs in (("S0", cells[:4]), ("S1", cells[4:])):
    m = [sum(float(d[(c,j)]["overall_mean"]) for c in cs)/4 for j in J]
    print("%s 四格均值: %s" % (grp, " ".join("%8.3f" % v for v in m)))
s0 = [sum(float(d[(c,j)]["overall_mean"]) for c in cells[:4])/4 for j in J]
s1 = [sum(float(d[(c,j)]["overall_mean"]) for c in cells[4:])/4 for j in J]
print("S1-S0 增益:   %s   四裁判一致均值 %+.3f" % (" ".join("%+8.3f" % (a-b) for a,b in zip(s1,s0)), sum(s1)/4-sum(s0)/4))

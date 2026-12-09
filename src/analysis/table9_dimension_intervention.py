"""Table 9: answer-source effect before and after removing markdown markers, by scoring dimension.

Same subset as Table 7 (see fmt_effect.py): the two thinking conditions g1 and g3,
and the four cells that differ only in answer source (s0_oo, s1_oo, s0_or, s1_or).

Regenerated (R) cells are scored twice -- on the original answers and on the
marker-stripped answers.  Original (O) cells reuse their original scores, because
stripping markdown markers from them leaves the text unchanged.

The effect is the mean over questions of the paired R-minus-O difference, pooled
across the two conditions; the key is (condition, sub, idx) so that factoid and
reasoning questions never collide.
"""
import collections
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
MAIN = os.path.join(REPO, "data", "judge_outputs", "main_grid")
NORM = os.path.join(REPO, "data", "judge_outputs", "formatnorm")

GROUPS = ["g1_think_official", "g3_think_presence0"]
JUDGES = ["deepseek-v4.1-flash-1017", "qwen3.8-max", "qwen4-max"]
DIMS = ["faithfulness", "correctness", "completeness", "professionalism", "overall"]
O_CELLS = ["s0_oo", "s1_oo"]
R_CELLS = ["s0_or", "s1_or"]


def load(path):
    """judge -> (sub, idx) -> dims dict."""
    out = collections.defaultdict(dict)
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            record = json.loads(line)
        except Exception:
            continue
        if not record.get("dims"):
            continue
        out[record["judge"]][(record["sub"], record["idx"])] = record["dims"]
    return out


S = {}
for group in GROUPS:
    for cell in O_CELLS + R_CELLS:
        S[(group, cell, "main")] = load(os.path.join(MAIN, f"{group}_{cell}.jsonl"))
        S[(group, cell, "norm")] = load(os.path.join(NORM, f"{group}_{cell}.jsonl"))


def pooled(dim, judge, cond):
    """Paired R-minus-O effect for one judge on one dimension.

    cond selects the scores used for the R cells ("main" or "norm"); the O cells
    always contribute their original ("main") scores.
    """
    diffs = []
    for group in GROUPS:
        per = collections.defaultdict(lambda: ([], []))
        for cell in R_CELLS:
            for key, dims in S[(group, cell, cond)].get(judge, {}).items():
                if dim in dims:
                    per[(group, key)][0].append(dims[dim])
        for cell in O_CELLS:
            for key, dims in S[(group, cell, "main")].get(judge, {}).items():
                if dim in dims:
                    per[(group, key)][1].append(dims[dim])
        diffs += [sum(a) / len(a) - sum(b) / len(b)
                  for a, b in per.values() if a and b]
    n = len(diffs)
    if n < 30:
        return None
    mean = sum(diffs) / n
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    return mean, 1.96 * math.sqrt(var / n), n


print("Table 9: answer-source effect before -> after removing markdown markers")
print("%-16s %-24s %-24s %-24s" % ("dimension", *[j for j in JUDGES]))
for dim in DIMS:
    cells = []
    for judge in JUDGES:
        before = pooled(dim, judge, "main")
        after = pooled(dim, judge, "norm")
        cells.append("%+.3f -> %+.3f" % (before[0], after[0])
                     if before and after else "n/a")
    print("%-16s %-24s %-24s %-24s" % (dim, *cells))

print()
print("Sample sizes (paired questions):")
for judge in JUDGES:
    before = pooled("overall", judge, "main")
    if before:
        print("  %-28s n=%d" % (judge, before[2]))

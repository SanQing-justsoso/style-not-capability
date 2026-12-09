"""Table 11: objective benchmark performance per cell, and the 2x2x2 main effects.

Reads the evalscope reports written for the eight cells: C-Eval accuracy and IFEval
prompt-level strict accuracy.  Each cell's score is the primary metric of its report
(`metrics[].score`, in percent).

The main effects are differences of level means: a factor's effect is the mean over
the four cells at its high level minus the mean over the four cells at its low level.
Cell names are s{sft}_{cot}{ans}, so the first letter is the chain-of-thought source
and the second letter is the final-answer source.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.join(REPO, "data", "generations_extbench")

CELLS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
BENCHMARKS = [("ceval", "accuracy", "C-Eval"),
              ("ifeval", "prompt_level_strict", "IFEval")]

FACTORS = [
    ("SFT background (s1 - s0)",
     ["s1_oo", "s1_ro", "s1_or", "s1_rr"],
     ["s0_oo", "s0_ro", "s0_or", "s0_rr"]),
    ("CoT source (R - O)",
     ["s0_ro", "s0_rr", "s1_ro", "s1_rr"],
     ["s0_oo", "s0_or", "s1_oo", "s1_or"]),
    ("answer source (R - O)",
     ["s0_or", "s0_rr", "s1_or", "s1_rr"],
     ["s0_oo", "s0_ro", "s1_oo", "s1_ro"]),
]


def report_dir(cell):
    """Return the run directory that holds both benchmark reports for a cell.

    A cell may have several timestamped run directories; the earlier ones are
    incomplete (logs only), so pick the newest that actually has both reports.
    """
    for candidate in sorted(glob.glob(os.path.join(ROOT, cell, "*", "reports", cell)),
                            reverse=True):
        if all(os.path.exists(os.path.join(candidate, f"{d}.json"))
               for d, _, _ in BENCHMARKS):
            return candidate
    return None


def score(cell, dataset, metric):
    directory = report_dir(cell)
    if not directory:
        return None
    path = os.path.join(directory, f"{dataset}.json")
    try:
        data = json.load(open(path, encoding="utf-8"))
    except Exception:
        return None
    for entry in data.get("metrics", []):
        if (entry.get("identity") or {}).get("name") == metric:
            return 100.0 * entry["score"]
    return None


table = {}
for cell in CELLS:
    table[cell] = {pretty: score(cell, dataset, metric)
                   for dataset, metric, pretty in BENCHMARKS}

print("Table 11: objective benchmark performance per cell")
print("%-8s %10s %10s" % ("cell", *[pretty for _, _, pretty in BENCHMARKS]))
for cell in CELLS:
    row = ["%.1f%%" % table[cell][pretty] if table[cell][pretty] is not None else "n/a"
           for _, _, pretty in BENCHMARKS]
    print("%-8s %10s %10s" % (cell, *row))

def level_mean(cells, pretty, values):
    picked = [values[c][pretty] for c in cells if values[c][pretty] is not None]
    return sum(picked) / len(picked) if picked else None


# The published effects are computed from the per-cell scores rounded to one decimal,
# i.e. from the numbers printed in the table itself.  Full-precision scores give
# effects that differ by up to 0.04 points; both are printed below.
rounded = {cell: {pretty: (round(value, 1) if value is not None else None)
                  for pretty, value in table[cell].items()}
           for cell in CELLS}

print()
print("Mean over cells by answer source:")
for label, cells in (("original answers (O)", ["s0_oo", "s0_ro", "s1_oo", "s1_ro"]),
                     ("regenerated (R)", ["s0_or", "s0_rr", "s1_or", "s1_rr"])):
    row = []
    for _, _, pretty in BENCHMARKS:
        mean = level_mean(cells, pretty, rounded)
        row.append("%.2f%%" % mean if mean is not None else "n/a")
    print("  %-22s %10s %10s" % (label, *row))

for heading, values in (("Main effects, difference of level means (as published, "
                         "from one-decimal scores)", rounded),
                        ("Main effects from full-precision scores", table)):
    print()
    print(heading)
    print("%-28s %10s %10s" % ("factor", *[pretty for _, _, pretty in BENCHMARKS]))
    for label, high, low in FACTORS:
        row = []
        for _, _, pretty in BENCHMARKS:
            hi = level_mean(high, pretty, values)
            lo = level_mean(low, pretty, values)
            row.append("%+.2f" % (hi - lo) if hi is not None and lo is not None else "n/a")
        print("%-28s %10s %10s" % (label, *row))

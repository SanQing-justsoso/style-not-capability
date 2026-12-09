"""Table 5 (training rows): markdown share and mean answer length of the training corpora.

Training rows split into those whose assistant turn carries a chain of thought (a
<think> block) and those that do not -- 3,157 and 4,842 rows per cell.  For rows with
CoT the dominant formatting factor is the answer source, for rows without CoT it is
the SFT background.

Both statistics are measured on the final answer, i.e. the assistant content after the
closing </think> tag, so that the chain of thought itself does not enter the formatting
statistic.  A row counts as markdown when the answer contains at least one heading,
bold span, bullet or numbered item -- the same definition format_fingerprint.py uses
for the student rows of the same table.

This script reads the eight training cells.  Those files are not redistributed, because
the answers they contain are derived from the source corpus, so the script documents how
the training-row half of Table 5 was computed rather than offering a runnable reproduction.

Rounding note: pooling the four regenerated-answer cells gives a mean answer length of
2,626 characters, whereas the paper reports 2,625.  The published value matches the
single cell s1_rr (2,625.3); the other three cells give 2,626.3.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TRAIN = os.path.join(REPO, "data", "train_cells")

CELLS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
# Cell names are s{sft}_{cot}{ans}: first letter = CoT source, second = answer source.
O_ANSWER_CELLS = ["s0_oo", "s0_ro", "s1_oo", "s1_ro"]
R_ANSWER_CELLS = ["s0_or", "s0_rr", "s1_or", "s1_rr"]
S0_CELLS = ["s0_oo", "s0_ro", "s0_or", "s0_rr"]
S1_CELLS = ["s1_oo", "s1_ro", "s1_or", "s1_rr"]

RE_HEAD = re.compile(r"^\s{0,3}#{1,6}\s", re.M)
RE_BULLET = re.compile(r"^\s{0,3}[-*•]\s", re.M)
RE_NUMITEM = re.compile(r"^\s{0,3}(\d+[.、)）]|[（(]\d+[)）])", re.M)
RE_BOLD = re.compile(r"\*\*[^*\n]+\*\*")


def has_markdown(text):
    return bool(RE_HEAD.search(text) or RE_BOLD.search(text)
                or RE_BULLET.search(text) or RE_NUMITEM.search(text))


def strip_answer(content):
    """Final answer: everything after the closing </think> tag, if present."""
    return content.split("</think>")[-1] if "</think>" in content else content


def scan(cell):
    """Return per-cell statistics, split by whether the row carries a chain of thought."""
    out = {"cot": [0, 0, 0], "nocot": [0, 0, 0]}   # rows, markdown rows, length sum
    path = os.path.join(TRAIN, f"{cell}.jsonl")
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except Exception:
            continue
        content = record["messages"][-1]["content"]
        bucket = out["cot" if "<think>" in content else "nocot"]
        answer = strip_answer(content)
        bucket[0] += 1
        bucket[1] += 1 if has_markdown(answer) else 0
        bucket[2] += len(answer)
    return out


S = {cell: scan(cell) for cell in CELLS}


def report(label, bucket, cells):
    rows = sum(S[c][bucket][0] for c in cells)
    md = sum(S[c][bucket][1] for c in cells)
    length = sum(S[c][bucket][2] for c in cells)
    if not rows:
        print("%-34s (no data)" % label)
        return
    print("%-34s %6d rows  %5.1f%% markdown  mean length %7.1f"
          % (label, rows, 100.0 * md / rows, length / rows))


print("Table 5, training rows: markdown share and mean answer length")
print()
print("Rows with CoT, by answer source:")
report("  original answers (O)", "cot", O_ANSWER_CELLS)
report("  regenerated answers (R)", "cot", R_ANSWER_CELLS)
print()
print("Rows without CoT, by SFT background:")
report("  background S0", "nocot", S0_CELLS)
report("  background S1", "nocot", S1_CELLS)
print()
print("Per-cell mean answer length, rows with CoT:")
for cell in R_ANSWER_CELLS:
    rows, _, length = S[cell]["cot"]
    if rows:
        print("  %-8s %7.1f" % (cell, length / rows))

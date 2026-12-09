"""Table 2: truncation rate and mean answer length, per cell and decoding mode.

Truncation is the share of generations that hit the output token budget
(finish_reason == "length").  Length is the number of characters in the final
answer -- the content after the closing </think> tag -- averaged over every
generation, truncated ones included, so that the mean uses the same all-1,000
denominator as the truncation rate.  (Truncated generations are excluded from
judging, but they are not excluded from this length statistic.)

Thinking mode pools the five thinking conditions, non-thinking mode pools the
three non-thinking conditions; each condition evaluates the same 1,000 questions.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PRED = os.path.join(REPO, "data", "generations")

THINK = ["g1_think_official", "g2_think_t0", "g3_think_presence0",
         "g4_think_old", "g7_think_t06"]
NOTHINK = ["g5_nothink_general", "g6_nothink_reasoning", "g8_nothink_t0"]
CELLS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
SUBS = ["fact", "reasoning"]


def strip_answer(content):
    """Final answer: everything after the closing </think> tag, if present."""
    return content.split("</think>")[-1] if "</think>" in content else content


def scan(cell, group):
    """Return (total, truncated, lengths) for one cell x condition.

    lengths covers every generation, truncated ones included.
    """
    total = truncated = 0
    lengths = []
    for sub in SUBS:
        path = os.path.join(PRED, f"{cell}_{group}", f"general_qa_{sub}.jsonl")
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except Exception:
                continue
            total += 1
            choice = ((record.get("model_output") or {}).get("choices") or [{}])[0]
            if choice.get("finish_reason") == "length":
                truncated += 1
            content = (choice.get("message") or {}).get("content") or ""
            lengths.append(len(strip_answer(content)))
    return total, truncated, lengths


def summarize(cell, groups):
    total = truncated = 0
    lengths = []
    for group in groups:
        t, x, lengths_one = scan(cell, group)
        total += t
        truncated += x
        lengths += lengths_one
    rate = 100.0 * truncated / total if total else 0.0
    mean = sum(lengths) / len(lengths) if lengths else 0.0
    return rate, mean, total


print("Table 2: truncation rate and mean answer length")
print("%-8s %14s %10s %16s %10s" % ("cell", "think trunc", "length", "nothink trunc", "length"))
rows = {}
for cell in CELLS:
    think_rate, think_len, _ = summarize(cell, THINK)
    nothink_rate, nothink_len, _ = summarize(cell, NOTHINK)
    rows[cell] = (think_rate, think_len, nothink_rate, nothink_len)
    print("%-8s %13.2f%% %10.0f %15.2f%% %10.0f"
          % (cell, think_rate, think_len, nothink_rate, nothink_len))

print()
print("Answer-source contrast in thinking mode (mean of the four per-cell rates):")
o_cells = ["s0_oo", "s0_ro", "s1_oo", "s1_ro"]
r_cells = ["s0_or", "s0_rr", "s1_or", "s1_rr"]
print("  original answers  : %.2f%%" % (sum(rows[c][0] for c in o_cells) / 4))
print("  regenerated       : %.2f%%" % (sum(rows[c][0] for c in r_cells) / 4))

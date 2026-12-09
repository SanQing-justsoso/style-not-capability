#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create a compact CSV for 16K main truncation and 64K retry recovery."""
import csv
import json
import os

ROOT = "data/generations_16k"
MODELS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
CONDS = ["think_medium_t0", "nothink_t0", "think_medium_t06", "think_xhigh_t0", "think_xhigh_t06"]


def stats(path):
    n = length = stop = 0
    if not os.path.exists(path):
        return n, length, stop
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        fr = (((r.get("model_output") or {}).get("choices") or [{}])[0]).get("finish_reason")
        n += 1
        length += fr == "length"
        stop += fr == "stop"
    return n, length, stop


def main():
    out = os.path.join(ROOT, "TRUNCATION_RECOVERY.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "main_total", "main_length", "main_truncation_rate",
                    "retry_total", "retry_stop", "retry_length", "retry_recovery_rate", "final_still_length"])
        for model in MODELS:
            for cond in CONDS:
                main_dir = os.path.join(ROOT, f"{model}_{cond}")
                retry_dir = os.path.join(ROOT, "retry64k", f"{model}_{cond}")
                final_dir = os.path.join(ROOT, "final64k", f"{model}_{cond}")
                mn = ml = ms = rn = rl = rs = fn = fl = 0
                for sub in ["fact", "reasoning"]:
                    a, b, c = stats(os.path.join(main_dir, f"general_qa_{sub}.jsonl")); mn += a; ml += b; ms += c
                    a, b, c = stats(os.path.join(retry_dir, f"general_qa_{sub}.jsonl")); rn += a; rl += b; rs += c
                    a, b, c = stats(os.path.join(final_dir, f"general_qa_{sub}.jsonl")); fn += a; fl += b
                w.writerow([model, cond, mn, ml, f"{ml/mn:.6f}" if mn else "",
                            rn, rs, rl, f"{rs/ml:.6f}" if ml else "", fl])
    print(out)


if __name__ == "__main__":
    main()

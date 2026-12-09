#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build final predictions by replacing 16K length records with successful 64K retries."""
import json
import os

ROOT = "data/generations_16k"
OUT_ROOT = os.path.join(ROOT, "final64k")
MODELS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
CONDS = ["think_medium_t0", "nothink_t0", "think_medium_t06", "think_xhigh_t0", "think_xhigh_t06"]
SUBSETS = ["fact", "reasoning"]


def load(path):
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[r["index"]] = r
    return out


def finish_reason(r):
    return (((r.get("model_output") or {}).get("choices") or [{}])[0]).get("finish_reason")


def main():
    summary = {}
    for model in MODELS:
        summary[model] = {}
        for cond in CONDS:
            main_dir = os.path.join(ROOT, f"{model}_{cond}")
            retry_dir = os.path.join(ROOT, "retry64k", f"{model}_{cond}")
            out_dir = os.path.join(OUT_ROOT, f"{model}_{cond}")
            os.makedirs(out_dir, exist_ok=True)
            cell = {}
            for sub in SUBSETS:
                main = load(os.path.join(main_dir, f"general_qa_{sub}.jsonl"))
                retry = load(os.path.join(retry_dir, f"general_qa_{sub}.jsonl"))
                replaced = unresolved = 0
                with open(os.path.join(out_dir, f"general_qa_{sub}.jsonl"), "w", encoding="utf-8") as f:
                    for i in sorted(main):
                        r = main[i]
                        if finish_reason(r) == "length":
                            rr = retry.get(i)
                            if rr is not None and finish_reason(rr) == "stop":
                                r = rr
                                replaced += 1
                            else:
                                unresolved += 1
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                cell[sub] = {"main_records": len(main), "replaced_by_retry": replaced,
                             "still_length": unresolved, "final_records": len(main)}
            summary[model][cond] = cell
    with open(os.path.join(OUT_ROOT, "MERGE_SUMMARY.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

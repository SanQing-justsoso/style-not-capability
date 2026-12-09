#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate 16K main, length-only 64K retry, and merged final predictions."""
import json
import os
import sys

ROOT = "data/generations_16k"
MODELS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
CONDS = ["think_medium_t0", "nothink_t0", "think_medium_t06", "think_xhigh_t0", "think_xhigh_t06"]
EXPECTED = {"fact": 385, "reasoning": 615}


def load(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[r["index"]] = r
    return out


def fr(r):
    return (((r.get("model_output") or {}).get("choices") or [{}])[0]).get("finish_reason")


def check_dir(path, expected_n):
    recs = load(os.path.join(path, "general_qa_fact.jsonl"))
    recs2 = load(os.path.join(path, "general_qa_reasoning.jsonl"))
    return {
        "fact_n": len(recs), "reasoning_n": len(recs2),
        "fact_indices_ok": set(recs) == set(range(EXPECTED["fact"])),
        "reasoning_indices_ok": set(recs2) == set(range(EXPECTED["reasoning"])),
        "total_n": len(recs) + len(recs2),
        "expected_n": expected_n,
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "main"
    report = {"mode": mode, "ok": True, "cells": {}}
    for model in MODELS:
        report["cells"][model] = {}
        for cond in CONDS:
            main_dir = os.path.join(ROOT, f"{model}_{cond}")
            item = check_dir(main_dir, 1000)
            if mode == "main":
                item["ok"] = item["total_n"] == 1000 and item["fact_indices_ok"] and item["reasoning_indices_ok"]
            else:
                retry_dir = os.path.join(ROOT, "retry64k", f"{model}_{cond}")
                final_dir = os.path.join(ROOT, "final64k", f"{model}_{cond}")
                item["retry"] = check_dir(retry_dir, 0)
                item["final"] = check_dir(final_dir, 1000)
                missing = still_length = 0
                for sub in EXPECTED:
                    main = load(os.path.join(main_dir, f"general_qa_{sub}.jsonl"))
                    retry = load(os.path.join(retry_dir, f"general_qa_{sub}.jsonl"))
                    final = load(os.path.join(final_dir, f"general_qa_{sub}.jsonl"))
                    for i, r in main.items():
                        if fr(r) == "length":
                            missing += i not in retry
                            if i in final and fr(final[i]) == "length":
                                still_length += 1
                item["missing_retry_indices"] = missing
                item["final_still_length"] = still_length
                item["ok"] = (item["total_n"] == 1000 and item["fact_indices_ok"] and item["reasoning_indices_ok"]
                              and item["final"]["total_n"] == 1000 and missing == 0)
            report["ok"] = report["ok"] and item["ok"]
            report["cells"][model][cond] = item
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

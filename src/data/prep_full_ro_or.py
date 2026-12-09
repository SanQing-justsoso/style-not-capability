#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build full-data ro/or with a 2x2 SFT-answer provenance x CoT provenance design.

oo = original SFT answers + original CoT
ro = original SFT answers + regenerated CoT
or = regenerated SFT answers + original CoT
rr = regenerated SFT answers + regenerated CoT
"""
import hashlib
import json
import os

ROOT = "."
DATA = os.path.join(ROOT, "data")
OPEN = "<think>"
CLOSE = "</think>"


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def split(content):
    if CLOSE not in content:
        return None, content.strip()
    head, tail = content.split(CLOSE, 1)
    think = head[len(OPEN):] if head.startswith(OPEN) else head
    return think.lstrip("\n").strip(), tail.lstrip("\n").strip()


def join(think, answer):
    return f"{OPEN}\n{think}\n{CLOSE}\n\n{answer}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_new(path, rows):
    if os.path.exists(path):
        raise FileExistsError(f"refusing to overwrite existing {path}")
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    oo = load(os.path.join(DATA, "train_oo.jsonl"))
    rr = load(os.path.join(DATA, "train_rr.jsonl"))
    if len(oo) != len(rr):
        raise ValueError(f"row mismatch: oo={len(oo)} rr={len(rr)}")
    ro, or_ = [], []
    for i, (a, b) in enumerate(zip(oo, rr)):
        if a["messages"][0] != b["messages"][0]:
            raise ValueError(f"question mismatch at row {i}")
        if {k: v for k, v in a.items() if k != "messages"} != {k: v for k, v in b.items() if k != "messages"}:
            raise ValueError(f"metadata mismatch at row {i}")
        to, ao = split(a["messages"][1]["content"])
        tr, ar = split(b["messages"][1]["content"])
        if (to is None) != (tr is None):
            raise ValueError(f"thinking-marker mismatch at row {i}")
        if to is None:
            # No CoT to cross: ro keeps the original SFT answer, or keeps the regenerated SFT answer.
            ro.append(a)
            or_.append(b)
            continue
        base_ro = {"messages": [b["messages"][0], {"role": "assistant", "content": join(tr, ao)}]}
        base_or = {"messages": [a["messages"][0], {"role": "assistant", "content": join(to, ar)}]}
        base_ro.update({k: v for k, v in b.items() if k != "messages"})
        base_or.update({k: v for k, v in a.items() if k != "messages"})
        ro.append(base_ro)
        or_.append(base_or)
    out = {}
    for cell, rows in [("ro", ro), ("or", or_)]:
        path = os.path.join(DATA, f"train_{cell}.jsonl")
        write_new(path, rows)
        out[cell] = {"path": path, "rows": len(rows), "sha256": sha256(path)}
    manifest = {
        "design": "2x2 SFT-answer provenance x CoT provenance; 7999 aligned rows per cell",
        "source_oo": os.path.join(DATA, "train_oo.jsonl"),
        "source_rr": os.path.join(DATA, "train_rr.jsonl"),
        "rows_per_cell": len(oo),
        "cells": out,
    }
    with open(os.path.join(DATA, "manifest_full_ro_or.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

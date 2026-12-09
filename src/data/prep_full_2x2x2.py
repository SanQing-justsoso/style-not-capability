#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build eight full-data conditions: SFT background x CoT source x reasoning-answer source.

S0 = original fact + original no-CoT reasoning SFT
S1 = regenerated fact + regenerated no-CoT reasoning SFT
CoT/answer crossing applies to the 3157 reasoning rows that contain </think>.
"""
import hashlib
import json
import os

ROOT = "."
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "train_2x2x2")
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


def make_row(question, metadata, content):
    row = {"messages": [question, {"role": "assistant", "content": content}]}
    row.update(metadata)
    return row


def write_new(path, rows):
    if os.path.exists(path):
        raise FileExistsError(f"refusing to overwrite existing {path}")
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    oo = load(os.path.join(DATA, "train_oo.jsonl"))
    rr = load(os.path.join(DATA, "train_rr.jsonl"))
    if len(oo) != 7999 or len(rr) != 7999:
        raise ValueError(f"expected 7999 rows, got oo={len(oo)} rr={len(rr)}")
    os.makedirs(OUT, exist_ok=True)
    cells = {(sft, cell): [] for sft in ["s0", "s1"] for cell in ["oo", "ro", "or", "rr"]}
    think_rows = 0
    for i, (a, b) in enumerate(zip(oo, rr)):
        if a["messages"][0] != b["messages"][0]:
            raise ValueError(f"question mismatch at row {i}")
        meta_a = {k: v for k, v in a.items() if k != "messages"}
        meta_b = {k: v for k, v in b.items() if k != "messages"}
        if meta_a != meta_b:
            raise ValueError(f"metadata mismatch at row {i}")
        to, ao = split(a["messages"][1]["content"])
        tr, ar = split(b["messages"][1]["content"])
        if (to is None) != (tr is None):
            raise ValueError(f"thinking-marker mismatch at row {i}")
        if to is None:
            # No CoT: only the SFT background changes.
            for cell in ["oo", "ro", "or", "rr"]:
                cells[("s0", cell)].append(a)
                cells[("s1", cell)].append(b)
            continue
        think_rows += 1
        contents = {
            ("s0", "oo"): join(to, ao),
            ("s0", "ro"): join(tr, ao),
            ("s0", "or"): join(to, ar),
            ("s0", "rr"): join(tr, ar),
            ("s1", "oo"): join(to, ao),
            ("s1", "ro"): join(tr, ao),
            ("s1", "or"): join(to, ar),
            ("s1", "rr"): join(tr, ar),
        }
        for key, content in contents.items():
            sft, cell = key
            if key == ("s0", "oo"):
                cells[key].append(a)
                continue
            if key == ("s1", "rr"):
                cells[key].append(b)
                continue
            question = a["messages"][0] if sft == "s0" else b["messages"][0]
            metadata = meta_a if sft == "s0" else meta_b
            cells[key].append(make_row(question, metadata, content))
    if think_rows != 3157:
        raise ValueError(f"expected 3157 CoT rows, got {think_rows}")
    manifest = {"rows_per_cell": 7999, "cot_rows": think_rows, "no_cot_sft_rows": 7999 - think_rows, "cells": {}}
    for (sft, cell), rows in cells.items():
        path = os.path.join(OUT, f"{sft}_{cell}.jsonl")
        write_new(path, rows)
        manifest["cells"][f"{sft}_{cell}"] = {"path": path, "rows": len(rows), "sha256": sha256(path)}
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

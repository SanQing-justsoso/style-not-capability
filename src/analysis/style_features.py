#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""风格特征提取：从学生模型输出（剥离 <think> 后的最终答案）抽结构/词汇/话语标记特征。

输入：data/generations/{cell}_{group}/general_qa_{fact,reasoning}.jsonl
输出：data/style_features.csv（每行一条生成，含 cell/group/sub/idx 标签与 ~30 个特征）

设计要点：
  * 只用最终答案（与 v3 判分口径一致：strip_answer）
  * 剔除 finish_reason == "length" 的截断样本（截断与格相关，会泄漏标签）
  * 率类特征一律按每千字符归一，便于做"除去长度"的对照
"""
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.join(REPO, "data", "generations")
OUT = os.path.join(REPO, "data", "style_features.csv")

CELLS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
SUBS = ["fact", "reasoning"]

RE_HEAD = re.compile(r"^\s{0,3}#{1,6}\s", re.M)
RE_BULLET = re.compile(r"^\s{0,3}[-*•]\s", re.M)
RE_NUMITEM = re.compile(r"^\s{0,3}(\d+[.、)）]|[（(]\d+[)）])", re.M)
RE_BOLD = re.compile(r"\*\*[^*\n]+\*\*")
RE_TABLE = re.compile(r"^\s*\|.*\|\s*$", re.M)
RE_CODE = re.compile(r"```")
RE_SENT = re.compile(r"[。！？；!?;]+|\n+")
RE_DIGIT = re.compile(r"\d")
RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_ASCII = re.compile(r"[\x00-\x7f]")
RE_CJK_PUNCT = re.compile(r"[，。、；：？！（）《》【】—…]")
RE_PUNCT = re.compile(r"[，。、；：？！（）《》【】—…,.;:?!()\[\]\"']")
RE_MARKER = re.compile(r"首先|其次|再次|最后|综上|因此|所以|根据|按照|需要注意的是|值得注意的是|总而言之|小结")
RE_ENUM_PAREN = re.compile(r"[（(]\d{1,2}[)）]")
RE_COLON = re.compile(r"[：:]")
RE_QUOTE = re.compile(r"[「」“”\"']")
RE_PAREN = re.compile(r"[（()）]")
RE_ENG_WORD = re.compile(r"[A-Za-z]{2,}")


def strip_answer(content: str) -> str:
    return content.split("</think>")[-1] if "</think>" in content else content


def feats(a: str) -> dict:
    n = len(a)
    k = 1000.0 / n if n else 0.0
    lines = a.split("\n")
    paras = [p for p in re.split(r"\n\s*\n", a) if p.strip()]
    sents = [s for s in RE_SENT.split(a) if s.strip()]
    slen = [len(s) for s in sents] or [0]
    sm = sum(slen) / len(slen)
    sv = (sum((x - sm) ** 2 for x in slen) / len(slen)) ** 0.5
    n_punct = len(RE_PUNCT.findall(a))
    n_cjk_punct = len(RE_CJK_PUNCT.findall(a))
    first = lines[0].strip() if lines else ""
    return {
        "n_char": n,
        "n_para": len(paras),
        "n_line": len(lines),
        "n_head": len(RE_HEAD.findall(a)),
        "n_bullet": len(RE_BULLET.findall(a)),
        "n_numitem": len(RE_NUMITEM.findall(a)),
        "n_bold": len(RE_BOLD.findall(a)),
        "n_table": len(RE_TABLE.findall(a)),
        "n_code": len(RE_CODE.findall(a)),
        "digit_rate": len(RE_DIGIT.findall(a)) * k,
        "punct_rate": n_punct * k,
        "cjk_punct_ratio": (n_cjk_punct / n_punct) if n_punct else 0.0,
        "ascii_ratio": len(RE_ASCII.findall(a)) / n if n else 0.0,
        "cjk_rate": len(RE_CJK.findall(a)) / n if n else 0.0,
        "sent_mean": sm,
        "sent_std": sv,
        "sent_long_rate": sum(1 for x in slen if x > 60) / len(slen),
        "uniq_char_ratio": len(set(a)) / n if n else 0.0,
        "marker_rate": len(RE_MARKER.findall(a)) * k,
        "enum_paren_rate": len(RE_ENUM_PAREN.findall(a)) * k,
        "colon_rate": len(RE_COLON.findall(a)) * k,
        "quote_rate": len(RE_QUOTE.findall(a)) * k,
        "paren_rate": len(RE_PAREN.findall(a)) * k,
        "eng_word_rate": len(RE_ENG_WORD.findall(a)) * k,
        "newline_rate": a.count("\n") * k,
        "avg_line_len": n / len(lines) if lines else 0.0,
        "first_is_head": 1.0 if RE_HEAD.match(first + "\n") else 0.0,
        "first_has_colon": 1.0 if RE_COLON.search(first[:20]) else 0.0,
        "starts_answer": 1.0 if first.startswith(("答：", "答:", "回答：", "回答:")) else 0.0,
    }


def main():
    rows = []
    skipped_len = 0
    skipped_empty = 0
    for d in sorted(os.listdir(ROOT)):
        if not os.path.isdir(os.path.join(ROOT, d)):
            continue
        parts = d.split("_")
        if len(parts) < 3:
            continue
        cell = "_".join(parts[:2])
        group = "_".join(parts[2:])
        if cell not in CELLS:
            continue
        for sub in SUBS:
            p = os.path.join(ROOT, d, f"general_qa_{sub}.jsonl")
            if not os.path.exists(p):
                continue
            for line in open(p, encoding="utf-8", errors="replace"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                mo = r.get("model_output") or {}
                ch = (mo.get("choices") or [{}])[0]
                if ch.get("finish_reason") == "length":
                    skipped_len += 1
                    continue
                content = (ch.get("message") or {}).get("content") or ""
                ans = strip_answer(content)
                if not ans.strip():
                    skipped_empty += 1
                    continue
                f = feats(ans)
                f.update({
                    "cell": cell, "group": group, "sub": sub, "idx": r.get("index"),
                    "sft": cell[1], "cot": cell[3], "ans_src": cell[4],
                    "mode": "nothink" if "nothink" in group else "think",
                })
                rows.append(f)
    if not rows:
        print("没有读到任何预测文件，检查路径：", ROOT)
        return 1
    cols = ["cell", "group", "sub", "idx", "sft", "cot", "ans_src", "mode"] + \
           [c for c in rows[0] if c not in ("cell", "group", "sub", "idx", "sft", "cot", "ans_src", "mode")]
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"写出 {len(rows)} 行 → {OUT}")
    print(f"跳过：截断 {skipped_len}，空答案 {skipped_empty}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

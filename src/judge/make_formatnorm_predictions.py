#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成"去 markdown 标记"的预测副本（做法 A：只去标记，保留换行）。

只处理最终答案部分（</think> 之后），思考段原样保留（判分时会被剥离）。
输出到 judge_stage/formatnorm/{group}/predictions/{cell}/general_qa_{sub}.jsonl
其余字段与原预测文件完全一致，便于判分脚本直接复用。
"""
import json
import os
import re

PRED = "data/generations"
STAGE = "data/judge_stage/formatnorm"
GROUPS = ["g1_think_official", "g3_think_presence0"]
CELLS = ["s0_or", "s1_or"]          # 只重判 R 来源格；O 格去格式后一字不变，复用旧判分
SUBS = ["fact", "reasoning"]


def demd(a: str) -> str:
    """去 markdown 标记，保留全部文字与换行。

    去掉：标题 #、加粗 **、无序列表符、行首有序编号（含数字）、行内枚举 （n）。
    保留：所有文字、换行、段落结构、其余标点。
    """
    a = re.sub(r"^\s{0,3}#{1,6}\s+", "", a, flags=re.M)              # 标题
    a = re.sub(r"\*\*(.+?)\*\*", r"\1", a, flags=re.S)                # 加粗
    a = re.sub(r"^\s{0,3}[-*•]\s+", "", a, flags=re.M)                # 无序列表符
    a = re.sub(r"^\s{0,3}\d{1,2}[.、)）]\s+", "", a, flags=re.M)      # 行首有序编号
    a = re.sub(r"[（(]\d{1,2}[)）]", "", a)                            # 行内枚举 （1）（2）
    a = re.sub(r"[ \t]+\n", "\n", a)
    a = re.sub(r"\n{3,}", "\n\n", a)
    return a.strip()


def transform(content: str) -> str:
    if "</think>" in content:
        head, tail = content.split("</think>", 1)
        return head + "</think>" + demd(tail)
    return demd(content)


def main():
    total = 0
    changed = 0
    for g in GROUPS:
        for c in CELLS:
            src_dir = os.path.join(PRED, f"{c}_{g}")
            dst_dir = os.path.join(STAGE, g, "predictions", c)
            os.makedirs(dst_dir, exist_ok=True)
            for sub in SUBS:
                src = os.path.join(src_dir, f"general_qa_{sub}.jsonl")
                dst = os.path.join(dst_dir, f"general_qa_{sub}.jsonl")
                n = 0
                with open(src, encoding="utf-8", errors="replace") as fin, \
                        open(dst, "w", encoding="utf-8") as fout:
                    for line in fin:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        ch = ((r.get("model_output") or {}).get("choices") or [{}])[0]
                        msg = ch.get("message") or {}
                        content = msg.get("content") or ""
                        new = transform(content)
                        if new != content:
                            changed += 1
                        msg["content"] = new
                        ch["message"] = msg
                        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                        n += 1
                total += n
                print(f"{c}_{g}/{sub}: {n} 条 → {dst}")
    print(f"合计 {total} 条，其中内容发生变化 {changed} 条")


if __name__ == "__main__":
    main()

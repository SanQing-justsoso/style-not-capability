#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修正口径判分（v3）：只依据源文、只判最终答案、1-5 四维、可多裁判。

与旧口径的差别：
  1. 裁判输入只给【源文原文】，不给 deepseek 生成的【参考答案】（消除自产自评）
  2. think 模型先剥离 </think> 前的思考，只判最终答案（消除思考光环）
  3. 保留 1-5 四维，主指标为 faithfulness>=4 占比 + overall 均值
  4. 支持多裁判（默认 deepseek + kimi-k3），并报告跨裁判一致性

用法：
  python judge_corrected.py <run_dir> <model_id> [每子集抽样数=0(全量)] [裁判1,裁判2,...]
结果：scripts/v3_<run_tag>_<model_id>.jsonl（断点续跑）
"""
import json
import os
import re
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = "."
PROMPT = open(os.path.join(ROOT, "prompts", "judge_prompt_v3.txt"), encoding="utf-8").read()
JSON_TAIL = ('\n\nReply with a single JSON object and no other text, containing these required keys '
             '(additional keys are allowed):\n'
             '- "faithfulness": integer 1-5\n- "correctness": integer 1-5\n'
             '- "completeness": integer 1-5\n- "professionalism": integer 1-5\n'
             '- "overall": integer 1-5\n- "reason": string\n')
API_KEY = [l.split("=", 1)[1].strip() for l in open(os.path.join(ROOT, "config", "judge.env")) if l.startswith("JUDGE_API_KEY")][0]
URL = os.environ.get("JUDGE_API_URL", "https://api.example.com/v1/chat/completions")
SUBSETS = ["fact", "reasoning"]
DIMS = ["faithfulness", "correctness", "completeness", "professionalism", "overall"]
EXPECTED = {"fact": 385, "reasoning": 615}
SKIP_LENGTH = os.environ.get("SKIP_LENGTH", "1") == "1"


def predictions_complete(run_dir, model_id):
    for sub, n in EXPECTED.items():
        p = os.path.join(run_dir, "predictions", model_id, f"general_qa_{sub}.jsonl")
        if not os.path.exists(p):
            return False
        cnt = sum(1 for _ in open(p, encoding="utf-8"))
        if cnt < n:
            print(f"  {sub}: {cnt}/{n}", flush=True)
            return False
    return True


def strip_answer(content):
    return content.split("</think>")[-1] if "</think>" in content else content


def load_items(run_dir, model_id, per_sub):
    """返回 [(sub, idx, question, source, answer)]；answer 已剥离思考"""
    out = []
    for sub in SUBSETS:
        pp = os.path.join(run_dir, "predictions", model_id, f"general_qa_{sub}.jsonl")
        gp = os.path.join(ROOT, "data", "general_qa", sub + ".jsonl")
        if not os.path.exists(pp):
            print(f"  [跳过] 无预测文件 {pp}")
            continue
        golds = {}
        for i, line in enumerate(open(gp, encoding="utf-8")):
            r = json.loads(line)
            gold = r["response"]
            src = gold.split("【源文原文】", 1)[1] if "【源文原文】" in gold else gold
            golds[i] = src
        for line in open(pp, encoding="utf-8"):
            r = json.loads(line)
            idx = r["index"]
            mo = r.get("model_output") or {}
            choice = (mo.get("choices") or [{}])[0]
            if SKIP_LENGTH and choice.get("finish_reason") == "length":
                continue
            content = (choice.get("message") or {}).get("content") or ""
            q = r["messages"][0]["content"]
            out.append((sub, idx, q, golds.get(idx, ""), strip_answer(content)))
        if per_sub and per_sub < len([x for x in out if x[0] == sub]):
            out = [x for x in out if x[0] != sub] + [x for x in out if x[0] == sub][:per_sub]
    return out


def judge(model, q, src, ans):
    p = PROMPT.replace("{question}", q).replace("{source}", src).replace("{answer}", ans) + JSON_TAIL
    # kimi-k3.1-pro 的部分上游只接受 temperature=1（实测 temperature=0 间歇性 400）
    temp = 1 if model.startswith("kimi") else 0
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": p}],
                       "max_tokens": int(os.environ.get("JUDGE_MAX_TOKENS", "8192")), "temperature": temp}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"})
    content = ""
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=int(os.environ.get("JUDGE_TIMEOUT", "120"))) as r:
                content = json.load(r)["choices"][0]["message"]["content"]
            break
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    else:
        return None, f"ERR {type(last_err).__name__}: {last_err}"[:300]
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return None, content[:300]
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None, content[:300]
    dims = {k: d.get(k) for k in DIMS}
    if not all(isinstance(v, (int, float)) and 1 <= v <= 5 for v in dims.values()):
        return None, d.get("reason", "")
    return dims, d.get("reason", "") or ""


def main():
    run_dir = sys.argv[1]
    model_id = sys.argv[2]
    if os.environ.get("WAIT") == "1":
        print("等待 predictions 齐全后开始判分（每 60s 检查一次）...", flush=True)
        while not predictions_complete(run_dir, model_id):
            time.sleep(60)
        print("predictions 已齐全，开始判分", flush=True)
    elif not predictions_complete(run_dir, model_id):
        print("predictions 不完整，退出（如要等待齐全请设 WAIT=1）")
        return
    per_sub = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    judges = (sys.argv[4].split(",") if len(sys.argv) > 4
              else ["deepseek-v4.1-flash-1017", "kimi-k3"])
    tag = os.path.basename(os.path.normpath(run_dir))
    out_path = os.environ.get("OUT_PATH") or os.path.join(ROOT, "data", "judge_stage", f"v3_{tag}_{model_id}.jsonl")
    done = set()
    rows = []
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            rows.append(r)
            if r.get("dims"):
                done.add((r["judge"], r["sub"], r["idx"]))
    items = load_items(run_dir, model_id, per_sub)
    print(f"题目 {len(items)} 条 × 裁判 {len(judges)} = {len(items)*len(judges)} 次（已完成 {len(done)}）", flush=True)

    tasks = [(j, sub, idx, q, src, ans) for (sub, idx, q, src, ans) in items for j in judges
             if (j, sub, idx) not in done]
    fout = open(out_path, "a", encoding="utf-8")
    cnt = 0
    with ThreadPoolExecutor(max_workers=int(os.environ.get("JUDGE_WORKERS", "8"))) as ex:
        for (j, sub, idx, q, src, ans), (dims, reason) in zip(
                tasks, ex.map(lambda t: judge(t[0], t[3], t[4], t[5]), tasks)):
            rec = dict(judge=j, sub=sub, idx=idx, dims=dims, reason=reason)
            rows.append(rec)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            cnt += 1
            if cnt % 40 == 0:
                print(f"  {cnt}/{len(tasks)}", flush=True)
    fout.close()

    print("\n===== 修正口径 v3（源文 only · 仅最终答案 · 1-5）=====")
    for j in judges:
        rs = [r for r in rows if r["judge"] == j and r.get("dims")]
        if not rs:
            continue
        ov = [r["dims"]["overall"] for r in rs]
        fth = [r["dims"]["faithfulness"] for r in rs]
        print(f"{j}: n={len(rs)} overall均值={statistics.mean(ov):.2f}/5 "
              f"中位={statistics.median(ov):.0f} faithfulness均值={statistics.mean(fth):.2f} "
              f"faithfulness>=4 {sum(1 for x in fth if x>=4)/len(fth)*100:.1f}% "
              f"overall>=4 {sum(1 for x in ov if x>=4)/len(ov)*100:.1f}%")
    # 跨裁判一致性
    if len(judges) >= 2:
        a, b = judges[0], judges[1]
        pa = {(r["sub"], r["idx"]): r["dims"]["overall"] for r in rows if r["judge"] == a and r.get("dims")}
        pb = {(r["sub"], r["idx"]): r["dims"]["overall"] for r in rows if r["judge"] == b and r.get("dims")}
        ks = [k for k in pa if k in pb]
        if ks:
            print(f"\n跨裁判 overall: n={len(ks)} 均值差={statistics.mean(pb[k]-pa[k] for k in ks):+.2f} "
                  f"完全一致={statistics.mean(1 if pa[k]==pb[k] else 0 for k in ks)*100:.0f}% "
                  f"|差|<=1={statistics.mean(1 if abs(pb[k]-pa[k])<=1 else 0 for k in ks)*100:.0f}%")


if __name__ == "__main__":
    main()

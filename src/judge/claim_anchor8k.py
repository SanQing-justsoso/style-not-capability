#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""correctness 锚点：逐条事实陈述核查（claim-level verification）。

与主判分不同：主判分给 1-5 的整体印象分；这里把答案拆成原子事实陈述，
逐条判断能否在源文中找到依据，输出 n_claims / n_supported。
100 道事实题 x {s0_oo, s0_or} x {原样, 去标记} x {qwen4-max, kimi-k3.1-pro} = 800 次调用。
"""
import json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = "."
PRED = os.path.join(ROOT, "data", "generations")
GOLD = os.path.join(ROOT, "data", "general_qa", "fact.jsonl")
OUT = "./data/claim_anchor_out8k.jsonl"
KEY = [l.split("=",1)[1].strip() for l in open(os.path.join(ROOT, "config", "judge.env")) if l.startswith("JUDGE_API_KEY")][0]
URL = os.environ.get("JUDGE_API_URL", "https://api.example.com/v1/chat/completions")
GROUP = "g1_think_official"
CELLS = ["s0_oo", "s0_or"]
VERIFIERS = ["qwen4-max", "kimi-k3.1-pro"]
N_Q = 100

PROMPT = """你是航空发动机领域的事实核查专家。请把【模型答复】拆成若干条独立的事实性陈述，逐条判断该陈述能否在【源文原文】中找到依据。

【问题】
{question}

【源文原文】
{source}

【模型答复】
{answer}

要求：
1. 只统计事实性陈述（具体数值、型号、机理、部件关系、结论）；忽略寒暄、过渡句和纯结构性表述。
2. 每条陈述标记 supported（源文中有依据）或 unsupported（源文无依据，或与源文矛盾）。
3. 不要因为答复的格式、排版或详略而增减判断。

只输出一个 JSON 对象，不要其他文字：
{{"n_claims": 整数, "n_supported": 整数}}"""

def demd(a):
    a = re.sub(r"^\s{0,3}#{1,6}\s+", "", a, flags=re.M)
    a = re.sub(r"\*\*(.+?)\*\*", r"\1", a, flags=re.S)
    a = re.sub(r"^\s{0,3}[-*•]\s+", "", a, flags=re.M)
    a = re.sub(r"^\s{0,3}\d{1,2}[.、)）]\s+", "", a, flags=re.M)
    a = re.sub(r"[（(]\d{1,2}[)）]", "", a)
    a = re.sub(r"[ \t]+\n", "\n", a)
    a = re.sub(r"\n{3,}", "\n\n", a)
    return a.strip()

def strip_answer(c):
    if "</think>" in c: return c.split("</think>",1)[1].strip()
    return c.strip()

def load():
    gold = {}
    for i, l in enumerate(open(GOLD, encoding="utf-8")):
        r = json.loads(l)
        g = r["response"]
        gold[i] = (r["messages"][0]["content"], g.split("【源文原文】",1)[1] if "【源文原文】" in g else g)
    ans = {}
    for cell in CELLS:
        d = os.path.join(PRED, f"{cell}_{GROUP}")
        for fn in ("general_qa_fact.jsonl",):
            p = os.path.join(d, fn)
            if not os.path.exists(p): continue
            for l in open(p, encoding="utf-8"):
                r = json.loads(l)
                mo = r.get("model_output") or {}
                c = ((mo.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                ans[(cell, r["index"])] = strip_answer(c)
    return gold, ans

def call(model, q, src, a):
    p = PROMPT.replace("{question}", q).replace("{source}", src).replace("{answer}", a)
    body = json.dumps({"model": model, "messages":[{"role":"user","content":p}],
                       "max_tokens": 8192, "temperature": 0}).encode()
    for att in range(4):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Authorization":"Bearer "+KEY, "Content-Type":"application/json"})
            with urllib.request.urlopen(req, timeout=300) as f:
                raw = f.read().decode("utf-8")
            txt = json.loads(raw)["choices"][0]["message"]["content"]
            m = re.search(r"\{[^{}]*\}", txt, re.S)
            if m:
                d = json.loads(m.group(0))
                if "n_claims" in d and "n_supported" in d:
                    return int(d["n_claims"]), int(d["n_supported"])
        except Exception:
            time.sleep(2*(att+1))
    return None, None

def main():
    gold, ans = load()
    idxs = sorted(gold)[:N_Q]
    tasks = []
    for i in idxs:
        q, src = gold[i]
        for cell in CELLS:
            a = ans.get((cell, i), "")
            if not a: continue
            for fmt in ("asis", "demd"):
                aa = a if fmt == "asis" else demd(a)
                for v in VERIFIERS:
                    tasks.append((i, cell, fmt, v, q, src, aa))
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            try:
                d = json.loads(l); done.add((d["idx"], d["cell"], d["fmt"], d["verifier"]))
            except Exception: pass
    todo = [t for t in tasks if (t[0], t[1], t[2], t[3]) not in done]
    print(f"任务 {len(tasks)}，已完成 {len(done)}，待跑 {len(todo)}", flush=True)
    fh = open(OUT, "a", encoding="utf-8")
    def work(t):
        i, cell, fmt, v, q, src, aa = t
        nc, ns = call(v, q, src, aa)
        return {"idx": i, "cell": cell, "fmt": fmt, "verifier": v,
                "n_claims": nc, "n_supported": ns}
    with ThreadPoolExecutor(max_workers=128) as ex:
        for k, r in enumerate(ex.map(work, todo), 1):
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if k % 100 == 0:
                fh.flush(); print(f"  {k}/{len(todo)}", flush=True)
    fh.close()
    print("完成")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只生成、不判分：向 vLLM 端点批量生成答案，落盘为 EvalScope 兼容格式（供 v3 判分）。

用法：
  API_URL=http://127.0.0.1:8000/v1 OUT_DIR=outputs/xxx/predictions/base-rerun \
  WORKERS=16 python gen_only.py
断点续跑：已有 index 自动跳过；文件末尾半行会自动截断修复。
"""
import json
import os
import random
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = "data"
DATA = os.path.join(ROOT, "data/general_qa")
SUBSETS = ["fact", "reasoning"]
API = os.environ.get("API_URL", "http://127.0.0.1:8000/v1").rstrip("/")
MODEL = os.environ.get("MODEL_NAME", "qwen38_27B")
OUT = os.path.join(ROOT, os.environ.get("OUT_DIR", "outputs/20261103_094538/predictions/base-rerun"))
WORKERS = int(os.environ.get("WORKERS", "16"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
THINKING = os.environ.get("THINKING") == "1"
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))
TOP_K = int(os.environ.get("TOP_K", "20"))
TOP_P = float(os.environ.get("TOP_P", "0.95"))
PRESENCE_PENALTY = float(os.environ.get("PRESENCE_PENALTY", "1.5"))
MIN_P = float(os.environ.get("MIN_P", "0.0"))
REPETITION_PENALTY = float(os.environ.get("REPETITION_PENALTY", "1.0"))
REASONING_EFFORT = os.environ.get("REASONING_EFFORT", "")  # 如 xhigh / high；空=不传
PILOT_SEED = int(os.environ.get("PILOT_SEED", "42"))
PILOT_N = {
    "fact": int(os.environ.get("PILOT_FACT", "40")),
    "reasoning": int(os.environ.get("PILOT_REASONING", "60")),
}


def repair_and_load(path):
    """返回 (已有 index 集合, 有效记录数)；修复末尾半行"""
    if not os.path.exists(path):
        return set(), 0
    good, bad_tail = [], False
    with open(path, "rb") as f:
        raw = f.read()
    lines = raw.split(b"\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            r = json.loads(line.decode("utf-8"))
            good.append(r)
        except Exception:
            if i >= len(lines) - 2:
                bad_tail = True
            else:
                print(f"  [警告] 跳过中间坏行 (line {i})")
    if bad_tail or (raw and not raw.endswith(b"\n")):
        with open(path, "w", encoding="utf-8") as f:
            for r in good:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  [修复] {os.path.basename(path)} 截断到 {len(good)} 条")
    return {r["index"] for r in good}, len(good)


def call(q):
    ctk = {"enable_thinking": THINKING}
    if REASONING_EFFORT:
        ctk["reasoning_effort"] = REASONING_EFFORT
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": q}],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "top_k": TOP_K,
        "top_p": TOP_P,
        "min_p": MIN_P,
        "repetition_penalty": REPETITION_PENALTY,
        "presence_penalty": PRESENCE_PENALTY,
        "chat_template_kwargs": ctk,
    }).encode()
    req = urllib.request.Request(API + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
    last = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=int(os.environ.get("TIMEOUT", "600"))) as r:
                return json.load(r)
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise last


def main():
    os.makedirs(OUT, exist_ok=True)
    all_tasks = []
    for sub in SUBSETS:
        src = [json.loads(l) for l in open(os.path.join(DATA, sub + ".jsonl"), encoding="utf-8")]
        path = os.path.join(OUT, f"general_qa_{sub}.jsonl")
        done, n = repair_and_load(path)
        items = list(enumerate(src))
        pilot_n = PILOT_N.get(sub, 0)
        if pilot_n > 0:
            rng = random.Random(PILOT_SEED + (0 if sub == "fact" else 1))
            chosen = set(rng.sample(range(len(items)), min(pilot_n, len(items))))
            items = [(i, r) for i, r in items if i in chosen]
        pending = [(i, r) for i, r in items if i not in done]
        print(f"{sub}: 选定 {len(items)} 条，已有 {n} 条，待生成 {len(pending)} 条", flush=True)
        for i, r in pending:
            q = r["messages"][-1]["content"]
            all_tasks.append((sub, i, q, path))

    if not all_tasks:
        print("全部已生成，无需操作")
        return
    print(f"共 {len(all_tasks)} 条，并发 {WORKERS}", flush=True)
    files = {}
    for sub, _, _, path in all_tasks:
        files.setdefault(path, open(path, "a", encoding="utf-8"))
    cnt = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(call, q): (sub, i, q, path) for sub, i, q, path in all_tasks}
        for fut in as_completed(futs):
            sub, i, q, path = futs[fut]
            try:
                out = fut.result()
            except Exception as e:
                print(f"  [失败] {sub}#{i}: {e}", flush=True)
                continue
            rec = {
                "index": i,
                "model": MODEL,
                "model_output": out,
                "messages": [{"role": "user", "content": q},
                             {"role": "assistant", "content": ((out.get("choices") or [{}])[0].get("message") or {}).get("content", "")}],
                "agent_trace": None,
                "metadata": {},
            }
            files[path].write(json.dumps(rec, ensure_ascii=False) + "\n")
            files[path].flush()
            cnt += 1
            if cnt % 20 == 0:
                rate = cnt / max(1e-9, time.time() - t0)
                print(f"  {cnt}/{len(all_tasks)}  {rate:.1f} 条/s", flush=True)
    for f in files.values():
        f.close()
    print(f"完成：{cnt}/{len(all_tasks)}，用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

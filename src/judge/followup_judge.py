#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Follow-up judge experiments for the 2x2 provenance audit.

Tasks:
  1) format stripping: rr answers with markdown/list formatting removed
  2) reference padding: oo answers padded with verbatim reference text to rr median length
  3) answer-paired cross-judge: same candidate answers scored by two judge families

Outputs are JSONL and resumable. API key is read from JUDGE_API_KEY.
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import random
import re
import ssl
import statistics
import time
import urllib.error
import urllib.request
from collections import defaultdict

ROOT = "."
URL = os.environ.get("JUDGE_API_URL", "https://api.example.com/v1/chat/completions")
PROMPT = open(os.path.join(ROOT, "prompts", "judge_prompt_v3.txt"), encoding="utf-8").read()
SSL_CTX = ssl._create_unverified_context()
CELLS = ["oo", "ro", "or", "rr"]


def load_eval():
    data = {}
    for sub in ["fact", "reasoning"]:
        path = os.path.join(ROOT, "data", "general_qa", sub + ".jsonl")
        with open(path, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                data[(sub, idx)] = {
                    "question": r["messages"][0]["content"],
                    "reference": r["response"],
                }
    return data


def load_predictions():
    preds = {}
    for cell in CELLS:
        for sub in ["fact", "reasoning"]:
            path = os.path.join(
                ROOT,
                "data",
                "generations_pilot",
                f"{cell}_think_t06",
                f"general_qa_{sub}.jsonl",
            )
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    content = r["model_output"]["choices"][0]["message"]["content"]
                    answer = content.split("</think>", 1)[1].strip() if "</think>" in content else content.strip()
                    preds[(cell, sub, r["index"])] = answer
    return preds


def strip_format(text):
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.M)
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def pad_with_reference(answer, reference, target_len=608):
    if len(answer) >= target_len:
        return answer
    need = target_len - len(answer)
    chunk = reference[:need]
    return answer + "\n\n**补充依据**\n- " + chunk


def parse_json(content):
    if not content:
        return None
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def judge_one(model, question, reference, answer, api_key):
    prompt = PROMPT.replace("{question}", question).replace("{source}", reference).replace("{answer}", answer)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4096,
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request(
        URL,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    last = None
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=600, context=SSL_CTX) as resp:
                payload = json.load(resp)
            content = payload["choices"][0]["message"].get("content") or ""
            dims = parse_json(content)
            if dims is None:
                raise ValueError(f"unparseable judge output: {content[:200]}")
            return dims
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 429:
                time.sleep(min(120, 10 * (attempt + 1)))
            else:
                time.sleep(3 * (attempt + 1))
        except Exception as exc:
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"judge failed after retries: {last}")


def read_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("dims"):
                    done.add((r["judge"], r["task"], r["sub"], r["idx"]))
    return done


def run_tasks(tasks, out_path, api_key, workers=16):
    done = read_done(out_path)
    pending = [t for t in tasks if (t["judge"], t["task"], t["sub"], t["idx"]) not in done]
    print(f"[resume] done={len(done)} pending={len(pending)} out={out_path}", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fout = open(out_path, "a", encoding="utf-8")

    def work(t):
        started = time.time()
        try:
            dims = judge_one(t["judge"], t["question"], t["reference"], t["answer"], api_key)
            return {
                "judge": t["judge"],
                "task": t["task"],
                "sub": t["sub"],
                "idx": t["idx"],
                "dims": dims,
                "elapsed_s": round(time.time() - started, 2),
                "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
        except Exception as exc:
            return {
                "judge": t["judge"],
                "task": t["task"],
                "sub": t["sub"],
                "idx": t["idx"],
                "dims": None,
                "error": str(exc),
                "elapsed_s": round(time.time() - started, 2),
                "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }

    count = 0
    per_judge = defaultdict(lambda: [0, 0.0])
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(work, t) for t in pending]
        for future in concurrent.futures.as_completed(futures):
            rec = future.result()
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            count += 1
            per_judge[rec["judge"]][0] += 1
            per_judge[rec["judge"]][1] += rec["elapsed_s"]
            if count % 50 == 0:
                stats = {j: {"n": v[0], "mean_s": round(v[1] / v[0], 1)} for j, v in sorted(per_judge.items())}
                print(f"  {count}/{len(pending)} per_judge={stats}", flush=True)
    fout.close()
    print(f"[done] wrote={count}", flush=True)


def build_format_pad_tasks(eval_data, preds):
    rr_lens = [len(preds[("rr", sub, idx)]) for (sub, idx) in eval_data]
    target = int(statistics.median(rr_lens))
    print(f"[format-pad] target_len={target}", flush=True)
    tasks = []
    for (sub, idx), item in eval_data.items():
        rr = preds[("rr", sub, idx)]
        oo = preds[("oo", sub, idx)]
        tasks.append({
            "judge": "deepseek-v4.1-flash-1017",
            "task": "rr_format_stripped",
            "sub": sub,
            "idx": idx,
            "question": item["question"],
            "reference": item["reference"],
            "answer": strip_format(rr),
        })
        tasks.append({
            "judge": "deepseek-v4.1-flash-1017",
            "task": "oo_reference_padded",
            "sub": sub,
            "idx": idx,
            "question": item["question"],
            "reference": item["reference"],
            "answer": pad_with_reference(oo, item["reference"], target),
        })
    return tasks


def build_cross_judge_tasks(eval_data, preds, n=500):
    keys = sorted(eval_data)
    rng = random.Random(7)
    rng.shuffle(keys)
    # Balanced by fact/reasoning.
    picked = []
    for sub in ["fact", "reasoning"]:
        sub_keys = [k for k in keys if k[0] == sub]
        picked.extend(sub_keys[: n // 2])
    tasks = []
    for sub, idx in picked:
        item = eval_data[(sub, idx)]
        for cell in CELLS:
            for judge in ["deepseek-v4.1-flash-1017", "qwen3.8-max", "qwen4-max", "glm-5.3", "kimi-k3.1-pro"]:
                tasks.append({
                    "judge": judge,
                    "task": f"cross_{cell}",
                    "sub": sub,
                    "idx": idx,
                    "question": item["question"],
                    "reference": item["reference"],
                    "answer": preds[(cell, sub, idx)],
                })
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["format_pad", "cross_judge", "all"], default="all")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cross-n", type=int, default=500)
    args = ap.parse_args()
    api_key = os.environ["JUDGE_API_KEY"]
    eval_data = load_eval()
    preds = load_predictions()

    if args.mode in ["format_pad", "all"]:
        tasks = build_format_pad_tasks(eval_data, preds)
        run_tasks(tasks, os.path.join(ROOT, "data", "judge_stage", "followup_judge_format_pad.jsonl"), api_key, args.workers)

    if args.mode in ["cross_judge", "all"]:
        tasks = build_cross_judge_tasks(eval_data, preds, args.cross_n)
        run_tasks(tasks, os.path.join(ROOT, "data", "judge_stage", "followup_cross_judge.jsonl"), api_key, args.workers)


if __name__ == "__main__":
    main()

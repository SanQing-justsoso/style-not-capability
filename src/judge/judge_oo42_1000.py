#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Judge oo seed42/max10240 answers with the original v3 rubric."""
import argparse
import concurrent.futures
import datetime
import json
import os
import re
import ssl
import statistics
import time
import urllib.error
import urllib.request
from collections import defaultdict

ROOT = "."
EVAL_ROOT = os.path.join(ROOT, "data", "legacy", "eval", "followup_oo_seed42_max10240")
URL = os.environ.get("JUDGE_API_URL", "https://api.example.com/v1/chat/completions")
PROMPT = open(os.path.join(ROOT, "prompts", "judge_prompt_v3.txt"), encoding="utf-8").read()
SSL_CTX = ssl._create_unverified_context()


def load_eval():
    data = {}
    for sub in ["fact", "reasoning"]:
        path = os.path.join(ROOT, "data", "general_qa", sub + ".jsonl")
        with open(path, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                data[(sub, idx)] = {"question": r["messages"][0]["content"], "reference": r["response"]}
    return data


def load_predictions(smoke=False):
    preds = {}
    if smoke:
        path = os.path.join(EVAL_ROOT, "smoke20.jsonl")
        meta = [json.loads(l) for l in open(os.path.join(EVAL_ROOT, "data/smoke20_meta.jsonl"), encoding="utf-8")]
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        if len(rows) != len(meta):
            raise ValueError(f"smoke rows={len(rows)} meta={len(meta)}")
        for m, r in zip(meta, rows):
            preds[(m["sub"], m["idx"])] = r["response"]
        return preds
    for sub in ["fact", "reasoning"]:
        path = os.path.join(EVAL_ROOT, f"{sub}.jsonl")
        with open(path, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                preds[(sub, idx)] = r["response"]
    return preds


def answer_only(text):
    return text.split("</think>", 1)[1].strip() if "</think>" in text else text.strip()


def parse_json(content):
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def judge_one(model, question, reference, answer, api_key, max_tokens):
    prompt = PROMPT.replace("{question}", question).replace("{source}", reference).replace("{answer}", answer)
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json",
                                                          "Authorization": f"Bearer {api_key}"})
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
            time.sleep(min(120, 10 * (attempt + 1)) if exc.code == 429 else 3 * (attempt + 1))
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
                    done.add((r["judge"], r["sub"], r["idx"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-v4.1-flash-1017")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--output", default="")
    args = ap.parse_args()
    api_key = os.environ["JUDGE_API_KEY"]
    eval_data = load_eval()
    preds = load_predictions(args.smoke)
    out_path = args.output or os.path.join(EVAL_ROOT, "judge_smoke20.jsonl" if args.smoke else "judge_deepseek.jsonl")
    done = read_done(out_path)
    pending = []
    for (sub, idx), response in sorted(preds.items()):
        if (args.model, sub, idx) in done:
            continue
        item = eval_data[(sub, idx)]
        pending.append({"judge": args.model, "sub": sub, "idx": idx, "question": item["question"],
                        "reference": item["reference"], "answer": answer_only(response)})
    print(f"[resume] done={len(done)} pending={len(pending)} out={out_path}", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fout = open(out_path, "a", encoding="utf-8")

    def work(t):
        started = time.time()
        try:
            dims = judge_one(t["judge"], t["question"], t["reference"], t["answer"], api_key, args.max_tokens)
            return {k: t[k] for k in ["judge", "sub", "idx"]} | {"dims": dims, "elapsed_s": round(time.time() - started, 2),
                                                                  "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        except Exception as exc:
            return {k: t[k] for k in ["judge", "sub", "idx"]} | {"dims": None, "error": str(exc),
                                                                  "elapsed_s": round(time.time() - started, 2),
                                                                  "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}

    count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(work, t) for t in pending]
        for future in concurrent.futures.as_completed(futures):
            rec = future.result()
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            count += 1
            if count % 50 == 0:
                print(f"  {count}/{len(pending)}", flush=True)
    fout.close()
    print(f"[done] wrote={count}", flush=True)


if __name__ == "__main__":
    main()

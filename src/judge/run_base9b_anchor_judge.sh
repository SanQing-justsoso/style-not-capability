#!/bin/bash
# Judge the base9b anchor cells (DeepSeek, v3 source-only), then write BASE_ANCHOR_SUMMARY.
set -euo pipefail
eval_root=data
root=.
pred_root=$eval_root/generations
stage_root=$eval_root/judge_stage/main_grid
judge_root=$eval_root/judge_outputs/main_grid
log_dir=$root/logs/judge
python_bin=/usr/bin/python3
groups=(g1_think_official g5_nothink_general g6_nothink_reasoning g8_nothink_t0)
mkdir -p "$stage_root/base9b/predictions" "$judge_root" "$log_dir"

echo "[$(date -Is)] [base] waiting for 4 complete prediction dirs"
while :; do
  done_n=0
  for g in "${groups[@]}"; do
    ok=1
    for sub in fact:385 reasoning:615; do
      s=${sub%%:*}; n=${sub##*:}
      c=$(python3 -c "
import json
p='$pred_root/base9b_${g}/general_qa_${s}.jsonl'
try:
    ids={json.loads(l)['index'] for l in open(p,encoding='utf-8') if l.strip()}
    print(1 if ids==set(range($n)) else 0)
except Exception: print(0)")
      [[ $c == 1 ]] || ok=0
    done
    done_n=$((done_n+ok))
  done
  [[ $done_n -eq 4 ]] && break
  sleep 60
done
echo "[$(date -Is)] [base] predictions complete"
for g in "${groups[@]}"; do
  ln -sfn "$pred_root/base9b_${g}" "$stage_root/base9b/predictions/base9b_${g}"
done
# judge script expects predictions/<model_id>/... ; use per-group stage dirs instead
for g in "${groups[@]}"; do
  mkdir -p "$stage_root/base9b_$g/predictions"
  ln -sfn "$pred_root/base9b_${g}" "$stage_root/base9b_$g/predictions/base9b"
  out=$judge_root/base9b_${g}.jsonl
  log=$log_dir/base9b_${g}_deepseek.log
  echo "[$(date -Is)] [base start] $g deepseek workers=16"
  OUT_PATH="$out" JUDGE_WORKERS=16 JUDGE_TIMEOUT=600 JUDGE_MAX_TOKENS=16384 SKIP_LENGTH=1 \
    "$python_bin" "src/judge/judge_corrected_2x2x2.py" \
    "$stage_root/base9b_$g" base9b 0 deepseek-v4.1-flash-1017 >>"$log" 2>&1
  echo "[$(date -Is)] [base done] $g"
done

python3 - <<'PY'
import json,os,statistics
pred_root="data/generations"
judge_root="data/judge_outputs/main_grid"
groups=["g1_think_official","g5_nothink_general","g6_nothink_reasoning","g8_nothink_t0"]
summary={"model":"base9b","judge":"deepseek-v4.1-flash-1017","cells":{}}
for g in groups:
    ov=[];fth=[]
    p=os.path.join(judge_root,f"base9b_{g}.jsonl")
    for l in open(p,encoding="utf-8"):
        try: r=json.loads(l)
        except Exception: continue
        if r.get("dims"):
            ov.append(r["dims"]["overall"]);fth.append(r["dims"]["faithfulness"])
    lc=0
    for sub in ["fact","reasoning"]:
        for l in open(os.path.join(pred_root,f"base9b_{g}",f"general_qa_{sub}.jsonl"),encoding="utf-8"):
            r=json.loads(l)
            fr=(((r.get("model_output") or {}).get("choices") or [{}])[0]).get("finish_reason")
            lc+=fr=="length"
    summary["cells"][g]={"n":len(ov),"length":lc,
        "overall_mean":statistics.mean(ov) if ov else None,
        "faithfulness_mean":statistics.mean(fth) if fth else None,
        "overall_ge4_judged":sum(x>=4 for x in ov)/len(ov) if ov else None,
        "overall_ge4_all1000":sum(x>=4 for x in ov)/1000 if ov else None}
json.dump(summary,open(os.path.join(judge_root,"BASE_ANCHOR_SUMMARY.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False,indent=2))
PY
echo "[$(date -Is)] [base] anchor complete"
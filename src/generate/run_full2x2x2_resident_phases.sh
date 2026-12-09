#!/bin/bash
# Eight resident 64K-context servers; 16K main generation + 64K retry for length only.
# Phase barriers enforce: all no-think -> all medium T=.6 -> all xhigh -> resume medium T=0.
set -euo pipefail

eval_root=data
root=.
out_root=$eval_root/generations_16k
retry_root=$out_root/retry64k
log_dir=$root/logs
python_bin=/usr/bin/python3
models=(s0_oo s0_ro s0_or s0_rr s1_oo s1_ro s1_or s1_rr)
ports=(8031 8032 8033 8034 8035 8036 8037 8038)
conditions=(think_medium_t0 nothink_t0 think_medium_t06 think_xhigh_t0 think_xhigh_t06)

mkdir -p "$out_root" "$retry_root" "$log_dir"

run_cond() {
  local model=$1 cond=$2 max_tokens=$3 outdir=$4 script=$5 source_dir=${6:-}
  local port=""
  for i in "${!models[@]}"; do
    [[ ${models[$i]} == "$model" ]] && { port=${ports[$i]}; break; }
  done
  [[ -n "$port" ]] || { echo "unknown model $model" >&2; return 2; }

  local thinking=1 effort=xhigh temp=0.0
  [[ $cond == think_medium_t0 ]] && effort=medium
  [[ $cond == think_medium_t06 ]] && { effort=medium; temp=0.6; }
  [[ $cond == think_xhigh_t06 ]] && temp=0.6
  [[ $cond == nothink_t0 ]] && { thinking=0; effort=""; }

  local tag=${cond}
  local log=$log_dir/16k_${model}_${cond}.log
  local source_env=()
  if [[ -n "$source_dir" ]]; then
    tag=retry64k_${cond}
    log=$log_dir/retry64k_${model}_${cond}.log
    source_env=(SOURCE_DIR="$source_dir")
  fi

  echo "[$(date -Is)] [start] $model $cond max_tokens=$max_tokens out=$outdir"
  env "${source_env[@]}" \
    API_URL="http://127.0.0.1:$port/v1" MODEL_NAME="$model" OUT_DIR="$outdir" \
    WORKERS=8 MAX_TOKENS="$max_tokens" TIMEOUT=3600 TEMPERATURE="$temp" \
    TOP_K=20 TOP_P=0.95 PRESENCE_PENALTY=0.0 MIN_P=0.0 \
    THINKING="$thinking" REASONING_EFFORT="$effort" \
    "$python_bin" "$script" >>"$log" 2>&1
  echo "[$(date -Is)] [done] $model $cond"
}

run_phase() {
  local title=$1; shift
  local phase_conditions=("$@")
  echo "[$(date -Is)] [phase] $title conditions=${phase_conditions[*]}"
  local pids=() status=0
  for model in "${models[@]}"; do
    (
      for cond in "${phase_conditions[@]}"; do
        run_cond "$model" "$cond" 16384 "$out_root/${model}_${cond}" "src/generate/gen_only.py"
      done
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  [[ $status -eq 0 ]] || { echo "[$(date -Is)] [phase] $title failed" >&2; exit 1; }
  echo "[$(date -Is)] [phase] $title complete"
}

# Mandatory phase order: fast/no-think first, then medium T=.6, then xhigh, then resume medium T=0.
run_phase phase1_nothink nothink_t0
run_phase phase2_medium_t06 think_medium_t06
run_phase phase3_xhigh think_xhigh_t0 think_xhigh_t06
run_phase phase4_medium_t0_resume think_medium_t0

# Retry only records that hit the 16K cap in the main pass.
echo "[$(date -Is)] [phase] phase4_retry64k_length_only"
pids=()
for model in "${models[@]}"; do
  (
    for cond in "${conditions[@]}"; do
      run_cond "$model" "$cond" 57344 "$retry_root/${model}_${cond}" \
        "src/generate/gen_only_retry.py" "$out_root/${model}_${cond}"
    done
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
[[ $status -eq 0 ]] || { echo "[$(date -Is)] [phase] phase4 failed" >&2; exit 1; }

python3 - <<'PY'
import glob,json,os
root="data/generations_16k"
models=["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
conds=["think_medium_t0","nothink_t0","think_medium_t06","think_xhigh_t0","think_xhigh_t06"]
def stats(path):
    out={"total":0,"stop":0,"length":0,"other":0}
    if not os.path.exists(path): return out
    for line in open(path,encoding="utf-8"):
        if not line.strip(): continue
        r=json.loads(line); fr=(((r.get("model_output") or {}).get("choices") or [{}])[0]).get("finish_reason")
        out["total"]+=1
        if fr=="stop": out["stop"]+=1
        elif fr=="length": out["length"]+=1
        else: out["other"]+=1
    return out
summary={"main_max_tokens":16384,"retry_max_tokens":57344,"cells":{}}
for model in models:
    summary["cells"][model]={}
    for cond in conds:
        main=stats(os.path.join(root,f"{model}_{cond}","general_qa_fact.jsonl"))
        main2=stats(os.path.join(root,f"{model}_{cond}","general_qa_reasoning.jsonl"))
        retry=stats(os.path.join(root,"retry64k",f"{model}_{cond}","general_qa_fact.jsonl"))
        retry2=stats(os.path.join(root,"retry64k",f"{model}_{cond}","general_qa_reasoning.jsonl"))
        for k in main: main[k]+=main2[k]
        for k in retry: retry[k]+=retry2[k]
        summary["cells"][model][cond]={
            "main":main,
            "main_truncation_rate": main["length"]/main["total"] if main["total"] else None,
            "retry":retry,
            "retry_recovered_stop":retry["stop"],
            "retry_still_length":retry["length"],
        }
with open(os.path.join(root,"SUMMARY_16K.json"),"w",encoding="utf-8") as f:
    json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False,indent=2))
PY

echo "[$(date -Is)] [master] 16K main + 64K length retry complete"

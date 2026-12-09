#!/bin/bash
# G8 = no-think + T=0 + presence=0 (replicates the old 2.80 condition on the NEW 8 cells).
# Two serving roles: node-a hosts the six non-OO cells, node-b hosts the two OO cells.
set -euo pipefail
role=${1:?usage: $0 node-a|node-b}
eval_root=data
root=.
out_root=$eval_root/generations
log_dir=$root/logs
python_bin=/usr/bin/python3
group=g8_nothink_t0
case "$role" in
  node-a) models=(s0_ro s0_or s0_rr s1_ro s1_or s1_rr); ports=(8032 8033 8034 8036 8037 8038) ;;
  node-b)  models=(s0_oo s1_oo); ports=(8031 8032) ;;
  *) echo "bad role" >&2; exit 2 ;;
esac
mkdir -p "$out_root" "$log_dir"

run_one() {
  local model=$1 port=$2
  local outdir=$out_root/${model}_${group}
  local log=$log_dir/g8_${model}.log
  echo "[$(date -Is)] [wait-health] $model :$port"
  for i in $(seq 1 120); do
    curl -s -m 5 "http://127.0.0.1:$port/v1/models" | grep -q "\"$model\"" && break
    sleep 10
  done
  curl -s -m 5 "http://127.0.0.1:$port/v1/models" | grep -q "\"$model\"" || { echo "service not up: $model" >&2; return 2; }
  echo "[$(date -Is)] [start] $model $group T=0 nothink presence=0"
  API_URL="http://127.0.0.1:$port/v1" MODEL_NAME="$model" OUT_DIR="$outdir" \
    WORKERS=8 MAX_TOKENS=30000 TIMEOUT=3600 TEMPERATURE=0.0 \
    TOP_K=20 TOP_P=1.0 PRESENCE_PENALTY=0.0 MIN_P=0.0 REPETITION_PENALTY=1.0 \
    THINKING=0 REASONING_EFFORT="" \
    "$python_bin" "src/generate/gen_only.py" >>"$log" 2>&1
  echo "[$(date -Is)] [done] $model $group"
}

pids=()
for i in "${!models[@]}"; do
  run_one "${models[$i]}" "${ports[$i]}" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ $status -eq 0 ]] || { echo "[$(date -Is)] [g8/$role] failed" >&2; exit 1; }
echo "[$(date -Is)] [g8/$role] complete"
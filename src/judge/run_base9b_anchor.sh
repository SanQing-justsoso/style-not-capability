#!/bin/bash
# Qwen3.5-9B BASE anchor on the internal 1000-question benchmark, current v3 protocol.
# 4 headline groups: g1 think official / g5 nothink general / g6 nothink reasoning / g8 nothink T0.
set -euo pipefail
eval_root=data
root=.
out_root=$eval_root/generations
log_dir=$root/logs
python_bin=/usr/bin/python3
port=8032
mkdir -p "$out_root" "$log_dir"
for i in $(seq 1 90); do
  curl -s -m 5 "http://127.0.0.1:$port/v1/models" | grep -q base9b && break
  sleep 10
done
curl -s -m 5 "http://127.0.0.1:$port/v1/models" | grep -q base9b || { echo "base9b service not up" >&2; exit 2; }

run_one() {
  local group=$1 thinking=$2 effort=$3 temp=$4 top_p=$5 top_k=$6 presence=$7 port=$8 workers=${9:-8}
  local outdir=$out_root/base9b_${group}
  local log=$log_dir/base9b_${group}.log
  for i in $(seq 1 90); do
    curl -s -m 5 "http://127.0.0.1:$port/v1/models" | grep -q base9b && break
    sleep 10
  done
  echo "[$(date -Is)] [start] base9b $group port=$port"
  API_URL="http://127.0.0.1:$port/v1" MODEL_NAME=base9b OUT_DIR="$outdir" \
    WORKERS="$workers" MAX_TOKENS=30000 TIMEOUT=3600 TEMPERATURE="$temp" \
    TOP_K="$top_k" TOP_P="$top_p" PRESENCE_PENALTY="$presence" MIN_P=0.0 REPETITION_PENALTY=1.0 \
    THINKING="$thinking" REASONING_EFFORT="$effort" \
    "$python_bin" "src/generate/gen_only.py" >>"$log" 2>&1
  echo "[$(date -Is)] [done] base9b $group"
}

pids=()
run_one g1_think_official    1 medium 1.0 0.95 20 1.5 8032 24 & pids+=("$!")
run_one g5_nothink_general   0 ""     0.7 0.8  20 1.5 8041 & pids+=("$!")
run_one g6_nothink_reasoning 0 ""     1.0 1.0  40 2.0 8042 & pids+=("$!")
run_one g8_nothink_t0        0 ""     0.0 1.0  20 0.0 8043 & pids+=("$!")
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ $status -eq 0 ]] || { echo "base anchor generation failed" >&2; exit 1; }
echo "[$(date -Is)] [base anchor] generation complete"
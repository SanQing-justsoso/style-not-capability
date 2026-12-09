#!/bin/bash
# One-off vLLM inference for oo seed42/max10240 on NPU 0.
# Usage: run_infer_oo_seed42.sh smoke|fact|reasoning
set -euo pipefail
mode=${1:?usage: run_infer_oo_seed42.sh smoke|fact|reasoning}
root=data/legacy
outroot=$root/eval/followup_oo_seed42_max10240
adapter=$root/runs/swift_1card_max10240_seed42/oo/checkpoint-358
[[ -f $adapter/adapter_config.json ]] || { echo "missing adapter: $adapter"; exit 2; }
case "$mode" in
  smoke) ds=$outroot/data/smoke20_prompts.jsonl; result=$outroot/smoke20.jsonl ;;
  fact) ds=$outroot/data/fact_prompts.jsonl; result=$outroot/fact.jsonl ;;
  reasoning) ds=$outroot/data/reasoning_prompts.jsonl; result=$outroot/reasoning.jsonl ;;
  *) echo "unknown mode: $mode"; exit 2 ;;
esac
[[ -f $ds ]] || { echo "missing dataset: $ds"; exit 2; }
mkdir -p "$outroot" "$outroot/ascend" /tmp/eval_oo42

export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export ASCEND_RT_VISIBLE_DEVICES=0
unset NNODES NODE_RANK RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR NPROC_PER_NODE
export TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME=$root/eval/cache HF_HOME=$root/eval/cache/huggingface
export TMPDIR=/tmp/eval_oo42 ASCEND_WORK_PATH=$outroot/ascend

swift infer \
  --model models/Qwen3.5-9B --model_type qwen3_5 --template qwen3_5 \
  --adapters "$adapter" --infer_backend vllm \
  --val_dataset "$ds" --result_path "$result" \
  --vllm_gpu_memory_utilization 0.70 --vllm_max_model_len 32768 \
  --max_new_tokens 16384 --temperature 0 --max_batch_size 32 \
  --enable_thinking true --seed 42 \
  2>&1 | tee -a "$outroot/${mode}.log"

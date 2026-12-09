#!/bin/bash
# Four-card DDP training for one full 2x2x2 cell.
# Usage: ddp_full_2x2x2_4card.sh <s0|s1> <oo|ro|or|rr> <devices e.g. 0,1,2,3>
set -euo pipefail
sft=${1:?sft}; cell=${2:?cell}; devs=${3:?devices}
[[ "$sft" == "s0" || "$sft" == "s1" ]] || { echo "sft must be s0 or s1"; exit 2; }
[[ "$cell" =~ ^(oo|ro|or|rr)$ ]] || { echo "invalid cell $cell"; exit 2; }
if [[ "$sft" == "s0" && "$cell" == "oo" ]] || [[ "$sft" == "s1" && "$cell" == "rr" ]]; then
  echo "reused existing checkpoint: ${sft}_${cell}"
  exit 0
fi
root=.
data=$root/data/train_2x2x2/${sft}_${cell}.jsonl
out=$root/runs/swift_2x2x2/$sft/$cell
[[ -f $data ]] || { echo "missing dataset $data"; exit 2; }
mkdir -p "$out"
if [[ ${HF13_LOCK_HELD:-0} != 1 ]]; then
  exec 9>"$out/.train.lock"
  flock 9
fi
[[ ! -e $out/DONE ]] || { echo "already finished: $out"; exit 0; }

export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export ASCEND_RT_VISIBLE_DEVICES=$devs NPROC_PER_NODE=$(awk -F, '{print NF}' <<<"$devs")
unset NNODES NODE_RANK RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR
export MASTER_PORT=${MASTER_PORT:-29700}
export HCCL_SOCKET_IFNAME=eno0 GLOO_SOCKET_IFNAME=eno0 HCCL_CONNECT_TIMEOUT=180
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_PORT_RANGE:-29700-29731}
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2
export XDG_CACHE_HOME=$out/cache HF_HOME=$out/cache/huggingface MODELSCOPE_CACHE=$out/cache/modelscope
export TMPDIR=/tmp/full2x2x2_${sft}_${cell}_42 ASCEND_WORK_PATH=$out/ascend
mkdir -p "$TMPDIR"

swift sft \
  --model models/Qwen3.5-9B --model_type qwen3_5 --template qwen3_5 \
  --dataset "$data" --split_dataset_ratio 0 \
  --tuner_type lora --target_modules all-linear --lora_rank 16 --lora_alpha 32 \
  --freeze_vit true --freeze_aligner true --torch_dtype bfloat16 --check_model false \
  --attn_impl flash_attention_2 \
  --max_length ${MAX_LENGTH:-8192} --per_device_train_batch_size 1 --gradient_accumulation_steps ${GRAD_ACCUM:-4} \
  --gradient_checkpointing true --learning_rate 5e-5 --lr_scheduler_type cosine \
  --num_train_epochs 2 --warmup_ratio 0.05 --seed 42 \
  --save_strategy epoch --save_total_limit 2 --save_only_model true \
  --logging_steps 5 --eval_strategy no \
  --dataloader_num_workers 2 --dataset_num_proc 8 --report_to tensorboard \
  --output_dir "$out" --add_version false \
  2>&1 | tee -a "$out/train.log"
touch "$out/DONE"

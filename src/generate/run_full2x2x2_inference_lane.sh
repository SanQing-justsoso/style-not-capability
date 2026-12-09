#!/bin/bash
# One-NPU inference lane using the documented merge + Docker vLLM flow.
# Usage: run_full2x2x2_inference_lane.sh <device> <port> <model:adapter> ...
set -euo pipefail
dev=${1:?device}; port=${2:?port}; shift 2
root=.
eval_root=data
out_root=${OUT_ROOT:-$eval_root/generations_16k/predictions}
max_tokens=${MAX_TOKENS:-16384}
python_bin=${PYTHON_BIN:-python}
image=quay.io/ascend/vllm-ascend:v0.30.0rc2
hccl_ip=${HCCL_IF_IP:-127.0.0.1}
mkdir -p "$out_root" "$root/logs" "$root/merged"

for spec in "$@"; do
  model=${spec%%:*}; adapter=${spec#*:}
  [[ -f $adapter/adapter_config.json ]] || { echo "missing adapter $adapter"; exit 2; }
  merged=$root/merged/$model
  if [[ ! -f $merged/config.json ]]; then
    echo "[$(date -Is)] [NPU$dev] merging $model"
    docker exec swift-eval bash -lc \
      "swift export --model models/Qwen3.5-9B --adapters $adapter --merge_lora true --attn_impl eager --exist_ok true --output_dir $merged" \
      >>"$root/logs/merge_${model}.log" 2>&1
  fi
  [[ -f $merged/config.json ]] || { echo "merge failed for $model"; exit 3; }

  name=full2x2x2-$model
  docker rm -f "$name" >/dev/null 2>&1 || true
  echo "[$(date -Is)] [NPU$dev] deploying $model from $merged"
  gpu_util=0.55; max_seqs=8
  docker run -d --name "$name" --privileged --runtime ascend --network host --ipc host --shm-size 32g \
    -e ASCEND_VISIBLE_DEVICES="$dev" -e ASCEND_RT_VISIBLE_DEVICES="$dev" -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    -e HCCL_BUFFSIZE=512 -e HCCL_SOCKET_IFNAME=eno0 -e HCCL_IF_IP="$hccl_ip" -e VLLM_HOST_IP="$hccl_ip" \
    -v "$merged:/model:ro" "$image" vllm serve /model \
    --host 127.0.0.1 --port "$port" --served-model-name "$model" --dtype bfloat16 \
    --max-model-len 65536 --gpu-memory-utilization "$gpu_util" --max-num-seqs "$max_seqs" --max-num-batched-tokens 16384 \
    --enable-chunked-prefill --enable-prefix-caching --language-model-only --trust-remote-code \
    --reasoning-parser qwen3 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16]}' \
    >"$root/logs/deploy_${model}_npu${dev}.log" 2>&1

  python3 - "$port" <<'PY'
import sys,time,urllib.request,datetime
port=sys.argv[1];url=f"http://127.0.0.1:{port}/v1/models";deadline=time.time()+900
while time.time()<deadline:
 try:
  with urllib.request.urlopen(url,timeout=3) as r:
   print("server_ready",datetime.datetime.now().isoformat(timespec="seconds"),r.read().decode(),flush=True);break
 except Exception:time.sleep(5)
else:raise SystemExit("vLLM startup timeout")
PY

  conditions=${CONDITIONS:-"think_xhigh_t0 think_medium_t0 think_medium_t06 think_xhigh_t06 nothink_t0"}
  for cond in $conditions; do
    thinking=1; effort=xhigh; temp=0.0
    [[ $cond == think_medium_t0 ]] && effort=medium
    [[ $cond == think_medium_t06 ]] && { effort=medium; temp=0.6; }
    [[ $cond == think_xhigh_t06 ]] && temp=0.6
    [[ $cond == nothink_t0 ]] && { thinking=0; effort=""; }
    out=$out_root/${model}_${cond}
    mkdir -p "$out"
    echo "[$(date -Is)] [NPU$dev] $model $cond start"
    API_URL="http://127.0.0.1:$port/v1" MODEL_NAME="$model" OUT_DIR="$out" \
      WORKERS="${WORKERS:-8}" MAX_TOKENS="$max_tokens" TIMEOUT=3600 TEMPERATURE="$temp" \
      TOP_K=20 TOP_P=0.95 PRESENCE_PENALTY=0.0 MIN_P=0.0 \
      THINKING="$thinking" REASONING_EFFORT="$effort" \
      "$python_bin" "src/generate/gen_only.py" \
      >>"$root/logs/gen_${model}_${cond}.log" 2>&1
    echo "[$(date -Is)] [NPU$dev] $model $cond done"
  done

  docker rm -f "$name" >/dev/null 2>&1 || true
  echo "[$(date -Is)] [NPU$dev] $model all conditions done"
done

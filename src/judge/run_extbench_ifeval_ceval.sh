#!/bin/bash
# External benchmark panel: IFEval (541) + C-Eval val (1346), nothink G5 params.
# Two serving roles: node-a hosts the six non-OO cells, node-b hosts the two OO cells.
set -euo pipefail
role=${1:?usage: $0 node-a|node-b}
export MODELSCOPE_CACHE=cache/modelscope
out_root=data/generations_extbench
case "$role" in
  node-a) models=(s0_ro s0_or s0_rr s1_ro s1_or s1_rr); ports=(8032 8033 8034 8036 8037 8038) ;;
  node-a-oo) models=(s0_oo s1_oo); ports=(8031 8035) ;;
  node-b)  models=(s0_oo s1_oo); ports=(8031 8032) ;;
  *) echo "bad role" >&2; exit 2 ;;
esac
mkdir -p "$out_root"
GEN='{"temperature":0.7,"top_p":0.8,"top_k":20,"presence_penalty":1.5,"max_tokens":8192,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
pids=()
for i in "${!models[@]}"; do
  m=${models[$i]}; p=${ports[$i]}
  (
    evalscope eval --model "$m" --api-url "http://127.0.0.1:$p/v1" --api-key EMPTY \
      --datasets ifeval ceval --eval-batch-size 8 \
      --generation-config "$GEN" \
      --work-dir "$out_root/$m" >"$out_root/${m}.log" 2>&1
    echo "[$(date -Is)] [done] $m"
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "[$(date -Is)] [extbench/$role] complete status=$status"
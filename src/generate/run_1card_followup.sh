#!/bin/bash
# Sequential single-NPU3 follow-up:
#   1) oo seed42 max_length10240
#   2) oo/ro/or/rr seed43 max_length10240
# Global batch stays 16 via GRAD_ACCUM=16.
set -euo pipefail
root=data/legacy
script=src/train/ddp_cell_1card.sh
container=swift-train-full
devs=3
mkdir -p "$root/logs"

run_one() {
  local cell=$1 seed=$2 outroot=$3
  echo "[start] cell=$cell seed=$seed max_length=10240 grad_accum=16 $(date -Is)"
  docker exec \
    -e OUTROOT="$outroot" \
    -e MAX_LENGTH=10240 \
    -e GRAD_ACCUM=16 \
    -e SEED="$seed" \
    "$container" bash "$script" "$cell" "$devs"
  echo "[done ] cell=$cell seed=$seed $(date -Is)"
}

run_one oo 42 "$root/runs/swift_1card_max10240_seed42"
for cell in oo ro or rr; do
  run_one "$cell" 43 "$root/runs/swift_1card_max10240_seed43"
done
echo "[all done] $(date -Is)"

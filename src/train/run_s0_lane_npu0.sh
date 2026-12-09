#!/bin/bash
# NPU0 lane: original SFT background. MinerU stays running.
set -euo pipefail
root=.
run_dir=$root/run
for cell in ro or rr; do
  echo "[$(date -Is)] [S0/NPU0] start $cell"
  docker exec -e MAX_LENGTH="${MAX_LENGTH:-8192}" -e GRAD_ACCUM=16 \
    -e MASTER_PORT=29500 -e HCCL_PORT_RANGE=29600-29631 swift-train-full \
    bash "src/train/ddp_full_2x2x2_cell.sh" s0 "$cell" 0
  python3 - "$cell" <<'PY'
import json,sys
cell=sys.argv[1]
base=f"./runs/swift_2x2x2/s0/{cell}"
state=json.load(open(base+"/checkpoint-1000/trainer_state.json"))
if state.get("global_step") != 1000 or state.get("epoch") != 2.0: raise SystemExit(f"bad state: {cell}")
print(f"[S0/NPU0] verified {cell}: step=1000 epoch=2.0")
PY
  echo "[$(date -Is)] [S0/NPU0] done $cell"
done

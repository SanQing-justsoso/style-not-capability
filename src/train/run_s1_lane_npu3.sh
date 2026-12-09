#!/bin/bash
# NPU3 lane: regenerated SFT background.
set -euo pipefail
root=.
run_dir=$root/run
for cell in oo ro or; do
  echo "[$(date -Is)] [S1/NPU3] start $cell"
  docker exec -e MAX_LENGTH="${MAX_LENGTH:-8192}" -e GRAD_ACCUM=16 \
    -e MASTER_PORT=29501 -e HCCL_PORT_RANGE=29632-29663 swift-train-full \
    bash "src/train/ddp_full_2x2x2_cell.sh" s1 "$cell" 3
  python3 - "$cell" <<'PY'
import json,sys
cell=sys.argv[1]
base=f"./runs/swift_2x2x2/s1/{cell}"
state=json.load(open(base+"/checkpoint-1000/trainer_state.json"))
if state.get("global_step") != 1000 or state.get("epoch") != 2.0: raise SystemExit(f"bad state: {cell}")
print(f"[S1/NPU3] verified {cell}: step=1000 epoch=2.0")
PY
  echo "[$(date -Is)] [S1/NPU3] done $cell"
done

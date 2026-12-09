#!/bin/bash
# Full-data ro/or parallel training: ro on NPU3, or on NPU0.
# MinerU is never stopped; the script only verifies its PIDs remain alive.
# Usage: run_full_ro_or_parallel.sh
set -euo pipefail
root=.
run_dir=$root/run
log_dir=$root/logs
max_length=${MAX_LENGTH:-8192}
run_id=${RUN_ID:-full_ro_or_parallel}
mkdir -p "$log_dir"

mineru_before=$(pgrep -f "[m]ineru_service.py" || true)
[[ -n "$mineru_before" ]] || { echo "MinerU process not found; refusing to start" >&2; exit 2; }
echo "[$(date -Is)] [preflight] MinerU PIDs: $mineru_before"
if pgrep -af "[r]un_1card_followup.sh"; then
  echo "Refusing to start: subset relay is still running. Stop it first." >&2
  exit 3
fi
if pgrep -af "[s]wift sft"; then
  echo "Refusing to start: another swift sft process is running." >&2
  exit 3
fi
for cell in oo rr; do
  [[ -f $root/runs/swift/$cell/checkpoint-1000/adapter_config.json && -f $root/runs/swift/$cell/DONE ]] || {
    echo "Missing completed full $cell checkpoint-1000" >&2; exit 4;
  }
done
for cell in ro or; do
  if [[ ! -f $root/data/train_${cell}.jsonl ]]; then
    echo "[$(date -Is)] [prep] building train_${cell}.jsonl"
    python3 "src/data/prep_full_ro_or.py"
  fi
done
python3 - <<'PY'
for cell in ["oo","ro","or","rr"]:
    p=f"./data/train_{cell}.jsonl"
    n=sum(1 for _ in open(p,encoding="utf-8"))
    if n != 7999: raise SystemExit(f"{p}: expected 7999 rows, got {n}")
print("[preflight] all four datasets have 7999 aligned rows")
PY

ro_log=$log_dir/${run_id}_ro.log
or_log=$log_dir/${run_id}_or.log
echo "[$(date -Is)] [start] ro on NPU3; or on NPU0; max_length=$max_length"
docker exec -e MAX_LENGTH="$max_length" -e GRAD_ACCUM=16 swift-train-full \
  bash "src/train/ddp_full_cell_1card.sh" ro 3 >"$ro_log" 2>&1 &
ro_pid=$!
docker exec -e MAX_LENGTH="$max_length" -e GRAD_ACCUM=16 swift-train-full \
  bash "src/train/ddp_full_cell_1card.sh" or 0 >"$or_log" 2>&1 &
or_pid=$!
cleanup() {
  kill "$ro_pid" "$or_pid" 2>/dev/null || true
}
trap cleanup ERR INT TERM
wait "$ro_pid"
wait "$or_pid"
trap - ERR INT TERM

for pid in $mineru_before; do
  kill -0 "$pid" 2>/dev/null || { echo "MinerU PID $pid disappeared" >&2; exit 6; }
done
echo "[$(date -Is)] [verified] MinerU still running: $mineru_before"

python3 - <<'PY'
import json,glob,os
root="."
out={"design":"full 2x2 CoT provenance x SFT-answer provenance","rows_per_cell":7999,"cells":{}}
for cell in ["oo","ro","or","rr"]:
    base=f"{root}/runs/swift/{cell}"
    if not os.path.exists(base+"/DONE"): raise SystemExit(f"missing DONE for {cell}")
    ck=f"{base}/checkpoint-1000"
    if not os.path.exists(ck+"/adapter_config.json"): raise SystemExit(f"missing {ck}")
    state=json.load(open(ck+"/trainer_state.json"))
    if state.get("global_step") != 1000 or state.get("epoch") != 2.0:
        raise SystemExit(f"unexpected state for {cell}: {state.get('global_step')} {state.get('epoch')}")
    out["cells"][cell]={"checkpoint":ck,"dataset":f"{root}/data/train_{cell}.jsonl"}
with open(f"{root}/FULL_FOUR_READY.json","w",encoding="utf-8") as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False,indent=2))
PY
echo "[$(date -Is)] [parallel] ALL FOUR FULL MODELS READY"

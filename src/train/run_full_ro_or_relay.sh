#!/bin/bash
# Tonight relay: reuse full oo/rr checkpoint-1000, train full ro then or.
# Usage: run_full_ro_or_relay.sh
# Optional: DEVICE=3 MAX_LENGTH=8192 RUN_ID=full_ro_or
set -euo pipefail
root=.
run_dir=$root/run
log_dir=$root/logs
device=${DEVICE:-3}
max_length=${MAX_LENGTH:-8192}
run_id=${RUN_ID:-full_ro_or}
log=$log_dir/${run_id}.log
mkdir -p "$log_dir"

echo "[$(date -Is)] [preflight] relay start device=$device max_length=$max_length"
if pgrep -af "[r]un_1card_followup.sh"; then
  echo "Refusing to start: subset relay is still running. Stop it first." >&2
  exit 3
fi
if pgrep -af "[s]wift sft"; then
  echo "Refusing to start: another swift sft process is running." >&2
  exit 3
fi
for cell in oo rr; do
  ckpt=$root/runs/swift/$cell/checkpoint-1000
  [[ -f $ckpt/adapter_config.json && -f $root/runs/swift/$cell/DONE ]] || {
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
import json
root="./data"
for cell in ["oo","ro","or","rr"]:
    p=f"{root}/train_{cell}.jsonl"
    n=sum(1 for _ in open(p,encoding="utf-8"))
    if n != 7999: raise SystemExit(f"{p}: expected 7999 rows, got {n}")
print("[preflight] all four datasets have 7999 aligned rows")
PY

for cell in ro or; do
  out=$root/runs/swift/$cell
  if [[ -f $out/DONE ]]; then
    echo "[$(date -Is)] [skip] $cell already finished"
    continue
  fi
  echo "[$(date -Is)] [start] $cell device=$device max_length=$max_length"
  docker exec -e MAX_LENGTH="$max_length" -e GRAD_ACCUM=16 swift-train-full \
    bash "src/train/ddp_full_cell_1card.sh" "$cell" "$device"
  [[ -f $out/DONE ]] || { echo "$cell did not write DONE" >&2; exit 5; }
  python3 - "$cell" <<'PY'
import json,glob,os,sys
cell=sys.argv[1]
base=f"./runs/swift/{cell}"
cks=glob.glob(base+"/checkpoint-*")
if not cks: raise SystemExit(f"no checkpoint for {cell}")
ck=sorted(cks,key=lambda p:int(p.rsplit("-",1)[1]))[-1]
state=json.load(open(ck+"/trainer_state.json"))
if state.get("global_step") != 1000 or state.get("epoch") != 2.0:
    raise SystemExit(f"unexpected final state for {cell}: step={state.get('global_step')} epoch={state.get('epoch')}")
print(f"[verified] {cell}: {ck} step=1000 epoch=2.0")
PY
  echo "[$(date -Is)] [done] $cell"
done

python3 - <<'PY'
import json,os
root="."
out={"design":"full 2x2 SFT-answer provenance x CoT provenance","rows_per_cell":7999,"cells":{}}
for cell in ["oo","ro","or","rr"]:
    ck=f"{root}/runs/swift/{cell}/checkpoint-1000"
    if not os.path.exists(ck+"/adapter_config.json"): raise SystemExit(f"missing {ck}")
    out["cells"][cell]={"checkpoint":ck,"dataset":f"{root}/data/train_{cell}.jsonl"}
with open(f"{root}/FULL_FOUR_READY.json","w",encoding="utf-8") as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False,indent=2))
PY
echo "[$(date -Is)] [relay] ALL FOUR FULL MODELS READY"

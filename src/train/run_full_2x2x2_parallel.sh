#!/bin/bash
# Master relay for eight full-data conditions.
# NPU0 = S0 lane (ro -> or -> rr); NPU3 = S1 lane (oo -> ro -> or).
# Reuses existing oo_S0 and rr_S1. Never stops MinerU.
set -euo pipefail
root=.
run_dir=$root/run
log_dir=$root/logs
run_id=${RUN_ID:-full_2x2x2}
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
[[ -f $root/runs/swift/oo/checkpoint-1000/adapter_config.json && -f $root/runs/swift/oo/DONE ]] || { echo "missing oo_S0" >&2; exit 4; }
[[ -f $root/runs/swift/rr/checkpoint-1000/adapter_config.json && -f $root/runs/swift/rr/DONE ]] || { echo "missing rr_S1" >&2; exit 4; }
if [[ ! -f $root/data/train_2x2x2/s1_or.jsonl ]]; then
  echo "[$(date -Is)] [prep] building eight datasets"
  python3 "src/data/prep_full_2x2x2.py"
fi
python3 - <<'PY'
for sft in ["s0","s1"]:
 for cell in ["oo","ro","or","rr"]:
  p=f"./data/train_2x2x2/{sft}_{cell}.jsonl"
  n=sum(1 for _ in open(p,encoding="utf-8"))
  if n != 7999: raise SystemExit(f"{p}: expected 7999 rows, got {n}")
print("[preflight] all eight datasets have 7999 rows")
PY

s0_log=$log_dir/${run_id}_s0_npu0.log
s1_log=$log_dir/${run_id}_s1_npu3.log
echo "[$(date -Is)] [start] S0 on NPU0 and S1 on NPU3"
setsid bash "src/train/run_s0_lane_npu0.sh" >"$s0_log" 2>&1 &
s0_pid=$!
setsid bash "src/train/run_s1_lane_npu3.sh" >"$s1_log" 2>&1 &
s1_pid=$!
cleanup() {
  kill -- -"$s0_pid" 2>/dev/null || true
  kill -- -"$s1_pid" 2>/dev/null || true
}
trap cleanup ERR INT TERM
wait "$s0_pid"
wait "$s1_pid"
trap - ERR INT TERM

for pid in $mineru_before; do
  kill -0 "$pid" 2>/dev/null || { echo "MinerU PID $pid disappeared" >&2; exit 6; }
done
echo "[$(date -Is)] [verified] MinerU still running: $mineru_before"

python3 - <<'PY'
import json,os
root="."
out={"design":"2x2x2 SFT background x CoT source x reasoning-answer source","rows_per_cell":7999,"cot_rows":3157,"no_cot_sft_rows":4842,"cells":{}}
for sft in ["s0","s1"]:
 for cell in ["oo","ro","or","rr"]:
  key=f"{sft}_{cell}"
  if key=="s0_oo": base=f"{root}/runs/swift/oo"
  elif key=="s1_rr": base=f"{root}/runs/swift/rr"
  else: base=f"{root}/runs/swift_2x2x2/{sft}/{cell}"
  ck=base+"/checkpoint-1000"
  if not os.path.exists(ck+"/adapter_config.json"): raise SystemExit(f"missing {ck}")
  state=json.load(open(ck+"/trainer_state.json"))
  if state.get("global_step") != 1000 or state.get("epoch") != 2.0: raise SystemExit(f"bad state: {key}")
  out["cells"][key]={"checkpoint":ck,"dataset":f"{root}/data/train_2x2x2/{key}.jsonl"}
with open(f"{root}/FULL_2X2X2_READY.json","w",encoding="utf-8") as f:json.dump(out,f,ensure_ascii=False,indent=2)
print(json.dumps(out,ensure_ascii=False,indent=2))
PY
echo "[$(date -Is)] [master] ALL EIGHT FULL MODELS READY"

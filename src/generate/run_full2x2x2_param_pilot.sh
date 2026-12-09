#!/bin/bash
# 2x2x2 parameter comparison: 8 models x 6 groups x 1000 fixed questions.
# User-requested order: G5 -> G6 -> G1 -> G2 -> G3 -> G4.
set -euo pipefail

eval_root=data
root=.
out_root=$eval_root/generations
log_dir=$root/logs
python_bin=/usr/bin/python3
models=(s0_oo s0_ro s0_or s0_rr s1_oo s1_ro s1_or s1_rr)
ports=(8031 8032 8033 8034 8035 8036 8037 8038)
groups=(g5_nothink_general g6_nothink_reasoning g1_think_official g2_think_t0 g3_think_presence0 g4_think_old)

mkdir -p "$out_root" "$log_dir"

run_one() {
  local model=$1 group=$2
  local port=""
  for i in "${!models[@]}"; do
    [[ ${models[$i]} == "$model" ]] && { port=${ports[$i]}; break; }
  done
  [[ -n "$port" ]] || { echo "unknown model $model" >&2; return 2; }

  local thinking=1 effort=medium temp=1.0 top_p=0.95 top_k=20 presence=1.5
  case "$group" in
    g5_nothink_general)
      thinking=0; effort=""; temp=0.7; top_p=0.8; top_k=20; presence=1.5 ;;
    g6_nothink_reasoning)
      thinking=0; effort=""; temp=1.0; top_p=1.0; top_k=40; presence=2.0 ;;
    g1_think_official)
      thinking=1; effort=medium; temp=1.0; top_p=0.95; top_k=20; presence=1.5 ;;
    g2_think_t0)
      thinking=1; effort=medium; temp=0.0; top_p=0.95; top_k=20; presence=1.5 ;;
    g3_think_presence0)
      thinking=1; effort=medium; temp=1.0; top_p=0.95; top_k=20; presence=0.0 ;;
    g4_think_old)
      thinking=1; effort=medium; temp=0.0; top_p=0.95; top_k=20; presence=0.0 ;;
    *) echo "unknown group $group" >&2; return 2 ;;
  esac

  local outdir=$out_root/${model}_${group}
  local log=$log_dir/pilot_${model}_${group}.log
  echo "[$(date -Is)] [start] $model $group T=$temp top_p=$top_p top_k=$top_k presence=$presence thinking=$thinking effort=$effort"
  API_URL="http://127.0.0.1:$port/v1" MODEL_NAME="$model" OUT_DIR="$outdir" \
    WORKERS=8 MAX_TOKENS=32768 TIMEOUT=3600 TEMPERATURE="$temp" \
    TOP_K="$top_k" TOP_P="$top_p" PRESENCE_PENALTY="$presence" MIN_P=0.0 REPETITION_PENALTY=1.0 \
    THINKING="$thinking" REASONING_EFFORT="$effort" \
    "$python_bin" "src/generate/gen_only.py" >>"$log" 2>&1
  echo "[$(date -Is)] [done] $model $group"
}

for group in "${groups[@]}"; do
  echo "[$(date -Is)] [phase] $group"
  pids=()
  for model in "${models[@]}"; do
    run_one "$model" "$group" &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  [[ $status -eq 0 ]] || { echo "[$(date -Is)] [phase] $group failed" >&2; exit 1; }
  echo "[$(date -Is)] [phase] $group complete"
done

python3 - <<'PY'
import csv,glob,json,os,statistics
root="data/generations"
models=["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
groups=["g5_nothink_general","g6_nothink_reasoning","g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old"]
def q(a,p): return sorted(a)[min(len(a)-1,int((len(a)-1)*p))] if a else 0
summary={"full":{"fact":385,"reasoning":615,"max_tokens":32768},"cells":{}}
for model in models:
    summary["cells"][model]={}
    for group in groups:
        d=os.path.join(root,f"{model}_{group}")
        comp=[]; reason=[]; n=length=stop=0; per_sub={}
        for sub in ["fact","reasoning"]:
            sn=sl=ss=0
            p=os.path.join(d,f"general_qa_{sub}.jsonl")
            if os.path.exists(p):
                for line in open(p,encoding="utf-8"):
                    if not line.strip(): continue
                    r=json.loads(line); mo=r.get("model_output") or {}; ch=(mo.get("choices") or [{}])[0]
                    u=mo.get("usage") or {}; c=u.get("completion_tokens",0) or 0
                    rt=(u.get("completion_tokens_details") or {}).get("reasoning_tokens",0) or 0
                    fr=ch.get("finish_reason"); sn+=1; sl+=fr=="length"; ss+=fr=="stop"
                    comp.append(c); reason.append(rt)
            per_sub[sub]={"n":sn,"length":sl,"stop":ss}
            n+=sn; length+=sl; stop+=ss
        summary["cells"][model][group]={
            "n":n,"length":length,"stop":stop,"truncation_rate":length/n if n else None,
            "completion_p50":q(comp,.5),"completion_p90":q(comp,.9),"completion_max":max(comp) if comp else 0,
            "reasoning_p50":q(reason,.5),"reasoning_p90":q(reason,.9),"subsets":per_sub,
        }
with open(os.path.join(root,"PARAM_COMPARE_SUMMARY.json"),"w",encoding="utf-8") as f:
    json.dump(summary,f,ensure_ascii=False,indent=2)
with open(os.path.join(root,"PARAM_COMPARE_SUMMARY.csv"),"w",encoding="utf-8",newline="") as f:
    w=csv.writer(f); w.writerow(["model","group","n","length","truncation_rate","completion_p50","completion_p90","completion_max","reasoning_p50","reasoning_p90"])
    for model in models:
        for group in groups:
            s=summary["cells"][model][group]
            w.writerow([model,group,s["n"],s["length"],s["truncation_rate"],s["completion_p50"],s["completion_p90"],s["completion_max"],s["reasoning_p50"],s["reasoning_p90"]])
print(json.dumps(summary,ensure_ascii=False,indent=2))
PY

echo "[$(date -Is)] [master] parameter pilot complete"

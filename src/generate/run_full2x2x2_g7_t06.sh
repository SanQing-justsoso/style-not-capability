#!/bin/bash
# G7: Think medium, official sampling, temperature=0.6, full 1000 questions.
set -euo pipefail

eval_root=data
root=.
out_root=$eval_root/generations
log_dir=$root/logs
python_bin=/usr/bin/python3
models=(s0_oo s0_ro s0_or s0_rr s1_oo s1_ro s1_or s1_rr)
ports=(8031 8032 8033 8034 8035 8036 8037 8038)
group=g7_think_t06

mkdir -p "$out_root" "$log_dir"
echo "[$(date -Is)] [phase] $group"
pids=()
for i in "${!models[@]}"; do
  model=${models[$i]}; port=${ports[$i]}
  outdir=$out_root/${model}_${group}
  log=$log_dir/pilot_${model}_${group}.log
  (
    echo "[$(date -Is)] [start] $model $group T=0.6 top_p=0.95 top_k=20 presence=1.5 thinking=1 effort=medium"
    API_URL="http://127.0.0.1:$port/v1" MODEL_NAME="$model" OUT_DIR="$outdir" \
      WORKERS=8 MAX_TOKENS=32768 TIMEOUT=3600 TEMPERATURE=0.6 \
      TOP_K=20 TOP_P=0.95 PRESENCE_PENALTY=1.5 MIN_P=0.0 REPETITION_PENALTY=1.0 \
      THINKING=1 REASONING_EFFORT=medium \
      "$python_bin" "src/generate/gen_only.py" >>"$log" 2>&1
    echo "[$(date -Is)] [done] $model $group"
  ) &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ $status -eq 0 ]] || { echo "[$(date -Is)] [$group] failed" >&2; exit 1; }

python3 - <<'PY'
import csv,json,os
root="data/generations"
models=["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
group="g7_think_t06"
def q(a,p): return sorted(a)[min(len(a)-1,int((len(a)-1)*p))] if a else 0
summary={"group":group,"config":{"temperature":0.6,"top_p":0.95,"top_k":20,"presence_penalty":1.5,"reasoning_effort":"medium","max_tokens":32768},"cells":{}}
rows=[]
for model in models:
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
    s={"n":n,"length":length,"stop":stop,"truncation_rate":length/n if n else None,
       "completion_p50":q(comp,.5),"completion_p90":q(comp,.9),"completion_max":max(comp) if comp else 0,
       "reasoning_p50":q(reason,.5),"reasoning_p90":q(reason,.9),"subsets":per_sub}
    summary["cells"][model]=s
    rows.append([model,group,n,length,s["truncation_rate"],s["completion_p50"],s["completion_p90"],s["completion_max"],s["reasoning_p50"],s["reasoning_p90"]])
with open(os.path.join(root,"G7_SUMMARY.json"),"w",encoding="utf-8") as f: json.dump(summary,f,ensure_ascii=False,indent=2)
with open(os.path.join(root,"G7_SUMMARY.csv"),"w",encoding="utf-8",newline="") as f:
    w=csv.writer(f); w.writerow(["model","group","n","length","truncation_rate","completion_p50","completion_p90","completion_max","reasoning_p50","reasoning_p90"]); w.writerows(rows)
print(json.dumps(summary,ensure_ascii=False,indent=2))
PY

echo "[$(date -Is)] [master] $group complete"

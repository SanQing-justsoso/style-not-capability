#!/bin/bash
# Wait for G8 generation (8 cells x 1000), write G8_SUMMARY; then judge G8 immediately
# (user-approved parallel stream: deepseek 16 / others 8, serial within G8), write G8_JUDGE_SUMMARY.
set -euo pipefail
eval_root=data
root=.
pred_root=$eval_root/generations
stage_root=$eval_root/judge_stage/main_grid
judge_root=$eval_root/judge_outputs/main_grid
log_dir=$root/logs/judge
python_bin=/usr/bin/python3
group=g8_nothink_t0
models=(s0_oo s0_ro s0_or s0_rr s1_oo s1_ro s1_or s1_rr)
judges=(deepseek-v4.1-flash-1017 qwen3.8-max qwen4-max kimi-k3.1-pro)
mkdir -p "$stage_root/$group/predictions" "$judge_root" "$log_dir"

echo "[$(date -Is)] [g8] waiting for 8 complete prediction dirs"
while :; do
  done_n=0
  for m in "${models[@]}"; do
    ok=1
    for sub in fact:385 reasoning:615; do
      s=${sub%%:*}; n=${sub##*:}
      c=$(python3 -c "
import json,sys
p='$pred_root/${m}_${group}/general_qa_${s}.jsonl'
try:
    ids={json.loads(l)['index'] for l in open(p,encoding='utf-8') if l.strip()}
    print(1 if ids==set(range($n)) else 0)
except Exception: print(0)")
      [[ $c == 1 ]] || ok=0
    done
    done_n=$((done_n+ok))
  done
  [[ $done_n -eq 8 ]] && break
  sleep 60
done
echo "[$(date -Is)] [g8] predictions complete; writing G8_SUMMARY"

python3 - <<'PY'
import csv,json,os
root="data/generations"
models=["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
g="g8_nothink_t0"
def q(a,p): return sorted(a)[min(len(a)-1,int((len(a)-1)*p))] if a else 0
summary={"group":g,"config":{"temperature":0.0,"top_p":1.0,"top_k":20,"presence_penalty":0.0,"thinking":False,"max_tokens":30000},"cells":{}}
rows=[]
for m in models:
    comp=[];reason=[];n=length=stop=0;per={}
    for sub in ["fact","reasoning"]:
        sn=sl=ss=0
        p=os.path.join(root,f"{m}_{g}",f"general_qa_{sub}.jsonl")
        for line in open(p,encoding="utf-8"):
            if not line.strip(): continue
            r=json.loads(line);mo=r.get("model_output") or {};ch=(mo.get("choices") or [{}])[0]
            u=mo.get("usage") or {};c=u.get("completion_tokens",0) or 0
            rt=(u.get("completion_tokens_details") or {}).get("reasoning_tokens",0) or 0
            fr=ch.get("finish_reason");sn+=1;sl+=fr=="length";ss+=fr=="stop"
            comp.append(c);reason.append(rt)
        per[sub]={"n":sn,"length":sl,"stop":ss};n+=sn;length+=sl;stop+=ss
    summary["cells"][m]={"n":n,"length":length,"stop":stop,"truncation_rate":length/n if n else None,
        "completion_p50":q(comp,.5),"completion_p90":q(comp,.9),"completion_max":max(comp) if comp else 0,
        "reasoning_p50":q(reason,.5),"reasoning_p90":q(reason,.9),"subsets":per}
    rows.append([m,n,length,summary["cells"][m]["completion_p50"],summary["cells"][m]["completion_p90"]])
json.dump(summary,open(os.path.join(root,"G8_SUMMARY.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
with open(os.path.join(root,"G8_SUMMARY.csv"),"w",encoding="utf-8",newline="") as f:
    w=csv.writer(f);w.writerow(["model","n","length","completion_p50","completion_p90"]);w.writerows(rows)
print("G8_SUMMARY written")
PY

for m in "${models[@]}"; do
  ln -sfn "$pred_root/${m}_${group}" "$stage_root/$group/predictions/$m"
done

# G8 judges immediately after its predictions complete (user-approved parallel stream):
# 32 workers per judge (user approved speedup 2026-12-05), serial across judges/models within G8.
for judge in "${judges[@]}"; do
  workers=32
  echo "[$(date -Is)] [g8 phase] judge=$judge workers=$workers"
  for m in "${models[@]}"; do
    out=$judge_root/${group}_${m}.jsonl
    log=$log_dir/${group}_${m}_${judge}.log
    missing=$(M="$m" G="$group" J="$judge" OUT="$out" PRED="$pred_root" python3 -c '
import json,os
m=os.environ["M"];g=os.environ["G"];j=os.environ["J"];out=os.environ["OUT"];pred=os.environ["PRED"]
exp=0
for sub in ["fact","reasoning"]:
    p=os.path.join(pred,m+"_"+g,"general_qa_"+sub+".jsonl")
    for l in open(p,encoding="utf-8"):
        r=json.loads(l)
        fr=(((r.get("model_output") or {}).get("choices") or [{}])[0]).get("finish_reason")
        exp+= fr!="length"
ok=0
if os.path.exists(out):
    for l in open(out,encoding="utf-8"):
        try: r=json.loads(l)
        except Exception: continue
        if r.get("judge")==j and r.get("dims"): ok+=1
print(exp-ok)')
    if [[ $missing -le 5 ]]; then
      echo "[$(date -Is)] [g8 skip] $judge $m missing=$missing (left for final retry pass)"
      continue
    fi
    echo "[$(date -Is)] [g8 start] $judge $m missing=$missing"
    OUT_PATH="$out" JUDGE_WORKERS="$workers" JUDGE_TIMEOUT=600 JUDGE_MAX_TOKENS=16384 SKIP_LENGTH=1 \
      "$python_bin" "src/judge/judge_corrected_2x2x2.py" \
      "$stage_root/$group" "$m" 0 "$judge" >>"$log" 2>&1 || echo "[$(date -Is)] [g8 warn] $judge $m judge exit nonzero"
    echo "[$(date -Is)] [g8 done] $judge $m"
  done
done

python3 - <<'PY'
import csv,json,os,statistics,itertools
pred_root="data/generations"
judge_root="data/judge_outputs/main_grid"
models=["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
g="g8_nothink_t0"
judges=["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max","kimi-k3.1-pro"]
def load(p):
    return [json.loads(l) for l in open(p,encoding="utf-8") if l.strip()] if os.path.exists(p) else []
summary={"group":g,"judges":judges,"cells":{}}
rows=[]
for m in models:
    recs=load(os.path.join(judge_root,f"{g}_{m}.jsonl"))
    lc=sum((((r.get("model_output") or {}).get("choices") or [{}])[0]).get("finish_reason")=="length"
           for sub in ["fact","reasoning"] for r in load(os.path.join(pred_root,f"{m}_{g}",f"general_qa_{sub}.jsonl")))
    per={};maps={}
    for j in judges:
        rs=[r for r in recs if r.get("judge")==j and r.get("dims")]
        maps[j]={(r["sub"],r["idx"]):r["dims"] for r in rs}
        ov=[r["dims"]["overall"] for r in rs];fth=[r["dims"]["faithfulness"] for r in rs]
        per[j]={"n":len(rs),"overall_mean":statistics.mean(ov) if ov else None,
                "faithfulness_mean":statistics.mean(fth) if fth else None,
                "overall_ge4_judged":sum(x>=4 for x in ov)/len(ov) if ov else None,
                "overall_ge4_all1000":sum(x>=4 for x in ov)/1000 if ov else None}
    common=set.intersection(*(set(maps[j]) for j in judges))
    cons=[statistics.mean([maps[j][k]["overall"] for j in judges]) for k in common]
    summary["cells"][m]={"length":lc,"per_judge":per,"four_judge_common_n":len(common),
        "four_judge_consensus_mean":statistics.mean(cons) if cons else None}
    for j in judges:
        s=per[j];rows.append([m,j,s["n"],lc,s["overall_mean"],s["faithfulness_mean"],s["overall_ge4_judged"],s["overall_ge4_all1000"]])
json.dump(summary,open(os.path.join(judge_root,"G8_JUDGE_SUMMARY.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=2)
with open(os.path.join(judge_root,"G8_JUDGE_SUMMARY.csv"),"w",encoding="utf-8",newline="") as f:
    w=csv.writer(f);w.writerow(["model","judge","n","length","overall_mean","faithfulness_mean","overall_ge4_judged","overall_ge4_all1000"]);w.writerows(rows)
print("G8_JUDGE_SUMMARY written")
PY
echo "[$(date -Is)] [g8] all complete"
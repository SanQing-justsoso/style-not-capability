#!/bin/bash
# Wait for G7, then run four judges on all 7 groups x 8 models x 1000 predictions.
set -euo pipefail

eval_root=data
root=.
pred_root=$eval_root/generations
stage_root=$eval_root/judge_stage/main_grid
judge_root=$eval_root/judge_outputs/main_grid
log_dir=$root/logs/judge
python_bin=/usr/bin/python3
models=(s0_oo s0_ro s0_or s0_rr s1_oo s1_ro s1_or s1_rr)
groups=(g5_nothink_general g6_nothink_reasoning g1_think_official g2_think_t0 g3_think_presence0 g4_think_old g7_think_t06)
judges=(deepseek-v4.1-flash-1017 qwen3.8-max qwen4-max kimi-k3.1-pro)

mkdir -p "$stage_root" "$judge_root" "$log_dir"

echo "[$(date -Is)] [wait] waiting for G7_SUMMARY.json"
while [[ ! -f $pred_root/G7_SUMMARY.json ]]; do
  sleep 60
done
echo "[$(date -Is)] [wait] G7 summary found; validating all prediction directories"

python3 - <<'PY'
import json,os,sys
root="data/generations"
models=["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
groups=["g5_nothink_general","g6_nothink_reasoning","g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
expected={"fact":385,"reasoning":615}
errors=[]
for g in groups:
    for m in models:
        d=os.path.join(root,f"{m}_{g}")
        for sub,n in expected.items():
            p=os.path.join(d,f"general_qa_{sub}.jsonl")
            if not os.path.exists(p): errors.append(f"missing {p}"); continue
            ids=set()
            for line in open(p,encoding="utf-8"):
                if line.strip(): ids.add(json.loads(line)["index"])
            if ids != set(range(n)): errors.append(f"bad indices {p}: {len(ids)}/{n}")
if errors:
    print("\n".join(errors),file=sys.stderr); raise SystemExit(1)
print("validated 7 groups x 8 models x 1000 predictions")
PY

for group in "${groups[@]}"; do
  for model in "${models[@]}"; do
    mkdir -p "$stage_root/$group/predictions"
    ln -sfn "$pred_root/${model}_${group}" "$stage_root/$group/predictions/$model"
  done
done

# Judge-first serial order: finish ALL 56 cells for one judge before the next.
# Within one judge task, 32 concurrent requests. Resume is per (judge,sub,idx),
# so completed records from any earlier ordering are preserved.
for judge in "${judges[@]}"; do
  workers=32
  echo "[$(date -Is)] [phase] judge=$judge workers=$workers"
  for group in "${groups[@]}"; do
    for model in "${models[@]}"; do
      out=$judge_root/${group}_${model}.jsonl
      log=$log_dir/${group}_${model}_${judge}.log
      echo "[$(date -Is)] [start] $judge $group $model workers=$workers"
      OUT_PATH="$out" JUDGE_WORKERS="$workers" JUDGE_TIMEOUT=600 JUDGE_MAX_TOKENS=16384 SKIP_LENGTH=1 \
        "$python_bin" "src/judge/judge_corrected_2x2x2.py" \
        "$stage_root/$group" "$model" 0 "$judge" >>"$log" 2>&1
      echo "[$(date -Is)] [done] $judge $group $model"
    done
    echo "[$(date -Is)] [group] $judge $group complete"
  done
  echo "[$(date -Is)] [phase] judge=$judge complete"
done

python3 - <<'PY'
import csv,json,os,statistics,itertools
pred_root="data/generations"
judge_root="data/judge_outputs/main_grid"
models=["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
groups=["g5_nothink_general","g6_nothink_reasoning","g1_think_official","g2_think_t0","g3_think_presence0","g4_think_old","g7_think_t06"]
judges=["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max","kimi-k3.1-pro"]
dims=["faithfulness","correctness","completeness","professionalism","overall"]
def load(path):
    if not os.path.exists(path): return []
    return [json.loads(l) for l in open(path,encoding="utf-8") if l.strip()]
def length_count(group,model):
    n=0
    for sub in ["fact","reasoning"]:
        for r in load(os.path.join(pred_root,f"{model}_{group}",f"general_qa_{sub}.jsonl")):
            fr=(((r.get("model_output") or {}).get("choices") or [{}])[0]).get("finish_reason")
            n+=fr=="length"
    return n
summary={"judges":judges,"groups":{},"cells":{}}
rows=[]
for group in groups:
    summary["groups"][group]={}
    for model in models:
        recs=load(os.path.join(judge_root,f"{group}_{model}.jsonl"))
        lc=length_count(group,model)
        per_judge={}
        maps={}
        for j in judges:
            rs=[r for r in recs if r.get("judge")==j and r.get("dims")]
            mp={(r["sub"],r["idx"]):r["dims"] for r in rs}; maps[j]=mp
            ov=[r["dims"]["overall"] for r in rs]; fth=[r["dims"]["faithfulness"] for r in rs]
            per_judge[j]={
                "n":len(rs),
                "overall_mean":statistics.mean(ov) if ov else None,
                "faithfulness_mean":statistics.mean(fth) if fth else None,
                "overall_ge4_judged":sum(x>=4 for x in ov)/len(ov) if ov else None,
                "overall_ge4_all1000":sum(x>=4 for x in ov)/1000 if ov else None,
                "faithfulness_ge4_judged":sum(x>=4 for x in fth)/len(fth) if fth else None,
            }
        common=set.intersection(*(set(maps[j]) for j in judges)) if judges else set()
        consensus=[]
        teacher_diffs=[]
        for k in common:
            vals=[maps[j][k]["overall"] for j in judges]
            consensus.append(statistics.mean(vals))
            others=[maps[j][k]["overall"] for j in judges if j!="qwen3.8-max"]
            teacher_diffs.append(maps["qwen3.8-max"][k]["overall"]-statistics.mean(others))
        pairwise={}
        for a,b in itertools.combinations(judges,2):
            ks=set(maps[a])&set(maps[b])
            if not ks: continue
            diffs=[abs(maps[a][k]["overall"]-maps[b][k]["overall"]) for k in ks]
            pairwise[f"{a}|{b}"]={"n":len(ks),"exact":statistics.mean(x==0 for x in diffs),"within1":statistics.mean(x<=1 for x in diffs),"mean_abs_diff":statistics.mean(diffs)}
        item={"length":lc,"judged_coverage":(1000-lc)/1000,"per_judge":per_judge,
              "four_judge_common_n":len(common),
              "four_judge_consensus_mean":statistics.mean(consensus) if consensus else None,
              "four_judge_consensus_ge4":sum(x>=4 for x in consensus)/len(consensus) if consensus else None,
              "qwen38_teacher_bias":statistics.mean(teacher_diffs) if teacher_diffs else None,
              "pairwise":pairwise}
        summary["cells"][f"{group}|{model}"]=item
        for j in judges:
            s=per_judge[j]
            rows.append([group,model,j,s["n"],lc,s["overall_mean"],s["faithfulness_mean"],s["overall_ge4_judged"],s["overall_ge4_all1000"],s["faithfulness_ge4_judged"]])
with open(os.path.join(judge_root,"JUDGE_SUMMARY.json"),"w",encoding="utf-8") as f: json.dump(summary,f,ensure_ascii=False,indent=2)
with open(os.path.join(judge_root,"JUDGE_SUMMARY.csv"),"w",encoding="utf-8",newline="") as f:
    w=csv.writer(f); w.writerow(["group","model","judge","n","length","overall_mean","faithfulness_mean","overall_ge4_judged","overall_ge4_all1000","faithfulness_ge4_judged"]); w.writerows(rows)
print(json.dumps(summary,ensure_ascii=False,indent=2))
PY

echo "[$(date -Is)] [master] four-judge full evaluation complete"

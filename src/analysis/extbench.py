import glob, json, os, collections
ROOT = "data/generations_extbench"
cells = ["s0_oo","s0_ro","s0_or","s0_rr","s1_oo","s1_ro","s1_or","s1_rr"]
res = collections.defaultdict(dict)
for c in cells:
    for p in glob.glob(f"{ROOT}/{c}/**/*.json", recursive=True):
        try: d = json.load(open(p, encoding="utf-8"))
        except Exception: continue
        txt = json.dumps(d, ensure_ascii=False)
        if "accuracy" not in txt and "score" not in txt: continue
        # evalscope 报告结构：{"summarizer": {"summary": {dataset: {metric: value}}}}
        def walk(o, path=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if isinstance(v, (int, float)) and any(s in path.lower() for s in ("ifeval","ceval","accuracy","prompt_strict","inst_strict")):
                        res[c][f"{path}/{k}"] = v
                    else:
                        walk(v, f"{path}/{k}")
            elif isinstance(o, list):
                for i, v in enumerate(o[:3]): walk(v, f"{path}[{i}]")
        walk(d)
for c in cells:
    if res[c]:
        print("==", c)
        for k, v in sorted(res[c].items())[:14]:
            print("   %-70s %.4f" % (k[-70:], v))

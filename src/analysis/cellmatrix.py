import glob, json, collections, os
ok = collections.Counter()
for f in glob.glob("*.jsonl"):
    b = os.path.basename(f)[:-6]
    for l in open(f, encoding="utf-8", errors="replace"):
        try: d = json.loads(l)
        except: continue
        if d.get("dims"): ok[(d.get("judge","?"), b)] += 1
JUDGES = ["deepseek-v4.1-flash-1017", "qwen3.8-max", "qwen4-max", "kimi-k3.1-pro"]
SHORT = ["deepseek", "qwen3.8", "qwen4", "kimi"]
print("%-38s %s" % ("cell", " ".join("%9s" % s for s in SHORT)))
for b in sorted({b for (_, b) in ok}):
    print("%-38s %s" % (b, " ".join("%9d" % ok[(j, b)] for j in JUDGES)))

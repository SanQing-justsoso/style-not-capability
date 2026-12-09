import glob, json, sys
n = 0
for f in glob.glob("*.jsonl"):
    if f.split("/")[-1].startswith("g8_"): continue
    for l in open(f, encoding="utf-8", errors="replace"):
        try: d = json.loads(l)
        except: continue
        if d.get("judge") == "kimi-k3.1-pro" and d.get("dims"): n += 1
print(n)

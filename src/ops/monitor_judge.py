#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本机判分监控面板：在 iTerm 里运行，每 30s 通过 ssh 拉取 node-a 状态并刷屏。

用法：
    python3 monitor_judge.py            # 持续刷新（Ctrl-C 退出）
    python3 monitor_judge.py --once     # 只打印一屏
    python3 monitor_judge.py -i 15      # 15 秒刷新一次
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime

HOST = os.environ.get("JUDGE_HOST", "localhost")
JUDGES = ["deepseek-v4.1-flash-1017", "qwen3.8-max", "qwen4-max", "kimi-k3.1-pro"]
PER_JUDGE_TOTAL = 56000
GRAND_TOTAL = 224000

REMOTE = r'''
import json,glob,os,subprocess
root="data/judge_outputs/main_grid"
pred="data/generations"
JS=["deepseek-v4.1-flash-1017","qwen3.8-max","qwen4-max","kimi-k3.1-pro"]
per={j:{"ok":0,"err":0} for j in JS}
g8={j:{"ok":0,"err":0} for j in JS}
base={j:{"ok":0,"err":0} for j in JS}
for p in glob.glob(root+"/*.jsonl"):
    b=os.path.basename(p)
    tgt = g8 if b.startswith("g8_") else base if b.startswith("base9b_") else per
    for l in open(p,encoding="utf-8"):
        try: r=json.loads(l)
        except Exception: continue
        j=r.get("judge")
        if j not in tgt: continue
        if r.get("dims"): tgt[j]["ok"]+=1
        else: tgt[j]["err"]+=1
cur=None;cur8=None
try:
    out=subprocess.run(["pgrep","-af","judge_corrected_2x2x2.py"],capture_output=True,text=True).stdout
    for line in out.splitlines():
        parts=line.split()
        if len(parts)>=7 and parts[1].endswith("python3"):
            pid,script,run_dir,model,_,judge=parts[0],parts[2],parts[3],parts[4],parts[5],parts[6]
            group=os.path.basename(run_dir)
            ok=err=0
            fp=os.path.join(root,group+"_"+model+".jsonl")
            if os.path.exists(fp):
                for l in open(fp,encoding="utf-8"):
                    try: r=json.loads(l)
                    except Exception: continue
                    if r.get("judge")!=judge: continue
                    if r.get("dims"): ok+=1
                    else: err+=1
            expected=0
            for sub in ["fact","reasoning"]:
                pp=os.path.join(pred,model+"_"+group,"general_qa_"+sub+".jsonl")
                if os.path.exists(pp):
                    for l in open(pp,encoding="utf-8"):
                        try: r=json.loads(l)
                        except Exception: continue
                        fr=(((r.get("model_output") or {}).get("choices") or [{}])[0]).get("finish_reason")
                        expected+= fr!="length"
            rec={"pid":pid,"judge":judge,"group":group,"model":model,"ok":ok,"err":err,"expected":expected}
            if group.startswith("g8_"):
                if cur8 is None: cur8=rec
            elif not group.startswith("base9b_"):
                if cur is None: cur=rec
except Exception: pass
watcher=[]
try:
    for pid in subprocess.run(["pgrep","-f","run_full2x2x2_judge_all.sh"],capture_output=True,text=True).stdout.split():
        cl=open("/proc/"+pid+"/cmdline","rb").read().split(b"\0")
        if len(cl)>=2 and cl[0]==b"bash" and cl[1].endswith(b"run_full2x2x2_judge_all.sh"):
            watcher.append(pid)
except Exception: pass
log=[]
try:
    log=open("./logs/judge_master.log",encoding="utf-8").read().splitlines()[-6:]
except Exception: pass
print(json.dumps({"per":per,"g8":g8,"base":base,"cur":cur,"cur8":cur8,"watcher":watcher,"log":log,
                  "summary":os.path.exists(root+"/JUDGE_SUMMARY.json"),
                  "base_summary":os.path.exists(root+"/BASE_ANCHOR_SUMMARY.json")},ensure_ascii=False))
'''


def fetch():
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=10", HOST, "python3 - <<'PY'\n" + REMOTE + "\nPY"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:200] or "ssh failed")
    return json.loads(r.stdout.strip().splitlines()[-1])


def fmt_eta(minutes):
    if minutes is None:
        return "  --  "
    if minutes < 60:
        return "%4.0fm" % minutes
    return "%4.1fh" % (minutes / 60)


def render(state, rates, window, interval):
    now = datetime.now().strftime("%H:%M:%S")
    lines = []
    lines.append("=" * 78)
    lines.append(" 判分监控  %s   刷新 %ds   watcher: %s" % (
        now, interval,
        ("PID " + ",".join(state["watcher"])) if state["watcher"] else "!! 不在运行 !!"))
    lines.append("=" * 78)
    grand = sum(v["ok"] for v in state["per"].values())
    lines.append(" 主队列  %6d / %d  (%5.2f%%)" % (grand, GRAND_TOTAL, grand / GRAND_TOTAL * 100))
    lines.append("-" * 78)
    lines.append(" %-26s %8s %6s %9s %8s" % ("裁判(主队列)", "ok/56000", "err", "速率/min*", "ETA"))
    for j in JUDGES:
        v = state["per"][j]
        rate = rates.get(j)
        eta = (PER_JUDGE_TOTAL - v["ok"]) / rate if rate and rate > 0.5 and window >= 120 else None
        if eta is not None:
            eta_s = fmt_eta(eta)
        elif v["ok"] == 0 and not (state["cur"] and state["cur"]["judge"] == j):
            eta_s = "  排队"
        elif state["cur"] and state["cur"]["judge"] == j:
            eta_s = " 测算中"
        elif v["ok"] > 0:
            eta_s = " 待补判"
        else:
            eta_s = "  --  "
        mark = "▶" if state["cur"] and state["cur"]["judge"] == j else " "
        lines.append("%s%-26s %8d %6d %9s %8s" % (
            mark, j, v["ok"], v["err"],
            ("%7.1f" % rate) if rate is not None else "     --",
            eta_s))
    g8ok = sum(v["ok"] for v in state["g8"].values())
    bok = sum(v["ok"] for v in state["base"].values())
    berr = sum(v["err"] for v in state["base"].values())
    bmark = " ✅完成" if state.get("base_summary") else ""
    g8rate = rates.get("__g8__")
    g8eta = "     --"
    if g8rate and g8rate > 0.5 and window >= 120 and g8ok < 32000:
        g8eta = fmt_eta((32000 - g8ok) / g8rate)
    lines.append(" G8 补跑合计   %6d / 32000  ETA %s   base 锚点 %5d / 4000 (err %d)%s" % (
        g8ok, g8eta, bok, berr, bmark))
    lines.append("-" * 78)
    c = state["cur"]
    if c:
        pct = c["ok"] / c["expected"] * 100 if c["expected"] else 0
        lines.append(" 主当前  %s  %s / %s   %d/%d (%.1f%%)  err=%d  pid=%s" % (
            c["judge"], c["group"], c["model"], c["ok"], c["expected"], pct, c["err"], c["pid"]))
    else:
        lines.append(" 主当前  （主队列无判分进程在跑）")
    c8 = state.get("cur8")
    if c8:
        pct = c8["ok"] / c8["expected"] * 100 if c8["expected"] else 0
        lines.append(" G8当前  %s  %s   %d/%d (%.1f%%)  pid=%s" % (
            c8["judge"], c8["model"], c8["ok"], c8["expected"], pct, c8["pid"]))
    if state["summary"]:
        lines.append(" ★ JUDGE_SUMMARY.json 已生成：全部判分完成！")
    lines.append("-" * 78)
    for l in state["log"]:
        lines.append(" " + l[:110])
    lines.append("=" * 78)
    lines.append(" *速率=近5min滑动均值；启动不足2min时ETA显示测算中。Ctrl-C 退出")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--interval", type=int, default=10)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    hist = []  # (ts, {judge: ok})，速率用最长 5min 滑动窗口，抹平批量落盘 burst

    def rates_for(state, ts):
        hist.append((ts, {j: state["per"][j]["ok"] for j in JUDGES}
                     | {"__g8__": sum(v["ok"] for v in state["g8"].values())}))
        while len(hist) > 1 and ts - hist[0][0] > 300:
            hist.pop(0)
        base = hist[0]
        dt = ts - base[0]
        out = {}
        if dt > 0:
            for k in base[1]:
                out[k] = (state["per"][k]["ok"] - base[1][k]) / dt * 60 if k != "__g8__" \
                    else (sum(v["ok"] for v in state["g8"].values()) - base[1][k]) / dt * 60
        return out, dt

    # 首帧先采两个样本（间隔 10s），让速率/ETA 第一屏就有值
    try:
        s0 = fetch()
        rates_for(s0, time.time())
        time.sleep(10)
    except KeyboardInterrupt:
        print("\nbye")
        return
    except Exception:
        pass
    while True:
        try:
            state = fetch()
            ts = time.time()
            rates, window = rates_for(state, ts)
            print("\033[2J\033[H" + render(state, rates, window, a.interval), flush=True)
        except KeyboardInterrupt:
            print("\nbye")
            return
        except Exception as e:
            print("\033[2J\033[H 拉取失败：%s\n %ds 后重试" % (e, a.interval), flush=True)
        if a.once:
            return
        try:
            time.sleep(a.interval)
        except KeyboardInterrupt:
            print("\nbye")
            return


if __name__ == "__main__":
    main()
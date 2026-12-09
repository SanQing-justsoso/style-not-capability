#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""溯源归因：风格特征能否预测答案来源（O=deepseek 系 / R=qwen3.8-max 再生成）。

四个对照条件：
  A  只有长度                      —— 基线
  B  长度 + 全部风格特征            —— 上限
  C1 风格特征（长度匹配子样本）      —— 真正"除去长度"的方式一
  C2 风格特征（计数全部换成每千字符率，去掉 n_char）—— 方式二

三种切分：
  1 按题目切分（sub,idx 唯一键，70/30）—— 防止同题跨格泄漏
  2 跨模式迁移：think 训练 → nothink 测试
  3 跨题型迁移：reasoning 训练 → fact 测试

模型：L2 逻辑回归（numpy 实现），报 AUC / 准确率 / 按题 bootstrap 95% CI。
"""
import csv
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CSV = os.path.join(REPO, "data", "style_features.csv")
COUNT_COLS = ["n_para", "n_line", "n_head", "n_bullet", "n_numitem", "n_bold",
              "n_table", "n_code"]
META = ["cell", "group", "sub", "idx", "sft", "cot", "ans_src", "mode"]


def load():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    cols = [c for c in rows[0] if c not in META]
    X = {}
    for c in cols:
        X[c] = np.array([float(r[c] or 0.0) for r in rows], dtype=np.float64)
    # 计数特征 → 每千字符率（用于 C2）
    n = np.maximum(X["n_char"], 1.0)
    for c in COUNT_COLS:
        X[c + "_rate"] = X[c] * 1000.0 / n
    meta = {c: [r[c] for r in rows] for c in META}
    return X, meta, cols


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s)
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s), dtype=np.float64)
    r[order] = np.arange(1, len(s) + 1)
    # 处理并列
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def fit_lr(Xtr, ytr, l2=1.0, iters=600, lr=0.5):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (Xtr - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = Z.T @ (p - ytr) / len(ytr) + l2 * w / len(ytr)
        gb = float((p - ytr).mean())
        w -= lr * g
        b -= lr * gb
    return w, b, mu, sd


def predict(w, b, mu, sd, X):
    Z = (X - mu) / sd
    return 1.0 / (1.0 + np.exp(-(Z @ w + b)))


def boot_ci(y, s, keys, n_boot=400, seed=0):
    rnd = random.Random(seed)
    uk = sorted(set(keys))
    idx_by_key = {}
    for i, k in enumerate(keys):
        idx_by_key.setdefault(k, []).append(i)
    aucs = []
    for _ in range(n_boot):
        samp = [uk[rnd.randrange(len(uk))] for _ in range(len(uk))]
        idx = [i for k in samp for i in idx_by_key[k]]
        a = auc(np.asarray(y)[idx], np.asarray(s)[idx])
        if not math.isnan(a):
            aucs.append(a)
    aucs.sort()
    if len(aucs) < 20:
        return float("nan"), float("nan")
    return aucs[int(0.025 * len(aucs))], aucs[int(0.975 * len(aucs))]


def run(name, X, meta, feat_cols, tr_mask, te_mask, label_fn, boot=True):
    cols = [c for c in feat_cols if c in X]
    Xtr = np.column_stack([X[c][tr_mask] for c in cols])
    Xte = np.column_stack([X[c][te_mask] for c in cols])
    ytr = np.array([label_fn(i) for i in np.where(tr_mask)[0]], dtype=np.float64)
    yte = np.array([label_fn(i) for i in np.where(te_mask)[0]], dtype=np.float64)
    if len(set(ytr)) < 2 or len(set(yte)) < 2:
        print(f"  {name:34s} 样本不足，跳过")
        return None
    w, b, mu, sd = fit_lr(Xtr, ytr)
    s = predict(w, b, mu, sd, Xte)
    a = auc(yte, s)
    acc = float(((s >= 0.5).astype(int) == yte).mean())
    lo = hi = float("nan")
    if boot:
        keys = [f"{meta['sub'][i]}|{meta['idx'][i]}" for i in np.where(te_mask)[0]]
        lo, hi = boot_ci(yte, s, keys)
    print(f"  {name:34s} AUC={a:.3f} [{lo:.3f},{hi:.3f}]  acc={acc:.3f}  n_test={len(yte)}")
    return a, w, cols


def main():
    X, meta, base_cols = load()
    N = len(meta["cell"])
    print(f"样本 {N}")
    mode = np.array(meta["mode"])
    sub = np.array(meta["sub"])
    ans = np.array(meta["ans_src"])
    grp = np.array(meta["group"])
    qkey = np.array([f"{s}|{i}" for s, i in zip(meta["sub"], meta["idx"])])

    # ---------- R vs O 特征差异（标准化均差） ----------
    print("\n=== 答案来源 R vs O 的特征差异（think 模式，标准化均差 Cohen's d）===")
    th = mode == "think"
    rows = []
    for c in sorted(set(base_cols)):
        a = X[c][th & (ans == "r")]
        b = X[c][th & (ans == "o")]
        if len(a) < 50 or len(b) < 50:
            continue
        sd = math.sqrt((a.var() + b.var()) / 2) or 1.0
        rows.append((abs(a.mean() - b.mean()) / sd, c, a.mean(), b.mean()))
    rows.sort(reverse=True)
    print("  %-22s %10s %10s %8s" % ("特征", "R 均值", "O 均值", "d"))
    for d, c, am, bm in rows[:16]:
        print("  %-22s %10.3f %10.3f %8.2f" % (c, am, bm, d))

    # ---------- 条件 A/B/C2：按题目切分 ----------
    rnd = random.Random(7)
    uq = sorted(set(qkey))
    rnd.shuffle(uq)
    tr_keys = set(uq[: int(0.7 * len(uq))])
    tr = np.array([k in tr_keys for k in qkey])
    te = ~tr

    style_all = [c for c in base_cols if c != "n_char"]
    rate_cols = list(dict.fromkeys(
        [c for c in X if c.endswith("_rate")] +
        [c for c in base_cols if c not in COUNT_COLS and c != "n_char"]))

    lab = lambda i: 1.0 if ans[i] == "r" else 0.0

    print("\n=== 条件 A/B/C2（按题目 70/30 切分，think 模式）===")
    run("A 只有长度", X, meta, ["n_char"], tr & th, te & th, lab)
    run("B 长度+全部风格", X, meta, base_cols, tr & th, te & th, lab)
    run("C2 风格(率化,去长度)", X, meta, rate_cols, tr & th, te & th, lab)

    # ---------- 条件 C1：长度匹配子样本 ----------
    print("\n=== 条件 C1：长度匹配子样本（think 模式）===")
    ln = X["n_char"][th]
    order = np.argsort(ln)
    nb = 40
    bins = np.array_split(order, nb)
    sel = []
    for b in bins:
        idx = np.where(th)[0][b]
        r_idx = [i for i in idx if ans[i] == "r"]
        o_idx = [i for i in idx if ans[i] == "o"]
        k = min(len(r_idx), len(o_idx))
        if k < 5:
            continue
        rnd.shuffle(r_idx)
        rnd.shuffle(o_idx)
        sel += r_idx[:k] + o_idx[:k]
    sel = np.array(sel)
    print(f"  匹配后样本 {len(sel)}（R {int((ans[sel]=='r').sum())} / O {int((ans[sel]=='o').sum())}）")
    sel_mask = np.zeros(N, dtype=bool)
    sel_mask[sel] = True
    run("C1 风格(长度匹配,去n_char)", X, meta, style_all, sel_mask & tr, sel_mask & te, lab)

    # ---------- 迁移 ----------
    print("\n=== 迁移测试（模型用 C2 特征）===")
    run("think→nothink", X, meta, rate_cols, th, ~th, lab)
    run("reasoning→fact", X, meta, rate_cols, th & (sub == "reasoning"),
        th & (sub == "fact"), lab)
    run("think→G8(nothink T=0)", X, meta, rate_cols, th & (grp != "g8_nothink_t0"),
        grp == "g8_nothink_t0", lab)

    # ---------- 系数 ----------
    print("\n=== C2 模型标准化系数（think 模式，|系数| 前 12）===")
    Xtr = np.column_stack([X[c][tr & th] for c in rate_cols])
    ytr = np.array([lab(i) for i in np.where(tr & th)[0]])
    w, b, mu, sd = fit_lr(Xtr, ytr)
    pairs = sorted(zip(rate_cols, w), key=lambda x: -abs(x[1]))
    for c, v in pairs[:12]:
        print("  %-24s %+.3f" % (c, v))


if __name__ == "__main__":
    main()

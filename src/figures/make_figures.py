#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figures for the paper, drawn in a flat publication style.

Design rules taken from comparable NLP papers:
  * flat saturated fills with thin black strokes, no pastel rounded boxes
  * bold sans-serif labels, generous whitespace
  * heat tables annotate values and carry no colorbar; alternate rows get a light band
  * colour is used for emphasis only

Outputs fig1_pipeline / fig2_format / fig3_judgebias as vector PDF (for LaTeX) and SVG.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

BLUE = "#4C72B0"
ORANGE = "#DD8452"
GREY = "#C7C7C7"
LIGHT = "#F2F2F2"
BLACK = "#222222"
BAND = "#000000"


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def node(ax, cx, cy, w, h, text, fc, fs=7.4, tc=BLACK):
    ax.add_patch(Ellipse((cx, cy), w, h, facecolor=fc, edgecolor=BLACK, linewidth=0.9, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold",
            color=tc, zorder=3)


def arrow(ax, x1, y1, x2, y2, color=BLACK):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 linewidth=0.9, color=color, shrinkA=0, shrinkB=0, zorder=1))


# ------------------------------------------------------------------ figure 1
def fig1():
    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    node(ax, 12, 34, 20, 12, "DeepSeek-V4.1", BLUE, tc="white")
    node(ax, 12, 16, 20, 12, "Qwen3.8-Max", ORANGE, tc="white")
    node(ax, 39, 25, 30, 15, "corpus O: 0.0% markdown\ncorpus R: 97.0% markdown", LIGHT, fs=7.0)
    node(ax, 68, 25, 22, 15, "2x2x2 crossing\n8 cells, 7,999 rows", GREY, fs=7.0)
    node(ax, 91, 25, 17, 15, "8 LoRA\nstudents", GREY, fs=7.0)

    arrow(ax, 22, 34, 25, 29)
    arrow(ax, 22, 16, 25, 21)
    arrow(ax, 54, 25, 57, 25)
    arrow(ax, 79, 25, 82, 25)

    node(ax, 30, 6, 24, 9, "8 decoding configs\n1,000 questions", LIGHT, fs=6.8)
    node(ax, 58, 6, 20, 9, "64,000\ngenerations", LIGHT, fs=6.8)
    node(ax, 86, 6, 22, 9, "4 LLM judges\n2 are the teachers", BLUE, fs=6.8, tc="white")

    ax.plot([90, 90, 30], [18, 12.5, 12.5], color=BLACK, linewidth=0.9, zorder=1)
    arrow(ax, 30, 12.5, 30, 10.5)
    arrow(ax, 42, 6, 48, 6)
    arrow(ax, 68, 6, 75, 6)

    save(fig, "fig1_pipeline")


# ------------------------------------------------------------------ figure 2
CELLS = ["s0_oo", "s0_ro", "s0_or", "s0_rr", "s1_oo", "s1_ro", "s1_or", "s1_rr"]
THINK_MD = [0.0, 0.0, 98.1, 97.3, 0.0, 0.0, 96.8, 95.9]
NOTHINK_MD = [26.2, 24.7, 22.1, 26.8, 69.1, 71.8, 69.9, 72.7]


def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.1), sharey=True)
    x = np.arange(len(CELLS))
    panels = ((axes[0], THINK_MD, BLUE, "thinking"),
              (axes[1], NOTHINK_MD, ORANGE, "non-thinking"))
    for ax, vals, color, title in panels:
        for xi, v in zip(x, vals):
            ax.plot([xi, xi], [0, v], color=color, linewidth=1.1, zorder=2,
                    solid_capstyle="butt")
            ax.plot(xi, v, "o", markersize=4.6, color=color, zorder=3)
            ax.text(xi, v + 3.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8,
                    color="#444444")
        ax.axvline(3.5, color="#BBBBBB", linewidth=0.8, zorder=1)
        ax.set_title(title, fontsize=8.4, pad=5)
        ax.set_xticks(x)
        ax.set_xticklabels([c.split("_")[1] for c in CELLS], fontsize=7.2)
        for x0, x1, lab in ((-0.35, 3.35, "s0"), (3.65, 7.35, "s1")):
            ax.plot([x0, x1], [-0.115, -0.115], transform=ax.get_xaxis_transform(),
                    color="#BBBBBB", linewidth=0.7, clip_on=False)
            ax.text((x0 + x1) / 2, -0.185, lab, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.0, color="#555555", clip_on=False)
        ax.set_xlim(-0.6, len(CELLS) - 0.4)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.grid(True, color="#EBEBEB", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=7.4)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("answers containing markdown (%)", fontsize=7.8)
    axes[0].text(0.0, -0.44, "oo, ro: original answers;  or, rr: regenerated answers;  "
                 "s0 / s1: original / regenerated SFT background",
                 transform=axes[0].transAxes, fontsize=6.8, color="#666666")
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig2_format")


# ------------------------------------------------------------------ figure 3
GROUPS = ["g1 think", "g2 think", "g3 think", "g4 think", "g7 think",
          "g5 non-think", "g6 non-think", "g8 non-think"]
COLS = ["s0_oo", "s0_ro", "s1_oo", "s1_ro", "s0_or", "s0_rr", "s1_or", "s1_rr"]
RAW = {
    "g1 think": [-0.065, -0.058, -0.050, -0.069, 0.087, 0.052, 0.052, 0.048],
    "g2 think": [-0.079, -0.064, -0.063, -0.070, 0.066, 0.045, 0.032, 0.046],
    "g3 think": [-0.063, -0.073, -0.055, -0.037, 0.065, 0.034, 0.055, 0.049],
    "g4 think": [-0.033, -0.068, -0.069, -0.066, 0.037, 0.038, 0.075, 0.058],
    "g7 think": [-0.033, -0.059, -0.051, -0.052, 0.064, 0.043, 0.076, 0.065],
    "g5 non-think": [0.002, -0.021, 0.025, 0.030, -0.019, 0.009, 0.031, 0.014],
    "g6 non-think": [-0.003, -0.000, 0.024, 0.027, -0.036, -0.009, 0.030, 0.034],
    "g8 non-think": [-0.000, 0.013, -0.017, 0.007, -0.008, -0.011, 0.019, 0.032],
}


def fig3():
    M = np.array([RAW[g] for g in GROUPS])
    nrow, ncol = M.shape
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    ax.imshow(M, cmap="RdBu_r", vmin=-0.09, vmax=0.09, aspect="auto")

    for i in range(nrow):
        if i % 2 == 1:
            ax.add_patch(Rectangle((-0.5, i - 0.5), ncol, 1, facecolor=BAND, alpha=0.035,
                                   edgecolor="none", zorder=2))
        for j in range(ncol):
            v = M[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.05 else BLACK, zorder=3)

    ax.axvline(3.5, color=BLACK, linewidth=1.0, zorder=4)
    ax.axhline(4.5, color=BLACK, linewidth=1.0, zorder=4)

    ax.set_xticks(range(ncol))
    ax.set_xticklabels(COLS, fontsize=7.4)
    ax.set_yticks(range(nrow))
    ax.set_yticklabels(GROUPS, fontsize=7.6, fontweight="bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    ax.text(1.5, -0.95, "original answers", ha="center", fontsize=7.8, fontweight="bold")
    ax.text(5.5, -0.95, "regenerated answers", ha="center", fontsize=7.8, fontweight="bold")
    save(fig, "fig3_judgebias")



# ------------------------------------------------------------------ figure 4
JUDGE_NAMES = ["DeepSeek-V4.1", "Qwen3.8-Max", "Qwen4-Max", "Kimi-K3.1"]
JUDGE_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#8172B2"]
ROWS = [
    ("thinking", "SFT background", [0.013, 0.007, 0.004, 0.002], [0.013, 0.012, 0.011, 0.012]),
    ("thinking", "answer source", [0.131, 0.292, 0.204, 0.199], [0.016, 0.014, 0.014, 0.014]),
    ("thinking", "CoT source", [0.064, 0.067, 0.079, 0.086], [0.015, 0.014, 0.013, 0.014]),
    ("non-thinking", "SFT background", [0.185, 0.254, 0.257, 0.236], [0.020, 0.018, 0.018, 0.018]),
    ("non-thinking", "answer source", [-0.007, -0.002, 0.001, -0.002], [0.016, 0.015, 0.014, 0.014]),
    ("non-thinking", "CoT source", [-0.014, -0.000, -0.004, -0.002], [0.017, 0.015, 0.014, 0.014]),
]


def fig4():
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    rows = ROWS
    ys, y = [], 0.0
    for i, r in enumerate(rows):
        if i > 0 and rows[i - 1][0] != r[0]:
            y -= 0.45
        ys.append(y)
        y -= 1.0
    offsets = [-0.27, -0.09, 0.09, 0.27]
    for (mode, name, vals, cis), yy in zip(rows, ys):
        for j, (v, ci) in enumerate(zip(vals, cis)):
            ax.errorbar(v, yy + offsets[j], xerr=ci, fmt="o", markersize=3.6,
                        color=JUDGE_COLORS[j], linewidth=1.0, capsize=0, zorder=3)
        ax.text(-0.02, yy, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7.4, color=BLACK)
    blocks = {}
    for (mode, *_), yy in zip(rows, ys):
        blocks.setdefault(mode, []).append(yy)
    for mode, ylist in blocks.items():
        ax.text(-0.02, max(ylist) + 0.6, mode, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=7.8, fontweight="bold", color=BLACK)
    ax.axvline(0.0, color="#888888", linewidth=0.8, zorder=1)
    for i in range(1, len(rows)):
        ax.axhline((ys[i] + ys[i - 1]) / 2, color="#888888", linewidth=0.8,
                   linestyle=(0, (4, 3)), zorder=1)
    ax.set_ylim(ys[-1] - 0.7, ys[0] + 1.0)
    ax.set_xlim(-0.06, 0.34)
    ax.set_yticks([])
    ax.set_xlabel("effect on overall score (1--5 scale), with 95% confidence interval", fontsize=7.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=7.4, length=2)
    handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=4.2,
                          color=c, label=n) for n, c in zip(JUDGE_NAMES, JUDGE_COLORS)]
    ax.legend(handles=handles, frameon=False, fontsize=7.4, ncol=4, loc="lower right",
              bbox_to_anchor=(1.0, -0.24), handletextpad=0.3, columnspacing=1.2)
    save(fig, "fig4_effects")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()

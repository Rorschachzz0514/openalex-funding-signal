# -*- coding: utf-8 -*-
"""B1 全学科版: 2x3 小多图, 每个学科独立 y 轴, 展示五设定下的资助系数。
   输出 B1_ablation_all_disciplines.{pdf,png} —— 新文件, 不覆盖任何已有文件。"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.join(HERE, "..", "baselines", "comparison_results")

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.7,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
INK, GREY = "#23354A", "#8A93A0"
ACC, BAR, RED = "#4E9E7E", "#BFD9CC", "#D4544E"

DISCS = [("Mathematics", "Mathematics"), ("Physics", "Physics"),
         ("Computer_Science", "Computer Science"), ("Medicine", "Medicine"),
         ("Chemistry", "Chemistry"), ("Environmental_Science", "Environmental Science")]
MODELS = [("OLS", "OLS"), ("Negative Binomial", "NB"), ("Pooled Tobit", "PT"),
          ("Static RE Tobit", "SRE"), ("Dynamic RE Tobit (Wooldridge)", "DRE")]
num = lambda v: float(re.sub(r"\*", "", str(v)))

fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.75))
for ax, (fname, title) in zip(axes.ravel(), DISCS):
    d = pd.read_csv(os.path.join(CMP, f"per_discipline_{fname}.csv")).set_index("var")
    beta = np.array([num(d.loc["funded", f]) for f, _ in MODELS])
    se = np.array([float(str(d.loc["funded", f + "_SE"]).strip("()")) for f, _ in MODELS])
    ci = 1.96 * se
    labs = [s for _, s in MODELS]
    xs = np.arange(5)
    dre = beta[-1]

    ax.bar(xs, beta, width=0.66, color=[BAR] * 4 + [ACC],
           edgecolor=INK, linewidth=[0.5] * 4 + [1.0], zorder=3)
    ax.errorbar(xs, beta, yerr=ci, fmt="none", ecolor=INK,
                elinewidth=0.7, capsize=1.8, capthick=0.7, zorder=4)
    ax.axhline(0, color=GREY, lw=0.7, zorder=2)
    ax.axhline(dre, color=ACC, lw=0.8, ls="--", zorder=2)

    lo = min(0, (beta - ci).min()) * 1.22
    hi = max(0, (beta + ci).max()) * 1.30
    ax.set_ylim(lo if lo < 0 else 0, hi)

    # 只在 DRE 明显非零时标倍数, 否则标 "DRE ≈ 0"
    down = abs(beta.min()) > abs(beta.max())
    ax_x, ax_y = (0.03, 0.06) if down else (0.97, 0.93)
    ha_, va_ = ("left", "bottom") if down else ("right", "top")
    if abs(dre) > 0.05:
        r = beta[3] / dre
        ax.text(ax_x, ax_y, f"SRE / DRE = {r:.2f}×", transform=ax.transAxes,
                ha=ha_, va=va_, fontsize=6.8, color=RED, fontweight="bold")
    else:
        ax.text(ax_x, ax_y, "DRE benchmark ≈ 0", transform=ax.transAxes,
                ha=ha_, va=va_, fontsize=6.8, color=GREY, style="italic")

    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=6.4)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_title(title, fontsize=8.2, fontweight="bold", color=INK, pad=3)
    ax.tick_params(labelsize=6.4, length=2.0, width=0.7)
    ax.grid(axis="y", lw=0.45, color="#E7EAEE", zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)

for ax in axes[:, 0]:
    ax.set_ylabel(r"$\hat{\beta}_{\mathrm{funded}}$", fontsize=8)

fig.text(0.5, -0.045,
         "Green bar / dashed line: the dynamic RE Tobit (DRE) benchmark.  "
         "Error bars: 95% CI.  Note the independent y-scales.",
         ha="center", fontsize=6.9, color=GREY, style="italic")
fig.tight_layout(w_pad=1.1, h_pad=1.5)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"B1_ablation_all_disciplines.{ext}"))
print("saved: B1_ablation_all_disciplines.{pdf,png}")

# -*- coding: utf-8 -*-
"""
用真实结果重画 framework 的 B1 / B2 两张子图（matplotlib, 出版级）。
输出到 figures/ 下的新文件, 不覆盖任何已有文件。

B1  Specification ablation —— 五设定下的资助系数(医学) + 95% CI + 膨胀倍数
B2  Covariate balance (Love plot) —— PSM 前后各协变量 |SMD|, 6 学科全画
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.join(HERE, "..", "baselines", "comparison_results")
PSM = os.path.join(HERE, "..", "psm", "psm_results")

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.8,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

INK = "#23354A"
GREY = "#8A93A0"
ACC = "#4E9E7E"      # DRE 基准(强调)
BAR = "#BFD9CC"      # 其他设定
RED = "#D4544E"


def save(fig, name):
    for ext in ("pdf", "png"):
        p = os.path.join(HERE, f"{name}.{ext}")
        fig.savefig(p)
    print("saved:", os.path.join(HERE, name + ".{pdf,png}"))


# ==================== B1 ====================
def build_b1():
    MODELS = [("OLS", "OLS"), ("Negative Binomial", "NB"), ("Pooled Tobit", "PT"),
              ("Static RE Tobit", "SRE"), ("Dynamic RE Tobit (Wooldridge)", "DRE")]
    df = pd.read_csv(os.path.join(CMP, "per_discipline_Medicine.csv")).set_index("var")
    beta, se = [], []
    for full, _ in MODELS:
        beta.append(float(re.sub(r"\*", "", str(df.loc["funded", full]))))
        se.append(float(str(df.loc["funded", full + "_SE"]).strip("()")))
    beta, se = np.array(beta), np.array(se)
    labs = [s for _, s in MODELS]
    ci = 1.96 * se

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    xs = np.arange(len(labs))
    cols = [BAR] * 4 + [ACC]
    bars = ax.bar(xs, beta, width=0.62, color=cols,
                  edgecolor=INK, linewidth=[0.6] * 4 + [1.2], zorder=3)
    ax.errorbar(xs, beta, yerr=ci, fmt="none", ecolor=INK,
                elinewidth=0.9, capsize=2.6, capthick=0.9, zorder=4)

    dre = beta[-1]
    ax.axhline(dre, color=ACC, lw=0.9, ls="--", zorder=2)
    ax.text(0.02, 0.97, "– – –   DRE benchmark", transform=ax.transAxes, color=ACC,
            fontsize=7.2, va="top", ha="left", style="italic")

    # 膨胀倍数标注
    for i in (2, 3):
        f = beta[i] / dre
        ax.annotate(f"×{f:.2f}", xy=(xs[i], beta[i] + ci[i]),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=7.4, color=RED, fontweight="bold")
    for i in (0, 1, 4):
        ax.annotate(f"{beta[i]:.2f}", xy=(xs[i], beta[i] + ci[i]),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=6.8, color=INK)

    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=8)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_ylabel(r"funding coefficient  $\hat{\beta}$", fontsize=8.4)
    ax.set_title("Specification ablation  (Medicine)", fontsize=9.2,
                 fontweight="bold", color=INK, pad=6)
    ax.tick_params(labelsize=7.6, length=2.6)
    ax.set_ylim(0, max(beta + ci) * 1.20)
    ax.grid(axis="y", lw=0.5, color="#E3E6EA", zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    fig.text(0.5, -0.055,
             "static specifications inflate the estimate by 2–3 ×",
             ha="center", fontsize=7.4, color=RED, style="italic")
    save(fig, "B1_specification_ablation")
    plt.close(fig)


# ==================== B2 ====================
def build_b2():
    b = pd.read_csv(os.path.join(PSM, "psm_balance_all.csv"))
    NICE = {"num_authors": "# authors", "num_institutions": "# institutions",
            "num_references": "# references", "num_pages": "# pages",
            "pub_year": "publication year"}
    b = b[b.covariate.isin(NICE)].copy()
    b["pre"] = b.SMD_pre.abs()
    b["post"] = b.SMD_post.abs()
    order = list(NICE)[::-1]
    ypos = {c: i for i, c in enumerate(order)}
    discs = sorted(b.discipline.unique())
    jit = np.linspace(-0.26, 0.26, len(discs))

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    for k, d in enumerate(discs):
        sub = b[b.discipline == d]
        for _, r in sub.iterrows():
            y = ypos[r.covariate] + jit[k]
            ax.plot([r.pre, r.post], [y, y], color="#C9CFD6", lw=0.7, zorder=1)
            ax.plot(r.pre, y, "o", ms=3.0, mfc="white", mec=GREY, mew=0.8, zorder=2)
            ax.plot(r.post, y, "o", ms=3.0, mfc=ACC, mec=INK, mew=0.5, zorder=3)

    ax.axvline(0.10, color=RED, ls="--", lw=0.9, zorder=1)
    ax.text(0.105, len(order) - 0.42, "|SMD| = 0.1", color=RED,
            fontsize=6.8, va="center", style="italic")

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NICE[c] for c in order], fontsize=8)
    ax.set_xlabel("absolute standardised mean difference", fontsize=8.4)
    ax.set_title("Covariate balance before / after matching", fontsize=9.2,
                 fontweight="bold", color=INK, pad=6)
    ax.tick_params(labelsize=7.6, length=2.6)
    ax.set_xlim(-0.01, max(0.13, b.pre.max() * 1.06))
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="x", lw=0.5, color="#E3E6EA", zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)

    handles = [Line2D([], [], marker="o", ls="", ms=3.6, mfc="white",
                      mec=GREY, mew=0.9, label="before matching"),
               Line2D([], [], marker="o", ls="", ms=3.6, mfc=ACC,
                      mec=INK, mew=0.5, label="after matching")]
    ax.legend(handles=handles, fontsize=7, frameon=False,
              loc="lower right", handletextpad=0.4, borderaxespad=0.2)
    n_ok = int((b.post < 0.10).sum())
    fig.text(0.5, -0.055, f"1:1 NN, caliper = 0.05 SD of logit PS   ·   {n_ok}/{len(b)} pairs below 0.1  (max {b.post.max():.3f})",
             ha="center", fontsize=7.0, color=GREY, style="italic")
    save(fig, "B2_covariate_balance")
    plt.close(fig)


if __name__ == "__main__":
    build_b1()
    build_b2()
    print("done")

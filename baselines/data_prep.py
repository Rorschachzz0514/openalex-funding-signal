"""
data_prep.py
-------------
共用的数据准备模块: 学科名匹配 + 面板构造 + 诊断日志.

被 models.py 和 run_comparison.py 调用.
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd


# ============================================================
# 学科名标准化与匹配
# ============================================================
_DISC_ALIASES = {
    "Mathematics":            ["math", "mathematics", "maths"],
    "Physics":                ["physics", "phys"],
    "Computer Science":       ["computerscience", "compsci", "cs", "computersci"],
    "Engineering":            ["engineering", "eng"],
    "Medicine":               ["medicine", "med", "medical"],
    "Chemistry":              ["chemistry", "chem"],
    "Environmental Science":  ["environmentalscience", "envsci",
                               "environmental", "env", "environment"],
}


def _norm_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    return re.sub(r"[\s_\-\.]+", "", s).lower()


def match_discipline(df: pd.DataFrame, target: str,
                     col: str = "discipline") -> Optional[str]:
    actual_values = df[col].dropna().astype(str).unique()
    actual_norm = {_norm_name(v): v for v in actual_values}
    aliases = [_norm_name(target)] + _DISC_ALIASES.get(target, [])
    for a in aliases:
        if a in actual_norm:
            return actual_norm[a]
    for norm_v, raw_v in actual_norm.items():
        for a in aliases:
            if a and (a in norm_v or norm_v in a):
                return raw_v
    return None


# ============================================================
# 显著性星号
# ============================================================
def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""


# ============================================================
# 面板数据准备 (按 pub_year 过滤)
# ============================================================
def prepare_panel(
    df: pd.DataFrame,
    id_col: str = "paper_id",
    time_col: str = "year",
    y_col: str = "citations",
    pub_year_col: str = "pub_year",
    pub_year_min: int = 2017,
    pub_year_max: int = 2021,
    obs_year_max: int = 2024,
    min_years: int = 3,
    verbose: bool = True,
    tag: str = "",
) -> pd.DataFrame:
    """
    数据筛选规则:
      - pub_year ∈ [pub_year_min, pub_year_max]   (整篇 paper 过滤)
      - year ∈ [pub_year, obs_year_max]            (全部观测年份保留)
      - 每篇 paper 至少 min_years 年观测
      - 删除每篇 paper 的第一期 (lag_citations 缺失)
    """
    def _log(step, df_now, prev_rows, prev_papers, why):
        n_rows = len(df_now)
        n_papers = df_now[id_col].nunique() if n_rows else 0
        d_rows = prev_rows - n_rows
        d_papers = prev_papers - n_papers
        if verbose:
            print(f"    [{tag}] {step:<40s}  "
                  f"rows={n_rows:>9,} (Δ -{d_rows:>7,})  "
                  f"papers={n_papers:>7,} (Δ -{d_papers:>6,})  | {why}")
        return n_rows, n_papers

    n0_rows = len(df)
    n0_papers = df[id_col].nunique() if n0_rows else 0
    if verbose:
        print(f"    [{tag}] STEP 0: input                             "
              f"rows={n0_rows:>9,}              papers={n0_papers:>7,}")

    # STEP 1: pub_year filter
    pub_mask = (df[pub_year_col] >= pub_year_min) & (df[pub_year_col] <= pub_year_max)
    df = df[pub_mask].copy()
    pr, pp = _log(f"STEP 1: pub_year in [{pub_year_min},{pub_year_max}]",
                  df, n0_rows, n0_papers,
                  f"drop papers published outside [{pub_year_min},{pub_year_max}]")

    # STEP 2: obs year sanity
    obs_mask = (df[time_col] >= df[pub_year_col]) & (df[time_col] <= obs_year_max)
    df = df[obs_mask].copy()
    pr, pp = _log(f"STEP 2: keep {pub_year_min}<=year<={obs_year_max}",
                  df, pr, pp, "sanity check on obs year")

    # STEP 3: lag & init
    df = df.sort_values([id_col, time_col])
    df["lag_citations"]  = df.groupby(id_col)[y_col].shift(1)
    df["init_citations"] = df.groupby(id_col)[y_col].transform("first")
    pr, pp = _log("STEP 3: add lag/init", df, pr, pp,
                  "(no row dropped, just compute lag and init_citations)")

    # STEP 4: drop NaN-lag rows
    df = df.dropna(subset=["lag_citations"])
    pr, pp = _log("STEP 4: drop NaN lag rows", df, pr, pp,
                  "drop the 1st-period row of each paper")

    # STEP 5: short-panel filter
    counts = df.groupby(id_col).size()
    keep_ids = counts[counts >= (min_years - 1)].index
    df = df[df[id_col].isin(keep_ids)].copy()
    pr, pp = _log(f"STEP 5: papers with >= {min_years-1} usable obs",
                  df, pr, pp, f"drop short panels")

    if verbose:
        print(f"    [{tag}] FINAL: rows={len(df):,}  "
              f"papers={df[id_col].nunique():,}")
    return df


def add_wooldridge_means(df, id_col, time_varying):
    """给时变协变量加 within-individual mean (Wooldridge 装置)."""
    means = df.groupby(id_col)[time_varying].transform("mean")
    means.columns = [f"mean_{c}" for c in time_varying]
    return pd.concat([df, means], axis=1)


# ============================================================
# CSV 加载 + 全局诊断
# ============================================================
def load_data(csv_path: str, pub_year_min: int, pub_year_max: int,
              verbose: bool = True) -> pd.DataFrame:
    usecols = [
        "paper_id", "year", "citations", "funded", "num_fund",
        "pub_year", "paper_age", "paper_age_sq",
        "num_authors", "num_institutions",
        "num_references", "num_pages", "discipline",
    ]
    dtype_map = {
        "paper_id": "int64", "year": "int16",
        "citations": "float64", "funded": "int8",
        "num_fund": "float32", "pub_year": "int16",
        "paper_age": "float32", "paper_age_sq": "float32",
        "num_authors": "float32", "num_institutions": "float32",
        "num_references": "float32", "num_pages": "float32",
        "discipline": "category",
    }
    df = pd.read_csv(csv_path, usecols=usecols, dtype=dtype_map)
    if verbose:
        print(f"[load] shape={df.shape}")
        print(f"[DIAG] global rows={len(df):,}  papers={df['paper_id'].nunique():,}")
        print(f"[DIAG] obs year range: {int(df['year'].min())}–{int(df['year'].max())}")
        print(f"[DIAG] pub year range: {int(df['pub_year'].min())}–{int(df['pub_year'].max())}")
        pubyr_paper = (df.drop_duplicates("paper_id")
                         .groupby("pub_year").size().sort_index())
        print(f"[DIAG] papers by pub_year:")
        for y, n in pubyr_paper.items():
            keep = (pub_year_min <= y <= pub_year_max)
            marker = "" if keep else f"   ← DROPPED (outside [{pub_year_min},{pub_year_max}])"
            print(f"         pub_year {int(y)} : {int(n):>9,} papers{marker}")
    return df

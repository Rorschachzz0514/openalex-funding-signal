"""
run_psm.py
----------
实验 1: PSM + 动态 Tobit 稳健性检验.

流程:
  1. 用 data_prep.prepare_panel 准备好面板 (按 pub_year ∈ [2017,2021])
  2. 折叠到 paper-level (一篇论文一行), 拿到 paper-level 特征
  3. 用 Logit 估计每篇论文 funded=1 的倾向得分 (在每个学科内独立估计)
  4. 1:1 最近邻匹配, caliper=0.05*SD(logit_PS), without replacement
  5. 检查匹配后的协变量平衡 (standardized mean differences, SMD)
  6. 把匹配后的 paper_id 展开回面板, 重跑动态 Tobit
  7. 对比 "全样本 Tobit" vs "PSM 匹配后 Tobit" 的 funded 系数

协变量 (你没有 h-index, 所以用这些 paper-level 可观测特征):
  - num_authors, num_institutions, num_references, num_pages, pub_year
  - 论文里的 "期刊层级" 我用 discipline 代替: 在每个学科内分别做匹配

输出到 out_dir:
  - psm_balance_<Disc>.csv           : 匹配前/后协变量平衡 (SMD)
  - psm_funded_comparison.csv        : 全样本 vs 匹配后 的 funded 系数对比
  - psm_full_table.csv               : 完整对比 (所有变量)
  - psm_matched_papers_<Disc>.csv    : 匹配上的 paper_id 对 (treated, control)
"""

from __future__ import annotations

import os
import re
import time
from typing import Optional

import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from baselines.data_prep import load_data, match_discipline, prepare_panel, stars
from baselines.models import fit_dynamic_re_tobit, ModelResult


# ============================================================
# Stage 1: paper-level 协变量
# ============================================================
def paper_level_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    """
    从面板数据折叠到 paper-level (一行一篇 paper).
    返回 paper-level 协变量 + funded + discipline.
    """
    # 这些是 paper-level 不变量, 取每篇 paper 的第一行就行
    paper_cols = ["paper_id", "funded", "num_fund",
                  "num_authors", "num_institutions",
                  "num_references", "num_pages",
                  "pub_year", "discipline"]
    first_rows = panel_df.drop_duplicates("paper_id")[paper_cols].copy()
    return first_rows


# ============================================================
# Stage 2: Logit 倾向得分
# ============================================================
def _logit_negloglik(beta, X, y):
    z = np.clip(X @ beta, -30, 30)
    logp1 = -np.log1p(np.exp(-z))   # log P(y=1)
    logp0 = -z - np.log1p(np.exp(-z))  # log P(y=0)
    ll = np.where(y == 1, logp1, logp0).sum()
    nll = -ll
    return nll if np.isfinite(nll) else 1e15


def fit_logit_ps(df_paper: pd.DataFrame, covariates: list,
                 verbose: bool = True) -> tuple:
    """
    在 paper-level 估计 Logit 倾向得分.
    返回: ps (np.ndarray), logit_ps (np.ndarray, 即 X@β), beta, se
    """
    X_raw = df_paper[covariates].to_numpy(dtype=np.float64)
    # 标准化协变量 (除了截距) - 提升数值稳定性
    means = X_raw.mean(axis=0)
    stds = X_raw.std(axis=0).clip(min=1e-8)
    X_std = (X_raw - means) / stds
    # 加截距
    X = np.column_stack([np.ones(len(X_std)), X_std])
    y = df_paper["funded"].to_numpy(dtype=np.float64)

    if y.sum() < 5 or (1 - y).sum() < 5:
        raise ValueError(f"too few treated ({int(y.sum())}) or "
                         f"control ({int((1-y).sum())}) papers")

    beta0 = np.zeros(X.shape[1])
    res = minimize(_logit_negloglik, beta0, args=(X, y),
                   method="L-BFGS-B",
                   options={"maxiter": 300, "ftol": 1e-8})
    beta = res.x

    # 倾向得分
    z = np.clip(X @ beta, -30, 30)
    ps = 1.0 / (1.0 + np.exp(-z))

    if verbose:
        # pseudo R^2 (McFadden)
        ll = -res.fun
        ll0 = -_logit_negloglik(np.zeros_like(beta), X, y)
        pseudo_r2 = 1 - ll / ll0
        n_treat = int(y.sum())
        n_ctrl = int((1 - y).sum())
        print(f"      Logit fit: N={len(y):,}  treated={n_treat:,} "
              f"control={n_ctrl:,}  McFadden R²={pseudo_r2:.4f}  "
              f"converged={res.success}")

    return ps, z, beta, res.success


# ============================================================
# Stage 3: 1:1 最近邻匹配 (caliper)
# ============================================================
def nn_match(df_paper: pd.DataFrame, ps: np.ndarray, logit_ps: np.ndarray,
             caliper_sd: float = 0.05,
             verbose: bool = True) -> pd.DataFrame:
    """
    1:1 最近邻匹配 (without replacement), 按 logit(PS) 的距离匹配.
    caliper = caliper_sd * SD(logit_PS).
    返回: pd.DataFrame 列 [treated_id, control_id, ps_treated, ps_control, distance]
    """
    df = df_paper.reset_index(drop=True).copy()
    df["logit_ps"] = logit_ps
    df["ps"] = ps

    treated = df[df["funded"] == 1].copy()
    control = df[df["funded"] == 0].copy()

    if len(treated) == 0 or len(control) == 0:
        return pd.DataFrame()

    caliper = caliper_sd * np.std(logit_ps, ddof=1)
    if verbose:
        print(f"      caliper = {caliper_sd} × SD(logit_PS) = {caliper:.4f}")

    # 把对照按 logit_ps 排序, 用二分查找加速最近邻
    ctrl_sorted = control.sort_values("logit_ps").reset_index(drop=True)
    ctrl_logit_arr = ctrl_sorted["logit_ps"].to_numpy()
    ctrl_used = np.zeros(len(ctrl_sorted), dtype=bool)
    ctrl_ids = ctrl_sorted["paper_id"].to_numpy()

    # 对处理组按 ps 从极端往中间走, 减少匹配竞争
    treated = treated.sort_values("logit_ps", ascending=False).reset_index(drop=True)

    matched_rows = []
    for _, row in treated.iterrows():
        target = row["logit_ps"]
        # 在 ctrl_logit_arr 里找最近的未使用 control
        # 二分查找最接近的索引, 然后向两侧扩展找未使用的
        pos = int(np.searchsorted(ctrl_logit_arr, target))
        best_idx = -1
        best_dist = np.inf
        for offset in range(len(ctrl_sorted)):  # 向两侧扩展
            for cand in (pos - offset, pos + offset):
                if 0 <= cand < len(ctrl_sorted) and not ctrl_used[cand]:
                    d = abs(ctrl_logit_arr[cand] - target)
                    if d < best_dist:
                        best_dist = d
                        best_idx = cand
                    # 一旦扩展距离超过当前最优, 就可以早停
                    break
            # 如果离 target 的距离已经超过 best_dist + caliper, 早停整个循环
            if offset > 0 and pos + offset < len(ctrl_sorted):
                if ctrl_logit_arr[pos + offset] - target > best_dist:
                    if pos - offset < 0 or target - ctrl_logit_arr[pos - offset] > best_dist:
                        break
            if best_idx >= 0 and best_dist == 0:
                break
        if best_idx >= 0 and best_dist <= caliper:
            ctrl_used[best_idx] = True
            matched_rows.append({
                "treated_id": int(row["paper_id"]),
                "control_id": int(ctrl_ids[best_idx]),
                "ps_treated": float(row["ps"]),
                "ps_control": float(ctrl_sorted.iloc[best_idx]["ps"]),
                "logit_distance": float(best_dist),
            })

    matched = pd.DataFrame(matched_rows)
    if verbose:
        n_treat = len(treated)
        n_matched = len(matched)
        print(f"      matched {n_matched:,} / {n_treat:,} treated "
              f"({100*n_matched/max(n_treat,1):.1f}%); "
              f"{int((~ctrl_used).sum()):,} controls unused")
    return matched


# ============================================================
# Stage 4: 协变量平衡检验 (SMD)
# ============================================================
def balance_check(df_paper: pd.DataFrame, matched: pd.DataFrame,
                  covariates: list,
                  df_paper_original: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    匹配前 vs 匹配后, 各协变量的 standardized mean difference (SMD).
    SMD = (mean_T - mean_C) / sqrt((var_T + var_C) / 2)
    经验标准: |SMD| < 0.1 视为良好平衡.

    df_paper:          PSM 时用的 (可能变换过的) paper-level 数据
    df_paper_original: 未变换的原始数据 (可选, 用来在结果里展示原始尺度均值,
                       便于人眼解读 e.g. "原始页数" 而不是 "log 页数")
    SMD 计算永远在 df_paper (匹配尺度) 上.
    """
    def _smd(t_arr, c_arr):
        t_arr = np.asarray(t_arr, dtype=np.float64)
        c_arr = np.asarray(c_arr, dtype=np.float64)
        if len(t_arr) == 0 or len(c_arr) == 0:
            return np.nan
        pooled = np.sqrt((t_arr.var(ddof=1) + c_arr.var(ddof=1)) / 2)
        if pooled < 1e-10:
            return 0.0
        return (t_arr.mean() - c_arr.mean()) / pooled

    rows = []
    t_pre = df_paper[df_paper["funded"] == 1]
    c_pre = df_paper[df_paper["funded"] == 0]
    if len(matched) > 0:
        t_post = df_paper[df_paper["paper_id"].isin(matched["treated_id"])]
        c_post = df_paper[df_paper["paper_id"].isin(matched["control_id"])]
    else:
        t_post = c_post = df_paper.iloc[:0]

    # 原始尺度 (仅展示用)
    if df_paper_original is not None:
        t_pre_o = df_paper_original[df_paper_original["funded"] == 1]
        c_pre_o = df_paper_original[df_paper_original["funded"] == 0]
        if len(matched) > 0:
            t_post_o = df_paper_original[
                df_paper_original["paper_id"].isin(matched["treated_id"])]
            c_post_o = df_paper_original[
                df_paper_original["paper_id"].isin(matched["control_id"])]
        else:
            t_post_o = c_post_o = df_paper_original.iloc[:0]

    for v in covariates:
        row = {
            "covariate": v,
            "mean_T_pre":  t_pre[v].mean(),
            "mean_C_pre":  c_pre[v].mean(),
            "SMD_pre":     _smd(t_pre[v], c_pre[v]),
            "mean_T_post": t_post[v].mean() if len(t_post) else np.nan,
            "mean_C_post": c_post[v].mean() if len(c_post) else np.nan,
            "SMD_post":    _smd(t_post[v], c_post[v]) if len(t_post) else np.nan,
        }
        if df_paper_original is not None and v in df_paper_original.columns:
            row["mean_T_pre_orig"]  = t_pre_o[v].mean()
            row["mean_C_pre_orig"]  = c_pre_o[v].mean()
            row["mean_T_post_orig"] = t_post_o[v].mean() if len(t_post_o) else np.nan
            row["mean_C_post_orig"] = c_post_o[v].mean() if len(c_post_o) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# Stage 5: 主流程, 串起来
# ============================================================
def run_psm_experiment(
    csv_path: str,
    disciplines: Optional[list] = None,
    out_dir: str = "./psm_results",
    pub_year_min: int = 2017,
    pub_year_max: int = 2021,
    obs_year_max: int = 2024,
    min_years: int = 3,
    caliper_sd: float = 0.05,
    n_gh: int = 12,
    transform_overrides: Optional[dict] = None,
):
    """
    transform_overrides 示例:
        {
            "Physics": {"num_pages": "log1p"},   # 对 Physics 的 num_pages 用 log1p 变换
        }
    支持的变换:
        - "log":   log(x), 要求 x > 0
        - "log1p": log(1+x), 安全处理 0
        - "sqrt":  sqrt(x)
        - "winsor_99": 把 >99 分位的值截断到 99 分位 (winsorize)
    """
    if transform_overrides is None:
        transform_overrides = {}
    os.makedirs(out_dir, exist_ok=True)
    t_global = time.time()

    print(f"[load] reading {csv_path} ...")
    df_all = load_data(csv_path, pub_year_min, pub_year_max, verbose=True)

    if disciplines is None:
        disciplines = list(df_all["discipline"].astype(str).unique())

    disc_map = {}
    for tgt in disciplines:
        actual = match_discipline(df_all, tgt)
        disc_map[tgt] = actual
        if actual is None:
            print(f"[warn] '{tgt}' NOT found; skip.")
        elif actual != tgt:
            print(f"[info] '{tgt}' → matched '{actual}'")

    # PSM 协变量 (你没有 h-index, 用这些 paper-level 特征)
    PSM_COVS = ["num_authors", "num_institutions",
                "num_references", "num_pages", "pub_year"]

    def _apply_transform(arr: np.ndarray, kind: str) -> np.ndarray:
        """对单个协变量做变换"""
        arr = arr.astype(np.float64)
        if kind == "log":
            arr = np.where(arr > 0, arr, 1e-6)
            return np.log(arr)
        if kind == "log1p":
            return np.log1p(np.maximum(arr, 0))
        if kind == "sqrt":
            return np.sqrt(np.maximum(arr, 0))
        if kind == "winsor_99":
            q99 = np.quantile(arr, 0.99)
            return np.minimum(arr, q99)
        raise ValueError(f"unknown transform: {kind}")

    all_balance = []
    all_funded_compare = []
    all_full_tables = []

    for tgt, actual in disc_map.items():
        if actual is None:
            continue
        print(f"\n{'='*70}\n  DISCIPLINE: {tgt}\n{'='*70}")
        sub = df_all[df_all["discipline"].astype(str) == actual].copy()
        if len(sub) == 0:
            print("  [skip] no rows"); continue

        # ---- 准备面板 ----
        sub = prepare_panel(sub,
            pub_year_min=pub_year_min, pub_year_max=pub_year_max,
            obs_year_max=obs_year_max, min_years=min_years,
            verbose=False, tag=tgt)
        if sub["paper_id"].nunique() < 100:
            print(f"  [skip] only {sub['paper_id'].nunique()} papers"); continue

        # 清掉 PSM 协变量上的 NaN paper
        sub_paper = paper_level_features(sub).dropna(subset=PSM_COVS + ["funded"])
        good_ids = set(sub_paper["paper_id"])
        sub = sub[sub["paper_id"].isin(good_ids)].copy()

        # ---- 应用学科级协变量变换 (例如 Physics 的 num_pages -> log1p) ----
        sub_paper_orig = sub_paper.copy()   # 保存未变换的原始版本, 用于人眼可读的报告
        tf_map = transform_overrides.get(tgt, {})
        if tf_map:
            print(f"  [transform] applying overrides for {tgt}: {tf_map}")
            for col, kind in tf_map.items():
                if col not in sub_paper.columns:
                    print(f"  [warn] column '{col}' not in data, skipping transform")
                    continue
                orig_range = (sub_paper[col].min(), sub_paper[col].max())
                sub_paper[col] = _apply_transform(sub_paper[col].to_numpy(), kind)
                new_range = (sub_paper[col].min(), sub_paper[col].max())
                print(f"    {col}: {kind}  "
                      f"range {orig_range[0]:.2f}~{orig_range[1]:.2f} "
                      f"→ {new_range[0]:.2f}~{new_range[1]:.2f}")

        n_treat = int(sub_paper["funded"].sum())
        n_ctrl = int((1 - sub_paper["funded"]).sum())
        print(f"  paper-level: total={len(sub_paper):,}  "
              f"treated(funded=1)={n_treat:,}  control(funded=0)={n_ctrl:,}")
        if n_treat < 20 or n_ctrl < 20:
            print(f"  [skip] too few treated or control"); continue

        # ---- 估计 PS ----
        print("  [PSM] estimating propensity scores (Logit) ...")
        try:
            ps, logit_ps, beta_ps, ok = fit_logit_ps(sub_paper, PSM_COVS)
        except Exception as e:
            print(f"  [skip] Logit failed: {e}"); continue

        # ---- 匹配 ----
        print(f"  [PSM] 1:1 NN matching (caliper={caliper_sd}*SD) ...")
        matched = nn_match(sub_paper, ps, logit_ps,
                           caliper_sd=caliper_sd, verbose=True)
        if len(matched) < 50:
            print(f"  [skip] only {len(matched)} matched pairs"); continue

        # 保存匹配信息
        safe = re.sub(r"\W+", "_", tgt)
        matched.to_csv(os.path.join(out_dir, f"psm_matched_papers_{safe}.csv"),
                       index=False)

        # ---- 平衡检验 (传原始版本以便展示真实尺度) ----
        bal = balance_check(sub_paper, matched, PSM_COVS,
                            df_paper_original=sub_paper_orig)
        bal.insert(0, "discipline", tgt)
        bal.to_csv(os.path.join(out_dir, f"psm_balance_{safe}.csv"), index=False)
        print("  [PSM] balance (SMD pre vs post):")
        print(bal[["covariate", "SMD_pre", "SMD_post"]].to_string(index=False))
        all_balance.append(bal)

        # ---- 跑两个 Dynamic Tobit ----
        print("\n  >>> fitting Dynamic Tobit on FULL sample ...")
        try:
            r_full = fit_dynamic_re_tobit(sub, discipline=tgt, n_gh=n_gh)
            r_full.model_name = "Full sample"
            fb, fs, fp = r_full.get_coef("funded")
            print(f"      funded β = {fb:.4f}{stars(fp)}  (SE={fs:.4f}, p={fp:.3g})")
        except Exception as e:
            print(f"      [ERROR] {e}")
            continue

        # 取出匹配上的 paper_id (treated + control 各一份)
        matched_ids = set(matched["treated_id"]) | set(matched["control_id"])
        sub_matched = sub[sub["paper_id"].isin(matched_ids)].copy()
        print(f"  matched panel: rows={len(sub_matched):,}  "
              f"papers={sub_matched['paper_id'].nunique():,}")

        print("  >>> fitting Dynamic Tobit on PSM-MATCHED sample ...")
        try:
            r_match = fit_dynamic_re_tobit(sub_matched, discipline=tgt, n_gh=n_gh)
            r_match.model_name = "PSM matched"
            fb, fs, fp = r_match.get_coef("funded")
            print(f"      funded β = {fb:.4f}{stars(fp)}  (SE={fs:.4f}, p={fp:.3g})")
        except Exception as e:
            print(f"      [ERROR] {e}")
            continue

        # ---- funded 系数对比 ----
        for r, tag in [(r_full, "Full sample"), (r_match, "PSM matched")]:
            b, s, p = r.get_coef("funded")
            all_funded_compare.append({
                "discipline": tgt,
                "sample":     tag,
                "N_obs":      r.n_obs,
                "Papers":     r.n_groups,
                "funded_coef": f"{b:.4f}{stars(p)}",
                "funded_SE":   f"({s:.4f})",
                "funded_p":    f"{p:.3g}",
                "loglik":      round(r.loglik, 2),
                "AIC":         round(r.aic, 2),
            })

        # ---- 完整变量对比 ----
        # 把两个 result 拼成一个 long 表
        all_full_tables.append(_build_compare_table(r_full, r_match, tgt))

        # ---- 补丁(2026-08-20): 每学科完成即落盘, 防中断丢失全部拟合 ----
        import re as _re
        _safe = _re.sub(r"\W+", "_", tgt)
        pd.DataFrame(all_funded_compare[-2:]).to_csv(
            os.path.join(out_dir, f"psm_partial_funded_{_safe}.csv"), index=False)
        all_full_tables[-1].to_csv(
            os.path.join(out_dir, f"psm_partial_full_{_safe}.csv"), index=False)
        print(f"  [checkpoint] {tgt} results saved incrementally")

    # ---- 写出汇总 ----
    if all_funded_compare:
        cmp_df = pd.DataFrame(all_funded_compare)
        cmp_path = os.path.join(out_dir, "psm_funded_comparison.csv")
        cmp_df.to_csv(cmp_path, index=False)
        print(f"\n{'='*70}\n[done] funded comparison → {cmp_path}\n{'='*70}")
        with pd.option_context("display.max_columns", None,
                               "display.width", 200):
            print(cmp_df.to_string(index=False))

        # 还做一个 pivot 版本 (discipline × sample 比 funded 系数)
        pivot = cmp_df.pivot(index="discipline", columns="sample",
                             values="funded_coef")
        pivot.to_csv(os.path.join(out_dir, "psm_funded_pivot.csv"))
        print(f"\n--- pivot (funded β) ---")
        print(pivot.to_string())

    if all_balance:
        bal_all = pd.concat(all_balance, ignore_index=True)
        bal_all.to_csv(os.path.join(out_dir, "psm_balance_all.csv"), index=False)

    if all_full_tables:
        full_all = pd.concat(all_full_tables, ignore_index=True)
        full_path = os.path.join(out_dir, "psm_full_table.csv")
        full_all.to_csv(full_path, index=False)
        print(f"\n[done] full table → {full_path}")

    print(f"\n[ALL DONE] total elapsed: {time.time()-t_global:.1f}s")


def _build_compare_table(r_full: ModelResult, r_match: ModelResult,
                         discipline: str) -> pd.DataFrame:
    """两个 result 横排对比, 加显著性星."""
    var_set = []
    for r in (r_full, r_match):
        for v in r.var_names:
            if v.startswith("yr_"):
                continue
            if v not in var_set:
                var_set.append(v)

    rows = []
    for v in var_set:
        b1, s1, p1 = r_full.get_coef(v)
        b2, s2, p2 = r_match.get_coef(v)
        rows.append({
            "discipline": discipline,
            "var": v,
            "Full_coef":  f"{b1:.4f}{stars(p1)}" if np.isfinite(b1) else "",
            "Full_SE":    f"({s1:.4f})" if np.isfinite(s1) else "",
            "Match_coef": f"{b2:.4f}{stars(p2)}" if np.isfinite(b2) else "",
            "Match_SE":   f"({s2:.4f})" if np.isfinite(s2) else "",
        })
    # model-level stats
    for stat, v1, v2 in [
        ("sigma_u",        r_full.sigma_u,  r_match.sigma_u),
        ("sigma_e",        r_full.sigma_e,  r_match.sigma_e),
        ("rho",            r_full.rho,      r_match.rho),
        ("Log Likelihood", r_full.loglik,   r_match.loglik),
        ("AIC",            r_full.aic,      r_match.aic),
        ("BIC",            r_full.bic,      r_match.bic),
        ("Observations",   r_full.n_obs,    r_match.n_obs),
        ("Papers",         r_full.n_groups, r_match.n_groups),
    ]:
        rows.append({
            "discipline": discipline,
            "var": stat,
            "Full_coef":  (f"{v1:,.2f}" if isinstance(v1, float)
                           and np.isfinite(v1) else str(v1)),
            "Full_SE": "",
            "Match_coef": (f"{v2:,.2f}" if isinstance(v2, float)
                            and np.isfinite(v2) else str(v2)),
            "Match_SE": "",
        })
    return pd.DataFrame(rows)


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    csv_path = "../data/tobit2_total_cut2017_2021_cita_true.csv"

    DISCIPLINES = [
        "Mathematics", "Physics", "Computer Science",
        "Medicine", "Chemistry", "Environmental Science",
    ]

    run_psm_experiment(
        csv_path=csv_path,
        disciplines=DISCIPLINES,
        out_dir="./psm_results",
        pub_year_min=2017,
        pub_year_max=2021,
        obs_year_max=2024,
        min_years=3,
        caliper_sd=0.05,    # 论文里的 caliper = 0.05
        n_gh=12,
        # ---- 学科级协变量变换 ----
        # 用法: 字典的 key 是学科名, value 是 {列名: 变换类型}
        # 变换类型支持: "log", "log1p", "sqrt", "winsor_99"
        # Physics 的 num_pages 分布极度右偏 (letters 几页 vs reviews 几十页),
        # 导致首次 PSM 匹配后 SMD = 0.85 严重失衡, 用 log1p 压缩极端值.
        transform_overrides={
            "Physics": {"num_pages": "log1p"},
        },
    )

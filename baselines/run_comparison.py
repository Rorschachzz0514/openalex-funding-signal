"""
run_comparison.py
-----------------
主入口: 对每个学科, 跑 5 个模型 (OLS / NB / Pooled Tobit / Static RE Tobit /
Dynamic RE Tobit), 输出一张大宽表对比, 焦点在 funded 系数.

输出文件 (in out_dir):
  - per_discipline_<Disc>.csv     : 单学科 × 5 模型, 各变量的 coef/se/p
  - comparison_funded.csv          : 横向对比表 (各学科 × 各模型) 的 funded 系数
  - comparison_full_table.csv      : 全部变量 × 全部模型/学科的大宽表
  - model_fit_summary.csv          : 各模型 × 各学科 的 N / loglik / AIC / BIC
  - data_loss_diagnostic.csv       : 每学科逐步丢失统计
"""

from __future__ import annotations

import os
import re
import time
from typing import Optional

import numpy as np
import pandas as pd

from data_prep import (
    load_data, match_discipline, prepare_panel, stars,
)
from models import (
    ModelResult,
    fit_ols, fit_nb, fit_pooled_tobit,
    fit_static_re_tobit, fit_dynamic_re_tobit,
)


# ============================================================
# 把模型列表配置成 (name, fit_fn) 对
# ============================================================
MODEL_REGISTRY = [
    ("OLS",                        fit_ols),
    ("NegBin",                     fit_nb),
    ("PooledTobit",                fit_pooled_tobit),
    ("StaticRETobit",              fit_static_re_tobit),
    ("DynamicRETobit_Wooldridge",  fit_dynamic_re_tobit),
]


# ============================================================
# 主程序
# ============================================================
def run_comparison(
    csv_path: str,
    disciplines: Optional[list] = None,
    out_dir: str = "./comparison_results",
    pub_year_min: int = 2017,
    pub_year_max: int = 2021,
    obs_year_max: int = 2024,
    min_years: int = 3,
    n_gh: int = 12,
    models_to_run: Optional[list] = None,   # None=全部, 或传 ["OLS","DynamicRETobit_Wooldridge"]
    show_year_dummies: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    t_global = time.time()

    # ---- 加载 + 全局诊断 ----
    print(f"[load] reading {csv_path} ...")
    df_all = load_data(csv_path, pub_year_min, pub_year_max, verbose=True)

    actual_discs = (df_all["discipline"].astype(str)
                    .value_counts().to_dict())
    print(f"\n[load] disciplines in data ({len(actual_discs)}):")
    for d, n in actual_discs.items():
        print(f"        '{d}'  →  {n:,} rows")

    if disciplines is None:
        disciplines = list(actual_discs.keys())

    disc_map = {}
    for tgt in disciplines:
        actual = match_discipline(df_all, tgt)
        disc_map[tgt] = actual
        if actual is None:
            print(f"[warn] '{tgt}' NOT found in data; skip.")
        elif actual != tgt:
            print(f"[info] '{tgt}' → matched '{actual}'")

    # ---- 决定要跑哪些模型 ----
    if models_to_run is None:
        run_models = MODEL_REGISTRY
    else:
        run_models = [(n, fn) for n, fn in MODEL_REGISTRY if n in models_to_run]

    # ---- 容器 ----
    all_results: list[ModelResult] = []
    diagnostic_rows = []

    # ---- 主循环 ----
    for tgt, actual in disc_map.items():
        if actual is None:
            continue
        print(f"\n{'='*70}")
        print(f"  DISCIPLINE: {tgt} (data label: '{actual}')")
        print(f"{'='*70}")
        sub = df_all[df_all["discipline"].astype(str) == actual].copy()
        n_raw_rows = len(sub)
        n_raw_papers = sub["paper_id"].nunique() if n_raw_rows else 0
        print(f"  [DIAG] raw subset: rows={n_raw_rows:,}  papers={n_raw_papers:,}")
        if n_raw_rows == 0:
            print(f"  [skip] no rows"); continue

        sub = prepare_panel(
            sub, pub_year_min=pub_year_min, pub_year_max=pub_year_max,
            obs_year_max=obs_year_max, min_years=min_years,
            verbose=True, tag=tgt,
        )
        n_papers = sub["paper_id"].nunique() if len(sub) else 0
        if n_papers < 50:
            print(f"  [skip] only {n_papers} papers"); continue

        # 清掉残余 NaN (基础协变量)
        base_x = ["funded", "paper_age", "paper_age_sq",
                  "num_authors", "num_institutions",
                  "num_references", "num_pages", "num_fund",
                  "lag_citations", "init_citations"]
        before = len(sub)
        sub = sub.dropna(subset=base_x + ["citations"])
        if len(sub) < before:
            print(f"  [DIAG] dropped {before - len(sub):,} rows with NaN in X/y")

        diagnostic_rows.append({
            "discipline": tgt,
            "raw_rows": n_raw_rows,
            "raw_papers": n_raw_papers,
            "after_prep_rows": len(sub),
            "after_prep_papers": sub["paper_id"].nunique(),
            "row_loss_pct": 100 * (1 - len(sub) / n_raw_rows),
        })

        # ---- 跑所有模型 ----
        for model_name, fit_fn in run_models:
            print(f"\n  >>> fitting {model_name} ...")
            try:
                if model_name in ("StaticRETobit", "DynamicRETobit_Wooldridge"):
                    r = fit_fn(sub, discipline=tgt, n_gh=n_gh)
                else:
                    r = fit_fn(sub, discipline=tgt)
                print(f"      done in {r.elapsed:.1f}s  "
                      f"loglik={r.loglik:,.1f}  AIC={r.aic:,.1f}  "
                      f"converged={r.converged}")
                # 关键: funded 系数
                fb, fs, fp = r.get_coef("funded")
                print(f"      funded β = {fb:.4f}{stars(fp)}  "
                      f"(SE={fs:.4f}, p={fp:.3g})")
                all_results.append(r)
            except Exception as e:
                print(f"      [ERROR] {model_name} failed: {e}")

        # ---- 单学科 long-format 输出 ----
        single_df = _format_single_discipline(
            all_results, tgt, show_year_dummies=show_year_dummies)
        safe = re.sub(r"\W+", "_", tgt)
        single_df.to_csv(
            os.path.join(out_dir, f"per_discipline_{safe}.csv"), index=False)

    # ---- 全局汇总 ----
    if all_results:
        # 1. funded 横向对比
        funded_wide = _build_funded_comparison(all_results)
        funded_path = os.path.join(out_dir, "comparison_funded.csv")
        funded_wide.to_csv(funded_path, index=False)
        print(f"\n[done] funded comparison → {funded_path}")
        print(funded_wide.to_string(index=False))

        # 2. 全变量大宽表
        full_wide = _build_full_comparison(all_results,
                                           show_year_dummies=show_year_dummies)
        full_path = os.path.join(out_dir, "comparison_full_table.csv")
        full_wide.to_csv(full_path, index=False)
        print(f"\n[done] full comparison → {full_path}")

        # 3. 模型拟合指标
        fit_df = _build_fit_summary(all_results)
        fit_path = os.path.join(out_dir, "model_fit_summary.csv")
        fit_df.to_csv(fit_path, index=False)
        print(f"\n[done] fit summary → {fit_path}")
        print(fit_df.to_string(index=False))

    # ---- 诊断 ----
    if diagnostic_rows:
        diag_df = pd.DataFrame(diagnostic_rows)
        diag_path = os.path.join(out_dir, "data_loss_diagnostic.csv")
        diag_df.to_csv(diag_path, index=False)
        print(f"\n[done] data loss diagnostic → {diag_path}")
        with pd.option_context("display.max_columns", None,
                               "display.width", 200,
                               "display.float_format", "{:.2f}".format):
            print(diag_df.to_string(index=False))

    print(f"\n[ALL DONE] total elapsed: {time.time() - t_global:.1f}s")
    return all_results


# ============================================================
# 输出格式化
# ============================================================
def _format_coef_se(b, s, p):
    if not np.isfinite(b):
        return "", ""
    coef_str = f"{b:.4f}{stars(p)}"
    se_str = f"({s:.4f})" if np.isfinite(s) else ""
    return coef_str, se_str


def _format_single_discipline(results: list, discipline: str,
                              show_year_dummies: bool = False) -> pd.DataFrame:
    """单学科 × 多模型 的 long 表."""
    sub = [r for r in results if r.discipline == discipline]
    if not sub:
        return pd.DataFrame()
    # 收集所有变量名
    all_vars = []
    for r in sub:
        for v in r.var_names:
            if (not show_year_dummies) and v.startswith("yr_"):
                continue
            if v not in all_vars:
                all_vars.append(v)
    rows = []
    for v in all_vars:
        row = {"var": v}
        for r in sub:
            b, s, p = r.get_coef(v)
            cs, ss = _format_coef_se(b, s, p)
            row[r.model_name] = cs
            row[f"{r.model_name}_SE"] = ss
        rows.append(row)
    # 附加 model-level 统计
    for stat in ["sigma_u", "sigma_e", "rho", "alpha_nb",
                 "Wald chi2", "LR sigma_u=0",
                 "Log Likelihood", "AIC", "BIC",
                 "Observations", "Papers"]:
        row = {"var": stat}
        for r in sub:
            val = ""
            if stat == "sigma_u" and np.isfinite(r.sigma_u):
                val = f"{r.sigma_u:.4f}{stars(r.lr_p)}"
            elif stat == "sigma_e" and np.isfinite(r.sigma_e):
                val = f"{r.sigma_e:.4f}"
            elif stat == "rho" and np.isfinite(r.rho):
                val = f"{r.rho:.4f}"
            elif stat == "alpha_nb" and np.isfinite(r.alpha_nb):
                val = f"{r.alpha_nb:.4f}"
            elif stat == "Wald chi2" and np.isfinite(r.wald_chi2):
                val = f"{r.wald_chi2:.2f}{stars(r.wald_p)} (df={r.wald_df})"
            elif stat == "LR sigma_u=0" and np.isfinite(r.lr_stat):
                val = f"{r.lr_stat:.2f}{stars(r.lr_p)}"
            elif stat == "Log Likelihood":
                val = f"{r.loglik:,.2f}"
            elif stat == "AIC":
                val = f"{r.aic:,.2f}"
            elif stat == "BIC":
                val = f"{r.bic:,.2f}"
            elif stat == "Observations":
                val = f"{r.n_obs:,}"
            elif stat == "Papers":
                val = f"{r.n_groups:,}"
            row[r.model_name] = val
            row[f"{r.model_name}_SE"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def _build_funded_comparison(results: list) -> pd.DataFrame:
    """
    横向对比表: rows = (discipline, model), cols = funded_coef / se / p / N
    再 pivot 成 discipline × model.
    """
    recs = []
    for r in results:
        b, s, p = r.get_coef("funded")
        recs.append({
            "discipline": r.discipline,
            "model": r.model_name,
            "funded_coef": f"{b:.4f}{stars(p)}" if np.isfinite(b) else "",
            "funded_SE": f"({s:.4f})" if np.isfinite(s) else "",
            "funded_p": p,
            "N_obs": r.n_obs,
            "Papers": r.n_groups,
        })
    long_df = pd.DataFrame(recs)
    # pivot: var = "funded β", columns = discipline, model 拆成两列
    wide = long_df.pivot(index="model", columns="discipline",
                         values="funded_coef").reset_index()
    return wide


def _build_full_comparison(results: list,
                           show_year_dummies: bool = False) -> pd.DataFrame:
    """
    最大的对比表: 每行是一个变量, 列是 "discipline | model".
    """
    # 所有变量 (跨所有结果) 的并集
    all_vars = []
    for r in results:
        for v in r.var_names:
            if (not show_year_dummies) and v.startswith("yr_"):
                continue
            if v not in all_vars:
                all_vars.append(v)
    # 加上 model-level 统计行
    extra_stats = ["sigma_u", "sigma_e", "rho", "alpha_nb",
                   "Wald chi2", "LR sigma_u=0",
                   "Log Likelihood", "AIC", "BIC",
                   "Observations", "Papers"]
    all_vars = all_vars + extra_stats

    # build columns dynamically
    cols = ["var"]
    col_keys = []  # (discipline, model)
    for r in results:
        key = (r.discipline, r.model_name)
        col_keys.append(key)
        cols.append(f"{r.discipline} | {r.model_name}")

    out_rows = []
    for v in all_vars:
        row = {"var": v}
        for r in results:
            col = f"{r.discipline} | {r.model_name}"
            row[col] = _value_for_row(r, v)
        out_rows.append(row)
    return pd.DataFrame(out_rows, columns=cols)


def _value_for_row(r: ModelResult, v: str) -> str:
    """根据变量名/统计名返回格式化好的字符串."""
    if v in r.var_names:
        b, s, p = r.get_coef(v)
        if not np.isfinite(b):
            return ""
        return f"{b:.4f}{stars(p)} ({s:.4f})"
    if v == "sigma_u" and np.isfinite(r.sigma_u):
        return f"{r.sigma_u:.4f}{stars(r.lr_p)}"
    if v == "sigma_e" and np.isfinite(r.sigma_e):
        return f"{r.sigma_e:.4f}"
    if v == "rho" and np.isfinite(r.rho):
        return f"{r.rho:.4f}"
    if v == "alpha_nb" and np.isfinite(r.alpha_nb):
        return f"{r.alpha_nb:.4f}"
    if v == "Wald chi2" and np.isfinite(r.wald_chi2):
        return f"{r.wald_chi2:.2f}{stars(r.wald_p)} (df={r.wald_df})"
    if v == "LR sigma_u=0" and np.isfinite(r.lr_stat):
        return f"{r.lr_stat:.2f}{stars(r.lr_p)}"
    if v == "Log Likelihood": return f"{r.loglik:,.2f}"
    if v == "AIC":            return f"{r.aic:,.2f}"
    if v == "BIC":            return f"{r.bic:,.2f}"
    if v == "Observations":   return f"{r.n_obs:,}"
    if v == "Papers":         return f"{r.n_groups:,}"
    return ""


def _build_fit_summary(results: list) -> pd.DataFrame:
    """模型拟合指标汇总表."""
    recs = []
    for r in results:
        recs.append({
            "discipline": r.discipline,
            "model":      r.model_name,
            "N_obs":      r.n_obs,
            "Papers":     r.n_groups,
            "LogLik":     round(r.loglik, 2),
            "AIC":        round(r.aic, 2),
            "BIC":        round(r.bic, 2),
            "elapsed(s)": round(r.elapsed, 1),
            "converged":  r.converged,
        })
    return pd.DataFrame(recs)


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    csv_path = "../data/tobit2_total_cut2017_2021_cita_true.csv"

    # 续跑(2026-08-20): Math/Physics/CS 的修正SE已落盘(per_discipline_*.csv 08-19),
    # 只跑剩余三学科; 跑完后 model_fit_summary 由收尾脚本从 per_discipline 合并。
    DISCIPLINES = [
        "Medicine", "Chemistry", "Environmental Science",
    ]

    run_comparison(
        csv_path=csv_path,
        disciplines=DISCIPLINES,
        out_dir="./comparison_results",
        pub_year_min=2017,
        pub_year_max=2021,
        obs_year_max=2024,
        min_years=3,
        n_gh=12,
        # 想只跑某几个模型可以指定, 例如:
        # models_to_run=["OLS", "DynamicRETobit_Wooldridge"],
        models_to_run=None,  # 默认跑全部 5 个
        show_year_dummies=False,
    )

# -*- coding: utf-8 -*-
"""
Experiment B robustness: 80/20 random resampling x 5 seeds.

Design 1 (主, 时间外推保持): test 集固定为观测年 2022-2024;
    训练集 = 2017-2021 窗口内按 **论文** 随机抽 80%, 重复 5 个种子.
    检验: 训练集扰动下 ΔRMSE 是否稳定.

Design 2 (字面 80/20): 按 **论文** 随机 80/20 切分全部数据(无时间结构),
    重复 5 个种子. 同一论文的所有年份只进一个集合, 避免同论文泄漏.
    注意: 该设计允许"未来信息"进入训练(不同论文), 仅作稳健性参考,
    论文正文仍以时间外推为准.

输出: results/experiment3_forecast_robustness.{csv,xlsx}
每行: design, discipline, model, seed, RMSE_base, RMSE_fund, dRMSE_pct, dMAE_pct
汇总 sheet: 每 design×discipline×model 的 mean±std.
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "tobit2_total_cut2017_2021_cita_true.csv")
OUT_DIR = os.path.join(HERE, "..", "results")

BASE_FEATS = [
    "lag_citations", "init_citations", "paper_age", "paper_age_sq",
    "num_authors", "num_institutions", "num_references", "num_pages", "pub_year",
]
FUND_FEATS = BASE_FEATS + ["funded", "num_fund"]
DISCIPLINES = [
    "Mathematics", "Physics", "Computer science",
    "Medicine", "Chemistry", "Environmental science",
]
SEEDS = [0, 1, 2, 3, 4]


def prepare(df):
    df = df.sort_values(["paper_id", "year"]).copy()
    df["lag_citations"] = df.groupby("paper_id")["citations"].shift(1)
    df["init_citations"] = df.groupby("paper_id")["citations"].transform("first")
    return df.dropna(subset=["lag_citations"])


def fit_eval(train, test, feats, kind):
    m = HistGradientBoostingRegressor(random_state=42) if kind == "GBM" else LinearRegression()
    m.fit(train[feats].to_numpy(np.float64), train["citations"].to_numpy(np.float64))
    pred = np.clip(m.predict(test[feats].to_numpy(np.float64)), 0, None)
    y = test["citations"].to_numpy(np.float64)
    return np.sqrt(((y - pred) ** 2).mean()), np.abs(y - pred).mean()


def main():
    t0 = time.time()
    df = pd.read_csv(DATA)
    df = prepare(df[df["discipline"].isin(DISCIPLINES)].copy())
    rows = []

    for disc in DISCIPLINES:
        sub = df[df["discipline"] == disc]
        papers = sub["paper_id"].unique()
        tr_window = sub[sub["year"] <= 2021]
        te_window = sub[(sub["year"] >= 2022) & (sub["year"] <= 2024)]
        tr_papers = tr_window["paper_id"].unique()

        for seed in SEEDS:
            rng = np.random.RandomState(seed)

            # ---- Design 1: 固定未来测试集, 训练论文抽 80% ----
            keep = rng.choice(tr_papers, size=int(0.8 * len(tr_papers)), replace=False)
            tr1 = tr_window[tr_window["paper_id"].isin(set(keep))]
            for kind in ("GBM", "OLS"):
                ra, ma = fit_eval(tr1, te_window, BASE_FEATS, kind)
                rb, mb = fit_eval(tr1, te_window, FUND_FEATS, kind)
                rows.append(dict(design="D1_temporal_subsample", discipline=disc,
                                 model=kind, seed=seed,
                                 n_train=len(tr1), n_test=len(te_window),
                                 RMSE_base=ra, RMSE_fund=rb,
                                 dRMSE_pct=(ra - rb) / ra * 100,
                                 MAE_base=ma, MAE_fund=mb,
                                 dMAE_pct=(ma - mb) / ma * 100))

            # ---- Design 2: 论文级随机 80/20 (无时间结构) ----
            perm = rng.permutation(papers)
            cut = int(0.8 * len(perm))
            tr_ids, te_ids = set(perm[:cut]), set(perm[cut:])
            tr2 = sub[sub["paper_id"].isin(tr_ids)]
            te2 = sub[sub["paper_id"].isin(te_ids)]
            for kind in ("GBM", "OLS"):
                ra, ma = fit_eval(tr2, te2, BASE_FEATS, kind)
                rb, mb = fit_eval(tr2, te2, FUND_FEATS, kind)
                rows.append(dict(design="D2_random_8020", discipline=disc,
                                 model=kind, seed=seed,
                                 n_train=len(tr2), n_test=len(te2),
                                 RMSE_base=ra, RMSE_fund=rb,
                                 dRMSE_pct=(ra - rb) / ra * 100,
                                 MAE_base=ma, MAE_fund=mb,
                                 dMAE_pct=(ma - mb) / ma * 100))
        print(f"[{disc}] done  [{time.time()-t0:.0f}s]")

    res = pd.DataFrame(rows)
    agg = (res.groupby(["design", "discipline", "model"])
              .agg(dRMSE_mean=("dRMSE_pct", "mean"), dRMSE_std=("dRMSE_pct", "std"),
                   dMAE_mean=("dMAE_pct", "mean"), dMAE_std=("dMAE_pct", "std"))
              .round(4).reset_index())

    res.to_csv(os.path.join(OUT_DIR, "experiment3_forecast_robustness.csv"), index=False)
    with pd.ExcelWriter(os.path.join(OUT_DIR, "experiment3_forecast_robustness.xlsx"),
                        engine="openpyxl") as w:
        agg.to_excel(w, sheet_name="summary_mean_std", index=False)
        res.to_excel(w, sheet_name="all_runs", index=False)
    print(agg.to_string(index=False))
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

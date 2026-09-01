# -*- coding: utf-8 -*-
"""
Experiment B: Out-of-time forecasting test of the funding feature.
论文实验B: 时间外推预测实验 —— 检验 funding 特征是否只在因果信号真实的学科提升引用预测。

Design
------
Train : observation years 2017-2021
Test  : observation years 2022-2024  (one-step-ahead: lag uses observed t-1 citations)
Per discipline (6, Engineering excluded, N=149):
    Model A (base) : lag_citations, init_citations, paper_age, paper_age_sq,
                     num_authors, num_institutions, num_references, num_pages, pub_year
    Model B (fund) : base + funded + num_fund
Predictors: OLS (LinearRegression) and HistGradientBoostingRegressor (GBM).
Metrics   : RMSE / MAE on the test window; improvement = (base - fund) / base * 100.
Inference : per-paper mean error differential, one-sample t-test across papers
            (clusters by paper, robust to within-paper dependence).

Outputs
-------
results/experiment3_forecast.xlsx   (sheets: summary, GBM, OLS)
results/experiment3_forecast.csv    (flat summary)
"""

import os
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "tobit2_total_cut2017_2021_cita_true.csv")
OUT_DIR = os.path.join(HERE, "..", "results")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_MAX_YEAR = 2021
TEST_YEARS = (2022, 2024)

BASE_FEATS = [
    "lag_citations", "init_citations", "paper_age", "paper_age_sq",
    "num_authors", "num_institutions", "num_references", "num_pages", "pub_year",
]
FUND_FEATS = BASE_FEATS + ["funded", "num_fund"]

DISCIPLINES = [
    "Mathematics", "Physics", "Computer science",
    "Medicine", "Chemistry", "Environmental science",
]


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def prepare(df):
    """lag/init 构造与 validation/dre_tobit_standalone.py 的 STEP 3/4 一致."""
    df = df.sort_values(["paper_id", "year"]).copy()
    df["lag_citations"] = df.groupby("paper_id")["citations"].shift(1)
    df["init_citations"] = df.groupby("paper_id")["citations"].transform("first")
    df = df.dropna(subset=["lag_citations"])
    return df


def paper_level_ttest(err_a, err_b, paper_ids):
    """按论文聚类的误差差异检验: d_i = mean_i(err_a) - mean_i(err_b), t-test d_i=0."""
    d = pd.DataFrame({"a": err_a, "b": err_b, "pid": paper_ids})
    per_paper = d.groupby("pid").mean()
    diff = per_paper["a"] - per_paper["b"]
    if diff.std(ddof=1) == 0 or len(diff) < 3:
        return np.nan, np.nan
    t, p = stats.ttest_1samp(diff, 0.0)
    return t, p


def run_one(train, test, feats, model_kind):
    Xtr, ytr = train[feats].to_numpy(np.float64), train["citations"].to_numpy(np.float64)
    Xte, yte = test[feats].to_numpy(np.float64), test["citations"].to_numpy(np.float64)
    if model_kind == "GBM":
        m = HistGradientBoostingRegressor(random_state=42)
    else:
        m = LinearRegression()
    m.fit(Xtr, ytr)
    pred = np.clip(m.predict(Xte), 0, None)  # 引用数非负
    se = (yte - pred) ** 2
    ae = np.abs(yte - pred)
    return pred, se, ae


def main():
    t0 = time.time()
    print("loading", DATA)
    df = pd.read_csv(DATA)
    df = df[df["discipline"].isin(DISCIPLINES)].copy()
    df = prepare(df)

    train_all = df[df["year"] <= TRAIN_MAX_YEAR]
    test_all = df[(df["year"] >= TEST_YEARS[0]) & (df["year"] <= TEST_YEARS[1])]
    print(f"train rows={len(train_all):,}  test rows={len(test_all):,}  "
          f"papers(test)={test_all.paper_id.nunique():,}")

    rows = []
    for disc in DISCIPLINES:
        tr = train_all[train_all["discipline"] == disc]
        te = test_all[test_all["discipline"] == disc]
        if len(tr) < 500 or len(te) < 200:
            print(f"[skip] {disc}: too few rows")
            continue
        for kind in ("GBM", "OLS"):
            _, se_a, ae_a = run_one(tr, te, BASE_FEATS, kind)
            _, se_b, ae_b = run_one(tr, te, FUND_FEATS, kind)
            rmse_a, rmse_b = np.sqrt(se_a.mean()), np.sqrt(se_b.mean())
            mae_a, mae_b = ae_a.mean(), ae_b.mean()
            d_rmse = (rmse_a - rmse_b) / rmse_a * 100
            d_mae = (mae_a - mae_b) / mae_a * 100
            _, p_se = paper_level_ttest(se_a, se_b, te["paper_id"].to_numpy())
            _, p_ae = paper_level_ttest(ae_a, ae_b, te["paper_id"].to_numpy())
            rows.append({
                "discipline": disc, "model": kind,
                "n_train": len(tr), "n_test": len(te),
                "papers_test": te.paper_id.nunique(),
                "funded_share_test": te["funded"].mean(),
                "RMSE_base": rmse_a, "RMSE_fund": rmse_b,
                "dRMSE_pct": d_rmse, "p_RMSE": p_se, "sig_RMSE": stars(p_se),
                "MAE_base": mae_a, "MAE_fund": mae_b,
                "dMAE_pct": d_mae, "p_MAE": p_ae, "sig_MAE": stars(p_ae),
            })
            print(f"[{disc:>22s}] {kind}: RMSE {rmse_a:.4f} -> {rmse_b:.4f} "
                  f"({d_rmse:+.2f}%{stars(p_se)})  MAE {mae_a:.4f} -> {mae_b:.4f} "
                  f"({d_mae:+.2f}%{stars(p_ae)})   [{time.time()-t0:.0f}s]")

    res = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "experiment3_forecast.csv")
    res.to_csv(csv_path, index=False)

    xlsx_path = os.path.join(OUT_DIR, "experiment3_forecast.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as w:
        res.to_excel(w, sheet_name="summary", index=False)
        for kind in ("GBM", "OLS"):
            sub = res[res["model"] == kind].drop(columns=["model"])
            sub.to_excel(w, sheet_name=kind, index=False)
    print("saved:", csv_path)
    print("saved:", xlsx_path)
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

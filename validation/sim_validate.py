# -*- coding: utf-8 -*-
"""
模型代码正确性验证 (2026-08-18)
A. 参数恢复模拟: 用已知参数生成动态删失面板 -> fit_dynamic_re_tobit 估计 -> 对比真值
B. SE 诊断: 对角 Hessian SE vs 满阵 Hessian SE (funded 系数)

依赖: PYTHONPATH 指向 Funding 根目录 (import baselines.models)
"""
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from baselines.models import fit_dynamic_re_tobit
from scipy.optimize import approx_fprime

# ---------------- 真实参数 ----------------
TRUE = dict(alpha=0.6, b_funded=0.5, b_auth=0.05, b_inst=0.02,
            b_ref=0.01, b_pages=0.0, b_nfund=0.0,
            b_age=-0.3, b_age2=0.02, sigma_u=1.5, sigma_e=2.0, const=1.0)
N_PAPERS, T_YEARS = 2000, 5   # 5 个观测年 -> 4 期可用
SEEDS = list(range(1, 11))


def simulate(seed, funded_in_y0=True):
    rng = np.random.RandomState(seed)
    P = TRUE
    rows = []
    for i in range(N_PAPERS):
        mu = rng.normal(0, P["sigma_u"])
        funded = rng.binomial(1, 0.5)
        nauth = rng.poisson(4) + 1
        ninst = rng.poisson(2) + 1
        nref = rng.poisson(30)
        npages = rng.poisson(10) + 1
        nfund = funded * (rng.poisson(1) + 1)
        pub_year = rng.choice(range(2017, 2022))
        y_prev = 0.0
        for t in range(T_YEARS):
            f_eff = P["b_funded"] * funded if (funded_in_y0 or t > 0) else 0.0
            year = pub_year + t
            if year > 2024:
                break
            age = t
            xb = (P["const"] + f_eff + P["b_auth"] * nauth
                  + P["b_inst"] * ninst + P["b_ref"] * nref + P["b_pages"] * npages
                  + P["b_nfund"] * nfund + P["b_age"] * age + P["b_age2"] * age * age)
            ystar = P["alpha"] * y_prev + xb + mu + rng.normal(0, P["sigma_e"])
            y = max(0.0, ystar)
            rows.append(dict(paper_id=i, year=year, citations=y, funded=funded,
                             num_fund=nfund, pub_year=pub_year, paper_age=age,
                             paper_age_sq=age * age, num_authors=nauth,
                             num_institutions=ninst, num_references=nref,
                             num_pages=npages, discipline="Sim"))
            y_prev = y
    df = pd.DataFrame(rows)
    df = df.sort_values(["paper_id", "year"])
    df["lag_citations"] = df.groupby("paper_id")["citations"].shift(1)
    df["init_citations"] = df.groupby("paper_id")["citations"].transform("first")
    df = df.dropna(subset=["lag_citations"]).reset_index(drop=True)
    return df


def part_a(funded_in_y0=True, tag="A(funded进y0)"):
    print("=" * 70)
    print(f"{tag} 参数恢复模拟 (真值: alpha=0.6, funded=0.5, sigma_u=1.5, sigma_e=2.0)")
    print("=" * 70)
    recs = []
    for seed in SEEDS:
        df = simulate(seed, funded_in_y0=funded_in_y0)
        cens = (df.citations == 0).mean()
        t0 = time.time()
        r = fit_dynamic_re_tobit(df, discipline=f"sim{seed}", n_gh=12)
        names = list(r.var_names)
        est = {n: (r.coef[i], r.se[i]) for i, n in enumerate(names)}
        a, af = est["lag_citations"], est["funded"]
        su, se_ = getattr(r, "sigma_u", np.nan), getattr(r, "sigma_e", np.nan)
        print(f"[seed {seed}] cens={cens:.1%}  "
              f"alpha={a[0]:.4f}({a[1]:.4f})  funded={af[0]:.4f}({af[1]:.4f})  "
              f"sigma_u={su:.4f}  sigma_e={se_:.4f}  [{time.time()-t0:.0f}s]")
        recs.append(dict(seed=seed, alpha=a[0], alpha_se=a[1],
                         funded=af[0], funded_se=af[1], sigma_u=su, sigma_e=se_))
    m = pd.DataFrame(recs)
    print("\n均值 vs 真值:")
    print(f"  alpha : {m.alpha.mean():.4f}  vs 0.6   (bias {m.alpha.mean()-0.6:+.4f})")
    print(f"  funded: {m.funded.mean():.4f}  vs 0.5   (bias {m.funded.mean()-0.5:+.4f})")
    print(f"  sigma_u: {m.sigma_u.mean():.4f} vs 1.5   (bias {m.sigma_u.mean()-1.5:+.4f})")
    print(f"  sigma_e: {m.sigma_e.mean():.4f} vs 2.0   (bias {m.sigma_e.mean()-2.0:+.4f})")
    print(f"  经验SD(funded 跨种子) = {m.funded.std(ddof=1):.4f}  vs 报告SE均值 {m.funded_se.mean():.4f}")
    fn = "sim_recovery_A.csv" if funded_in_y0 else "sim_recovery_B.csv"
    m.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), fn), index=False)
    return m


if __name__ == "__main__":
    part_a(funded_in_y0=False, tag="B(funded不进y0)")
    print("\n[done]")

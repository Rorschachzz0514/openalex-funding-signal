# -*- coding: utf-8 -*-
"""
SE 诊断: 对角 Hessian SE vs 满阵(核心子集) Hessian SE — 用真实 Mathematics 数据.
如果两者接近, 说明论文报告的对角 SE 可用; 差得远则需改用满阵.
"""
import importlib.util
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "dre_tobit_standalone.py")
spec = importlib.util.spec_from_file_location("tobit20", SCRIPT)
t20 = importlib.util.module_from_spec(spec)
import sys as _sys
_sys.modules["tobit20"] = t20
spec.loader.exec_module(t20)

# ---- 数据: Mathematics ----
df = pd.read_csv(os.path.join(HERE, "..", "data", "tobit2_total_cut2017_2021_cita_true.csv"))
df = df[df["discipline"] == "Mathematics"].copy()
df = t20.prepare_panel(df, verbose=False, tag="Math")
df = t20.add_wooldridge_means(df, "paper_id", ["paper_age", "paper_age_sq"])
yd = pd.get_dummies(df["year"], prefix="yr", drop_first=True)
df = pd.concat([df, yd], axis=1)
df["const"] = 1.0
core = ["lag_citations", "init_citations", "funded", "paper_age", "paper_age_sq",
        "mean_paper_age", "mean_paper_age_sq", "num_authors", "num_institutions",
        "num_references", "num_pages", "num_fund"]
x_cols = core + list(yd.columns) + ["const"]
df = df.dropna(subset=x_cols + ["citations"])
df[x_cols] = df[x_cols].astype(np.float64)

data = t20.build_re_data(df, "citations", x_cols, "paper_id")
from numpy.polynomial.hermite_e import hermegauss
nodes, weights = hermegauss(12)
fn = lambda p: t20.re_tobit_negloglik(p, data, nodes, weights)

# ---- 拟合 (带补丁的多起点) ----
beta0, *_ = np.linalg.lstsq(data.X, data.y, rcond=None)
resid0 = data.y - data.X @ beta0
sigma0 = max(resid0.std(), 1e-3)
K = data.K
bounds = [(None, None)] * K + [(-5.0, 5.0), (-5.0, 5.0)]
cnt = np.bincount(data.group_idx, minlength=data.G)
sm = np.bincount(data.group_idx, weights=resid0, minlength=data.G)
su_dec = max(float(np.std(sm / np.maximum(cnt, 1), ddof=1)), 0.05 * sigma0)
best, best_ll = None, -np.inf
for su0 in [0.05 * sigma0, 0.3 * sigma0, sigma0, 2 * sigma0, su_dec]:
    p0 = np.concatenate([beta0, [np.log(sigma0), np.log(max(su0, 1e-2))]])
    p0[K:] = np.clip(p0[K:], -4.9, 4.9)
    r = minimize(fn, p0, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 400, "ftol": 1e-7, "gtol": 1e-5})
    if np.isfinite(-r.fun) and -r.fun > best_ll:
        best_ll, best = -r.fun, r
print(f"loglik = {best_ll:,.2f}   sigma_u = {np.exp(best.x[K+1]):.4f}")

x = best.x
i_funded = x_cols.index("funded")

# ---- (1) 对角 SE (论文现用) ----
se_diag = t20._numerical_hessian_se(x, fn)
print(f"funded 对角SE      = {se_diag[i_funded]:.4f}")

# ---- (2) 满阵 SE (核心12变量+2个log sigma 子集) ----
idx = [x_cols.index(c) for c in core] + [K, K + 1]
H = t20._numerical_hessian_full(x, fn, idx)
cov = np.linalg.inv(H)
se_full = np.sqrt(np.diag(cov).clip(min=0))
pos = idx.index(i_funded)
print(f"funded 满阵SE(14维) = {se_full[pos]:.4f}")
ratio = se_full[pos] / se_diag[i_funded]
print(f"比值(满阵/对角)     = {ratio:.3f}")

print("\n全部核心变量对比:")
for a, i in enumerate(idx[:-2]):
    print(f"  {x_cols[i]:<20s} coef={x[i]:>9.4f}  diagSE={se_diag[i]:.4f}  fullSE={se_full[a]:.4f}  ratio={se_full[a]/se_diag[i]:.3f}")

"""
models.py
---------
五个模型的统一接口, 都返回一个 ModelResult.

1. OLS                       — 论文里 Aksnes / Dragos 用的最朴素方法
2. NegativeBinomial          — Didegah & Thelwall 用的
3. PooledTobit               — 处理零截断, 但忽略面板结构
4. StaticRETobit             — 有 RE, 没 lag (Bornmann & Williams 风格)
5. DynamicRETobit_Wooldridge — 论文自己的方法 (完整版)

所有模型只在自己 build_X 时决定要不要把 lag/init/mean 加进去,
其他控制变量统一: paper_age, paper_age_sq, num_authors, num_institutions,
                 num_references, num_pages, num_fund, year FE, const
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, chi2


# ============================================================
# 通用结果容器
# ============================================================
@dataclass
class ModelResult:
    model_name: str
    discipline: str
    var_names: list
    coef: np.ndarray
    se: np.ndarray
    pvals: np.ndarray
    n_obs: int
    n_groups: int
    loglik: float
    aic: float
    bic: float
    # 仅 RE Tobit 有这些
    sigma_u: float = np.nan
    sigma_e: float = np.nan
    rho: float = np.nan
    lr_stat: float = np.nan
    lr_p: float = np.nan
    # 仅 NB 有
    alpha_nb: float = np.nan
    # 通用
    wald_chi2: float = np.nan
    wald_df: int = 0
    wald_p: float = np.nan
    converged: bool = True
    elapsed: float = 0.0

    def get_coef(self, var: str) -> tuple:
        """返回 (coef, se, p) 给定变量名. 找不到返回 (nan, nan, nan)."""
        if var in self.var_names:
            i = self.var_names.index(var)
            return float(self.coef[i]), float(self.se[i]), float(self.pvals[i])
        return (np.nan, np.nan, np.nan)


# ============================================================
# 共用工具
# ============================================================
def _build_x_basic(df: pd.DataFrame) -> tuple:
    """所有模型共有的基础协变量 (不含 lag/init/mean)."""
    year_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True)
    df = pd.concat([df, year_dummies], axis=1)
    df["const"] = 1.0
    x_cols = (
        ["funded", "paper_age", "paper_age_sq",
         "num_authors", "num_institutions",
         "num_references", "num_pages", "num_fund"]
        + list(year_dummies.columns) + ["const"]
    )
    return df, x_cols


def _wald_test(beta: np.ndarray, cov: np.ndarray, idx: list) -> tuple:
    """对 idx 索引子集做 Wald 联合检验."""
    if len(idx) == 0:
        return np.nan, 0, np.nan
    try:
        b = beta[idx]
        c = cov[np.ix_(idx, idx)]
        w = float(b @ np.linalg.solve(c, b))
        df_ = len(idx)
        p = 1 - chi2.cdf(w, df=df_)
        return w, df_, p
    except np.linalg.LinAlgError:
        return np.nan, len(idx), np.nan


def _aic_bic(loglik: float, k: int, n: int) -> tuple:
    return 2 * k - 2 * loglik, k * np.log(max(n, 1)) - 2 * loglik


# ============================================================
# 数值 Hessian (对角 / 满阵)
# ============================================================
def _hess_diag_se(x, fn):
    n = len(x)
    eps = np.maximum(1e-4 * np.abs(x), 1e-5)
    f0 = fn(x)
    diag = np.zeros(n)
    for i in range(n):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps[i]; xm[i] -= eps[i]
        diag[i] = (fn(xp) - 2 * f0 + fn(xm)) / (eps[i] ** 2)
    diag = np.where(diag > 1e-10, diag, np.nan)
    return np.sqrt(1.0 / diag)


def _hess_subset(x, fn, idx):
    n = len(idx)
    eps = np.maximum(1e-4 * np.abs(x), 1e-5)
    H = np.zeros((n, n))
    f0 = fn(x)
    for a, i in enumerate(idx):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps[i]; xm[i] -= eps[i]
        H[a, a] = (fn(xp) - 2 * f0 + fn(xm)) / (eps[i] ** 2)
    for a in range(n):
        for b in range(a + 1, n):
            i, j = idx[a], idx[b]
            ei, ej = eps[i], eps[j]
            xpp = x.copy(); xpp[i] += ei; xpp[j] += ej
            xpm = x.copy(); xpm[i] += ei; xpm[j] -= ej
            xmp = x.copy(); xmp[i] -= ei; xmp[j] += ej
            xmm = x.copy(); xmm[i] -= ei; xmm[j] -= ej
            H[a, b] = (fn(xpp) - fn(xpm) - fn(xmp) + fn(xmm)) / (4 * ei * ej)
            H[b, a] = H[a, b]
    return H


def _hess_subset_se(x, fn, x_cols, n_extra):
    """补丁(2026-08-18): 满阵子集 SE。
    核心变量(非年份哑变量)+末尾 n_extra 个参数(log sigma 等)做满阵 Hessian
    反演取对角开方; 年份哑变量沿用对角近似(不进论文表格)。
    背景: 对角近似忽略参数协方差, 实测低估 SE 约 2 倍(见 validation/)。
    """
    K = len(x_cols)
    core_idx = [i for i, c in enumerate(x_cols) if not c.startswith("yr_")]
    idx = core_idx + list(range(K, K + n_extra))
    se = _hess_diag_se(x, fn)          # 先全量对角兜底
    try:
        H = _hess_subset(x, fn, idx)
        cov = np.linalg.inv(H)
        d = np.diag(cov)
        for a, i in enumerate(idx):
            if np.isfinite(d[a]) and d[a] > 0:
                se[i] = np.sqrt(d[a])
    except Exception:
        pass                            # 反演失败时保留对角值
    return se


# ============================================================
# Model 1: OLS
# ============================================================
def fit_ols(df: pd.DataFrame, discipline: str = "",
            cluster_id: str = "paper_id") -> ModelResult:
    t0 = time.time()
    df = df.copy()
    df, x_cols = _build_x_basic(df)
    X = df[x_cols].to_numpy(dtype=np.float64)
    y = df["citations"].to_numpy(dtype=np.float64)

    # β = (X'X)^-1 X'y
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # cluster-robust SE on paper_id
    groups = df[cluster_id].to_numpy()
    K = X.shape[1]
    meat = np.zeros((K, K))
    for g in np.unique(groups):
        mask = (groups == g)
        Xg = X[mask]; rg = resid[mask]
        u = Xg.T @ rg
        meat += np.outer(u, u)
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(cov).clip(min=1e-12))

    n = len(y)
    sigma2 = (resid @ resid) / max(n - K, 1)
    loglik = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1)
    aic, bic = _aic_bic(loglik, K + 1, n)

    z = beta / se
    p = 2 * (1 - norm.cdf(np.abs(z)))

    # Wald on funded
    funded_i = x_cols.index("funded")
    w, dfw, wp = _wald_test(beta, cov, [funded_i])

    return ModelResult(
        model_name="OLS",
        discipline=discipline,
        var_names=x_cols,
        coef=beta, se=se, pvals=p,
        n_obs=n, n_groups=df[cluster_id].nunique(),
        loglik=loglik, aic=aic, bic=bic,
        wald_chi2=w, wald_df=dfw, wald_p=wp,
        elapsed=time.time() - t0,
    )


# ============================================================
# Model 2: Negative Binomial
# ============================================================
def _nb_negloglik(params, X, y):
    K = X.shape[1]
    beta = params[:K]
    log_alpha = params[K]
    alpha = np.exp(log_alpha)
    mu = np.exp(np.clip(X @ beta, -30, 30))
    # NB2 likelihood
    size = 1.0 / alpha
    ll = (gammaln(y + size) - gammaln(size) - gammaln(y + 1)
          + size * np.log(size / (size + mu))
          + y * np.log(mu / (size + mu)))
    nll = -ll.sum()
    if not np.isfinite(nll):
        return 1e15
    return nll


def fit_nb(df: pd.DataFrame, discipline: str = "") -> ModelResult:
    t0 = time.time()
    df = df.copy()
    df, x_cols = _build_x_basic(df)
    X = df[x_cols].to_numpy(dtype=np.float64)
    y = df["citations"].to_numpy(dtype=np.float64)

    # 初值用 Poisson-OLS
    beta0, *_ = np.linalg.lstsq(X, np.log(y + 1.0), rcond=None)
    params0 = np.concatenate([beta0, [np.log(1.0)]])

    res = minimize(_nb_negloglik, params0, args=(X, y),
                   method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-7})
    loglik = -res.fun
    K = X.shape[1]
    beta = res.x[:K]
    alpha = np.exp(res.x[K])

    se_all = _hess_subset_se(res.x, lambda p: _nb_negloglik(p, X, y), x_cols, len(res.x) - K)
    se = se_all[:K]
    z = beta / se
    p = 2 * (1 - norm.cdf(np.abs(z)))
    n = len(y)
    aic, bic = _aic_bic(loglik, K + 1, n)

    # Wald on funded via full Hessian
    funded_i = x_cols.index("funded")
    try:
        H_full = _hess_subset(res.x,
                              lambda p: _nb_negloglik(p, X, y),
                              idx=[funded_i])
        wald = float(beta[funded_i] ** 2 * H_full[0, 0])
        wp = 1 - chi2.cdf(wald, df=1)
    except Exception:
        wald, wp = np.nan, np.nan

    return ModelResult(
        model_name="Negative Binomial",
        discipline=discipline,
        var_names=x_cols,
        coef=beta, se=se, pvals=p,
        n_obs=n, n_groups=df["paper_id"].nunique(),
        loglik=loglik, aic=aic, bic=bic,
        alpha_nb=alpha,
        wald_chi2=wald, wald_df=1, wald_p=wp,
        converged=res.success,
        elapsed=time.time() - t0,
    )


# ============================================================
# Model 3: Pooled Tobit (left-censored at 0)
# ============================================================
def _pooled_tobit_negloglik(params, X, y):
    K = X.shape[1]
    beta = params[:K]
    log_se = params[K]
    se = np.exp(log_se)
    inv_se = 1.0 / se
    Xb = X @ beta
    cens = (y <= 0.0)
    resid = (y - Xb) * inv_se
    logf_unc = -0.5 * resid * resid - 0.5 * np.log(2 * np.pi) - log_se
    logf_cen = norm.logcdf(-Xb * inv_se)
    logf = np.where(cens, logf_cen, logf_unc)
    nll = -logf.sum()
    return nll if np.isfinite(nll) else 1e15


def fit_pooled_tobit(df: pd.DataFrame, discipline: str = "") -> ModelResult:
    t0 = time.time()
    df = df.copy()
    df, x_cols = _build_x_basic(df)
    X = df[x_cols].to_numpy(dtype=np.float64)
    y = df["citations"].to_numpy(dtype=np.float64)

    beta0, *_ = np.linalg.lstsq(X, y, rcond=None)
    sigma0 = max((y - X @ beta0).std(), 1e-3)
    params0 = np.concatenate([beta0, [np.log(sigma0)]])

    res = minimize(_pooled_tobit_negloglik, params0, args=(X, y),
                   method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-7})
    loglik = -res.fun
    K = X.shape[1]
    beta = res.x[:K]
    se_e = np.exp(res.x[K])

    se_all = _hess_subset_se(res.x,
                             lambda p: _pooled_tobit_negloglik(p, X, y),
                             x_cols, len(res.x) - K)
    se = se_all[:K]
    z = beta / se
    p = 2 * (1 - norm.cdf(np.abs(z)))
    n = len(y)
    aic, bic = _aic_bic(loglik, K + 1, n)

    funded_i = x_cols.index("funded")
    try:
        H_full = _hess_subset(res.x,
                              lambda p: _pooled_tobit_negloglik(p, X, y),
                              idx=[funded_i])
        wald = float(beta[funded_i] ** 2 * H_full[0, 0])
        wp = 1 - chi2.cdf(wald, df=1)
    except Exception:
        wald, wp = np.nan, np.nan

    return ModelResult(
        model_name="Pooled Tobit",
        discipline=discipline,
        var_names=x_cols,
        coef=beta, se=se, pvals=p,
        n_obs=n, n_groups=df["paper_id"].nunique(),
        loglik=loglik, aic=aic, bic=bic,
        sigma_e=se_e,
        wald_chi2=wald, wald_df=1, wald_p=wp,
        converged=res.success,
        elapsed=time.time() - t0,
    )


# ============================================================
# Models 4 & 5: RE Tobit (static / dynamic-Wooldridge)
# ============================================================
def _re_tobit_negloglik(params, X, y, group_idx, G, K,
                        gh_nodes, gh_weights):
    beta = params[:K]
    log_se = params[K]
    log_su = params[K + 1]
    se = np.exp(log_se)
    su = np.exp(log_su)
    inv_se = 1.0 / se

    Xb = X @ beta
    cens = (y <= 0.0)
    z = gh_nodes
    Q = z.shape[0]
    log_Liq = np.empty((Q, G), dtype=np.float64)

    for q in range(Q):
        mu = Xb + su * z[q]
        resid = (y - mu) * inv_se
        logf_unc = -0.5 * resid * resid - 0.5 * np.log(2 * np.pi) - log_se
        logf_cen = norm.logcdf(-mu * inv_se)
        logf = np.where(cens, logf_cen, logf_unc)
        log_Liq[q] = np.bincount(group_idx, weights=logf, minlength=G)

    log_w = np.log(gh_weights / np.sqrt(2.0 * np.pi))
    a = log_Liq + log_w[:, None]
    m = a.max(axis=0)
    log_Li = m + np.log(np.exp(a - m).sum(axis=0))
    nll = -log_Li.sum()
    return nll if np.isfinite(nll) else 1e15


def _fit_re_tobit_generic(df: pd.DataFrame, x_cols: list,
                          model_name: str, discipline: str,
                          n_gh: int = 12,
                          wald_idx_names: Optional[list] = None) -> ModelResult:
    t0 = time.time()
    X = df[x_cols].to_numpy(dtype=np.float64)
    y = df["citations"].to_numpy(dtype=np.float64)
    codes, _ = pd.factorize(df["paper_id"], sort=False)
    group_idx = codes.astype(np.int64)
    G = int(codes.max()) + 1
    K = len(x_cols)
    n = len(y)

    nodes, weights = hermegauss(n_gh)

    # ============================================================
    # 改进初值: 先跑 Pooled Tobit, 把 σ 通过 between/within 分解给 σ_u, σ_e
    # ============================================================
    # 1) OLS 初值
    beta_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
    sigma_ols = max((y - X @ beta_ols).std(), 1e-3)

    # 2) Pooled Tobit
    params0_p = np.concatenate([beta_ols, [np.log(sigma_ols)]])
    res_p = minimize(_pooled_tobit_negloglik, params0_p, args=(X, y),
                     method="L-BFGS-B",
                     options={"maxiter": 300, "ftol": 1e-7})
    loglik_p = -res_p.fun
    beta_pool = res_p.x[:K]
    sigma_pool = np.exp(res_p.x[K])

    # 3) 用 pooled 的残差做 between/within 方差分解
    #    resid_it = y_it - Xb;  within: resid - mean_i(resid);  between: mean_i(resid)
    resid = y - X @ beta_pool
    # 按 paper_id 求均值, 用 bincount 算每组求和 / 组内行数
    sum_per_g = np.bincount(group_idx, weights=resid, minlength=G)
    cnt_per_g = np.bincount(group_idx, minlength=G)
    mean_per_g = sum_per_g / np.maximum(cnt_per_g, 1)
    between = mean_per_g                       # 每组均值 (G,)
    within  = resid - mean_per_g[group_idx]    # 去均值的残差 (n,)

    # σ_u² ≈ Var(between),  σ_e² ≈ Var(within)
    sigma_u_init = max(float(np.std(between, ddof=1)) if G > 1 else 0.5 * sigma_pool,
                       0.1 * sigma_pool)
    sigma_e_init = max(float(np.std(within, ddof=1)), 0.1 * sigma_pool)

    params0 = np.concatenate([
        beta_pool,                          # 用 pooled 的 β 当初值, 比 OLS 准很多
        [np.log(sigma_e_init), np.log(sigma_u_init)],
    ])

    nll_fn = lambda p: _re_tobit_negloglik(
        p, X, y, group_idx, G, K, nodes, weights)

    # ---- 主优化 ----
    res = minimize(nll_fn, params0, method="L-BFGS-B",
                   options={"maxiter": 600, "ftol": 1e-8, "gtol": 1e-6})
    loglik = -res.fun

    # ---- 多起点策略: 如果还是比 pooled 差或 σ_u 坍塌, 试更大初值 ----
    if (loglik < loglik_p - 1e-3) or np.exp(res.x[K + 1]) < 0.01 * sigma_e_init:
        print(f"    [refit] {model_name}/{discipline}: "
              f"initial fit suspicious (ℓ_RE={loglik:.2f} vs ℓ_pool={loglik_p:.2f}, "
              f"σ_u={np.exp(res.x[K+1]):.4f}); trying alternative init")
        # 尝试 σ_u_init = 0.5 * σ_pool 这种"中等"初值
        for scale in [1.0, 2.0, 0.5]:
            alt_init = np.concatenate([
                beta_pool,
                [np.log(sigma_pool * 0.7), np.log(sigma_pool * scale)],
            ])
            res_alt = minimize(nll_fn, alt_init, method="L-BFGS-B",
                               options={"maxiter": 600, "ftol": 1e-8, "gtol": 1e-6})
            if -res_alt.fun > loglik + 1e-3:
                print(f"    [refit] {model_name}/{discipline}: "
                      f"σ_u init scale={scale} → ℓ_RE={-res_alt.fun:.2f} (improved)")
                res = res_alt
                loglik = -res_alt.fun

    se_all = _hess_subset_se(res.x, nll_fn, x_cols, len(res.x) - K)
    beta = res.x[:K]
    se_beta = se_all[:K]
    se_e = np.exp(res.x[K])
    su = np.exp(res.x[K + 1])
    rho = su ** 2 / (su ** 2 + se_e ** 2)

    with np.errstate(invalid="ignore", divide="ignore"):
        z_stats = beta / se_beta
    p = 2 * (1 - norm.cdf(np.abs(z_stats)))
    aic, bic = _aic_bic(loglik, K + 2, n)

    # Wald on core vars (默认是 funded; dynamic Tobit 会传完整 12 个)
    if wald_idx_names is None:
        wald_idx_names = ["funded"]
    wald_idx = [x_cols.index(v) for v in wald_idx_names if v in x_cols]
    if wald_idx:
        try:
            H_full = _hess_subset(res.x, nll_fn, idx=wald_idx)
            b_w = beta[wald_idx]
            wald = float(b_w @ H_full @ b_w)
            wp = 1 - chi2.cdf(wald, df=len(wald_idx))
        except Exception:
            wald, wp = np.nan, np.nan
    else:
        wald, wp = np.nan, np.nan

    # LR test of σ_u = 0 (vs pooled Tobit) —— pooled 已经在初值阶段跑过了
    # 诊断: 如果 RE Tobit 还是比 Pooled 差, 警告
    raw_diff = loglik - loglik_p
    if raw_diff < -1e-3:
        print(f"    [WARN] {model_name}/{discipline}: "
              f"ℓ_RE ({loglik:.2f}) < ℓ_pool ({loglik_p:.2f}); "
              f"σ_u may be near boundary or optimizer stuck.")

    lr = max(0.0, 2 * (loglik - loglik_p))
    lr_p = 0.5 * (1 - chi2.cdf(lr, df=1)) if lr > 0 else 1.0
    print(f"    [LR-diag] {model_name}/{discipline}: "
          f"ℓ_RE={loglik:,.2f}  ℓ_pool={loglik_p:,.2f}  "
          f"LR={lr:.4f}  σ_u={su:.4f}  ρ={rho:.4f}")

    return ModelResult(
        model_name=model_name,
        discipline=discipline,
        var_names=x_cols,
        coef=beta, se=se_beta, pvals=p,
        n_obs=n, n_groups=G,
        loglik=loglik, aic=aic, bic=bic,
        sigma_u=su, sigma_e=se_e, rho=rho,
        lr_stat=lr, lr_p=lr_p,
        wald_chi2=wald, wald_df=len(wald_idx), wald_p=wp,
        converged=res.success,
        elapsed=time.time() - t0,
    )


def fit_static_re_tobit(df: pd.DataFrame, discipline: str = "",
                        n_gh: int = 12) -> ModelResult:
    """静态 RE Tobit: 没有 lag, 没有 init, 没有 Wooldridge mean."""
    df = df.copy()
    df, x_cols = _build_x_basic(df)
    return _fit_re_tobit_generic(
        df, x_cols,
        model_name="Static RE Tobit",
        discipline=discipline,
        n_gh=n_gh,
    )


def fit_dynamic_re_tobit(df: pd.DataFrame, discipline: str = "",
                         n_gh: int = 12) -> ModelResult:
    """动态 RE Tobit + Wooldridge: 论文核心方法."""
    df = df.copy()
    # 加 Wooldridge mean (paper_age 的 within-mean)
    means = df.groupby("paper_id")[["paper_age", "paper_age_sq"]].transform("mean")
    means.columns = ["mean_paper_age", "mean_paper_age_sq"]
    df = pd.concat([df, means], axis=1)

    year_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True)
    df = pd.concat([df, year_dummies], axis=1)
    df["const"] = 1.0

    core_vars = [
        "lag_citations", "init_citations", "funded",
        "paper_age", "paper_age_sq",
        "mean_paper_age", "mean_paper_age_sq",
        "num_authors", "num_institutions",
        "num_references", "num_pages", "num_fund",
    ]
    x_cols = core_vars + list(year_dummies.columns) + ["const"]

    return _fit_re_tobit_generic(
        df, x_cols,
        model_name="Dynamic RE Tobit (Wooldridge)",
        discipline=discipline,
        n_gh=n_gh,
        wald_idx_names=core_vars,  # Wald χ²(12) 对核心 12 个
    )

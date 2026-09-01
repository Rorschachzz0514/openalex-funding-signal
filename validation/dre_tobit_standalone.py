"""
Dynamic Panel Tobit Model with Wooldridge (2005) initial conditions correction.
按论文 "Funding Signals as a Source of Cognitive Heuristic" 中的方法实现.

模型:
    y*_it = α·y_{i,t-1} + β·Funded_i + X_it'β + μ_i + λ_t + ε_it
    y_it  = max(0, y*_it)

Wooldridge (2005):
    μ_i = γ_0 + γ_1·y_{i,0} + X̄_i'γ_2 + a_i,   a_i ~ N(0, σ_a²)
→ 把 y_{i0} 和 X̄_i 当作额外解释变量纳入,
  剩下的 a_i 用 Gauss–Hermite 求积分积出去.

输出统计量 (全部都带 ***/**/* 显著性标注):
    - 系数 + SE
    - σ_u, σ_e, ρ  (σ_u 显著性 = LR test of σ_u=0 的星号)
    - Wald χ²(12) 联合检验
    - LR Test of σ_u = 0
    - Log-likelihood, N_obs, N_papers
"""

from __future__ import annotations

import os
import re
import time
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.stats import norm, chi2

warnings.filterwarnings("ignore")


# ============================================================
# 0. 工具: 显著性星号 + 学科名标准化
# ============================================================
def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def _norm_name(s: str) -> str:
    """学科名标准化: 去空格/下划线/标点, 转小写"""
    if not isinstance(s, str):
        return ""
    return re.sub(r"[\s_\-\.]+", "", s).lower()


# 用户书写的学科名 -> 数据里可能出现的各种写法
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


def match_discipline(df: pd.DataFrame, target: str,
                     col: str = "discipline") -> Optional[str]:
    """
    把用户写的 target (例如 'Computer Science') 映射到数据里实际存在的
    学科字符串. 找不到返回 None.
    """
    actual_values = df[col].dropna().astype(str).unique()
    actual_norm = {_norm_name(v): v for v in actual_values}

    aliases = [_norm_name(target)] + _DISC_ALIASES.get(target, [])
    for a in aliases:
        if a in actual_norm:
            return actual_norm[a]
    # 兜底: 模糊包含
    for norm_v, raw_v in actual_norm.items():
        for a in aliases:
            if a and (a in norm_v or norm_v in a):
                return raw_v
    return None


# ============================================================
# 1. 数据准备
# ============================================================
def prepare_panel(
    df: pd.DataFrame,
    id_col: str = "paper_id",
    time_col: str = "year",
    y_col: str = "citations",
    pub_year_col: str = "pub_year",
    pub_year_max: int = 2021,     # 论文出版年份的上限 (论文里是 2021)
    pub_year_min: int = 2017,     # 论文出版年份的下限 (论文里是 2017)
    obs_year_max: int = 2024,     # 观测年份上限 (引用数据可观测到哪一年)
    min_years: int = 3,           # 一篇 paper 至少要有几年观测才纳入
    verbose: bool = True,
    tag: str = "",
) -> pd.DataFrame:
    """
    数据筛选规则 (按论文设定):
      - 出版年份 pub_year ∈ [2017, 2021]
      - 观测年份 year ∈ [pub_year, 2024], 全部保留, 用于引用累积
      - 每篇 paper 至少 min_years 年观测 (默认 3)
      - 删除每篇 paper 的第一期 (lag_citations 缺失)

    带诊断日志: 每一步都打印剩下多少 rows / papers, 丢掉了多少 + 为什么.
    """
    def _log(step, df_now, prev_rows, prev_papers, why):
        n_rows = len(df_now)
        n_papers = df_now[id_col].nunique() if n_rows else 0
        d_rows = prev_rows - n_rows
        d_papers = prev_papers - n_papers
        if verbose:
            print(f"    [{tag}] {step:<40s}  "
                  f"rows={n_rows:>9,} (Δ -{d_rows:>7,})  "
                  f"papers={n_papers:>7,} (Δ -{d_papers:>6,})  "
                  f"| {why}")
        return n_rows, n_papers

    n0_rows = len(df)
    n0_papers = df[id_col].nunique() if n0_rows else 0
    if verbose:
        print(f"    [{tag}] {'STEP 0: input':<40s}  "
              f"rows={n0_rows:>9,}              "
              f"papers={n0_papers:>7,}")

    # ---- STEP 1: 按出版年份过滤 paper (整篇丢, 不是丢行) ----
    pub_mask = (df[pub_year_col] >= pub_year_min) & (df[pub_year_col] <= pub_year_max)
    df = df[pub_mask].copy()
    pr, pp = _log(f"STEP 1: pub_year in [{pub_year_min},{pub_year_max}]",
                  df, n0_rows, n0_papers,
                  f"drop papers published outside [{pub_year_min},{pub_year_max}] "
                  f"(论文要求出版后至少能观测到 {obs_year_max - pub_year_max}+ 年)")

    # ---- STEP 2: 限制观测年份 (一般不丢, 但以防数据外溢) ----
    obs_mask = (df[time_col] >= df[pub_year_col]) & (df[time_col] <= obs_year_max)
    df = df[obs_mask].copy()
    pr, pp = _log(f"STEP 2: keep {pub_year_min}<=year<={obs_year_max}",
                  df, pr, pp,
                  f"keep obs year in [pub_year, {obs_year_max}]; "
                  f"通常这一步不丢 (除非数据里有 year<pub_year 或 year>{obs_year_max})")

    # ---- STEP 3: 排序 + 生成 lag 和 init (在已筛 paper 后) ----
    df = df.sort_values([id_col, time_col])
    df["lag_citations"]  = df.groupby(id_col)[y_col].shift(1)
    df["init_citations"] = df.groupby(id_col)[y_col].transform("first")
    pr, pp = _log("STEP 3: add lag/init",
                  df, pr, pp,
                  "(no row dropped, just compute lag and init_citations)")

    # ---- STEP 4: 丢 lag 缺失行 (每篇 paper 的第一期) ----
    df = df.dropna(subset=["lag_citations"])
    pr, pp = _log("STEP 4: drop NaN lag rows",
                  df, pr, pp,
                  "drop the 1st-period row of each paper (no lagged y available)")

    # ---- STEP 5: 至少要 min_years-1 期可用观测 ----
    counts = df.groupby(id_col).size()
    keep_ids = counts[counts >= (min_years - 1)].index
    df = df[df[id_col].isin(keep_ids)].copy()
    pr, pp = _log(f"STEP 5: papers with >= {min_years-1} usable obs",
                  df, pr, pp,
                  f"drop papers having fewer than {min_years-1} usable rows after step 4")
    if verbose:
        print(f"    [{tag}] FINAL:  rows={len(df):,}  papers={df[id_col].nunique():,}")
    return df


def add_wooldridge_means(df, id_col, time_varying):
    means = df.groupby(id_col)[time_varying].transform("mean")
    means.columns = [f"mean_{c}" for c in time_varying]
    return pd.concat([df, means], axis=1)


# ============================================================
# 2. 似然函数 (左截断 Tobit, 在 0)
# ============================================================
@dataclass
class RETobitData:
    X: np.ndarray
    y: np.ndarray
    group_idx: np.ndarray
    G: int
    K: int


def build_re_data(df, y_col, x_cols, id_col):
    codes, _ = pd.factorize(df[id_col], sort=False)
    return RETobitData(
        X=df[x_cols].to_numpy(dtype=np.float64),
        y=df[y_col].to_numpy(dtype=np.float64),
        group_idx=codes.astype(np.int64),
        G=int(codes.max()) + 1,
        K=len(x_cols),
    )


def re_tobit_negloglik(params, data, gh_nodes, gh_weights):
    """随机效应 Tobit 负对数似然."""
    K = data.K
    beta = params[:K]
    log_se = params[K]
    log_su = params[K + 1]
    se = np.exp(log_se)
    su = np.exp(log_su)

    Xb = data.X @ beta
    y = data.y
    censored = (y <= 0.0)
    group_idx = data.group_idx
    G = data.G
    inv_se = 1.0 / se

    z = gh_nodes
    Q = z.shape[0]
    log_Liq = np.empty((Q, G), dtype=np.float64)

    for q in range(Q):
        mu = Xb + su * z[q]
        resid = (y - mu) * inv_se
        logf_uncens = (-0.5 * resid * resid
                       - 0.5 * np.log(2.0 * np.pi)
                       - log_se)
        logf_cens = norm.logcdf(-mu * inv_se)
        logf = np.where(censored, logf_cens, logf_uncens)
        log_Liq[q] = np.bincount(group_idx, weights=logf, minlength=G)

    log_w = np.log(gh_weights / np.sqrt(2.0 * np.pi))
    a = log_Liq + log_w[:, None]
    m = a.max(axis=0)
    log_Li = m + np.log(np.exp(a - m).sum(axis=0))

    nll = -log_Li.sum()
    if not np.isfinite(nll):
        return 1e15
    return nll


def pooled_tobit_negloglik(params, data):
    """Pooled Tobit (无随机效应), 用来做 LR test of σ_u = 0."""
    K = data.K
    beta = params[:K]
    log_se = params[K]
    se = np.exp(log_se)
    Xb = data.X @ beta
    y = data.y
    censored = (y <= 0.0)
    inv_se = 1.0 / se

    resid = (y - Xb) * inv_se
    logf_uncens = (-0.5 * resid * resid
                   - 0.5 * np.log(2.0 * np.pi)
                   - log_se)
    logf_cens = norm.logcdf(-Xb * inv_se)
    logf = np.where(censored, logf_cens, logf_uncens)
    nll = -logf.sum()
    if not np.isfinite(nll):
        return 1e15
    return nll


# ============================================================
# 3. 估计 + 标准误 + 模型统计量
# ============================================================
@dataclass
class TobitResult:
    discipline: str
    var_names: list
    coef: np.ndarray
    se: np.ndarray
    pvals: np.ndarray
    sigma_u: float
    sigma_e: float
    rho: float
    n_obs: int
    n_groups: int
    loglik_re: float
    loglik_pooled: float
    wald_chi2: float
    wald_df: int
    wald_p: float
    lr_stat: float
    lr_p: float
    converged: bool
    elapsed: float


def _numerical_hessian_se(x, fn):
    """对角 Hessian 近似 SE"""
    n = len(x)
    eps = np.maximum(1e-4 * np.abs(x), 1e-5)
    f0 = fn(x)
    diag = np.zeros(n)
    for i in range(n):
        xp = x.copy(); xm = x.copy()
        xp[i] += eps[i]; xm[i] -= eps[i]
        diag[i] = (fn(xp) - 2 * f0 + fn(xm)) / (eps[i] ** 2)
    diag = np.where(diag > 1e-10, diag, np.nan)
    return np.sqrt(1.0 / diag)


def _numerical_hessian_full(x, fn, idx):
    """
    对 idx 指定的子集 (核心变量) 算满阵 Hessian, 再反演成协方差,
    用于 Wald 联合检验. 只对小子集算满阵, 速度可接受.
    """
    n = len(idx)
    eps_all = np.maximum(1e-4 * np.abs(x), 1e-5)
    H = np.zeros((n, n))
    f0 = fn(x)
    for a, i in enumerate(idx):
        xp = x.copy(); xm = x.copy()
        xp[i] += eps_all[i]; xm[i] -= eps_all[i]
        H[a, a] = (fn(xp) - 2 * f0 + fn(xm)) / (eps_all[i] ** 2)
    for a in range(n):
        for b in range(a + 1, n):
            i, j = idx[a], idx[b]
            ei, ej = eps_all[i], eps_all[j]
            xpp = x.copy(); xpp[i] += ei; xpp[j] += ej
            xpm = x.copy(); xpm[i] += ei; xpm[j] -= ej
            xmp = x.copy(); xmp[i] -= ei; xmp[j] += ej
            xmm = x.copy(); xmm[i] -= ei; xmm[j] -= ej
            H[a, b] = (fn(xpp) - fn(xpm) - fn(xmp) + fn(xmm)) / (4 * ei * ej)
            H[b, a] = H[a, b]
    return H


def fit_re_tobit(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list,
    id_col: str,
    core_vars: list,
    discipline: str = "",
    n_gh: int = 12,
    verbose: bool = True,
) -> TobitResult:
    t0 = time.time()
    data = build_re_data(df, y_col, x_cols, id_col)
    nodes, weights = hermegauss(n_gh)

    # 初值
    try:
        beta0, *_ = np.linalg.lstsq(data.X, data.y, rcond=None)
    except np.linalg.LinAlgError:
        beta0 = np.zeros(data.K)
    resid0 = data.y - data.X @ beta0
    sigma0 = max(resid0.std(), 1e-3)
    params0_re     = np.concatenate([beta0, [np.log(sigma0), np.log(sigma0)]])
    params0_pooled = np.concatenate([beta0, [np.log(sigma0)]])

    if verbose:
        print(f"  [{discipline}] N_obs={len(data.y):,}  G={data.G:,}  K={data.K}")
        print(f"  [{discipline}] (1/3) fitting RE Tobit (GH={n_gh}) ...")

    # ---- (1) 随机效应 Tobit: 多起点 + 边界约束 ----
    # 问题: σ_u 在 log 尺度下接近 -∞ 时, L-BFGS-B 会过冲到边界, 把随机效应吃掉,
    #       导致 LR test 退化到 0 (Chemistry 之前就是这种情况).
    # 解决: (a) 给 log_su 设下界, 防止 σ_u < ~0.01;
    #       (b) 用 3 个不同的 σ_u 起点, 取 logL 最大者.
    #
    # bounds 说明:
    #   beta 系数: 全部 unbounded
    #   log_se: [-5, 5] 即 σ_e ∈ [0.0067, 148]
    #   log_su: [-5, 5] 即 σ_u ∈ [0.0067, 148]  ← 关键, 阻止 σ_u → 0
    K = data.K
    bounds_re = ([(None, None)] * K
                 + [(-5.0, 5.0), (-5.0, 5.0)])

    # 三个起点的 σ_u: 小 / 中 / 大, 覆盖整个合理区间
    # --- 补丁(2026-08-18): 增加"残差方差分解"起点 + 小起点, 防止 σ_u 塌缩型局部最优 ---
    # 背景: Physics 的似然面在 σ_u≈0 附近存在一个劣质局部最优 (funded 符号翻转),
    #       原三起点 [0.3σ0, σ0, 2σ0] 有时全部落入该盆地。
    #       参照 baselines/models.py: 用 OLS 残差的 between/within 分解得到数据驱动的 σ_u 起点。
    _cnt = np.bincount(data.group_idx, minlength=data.G)
    _sum = np.bincount(data.group_idx, weights=resid0, minlength=data.G)
    _mean_g = _sum / np.maximum(_cnt, 1)
    _su_decomp = float(np.std(_mean_g, ddof=1)) if data.G > 1 else 0.5 * sigma0
    _su_decomp = max(_su_decomp, 0.05 * sigma0)
    su_inits = [0.05 * sigma0, 0.3 * sigma0, sigma0, 2.0 * sigma0, _su_decomp]
    best_res, best_loglik, best_idx = None, -np.inf, -1
    starts_logged = []
    for idx_init, su_init in enumerate(su_inits):
        params_try = np.concatenate(
            [beta0, [np.log(sigma0), np.log(max(su_init, 1e-2))]]
        )
        # 把初值 clip 到 bounds 范围内, 避免 L-BFGS-B 报错
        params_try[K]     = np.clip(params_try[K],     -4.9, 4.9)
        params_try[K + 1] = np.clip(params_try[K + 1], -4.9, 4.9)
        try:
            res_try = minimize(
                re_tobit_negloglik, params_try,
                args=(data, nodes, weights),
                method="L-BFGS-B",
                bounds=bounds_re,
                options={"maxiter": 400, "ftol": 1e-7, "gtol": 1e-5},
            )
            ll_try = -res_try.fun
        except Exception as e:
            if verbose:
                print(f"  [{discipline}]   start#{idx_init+1} (σ_u0={su_init:.3f}): failed ({e})")
            continue
        starts_logged.append((idx_init + 1, su_init, ll_try,
                              np.exp(res_try.x[K + 1]), res_try.success))
        if np.isfinite(ll_try) and ll_try > best_loglik:
            best_loglik = ll_try
            best_res = res_try
            best_idx = idx_init

    if verbose:
        for i, su0, ll, su_hat_i, ok in starts_logged:
            mark = " <-- selected" if (i - 1) == best_idx else ""
            print(f"  [{discipline}]   start#{i} σ_u0={su0:.3f} -> "
                  f"logL={ll:,.2f}  σ_u_hat={su_hat_i:.4f}  conv={ok}{mark}")

    if best_res is None:
        raise RuntimeError(f"[{discipline}] all RE Tobit starts failed.")

    res_re = best_res
    loglik_re = -res_re.fun

    # 边界诊断: 如果 σ_u 估计被卡在下界附近, 警告用户
    su_at_bound = res_re.x[K + 1] < -4.5
    if verbose and su_at_bound:
        print(f"  [{discipline}]  WARNING: log(σ_u) = {res_re.x[K+1]:.3f} 接近下界 -5, "
              f"σ_u 可能真的很小, 或优化未充分收敛.")

    # 对角 SE (用于每个系数的 z / p)
    se_diag = _numerical_hessian_se(
        res_re.x,
        lambda p: re_tobit_negloglik(p, data, nodes, weights),
    )
    K = data.K
    beta_hat = res_re.x[:K]
    se_beta  = se_diag[:K]
    se_hat_e = np.exp(res_re.x[K])
    su_hat   = np.exp(res_re.x[K + 1])
    rho_hat  = su_hat ** 2 / (su_hat ** 2 + se_hat_e ** 2)

    with np.errstate(invalid="ignore", divide="ignore"):
        z_stats = beta_hat / se_beta
    pvals = 2 * (1 - norm.cdf(np.abs(z_stats)))

    # ---- (2) Wald χ² 联合检验核心变量 ----
    if verbose:
        print(f"  [{discipline}] (2/3) Wald χ² on {len(core_vars)} core vars ...")
    core_idx = [x_cols.index(v) for v in core_vars if v in x_cols]
    H_core = _numerical_hessian_full(
        res_re.x,
        lambda p: re_tobit_negloglik(p, data, nodes, weights),
        idx=core_idx,
    )
    try:
        b_core = beta_hat[core_idx]
        wald = float(b_core @ np.linalg.solve(H_core, b_core))
        # 注意: Hessian 对应 nll 的二阶导, 它的逆就是协方差,
        # 所以 Wald = b' (H^-1)^-1 b = b' H b? — 不对, 应该是 b' (cov)^-1 b
        # 但 cov = H^-1, 故 cov^-1 = H, 所以 Wald = b' H b
        # 上面 np.linalg.solve(H_core, b_core) 其实算的是 H^-1 b, 错了, 改正:
        wald = float(b_core @ H_core @ b_core)
        wald_df = len(core_idx)
        wald_p = 1 - chi2.cdf(wald, df=wald_df)
    except np.linalg.LinAlgError:
        wald, wald_df, wald_p = np.nan, len(core_idx), np.nan

    # ---- (3) Pooled Tobit 用于 LR test of σ_u = 0 ----
    if verbose:
        print(f"  [{discipline}] (3/3) fitting pooled Tobit for LR test ...")
    # 给 log_se 一致的边界 (跟 RE 模型对称, 避免 LR 计算因尺度不同而有偏)
    bounds_pool = [(None, None)] * K + [(-5.0, 5.0)]
    params0_pooled_b = params0_pooled.copy()
    params0_pooled_b[K] = np.clip(params0_pooled_b[K], -4.9, 4.9)
    res_pool = minimize(
        pooled_tobit_negloglik, params0_pooled_b,
        args=(data,),
        method="L-BFGS-B",
        bounds=bounds_pool,
        options={"maxiter": 300, "ftol": 1e-7},
    )
    loglik_pool = -res_pool.fun

    # σ_u = 0 在参数空间边界 -> mixture chi² (Self & Liang 1987, 与 Stata xttobit 一致)
    lr_stat = max(0.0, 2 * (loglik_re - loglik_pool))
    lr_p = 0.5 * (1 - chi2.cdf(lr_stat, df=1)) if lr_stat > 0 else 1.0

    elapsed = time.time() - t0
    if verbose:
        print(f"  [{discipline}] done in {elapsed:.1f}s  "
              f"converged={res_re.success}  "
              f"loglik_RE={loglik_re:,.1f}  loglik_pool={loglik_pool:,.1f}")
        print(f"  [{discipline}] Wald χ²({wald_df})={wald:.2f} (p={wald_p:.3g})   "
              f"LR(σ_u=0)={lr_stat:.2f} (p={lr_p:.3g})")

    return TobitResult(
        discipline=discipline,
        var_names=x_cols,
        coef=beta_hat,
        se=se_beta,
        pvals=pvals,
        sigma_u=su_hat,
        sigma_e=se_hat_e,
        rho=rho_hat,
        n_obs=len(data.y),
        n_groups=data.G,
        loglik_re=loglik_re,
        loglik_pooled=loglik_pool,
        wald_chi2=wald, wald_df=wald_df, wald_p=wald_p,
        lr_stat=lr_stat, lr_p=lr_p,
        converged=res_re.success,
        elapsed=elapsed,
    )


# ============================================================
# 4. 格式化输出 (Table-3 风格, 带星号)
# ============================================================
def format_result(r: TobitResult, show_year_dummies: bool = False) -> pd.DataFrame:
    rows = []
    for name, b, s, p in zip(r.var_names, r.coef, r.se, r.pvals):
        if (not show_year_dummies) and name.startswith("yr_"):
            continue
        rows.append({
            "var":  name,
            "coef": f"{b:.4f}{stars(p)}",
            "se":   f"({s:.4f})" if np.isfinite(s) else "(NA)",
            "z":    f"{b/s:.2f}" if (np.isfinite(s) and s > 0) else "NA",
            "p":    f"{p:.3g}" if np.isfinite(p) else "",
        })
    # 随机效应参数 (σ_u 用 LR test 的 p 标星)
    rows.append({"var": "sigma_u", "coef": f"{r.sigma_u:.4f}{stars(r.lr_p)}",
                 "se": "", "z": "", "p": f"{r.lr_p:.3g}"})
    rows.append({"var": "sigma_e", "coef": f"{r.sigma_e:.4f}",
                 "se": "", "z": "", "p": ""})
    rows.append({"var": "rho",     "coef": f"{r.rho:.4f}",
                 "se": "", "z": "", "p": ""})
    # 模型统计
    rows.append({"var": "Observations",   "coef": f"{r.n_obs:,}",
                 "se": "", "z": "", "p": ""})
    rows.append({"var": "Papers",         "coef": f"{r.n_groups:,}",
                 "se": "", "z": "", "p": ""})
    rows.append({"var": "Log Likelihood", "coef": f"{r.loglik_re:,.2f}",
                 "se": "", "z": "", "p": ""})
    rows.append({"var": f"Wald chi2({r.wald_df})",
                 "coef": f"{r.wald_chi2:,.2f}{stars(r.wald_p)}",
                 "se": "", "z": "", "p": f"{r.wald_p:.3g}"})
    rows.append({"var": "LR Test of sigma_u=0",
                 "coef": f"{r.lr_stat:,.2f}{stars(r.lr_p)}",
                 "se": "", "z": "", "p": f"{r.lr_p:.3g}"})
    return pd.DataFrame(rows)


def stack_table3(results, show_year_dummies: bool = False) -> pd.DataFrame:
    """复现 Table 3: var × discipline 的宽表, 每个学科一列 coef 一列 SE."""
    all_blocks = {}
    discs = []
    for r in results:
        discs.append(r.discipline)
        var_list, col_coef, col_se = [], [], []
        for name, b, s, p in zip(r.var_names, r.coef, r.se, r.pvals):
            if (not show_year_dummies) and name.startswith("yr_"):
                continue
            var_list.append(name)
            col_coef.append(f"{b:.4f}{stars(p)}")
            col_se.append(f"({s:.4f})" if np.isfinite(s) else "(NA)")
        for vn, val, p in [("sigma_u", r.sigma_u, r.lr_p),
                           ("sigma_e", r.sigma_e, np.nan),
                           ("rho",     r.rho,     np.nan)]:
            var_list.append(vn)
            tag = stars(p) if np.isfinite(p) else ""
            col_coef.append(f"{val:.4f}{tag}")
            col_se.append("")
        for vn, val, p in [
            ("Observations",         r.n_obs,       np.nan),
            ("Papers",               r.n_groups,    np.nan),
            ("Log Likelihood",       r.loglik_re,   np.nan),
            (f"Wald chi2({r.wald_df})", r.wald_chi2, r.wald_p),
            ("LR Test of sigma_u=0", r.lr_stat,     r.lr_p),
        ]:
            var_list.append(vn)
            if vn in ("Observations", "Papers"):
                col_coef.append(f"{int(val):,}")
            else:
                tag = stars(p) if np.isfinite(p) else ""
                col_coef.append(f"{val:,.2f}{tag}")
            col_se.append("")
        all_blocks[r.discipline] = (var_list, col_coef, col_se)

    base_vars = all_blocks[discs[0]][0]
    out = pd.DataFrame({"var": base_vars})
    for d in discs:
        var_list, col_coef, col_se = all_blocks[d]
        m_coef = dict(zip(var_list, col_coef))
        m_se   = dict(zip(var_list, col_se))
        out[d]          = [m_coef.get(v, "") for v in base_vars]
        out[f"{d}_SE"]  = [m_se.get(v, "")   for v in base_vars]
    return out


# ============================================================
# 5. 按学科批量跑
# ============================================================
def run_by_discipline(
    csv_path: str,
    disciplines: Optional[list] = None,
    out_dir: str = "./tobit_results",
    pub_year_min: int = 2017,
    pub_year_max: int = 2021,
    obs_year_max: int = 2024,
    min_years: int = 3,
    n_gh: int = 12,
    show_year_dummies: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)

    print(f"[load] reading {csv_path} ...")
    t0 = time.time()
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
    df_all = pd.read_csv(csv_path, usecols=usecols, dtype=dtype_map)
    print(f"[load] shape={df_all.shape}  ({time.time()-t0:.1f}s)")

    # ---- 全局诊断 ----
    print(f"[DIAG] global row count           : {len(df_all):,}")
    print(f"[DIAG] global paper count         : {df_all['paper_id'].nunique():,}")
    print(f"[DIAG] obs year range             : "
          f"{int(df_all['year'].min())}–{int(df_all['year'].max())}")
    print(f"[DIAG] pub year range             : "
          f"{int(df_all['pub_year'].min())}–{int(df_all['pub_year'].max())}")

    # 按 pub_year 看 paper 数量分布 (这才是决定丢多少 paper 的关键)
    pubyr_paper = (df_all.drop_duplicates("paper_id")
                          .groupby("pub_year").size().sort_index())
    print(f"[DIAG] papers by pub_year:")
    for y, n in pubyr_paper.items():
        keep = (pub_year_min <= y <= pub_year_max)
        marker = "" if keep else f"   ← will be DROPPED (outside [{pub_year_min},{pub_year_max}])"
        print(f"         pub_year {int(y)} : {int(n):>9,} papers{marker}")

    n_papers_kept = int(pubyr_paper[(pubyr_paper.index >= pub_year_min) &
                                    (pubyr_paper.index <= pub_year_max)].sum())
    print(f"[DIAG] papers kept by pub_year filter: {n_papers_kept:,}")

    # 同样的, 看 rows 按 year (观测年份) 分布, 这里观测年份不会被丢
    yrs_count = df_all['year'].value_counts().sort_index()
    print(f"[DIAG] rows by observation year (全部保留, 不被 cutoff 砍):")
    for y, n in yrs_count.items():
        print(f"         year {int(y)} : {int(n):>9,} rows")

    # ---- 关键: 打印数据里实际存在的所有学科名 ----
    actual_discs = (df_all["discipline"].astype(str)
                    .value_counts().to_dict())
    print(f"[load] disciplines found in data ({len(actual_discs)}):")
    for d, n in actual_discs.items():
        print(f"        '{d}'  →  {n:,} rows")

    if disciplines is None:
        disciplines = list(actual_discs.keys())

    # 用户写的 target -> 数据实际 label
    disc_map = {}
    for tgt in disciplines:
        actual = match_discipline(df_all, tgt)
        disc_map[tgt] = actual
        if actual is None:
            print(f"[warn] target '{tgt}' NOT found in data; will skip.")
        elif actual != tgt:
            print(f"[info] '{tgt}'  →  matched data label '{actual}'")

    time_varying = ["paper_age", "paper_age_sq"]
    # 论文 Table 3 的 12 个 core vars (Wald χ²(12))
    core_vars = [
        "lag_citations", "init_citations", "funded",
        "paper_age", "paper_age_sq",
        "mean_paper_age", "mean_paper_age_sq",
        "num_authors", "num_institutions",
        "num_references", "num_pages", "num_fund",
    ]

    all_results = []

    # 每个学科的诊断信息汇总, 跑完打总表
    diagnostic_rows = []

    for tgt, actual in disc_map.items():
        if actual is None:
            continue
        print(f"\n=========== {tgt} (data label: '{actual}') ===========")
        sub = df_all[df_all["discipline"].astype(str) == actual].copy()
        n_raw_rows = len(sub)
        n_raw_papers = sub["paper_id"].nunique() if n_raw_rows else 0
        print(f"  [DIAG] raw subset: rows={n_raw_rows:,}  papers={n_raw_papers:,}")
        if n_raw_rows == 0:
            print(f"  [skip] no rows")
            continue

        # 用带诊断的 prepare_panel
        sub = prepare_panel(
            sub,
            id_col="paper_id", time_col="year", y_col="citations",
            pub_year_col="pub_year",
            pub_year_min=pub_year_min,
            pub_year_max=pub_year_max,
            obs_year_max=obs_year_max,
            min_years=min_years,
            verbose=True, tag=tgt,
        )
        n_after_panel = len(sub)
        n_papers_after_panel = sub["paper_id"].nunique() if n_after_panel else 0
        if n_papers_after_panel < 50:
            print(f"  [skip] only {n_papers_after_panel} papers after panel filtering")
            diagnostic_rows.append({
                "discipline":          tgt,
                "raw_rows":            n_raw_rows,
                "raw_papers":          n_raw_papers,
                "after_panel_rows":    n_after_panel,
                "after_panel_papers":  n_papers_after_panel,
                "after_X_dropna_rows": 0,
                "after_X_dropna_papers": 0,
                "row_loss_pct": 100.0,
                "note": "skipped (too few papers)",
            })
            continue

        sub = add_wooldridge_means(sub, "paper_id", time_varying)
        year_dummies = pd.get_dummies(sub["year"], prefix="yr", drop_first=True)
        sub = pd.concat([sub, year_dummies], axis=1)

        x_cols = core_vars + list(year_dummies.columns) + ["const"]
        sub["const"] = 1.0

        # ---- STEP 5: 丢 X 任意列 NaN 的行 (带诊断) ----
        n_before_xdrop = len(sub)
        papers_before_xdrop = sub["paper_id"].nunique()
        nan_mask = sub[x_cols + ["citations"]].isna().any(axis=1)
        if nan_mask.any():
            # 报告每列各有多少 NaN, 方便定位
            na_per_col = sub[x_cols + ["citations"]].isna().sum()
            na_per_col = na_per_col[na_per_col > 0]
            print(f"  [DIAG][{tgt}] STEP 5: X-NaN by column:")
            for c, n in na_per_col.items():
                print(f"           {c:<25s} : {int(n):>8,} NaN rows")
        sub = sub.dropna(subset=x_cols + ["citations"])
        n_after_xdrop = len(sub)
        papers_after_xdrop = sub["paper_id"].nunique()
        print(f"    [{tgt}] STEP 5: drop X/y NaN rows         "
              f"rows={n_after_xdrop:,} "
              f"(Δ -{n_before_xdrop - n_after_xdrop:,})  "
              f"papers={papers_after_xdrop:,} "
              f"(Δ -{papers_before_xdrop - papers_after_xdrop:,})")

        sub[x_cols] = sub[x_cols].astype(np.float64)

        # 收集诊断结果
        diagnostic_rows.append({
            "discipline":            tgt,
            "raw_rows":              n_raw_rows,
            "raw_papers":            n_raw_papers,
            "after_panel_rows":      n_after_panel,
            "after_panel_papers":    n_papers_after_panel,
            "after_X_dropna_rows":   n_after_xdrop,
            "after_X_dropna_papers": papers_after_xdrop,
            "row_loss_pct": (
                100.0 * (1 - n_after_xdrop / n_raw_rows) if n_raw_rows else 100.0
            ),
            "note": "",
        })

        result = fit_re_tobit(
            sub, y_col="citations", x_cols=x_cols,
            id_col="paper_id", core_vars=core_vars,
            discipline=tgt, n_gh=n_gh, verbose=True,
        )

        formatted = format_result(result, show_year_dummies=show_year_dummies)
        safe_name = re.sub(r"\W+", "_", tgt)
        formatted.to_csv(
            os.path.join(out_dir, f"tobit_{safe_name}.csv"),
            index=False,
        )
        print("\n  ---- formatted result ----")
        print(formatted.to_string(index=False))

        all_results.append(result)

    if all_results:
        wide = stack_table3(all_results, show_year_dummies=show_year_dummies)
        wide_path = os.path.join(out_dir, "table3_replicated.csv")
        wide.to_csv(wide_path, index=False)
        print(f"\n[done] Table 3 saved to: {wide_path}\n")
        print(wide.to_string(index=False))

    # ---- 跨学科的诊断汇总表 ----
    if diagnostic_rows:
        diag_df = pd.DataFrame(diagnostic_rows)
        diag_path = os.path.join(out_dir, "data_loss_diagnostic.csv")
        diag_df.to_csv(diag_path, index=False)
        print(f"\n{'='*60}")
        print("DATA LOSS DIAGNOSTIC  (按学科逐步丢失统计)")
        print(f"{'='*60}")
        with pd.option_context("display.max_columns", None,
                               "display.width", 200,
                               "display.float_format", "{:.2f}".format):
            print(diag_df.to_string(index=False))
        print(f"\n[diag saved] {diag_path}")
        tot_raw = diag_df["raw_rows"].sum()
        tot_final = diag_df["after_X_dropna_rows"].sum()
        print(f"\n[TOTAL across kept disciplines]")
        print(f"  raw rows           : {tot_raw:>12,}")
        print(f"  rows used in model : {tot_final:>12,}")
        print(f"  loss               : {tot_raw - tot_final:>12,}  "
              f"({100*(1-tot_final/tot_raw):.1f}%)")
    return all_results


# ============================================================
# 6. CLI
# ============================================================
if __name__ == "__main__":
    csv_path = "../data/tobit2_total_cut2017_2021_cita_true.csv"

    DISCIPLINES = [
        "Mathematics", "Physics", "Computer Science",
        "Medicine", "Chemistry", "Environmental Science",
    ]

    run_by_discipline(
        csv_path=csv_path,
        disciplines=DISCIPLINES,
        out_dir="./tobit_results",
        pub_year_min=2017,   # 论文里出版年份下限
        pub_year_max=2021,   # 论文里出版年份上限 (cutoff)
        obs_year_max=2024,   # 观测窗口结束年份 (全部保留, 不被砍)
        min_years=3,         # 每篇 paper 至少 3 年观测
        n_gh=12,
        show_year_dummies=False,
    )

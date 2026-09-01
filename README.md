# Funding Is Not a Uniform Quality Signal

Anonymous code and figure repository for the WSDM 2027 submission
**"Funding Is Not a Uniform Quality Signal: A Web-Scale Causal Audit of a Standard Feature in Citation Prediction."**

The repository contains the full pipeline from the raw OpenAlex snapshot to every
table and figure in the paper, plus the frozen outputs that back the reported numbers.

## Repository layout

| Directory | Contents | Paper artifacts |
|---|---|---|
| `pipeline/` | Raw OpenAlex dump → filtered corpus → panel dataset | Tables 1–2, panel CSV |
| `baselines/` | Five model specifications (OLS, NB, Pooled Tobit, Static RE Tobit, Dynamic RE Tobit) and the comparison runner | Tables 3 & 5 |
| `psm/` | Propensity-score matching + DRE re-estimation on matched samples | Table 6 |
| `forecast/` | Out-of-time forecasting (train 2017–21 → test 2022–24) + 80/20×5 resampling robustness | Table 7 |
| `validation/` | Parameter-recovery simulation and full- vs. diagonal-Hessian SE diagnostics | Sec. on estimation validity |
| `figures/` | Figure sources and final rendered figures | Figures 1–2, appendix B1/B2 |
| `results/` | Frozen forecast outputs and a single workbook with the four main paper tables | Tables 3/5/6/7 |
| `data/` | Input placeholder (see `data/README.md`) + the manually curated top-20% journal list | — |

## Environment

Python ≥ 3.10. Install dependencies:

```
pip install -r requirements.txt
```

## Reproduction guide

### 1. Data pipeline (`pipeline/`)

Raw input: the OpenAlex works snapshot as JSON Lines (`data/works.txt`, ~180 GB
full snapshot; see `data/README.md`). Run in order:

1. `1_filter_works_streaming.py` — stream-filter works to the target disciplines → `data/filter_works.json`
2. `2_summary_statistics_all.py` — corpus summary statistics (**Table 1**)
3. `3_journal_citation_stats.py` — per-journal citation/publication counts (basis for the journal screen)
4. `4_select_top20_journals.py` — keep works in the manually curated top-20% journals (`data/top20_journals_manual.xlsx`, minimum 20 journals per field) → `data/filter_works_top_20.json`
5. `5_summary_statistics_filtered.py` — filtered-corpus statistics (**Table 2**)
6. `6_build_panel.py` — build the paper-year citation panel → `data/tobit2_total_cut2017_2021_cita_true.csv` (432,171 papers, ~2.5M paper-year observations)

### 2. Model comparison (`baselines/`) — Tables 3 & 5

```
cd baselines && python run_comparison.py
```

`models.py` implements all five specifications. The Dynamic RE Tobit (Wooldridge
initial-conditions) likelihood uses Gauss–Hermite quadrature; standard errors come
from the observed information matrix (full numerical Hessian over the core
parameters); estimation uses multi-start optimization to avoid a σ_u-collapse
local optimum. Outputs are written to `baselines/comparison_results/` (frozen
copies of the runs behind the paper are committed there).

### 3. Propensity-score matching (`psm/`) — Table 6

```
cd psm && python run_psm.py
```

1-NN matching without replacement on the logit propensity score, caliper = 0.05
SD of the logit PS, followed by DRE re-estimation on the matched sample.
Outputs (balance diagnostics, matched pairs, coefficient comparisons) are in
`psm/psm_results/`.

### 4. Out-of-time forecasting (`forecast/`) — Table 7

```
cd forecast && python run_forecast.py            # single full-sample run
cd forecast && python run_forecast_robustness.py # 80/20 x 5 resampling
```

Outputs go to `results/`.

### 5. Estimation validity checks (`validation/`)

- `sim_validate.py` — parameter-recovery simulation for the DRE Tobit (10 seeds); results frozen in `sim_recovery.csv` / `sim_recovery_B.csv`
- `se_check.py` — diagonal- vs. full-Hessian SE comparison on real data (summary in `SE_comparison_summary.txt`)
- `dre_tobit_standalone.py` — standalone DRE Tobit implementation loaded by `se_check.py`

### 6. Figures (`figures/`)

| File | Paper figure | Source |
|---|---|---|
| `framework.pdf` | Fig. 1 (study design overview) | drawn manually (final PDF committed) |
| `fund_and_nofund.png` | Fig. 2 (annual average citations by funding status, six disciplines) | `compute_fund_nofund_stats.py` → `draw_fund_nofund.py` |
| `B1_specification_ablation.{pdf,png}`, `B1_ablation_all_disciplines.{pdf,png}` | specification ablation (supplementary) | `make_B1_B2.py`, `make_B1_all.py` |
| `B2_covariate_balance.{pdf,png}` | PSM covariate balance Love plot (supplementary) | `make_B1_B2.py` |

### Frozen results

- `results/paper_tables.xlsx` — the four main paper tables (Tables 3/5/6/7) in one workbook, regenerated from the committed outputs
- `baselines/comparison_results/`, `psm/psm_results/`, `results/experiment3_forecast*` — raw per-discipline outputs of the authoritative runs

## Notes

- Raw OpenAlex data are not redistributed here for size reasons; the snapshot is
  openly available (CC0) from OpenAlex. `data/README.md` documents exactly which
  files the pipeline expects.
- The DRE likelihood surface contains a σ_u-collapse local optimum; all reported
  estimates take the highest-likelihood solution across multiple starting points
  (see `baselines/models.py` and `validation/`).

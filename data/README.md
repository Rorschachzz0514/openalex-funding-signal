# Data directory

Large raw/derived data files are **not** committed. The pipeline expects and
produces the following files in this directory:

| File | Role | How to obtain |
|---|---|---|
| `works.txt` | Raw OpenAlex works snapshot, JSON Lines (one work per line) | Download the OpenAlex snapshot (CC0): https://docs.openalex.org/download-all-data/openalex-snapshot — concatenate the `works` part files |
| `filter_works.json` | Discipline-filtered corpus (JSONL) | `pipeline/1_filter_works_streaming.py` |
| `filter_works_top_20.json` | Corpus restricted to top-20% journals (JSONL) | `pipeline/4_select_top20_journals.py` |
| `top20_journals_manual.xlsx` | Manually curated top-20% journal list per discipline (min. 20 journals per field) | **committed** |
| `statistics_by_subjects.csv` | Table 1 source | `pipeline/2_summary_statistics_all.py` |
| `7_subjects_statistics.xlsx` | Table 2 source | `pipeline/5_summary_statistics_filtered.py` |
| `6_draw_subjects.pkl` | Per-discipline fund/no-fund citation averages (Fig. 2 input) | `figures/compute_fund_nofund_stats.py` |
| `tobit2_total_cut2017_2021_cita_true.csv` | Main paper-year panel (432,171 papers / ~2.5M rows) used by all models | `pipeline/6_build_panel.py` |

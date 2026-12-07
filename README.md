# 🌾 Rice Price Prediction – ML Pipeline

Forecasting **monthly wholesale rice prices in Cebu** with three machine-learning
models — **Random Forest**, **XGBoost** and **HADT** — benchmarked against a
**naive persistence baseline** ("this month's price = last month's price").

> **Headline finding (Dec 2026):** on the 38-month test set the models are
> statistically indistinguishable from the naive baseline, and they do not show
> reliable skill at calling the *direction* of the next price move. See
> [Results](#results-final-run) and [Limitations](#limitations-and-honest-caveats).

---

## Project Structure

```
rice-price-prediction/
│
├── data/
│   ├── raw/                        ← raw source files (see "Raw Data Sources")
│   │   ├── Price Data/
│   │   │   ├── psa_wholesale_rice_prices_cebu.csv   (used)
│   │   │   └── wfp_food_prices_phl.csv              (legacy, not used by the merge)
│   │   ├── Rice Factors Data/
│   │   │   ├── PALAY_PRODUCTION_quarterly.csv
│   │   │   ├── RICE_STOCK_INVENTORY_monthly.csv
│   │   │   ├── RICE_INFLATION_CEBU_monthly.csv
│   │   │   ├── FERTILIZER_PRICES_monthly.csv        (loaded, dropped before modelling)
│   │   │   ├── YIELD_bi-annual.csv                  (loaded, dropped before modelling)
│   │   │   └── RICE_AREA_bi-annual.csv              (loaded, dropped before modelling)
│   │   └── Weather Data/
│   │       ├── open_meteo_daily_2010_2026.csv
│   │       ├── Mactan Monthly Data.csv              (humidity/wind, dropped before modelling)
│   │       └── open_meteo_forecast_next_month.csv   (not referenced by the code)
│   ├── processed/                  ← auto-generated: merged_dataset.csv
│   └── final/                      ← auto-generated: train/test splits + scalers
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_preprocessing.ipynb
│
├── src/
│   ├── data/
│   │   ├── load_data.py            – loaders for every raw source
│   │   ├── merge_data.py           – joins all sources on (year, month)
│   │   └── preprocess.py           – interpolation, imputation, feature selection,
│   │                                 lags, scaling, chronological 80/20 split
│   ├── models/
│   │   ├── train_rf.py             – Random Forest + RandomizedSearchCV
│   │   ├── train_xgb.py            – XGBoost + early stopping
│   │   ├── train_hadt.py           – Hybrid Association Decision Tree
│   │   └── pipeline.py             – unified trainer (RF, XGB, HADT, naive baseline)
│   ├── evaluation/
│   │   ├── metrics.py              – MAE, RMSE, MAPE, ME
│   │   ├── statistical_tests.py    – Diebold-Mariano + Model Confidence Set
│   │   ├── evaluate.py             – evaluation, SHAP (plain + grouped), directional accuracy
│   │   └── report.py               – dashboard + narrative summary
│   ├── analysis/eda.py
│   └── utils/helpers.py            – logger, model persistence, seed fixing
│
├── scripts/
│   └── run_experiment_sweep.py     – 3 price grades × outliers kept/removed
├── models/                         ← saved model files
├── results/                        ← per-target / per-variant outputs
├── tableau_public_tables/          ← CSVs for the Tableau Public dashboard
├── tableau_dashboard_mockup.html   ← design mockup only (not a Tableau workbook)
├── main.py                         ← entry point
└── requirements.txt
```

> The **LSTM was removed** from the final comparison: it failed to learn from
> ~150 monthly observations, and its code is no longer part of the pipeline.

---

## Raw Data Sources

| File | Source | Coverage | Used in final model? |
|------|--------|----------|----------------------|
| `psa_wholesale_rice_prices_cebu.csv` | PSA OpenStat ("Cereals: Wholesale Selling Prices of Agricultural Commodities", Cebu) | Monthly, Jan 2011 – Jul 2026; classes: premium, regular milled, special, well milled | **Target.** Premium, regular milled and well milled are modelled; *special* is not (observed in only 55 of 187 months) |
| `PALAY_PRODUCTION_quarterly.csv` | PSA OpenStat | Cebu, quarterly, 1987 – Q3 2026 | ✅ `palay_production_mt` |
| `RICE_STOCK_INVENTORY_monthly.csv` | PSA OpenStat | National total rice stock | ✅ `rice_stock_total_mt` |
| `RICE_INFLATION_CEBU_monthly.csv` | Ricelytics (DA-PhilRice), from PSA CPI for Cebu | Monthly | ✅ one-month-lagged versions only |
| `open_meteo_daily_2010_2026.csv` | Open-Meteo historical API | Daily → monthly aggregates | ✅ rainfall, rain hours, tmax, tmin |
| `Mactan Monthly Data.csv` | PAGASA Mactan station | Humidity & wind, 2015–2024 only | ❌ too sparse |
| `FERTILIZER_PRICES_monthly.csv` | FPA bulletins (Cebu) | From Jan 2021 | ❌ near-zero SHAP; ~82 % of training values imputed |
| `YIELD_bi-annual.csv` | PRiSM (PhilRice), Region VII | From 2018 | ❌ weak SHAP, sparse |
| `RICE_AREA_bi-annual.csv` | PRiSM (PhilRice), Region VII | From 2018 | ❌ weak SHAP, sparse |
| `wfp_food_prices_phl.csv` | WFP / HDX | Retail prices | ❌ legacy, not used |

**Palay production notes**
- Quarterly values are repeated across the three months of the quarter (not divided by 3).
- The loader sums the *Irrigated*, *Rainfed* **and** the *Palay* (total) rows, so
  `palay_production_mt` is **exactly 2 × the PSA total**. The scaler standardises
  the column, so model results are unaffected, but any chart or table quoting
  tonnes should use the corrected value (use only the *Palay* row).
- 2026 Q1–Q3 were added in Dec 2026 (Q4 is blank). Before that, Jan–Jul 2026 were
  median-imputed.

---

## Setup

```bash
# 1. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

Dependencies: numpy, pandas, scikit-learn, scipy, xgboost, shap, matplotlib, joblib.

---

## Running the Pipeline

```bash
# Interactive menu (default mode)
python main.py

# Full pipeline: merge → preprocess → train → evaluate → report
python main.py --mode full

# Faster development run (no tuning, no SHAP)
python main.py --mode full --no-tune --no-shap

# Pick a target price class
python main.py --mode full --target price_well_milled

# Re-merge after updating a raw file (needed after editing any raw CSV!)
python main.py --mode full --force-merge

# Evaluation only (uses saved models)
python main.py --mode eval-only

# 3 price grades × outliers kept/removed → results/experiment_sweep_summary.csv
python scripts/run_experiment_sweep.py
```

> `main.py` reuses the existing `data/processed/merged_dataset.csv` unless you pass
> `--force-merge`. `scripts/run_experiment_sweep.py` always rebuilds it.
> **Never hand-edit `merged_dataset.csv`** — edit the raw file instead.

### CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `tui` | `tui`, `status`, `merge`, `preprocess`, `eda`, `train`, `evaluate`, `report`, `full`, `forecast`, `eval-only` |
| `--target` | `price_regular_milled` | Target price column |
| `--no-tune` | off | Skip RandomizedSearchCV |
| `--no-shap` | off | Skip SHAP analysis |
| `--n-iter` | 20 | RandomizedSearchCV iterations |
| `--force-merge` | off | Re-merge raw data even if the CSV exists |
| `--force-preprocess` | off | Rebuild preprocessing instead of using the cache |
| `--reuse-cache` | off | Prefer cached merged/preprocessed artefacts |
| `--remove-outliers` | off | Remove IQR outliers from the **training** split only (outputs go to `outliers_removed/`) |
| `--seed` | 42 | Global random seed |

### Available targets

`price_regular_milled` *(default)*, `price_well_milled`, `price_premium`.

---

## Method Summary

- **Target construction.** Models are trained on the **monthly price change**
  (this month − last month). The predicted price is `last known price + predicted change`,
  so all reported errors are in ₱/kg of price level.
- **Split.** Chronological 80/20, no shuffling: 148 training months
  (Feb 2011 – May 2023) and 38 test months (Jun 2023 – Jul 2026).
  Imputers and scalers are fitted on the training set only.
- **Missing values.** Price gaps of ≤ 5 consecutive months are linearly interpolated;
  remaining feature gaps are median-imputed (training-set median).
- **Outliers.** Examined with the IQR rule but **kept** in the main run
  (removing them worsened results on this small sample). A variant with
  training-set outliers removed is also run in the sweep.
- **Tuning.** `RandomizedSearchCV` (20 candidates) with 5 time-series folds, fixed seeds.
- **Baseline.** Naive persistence (`ŷ_t = y_{t−1}`), evaluated on the same test months.

---

## Final Feature Set (13 features)

All models use the same 13 features. Importance = average share of each model's
total mean-|SHAP| across RF, XGB and HADT (final run).

| Feature | Avg. share | Why it is kept |
|---|---|---|
| `palay_production_mt` | 19 % | Supply-side driver; top feature |
| `own_price_lag3` | 17 % | Recent price history (see note below) |
| `rice_inflation_lag1` | 10 % | CPI market signal, lagged so it is known at forecast time |
| `rice_contribution_lag1` | 8.6 % | Same reasoning |
| `rice_stock_total_mt` | 7.1 % | National supply stock |
| `headline_inflation_lag1` | 7.0 % | General price-level context, lagged |
| `own_price_lag2` | 6.7 % | Recent price history |
| `own_price_roll3` | 6.1 % | Mean of lag1–lag3 (redundant with them) |
| `tmax` | 6.0 % | Climate (within study scope) |
| `own_price_lag1` | 4.3 % | Last month's price — the baseline the change is predicted from |
| `tmin` | 3.8 % | Climate |
| `rainfall` | 2.3 % | Climate; weakest, but within scope and used by RF/XGB |
| `rain_hours` | 2.1 % | Climate |

**Note on the price lags.** `own_price_lag1`, `lag2`, `lag3` and `roll3` are
93–98 % correlated, so SHAP splits credit among them arbitrarily — `lag3` topping
the charts is mostly this effect. Removing `lag3` shifted 56–91 % of its SHAP to
the other lags and changed MAE by ≤ 0.01 ₱/kg. Report them as one group
(`recent_price_history`, see grouped SHAP output below).

### Features dropped and why

Defined in `select_features_and_target()` in `src/data/preprocess.py`.

| Dropped | Reason |
|---|---|
| `year`, `month` | Identifiers |
| Other price grades | Move almost one-for-one with the target (leakage) |
| `own_price_delta` | It *is* the target. Leaving it in gave MAE ≈ 0.7 — leakage, not skill |
| Same-month `headline_inflation`, `rice_inflation`, `rice_contribution` | Computed from that month's price; only the `_lag1` versions are kept |
| `fert_urea_granular` | < 20 % coverage (auto-dropped) |
| Six fertilizer columns (`fert_urea_prilled`, `fert_ammosul`, `fert_complete`, `fert_ammophos`, `fert_mop`, `fert_dap`) | Near-zero SHAP in all models (0.2–0.6 % share); only available from 2021, so ~82 % of training values are imputed. Dropping them changed MAE by ≤ 0.004 |
| `avg_yield_ton_per_ha`, `rice_area_ha` | Weakest non-fertilizer features; PRiSM data only from 2018 (~51 % coverage, expanded from semesters). Adding each back changed MAE by ≤ ±0.01 |
| `tmean` | 0.987 correlated with (tmax + tmin) / 2 — redundant |
| `soil_moisture` | Only candidate that hurt all three models when added back alone (XGB +0.041, HADT +0.017, RF +0.006 MAE). Ranked #1 in XGB SHAP when included yet worsened test accuracy, suggesting it fits the training period without generalising (possibly a trend proxy — untested) |
| `rh`, `wind_speed` | Mactan station data ends Dec 2024, so ~50 % of test months would be a constant median; effects mixed or negligible |

> **Caution on fertilizer.** Its low SHAP largely reflects *missing data*, not
> proof that fertilizer prices don't matter. Word it that way in the thesis.

---

## Results (final run)

Regular-milled rice, outliers kept, 13 features, 38 test months.

| Model | MAE (₱/kg) | RMSE | MAPE | ME |
|---|---|---|---|---|
| RF | 1.799 | 2.837 | 4.19 % | 0.222 |
| XGB | 1.788 | 2.839 | 4.16 % | 0.166 |
| HADT | 1.901 | 2.861 | 4.37 % | 0.503 |
| **Naive** | **1.808** | **2.847** | **4.22 %** | 0.123 |

- Models beat naive by only ~0.5–1.1 % in MAE; HADT is worse than naive.
- **Diebold-Mariano:** no pairwise comparison is significant (p = 0.75–0.91),
  including each model vs naive.
- **Model Confidence Set:** nobody eliminated — naive stays in the best set.
- Feature pruning (21 → 13 features) and the 2026 palay update changed MAE by
  ≤ 0.004 — a tie. The pruned model is kept for simplicity and a defensible rule.
- Same picture for **well milled** and **premium**, and with outliers removed
  (`results/experiment_sweep_summary.csv`): the MCS retains all four models in
  every case.

### Directional accuracy (new metric)

Share of months where the model correctly calls whether the price went **up or
down**. The reference price is the naive model's prediction (last month's price),
so no pipeline change is needed. Months with exactly zero change are skipped; a
second row restricts to moves larger than ₱0.50.

| Model (regular milled, 38 months) | Hits | Hit rate | 95 % range | p vs 50 % |
|---|---|---|---|---|
| RF | 25 | 65.8 % | 49.9–78.8 | 0.073 |
| XGB | 23 | 60.5 % | 44.7–74.4 | 0.256 |
| HADT | 27 | 71.1 % | 55.2–83.0 | 0.014 |
| Majority guess (always "down") | — | 55.3 % | | |
| Momentum rule ("same direction as last month") | — | 81.1 % | | |

Columns written to `directional_accuracy.csv`: `hit_rate_pct`, Wilson 95 % CI,
exact binomial `p_value_vs_50`, `majority_direction` / `majority_guess_pct`
(the best constant guess), and `momentum_pct`.

How to read it:
- HADT's 71 % is nominally significant but did not repeat on premium (54 %) and
  loses significance for moves > ₱0.50. With several models, grades and thresholds
  tested, one nominal pass is expected by chance.
- The momentum rule beats every model. It scored ~62 % over the training years but
  81–86 % in the test window, which is unusually trending.
- **Conclusion: directional skill was not demonstrated.**

---

## Outputs

Per run, under `results/<target>/<outliers_kept|outliers_removed>/`:

| Path | Contents |
|------|----------|
| `metrics.csv` | MAE / RMSE / MAPE / ME per model |
| `dm_tests.csv` | Pairwise Diebold-Mariano results |
| `evaluation_results.json` | All metrics, MCS output, directional accuracy |
| `directional_accuracy.csv` | Up/down hit rates, CIs, p-values, baselines |
| `plots/` | Actual vs predicted, time series, metric bar charts |
| `shap/shap_<model>.png`, `shap_dependence_<model>.png` | SHAP bar and dependence plots (all features shown) |
| `shap/shap_<model>_grouped.png` | SHAP with the four price-lag columns collapsed into `recent_price_history` |
| `shap/shap_importances.csv` | Mean-|SHAP| per feature per model |
| `shap/shap_importances_grouped.csv` | Same, with grouped features |
| `report/` | Evaluation dashboard + narrative summary |

Other: `data/processed/merged_dataset.csv`, `data/final/*` (splits, scalers),
`models/*` (saved models, canonical run only), `results/experiment_sweep_summary.csv`.

---

## Model Details

### Random Forest / XGBoost
Tuned with `RandomizedSearchCV` over time-series folds; XGBoost uses early stopping.

### HADT (Hybrid Association Decision Tree)
Two-stage hybrid (`src/models/train_hadt.py`):
1. **Stage 1** – mutual-information scores weight each feature (association-rule analogue).
2. **Stage 2** – `AdaBoostRegressor` over decision-tree base learners on the weighted matrix.

### SHAP
- RF and XGB: exact `TreeExplainer`.
- HADT: model-agnostic `KernelExplainer` on the first 40 training rows with
  100 samples — **approximate**. Tests with more samples and spread-out rows gave
  nearly the same ranking; HADT genuinely relies on ~6 features and ignores the rest.
- SHAP values are in ₱/kg of *price change*. The largest are ~0.04–0.07 against a
  monthly price-change standard deviation of ~₱1.44, so the features add little.
- Grouped SHAP **sums signed SHAP values per row before taking absolute values**
  (SHAP is additive). Summing each member's mean-|SHAP| would overstate a group.

---

## Statistical Model Selection

1. **Diebold-Mariano test** – pairwise significance with Newey-West HAC variance and
   the Harvey-Leybourne-Newbold small-sample correction.
2. **Model Confidence Set (MCS)** – bootstrap range statistic (α = 0.10); iteratively
   eliminates the worst model until the survivors are statistically equivalent.

---

## Forecasting

`--mode forecast` uses `generate_recursive_forecast()` in `main.py`: a walk-forward
forecast in which each month's prediction feeds the next. Future values of the
other features are filled with seasonal (same-calendar-month) medians of the
historical data, so the forecast is only as informative as the models themselves
(see Results — roughly "last price carried forward").

---

## Limitations and Honest Caveats

- **Small test set.** 38 months gives the statistical tests little power. "No
  evidence the models beat naive" is not the same as "proven equal."
- **Wholesale, not farmgate.** Wholesale prices are a market-level indicator, not
  the price farmers receive for palay.
- **Sparse predictors.** Fertilizer, yield, area, humidity and wind had too little
  coverage to evaluate fairly.
- **Hand-picked structural drops.** Leakage guards are hardcoded; only
  yield/area/fertilizer drops were checked with before/after runs.
- **Test window is unusually trending**, which inflates the momentum baseline.
- **Not yet done:** rolling-origin (expanding-window) validation, which would roughly
  double the number of scored months; the momentum rule as a formal fifth baseline.
- `tableau_public_tables/` was built from an earlier run (before the feature
  pruning and palay update). **Rebuild it from the latest `results/`** before
  publishing; the original builder script is not in the repo.

---

## Reproducibility

All seeds are fixed via `--seed` (numpy, Python `random`); default 42. XGBoost
results can differ in the second or third decimal across library versions
(RF, HADT and naive reproduced exactly across two environments).

*Last updated: December 2026.*
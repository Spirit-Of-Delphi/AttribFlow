# AttribFlow — Privacy-Preserving Ad Conversion Measurement & Unbiased Attribution Modeling

**AttribFlow** is an end-to-end ad measurement, causal debiasing, and low-latency serving pipeline built on **2,000,000 real ad events** from the [Criteo Attribution Modeling for Bidding](https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/) dataset.

It mirrors the architecture of modern **Privacy-Centric Measurement (PCM)** systems under cookie deprecation / ATT / ITP signal loss:
- **Apache Beam** → Distributed batch ETL, user-level journey reconstruction, deduplication, and reproducible privacy masking
- **DuckDB SQL** → Analytical warehouse diagnostics on balanced Parquet shards
- **LightGBM + PyTorch + Cross-Fitted Chernozhukov DML** → Unbiased conversion modeling under user-sticky Missing-At-Random (MAR) signal loss, plus a **cross-fitted true MNAR** 7-day Safari ITP stress test
- **ONNX Runtime** → Standalone raw-event CPU inference benchmarked via **interleaved isolated subprocesses** against trained PyTorch weights

---

## Problem Statement & Experimental Setup

When third-party cookies and mobile ad IDs (IDFA) are deprecated, ad platforms lose deterministic conversion observation for a non-random subset of users. Naive scaling of observed conversions introduces systematic bias because observable and unobservable users differ in intent, browser/device context, and bidding cost.

### Rigorous Ground-Truth Evaluation Protocol
1. **Deduplicated, Attributed Target (`is_unique_attributed`):** Raw Criteo logs repeat `conversion=1` across every click sharing a `conversion_id` (43.6% multi-counting inflation: `96,427` raw rows → `69,008` unique purchases) and include organic unattributed conversions (`attribution=0`, 44.6%). All models predict **last-click deduplicated Criteo-attributed conversions** (`37,467` true attributed conversions across `698,551` clicks; `1,301,449` view-through impressions have `0` attributed conversions).
2. **User-Sticky MAR Privacy Masking & User-Level Propensity:** Every user (`uid`, ~1.32M unique users) is deterministically assigned `is_observed ∈ {0, 1}` via `BLAKE2b` hashing with observation probability bounded in `[0.15, 0.92]` computed strictly from observed user-entry covariates (`user_first_cat1`, `user_first_cat3`, `user_first_cost`, `user_first_click`, `user_first_had_prior_click`).
   - **Zero User Leakage Verified:** `0` leaked `uid`s and `0` leaked same-`uid` `conversion_id`s across observed/hidden splits (`34` raw Criteo cross-`uid` cookie resets audited separately); all 5 DML folds and 80/20 train/validation splits are strictly grouped by `uid`.
   - **User-Deduplicated Propensity:** Propensity $\hat{e}^{(-k)}(X_{\text{user}})$ is fit on 1 deduplicated row per `uid` inside each shared DML fold (`within-uid range = 0.0000`, `ROC-AUC = 0.7049`, `MAE = 0.0286`, Kish `N_eff = 286,779 / 335,366 (85.5%)`).
   - **Simulated Signal Loss Disclosure:** Criteo logs do not contain native ATT/consent flags; the `51.99%` hidden click mask (`335,366` observed / `363,185` hidden clicks) is a reproducible, covariate-driven **MAR** simulation (`True CVR = 5.36%` vs. `Observed CVR = 6.20%`).
3. **Cross-Fitted True MNAR Stress Test (Safari 7-Day ITP):** Independently of the MAR mask, we simulate browser 7-day cookie expiry (`conversion_lag > 7 days`) on a realistic `25.47%` click slice (`first_cat3` mod 4), censoring `2,355` attributed conversions (`26.37%` within the Safari slice; `6.29%` overall) based on unobserved conversion delay.

---

## Key Diagnostics (DuckDB SQL on 2M Events)

| Diagnostic | Verified Finding |
| :--- | :--- |
| **Parquet Shard Balance** | 4 exact balanced shards (`500,000` rows each = `2,000,000` total) |
| **Cross-Split Leakage Audit** | `0` leaked `uid`s · `0` leaked same-`uid` `conversion_id`s (`34` raw Criteo cross-`uid` cookie resets) |
| **Click-Through vs. View-Through** | `698,551` clicks (`37,467` unique attributed conversions; `5.36%` true CVR vs. `6.20%` observed CVR); `1,301,449` view-throughs (`0` conversions) |
| **Deduplicated Conversion Lag** | Median `1.55 hrs` · p75 `144.35 hrs` (6.0d) · p90 `387.31 hrs` (16.1d) · p99 `679.05 hrs` (28.3d) |
| **Safari 7-Day ITP Slice** | `25.47%` click share (`8,929` attributed conversions) · `2,355` censored (`26.37%` within Safari, `6.29%` overall) |
| **Click-Only Multi-Touch Funnel** | `4.80%` (1st touch) → `6.00%` (2nd) → `7.12%` (3–5) → `7.16%` (6+ touches; `1.49×` pure click lift) |

---

## 9-Way Modeling & Causal Debiasing Results

All methods are evaluated on recovering total unique Criteo-attributed conversions (`True Total = 37,467`, `True Hidden = 16,682`) across all `669` clicked campaigns, with 95% campaign-cluster bootstrap CIs and unified 10-bin quantile ECE.

| Method | Est. Total | Total Bias (95% Cluster CI) | Hidden Bias | Per-Camp WAPE | Camp RMSE | Hid LogLoss | Hid PR-AUC | Hid ROC-AUC | Hid ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Per-Camp Naive Scaling | `40,376.0` | `+7.76% [+5.57%, +9.82%]` | `+17.44%` | `12.42%` | `23.02` | `0.1613` | `0.2168` | `0.7643` | `0.0094` |
| 2. Global Naive Scaling | `43,294.1` | `+15.55% [+5.54%, +29.17%]` | `+34.93%` | `43.70%` | `64.47` | `0.1888` | `0.0459` | `0.5000` | `0.0160` |
| 3. Pure IPW (Horvitz-Thompson) | `37,380.1` | `-0.23% [-1.28%, +0.71%]` | `-0.52%` | `8.24%` | `8.10` | — | — | — | — |
| **4. Pure IPW (Camp. Hajek)** | `37,399.0` | **`-0.18% [-1.30%, +0.90%]`** | **`-0.41%`** | `7.85%` | `8.19` | — | — | — | — |
| **5. Unweighted LightGBM** | `37,117.1` | `-0.93% [-1.93%, +0.08%]` | `-2.10%` | **`7.46%`** | `8.22` | **`0.1463`** | **`0.2923`** | **`0.8269`** | `0.0022` |
| 6. IPW-Weighted LightGBM | `37,199.8` | `-0.71% [-1.87%, +0.58%]` | `-1.60%` | `8.01%` | `9.46` | `0.1468` | `0.2883` | `0.8249` | `0.0026` |
| **7. Cross-Fitted DML DR**\* | `37,323.4` | `-0.38% [-1.40%, +0.57%]` | `-0.86%` | `7.63%` | **`7.37`** | — | — | — | — |
| **8. Unweighted PyTorch MLP**† | `37,265.3` | `-0.54% [-1.96%, +0.79%]` | `-1.21%` | `8.61%` | `10.17` | `0.1466` | `0.2896` | `0.8256` | `0.0027` |
| 9. IPW-Weighted PyTorch MLP | `36,950.5` | `-1.38% [-2.80%, -0.17%]` | `-3.10%` | `8.37%` | `9.57` | `0.1466` | `0.2896` | `0.8256` | **`0.0017`** |

*\*Post-hoc physical floor `max(DR, obs_y)` eliminates all `32` below-observed raw DR campaign estimates (`23` negative), improving DR to `-0.36%` bias, `7.61%` WAPE, and `7.37` RMSE.*  
*†Selected strictly via Validation LogLoss (`0.1824` vs. `0.1826`) and exported to ONNX. Using `LayerNorm` + prior-logit bias initialization eliminated BatchNorm/Dropout train-vs-eval calibration drift.*

### Exogenous Click-Volume Tiers: Pooled Bias vs. Non-Canceling Per-Campaign WAPE

Tiers are defined strictly on **exogenous total click volume** (not conversion outcomes) to prevent selection-by-outcome bias:

| Click-Volume Tier (`Camps`, `True Attr`) | Per-Camp Naive (`Bias / WAPE`) | Camp. Hajek IPW (`Bias / WAPE`) | Unw. LightGBM (`Bias / WAPE`) | IPW LightGBM (`Bias / WAPE`) | Cross-Fitted DR (`Bias / WAPE`) | Unw. PyTorch (`Bias / WAPE`) | IPW PyTorch (`Bias / WAPE`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Low-Vol (<200 clicks)** (`198`, `1,445`) | `+7.93% / 23.86%` | `+2.35% / 25.59%` | `-6.46% / 22.65%` | `-5.28% / 22.56%` | **`+1.66%`** `/ 25.91%` | `-4.95% / 20.87%` | `-6.02% / `**`20.69%`** |
| **Mid-Vol (200–1500)** (`358`, `9,752`) | `+4.47% / 14.41%` | `-0.68% / 13.82%` | `-0.28% / `**`11.72%`** | **`+0.09%`** `/ 12.35%` | `-0.71% / 13.23%` | `-1.01% / 13.52%` | `-1.59% / 13.88%` |
| **High-Vol (>1500)** (`113`, `26,270`) | `+8.98% / 11.05%` | `-0.14% / 4.66%` | `-0.87% / 5.04%` | `-0.76% / 5.60%` | `-0.37% / `**`4.54%`** | **`-0.12%`** `/ 6.11%` | `-1.05% / 5.64%` |

![Exogenous Volume Tier Comparison](results/volume_tier_comparison.png)

![Calibration Curves](results/calibration_curve.png)

### Key Takeaways & Empirical Limitations
- **40% Reduction in Advertiser-Level Error:** Compared to Per-Campaign Naive Scaling (`+7.76%` bias, `12.42%` WAPE, `23.02` RMSE), Unweighted LightGBM cuts per-campaign WAPE to **`7.46%`** (`-40%`) and Cross-Fitted DML DR cuts RMSE to **`7.37`** (`-68%`) with `-0.38%` aggregate bias (`-0.36%` floored).
- **Bias–Variance Tradeoff on Sparse Campaigns:** Cross-Fitted DML DR achieves the lowest pooled bias on Low-Vol campaigns (`+1.66%` vs. `-6.46%` LightGBM), while its IPW residual term adds per-campaign variance (`25.91%` WAPE). PyTorch's shared entity embeddings achieve the lowest Low-Vol per-campaign WAPE (`20.69%` IPW / `20.87%` Unweighted).
- **True MNAR Failure Mode (Cross-Fitted Safari 7-Day ITP Test):** When `2,355` attributed conversions (`26.37%` within the `25.47%` Safari click slice; `6.29%` overall) are censored by 7-day cookie expiry, both Standard LightGBM (`-7.46%` bias) and 5-fold Cross-Fitted DML DR (`-6.79%` bias) fail to recover them — empirically confirming MAR/IPW/DR estimators cannot identify true unobserved-delay MNAR censoring without survival/delay-feedback modeling or auxiliary aggregate labels.
- **Dataset Horizon Scope:** The 2M-row chronological slice spans `90.1` hours (`3.75` days), so early impressions are left-truncated (`38.6%` of 1st-observed clicks have `time_since_last_click >= 0`). The pipeline supports scaling cleanly to the full 16.4M-row Criteo log via `--rows`.

---

## Isolated-Subprocess CPU Serving Benchmark (PyTorch vs. ONNX Runtime)

Benchmarked on `Intel64 Family 6 Model 186 Stepping 2 (20 logical CPUs)` using trained `unweighted_pytorch_mlp` (`LayerNorm` Embedding+MLP) weights exported to ONNX (`589.2 KB`; `max abs diff = 2.38e-07` across 50,000 real clicks; standalone raw-event API verified on both in-vocabulary and `<UNK>` IDs with `5.22e-08` parity).

Each configuration runs **6 alternating isolated OS subprocess trials** per engine (thread env vars set pre-launch; parity checks isolated in a separate worker; every config achieved **`1.6%–5.1%` CV**):

| Batch Size | Threads | PyTorch Median (IQR) | ONNX Median (IQR) | PyTorch p95 | ONNX p95 | ONNX Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64` (Online) | `1` | `316,205` (`16,770`) | **`762,098`** (`19,196`) | `0.275 ms` | **`0.110 ms`** | **`2.41×`** |
| `64` (Online) | `8` | `281,208` (`6,136`) | **`700,477`** (`19,834`) | `0.317 ms` | **`0.117 ms`** | **`2.49×`** |
| `1024` (Micro-batch) | `8` | `1,530,141` (`30,677`) | **`1,901,966`** (`66,007`) | `0.853 ms` | **`0.669 ms`** | **`1.24×`** |
| `4096` (Offline) | `8` | **`2,226,930`** (`47,251`) | `2,099,403` (`52,020`) | `2.436 ms` | **`2.381 ms`** | `0.94×` |


> **Systems Note:** At online batch size (`bs=64`), pinning either runtime to `1` thread beats `8` threads in both median throughput and p95 latency (`0.110 ms` vs `0.117 ms`) because thread-pool wake-up overhead dominates sub-millisecond inference. ONNX Runtime's C++ graph execution and fused `LayerNorm` kernels eliminate Python eager dispatch overhead over 12 embedding lookups + 3 dense layers.

---

## Reproducing End-to-End

```bash
# 1. Environment setup (Python 3.12+)
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Download & slice 2M chronological Criteo rows -> data/raw/criteo_2m.tsv
python -m scripts.download_data --rows 2000000

# 3. Run Apache Beam ETL (4 balanced Parquet shards)
python -m pipeline.beam_etl

# 4. Run DuckDB SQL diagnostics & exact zero-leakage checks
python -m analysis.sql_diag

# 5. Train user-level propensity, LightGBM (Unw/IPW), 5-fold DML DR & MNAR stress test
python -m modeling.training_lgbm

# 6. Train PyTorch LayerNorm MLP (Unw/IPW), export ONNX + scaler/vocabs
python -m modeling.training_pytorch

# 7. Run unit & integration test suite (8 tests)
python -m pytest -v

# 8. Generate charts & run isolated-subprocess ONNX serving benchmark
python -m analysis.plot_results
python -m modeling.benchmark_onnx
```

---

## Repository Structure

```text
attribflow/
├── scripts/
│   └── download_data.py        # Idempotent atomic Criteo TSV streamer (Hugging Face Hub)
├── pipeline/
│   └── beam_etl.py             # Apache Beam ETL: user-grouped journeys, dedup, MAR & ITP masks
├── analysis/
│   ├── sql_diag.py             # DuckDB SQL diagnostics, zero-leakage audit, tiers & lag stats
│   └── plot_results.py         # Exogenous volume-tier & zoomed unified quantile calibration plots
├── modeling/
│   ├── training_lgbm.py        # User-level propensity, LightGBM (Unw/IPW), 5-fold DML DR & MNAR
│   ├── training_pytorch.py     # LayerNorm Embedding+MLP (Unw/IPW), ONNX export & raw preprocessor
│   └── benchmark_onnx.py       # Isolated-subprocess interleaved benchmark & raw-event parity check
├── tests/
│   └── test_pipeline.py        # 8 pytest invariants (ETL, MAR, leakage, ECE, splits, DR, ONNX API)
├── results/                    # Charts, JSON metrics
├── pyproject.toml
├── requirements.txt
└── LICENSE
```
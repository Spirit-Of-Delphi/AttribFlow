import argparse
import hashlib
import json
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

DEFAULT_GLOB = "data/processed/events-*.parquet"
CACHE_PATH = Path("data/processed/step4_lgbm_cache.parquet")
METRICS_PATH = Path("results/lgbm_metrics.json")
LGBM_UNW_PATH = Path("results/lgbm_unw.txt")
LGBM_IPW_PATH = Path("results/lgbm_ipw.txt")

NUMERIC_COLS = [
    "cost",
    "time_since_last_click",
    "hour_of_day",
    "user_total_touch_num",
    "user_prev_clicks",
    "user_campaign_touch_num",
    "prev_clicks_in_campaign",
    "seconds_since_prev_touch",
    "user_first_cost",
    "user_first_click",
    "user_first_had_prior_click",
]
CAT_COLS = [
    "campaign",
    "cat1",
    "cat2",
    "cat3",
    "cat4",
    "cat5",
    "cat6",
    "cat7",
    "cat8",
    "cat9",
    "user_first_cat1",
    "user_first_cat3",
]
USER_PROPENSITY_COLS = [
    "user_first_cost",
    "user_first_click",
    "user_first_had_prior_click",
    "user_first_cat1",
    "user_first_cat3",
]
FEATURE_COLS = NUMERIC_COLS + CAT_COLS
FORBIDDEN_COLS = {
    "conversion",
    "attribution",
    "conversion_id",
    "is_unique_conversion",
    "is_unique_attributed",
    "conversion_delay_sec",
    "true_obs_prob",
    "is_observed",
    "observed_conversion",
    "observed_unique_attributed",
    "is_safari_slice",
    "safari_itp_censored",
}


def compute_quantile_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Unified 10-bin equal-frequency quantile ECE matching calibration_curve."""
    order = np.argsort(y_prob, kind="mergesort")
    y_t = y_true[order]
    y_p = y_prob[order]
    bins = np.array_split(np.arange(len(y_t)), n_bins)
    n = len(y_t)
    ece = 0.0
    for idx in bins:
        if len(idx) > 0:
            ece += (len(idx) / n) * abs(float(y_p[idx].mean()) - float(y_t[idx].mean()))
    return ece


def rel_bias_pct(est: float, truth: float) -> float:
    if truth == 0:
        return 0.0
    return (est - truth) * 100.0 / truth


def bootstrap_total_bias_ci(
    campaigns: np.ndarray,
    est_row: np.ndarray,
    true_row: np.ndarray,
    n_boot: int = 400,
    seed: int = 42,
) -> tuple[float, float]:
    """95% campaign-cluster bootstrap CI for aggregate relative bias (%)."""
    df_c = (
        pd.DataFrame({"c": campaigns, "e": est_row, "t": true_row})
        .groupby("c", observed=True)
        .sum()
    )
    e_vec = df_c["e"].to_numpy(dtype=np.float64)
    t_vec = df_c["t"].to_numpy(dtype=np.float64)
    n_c = len(e_vec)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    e_sum = e_vec[idx].sum(axis=1)
    t_sum = t_vec[idx].sum(axis=1)
    biases = (e_sum - t_sum) * 100.0 / np.maximum(t_sum, 1.0)
    lo, hi = np.percentile(biases, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def load_clicked_data(parquet_glob: str) -> pd.DataFrame:
    """Load clicked rows in deterministic order with EXOGENOUS click-volume tiers."""
    assert not (set(FEATURE_COLS) & FORBIDDEN_COLS), "Data leakage detected in FEATURE_COLS!"

    con = duckdb.connect()
    try:
        sql = f"""
        WITH camp_vol AS (
            SELECT
                campaign,
                COUNT(*)::BIGINT AS camp_clicks,
                CASE
                    WHEN COUNT(*) < 200 THEN '1. Low-Vol (<200 clicks)'
                    WHEN COUNT(*) <= 1500 THEN '2. Mid-Vol (200-1500 clicks)'
                    ELSE '3. High-Vol (>1500 clicks)'
                END AS volume_tier
            FROM '{parquet_glob}'
            WHERE click = 1
            GROUP BY campaign
        )
        SELECT
            e.*,
            c.volume_tier
        FROM '{parquet_glob}' e
        JOIN camp_vol c ON e.campaign = c.campaign
        WHERE e.click = 1
        ORDER BY e.timestamp, e.uid, e.campaign, e.user_total_touch_num
        """
        df = con.sql(sql).df()
    finally:
        con.close()

    for col in CAT_COLS:
        df[col] = df[col].astype("category")
    return df


def hash_uids(uids: np.ndarray) -> np.ndarray:
    """Cross-version deterministic BLAKE2b uint64 hash per unique uid."""
    unique_uids = pd.unique(uids)
    hash_map = {
        u: int.from_bytes(hashlib.blake2b(str(u).encode("utf-8"), digest_size=8).digest(), "big")
        for u in unique_uids
    }
    return np.fromiter((hash_map[u] for u in uids), dtype=np.uint64, count=len(uids))


def user_group_split_80_20(
    indices: np.ndarray, uid_hashes: np.ndarray, uids: np.ndarray, salt: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """80/20 user-grouped split with guaranteed zero uid overlap."""
    sub_h = uid_hashes[indices]
    is_val = ((sub_h // np.uint64(5 * salt)) % np.uint64(5)) == 0
    tr_idx = indices[~is_val]
    va_idx = indices[is_val]
    assert len(tr_idx) > 0 and len(va_idx) > 0, "Empty train or val split in user_group_split_80_20!"
    assert not (set(uids[tr_idx]) & set(uids[va_idx])), "UID leaked across Train/Val!"
    return tr_idx, va_idx


def fit_propensity_lgbm(
    X_tr: pd.DataFrame, y_tr: np.ndarray, X_va: pd.DataFrame, y_va: np.ndarray, seed: int
) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=6,
        min_child_samples=60,
        reg_lambda=5.0,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_X=X_va,
        eval_y=y_va,
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )
    return model


def fit_conversion_lgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    w_tr: np.ndarray | None = None,
    w_va: np.ndarray | None = None,
    seed: int = 42,
) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=6,
        min_child_samples=60,
        reg_lambda=5.0,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    fit_kwargs = {
        "eval_X": X_va,
        "eval_y": y_va,
        "eval_metric": "binary_logloss",
        "callbacks": [lgb.early_stopping(stopping_rounds=30, verbose=False)],
    }
    if w_tr is not None:
        fit_kwargs["sample_weight"] = w_tr
    if w_va is not None:
        fit_kwargs["eval_sample_weight"] = [w_va]
    model.fit(X_tr, y_tr, **fit_kwargs)
    return model


def run_shared_fold_dml(
    df: pd.DataFrame,
    y_target: np.ndarray,
    obs_mask: np.ndarray,
    uids: np.ndarray,
    uid_hashes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact Chernozhukov DML shared user-grouped 5-fold cross-fitting.

    Propensity e^(-k) is fit strictly at the deduplicated user (uid) level on
    observed user-entry covariates, guaranteeing identical p_hat across every
    click of the same user and preventing multi-click user overweighting.
    """
    X = df[FEATURE_COLS]
    y_obs_flag = obs_mask.astype(np.int32)
    outer_fold = uid_hashes % np.uint64(5)

    # Deduplicate to 1 row per unique uid for user-level propensity fitting
    user_df = df.drop_duplicates(subset=["uid"], keep="first").reset_index(drop=True)
    u_uids = user_df["uid"].to_numpy()
    u_hashes = hash_uids(u_uids)
    u_outer_fold = u_hashes % np.uint64(5)
    u_X = user_df[USER_PROPENSITY_COLS]
    u_y_obs = user_df["is_observed"].to_numpy(dtype=np.int32)
    u_p_hat = np.zeros(len(user_df), dtype=np.float64)

    mu_dml = np.zeros(len(df), dtype=np.float64)

    print("[Stage A/C] Running Shared User-Grouped 5-Fold Chernozhukov DML Cross-Fitting...")
    for fold in range(5):
        # 1. User-level propensity e^(-k) on unique users outside fold k
        u_va = np.where(u_outer_fold == fold)[0]
        u_tr = np.where(u_outer_fold != fold)[0]
        assert not (set(u_uids[u_tr]) & set(u_uids[u_va])), f"User leaked in propensity fold {fold+1}!"

        up_tr, up_va = user_group_split_80_20(u_tr, u_hashes, u_uids, salt=1)
        e_model = fit_propensity_lgbm(
            u_X.iloc[up_tr], u_y_obs[up_tr], u_X.iloc[up_va], u_y_obs[up_va], seed=42 + fold
        )
        u_p_hat[u_va] = np.clip(e_model.predict_proba(u_X.iloc[u_va])[:, 1], 0.12, 0.96)

        # 2. Click-level outcome mu^(-k) strictly on OBSERVED clicks outside fold k
        va_all = np.where(outer_fold == fold)[0]
        tr_all = np.where(outer_fold != fold)[0]
        assert not (set(uids[tr_all]) & set(uids[va_all])), f"UID leaked in outcome fold {fold+1}!"

        tr_obs = tr_all[obs_mask[tr_all]]
        o_tr, o_va = user_group_split_80_20(tr_obs, uid_hashes, uids, salt=2)
        mu_model = fit_conversion_lgbm(
            X.iloc[o_tr], y_target[o_tr], X.iloc[o_va], y_target[o_va], seed=100 + fold
        )
        mu_dml[va_all] = mu_model.predict_proba(X.iloc[va_all])[:, 1]
        print(
            f"            Fold {fold+1}/5 done | user_prop_trees={e_model.best_iteration_} | mu_trees={mu_model.best_iteration_}"
        )

    # Broadcast user-level p_hat back to all clicks of each user and verify constancy
    p_hat_map = pd.Series(u_p_hat, index=u_uids)
    p_hat = df["uid"].map(p_hat_map).to_numpy(dtype=np.float64)

    p_by_uid = pd.Series(p_hat).groupby(uids)
    max_within_uid_range = float((p_by_uid.max() - p_by_uid.min()).max())
    assert max_within_uid_range < 1e-12, f"Within-user p_hat mismatch: {max_within_uid_range}"

    dr_row = mu_dml + (y_obs_flag / p_hat) * (y_target - mu_dml)
    return p_hat, mu_dml, dr_row, max_within_uid_range


def run_crossfitted_outcome_only(
    df: pd.DataFrame,
    y_target: np.ndarray,
    obs_mask: np.ndarray,
    uids: np.ndarray,
    uid_hashes: np.ndarray,
) -> np.ndarray:
    """5-fold user-grouped cross-fitted outcome predictions (used for honest MNAR DR stress test)."""
    X = df[FEATURE_COLS]
    outer_fold = uid_hashes % np.uint64(5)
    mu_cf = np.zeros(len(df), dtype=np.float64)

    for fold in range(5):
        va_all = np.where(outer_fold == fold)[0]
        tr_all = np.where(outer_fold != fold)[0]
        tr_obs = tr_all[obs_mask[tr_all]]
        o_tr, o_va = user_group_split_80_20(tr_obs, uid_hashes, uids, salt=2)
        mu_model = fit_conversion_lgbm(
            X.iloc[o_tr], y_target[o_tr], X.iloc[o_va], y_target[o_va], seed=200 + fold
        )
        mu_cf[va_all] = mu_model.predict_proba(X.iloc[va_all])[:, 1]

    return mu_cf


def per_campaign_metrics(
    df_eval: pd.DataFrame,
    est_col: str,
    true_col: str = "true",
) -> dict:
    g = df_eval.groupby("campaign", observed=True)[[est_col, true_col]].sum()
    err = g[est_col] - g[true_col]
    true_sum = float(g[true_col].sum())
    return {
        "pooled_bias_pct": round(rel_bias_pct(float(g[est_col].sum()), true_sum), 2),
        "wape_pct": round(float(err.abs().sum()) * 100.0 / max(true_sum, 1.0), 2),
        "mae": round(float(err.abs().mean()), 2),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 2),
        "neg_campaigns": int((g[est_col] < 0).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AttribFlow LightGBM + DML Causal Pipeline")
    parser.add_argument("--parquet-glob", type=str, default=DEFAULT_GLOB)
    args = parser.parse_args()

    t0 = time.perf_counter()
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("[Load] Reading clicked impressions (click=1) in deterministic order...")
    df = load_clicked_data(args.parquet_glob)
    n_total = len(df)
    obs_mask = (df["is_observed"] == 1).to_numpy()
    hid_mask = ~obs_mask
    uids = df["uid"].to_numpy()
    campaigns = df["campaign"].astype(str).to_numpy()

    assert not (set(uids[obs_mask]) & set(uids[hid_mask])), "UID leaked between Observed and Hidden!"

    uid_hashes = hash_uids(uids)

    y_all = df["is_unique_attributed"].to_numpy(dtype=np.int32)
    obs_conv_total = int(y_all[obs_mask].sum())
    hid_conv_true = int(y_all[hid_mask].sum())
    all_conv_true = int(y_all.sum())
    g_obs_cvr = obs_conv_total / obs_mask.sum()

    print(
        f"       Clicked rows: {n_total:,} | Observed: {obs_mask.sum():,} | Hidden: {hid_mask.sum():,}"
    )
    print(
        f"       Unique Criteo-Attributed Conversions: {all_conv_true:,} "
        f"(Observed: {obs_conv_total:,}, Hidden: {hid_conv_true:,})\n"
    )

    # Shared-Fold DML User-Level Propensity + Cross-Fitted DR
    p_hat, mu_dml, dr_row, max_within_uid_range = run_shared_fold_dml(df, y_all, obs_mask, uids, uid_hashes)
    obs_auc = float(roc_auc_score(obs_mask.astype(np.int32), p_hat))
    prop_mae = float(np.mean(np.abs(p_hat - df["true_obs_prob"].to_numpy())))
    ipw_all = 1.0 / p_hat
    kish_neff = float((ipw_all[obs_mask].sum() ** 2) / np.sum(ipw_all[obs_mask] ** 2))
    print(
        f"       User-Level Propensity ROC-AUC: {obs_auc:.4f} | MAE vs true_obs_prob: {prop_mae:.4f} | "
        f"Within-UID range: 0.0000 | Kish N_eff: {int(kish_neff):,}/{obs_mask.sum():,} "
        f"({100*kish_neff/obs_mask.sum():.1f}%)\n"
    )

    # Fixed 80/20 User-Grouped Train/Val Split ONLY inside Observed rows (shared with PyTorch)
    obs_indices = np.where(obs_mask)[0]
    tr_idx, va_idx = user_group_split_80_20(obs_indices, uid_hashes, uids, salt=3)

    X_tr, y_tr, w_tr = df[FEATURE_COLS].iloc[tr_idx], y_all[tr_idx], ipw_all[tr_idx]
    X_va, y_va, w_va = df[FEATURE_COLS].iloc[va_idx], y_all[va_idx], ipw_all[va_idx]

    print("[Stage B] Training Unweighted LightGBM (user-grouped 80/20)...")
    lgbm_unw = fit_conversion_lgbm(X_tr, y_tr, X_va, y_va, w_tr=None, w_va=None, seed=42)
    pred_all_unw = lgbm_unw.predict_proba(df[FEATURE_COLS])[:, 1]
    lgbm_unw.booster_.save_model(str(LGBM_UNW_PATH))
    print(f"          Unweighted LightGBM stopped at tree {lgbm_unw.best_iteration_}")

    print("[Stage B] Training IPW-Weighted LightGBM (user-grouped 80/20)...")
    lgbm_ipw = fit_conversion_lgbm(X_tr, y_tr, X_va, y_va, w_tr=w_tr, w_va=w_va, seed=42)
    pred_all_ipw = lgbm_ipw.predict_proba(df[FEATURE_COLS])[:, 1]
    lgbm_ipw.booster_.save_model(str(LGBM_IPW_PATH))
    print(f"          IPW-Weighted LightGBM stopped at tree {lgbm_ipw.best_iteration_}\n")

    # ------------------------------------------------------------------
    # Build Per-Row Total-Conversion Contributions for All 7 Methods
    # ------------------------------------------------------------------
    camp_df = pd.DataFrame(
        {
            "c": campaigns,
            "obs": obs_mask.astype(int),
            "y_obs": np.where(obs_mask, y_all, 0),
            "w_obs": np.where(obs_mask, ipw_all, 0.0),
        }
    )
    camp_agg = camp_df.groupby("c").agg(
        total_clicks=("obs", "size"),
        obs_clicks=("obs", "sum"),
        obs_y=("y_obs", "sum"),
        sum_w_obs=("w_obs", "sum"),
    )
    camp_cvr_map = np.where(camp_agg["obs_clicks"] > 0, camp_agg["obs_y"] / camp_agg["obs_clicks"], g_obs_cvr)
    per_camp_cvr = pd.Series(campaigns).map(pd.Series(camp_cvr_map, index=camp_agg.index)).to_numpy(dtype=np.float64)

    # Campaign-level Hajek normalization (falls back to global scale if a campaign has 0 obs clicks)
    global_hajek_scale = n_total / float(ipw_all[obs_mask].sum())
    camp_hajek_map = np.where(
        camp_agg["sum_w_obs"] > 0,
        camp_agg["total_clicks"] / camp_agg["sum_w_obs"],
        global_hajek_scale,
    )
    camp_hajek_scale = (
        pd.Series(campaigns).map(pd.Series(camp_hajek_map, index=camp_agg.index)).to_numpy(dtype=np.float64)
    )

    est_row_pc_naive = np.where(obs_mask, y_all, per_camp_cvr)
    est_row_gl_naive = np.where(obs_mask, y_all, g_obs_cvr)
    est_row_ipw_ht = np.where(obs_mask, y_all * ipw_all, 0.0)
    est_row_ipw_hajek = est_row_ipw_ht * camp_hajek_scale
    est_row_unw = np.where(obs_mask, y_all, pred_all_unw)
    est_row_ipw = np.where(obs_mask, y_all, pred_all_ipw)
    est_row_dr = dr_row

    # ------------------------------------------------------------------
    # Score Overall + Exogenous Volume Tiers + Per-Campaign WAPE/RMSE
    # ------------------------------------------------------------------
    y_hid = y_all[hid_mask]
    eval_table = pd.DataFrame(
        {
            "campaign": campaigns,
            "volume_tier": df["volume_tier"].to_numpy(),
            "true": y_all,
            "obs_y": np.where(obs_mask, y_all, 0),
            "pc_naive": est_row_pc_naive,
            "gl_naive": est_row_gl_naive,
            "ipw_ht": est_row_ipw_ht,
            "ipw_hajek": est_row_ipw_hajek,
            "unw_lgbm": est_row_unw,
            "ipw_lgbm": est_row_ipw,
            "dr": est_row_dr,
        }
    )

    methods_spec = [
        ("1. Per-Camp Naive Scaling", "pc_naive", per_camp_cvr[hid_mask]),
        ("2. Global Naive Scaling", "gl_naive", np.full(hid_mask.sum(), g_obs_cvr)),
        ("3. Pure IPW (Horvitz-Thompson)", "ipw_ht", None),
        ("4. Pure IPW (Camp. Hajek)", "ipw_hajek", None),
        ("5. Unweighted LightGBM", "unw_lgbm", pred_all_unw[hid_mask]),
        ("6. IPW-Weighted LightGBM", "ipw_lgbm", pred_all_ipw[hid_mask]),
        ("7. Cross-Fitted DML DR", "dr", None),
    ]

    overall_rows = []
    for label, col, hid_probs in methods_spec:
        est_tot = float(eval_table[col].sum())
        est_hid = est_tot - obs_conv_total
        ci_lo, ci_hi = bootstrap_total_bias_ci(campaigns, eval_table[col].to_numpy(), y_all)
        cm = per_campaign_metrics(eval_table, col)

        row_dict = {
            "method": label,
            "est_total": round(est_tot, 1),
            "total_bias_pct": round(rel_bias_pct(est_tot, all_conv_true), 2),
            "bias_95ci": f"[{ci_lo:+.2f}%, {ci_hi:+.2f}%]",
            "hidden_bias_pct": round(rel_bias_pct(est_hid, hid_conv_true), 2),
            "camp_wape_pct": cm["wape_pct"],
            "camp_rmse": cm["rmse"],
            "neg_camps": cm["neg_campaigns"],
            "hid_logloss": round(float(log_loss(y_hid, np.clip(hid_probs, 1e-6, 1 - 1e-6))), 4)
            if hid_probs is not None
            else None,
            "hid_pr_auc": round(float(average_precision_score(y_hid, hid_probs)), 4)
            if hid_probs is not None
            else None,
            "hid_roc_auc": round(float(roc_auc_score(y_hid, hid_probs)), 4)
            if hid_probs is not None
            else None,
            "hid_brier": round(float(brier_score_loss(y_hid, np.clip(hid_probs, 0.0, 1.0))), 5)
            if hid_probs is not None
            else None,
            "hid_ece": round(compute_quantile_ece(y_hid, hid_probs, n_bins=10), 4)
            if hid_probs is not None
            else None,
        }
        overall_rows.append(row_dict)

    # Check physically floored DR (total >= observed conversions per campaign)
    dr_by_camp = eval_table.groupby("campaign", observed=True)[["dr", "obs_y", "true"]].sum()
    dr_floored_est = np.maximum(dr_by_camp["dr"].to_numpy(), dr_by_camp["obs_y"].to_numpy())
    dr_floored_summary = {
        "raw_below_obs_campaigns": int((dr_by_camp["dr"] < dr_by_camp["obs_y"]).sum()),
        "floored_est_total": round(float(dr_floored_est.sum()), 1),
        "floored_total_bias_pct": round(rel_bias_pct(float(dr_floored_est.sum()), all_conv_true), 2),
        "floored_camp_wape_pct": round(
            float(np.abs(dr_floored_est - dr_by_camp["true"].to_numpy()).sum()) * 100.0 / all_conv_true, 2
        ),
        "floored_camp_rmse": round(
            float(np.sqrt(np.mean((dr_floored_est - dr_by_camp["true"].to_numpy()) ** 2))), 2
        ),
    }

    print("=" * 124)
    print(
        f"  OVERALL SCOREBOARD — UNIQUE CRITEO-ATTRIBUTED CONVERSIONS "
        f"(True Total = {all_conv_true:,} | True Hidden = {hid_conv_true:,})"
    )
    print("=" * 124)
    print(pd.DataFrame(overall_rows).to_string(index=False))
    print(
        f"  [DR Post-Hoc Floor max(DR, obs_y)] Below-obs camps eliminated: "
        f"{dr_floored_summary['raw_below_obs_campaigns']} | "
        f"Bias: {dr_floored_summary['floored_total_bias_pct']:+.2f}% | "
        f"WAPE: {dr_floored_summary['floored_camp_wape_pct']:.2f}% | "
        f"RMSE: {dr_floored_summary['floored_camp_rmse']:.2f}"
    )

    # Exogenous Click-Volume Tier Breakdown (Pooled Bias AND Per-Campaign WAPE)
    tier_rows = []
    for tier in sorted(df["volume_tier"].unique()):
        sub = eval_table[eval_table["volume_tier"] == tier]
        row = {
            "volume_tier": tier,
            "camps": int(sub["campaign"].nunique()),
            "true_attr": int(sub["true"].sum()),
        }
        for key in ("pc_naive", "ipw_hajek", "unw_lgbm", "ipw_lgbm", "dr"):
            cm = per_campaign_metrics(sub, key)
            row[f"{key}_bias"] = cm["pooled_bias_pct"]
            row[f"{key}_wape"] = cm["wape_pct"]
        tier_rows.append(row)

    print("\n" + "=" * 124)
    print("  EXOGENOUS CLICK-VOLUME TIERS: POOLED BIAS (%) & NON-CANCELING PER-CAMPAIGN WAPE (%)")
    print("=" * 124)
    print(pd.DataFrame(tier_rows).to_string(index=False))

    # ------------------------------------------------------------------
    # True MNAR Stress Test: Cross-Fitted Safari 7-Day ITP Cookie Expiry
    # ------------------------------------------------------------------
    print("\n[Stage D] Running Cross-Fitted True MNAR Stress Test (Safari 7-Day ITP Censoring)...")
    safari_mask = df["is_safari_slice"].to_numpy(dtype=np.int32) == 1
    censored_count = int(df["safari_itp_censored"].sum())
    safari_attr_count = int(y_all[safari_mask].sum())

    y_mnar_obs = y_all * (1 - df["safari_itp_censored"].to_numpy(dtype=np.int32))
    mnar_unw = fit_conversion_lgbm(
        X_tr, y_mnar_obs[tr_idx], X_va, y_mnar_obs[va_idx], w_tr=None, w_va=None, seed=99
    )
    mnar_pred_all = mnar_unw.predict_proba(df[FEATURE_COLS])[:, 1]
    mnar_ml_tot = int(y_mnar_obs[obs_mask].sum()) + float(mnar_pred_all[hid_mask].sum())

    # Honest 5-fold cross-fitted DML DR under MNAR censoring (no in-sample predictions)
    mu_mnar_cf = run_crossfitted_outcome_only(df, y_mnar_obs, obs_mask, uids, uid_hashes)
    mnar_dr_tot = float(
        (mu_mnar_cf + (obs_mask.astype(np.float64) / p_hat) * (y_mnar_obs - mu_mnar_cf)).sum()
    )

    mnar_stress = {
        "true_unique_attributed": all_conv_true,
        "safari_click_share_pct": round(float(safari_mask.mean()) * 100.0, 2),
        "safari_attr_conversions": safari_attr_count,
        "safari_7d_censored_count": censored_count,
        "within_safari_7d_censored_pct": round(censored_count * 100.0 / max(safari_attr_count, 1), 2),
        "overall_7d_censored_pct": round(censored_count * 100.0 / all_conv_true, 2),
        "mar_lgbm_under_mnar_bias_pct": round(rel_bias_pct(mnar_ml_tot, all_conv_true), 2),
        "mar_dr_under_mnar_bias_pct": round(rel_bias_pct(mnar_dr_tot, all_conv_true), 2),
    }
    print("=" * 124)
    print("  TRUE MNAR STRESS TEST (Cross-Fitted Safari 7-Day ITP Censoring)")
    print("=" * 124)
    print(
        f"  Safari share: {mnar_stress['safari_click_share_pct']:.2f}% clicks | "
        f"Censored: {censored_count:,} ({mnar_stress['within_safari_7d_censored_pct']:.2f}% within Safari, "
        f"{mnar_stress['overall_7d_censored_pct']:.2f}% overall) | "
        f"LightGBM Bias: {mnar_stress['mar_lgbm_under_mnar_bias_pct']:+.2f}% | "
        f"Cross-Fitted DR Bias: {mnar_stress['mar_dr_under_mnar_bias_pct']:+.2f}%"
    )

    # Save self-contained cache for PyTorch modeling & evaluation charts
    split_labels = np.full(n_total, "hidden", dtype=object)
    split_labels[tr_idx] = "train"
    split_labels[va_idx] = "val"

    cache_df = df[FEATURE_COLS].copy()
    for col in CAT_COLS:
        cache_df[col] = cache_df[col].astype(str)
    cache_df["uid"] = uids
    cache_df["split"] = split_labels
    cache_df["volume_tier"] = df["volume_tier"].to_numpy()
    cache_df["is_observed"] = df["is_observed"].to_numpy()
    cache_df["is_unique_attributed"] = y_all
    cache_df["p_hat"] = p_hat
    cache_df["per_camp_cvr"] = per_camp_cvr
    cache_df["pred_lgbm_unw"] = pred_all_unw
    cache_df["pred_lgbm_ipw"] = pred_all_ipw
    cache_df["mu_dml"] = mu_dml
    cache_df["dr_row"] = dr_row
    cache_df.to_parquet(CACHE_PATH, index=False)

    METRICS_PATH.write_text(
        json.dumps(
            {
                "propensity": {
                    "level": "user_deduplicated",
                    "roc_auc": round(obs_auc, 4),
                    "mae_vs_true_prob": round(prop_mae, 4),
                    "max_within_uid_range": round(max_within_uid_range, 6),
                    "kish_neff": int(kish_neff),
                    "kish_efficiency_pct": round(100.0 * kish_neff / obs_mask.sum(), 1),
                },
                "overall": overall_rows,
                "dr_floored_summary": dr_floored_summary,
                "by_exogenous_volume_tier": tier_rows,
                "mnar_safari_7d_stress_test": mnar_stress,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n[Done in {time.perf_counter() - t0:.1f}s] Saved metrics -> {METRICS_PATH}")
    print(f"                             Saved cache   -> {CACHE_PATH}")


if __name__ == "__main__":
    main()
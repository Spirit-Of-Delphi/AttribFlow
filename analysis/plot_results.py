import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS_PATH = Path("results/all_metrics.json")
ALL_PREDS_PATH = Path("data/processed/step4_all_preds.parquet")
TIER_CHART_PATH = Path("results/volume_tier_comparison.png")
CALIB_CHART_PATH = Path("results/calibration_curve.png")


def quantile_bin_curve(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, float]:
    """Single-pass unified quantile binning returning (mean_pred, mean_true, ece)."""
    order = np.argsort(y_prob, kind="mergesort")
    y_t = y_true[order]
    y_p = y_prob[order]
    bins = np.array_split(np.arange(len(y_t)), n_bins)
    n = len(y_t)
    preds, trues = [], []
    ece = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        mp = float(y_p[idx].mean())
        mt = float(y_t[idx].mean())
        preds.append(mp)
        trues.append(mt)
        ece += (len(idx) / n) * abs(mp - mt)
    return np.asarray(preds), np.asarray(trues), ece


def plot_volume_tiers(tier_rows: list[dict]) -> None:
    labels = [
        r["volume_tier"].replace("1. ", "").replace("2. ", "").replace("3. ", "").replace(" (", "\n(")
        for r in tier_rows
    ]
    x = np.arange(len(labels))

    methods = [
        ("pc_naive", "Per-Camp Naive", "#D9534F"),
        ("ipw_hajek", "Pure IPW (Camp. Hajek)", "#64748B"),
        ("unw_lgbm", "Unw. LightGBM", "#3B82F6"),
        ("ipw_lgbm", "IPW LightGBM", "#F59E0B"),
        ("dr", "DML Doubly Robust", "#0D9488"),
        ("unw_pt", "Unw. PyTorch MLP", "#10B981"),
        ("ipw_pt", "IPW PyTorch MLP", "#8B5CF6"),
    ]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 5.8), dpi=180)
    w = 0.115

    # Panel 1: Pooled Relative Bias (%)
    all_biases = []
    for i, (key, name, color) in enumerate(methods):
        vals = [r[f"{key}_bias"] for r in tier_rows]
        all_biases.extend(vals)
        offset = (i - (len(methods) - 1) / 2.0) * w
        bars = ax1.bar(x + offset, vals, width=w, color=color, label=name)
        for bar in bars:
            v = bar.get_height()
            if v >= 0:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.35,
                    f"{v:+.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    rotation=90,
                )
            else:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v - 0.35,
                    f"{v:+.1f}%",
                    ha="center",
                    va="top",
                    fontsize=6.2,
                    rotation=90,
                )

    ax1.axhline(0, color="black", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Pooled Relative Bias (%)", fontsize=10)
    ax1.set_title("Pooled Tier Bias (Closer to 0% = Better)", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(min(all_biases) - 4.2, max(all_biases) + 7.5)
    ax1.legend(frameon=True, fontsize=7.6, ncol=2, loc="upper right")

    # Panel 2: Non-Canceling Per-Campaign WAPE (%)
    all_wapes = []
    for i, (key, name, color) in enumerate(methods):
        vals = [r[f"{key}_wape"] for r in tier_rows]
        all_wapes.extend(vals)
        offset = (i - (len(methods) - 1) / 2.0) * w
        bars = ax2.bar(x + offset, vals, width=w, color=color, label=name)
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.45,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.2,
                rotation=90,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylabel("Non-Canceling Per-Campaign WAPE (%)", fontsize=10)
    ax2.set_title("Advertiser-Level Error — WAPE (Lower = Better)", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, max(all_wapes) * 1.28)
    ax2.legend(frameon=True, fontsize=7.6, ncol=2, loc="upper right")

    fig.suptitle(
        "AttribFlow: Exogenous Click-Volume Tiers — Pooled Bias vs. Per-Campaign WAPE (Unique Attributed)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(TIER_CHART_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {TIER_CHART_PATH}")


def plot_calibration_curve(preds_df: pd.DataFrame) -> None:
    hid_mask = preds_df["is_observed"].to_numpy() == 0
    y_hid = preds_df["is_unique_attributed"].to_numpy(dtype=np.int32)[hid_mask]
    n_hid = int(hid_mask.sum())

    models = [
        ("Per-Camp Naive", preds_df["per_camp_cvr"].to_numpy()[hid_mask], "#D9534F", "X"),
        ("Unweighted LightGBM", preds_df["pred_lgbm_unw"].to_numpy()[hid_mask], "#3B82F6", "o"),
        ("IPW LightGBM", preds_df["pred_lgbm_ipw"].to_numpy()[hid_mask], "#F59E0B", "s"),
        ("Unweighted PyTorch", preds_df["pred_pytorch_unw"].to_numpy()[hid_mask], "#10B981", "D"),
        ("IPW PyTorch", preds_df["pred_pytorch_ipw"].to_numpy()[hid_mask], "#8B5CF6", "^"),
    ]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)

    max_val = 0.0
    curves = []
    for name, probs, color, marker in models:
        p_pred, p_true, ece = quantile_bin_curve(y_hid, probs, n_bins=10)
        max_val = max(max_val, float(p_pred.max()), float(p_true.max()))
        curves.append((name, p_pred, p_true, ece, color, marker))
        print(f"        {name:22s} | Unified 10-bin Quantile ECE = {ece:.4f}")

    lim = min(1.0, max_val * 1.12)
    zoom_max = 0.10
    ml_deciles_in_zoom = int(np.sum((curves[1][1] <= zoom_max) & (curves[1][2] <= zoom_max)))

    ax_full.plot([0, lim], [0, lim], "--", color="black", linewidth=1.2, label="Perfect (y = x)")
    ax_zoom.plot([0, zoom_max], [0, zoom_max], "--", color="black", linewidth=1.2, label="Perfect (y = x)")

    for name, p_pred, p_true, ece, color, marker in curves:
        kw = dict(marker=marker, linewidth=1.8, markersize=5.5, color=color, label=f"{name} (ECE={ece:.4f})")
        ax_full.plot(p_pred, p_true, **kw)
        ax_zoom.plot(p_pred, p_true, **kw)

    ax_full.set_xlim(0, lim)
    ax_full.set_ylim(0, lim)
    ax_full.set_xlabel("Mean Predicted Attributed CVR")
    ax_full.set_ylabel("Actual Hidden Attributed CVR")
    ax_full.set_title(f"Full Range ({n_hid:,} Hidden Clicks, 10 Quantile Bins)", fontweight="bold")
    ax_full.legend(frameon=True, fontsize=8.2, loc="upper left")

    ax_zoom.set_xlim(0, zoom_max)
    ax_zoom.set_ylim(0, zoom_max)
    ax_zoom.set_xlabel("Mean Predicted Attributed CVR")
    ax_zoom.set_ylabel("Actual Hidden Attributed CVR")
    ax_zoom.set_title(f"Zoomed Low-Probability Regime (Deciles 1–{ml_deciles_in_zoom})", fontweight="bold")
    ax_zoom.legend(frameon=True, fontsize=8.2, loc="upper left")

    fig.suptitle(
        "AttribFlow: Unified Quantile Calibration Curves on Locked Hidden Clicks",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CALIB_CHART_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {CALIB_CHART_PATH}")


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    preds_df = pd.read_parquet(ALL_PREDS_PATH)

    print("[Plot 1/2] Generating Exogenous Volume-Tier Bias & WAPE Chart...")
    plot_volume_tiers(metrics["by_exogenous_volume_tier"])

    print("[Plot 2/2] Generating Unified Quantile Calibration Curve + Zoomed Panel...")
    plot_calibration_curve(preds_df)


if __name__ == "__main__":
    main()
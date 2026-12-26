import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from modeling.training_lgbm import (
    CAT_COLS,
    bootstrap_total_bias_ci,
    compute_quantile_ece,
    per_campaign_metrics,
    rel_bias_pct,
)

LGBM_CACHE_PATH = Path("data/processed/step4_lgbm_cache.parquet")
ALL_PREDS_PATH = Path("data/processed/step4_all_preds.parquet")
ONNX_SAMPLE_PATH = Path("data/processed/onnx_sample_batch.npz")
PT_WEIGHTS_PATH = Path("results/attribflow_mlp.pt")
ONNX_MODEL_PATH = Path("results/attribflow_mlp.onnx")
SCALER_PATH = Path("results/scaler.json")
VOCABS_PATH = Path("results/vocabs.json")
LGBM_METRICS_PATH = Path("results/lgbm_metrics.json")
ALL_METRICS_PATH = Path("results/all_metrics.json")


def extract_continuous_and_passthru(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Split continuous features (to be standardized) from binary/cyclical features (kept unscaled)."""
    tslc = df["time_since_last_click"].to_numpy(dtype=np.float64)
    sspt = df["seconds_since_prev_touch"].to_numpy(dtype=np.float64)
    hour = df["hour_of_day"].to_numpy(dtype=np.float64)

    cont = np.column_stack(
        [
            np.log1p(np.maximum(0.0, df["cost"].to_numpy(dtype=np.float64)) * 10_000.0),
            np.log1p(np.maximum(0.0, tslc)),
            np.log1p(df["user_total_touch_num"].to_numpy(dtype=np.float64)),
            np.log1p(df["user_prev_clicks"].to_numpy(dtype=np.float64)),
            np.log1p(df["user_campaign_touch_num"].to_numpy(dtype=np.float64)),
            np.log1p(df["prev_clicks_in_campaign"].to_numpy(dtype=np.float64)),
            np.log1p(np.maximum(0.0, sspt)),
            np.log1p(np.maximum(0.0, df["user_first_cost"].to_numpy(dtype=np.float64)) * 10_000.0),
        ]
    )
    passthru = np.column_stack(
        [
            (tslc < 0).astype(np.float64),
            (sspt < 0).astype(np.float64),
            np.sin(2.0 * np.pi * hour / 24.0),
            np.cos(2.0 * np.pi * hour / 24.0),
            df["user_first_click"].to_numpy(dtype=np.float64),
            df["user_first_had_prior_click"].to_numpy(dtype=np.float64),
        ]
    )
    return cont, passthru


def build_numeric_matrix(df: pd.DataFrame, train_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit StandardScaler strictly on Train continuous columns; leave binary/cyclical unscaled."""
    cont, passthru = extract_continuous_and_passthru(df)
    scaler = StandardScaler()
    scaler.fit(cont[train_mask])
    cont_scaled = scaler.transform(cont)
    num_mat = np.hstack([cont_scaled, passthru]).astype(np.float32)

    scaler_artifact = {
        "continuous_dim": int(cont.shape[1]),
        "passthru_dim": int(passthru.shape[1]),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }
    return num_mat, scaler_artifact


def build_categorical_matrix(
    df: pd.DataFrame, train_mask: np.ndarray, min_freq: int = 5
) -> tuple[np.ndarray, list[tuple[int, int]], dict[str, dict[str, int]]]:
    """Build Train-only vocabularies (index 0 = <UNK>/rare) and return serializable mapping."""
    encoded_cols = []
    emb_specs: list[tuple[int, int]] = []
    vocabs: dict[str, dict[str, int]] = {}

    for col in CAT_COLS:
        vals = df[col].astype(str)
        counts = vals[train_mask].value_counts()
        vocab = counts[counts >= min_freq].index
        mapping = {cat: idx for idx, cat in enumerate(vocab, start=1)}
        vocabs[col] = mapping

        codes = vals.map(mapping).fillna(0).to_numpy(dtype=np.int64)
        num_classes = len(vocab) + 1
        emb_dim = min(16, max(4, int(round((num_classes**0.25) * 4))))

        encoded_cols.append(codes)
        emb_specs.append((num_classes, emb_dim))

    return np.column_stack(encoded_cols), emb_specs, vocabs


def preprocess_raw_events(
    events: list[dict], scaler_artifact: dict, vocabs_artifact: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Standalone inference preprocessor: converts raw event dicts into ONNX/PyTorch tensors."""
    df = pd.DataFrame(events)
    cont, passthru = extract_continuous_and_passthru(df)
    mean = np.asarray(scaler_artifact["mean"], dtype=np.float64)
    scale = np.asarray(scaler_artifact["scale"], dtype=np.float64)
    num_mat = np.hstack([(cont - mean) / scale, passthru]).astype(np.float32)

    vocabs = vocabs_artifact["vocabs"]
    cat_cols_order = vocabs_artifact["cat_cols"]
    cat_cols_encoded = [
        df[col].astype(str).map(vocabs[col]).fillna(0).to_numpy(dtype=np.int64)
        for col in cat_cols_order
    ]
    cat_mat = np.column_stack(cat_cols_encoded)
    return cat_mat, num_mat


class AttribFlowMLP(nn.Module):
    """AdBrain-style Embedding + Tabular MLP using LayerNorm (avoids BatchNorm/Dropout
    train-vs-eval variance shift on rare conversion targets) and prior-logit bias init.
    """

    def __init__(
        self, emb_specs: list[tuple[int, int]], num_numeric: int, init_pos_rate: float = 0.05
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(num_classes, emb_dim) for num_classes, emb_dim in emb_specs]
        )
        in_dim = sum(dim for _, dim in emb_specs) + num_numeric
        out_layer = nn.Linear(64, 1)
        p0 = min(max(float(init_pos_rate), 1e-4), 1.0 - 1e-4)
        nn.init.constant_(out_layer.bias, math.log(p0 / (1.0 - p0)))

        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            out_layer,
        )

    def forward(self, cat_ids: torch.Tensor, num_feats: torch.Tensor) -> torch.Tensor:
        embs = [emb(cat_ids[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs + [num_feats], dim=1)
        return self.net(x).squeeze(1)


class AttribFlowProbWrapper(nn.Module):
    """Wraps AttribFlowMLP with Sigmoid so exported ONNX directly outputs probabilities."""

    def __init__(self, base_model: AttribFlowMLP) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(self, cat_ids: torch.Tensor, num_feats: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.base_model(cat_ids, num_feats))


def build_optimizer(model: AttribFlowMLP, lr: float = 1.5e-3) -> torch.optim.AdamW:
    """Apply weight decay ONLY to 2D Linear weights (not biases, LayerNorm, or Embeddings)."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embeddings" in name or param.ndim < 2 or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 1e-4},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def train_mlp(
    cat_mat: np.ndarray,
    num_mat: np.ndarray,
    y_all: np.ndarray,
    w_all: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    emb_specs: list[tuple[int, int]],
    label: str,
    seed: int = 42,
    max_epochs: int = 12,
) -> AttribFlowMLP:
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = TensorDataset(
        torch.from_numpy(cat_mat[train_mask]),
        torch.from_numpy(num_mat[train_mask]),
        torch.from_numpy(y_all[train_mask]),
        torch.from_numpy(w_all[train_mask]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(cat_mat[val_mask]),
        torch.from_numpy(num_mat[val_mask]),
        torch.from_numpy(y_all[val_mask]),
        torch.from_numpy(w_all[val_mask]),
    )

    train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=8192, shuffle=False)

    init_pos_rate = float(np.average(y_all[train_mask], weights=w_all[train_mask]))
    model = AttribFlowMLP(
        emb_specs=emb_specs, num_numeric=num_mat.shape[1], init_pos_rate=init_pos_rate
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = build_optimizer(model, lr=1.5e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

    best_val_loss = float("inf")
    best_state = None
    patience_left = 3

    print(f"\n[Train] Training {label} (LayerNorm + prior-logit init={init_pos_rate:.4f})...")
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_num = 0.0
        tr_den = 0.0
        for c_b, n_b, y_b, w_b in train_loader:
            optimizer.zero_grad()
            logits = model(c_b, n_b)
            loss_vec = criterion(logits, y_b)
            loss = (loss_vec * w_b).sum() / w_b.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_num += float((loss_vec.detach() * w_b).sum())
            tr_den += float(w_b.sum())

        model.eval()
        va_num = 0.0
        va_den = 0.0
        with torch.no_grad():
            for c_b, n_b, y_b, w_b in val_loader:
                logits = model(c_b, n_b)
                loss_vec = criterion(logits, y_b)
                va_num += float((loss_vec * w_b).sum())
                va_den += float(w_b.sum())

        tr_loss = tr_num / tr_den
        va_loss = va_num / va_den
        scheduler.step(va_loss)
        print(f"        Epoch {epoch:02d}/{max_epochs} | train_loss={tr_loss:.4f} | val_loss={va_loss:.4f}")

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_left = 3
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"        Early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_probs(
    model: AttribFlowMLP, cat_mat: np.ndarray, num_mat: np.ndarray, batch_size: int = 8192
) -> np.ndarray:
    model.eval()
    preds = np.empty(len(cat_mat), dtype=np.float64)
    for start in range(0, len(cat_mat), batch_size):
        end = min(start + batch_size, len(cat_mat))
        c_t = torch.from_numpy(cat_mat[start:end])
        n_t = torch.from_numpy(num_mat[start:end])
        preds[start:end] = torch.sigmoid(model(c_t, n_t)).numpy()
    return preds


def main() -> None:
    t0 = time.perf_counter()
    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Load] Reading self-contained feature cache -> {LGBM_CACHE_PATH}...")
    df = pd.read_parquet(LGBM_CACHE_PATH)

    split = df["split"].to_numpy()
    train_mask = split == "train"
    val_mask = split == "val"
    hid_mask = split == "hidden"
    obs_mask = df["is_observed"].to_numpy() == 1

    y_all_f = df["is_unique_attributed"].to_numpy(dtype=np.float32)
    y_all_i = df["is_unique_attributed"].to_numpy(dtype=np.int32)
    ones_w = np.ones(len(df), dtype=np.float32)
    ipw_w = (1.0 / df["p_hat"].to_numpy(dtype=np.float64)).astype(np.float32)

    print("[Prep] Fitting Train-only continuous scaler & categorical vocabularies...")
    num_mat, scaler_artifact = build_numeric_matrix(df, train_mask)
    cat_mat, emb_specs, vocabs = build_categorical_matrix(df, train_mask, min_freq=5)
    print(f"       Numeric dim: {num_mat.shape[1]} (8 scaled + 6 unscaled) | Embeddings: {len(emb_specs)} tables")

    SCALER_PATH.write_text(json.dumps(scaler_artifact, indent=2) + "\n", encoding="utf-8")
    VOCABS_PATH.write_text(
        json.dumps({"cat_cols": CAT_COLS, "emb_specs": emb_specs, "vocabs": vocabs}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Train BOTH Unweighted & IPW-Weighted PyTorch Embedding+MLP
    model_unw = train_mlp(
        cat_mat, num_mat, y_all_f, ones_w, train_mask, val_mask, emb_specs,
        label="Unweighted PyTorch Embedding+MLP", seed=42
    )
    model_ipw = train_mlp(
        cat_mat, num_mat, y_all_f, ipw_w, train_mask, val_mask, emb_specs,
        label="IPW-Weighted PyTorch Embedding+MLP", seed=42
    )

    print(f"\n[Eval] Scoring both PyTorch models on {int(hid_mask.sum()):,} hidden clicks...")
    pred_unw = predict_probs(model_unw, cat_mat, num_mat)
    pred_ipw = predict_probs(model_ipw, cat_mat, num_mat)

    # Calibration sanity check on Train & Val splits
    for name, preds in [("Unweighted PyTorch", pred_unw), ("IPW PyTorch", pred_ipw)]:
        tr_bias = rel_bias_pct(float(preds[train_mask].mean()), float(y_all_i[train_mask].mean()))
        va_bias = rel_bias_pct(float(preds[val_mask].mean()), float(y_all_i[val_mask].mean()))
        hi_bias = rel_bias_pct(float(preds[hid_mask].mean()), float(y_all_i[hid_mask].mean()))
        print(f"       {name:18s} | Train bias: {tr_bias:+.2f}% | Val bias: {va_bias:+.2f}% | Hidden bias: {hi_bias:+.2f}%")

    campaigns = df["campaign"].astype(str).to_numpy()
    obs_conv_total = int(y_all_i[obs_mask].sum())
    hid_conv_true = int(y_all_i[hid_mask].sum())
    all_conv_true = int(y_all_i.sum())
    y_hid = y_all_i[hid_mask]

    pt_overall_rows = []
    for label, preds in [
        ("8. Unweighted PyTorch MLP", pred_unw),
        ("9. IPW-Weighted PyTorch MLP", pred_ipw),
    ]:
        est_row = np.where(obs_mask, y_all_i, preds)
        est_tot = float(est_row.sum())
        est_hid = est_tot - obs_conv_total
        ci_lo, ci_hi = bootstrap_total_bias_ci(campaigns, est_row, y_all_i)
        cm = per_campaign_metrics(
            pd.DataFrame({"campaign": campaigns, "est": est_row, "true": y_all_i}), "est"
        )
        p_hid = preds[hid_mask]
        pt_overall_rows.append(
            {
                "method": label,
                "est_total": round(est_tot, 1),
                "total_bias_pct": round(rel_bias_pct(est_tot, all_conv_true), 2),
                "bias_95ci": f"[{ci_lo:+.2f}%, {ci_hi:+.2f}%]",
                "hidden_bias_pct": round(rel_bias_pct(est_hid, hid_conv_true), 2),
                "camp_wape_pct": cm["wape_pct"],
                "camp_rmse": cm["rmse"],
                "neg_camps": cm["neg_campaigns"],
                "hid_logloss": round(float(log_loss(y_hid, np.clip(p_hid, 1e-6, 1 - 1e-6))), 4),
                "hid_pr_auc": round(float(average_precision_score(y_hid, p_hid)), 4),
                "hid_roc_auc": round(float(roc_auc_score(y_hid, p_hid)), 4),
                "hid_brier": round(float(brier_score_loss(y_hid, p_hid)), 5),
                "hid_ece": round(compute_quantile_ece(y_hid, p_hid, n_bins=10), 4),
            }
        )

    lgbm_metrics = json.loads(LGBM_METRICS_PATH.read_text(encoding="utf-8"))
    all_overall = lgbm_metrics["overall"] + pt_overall_rows

    print("\n" + "=" * 124)
    print(
        f"  9-WAY OVERALL SCOREBOARD — UNIQUE CRITEO-ATTRIBUTED CONVERSIONS "
        f"(True Total = {all_conv_true:,} | True Hidden = {hid_conv_true:,})"
    )
    print("=" * 124)
    print(pd.DataFrame(all_overall).to_string(index=False))

    # Merge exogenous click-volume tier metrics
    tier_rows = []
    for row in lgbm_metrics["by_exogenous_volume_tier"]:
        tier = row["volume_tier"]
        t_mask = df["volume_tier"].to_numpy() == tier
        merged = dict(row)
        for key, preds in [("unw_pt", pred_unw), ("ipw_pt", pred_ipw)]:
            est_row = np.where(obs_mask, y_all_i, preds)
            cm = per_campaign_metrics(
                pd.DataFrame({"campaign": campaigns[t_mask], "est": est_row[t_mask], "true": y_all_i[t_mask]}),
                "est",
            )
            merged[f"{key}_bias"] = cm["pooled_bias_pct"]
            merged[f"{key}_wape"] = cm["wape_pct"]
        tier_rows.append(merged)

    print("\n" + "=" * 124)
    print("  EXOGENOUS CLICK-VOLUME TIERS (WITH PYTORCH UNWEIGHTED & IPW)")
    print("=" * 124)
    print(pd.DataFrame(tier_rows).to_string(index=False))

    # Select winning PyTorch model strictly by unweighted Validation LogLoss (zero test-set peeking)
    val_ll_unw = float(log_loss(y_all_i[val_mask], np.clip(pred_unw[val_mask], 1e-6, 1 - 1e-6)))
    val_ll_ipw = float(log_loss(y_all_i[val_mask], np.clip(pred_ipw[val_mask], 1e-6, 1 - 1e-6)))
    if val_ll_unw <= val_ll_ipw:
        exported_name, exported_model, exported_preds = "unweighted_pytorch_mlp", model_unw, pred_unw
    else:
        exported_name, exported_model, exported_preds = "ipw_pytorch_mlp", model_ipw, pred_ipw
    print(
        f"\n[Select] Exporting {exported_name} to ONNX "
        f"(val_logloss: unw={val_ll_unw:.4f} vs ipw={val_ll_ipw:.4f})"
    )

    # Save trained PyTorch weights (.pt) + export verified ONNX (.onnx)
    prob_model = AttribFlowProbWrapper(exported_model).eval()
    torch.save(
        {
            "exported_model": exported_name,
            "state_dict": prob_model.state_dict(),
            "emb_specs": emb_specs,
            "num_numeric": int(num_mat.shape[1]),
        },
        PT_WEIGHTS_PATH,
    )

    dummy_cat = torch.from_numpy(cat_mat[:16])
    dummy_num = torch.from_numpy(num_mat[:16])
    torch.onnx.export(
        prob_model,
        (dummy_cat, dummy_num),
        str(ONNX_MODEL_PATH),
        dynamo=False,
        opset_version=17,
        input_names=["cat_ids", "num_feats"],
        output_names=["prob"],
        dynamic_axes={
            "cat_ids": {0: "batch_size"},
            "num_feats": {0: "batch_size"},
            "prob": {0: "batch_size"},
        },
    )
    onnx.checker.check_model(str(ONNX_MODEL_PATH))

    # Verify ONNX parity across multiple dynamic batch sizes (1, 16, 64)
    sess = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    for bs in (1, 16, 64):
        ort_out = sess.run(None, {"cat_ids": cat_mat[:bs], "num_feats": num_mat[:bs]})[0]
        with torch.no_grad():
            pt_out = prob_model(torch.from_numpy(cat_mat[:bs]), torch.from_numpy(num_mat[:bs])).numpy()
        diff = float(np.max(np.abs(ort_out - pt_out)))
        assert diff < 1e-5, f"ONNX parity failed at batch={bs}: max_diff={diff}"
    print(f"[ONNX] onnx.checker OK & multi-batch parity (bs=1,16,64) passed -> {ONNX_MODEL_PATH}")

    # Save 50k hidden sample batch for serving benchmark
    hid_idx = np.where(hid_mask)[0][:50_000]
    np.savez(
        ONNX_SAMPLE_PATH,
        cat_ids=cat_mat[hid_idx],
        num_feats=num_mat[hid_idx],
        pt_probs=exported_preds[hid_idx].astype(np.float32),
    )

    # Save lightweight combined predictions for charts
    pred_cols = [
        "campaign",
        "split",
        "volume_tier",
        "is_observed",
        "is_unique_attributed",
        "p_hat",
        "per_camp_cvr",
        "pred_lgbm_unw",
        "pred_lgbm_ipw",
        "dr_row",
    ]
    all_preds_df = df[pred_cols].copy()
    all_preds_df["pred_pytorch_unw"] = pred_unw
    all_preds_df["pred_pytorch_ipw"] = pred_ipw
    all_preds_df.to_parquet(ALL_PREDS_PATH, index=False)

    ALL_METRICS_PATH.write_text(
        json.dumps(
            {
                "propensity": lgbm_metrics["propensity"],
                "exported_pytorch_model": exported_name,
                "overall": all_overall,
                "dr_floored_summary": lgbm_metrics["dr_floored_summary"],
                "by_exogenous_volume_tier": tier_rows,
                "mnar_safari_7d_stress_test": lgbm_metrics["mnar_safari_7d_stress_test"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[Done in {time.perf_counter() - t0:.1f}s] Saved weights -> {PT_WEIGHTS_PATH}")
    print(f"                             Saved scaler  -> {SCALER_PATH} & {VOCABS_PATH}")
    print(f"                             Saved metrics -> {ALL_METRICS_PATH}")


if __name__ == "__main__":
    main()
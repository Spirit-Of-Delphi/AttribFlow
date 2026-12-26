import json
from pathlib import Path

import apache_beam as beam
import numpy as np
import pandas as pd
import pytest
from apache_beam.testing.test_pipeline import TestPipeline as BeamTestPipeline
from apache_beam.testing.util import assert_that, equal_to

from pipeline.beam_etl import (
    EnrichAndMaskUserJourney,
    ParseRawEvent,
    compute_mar_obs_prob,
    deterministic_unit_float,
)


def _make_tsv_line(
    timestamp: int,
    uid: str,
    campaign: str,
    conversion: int,
    conversion_ts: int,
    click: int,
    conversion_id: str = "-1",
    attribution: int = 0,
    cost: float = 0.0001,
    tslc: int = -1,
) -> str:
    cols = [
        str(timestamp),
        uid,
        campaign,
        str(conversion),
        str(conversion_ts),
        conversion_id,
        str(attribution),
        str(click),
        "-1",
        "-1",
        str(cost),
        "0.1",
        str(tslc),
        "1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008", "1009",
    ]
    return "\t".join(cols)


def test_beam_point_in_time_dedup_and_user_sticky_mask() -> None:
    """Verify chronological sorting, cross-campaign counts, last-click dedup, and user-sticky MAR."""
    raw_lines = [
        _make_tsv_line(900, "101", "50", conversion=1, conversion_ts=4500, click=1, conversion_id="C99", attribution=1),
        _make_tsv_line(100, "101", "50", conversion=0, conversion_ts=-1, click=0),
        _make_tsv_line(250, "101", "77", conversion=0, conversion_ts=-1, click=1),
        _make_tsv_line(400, "101", "50", conversion=1, conversion_ts=4500, click=1, conversion_id="C99", attribution=1),
        _make_tsv_line(500, "202", "50", conversion=0, conversion_ts=-1, click=0),
        "malformed\tline\tshould\tbe\tskipped",
    ]

    def verify_all(records: list[dict]) -> None:
        assert len(records) == 5

        u101 = sorted([r for r in records if r["uid"] == "101"], key=lambda r: r["timestamp"])
        assert [r["timestamp"] for r in u101] == [100, 250, 400, 900]

        # User-sticky MAR: ALL 4 rows for uid=101 MUST share the exact same is_observed & true_obs_prob
        assert len({r["is_observed"] for r in u101}) == 1
        assert len({r["true_obs_prob"] for r in u101}) == 1

        # Cross-campaign user history vs per-campaign history (strictly point-in-time)
        assert [r["user_total_touch_num"] for r in u101] == [1, 2, 3, 4]
        assert [r["user_prev_clicks"] for r in u101] == [0, 0, 1, 2]
        assert [r["user_campaign_touch_num"] for r in u101] == [1, 1, 2, 3]
        assert [r["prev_clicks_in_campaign"] for r in u101] == [0, 0, 0, 1]
        assert [r["seconds_since_prev_touch"] for r in u101] == [-1, -1, 300, 500]

        # Last-click deduplication: t=400 and t=900 share C99 -> ONLY t=900 is unique
        assert [r["is_unique_conversion"] for r in u101] == [0, 0, 0, 1]
        assert [r["is_unique_attributed"] for r in u101] == [0, 0, 0, 1]

        for r in records:
            assert r["is_safari_slice"] in (0, 1)
            if r["is_observed"] == 1:
                assert r["observed_conversion"] == r["conversion"]
                assert r["observed_unique_attributed"] == r["is_unique_attributed"]
            else:
                assert r["observed_conversion"] is None
                assert r["observed_unique_attributed"] is None

    with BeamTestPipeline() as p:
        enriched = (
            p
            | beam.Create(raw_lines)
            | beam.ParDo(ParseRawEvent())
            | beam.GroupByKey()
            | beam.ParDo(EnrichAndMaskUserJourney())
        )
        assert_that(enriched, verify_all)


def test_mar_positivity_monotonicity_and_determinism() -> None:
    """Verify [0.15, 0.92] positivity bounds, directional monotonicity, and BLAKE2b determinism."""
    for click in (0, 1):
        for prior in (0, 1):
            for cost in (0.0, 0.0001, 0.0002, 0.0005, 0.01):
                for cat1 in ("0", "1", "2", "3", "4", "99999"):
                    for cat3 in ("10", "20", "30", "40"):
                        p = compute_mar_obs_prob(click, prior, cost, cat1, cat3)
                        assert 0.15 <= p <= 0.92, f"Positivity violated: p={p}"

    p_low = compute_mar_obs_prob(0, 0, 0.0001, "1001", "1003")
    p_click = compute_mar_obs_prob(1, 0, 0.0001, "1001", "1003")
    p_prior = compute_mar_obs_prob(1, 1, 0.0001, "1001", "1003")
    p_high_cost = compute_mar_obs_prob(1, 1, 0.001, "1001", "1003")
    assert p_low <= p_click <= p_prior <= p_high_cost

    u1 = deterministic_unit_float("mar_user_mask:101")
    u2 = deterministic_unit_float("mar_user_mask:101")
    assert u1 == u2
    assert 0.0 <= u1 < 1.0


def test_parse_malformed_numeric_fields_skipped() -> None:
    """Bad numeric values in a 22-column line must be skipped cleanly, not crash the pipeline."""
    bad_line = "\t".join(["not_an_int"] + ["0"] * 21)
    with BeamTestPipeline() as p:
        out = p | beam.Create([bad_line]) | beam.ParDo(ParseRawEvent())
        assert_that(out, equal_to([]))


def test_no_data_leakage_in_feature_columns() -> None:
    """Guardrail ensuring zero future, ground-truth, or deduplication labels enter FEATURE_COLS."""
    from modeling.training_lgbm import FEATURE_COLS, FORBIDDEN_COLS

    explicit_leaky = {
        "conversion",
        "attribution",
        "conversion_id",
        "is_unique_conversion",
        "is_unique_attributed",
        "conversion_timestamp",
        "conversion_delay_sec",
        "click_pos",
        "click_nb",
        "cpo",
        "true_obs_prob",
        "is_observed",
        "observed_conversion",
        "observed_unique_attributed",
        "is_safari_slice",
        "safari_itp_censored",
    }
    feature_set = set(FEATURE_COLS)
    assert not (feature_set & FORBIDDEN_COLS)
    assert not (feature_set & explicit_leaky)


def test_quantile_ece_and_per_campaign_metrics() -> None:
    """Directly verify compute_quantile_ece and non-canceling per_campaign_metrics."""
    from modeling.training_lgbm import compute_quantile_ece, per_campaign_metrics

    # Perfect calibration on constant probability == empirical rate
    y_true = np.array([0, 1] * 50, dtype=np.int32)
    y_prob = np.full(100, 0.5, dtype=np.float64)
    assert compute_quantile_ece(y_true, y_prob, n_bins=10) == pytest.approx(0.0, abs=1e-12)

    # Canceling campaign errors: pooled bias == 0%, non-canceling WAPE == 50%
    df_eval = pd.DataFrame(
        {
            "campaign": ["A", "B"],
            "est": [15.0, 5.0],
            "true": [10.0, 10.0],
        }
    )
    cm = per_campaign_metrics(df_eval, "est")
    assert cm["pooled_bias_pct"] == 0.0
    assert cm["wape_pct"] == 50.0
    assert cm["neg_campaigns"] == 0


def test_user_group_split_zero_overlap() -> None:
    """Verify hash_uids + user_group_split_80_20 yields deterministic zero-overlap user splits."""
    from modeling.training_lgbm import hash_uids, user_group_split_80_20

    uids = np.array([f"u_{i % 200}" for i in range(1000)])
    hashes = hash_uids(uids)
    idx = np.arange(len(uids))
    tr_idx, va_idx = user_group_split_80_20(idx, hashes, uids, salt=3)

    assert len(tr_idx) + len(va_idx) == len(uids)
    assert not (set(uids[tr_idx]) & set(uids[va_idx]))


def test_doubly_robust_unbiasedness_synthetic() -> None:
    """Verify AIPW/DR is unbiased when EITHER propensity OR outcome model is correctly specified."""
    rng = np.random.default_rng(7)
    n = 100_000
    x = rng.normal(0.0, 1.0, size=n)
    true_e = 1.0 / (1.0 + np.exp(-(0.2 + 0.9 * x)))
    true_mu = 1.0 / (1.0 + np.exp(-(-1.5 + 1.1 * x)))
    r = (rng.random(n) < true_e).astype(np.float64)
    y = (rng.random(n) < true_mu).astype(np.float64)
    truth = float(y.sum())

    # Case 1: Wrong outcome model, right propensity
    wrong_mu = np.full(n, 0.25)
    dr_case1 = float((wrong_mu + (r / true_e) * (y - wrong_mu)).sum())
    assert abs(dr_case1 - truth) / truth < 0.015

    # Case 2: Right outcome model, wrong propensity
    wrong_e = np.full(n, 0.5)
    dr_case2 = float((true_mu + (r / wrong_e) * (y - true_mu)).sum())
    assert abs(dr_case2 - truth) / truth < 0.015


def test_raw_event_onnx_serving_parity() -> None:
    """Verify persisted scaler.json + vocabs.json + attribflow_mlp.onnx score in-vocab & <UNK> events."""
    import onnxruntime as ort
    import torch

    from modeling.training_pytorch import (
        AttribFlowMLP,
        AttribFlowProbWrapper,
        preprocess_raw_events,
    )

    if not Path("results/attribflow_mlp.onnx").exists():
        pytest.skip("Trained ONNX artifacts not present; run python -m modeling.training_pytorch first.")

    scaler_art = json.loads(Path("results/scaler.json").read_text(encoding="utf-8"))
    vocabs_art = json.loads(Path("results/vocabs.json").read_text(encoding="utf-8"))
    ckpt = torch.load("results/attribflow_mlp.pt", map_location="cpu", weights_only=True)

    pt_model = AttribFlowProbWrapper(
        AttribFlowMLP(emb_specs=ckpt["emb_specs"], num_numeric=ckpt["num_numeric"])
    ).eval()
    pt_model.load_state_dict(ckpt["state_dict"])
    ort_sess = ort.InferenceSession("results/attribflow_mlp.onnx", providers=["CPUExecutionProvider"])

    in_vocab_cats = {
        c: next(iter(vocabs_art["vocabs"][c].keys()), "fallback") for c in vocabs_art["cat_cols"]
    }
    base_nums = {
        "cost": 0.0004,
        "time_since_last_click": 7200,
        "hour_of_day": 10,
        "user_total_touch_num": 3,
        "user_prev_clicks": 2,
        "user_campaign_touch_num": 2,
        "prev_clicks_in_campaign": 1,
        "seconds_since_prev_touch": 1800,
        "user_first_cost": 0.0001,
        "user_first_click": 1,
        "user_first_had_prior_click": 1,
    }
    raw_events = [
        {**base_nums, **in_vocab_cats},
        {**base_nums, **{c: "unseen_id" for c in vocabs_art["cat_cols"]}},
    ]
    c_mat, n_mat = preprocess_raw_events(raw_events, scaler_art, vocabs_art)
    assert np.all(c_mat[0] > 0), "Expected real in-vocabulary category indices (>0) for row 0"
    assert np.all(c_mat[1] == 0), "Expected <UNK> index (0) for unseen row 1"

    ort_p = ort_sess.run(None, {"cat_ids": c_mat, "num_feats": n_mat})[0]
    with torch.inference_mode():
        pt_p = pt_model(torch.from_numpy(c_mat), torch.from_numpy(n_mat)).numpy()
    assert np.all((ort_p > 0.0) & (ort_p < 1.0))
    assert float(np.max(np.abs(ort_p - pt_p))) < 1e-5
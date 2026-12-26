import argparse
import json
from pathlib import Path

import duckdb

DEFAULT_GLOB = "data/processed/events-*.parquet"
DEFAULT_OUT = Path("results/sql_diagnostics.json")


def run_query(con: duckdb.DuckDBPyConnection, title: str, sql: str):
    print(f"\n{'=' * 88}")
    print(f"  {title}")
    print(f"{'=' * 88}")
    rel = con.sql(sql)
    print(rel)
    df = rel.df()
    records = []
    for rec in df.to_dict(orient="records"):
        clean = {}
        for k, v in rec.items():
            if hasattr(v, "item"):
                v = v.item()
            clean[k] = v
        records.append(clean)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="AttribFlow DuckDB Analytical SQL Diagnostics")
    parser.add_argument("--parquet-glob", type=str, default=DEFAULT_GLOB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    try:
        # Query 0A: Shard Balance Check
        q0a = f"""
        SELECT
            filename,
            COUNT(*)::BIGINT AS rows
        FROM read_parquet('{args.parquet_glob}', filename=true)
        GROUP BY filename
        ORDER BY filename;
        """
        shards = run_query(con, "QUERY 0A: Parquet Shard Balance Check (No Empty Shards)", q0a)

        # Query 0B: Exact Zero User & Same-User conversion_id Cross-Split Leakage Audit
        q0b = f"""
        SELECT
            (SELECT COUNT(*)::BIGINT FROM (
                SELECT uid FROM '{args.parquet_glob}'
                GROUP BY uid HAVING COUNT(DISTINCT is_observed) > 1
            )) AS leaked_uids,
            (SELECT COUNT(*)::BIGINT FROM (
                SELECT uid, conversion_id FROM '{args.parquet_glob}'
                WHERE conversion_id <> '-1'
                GROUP BY uid, conversion_id HAVING COUNT(DISTINCT is_observed) > 1
            )) AS leaked_same_uid_conversion_ids,
            (SELECT COUNT(*)::BIGINT FROM (
                SELECT conversion_id FROM '{args.parquet_glob}'
                WHERE conversion_id <> '-1'
                GROUP BY conversion_id
                HAVING COUNT(DISTINCT is_observed) > 1 AND COUNT(DISTINCT uid) > 1
            )) AS raw_criteo_cross_uid_conv_ids;
        """
        leakage = run_query(con, "QUERY 0B: Cross-Split User & conversion_id Leakage Audit", q0b)
        assert leakage[0]["leaked_uids"] == 0, f"User leakage detected: {leakage[0]}"
        assert leakage[0]["leaked_same_uid_conversion_ids"] == 0, (
            f"Same-user conversion_id leakage detected: {leakage[0]}"
        )

        # Query 1: Click vs View-Through & Deduplicated Attribution Counts
        q1 = f"""
        SELECT
            CASE WHEN click = 1 THEN 'Click-Through (click=1)'
                 ELSE 'View-Through (click=0)' END AS traffic_type,
            COUNT(*)::BIGINT AS impressions,
            ROUND(SUM(is_observed) * 100.0 / COUNT(*), 2) AS obs_pct,
            SUM(conversion)::BIGINT AS raw_conv_rows,
            SUM(is_unique_conversion)::BIGINT AS unique_purchases,
            SUM(is_unique_attributed)::BIGINT AS unique_attributed,
            SUM(CASE WHEN is_observed = 1 THEN is_unique_attributed ELSE 0 END)::BIGINT AS obs_unique_attr,
            ROUND(AVG(is_unique_attributed) * 100.0, 2) AS true_attr_cvr_pct,
            ROUND(AVG(CASE WHEN is_observed = 1 THEN is_unique_attributed END) * 100.0, 2) AS obs_attr_cvr_pct
        FROM '{args.parquet_glob}'
        GROUP BY click
        ORDER BY click DESC;
        """
        q1_rows = run_query(con, "QUERY 1: Traffic Type, Deduplication & User-Sticky MAR Bias", q1)

        # Query 2: Exogenous Click-Volume Tiers & Per-Campaign vs Global Naive Click Scaling
        q2 = f"""
        WITH camp_clicks AS (
            SELECT
                campaign,
                COUNT(*)::BIGINT AS clicks,
                SUM(is_observed)::BIGINT AS obs_clicks,
                SUM(is_unique_attributed)::BIGINT AS true_attr,
                SUM(CASE WHEN is_observed = 1 THEN is_unique_attributed ELSE 0 END)::BIGINT AS obs_attr
            FROM '{args.parquet_glob}'
            WHERE click = 1
            GROUP BY campaign
        ),
        global_click_cvr AS (
            SELECT
                SUM(CASE WHEN is_observed = 1 THEN is_unique_attributed ELSE 0 END) * 1.0
                / SUM(is_observed) AS g_obs_cvr
            FROM '{args.parquet_glob}'
            WHERE click = 1
        ),
        tiered AS (
            SELECT
                c.*,
                CASE
                    WHEN c.clicks < 200 THEN '1. Low-Vol (<200 clicks)'
                    WHEN c.clicks <= 1500 THEN '2. Mid-Vol (200-1500 clicks)'
                    ELSE '3. High-Vol (>1500 clicks)'
                END AS volume_tier,
                c.obs_attr + (c.clicks - c.obs_clicks) * g.g_obs_cvr AS global_naive_est,
                CASE
                    WHEN c.obs_clicks > 0 THEN c.obs_attr * (c.clicks * 1.0 / c.obs_clicks)
                    ELSE c.clicks * g.g_obs_cvr
                END AS per_camp_naive_est
            FROM camp_clicks c
            CROSS JOIN global_click_cvr g
        )
        SELECT
            volume_tier,
            COUNT(*)::BIGINT AS num_campaigns,
            SUM(clicks)::BIGINT AS clicks,
            ROUND(SUM(obs_clicks) * 100.0 / SUM(clicks), 2) AS weighted_obs_pct,
            SUM(true_attr)::BIGINT AS true_unique_attr,
            ROUND((SUM(global_naive_est) - SUM(true_attr)) * 100.0 / NULLIF(SUM(true_attr), 0), 2)
                AS global_naive_bias_pct,
            ROUND((SUM(per_camp_naive_est) - SUM(true_attr)) * 100.0 / NULLIF(SUM(true_attr), 0), 2)
                AS per_camp_naive_bias_pct
        FROM tiered
        GROUP BY volume_tier
        ORDER BY volume_tier;
        """
        q2_rows = run_query(
            con,
            "QUERY 2: Exogenous Click-Volume Tiers & Per-Campaign Naive Scaling Bias (Unique Attributed)",
            q2,
        )

        # Query 3: Deduplicated Conversion Lag & Safari 7-Day ITP MNAR Preview
        q3 = f"""
        WITH click_share AS (
            SELECT ROUND(AVG(is_safari_slice) * 100.0, 2) AS safari_click_share_pct
            FROM '{args.parquet_glob}'
            WHERE click = 1
        ),
        attr_conv AS (
            SELECT *
            FROM '{args.parquet_glob}'
            WHERE is_unique_attributed = 1 AND conversion_delay_sec >= 0
        )
        SELECT
            COUNT(*)::BIGINT AS unique_attr_conversions,
            ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY conversion_delay_sec) / 3600.0, 2) AS median_lag_hrs,
            ROUND(PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY conversion_delay_sec) / 3600.0, 2) AS p75_lag_hrs,
            ROUND(PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY conversion_delay_sec) / 3600.0, 2) AS p90_lag_hrs,
            ROUND(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY conversion_delay_sec) / 3600.0, 2) AS p99_lag_hrs,
            MAX(cs.safari_click_share_pct) AS safari_click_share_pct,
            SUM(is_safari_slice)::BIGINT AS safari_attr_conversions,
            SUM(safari_itp_censored)::BIGINT AS safari_7d_censored_conv,
            ROUND(SUM(safari_itp_censored) * 100.0 / NULLIF(SUM(is_safari_slice), 0), 2)
                AS within_safari_7d_censored_pct,
            ROUND(SUM(safari_itp_censored) * 100.0 / COUNT(*), 2) AS overall_7d_censored_pct
        FROM attr_conv
        CROSS JOIN click_share cs;
        """
        q3_rows = run_query(con, "QUERY 3: Deduplicated Conversion Lag & Safari 7-Day ITP Censoring", q3)

        # Query 4: Strictly Click-Level Multi-Touch Funnel (No View-Through Confounding!)
        q4 = f"""
        WITH touch_buckets AS (
            SELECT
                CASE
                    WHEN user_campaign_touch_num = 1 THEN '1. 1st touch'
                    WHEN user_campaign_touch_num = 2 THEN '2. 2nd touch'
                    WHEN user_campaign_touch_num BETWEEN 3 AND 5 THEN '3. 3-5 touches'
                    ELSE '4. 6+ touches'
                END AS touch_bucket,
                is_unique_attributed,
                is_observed
            FROM '{args.parquet_glob}'
            WHERE click = 1
        ),
        agg AS (
            SELECT
                touch_bucket,
                COUNT(*)::BIGINT AS clicks,
                ROUND(SUM(is_observed) * 100.0 / COUNT(*), 2) AS obs_pct,
                ROUND(AVG(is_unique_attributed) * 100.0, 2) AS true_attr_cvr_pct,
                ROUND(AVG(CASE WHEN is_observed = 1 THEN is_unique_attributed END) * 100.0, 2)
                    AS obs_attr_cvr_pct
            FROM touch_buckets
            GROUP BY touch_bucket
        )
        SELECT
            touch_bucket,
            clicks,
            ROUND(clicks * 100.0 / SUM(clicks) OVER (), 2) AS click_share_pct,
            obs_pct,
            true_attr_cvr_pct,
            obs_attr_cvr_pct
        FROM agg
        ORDER BY touch_bucket;
        """
        q4_rows = run_query(con, "QUERY 4: Click-Only Multi-Touch Funnel (Unique Attributed CVR)", q4)

        summary = {
            "shards": shards,
            "leakage_audit": leakage[0],
            "traffic_breakdown": q1_rows,
            "exogenous_volume_tiers": q2_rows,
            "conversion_lag": q3_rows,
            "click_touch_funnel": q4_rows,
        }
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\n[Saved] Diagnostic summary -> {args.out}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
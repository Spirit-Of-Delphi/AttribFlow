import argparse
import hashlib
import tempfile
import time
from pathlib import Path

import apache_beam as beam
import pyarrow as pa
from apache_beam.metrics import Metrics
from apache_beam.options.pipeline_options import PipelineOptions

SAFARI_ITP_CAP_SEC = 7 * 86_400  # 7-day cookie expiry window for MNAR stress test

PARQUET_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.int64()),
        pa.field("uid", pa.string()),
        pa.field("campaign", pa.string()),
        pa.field("click", pa.int8()),
        pa.field("cost", pa.float64()),
        pa.field("time_since_last_click", pa.int64()),
        pa.field("cat1", pa.string()),
        pa.field("cat2", pa.string()),
        pa.field("cat3", pa.string()),
        pa.field("cat4", pa.string()),
        pa.field("cat5", pa.string()),
        pa.field("cat6", pa.string()),
        pa.field("cat7", pa.string()),
        pa.field("cat8", pa.string()),
        pa.field("cat9", pa.string()),
        # Point-in-time (leakage-free) user & campaign journey features
        pa.field("hour_of_day", pa.int8()),
        pa.field("user_total_touch_num", pa.int32()),
        pa.field("user_prev_clicks", pa.int32()),
        pa.field("user_campaign_touch_num", pa.int32()),
        pa.field("prev_clicks_in_campaign", pa.int32()),
        pa.field("seconds_since_prev_touch", pa.int64()),
        # Observed user-entry context driving user-sticky MAR observability
        pa.field("user_first_cat1", pa.string()),
        pa.field("user_first_cat3", pa.string()),
        pa.field("user_first_cost", pa.float64()),
        pa.field("user_first_click", pa.int8()),
        pa.field("user_first_had_prior_click", pa.int8()),
        # Ground-truth & deduplicated attribution columns (NEVER fed as ML inputs!)
        pa.field("conversion", pa.int8()),
        pa.field("attribution", pa.int8()),
        pa.field("conversion_id", pa.string()),
        pa.field("is_unique_conversion", pa.int8()),
        pa.field("is_unique_attributed", pa.int8()),
        pa.field("conversion_delay_sec", pa.int64()),
        # User-sticky MAR observability columns
        pa.field("true_obs_prob", pa.float64()),
        pa.field("is_observed", pa.int8()),
        pa.field("observed_conversion", pa.int8(), nullable=True),
        pa.field("observed_unique_attributed", pa.int8(), nullable=True),
        # True MNAR stress-test flags: ~25% Safari-slice conversions delayed >7d censored
        pa.field("is_safari_slice", pa.int8()),
        pa.field("safari_itp_censored", pa.int8()),
    ]
)


def deterministic_unit_float(key: str) -> float:
    """Cryptographically uniform, reproducible float in [0.0, 1.0) using BLAKE2b."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def deterministic_bucket(value: str, num_buckets: int) -> int:
    """Uniform, reproducible bucket index in [0, num_buckets) using BLAKE2b."""
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_buckets


def compute_mar_obs_prob(
    first_click: int,
    first_had_prior_click: int,
    first_cost: float,
    first_cat1: str,
    first_cat3: str,
) -> float:
    """User-level covariate-dependent (MAR) observability P(is_observed=1 | X_user).

    Depends strictly on observed user-entry covariates included in FEATURE_COLS,
    bounded in [0.15, 0.92] so the positivity assumption holds cleanly for IPW/DR.
    """
    prob = 0.42

    if first_click == 1:
        prob += 0.16
    else:
        prob -= 0.08

    if first_had_prior_click == 1:
        prob += 0.15
    else:
        prob -= 0.10

    if first_cost > 0.0002:
        prob += 0.14

    cat1_bucket = deterministic_bucket(first_cat1, 5)
    cat3_bucket = deterministic_bucket(first_cat3, 4)

    if cat1_bucket in (0, 1):  # Mimics stricter browser/context observability slice
        prob -= 0.18
    elif cat1_bucket == 4:  # Mimics high-observability browser/context slice
        prob += 0.14

    if cat3_bucket == 0:  # Mimics ~25% Safari/iOS privacy-restricted browser slice
        prob -= 0.08

    return max(0.15, min(0.92, prob))


class ParseRawEvent(beam.DoFn):
    """ParDo 1: Parse 22-column Criteo TSV lines, count malformed rows, key by uid."""

    def __init__(self) -> None:
        self.malformed_counter = Metrics.counter(self.__class__, "malformed_rows")

    def process(self, line: str):
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) != 22:
            self.malformed_counter.inc()
            return

        try:
            timestamp = int(parts[0])
            uid = parts[1]
            campaign = parts[2]
            conversion = int(parts[3])
            conversion_timestamp = int(parts[4])
            conversion_id = parts[5]
            attribution = int(parts[6])
            click = int(parts[7])
            cost = float(parts[10])
            time_since_last_click = int(parts[12])
        except ValueError:
            self.malformed_counter.inc()
            return

        conversion_delay_sec = (
            conversion_timestamp - timestamp
            if (conversion == 1 and conversion_timestamp >= timestamp)
            else -1
        )

        record = {
            "timestamp": timestamp,
            "uid": uid,
            "campaign": campaign,
            "click": click,
            "cost": cost,
            "time_since_last_click": time_since_last_click,
            "cat1": parts[13],
            "cat2": parts[14],
            "cat3": parts[15],
            "cat4": parts[16],
            "cat5": parts[17],
            "cat6": parts[18],
            "cat7": parts[19],
            "cat8": parts[20],
            "cat9": parts[21],
            "conversion": conversion,
            "attribution": attribution,
            "conversion_id": conversion_id,
            "conversion_delay_sec": conversion_delay_sec,
        }
        yield (uid, record)


class EnrichAndMaskUserJourney(beam.DoFn):
    """ParDo 2 (post-GroupByKey by uid):
    1. Deterministically sorts each user's timeline across all campaigns.
    2. Computes strictly point-in-time (leakage-free) user & campaign history features.
    3. Deduplicates multi-click purchases via last-click per conversion_id (handling
       mixed-attribution conversion_ids cleanly via separate last-attributed tracking).
    4. Applies user-sticky MAR masking (0% user leakage across splits).
    """

    def process(self, element):
        uid, events_iter = element
        events = sorted(
            events_iter,
            key=lambda r: (r["timestamp"], r["campaign"], r["click"], r["cost"], r["conversion_id"]),
        )
        if not events:
            return

        # User-entry covariates (observed at the user's first impression)
        first = events[0]
        first_cat1 = first["cat1"]
        first_cat3 = first["cat3"]
        first_cost = first["cost"]
        first_click = first["click"]
        first_had_prior_click = 1 if first["time_since_last_click"] >= 0 else 0

        # User-sticky MAR observability decision (shared across ALL events for this uid)
        obs_prob = compute_mar_obs_prob(
            first_click=first_click,
            first_had_prior_click=first_had_prior_click,
            first_cost=first_cost,
            first_cat1=first_cat1,
            first_cat3=first_cat3,
        )
        u = deterministic_unit_float(f"mar_user_mask:{uid}")
        is_observed = 1 if u < obs_prob else 0
        # High-cardinality first_cat3 mod 4 gives a realistic ~25% Safari/iOS traffic share
        is_safari_slice = 1 if deterministic_bucket(first_cat3, 4) == 0 else 0

        # Last-click index per unique conversion_id & per attributed click
        last_idx_by_conv_id: dict[str, int] = {}
        last_attr_idx_by_conv_id: dict[str, int] = {}
        for idx, row in enumerate(events):
            cid = row["conversion_id"]
            if row["conversion"] == 1 and cid != "-1":
                last_idx_by_conv_id[cid] = idx
                if row["attribution"] == 1 and row["click"] == 1:
                    last_attr_idx_by_conv_id[cid] = idx

        # Walk strictly forward in time for point-in-time history features
        user_prev_clicks = 0
        camp_touch_counts: dict[str, int] = {}
        camp_prev_clicks: dict[str, int] = {}
        camp_prev_ts: dict[str, int] = {}

        for idx, row in enumerate(events):
            ts = row["timestamp"]
            camp = row["campaign"]
            touch_num = camp_touch_counts.get(camp, 0) + 1
            prev_c_clicks = camp_prev_clicks.get(camp, 0)
            prev_ts = camp_prev_ts.get(camp)
            seconds_since_prev = (ts - prev_ts) if prev_ts is not None else -1
            hour_of_day = (ts // 3600) % 24

            cid = row["conversion_id"]
            is_uniq_conv = 1 if (row["conversion"] == 1 and last_idx_by_conv_id.get(cid) == idx) else 0
            is_uniq_attr = (
                1
                if (
                    row["conversion"] == 1
                    and row["attribution"] == 1
                    and row["click"] == 1
                    and last_attr_idx_by_conv_id.get(cid) == idx
                )
                else 0
            )

            # True MNAR stress-test flag: Safari slice drops conversions delayed > 7 days
            safari_censored = (
                1
                if (
                    is_safari_slice == 1
                    and is_uniq_attr == 1
                    and row["conversion_delay_sec"] > SAFARI_ITP_CAP_SEC
                )
                else 0
            )

            yield {
                "timestamp": ts,
                "uid": uid,
                "campaign": camp,
                "click": row["click"],
                "cost": row["cost"],
                "time_since_last_click": row["time_since_last_click"],
                "cat1": row["cat1"],
                "cat2": row["cat2"],
                "cat3": row["cat3"],
                "cat4": row["cat4"],
                "cat5": row["cat5"],
                "cat6": row["cat6"],
                "cat7": row["cat7"],
                "cat8": row["cat8"],
                "cat9": row["cat9"],
                "hour_of_day": hour_of_day,
                "user_total_touch_num": idx + 1,
                "user_prev_clicks": user_prev_clicks,
                "user_campaign_touch_num": touch_num,
                "prev_clicks_in_campaign": prev_c_clicks,
                "seconds_since_prev_touch": seconds_since_prev,
                "user_first_cat1": first_cat1,
                "user_first_cat3": first_cat3,
                "user_first_cost": first_cost,
                "user_first_click": first_click,
                "user_first_had_prior_click": first_had_prior_click,
                "conversion": row["conversion"],
                "attribution": row["attribution"],
                "conversion_id": cid,
                "is_unique_conversion": is_uniq_conv,
                "is_unique_attributed": is_uniq_attr,
                "conversion_delay_sec": row["conversion_delay_sec"],
                "true_obs_prob": obs_prob,
                "is_observed": is_observed,
                "observed_conversion": row["conversion"] if is_observed == 1 else None,
                "observed_unique_attributed": is_uniq_attr if is_observed == 1 else None,
                "is_safari_slice": is_safari_slice,
                "safari_itp_censored": safari_censored,
            }

            # Update point-in-time state STRICTLY AFTER emitting current row
            user_prev_clicks += row["click"]
            camp_touch_counts[camp] = touch_num
            camp_prev_clicks[camp] = prev_c_clicks + row["click"]
            camp_prev_ts[camp] = ts


def run_pipeline(
    input_tsv: Path,
    output_dir: Path,
    num_shards: int,
    pipeline_args: list[str],
) -> None:
    # Safe cleanup: remove ONLY old event shards, preserving downstream model caches
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_shard in output_dir.glob("events-*.parquet"):
        old_shard.unlink()

    output_prefix = output_dir / "events"
    if not any(arg.startswith("--runner") for arg in pipeline_args):
        pipeline_args = ["--runner=DirectRunner", *pipeline_args]
    options = PipelineOptions(pipeline_args)

    print(f"[Beam] Running Apache Beam pipeline on {input_tsv}...")
    t0 = time.perf_counter()

    with beam.Pipeline(options=options) as p:
        (
            p
            | "ReadRawTSV" >> beam.io.ReadFromText(str(input_tsv), skip_header_lines=1)
            | "ParseAndKeyByUser" >> beam.ParDo(ParseRawEvent())
            | "GroupUserJourneys" >> beam.GroupByKey()
            | "EnrichPointInTimeAndMaskMAR" >> beam.ParDo(EnrichAndMaskUserJourney())
            | "ReshuffleBalancedShards" >> beam.Reshuffle()
            | "WriteParquetShards"
            >> beam.io.WriteToParquet(
                file_path_prefix=str(output_prefix),
                schema=PARQUET_SCHEMA,
                file_name_suffix=".parquet",
                num_shards=num_shards,
            )
        )

    elapsed = time.perf_counter() - t0
    parquet_files = sorted(output_dir.glob("events-*.parquet"))
    total_mb = sum(f.stat().st_size for f in parquet_files) / (1024**2)

    print(f"\n[Done] Apache Beam pipeline finished in {elapsed:.1f}s!")
    print(f"       Shards written: {len(parquet_files)} ({total_mb:.1f} MB total)")
    for f in parquet_files:
        print(f"       - {f.name} ({f.stat().st_size / (1024**2):.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="AttribFlow Apache Beam ETL Pipeline")
    parser.add_argument("--input", type=Path, default=Path("data/raw/criteo_2m.tsv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row limit for fast smoke tests")
    parser.add_argument("--shards", type=int, default=4, help="Number of output Parquet shards")
    args, pipeline_args = parser.parse_known_args()

    if args.max_rows is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            slice_path = Path(tmpdir) / f"criteo_slice_{args.max_rows}.tsv"
            print(f"[Prep] Streaming {args.max_rows:,}-row temporary slice...")
            with (
                args.input.open("r", encoding="utf-8") as src,
                slice_path.open("w", encoding="utf-8", newline="\n") as dst,
            ):
                dst.write(src.readline())
                for i, line in enumerate(src, start=1):
                    dst.write(line)
                    if i >= args.max_rows:
                        break
            run_pipeline(slice_path, args.output_dir, args.shards, pipeline_args)
    else:
        run_pipeline(args.input, args.output_dir, args.shards, pipeline_args)


if __name__ == "__main__":
    main()
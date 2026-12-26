import argparse
import gzip
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "criteo/criteo-attribution-dataset"
FILENAME = "criteo_attribution_dataset.tsv.gz"
DEFAULT_ROWS = 2_000_000
DEFAULT_OUT = Path("data/raw/criteo_2m.tsv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and slice the Criteo Attribution TSV dataset")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Number of chronological rows to extract")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Destination TSV path")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output TSV")
    args = parser.parse_args()

    if args.rows <= 0:
        raise ValueError(f"--rows must be a positive integer, got {args.rows}")

    if args.out.exists() and not args.force:
        print(f"[Skip] {args.out} already exists ({args.out.stat().st_size / (1024**2):.1f} MB). Use --force to overwrite.")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_name(args.out.name + ".tmp")

    print(f"[1/3] Downloading {FILENAME} from Hugging Face ({REPO_ID})...")
    gz_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, repo_type="dataset")
    print(f"      Cached at: {gz_path}")

    print(f"[2/3] Streaming first {args.rows:,} chronological rows -> {args.out}...")
    total_rows = 0
    malformed_rows = 0
    total_clicks = 0
    total_conversions = 0
    unique_campaigns: set[str] = set()

    try:
        with (
            gzip.open(gz_path, mode="rt", encoding="utf-8") as src,
            tmp_path.open(mode="w", encoding="utf-8", newline="\n") as dst,
        ):
            header = src.readline()
            if not header:
                raise RuntimeError("Input archive is empty.")
            dst.write(header)
            cols = header.rstrip("\r\n").split("\t")
            expected_cols = len(cols)
            idx_campaign = cols.index("campaign")
            idx_conversion = cols.index("conversion")
            idx_click = cols.index("click")

            for line in src:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) != expected_cols:
                    malformed_rows += 1
                    continue

                dst.write(line)
                total_rows += 1
                unique_campaigns.add(parts[idx_campaign])
                if parts[idx_click] == "1":
                    total_clicks += 1
                if parts[idx_conversion] == "1":
                    total_conversions += 1

                if total_rows % 500_000 == 0:
                    print(f"      Processed {total_rows:,} rows...")
                if total_rows >= args.rows:
                    break

        tmp_path.replace(args.out)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if total_rows == 0:
        raise RuntimeError("No valid data rows were extracted.")

    print("\n[3/3] Extraction Complete — Dataset Sanity Check:")
    print(f"      Output file:      {args.out} ({args.out.stat().st_size / (1024**2):.1f} MB)")
    print(f"      Rows extracted:   {total_rows:,} (malformed skipped: {malformed_rows:,})")
    print(f"      Unique campaigns: {len(unique_campaigns):,}")
    print(f"      Click rate:       {100.0 * total_clicks / total_rows:.2f}%")
    print(f"      Conversion rate:  {100.0 * total_conversions / total_rows:.2f}%")


if __name__ == "__main__":
    main()
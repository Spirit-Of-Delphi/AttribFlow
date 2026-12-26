import argparse
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PT_WEIGHTS_PATH = Path("results/attribflow_mlp.pt")
ONNX_MODEL_PATH = Path("results/attribflow_mlp.onnx")
SCALER_PATH = Path("results/scaler.json")
VOCABS_PATH = Path("results/vocabs.json")
ONNX_SAMPLE_PATH = Path("data/processed/onnx_sample_batch.npz")
BENCHMARK_OUT_PATH = Path("results/onnx_benchmark.json")

WARMUP_BATCHES = 50
INTERLEAVED_TRIALS = 6
MIN_TRIAL_SEC = 1.2
MIN_TRIAL_BATCHES = 150


def _subprocess_kwargs(threads: int | None = None) -> dict:
    env = dict(os.environ)
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
        env["MKL_NUM_THREADS"] = str(threads)
        env["OPENBLAS_NUM_THREADS"] = str(threads)
    kwargs: dict = {"capture_output": True, "text": True, "check": True, "env": env}
    if sys.platform == "win32":
        # Prevents Windows 11 hybrid P-core/E-core EcoQoS from demoting child benchmark workers
        kwargs["creationflags"] = getattr(subprocess, "ABOVE_NORMAL_PRIORITY_CLASS", 0)
    return kwargs


def run_isolated_worker(engine: str, batch_size: int, threads: int) -> None:
    """Isolated OS worker loading ONLY the target runtime (env vars already set pre-launch)."""
    sample = np.load(ONNX_SAMPLE_PATH)
    cat_np = np.ascontiguousarray(sample["cat_ids"], dtype=np.int64)
    num_np = np.ascontiguousarray(sample["num_feats"], dtype=np.float32)
    n_batches = len(cat_np) // batch_size

    if engine == "pytorch":
        import torch
        from modeling.training_pytorch import AttribFlowMLP, AttribFlowProbWrapper

        torch.set_num_threads(threads)
        ckpt = torch.load(PT_WEIGHTS_PATH, map_location="cpu", weights_only=True)
        model = AttribFlowProbWrapper(
            AttribFlowMLP(emb_specs=ckpt["emb_specs"], num_numeric=ckpt["num_numeric"])
        ).eval()
        model.load_state_dict(ckpt["state_dict"])

        batches = [
            (
                torch.from_numpy(np.ascontiguousarray(cat_np[i * batch_size : (i + 1) * batch_size])),
                torch.from_numpy(np.ascontiguousarray(num_np[i * batch_size : (i + 1) * batch_size])),
            )
            for i in range(n_batches)
        ]

        def step(i: int) -> None:
            c_t, n_t = batches[i]
            with torch.inference_mode():
                _ = model(c_t, n_t)

    elif engine == "onnx":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            str(ONNX_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
        )

        batches = [
            {
                "cat_ids": np.ascontiguousarray(cat_np[i * batch_size : (i + 1) * batch_size]),
                "num_feats": np.ascontiguousarray(num_np[i * batch_size : (i + 1) * batch_size]),
            }
            for i in range(n_batches)
        ]

        def step(i: int) -> None:
            _ = sess.run(None, batches[i])

    else:
        raise ValueError(f"Unknown engine: {engine}")

    for w in range(WARMUP_BATCHES):
        step(w % n_batches)

    lats_ms = []
    idx = 0
    done = 0
    t_start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        step(idx)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        idx = (idx + 1) % n_batches
        done += 1
        elapsed = time.perf_counter() - t_start
        if elapsed >= MIN_TRIAL_SEC and done >= MIN_TRIAL_BATCHES:
            break

    arr_lat = np.asarray(lats_ms, dtype=np.float64)
    result = {
        "tp": (done * batch_size) / elapsed,
        "batches": done,
        "p50_ms": float(np.percentile(arr_lat, 50)),
        "p95_ms": float(np.percentile(arr_lat, 95)),
        "p99_ms": float(np.percentile(arr_lat, 99)),
    }
    print(f"BENCH_RESULT:{json.dumps(result)}", flush=True)


def run_parity_worker() -> None:
    """Runs live 50k-row trained parity & raw-event API parity in its own disposable subprocess."""
    import onnxruntime as ort
    import torch
    from modeling.training_pytorch import AttribFlowMLP, AttribFlowProbWrapper, preprocess_raw_events

    ckpt = torch.load(PT_WEIGHTS_PATH, map_location="cpu", weights_only=True)
    exported_name = ckpt.get("exported_model", "trained_pytorch_mlp")
    pt_model = AttribFlowProbWrapper(
        AttribFlowMLP(emb_specs=ckpt["emb_specs"], num_numeric=ckpt["num_numeric"])
    ).eval()
    pt_model.load_state_dict(ckpt["state_dict"])

    sample = np.load(ONNX_SAMPLE_PATH)
    cat_np = np.ascontiguousarray(sample["cat_ids"], dtype=np.int64)
    num_np = np.ascontiguousarray(sample["num_feats"], dtype=np.float32)

    ort_sess = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    ort_all = ort_sess.run(None, {"cat_ids": cat_np, "num_feats": num_np})[0]
    with torch.inference_mode():
        pt_all = pt_model(torch.from_numpy(cat_np), torch.from_numpy(num_np)).numpy()
    max_diff = float(np.max(np.abs(ort_all - pt_all)))
    assert max_diff < 1e-4, f"Live trained parity failed: {max_diff}"

    scaler_art = json.loads(SCALER_PATH.read_text(encoding="utf-8"))
    vocabs_art = json.loads(VOCABS_PATH.read_text(encoding="utf-8"))
    in_vocab_cats = {
        c: next(iter(vocabs_art["vocabs"][c].keys()), "fallback") for c in vocabs_art["cat_cols"]
    }
    base_nums = {
        "cost": 0.0003,
        "time_since_last_click": 3600,
        "hour_of_day": 14,
        "user_total_touch_num": 2,
        "user_prev_clicks": 1,
        "user_campaign_touch_num": 2,
        "prev_clicks_in_campaign": 1,
        "seconds_since_prev_touch": 1200,
        "user_first_cost": 0.0002,
        "user_first_click": 1,
        "user_first_had_prior_click": 1,
    }
    raw_demo = [
        {**base_nums, **in_vocab_cats},
        {**base_nums, **{c: "unknown_test_id" for c in vocabs_art["cat_cols"]}},
    ]
    c_raw, n_raw = preprocess_raw_events(raw_demo, scaler_art, vocabs_art)
    p_ort_raw = ort_sess.run(None, {"cat_ids": c_raw, "num_feats": n_raw})[0]
    with torch.inference_mode():
        p_pt_raw = pt_model(torch.from_numpy(c_raw), torch.from_numpy(n_raw)).numpy()
    raw_diff = float(np.max(np.abs(p_ort_raw - p_pt_raw)))
    assert raw_diff < 1e-5, f"Raw-event parity failed: {raw_diff}"

    payload = {
        "exported_model": exported_name,
        "max_diff": max_diff,
        "raw_diff": raw_diff,
        "in_vocab_prob": float(p_ort_raw[0]),
        "unk_prob": float(p_ort_raw[1]),
    }
    print(f"PARITY_RESULT:{json.dumps(payload)}", flush=True)


def invoke_worker(engine: str, batch_size: int, threads: int) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "modeling.benchmark_onnx",
            "--worker",
            "--engine",
            engine,
            "--batch-size",
            str(batch_size),
            "--threads",
            str(threads),
        ],
        **_subprocess_kwargs(threads=threads),
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("BENCH_RESULT:"):
            return json.loads(line.removeprefix("BENCH_RESULT:"))
    raise RuntimeError(f"Worker produced no BENCH_RESULT.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def invoke_parity_worker() -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "modeling.benchmark_onnx", "--parity"],
        **_subprocess_kwargs(threads=None),
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("PARITY_RESULT:"):
            return json.loads(line.removeprefix("PARITY_RESULT:"))
    raise RuntimeError(f"Parity worker produced no PARITY_RESULT.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def summarize_trials(trials: list[dict], batch_size: int) -> dict:
    tps = np.asarray([t["tp"] for t in trials], dtype=np.float64)
    total_batches = int(sum(t["batches"] for t in trials))
    q25, q50, q75 = np.percentile(tps, [25, 50, 75])
    mean_tp = float(tps.mean())
    std_tp = float(tps.std(ddof=1)) if len(tps) > 1 else 0.0
    cv_pct = round(100.0 * std_tp / max(mean_tp, 1.0), 1)
    return {
        "total_batches": total_batches,
        "total_events_m": round(total_batches * batch_size / 1e6, 2),
        "tp_median": int(round(q50)),
        "tp_iqr": int(round(q75 - q25)),
        "tp_mean": int(round(mean_tp)),
        "tp_std": int(round(std_tp)),
        "cv_pct": cv_pct,
        "p50_ms": round(float(np.median([t["p50_ms"] for t in trials])), 3),
        "p95_ms": round(float(np.median([t["p95_ms"] for t in trials])), 3),
        "p99_ms": round(float(np.median([t["p99_ms"] for t in trials])), 3),
        "us_per_event": round(1e6 / q50, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AttribFlow Isolated-Subprocess Serving Benchmark")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--engine", choices=["pytorch", "onnx"], default="onnx")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--trials", type=int, default=INTERLEAVED_TRIALS)
    args = parser.parse_args()

    if args.worker:
        run_isolated_worker(args.engine, args.batch_size, args.threads)
        return
    if args.parity:
        run_parity_worker()
        return

    # Parent orchestrator NEVER imports torch or onnxruntime directly
    parity = invoke_parity_worker()
    print(f"[Host]   {platform.processor()} | Logical CPUs: {os.cpu_count()}")
    print(f"[Model]  Exported model: {parity['exported_model']}")
    print(f"[Parity] Live 50,000-row trained PyTorch vs ONNX max abs diff: {parity['max_diff']:.2e}")
    print(
        f"[RawAPI] Standalone raw-event ONNX parity OK (max diff={parity['raw_diff']:.2e} | "
        f"in-vocab={parity['in_vocab_prob']:.5f}, <UNK>={parity['unk_prob']:.5f})\n"
    )

    max_threads = min(8, os.cpu_count() or 4)
    configs = [(64, 1), (64, max_threads), (1024, max_threads), (4096, max_threads)]
    rows = []

    for bs, threads in configs:
        print(f"[Bench] Isolated interleaved {args.trials}x trials | batch_size={bs} | threads={threads}...")
        pt_trials, ort_trials = [], []
        for trial in range(args.trials):
            if trial % 2 == 0:
                pt_trials.append(invoke_worker("pytorch", bs, threads))
                ort_trials.append(invoke_worker("onnx", bs, threads))
            else:
                ort_trials.append(invoke_worker("onnx", bs, threads))
                pt_trials.append(invoke_worker("pytorch", bs, threads))

        pt_sum = summarize_trials(pt_trials, bs)
        ort_sum = summarize_trials(ort_trials, bs)
        for eng_name, stats in [("PyTorch CPU", pt_sum), ("ONNX Runtime", ort_sum)]:
            if stats["cv_pct"] > 20.0:
                warnings.warn(
                    f"High trial variance ({stats['cv_pct']}% CV) for {eng_name} bs={bs} T={threads} "
                    f"(check AC power / foreground focus).",
                    stacklevel=1,
                )

        speedup = ort_sum["tp_median"] / pt_sum["tp_median"]
        rows.append({"engine": "PyTorch CPU", "batch": bs, "threads": threads, **pt_sum, "speedup": "1.00x"})
        rows.append({"engine": "ONNX Runtime", "batch": bs, "threads": threads, **ort_sum, "speedup": f"{speedup:.2f}x"})

    df_res = pd.DataFrame(rows)
    print("\n" + "=" * 126)
    print(f"  ISOLATED-SUBPROCESS INTERLEAVED BENCHMARK ({args.trials} Alternating Trials per Config)")
    print("=" * 126)
    print(df_res.to_string(index=False))

    BENCHMARK_OUT_PATH.write_text(
        json.dumps(
            {
                "isolation_mode": "interleaved_isolated_subprocesses",
                "exported_model": parity["exported_model"],
                "host_processor": platform.processor(),
                "logical_cpus": os.cpu_count(),
                "interleaved_trials": args.trials,
                "parity_50k_max_abs_diff": parity["max_diff"],
                "onnx_file_kb": round(ONNX_MODEL_PATH.stat().st_size / 1024.0, 1),
                "benchmarks": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n[Saved] {BENCHMARK_OUT_PATH}")


if __name__ == "__main__":
    main()
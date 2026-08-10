"""Milestone 5 — benchmark suite.

Measures every model variant on the SAME axes so the trade-offs are honest
and comparable:

  quality  : test accuracy + macro-F1
  size     : deployable artifact size (MB)
  load     : cold model/session load time (s)
  latency  : single-sample p50 / p95 / mean (ms), 1 thread (on-device proxy)
  memory   : steady-state process RSS (MB)
  energy   : CPU-seconds per inference (compute proxy, clearly labeled)

Each variant runs in its OWN subprocess (see run_all.py) so RSS is isolated.
Run one variant:  python benchmarks/benchmark.py --variant onnx_int8 --out <path>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
import common  # noqa: E402

VARIANTS = [
    "baseline_fp32_torch",
    "onnx_fp32",
    "onnx_int8",
    "torch_int8_dynamic",
    "pruned_fp32_torch",
    "distilled_fp32_torch",         # benchmarked only if models/distilled exists
    "structured_pruned_torch",      # structured FFN pruning (real latency win)
    "structured_onnx_fp32",
    "structured_onnx_int8",         # structured + quant = mobile champion
]


# --- artifact sizing -----------------------------------------------------
def _weight_file(model_dir: Path) -> Path:
    for name in ("model.safetensors", "pytorch_model.bin"):
        p = model_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no weight file in {model_dir}")


# --- torch variants ------------------------------------------------------
def _load_torch(model_dir: Path):
    import torch
    from transformers import AutoModelForSequenceClassification
    torch.set_num_threads(cfg.BENCH_THREADS)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return model


def _torch_runner(model_dir: Path, dynamic_int8: bool):
    import torch
    model = _load_torch(model_dir)

    size_mb = common.file_size_mb(_weight_file(model_dir))
    if dynamic_int8:
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        tmp = Path(tempfile.gettempdir()) / "torch_int8_state.pt"
        torch.save(model.state_dict(), tmp)
        size_mb = common.file_size_mb(tmp)

    # quality
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.MODELS / "baseline")
    quality = common.evaluate_torch(
        model, common.make_loader("test", tok, cfg.BATCH_SIZE)
    )

    # single-sample feed
    rows = common.read_jsonl(cfg.DATA_SPLITS / "test.jsonl")
    enc = tok([rows[0]["text"]], padding="max_length", truncation=True,
              max_length=cfg.MAX_SEQ_LEN, return_tensors="pt")
    feed = dict(input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                token_type_ids=enc.get("token_type_ids",
                                       __import__("torch").zeros_like(enc["input_ids"])))

    def infer():
        with __import__("torch").inference_mode():
            model(**feed)

    return size_mb, quality, infer


# --- onnx variants -------------------------------------------------------
def _onnx_runner(onnx_path: Path):
    import onnx_utils
    sess = onnx_utils.make_session(onnx_path, threads=cfg.BENCH_THREADS)
    size_mb = common.file_size_mb(onnx_path)
    quality = onnx_utils.evaluate_onnx(sess, "test")
    feed = onnx_utils.single_sample_feed()

    def infer():
        sess.run(None, feed)

    return size_mb, quality, infer


# --- variant dispatch ----------------------------------------------------
def build(variant: str):
    if variant == "baseline_fp32_torch":
        return _torch_runner(cfg.MODELS / "baseline", dynamic_int8=False)
    if variant == "torch_int8_dynamic":
        return _torch_runner(cfg.MODELS / "baseline", dynamic_int8=True)
    if variant == "pruned_fp32_torch":
        return _torch_runner(cfg.MODELS / "pruned", dynamic_int8=False)
    if variant == "distilled_fp32_torch":
        return _torch_runner(cfg.MODELS / "distilled", dynamic_int8=False)
    if variant == "structured_pruned_torch":
        return _torch_runner(cfg.MODELS / "structured_pruned", dynamic_int8=False)
    if variant == "onnx_fp32":
        return _onnx_runner(cfg.ARTIFACTS / "baseline_fp32.onnx")
    if variant == "onnx_int8":
        return _onnx_runner(cfg.ARTIFACTS / "onnx_int8.onnx")
    if variant == "structured_onnx_fp32":
        return _onnx_runner(cfg.ARTIFACTS / "structured_pruned_fp32.onnx")
    if variant == "structured_onnx_int8":
        return _onnx_runner(cfg.ARTIFACTS / "structured_pruned_int8.onnx")
    raise ValueError(f"unknown variant: {variant}")


# --- measurement ---------------------------------------------------------
def measure(variant: str) -> dict:
    proc = psutil.Process(os.getpid())

    t0 = time.perf_counter()
    size_mb, quality, infer = build(variant)
    load_s = time.perf_counter() - t0

    for _ in range(cfg.BENCH_WARMUP):
        infer()

    rss_mb = proc.memory_info().rss / (1024 * 1024)

    lat_ms = np.empty(cfg.BENCH_RUNS)
    cpu0 = time.process_time()
    for i in range(cfg.BENCH_RUNS):
        s = time.perf_counter()
        infer()
        lat_ms[i] = (time.perf_counter() - s) * 1000.0
    cpu_total = time.process_time() - cpu0

    return {
        "variant": variant,
        "test_accuracy": round(quality["accuracy"], 4),
        "test_macro_f1": round(quality["macro_f1"], 4),
        "size_mb": round(size_mb, 3),
        "load_s": round(load_s, 3),
        "latency_p50_ms": round(float(np.percentile(lat_ms, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
        "latency_mean_ms": round(float(lat_ms.mean()), 3),
        "rss_mb": round(rss_mb, 1),
        "cpu_ms_per_infer_proxy": round(cpu_total / cfg.BENCH_RUNS * 1000.0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rec = measure(args.variant)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()

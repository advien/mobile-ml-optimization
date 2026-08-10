"""ONNX Runtime helpers shared by export/quantization and benchmarking.

Keeps session creation and evaluation identical across variants so latency
and quality numbers stay comparable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer

import config as cfg
import common


def make_session(onnx_path: Path, threads: int = 1) -> ort.InferenceSession:
    """Single-threaded CPU session to emulate on-device single-core inference."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
    )


def _tokenize_split(split: str):
    tokenizer = AutoTokenizer.from_pretrained(cfg.MODELS / "baseline")
    rows = common.read_jsonl(cfg.DATA_SPLITS / f"{split}.jsonl")
    texts = [r["text"] for r in rows]
    gold = np.array([r["label"] for r in rows])
    enc = tokenizer(
        texts, padding="max_length", truncation=True,
        max_length=cfg.MAX_SEQ_LEN, return_tensors="np",
    )
    feeds = {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
        "token_type_ids": enc.get(
            "token_type_ids", np.zeros_like(enc["input_ids"])
        ).astype(np.int64),
    }
    return feeds, gold


def evaluate_onnx(session: ort.InferenceSession, split: str = "test",
                  batch_size: int = 64) -> dict:
    feeds, gold = _tokenize_split(split)
    n = len(gold)
    preds = np.empty(n, dtype=np.int64)
    for i in range(0, n, batch_size):
        sl = slice(i, i + batch_size)
        out = session.run(None, {k: v[sl] for k, v in feeds.items()})[0]
        preds[sl] = out.argmax(-1)
    return {
        "accuracy": float(accuracy_score(gold, preds)),
        "macro_f1": float(f1_score(gold, preds, average="macro")),
    }


def single_sample_feed():
    """One tokenized sample (batch=1) for latency measurement."""
    feeds, _ = _tokenize_split("test")
    return {k: v[:1] for k, v in feeds.items()}

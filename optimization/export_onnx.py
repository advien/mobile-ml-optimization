"""Milestone 4a — export the fp32 baseline to ONNX and build an int8 variant.

Produces two deployable artifacts:
  artifacts/baseline_fp32.onnx   - exported fp32 graph
  artifacts/onnx_int8.onnx       - dynamic int8 quantized graph (real size/latency win)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
import common  # noqa: E402

OPSET = 14


def export_fp32(out_path: Path, model_dir: Path = None) -> None:
    model_dir = model_dir or (cfg.MODELS / "baseline")
    tokenizer = AutoTokenizer.from_pretrained(cfg.MODELS / "baseline")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    enc = tokenizer(
        "how do I reset my pin",
        padding="max_length", truncation=True,
        max_length=cfg.MAX_SEQ_LEN, return_tensors="pt",
    )
    inputs = (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
    dynamic = {0: "batch", 1: "seq"}

    torch.onnx.export(
        model,
        inputs,
        str(out_path),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": dynamic,
            "attention_mask": dynamic,
            "token_type_ids": dynamic,
            "logits": {0: "batch"},
        },
        opset_version=OPSET,
        do_constant_folding=True,
    )
    print(f"exported fp32 ONNX -> {out_path} ({common.file_size_mb(out_path)} MB)")


def quantize_int8(fp32_path: Path, int8_path: Path) -> None:
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )
    print(f"quantized int8 ONNX -> {int8_path} ({common.file_size_mb(int8_path)} MB)")


def export_model(model_dir: Path, fp32_path: Path, int8_path: Path) -> None:
    """Export any saved model dir to ONNX fp32 + dynamic int8."""
    export_fp32(fp32_path, model_dir)
    quantize_int8(fp32_path, int8_path)


def main() -> None:
    export_model(
        cfg.MODELS / "baseline",
        cfg.ARTIFACTS / "baseline_fp32.onnx",
        cfg.ARTIFACTS / "onnx_int8.onnx",
    )


if __name__ == "__main__":
    main()

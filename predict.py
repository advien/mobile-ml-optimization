"""Tiny demo — classify a phrase with the optimized on-device model.

Usage (after running the repro steps so a model exists):
    .venv/Scripts/python predict.py "I am still waiting on my card?"
    .venv/Scripts/python predict.py --model models/baseline "how do I top up?"

Defaults to the champion variant (models/structured_pruned) and prints the
top-3 predicted intents with probabilities.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import config as cfg


def load_labels() -> list[str]:
    p = cfg.DATA_SPLITS / "labels.json"
    if not p.exists():
        sys.exit("No labels found — run training/prepare_data.py first.")
    return json.load(open(p, encoding="utf-8"))["labels"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="+", help="phrase(s) to classify")
    ap.add_argument("--model", default=str(cfg.MODELS / "structured_pruned"),
                    help="model dir (default: the champion structured_pruned)")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    model_dir = Path(args.model)
    if not model_dir.exists():
        alt = cfg.MODELS / "baseline"
        if alt.exists():
            model_dir = alt
        else:
            sys.exit(f"No model at {args.model}. Run the repro steps in README first.")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    labels = load_labels()
    tok = AutoTokenizer.from_pretrained(cfg.MODELS / "baseline")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

    text = " ".join(args.text)
    enc = tok([text], truncation=True, max_length=cfg.MAX_SEQ_LEN, return_tensors="pt")
    with torch.inference_mode():
        probs = model(**enc).logits.softmax(-1)[0]
    top = probs.topk(min(args.topk, len(labels)))

    print(f'\nquery: "{text}"   (model: {model_dir.name})')
    for score, idx in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  {labels[idx]:<28} {score:.3f}")


if __name__ == "__main__":
    main()

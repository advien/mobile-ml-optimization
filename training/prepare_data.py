"""Milestone 1 — data preparation.

Loads Banking77 (parquet mirror), carves a stratified validation split out
of train, and writes reproducible train/val/test splits (jsonl) plus the
label map. Original integer label ids are preserved so id<->name stays
consistent everywhere downstream.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402


def _dump_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ds = load_dataset(cfg.DATASET_NAME, cache_dir=str(cfg.DATA_RAW))

    # id -> name map from (label:int, label_text:str) pairs, numeric order
    id2label: dict[int, str] = {}
    for lab, txt in zip(ds["train"]["label"], ds["train"]["label_text"]):
        id2label.setdefault(int(lab), txt)
    num_labels = len(id2label)
    labels = [id2label[i] for i in range(num_labels)]

    train_text = list(ds["train"]["text"])
    train_label = [int(x) for x in ds["train"]["label"]]

    # deterministic stratified val split (keeps original integer labels)
    tr_text, va_text, tr_lab, va_lab = train_test_split(
        train_text, train_label,
        test_size=cfg.VAL_FRACTION, random_state=cfg.SEED, stratify=train_label,
    )

    def rows(texts, labs):
        return [{"text": t, "label": int(l)} for t, l in zip(texts, labs)]

    _dump_jsonl(rows(tr_text, tr_lab), cfg.DATA_SPLITS / "train.jsonl")
    _dump_jsonl(rows(va_text, va_lab), cfg.DATA_SPLITS / "val.jsonl")
    _dump_jsonl(rows(ds["test"]["text"], [int(x) for x in ds["test"]["label"]]),
                cfg.DATA_SPLITS / "test.jsonl")

    with open(cfg.DATA_SPLITS / "labels.json", "w", encoding="utf-8") as f:
        json.dump({"labels": labels, "num_labels": num_labels}, f,
                  ensure_ascii=False, indent=2)

    print(f"dataset      : {cfg.DATASET_NAME}")
    print(f"num_labels   : {num_labels}")
    print(f"train / val  : {len(tr_text)} / {len(va_text)}")
    print(f"test         : {len(ds['test'])}")
    print(f"splits -> {cfg.DATA_SPLITS}")


if __name__ == "__main__":
    main()

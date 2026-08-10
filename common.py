"""Shared utilities: data loading, tokenization, evaluation, sizing.

Kept dependency-light and reused by training, optimization, export and
benchmark scripts so metrics stay comparable across every model variant.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

import config as cfg


# --- data ----------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_labels() -> list[str]:
    with open(cfg.DATA_SPLITS / "labels.json", "r", encoding="utf-8") as f:
        return json.load(f)["labels"]


class IntentDataset(Dataset):
    """Pre-tokenized dataset of short intent phrases."""

    def __init__(self, rows: list[dict], tokenizer):
        texts = [r["text"] for r in rows]
        self.labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)
        enc = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=cfg.MAX_SEQ_LEN,
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.token_type_ids = enc.get(
            "token_type_ids", torch.zeros_like(self.input_ids)
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.input_ids[i],
            "attention_mask": self.attention_mask[i],
            "token_type_ids": self.token_type_ids[i],
            "label": self.labels[i],
        }


def make_loader(split: str, tokenizer, batch_size: int, shuffle: bool = False):
    rows = read_jsonl(cfg.DATA_SPLITS / f"{split}.jsonl")
    return DataLoader(
        IntentDataset(rows, tokenizer), batch_size=batch_size, shuffle=shuffle
    )


# --- evaluation ----------------------------------------------------------
@torch.no_grad()
def evaluate_torch(model, loader, device="cpu") -> dict:
    """Accuracy + macro-F1 for a torch classification model."""
    model.eval()
    preds, gold = [], []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            token_type_ids=batch["token_type_ids"].to(device),
        ).logits
        preds.append(logits.argmax(-1).cpu().numpy())
        gold.append(batch["label"].numpy())
    preds = np.concatenate(preds)
    gold = np.concatenate(gold)
    return {
        "accuracy": float(accuracy_score(gold, preds)),
        "macro_f1": float(f1_score(gold, preds, average="macro")),
    }


# --- sizing --------------------------------------------------------------
def file_size_mb(path: Path) -> float:
    return round(Path(path).stat().st_size / (1024 * 1024), 3)


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))

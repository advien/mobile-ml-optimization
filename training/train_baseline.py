"""Milestone 2 — baseline compact intent classifier.

Fine-tunes prajjwal1/bert-tiny on Banking77 with a plain PyTorch loop
(no Trainer dependency), then saves the fp32 baseline + a metrics record.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
import common  # noqa: E402


def train() -> None:
    torch.manual_seed(cfg.SEED)
    device = "cpu"  # optimization story is CPU/on-device oriented

    labels = common.load_labels()
    num_labels = len(labels)
    tokenizer = AutoTokenizer.from_pretrained(cfg.TOKENIZER_NAME)

    train_loader = common.make_loader("train", tokenizer, cfg.BATCH_SIZE, shuffle=True)
    val_loader = common.make_loader("val", tokenizer, cfg.BATCH_SIZE)

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.BASE_MODEL, num_labels=num_labels
    ).to(device)

    optim = AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    total_steps = len(train_loader) * cfg.NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optim, int(cfg.WARMUP_RATIO * total_steps), total_steps
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    best_f1, best_state = -1.0, None
    t0 = time.time()
    for epoch in range(1, cfg.NUM_EPOCHS + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            optim.zero_grad()
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device),
            ).logits
            loss = loss_fn(logits, batch["label"].to(device))
            loss.backward()
            optim.step()
            scheduler.step()
            running += loss.item()

        metrics = common.evaluate_torch(model, val_loader, device)
        print(f"epoch {epoch:>2} | loss {running/len(train_loader):.4f} "
              f"| val_acc {metrics['accuracy']:.4f} | val_f1 {metrics['macro_f1']:.4f}")
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.time() - t0
    model.load_state_dict(best_state)

    # save baseline (fp32)
    out_dir = cfg.MODELS / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    test_loader = common.make_loader("test", tokenizer, cfg.BATCH_SIZE)
    test_metrics = common.evaluate_torch(model, test_loader, device)

    record = {
        "variant": "baseline_fp32",
        "base_model": cfg.BASE_MODEL,
        "num_labels": num_labels,
        "params": common.count_params(model),
        "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
        "train_time_sec": round(train_time, 1),
    }
    with open(cfg.BASELINE_EVAL / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print("\nbaseline saved ->", out_dir)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    train()

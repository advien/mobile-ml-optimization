"""Milestone 4c (optional) — knowledge distillation variant.

Trains a slightly larger teacher (bert-mini) and distills it into a fresh
bert-tiny student using soft targets (KL) + hard labels (CE). The student
has the SAME compact architecture as the baseline, so any quality gain at
equal size is a clean distillation win for the trade-off table.

This is the most expensive step on CPU — run it last, or skip it; the
benchmark simply omits the distilled row if models/distilled is absent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
import common  # noqa: E402

TEMP = 3.0        # distillation temperature
ALPHA = 0.7       # weight on soft (teacher) loss vs hard (CE) loss
TEACHER_EPOCHS = 5
STUDENT_EPOCHS = 6


def _train_plain(model, loader, val_loader, epochs, lr, tag):
    optim = AdamW(model.parameters(), lr=lr, weight_decay=cfg.WEIGHT_DECAY)
    total = len(loader) * epochs
    sched = get_linear_schedule_with_warmup(optim, int(cfg.WARMUP_RATIO * total), total)
    ce = torch.nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        model.train()
        for b in loader:
            optim.zero_grad()
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                           token_type_ids=b["token_type_ids"]).logits
            ce(logits, b["label"]).backward()
            optim.step(); sched.step()
        m = common.evaluate_torch(model, val_loader)
        print(f"[{tag}] epoch {ep} | val_f1 {m['macro_f1']:.4f}")
    return model


def main() -> None:
    torch.manual_seed(cfg.SEED)
    labels = common.load_labels()
    num_labels = len(labels)
    tok = AutoTokenizer.from_pretrained(cfg.TOKENIZER_NAME)

    train_loader = common.make_loader("train", tok, cfg.BATCH_SIZE, shuffle=True)
    val_loader = common.make_loader("val", tok, cfg.BATCH_SIZE)

    # 1) teacher
    teacher = AutoModelForSequenceClassification.from_pretrained(
        cfg.TEACHER_MODEL, num_labels=num_labels)
    teacher = _train_plain(teacher, train_loader, val_loader,
                           TEACHER_EPOCHS, cfg.LR, "teacher")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 2) student (fresh bert-tiny) distilled from teacher
    student = AutoModelForSequenceClassification.from_pretrained(
        cfg.BASE_MODEL, num_labels=num_labels)
    optim = AdamW(student.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    total = len(train_loader) * STUDENT_EPOCHS
    sched = get_linear_schedule_with_warmup(optim, int(cfg.WARMUP_RATIO * total), total)
    ce = torch.nn.CrossEntropyLoss()

    best_f1, best_state = -1.0, None
    for ep in range(1, STUDENT_EPOCHS + 1):
        student.train()
        for b in train_loader:
            optim.zero_grad()
            with torch.no_grad():
                t_logits = teacher(input_ids=b["input_ids"],
                                   attention_mask=b["attention_mask"],
                                   token_type_ids=b["token_type_ids"]).logits
            s_logits = student(input_ids=b["input_ids"],
                               attention_mask=b["attention_mask"],
                               token_type_ids=b["token_type_ids"]).logits
            soft = F.kl_div(
                F.log_softmax(s_logits / TEMP, dim=-1),
                F.softmax(t_logits / TEMP, dim=-1),
                reduction="batchmean",
            ) * (TEMP * TEMP)
            hard = ce(s_logits, b["label"])
            (ALPHA * soft + (1 - ALPHA) * hard).backward()
            optim.step(); sched.step()
        m = common.evaluate_torch(student, val_loader)
        print(f"[student] epoch {ep} | val_f1 {m['macro_f1']:.4f}")
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}

    student.load_state_dict(best_state)
    out_dir = cfg.MODELS / "distilled"
    out_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    test_metrics = common.evaluate_torch(
        student, common.make_loader("test", tok, cfg.BATCH_SIZE))
    record = {
        "variant": "distilled_fp32",
        "teacher": cfg.TEACHER_MODEL,
        "student": cfg.BASE_MODEL,
        "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
    }
    with open(cfg.OPT_RESULTS / "distilled_metrics.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print("\ndistilled saved ->", out_dir)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

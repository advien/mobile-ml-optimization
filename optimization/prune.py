"""Milestone 4b — magnitude pruning variant.

Unstructured L1 magnitude pruning of all Linear weights, then a short
fine-tune to recover quality. Saved as a torch artifact.

Honest framing: unstructured sparsity does NOT speed up dense CPU/ONNX
kernels — its payoff is model-size-if-stored-sparse and a quality/sparsity
trade-off. The benchmark reports sparsity and quality; latency is expected
to track the fp32 baseline on dense runtimes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.utils.prune as prune
from torch.optim import AdamW
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
import common  # noqa: E402

PRUNE_AMOUNT = 0.5       # target sparsity on Linear weights
RECOVER_EPOCHS = 3


def global_sparsity(model) -> float:
    zeros = total = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            zeros += int((m.weight == 0).sum())
            total += m.weight.nelement()
    return zeros / total if total else 0.0


def main() -> None:
    torch.manual_seed(cfg.SEED)
    device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg.MODELS / "baseline")
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.MODELS / "baseline"
    ).to(device)

    to_prune = [(m, "weight") for m in model.modules()
                if isinstance(m, torch.nn.Linear)]
    prune.global_unstructured(
        to_prune, pruning_method=prune.L1Unstructured, amount=PRUNE_AMOUNT
    )

    # short recovery fine-tune with the mask applied
    train_loader = common.make_loader("train", tokenizer, cfg.BATCH_SIZE, shuffle=True)
    val_loader = common.make_loader("val", tokenizer, cfg.BATCH_SIZE)
    optim = AdamW(model.parameters(), lr=cfg.LR / 2, weight_decay=cfg.WEIGHT_DECAY)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(1, RECOVER_EPOCHS + 1):
        model.train()
        for batch in train_loader:
            optim.zero_grad()
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch["token_type_ids"],
            ).logits
            loss_fn(logits, batch["label"]).backward()
            optim.step()
        m = common.evaluate_torch(model, val_loader, device)
        print(f"recover epoch {epoch} | val_acc {m['accuracy']:.4f} "
              f"| val_f1 {m['macro_f1']:.4f}")

    # make pruning permanent (remove reparam, keep zeros)
    for module, name in to_prune:
        prune.remove(module, name)

    sparsity = global_sparsity(model)
    out_dir = cfg.MODELS / "pruned"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    test_metrics = common.evaluate_torch(
        model, common.make_loader("test", tokenizer, cfg.BATCH_SIZE), device
    )
    record = {
        "variant": "pruned_fp32",
        "target_sparsity": PRUNE_AMOUNT,
        "achieved_sparsity": round(sparsity, 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
    }
    with open(cfg.OPT_RESULTS / "pruned_metrics.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print("\npruned saved ->", out_dir)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

"""Milestone 4d (stretch) — STRUCTURED pruning for a real latency win.

Unlike unstructured magnitude pruning (which leaves matrix shapes unchanged
and gives no speedup on dense CPU/ONNX kernels), this physically shrinks the
FFN by removing whole intermediate neurons. That reduces FLOPs, so latency
drops on the same dense runtime.

Method (per encoder layer):
  importance[j] = ||W_in[j]||_2 * ||W_out[:, j]||_2   for intermediate neuron j
  keep the top-K neurons -> intermediate_size 512 -> K (default 256)
  rebuild intermediate.dense (out) and output.dense (in) with prune_linear_layer
  update config.intermediate_size, then fine-tune to recover.

Honest note: BERT-tiny size is dominated by the 3.9M-param embedding table, so
structured FFN pruning mainly buys LATENCY, not size. Size is then recovered by
quantizing the structured model (see structured_pruned_int8 in the benchmark).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from transformers.pytorch_utils import prune_linear_layer

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
import common  # noqa: E402
from optimization.export_onnx import export_model  # noqa: E402

KEEP_INTERMEDIATE = 256   # from 512 -> 256 (50% of FFN neurons)
RECOVER_EPOCHS = 5


def _bert_layers(model):
    # BertForSequenceClassification -> .bert.encoder.layer
    return model.bert.encoder.layer


def structured_prune_ffn(model, keep: int) -> None:
    for layer in _bert_layers(model):
        w_in = layer.intermediate.dense.weight.data          # [inter, hidden]
        w_out = layer.output.dense.weight.data               # [hidden, inter]
        importance = w_in.norm(dim=1) * w_out.norm(dim=0)    # [inter]
        keep_idx = torch.sort(torch.topk(importance, keep).indices).values

        layer.intermediate.dense = prune_linear_layer(
            layer.intermediate.dense, keep_idx, dim=0)       # keep output rows
        layer.output.dense = prune_linear_layer(
            layer.output.dense, keep_idx, dim=1)             # keep input cols
    model.config.intermediate_size = keep


def main() -> None:
    torch.manual_seed(cfg.SEED)
    tok = AutoTokenizer.from_pretrained(cfg.MODELS / "baseline")
    model = AutoModelForSequenceClassification.from_pretrained(cfg.MODELS / "baseline")

    before = common.count_params(model)
    orig_inter = model.config.intermediate_size
    structured_prune_ffn(model, KEEP_INTERMEDIATE)
    after = common.count_params(model)
    print(f"intermediate_size {orig_inter} -> {model.config.intermediate_size} | "
          f"params {before:,} -> {after:,} ({100*(before-after)/before:.1f}% fewer)")

    # recover fine-tune
    train_loader = common.make_loader("train", tok, cfg.BATCH_SIZE, shuffle=True)
    val_loader = common.make_loader("val", tok, cfg.BATCH_SIZE)
    optim = AdamW(model.parameters(), lr=cfg.LR / 2, weight_decay=cfg.WEIGHT_DECAY)
    total = len(train_loader) * RECOVER_EPOCHS
    sched = get_linear_schedule_with_warmup(optim, int(cfg.WARMUP_RATIO * total), total)
    ce = torch.nn.CrossEntropyLoss()

    best_f1, best_state = -1.0, None
    for ep in range(1, RECOVER_EPOCHS + 1):
        model.train()
        for b in train_loader:
            optim.zero_grad()
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                           token_type_ids=b["token_type_ids"]).logits
            ce(logits, b["label"]).backward()
            optim.step(); sched.step()
        m = common.evaluate_torch(model, val_loader)
        print(f"recover epoch {ep} | val_acc {m['accuracy']:.4f} | val_f1 {m['macro_f1']:.4f}")
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    out_dir = cfg.MODELS / "structured_pruned"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    test_metrics = common.evaluate_torch(
        model, common.make_loader("test", tok, cfg.BATCH_SIZE))
    record = {
        "variant": "structured_pruned_fp32",
        "kept_intermediate": KEEP_INTERMEDIATE,
        "orig_intermediate": orig_inter,
        "params_before": before,
        "params_after": after,
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
    }
    with open(cfg.OPT_RESULTS / "structured_pruned_metrics.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    # export structured model to ONNX fp32 + int8 (combined structured+quant artifact)
    export_model(
        out_dir,
        cfg.ARTIFACTS / "structured_pruned_fp32.onnx",
        cfg.ARTIFACTS / "structured_pruned_int8.onnx",
    )

    print("\nstructured-pruned saved ->", out_dir)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

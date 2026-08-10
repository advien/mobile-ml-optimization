"""Central config for the Mobile ML Optimization project.

Single source of truth for paths, dataset and model choices so every
script (training, optimization, export, benchmarking) stays reproducible.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_PROCESSED = DATA / "processed"
DATA_SPLITS = DATA / "splits"
BASELINE_EVAL = DATA / "baseline_eval"
OPT_RESULTS = DATA / "optimization_results"

MODELS = ROOT / "models"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

for _p in (DATA_RAW, DATA_PROCESSED, DATA_SPLITS, BASELINE_EVAL,
           OPT_RESULTS, MODELS, ARTIFACTS, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

# --- Dataset -------------------------------------------------------------
# Banking77: 77 fine-grained banking-support intents, short user messages.
# Clean, single-domain, mobile-plausible support/assistant use case.
DATASET_NAME = "mteb/banking77"   # parquet-native mirror (script datasets dropped in datasets>=3)
MAX_SEQ_LEN = 32            # short user phrases -> small max length keeps it fast
VAL_FRACTION = 0.1          # carve a validation split out of train
SEED = 42

# --- Baseline model ------------------------------------------------------
# Google BERT-tiny: 2-layer, hidden 128, ~4.4M params. Genuinely compact,
# leaves clear headroom for quantization / pruning / distillation.
# (Official Google checkpoint — has a proper model_type in its config,
# unlike the legacy prajjwal1 mirror.)
BASE_MODEL = "google/bert_uncased_L-2_H-128_A-2"
# These checkpoints reuse the bert-base-uncased WordPiece vocab (30522);
# load the fast tokenizer from there (they ship no tokenizer.json).
TOKENIZER_NAME = "bert-base-uncased"

# Optional teacher for the distillation variant (larger -> better labels).
TEACHER_MODEL = "google/bert_uncased_L-4_H-256_A-4"   # BERT-mini, ~11M params

# --- Training ------------------------------------------------------------
NUM_EPOCHS = 6
BATCH_SIZE = 32
LR = 5e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

# --- Benchmarking --------------------------------------------------------
BENCH_WARMUP = 20          # warmup inferences before timing
BENCH_RUNS = 200           # timed single-sample inferences (latency)
BENCH_THREADS = 1          # pin to 1 thread to emulate on-device single-core

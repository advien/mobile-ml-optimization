"""Milestone 5/6 — orchestrate the benchmark and build the report.

Runs each available variant in its own subprocess (isolated RSS), collects
the records, and writes:

  reports/benchmark.csv          - raw comparison table
  reports/benchmark_table.md     - markdown table for the README
  reports/latency_vs_quality.png - trade-off scatter
  reports/size_bar.png           - artifact size comparison
  reports/latency_bar.png        - p50/p95 latency comparison

Finally prints a deployment recommendation using a simple, transparent rule.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from benchmark import VARIANTS  # noqa: E402

PYTHON = sys.executable
BENCH = Path(__file__).resolve().parent / "benchmark.py"


def _available(variant: str) -> bool:
    checks = {
        "baseline_fp32_torch": cfg.MODELS / "baseline",
        "torch_int8_dynamic": cfg.MODELS / "baseline",
        "pruned_fp32_torch": cfg.MODELS / "pruned",
        "distilled_fp32_torch": cfg.MODELS / "distilled",
        "structured_pruned_torch": cfg.MODELS / "structured_pruned",
        "onnx_fp32": cfg.ARTIFACTS / "baseline_fp32.onnx",
        "onnx_int8": cfg.ARTIFACTS / "onnx_int8.onnx",
        "structured_onnx_fp32": cfg.ARTIFACTS / "structured_pruned_fp32.onnx",
        "structured_onnx_int8": cfg.ARTIFACTS / "structured_pruned_int8.onnx",
    }
    return checks[variant].exists()


def collect() -> pd.DataFrame:
    records = []
    for v in VARIANTS:
        if not _available(v):
            print(f"skip {v} (artifact missing)")
            continue
        out = Path(tempfile.gettempdir()) / f"bench_{v}.json"
        print(f"running {v} ...")
        subprocess.run([PYTHON, str(BENCH), "--variant", v, "--out", str(out)],
                       check=True)
        records.append(json.loads(out.read_text()))
    return pd.DataFrame(records)


def make_charts(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # latency vs quality trade-off
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df["latency_p50_ms"], df["test_macro_f1"], s=90)
    for _, r in df.iterrows():
        ax.annotate(r["variant"], (r["latency_p50_ms"], r["test_macro_f1"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("latency p50 (ms, 1 thread)")
    ax.set_ylabel("test macro-F1")
    ax.set_title("Quality vs Latency trade-off")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.REPORTS / "latency_vs_quality.png", dpi=130)
    plt.close(fig)

    # size bar
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df["variant"], df["size_mb"])
    ax.set_ylabel("artifact size (MB)")
    ax.set_title("Model artifact size")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(cfg.REPORTS / "size_bar.png", dpi=130)
    plt.close(fig)

    # latency bar (p50 & p95)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df["latency_p50_ms"], width=0.4, label="p50")
    ax.bar([i + 0.2 for i in x], df["latency_p95_ms"], width=0.4, label="p95")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["variant"], rotation=30, ha="right")
    ax.set_ylabel("latency (ms, 1 thread)")
    ax.set_title("Inference latency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.REPORTS / "latency_bar.png", dpi=130)
    plt.close(fig)


def to_markdown(df: pd.DataFrame) -> str:
    """Minimal GH-flavored markdown table (avoids the tabulate dependency)."""
    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows]) + "\n"


# For a MOBILE optimization project the deployment goal is the smallest,
# fastest artifact that stays within an acceptable quality band — not the
# highest raw quality. Accept up to this macro-F1 drop for size/latency wins.
MAX_F1_DROP = 0.02


def recommend(df: pd.DataFrame) -> str:
    """Mobile-aware rule: among variants whose macro-F1 is within MAX_F1_DROP
    of the best, pick the smallest artifact; tie-break by p50 latency then RSS.
    Also surface the quality-max alternative for a generous size/latency budget."""
    best_f1 = df["test_macro_f1"].max()
    floor = best_f1 - MAX_F1_DROP
    eligible = df[df["test_macro_f1"] >= floor].copy()
    eligible = eligible.sort_values(["size_mb", "latency_p50_ms", "rss_mb"])
    win = eligible.iloc[0]

    base = df[df["variant"] == "baseline_fp32_torch"]
    base = base.iloc[0] if len(base) else df.iloc[0]
    qmax = df.sort_values("test_macro_f1", ascending=False).iloc[0]

    size_x = base["size_mb"] / win["size_mb"] if win["size_mb"] else float("nan")
    lat_x = (base["latency_p50_ms"] / win["latency_p50_ms"]
             if win["latency_p50_ms"] else float("nan"))

    msg = (
        f"**Deployment pick (mobile): `{win['variant']}`** — macro-F1 "
        f"{win['test_macro_f1']:.4f} ({win['test_macro_f1'] - best_f1:+.4f} vs best), "
        f"size {win['size_mb']:.2f} MB ({size_x:.1f}x smaller than baseline), "
        f"p50 {win['latency_p50_ms']:.3f} ms ({lat_x:.1f}x faster than baseline), "
        f"RSS {win['rss_mb']:.0f} MB.\n\n"
        f"Rule: smallest & fastest variant whose macro-F1 stays within "
        f"{MAX_F1_DROP:.2f} of the best ({best_f1:.4f})."
    )
    # Only surface a quality-max alternative when it differs from the pick.
    if qmax["variant"] != win["variant"]:
        msg += (
            f"\n\n**Quality-max alternative:** `{qmax['variant']}` at macro-F1 "
            f"{qmax['test_macro_f1']:.4f} (size {qmax['size_mb']:.2f} MB, "
            f"p50 {qmax['latency_p50_ms']:.3f} ms) — pick this only if the size / "
            f"latency budget is generous."
        )
    else:
        msg += "  This variant is also the quality-max — it Pareto-dominates the others."
    return msg


def main() -> None:
    df = collect()
    if df.empty:
        print("no variants available — build models/artifacts first")
        return
    cols = ["variant", "test_accuracy", "test_macro_f1", "size_mb", "load_s",
            "latency_p50_ms", "latency_p95_ms", "latency_mean_ms", "rss_mb",
            "cpu_ms_per_infer_proxy"]
    df = df[cols]

    df.to_csv(cfg.REPORTS / "benchmark.csv", index=False)
    (cfg.REPORTS / "benchmark_table.md").write_text(
        to_markdown(df), encoding="utf-8"
    )
    make_charts(df)

    rec = recommend(df)
    (cfg.REPORTS / "recommendation.md").write_text(rec, encoding="utf-8")

    print("\n=== BENCHMARK ===")
    print(df.to_string(index=False))
    print("\n" + rec)
    print(f"\nreports -> {cfg.REPORTS}")


if __name__ == "__main__":
    main()

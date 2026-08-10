"""Regenerate the report (table, charts, recommendation) from an existing
reports/benchmark.csv — no re-measurement. Useful for iterating on the
recommendation rule without re-running inference.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from run_all import make_charts, recommend, to_markdown  # noqa: E402


def main() -> None:
    csv = cfg.REPORTS / "benchmark.csv"
    if not csv.exists():
        print("no benchmark.csv — run benchmarks/run_all.py first")
        return
    df = pd.read_csv(csv)

    (cfg.REPORTS / "benchmark_table.md").write_text(to_markdown(df), encoding="utf-8")
    make_charts(df)
    rec = recommend(df)
    (cfg.REPORTS / "recommendation.md").write_text(rec, encoding="utf-8")

    print(df.to_string(index=False))
    print("\n" + rec)


if __name__ == "__main__":
    main()

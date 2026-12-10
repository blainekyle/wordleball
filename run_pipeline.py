#!/usr/bin/env python3
"""
Wordleball single-pass end-to-end execution script.

Executes:
  1. build_priors.py  -> updates archive.json & word_pool.json + assertions
  2. solver.py        -> builds _wordle_core.so, runs duplicate-letter tests, caches opener_cache.json
  3. benchmark.py     -> runs all-2026 & leak-free rolling-500 benchmarks vs flat baseline

Detailed logs go to `run.log`; prints one compact structured JSON report to stdout.
"""

from __future__ import annotations

import json

import benchmark
import build_priors
import solver


def main() -> None:
    data_summary = build_priors.build_and_validate()
    engine, _archive, _orig, _ed = benchmark.load_benchmark_environment()
    opener_summary = solver.generate_today_opener_cache(engine=engine)
    bench_summary = benchmark.run_full_benchmark(engine=engine)

    combined = {
        "brand": "Wordleball",
        "data_pipeline": data_summary,
        "opener_cache": opener_summary,
        "benchmark": bench_summary,
    }
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()

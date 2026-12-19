# Wordleball

**Live Dashboard:** https://blainekyle.github.io/wordleball/

Wordleball is a Bayesian, history-aware Wordle solver designed to outperform static/memoryless solvers (like NYT WordleBot) by modeling live 2026 NYT editorial mechanics:

- **Remaining Virgin Curated Pool:** Tracks all official NYT Wordle answers since Puzzle `#0` (`2021-06-19`) and focuses probability on remaining unused curated words.
- **Selective Repeat Cooldown (~4.6-Year Cycle):** Models NYT's February 2026 repeat policy (~11% repeat rate, mean repeat gap ~1,680 puzzles), sharply down-weighting recent answers (`< 3 years`) while keeping vintage 2021-era words live.
- **Additive Log-Odds Rule Lab (`rules_engine.py` + `flight_runner.py`):** Evaluates experimental heuristic rules (including an Empirical Bayes + depletion **Dynamic Repeat Cross-Fade**) via isolated **Flight 1** 1,000-resample paired bootstrap trials and **Flight 2** combined leave-one-out ablation before promoting to `main`.
- **3-Way Benchmark Architecture:** Compares **Wordleball** (Live Bayesian) vs. **WordleBot Baseline** (Tiered Core Memoryless) vs. **Blind NYT Editorial** (All 3,158 Official NYT Eligible Words Uniform) across **All-Time (`#0` → Present)**, **Rolling Last 500**, **All 2026**, and **Trailing 90-Day** windows.

## Embed Live Data (`window.WORDLEBALL_DATA`)

`docs/dashboard_data.js` is updated daily via GitHub Actions and can be embedded cross-origin on any static page:

```html
<script src="https://blainekyle.github.io/wordleball/dashboard_data.js"></script>
<script>
  const wb = window.WORDLEBALL_DATA;
  console.log("Next Opener:", wb.next_puzzle.recommended_opener.word);
  console.log("All-Time Avg:", wb.scorecard.all_time.wordleball_avg);
  console.log("Rolling 500 Avg:", wb.scorecard.rolling_500.wordleball_avg);
</script>
```

## Architecture

| File | Purpose |
| :--- | :--- |
| `_wordle_core.c` | OpenMP + L2-cache-packed C kernel for exact duplicate-letter scoring, weighted Shannon entropy, and branch-and-bound lookahead (`< 15` candidates). |
| `priors.py` | Base 2026 NYT Bayesian prior weight model and cooldown curve. |
| `rules_engine.py` | Zero-leakage additive log-odds feature engine (`DayContext`), dynamic repeat cross-fade, and virgin-dictionary runway projector. |
| `build_priors.py` | Incremental NYT Wordle v2 API ingestion (`archive.json` & `word_pool.json`). |
| `solver.py` | Weighted Shannon entropy + exact expected-remaining-guesses solver (`opener_cache.json`). |
| `benchmark.py` | Incremental Day-0 → Present 3-way causal history cache (`alltime_history_cache.json`) and multi-window benchmark suite. |
| `flight_runner.py` | Two-Flight gated experimental harness with 1,000-resample paired bootstrap, LOO ablation, and monthly freeze promotion (`rules_registry.json`). |
| `publish_dashboard.py` | Daily update orchestrator generating `docs/dashboard_data.js` for GitHub Pages (`docs/index.html`). |
| `.github/workflows/daily_wordle.yml` | Resilient 3-slot daily cron (12:23 AM, 3:17 AM, 6:43 AM EST) updating puzzles and redeploying GitHub Pages automatically. |
| `.github/workflows/flight_audit.yml` | Weekly Sunday Flight 1/2 sweep with automated monthly freeze on the 1st Sunday of each month. |

## Local Usage

```bash
# Compile C kernel & run daily update
gcc -O3 -fopenmp -shared -fPIC -o _wordle_core.so _wordle_core.c -lm
python3 publish_dashboard.py

# Run Two-Flight experimental rule trials
python3 flight_runner.py --run-flight1
python3 flight_runner.py --run-flight2 --freeze
```

---

## License

Released under the [MIT License](LICENSE).

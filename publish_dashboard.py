#!/usr/bin/env python3
"""
Wordleball Daily Update & GitHub Pages Publisher.

Runs the daily autonomous Wordleball pipeline:
  1. Incrementally fetches any new official NYT Wordle puzzles since the last entry
     in `archive.json` and refreshes `word_pool.json` using active `promoted_main` rules.
  2. Solves today's puzzle (strictly leak-free using history < today) to compute
     Wordleball's recommended #1 opener, top ace-eligible unused opener, and head-to-head
     solve trace vs. the flat-prior NYT WordleBot baseline.
  3. Updates `opener_cache.json` for the live upcoming pool and refreshes
     `benchmark_results.json` when the archive or active rules have changed.
  4. Writes `docs/dashboard_data.js` (cross-origin embeddable `window.WORDLEBALL_DATA`)
     for GitHub Pages (`docs/index.html`) and external embeds (e.g. bstr.video).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import benchmark
import build_priors
import solver
from priors import PriorConfig, classify_word_status, compute_weights_with_rules
from rules_engine import REGISTRY_PATH, DayContext, get_rules_by_status, load_registry

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DASHBOARD_JS_PATH = DOCS_DIR / "dashboard_data.js"
LOG_PATH = BASE_DIR / "run.log"


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("wordleball.publish")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)
    return logger


def _two_three_stats(dist: Dict[str, int], total: int) -> Dict[str, object]:
    c2 = int(dist.get("2", 0))
    c3 = int(dist.get("3", 0))
    c23 = c2 + c3
    return {
        "twos": c2,
        "threes": c3,
        "two_or_three_count": c23,
        "two_or_three_pct": round(100.0 * c23 / max(1, total), 1),
    }


def _solve_today_head_to_head(
    engine: solver.WordleSolverEngine,
    archive: List[Dict[str, object]],
    original_curated: set[str],
    base_editorial_3158: set[str],
    promoted_rules: List,
) -> Dict[str, object]:
    """Strictly leak-free prediction & solve for the latest puzzle in archive.json."""
    today_idx = len(archive) - 1
    row = archive[today_idx]
    pidx = int(row["puzzle_index"])
    date_iso = str(row["date"])
    secret = str(row["solution"])

    # Strictly history < today_idx
    last_used_map: Dict[str, int] = {}
    known_editorial: set[str] = set(base_editorial_3158)
    for prev in archive[:today_idx]:
        ps = str(prev["solution"])
        last_used_map[ps] = int(prev["puzzle_index"])
        if ps not in original_curated:
            known_editorial.add(ps)

    bayes_cfg = PriorConfig(mode="bayesian")
    flat_cfg = PriorConfig(mode="flat_baseline")

    day_ctx = DayContext.from_history(
        puzzle_index=pidx,
        date_iso=date_iso,
        history_prior=archive[:today_idx],
        original_curated=original_curated,
        known_editorial=known_editorial,
        last_used_map=last_used_map,
    )
    today_weights, today_statuses = compute_weights_with_rules(
        engine.targets,
        original_curated,
        known_editorial,
        last_used_map,
        pidx,
        cfg=bayes_cfg,
        active_rules=promoted_rules,
        day_ctx=day_ctx,
    )
    unused_today = {w for w, st in zip(engine.targets, today_statuses) if st == "unused"}
    status_by_target = {w: st for w, st in zip(engine.targets, today_statuses)}

    # Rank today's pre-solve openers
    cand_indices = [i for i, w in enumerate(today_weights) if w > 0.0]
    w_sum = sum(today_weights[i] for i in cand_indices)
    cand_probs = [today_weights[i] / w_sum for i in cand_indices]
    best_g, best_ent, _best_sc, top_list = engine.rank_guesses_entropy(
        cand_indices, cand_probs, win_bonus=solver.DEFAULT_WIN_BONUS, top_k=5
    )
    top_unused = engine.find_best_subset_opener(unused_today)

    wb_game = engine.solve_game(
        secret, today_weights, opener_idx=best_g, max_turns=6, win_bonus=solver.DEFAULT_WIN_BONUS
    )

    flat_weights, _ = compute_weights_with_rules(
        engine.targets, original_curated, base_editorial_3158, {}, pidx, cfg=flat_cfg
    )
    bot_game = engine.solve_game(
        secret, flat_weights, max_turns=6, win_bonus=solver.DEFAULT_WIN_BONUS
    )

    b_u = int(wb_game["guesses_used"])
    f_u = int(bot_game["guesses_used"])
    outcome = "win" if b_u < f_u else ("tie" if b_u == f_u else "behind")

    pre_status = classify_word_status(
        secret in original_curated, secret in known_editorial, last_used_map.get(secret), pidx, bayes_cfg
    )

    return {
        "date": date_iso,
        "puzzle_index": pidx,
        "answer": secret.upper(),
        "is_repeat": bool(row["is_repeat"]),
        "pre_puzzle_status": pre_status,
        "recommended_opener": {
            "word": engine.guesses[best_g].upper(),
            "entropy_bits": round(best_ent, 3),
            "status": status_by_target.get(engine.guesses[best_g], "valid_guess_only"),
        },
        "top_unused_opener": {
            "word": str(top_unused["word"]).upper(),
            "entropy_bits": round(float(top_unused["entropy_bits"]), 3),
            "status": "unused",
        } if top_unused else None,
        "top_5_openers": [
            {
                "rank": idx + 1,
                "word": engine.guesses[g].upper(),
                "entropy_bits": round(ent, 3),
                "status": status_by_target.get(engine.guesses[g], "valid_guess_only"),
            }
            for idx, (g, ent, _sc) in enumerate(top_list)
        ],
        "wordleball_solve": {
            "guesses_used": b_u if wb_game["solved"] else None,
            "solved": bool(wb_game["solved"]),
            "sequence": [w.upper() for w in wb_game["guesses"]],
            "patterns": wb_game["patterns"],
        },
        "wordlebot_solve": {
            "guesses_used": f_u if bot_game["solved"] else None,
            "solved": bool(bot_game["solved"]),
            "sequence": [w.upper() for w in bot_game["guesses"]],
            "patterns": bot_game["patterns"],
        },
        "outcome": outcome,
        "guesses_saved_today": f_u - b_u,
    }


def publish(force_benchmark: bool = False) -> Dict[str, object]:
    logger = setup_logger()
    logger.info("=== Wordleball: Starting publish_dashboard.py ===")
    t0 = time.time()

    registry = load_registry(REGISTRY_PATH)
    promoted_rules = get_rules_by_status(registry, "promoted_main")
    promoted_ids = [r.rule_id for r in promoted_rules]

    # Step 1: Incrementally fetch new NYT puzzles & rebuild word_pool.json
    data_summary = build_priors.build_and_validate(active_rules=promoted_rules)

    # Step 2: Load shared solver engine once
    engine, archive, original_curated, base_editorial_3158 = benchmark.load_benchmark_environment(logger)

    # Step 3: Refresh opener_cache.json for upcoming live puzzle
    opener_summary = solver.generate_today_opener_cache(engine=engine)
    opener_cache = json.loads(solver.OPENER_CACHE_PATH.read_text(encoding="utf-8"))

    # Step 4: Refresh benchmark_results.json if needed (or forced)
    archive_end = str(archive[-1]["date"])
    need_bench = force_benchmark or (not benchmark.RESULTS_PATH.exists())
    if not need_bench:
        try:
            existing_bench = json.loads(benchmark.RESULTS_PATH.read_text(encoding="utf-8"))
            meta = existing_bench.get("benchmark_meta", {})
            if not str(meta.get("archive_range", "")).endswith(archive_end):
                need_bench = True
            elif meta.get("active_promoted_rules", []) != promoted_ids:
                need_bench = True
            elif "recent_14_days" not in existing_bench:
                need_bench = True
        except Exception:
            need_bench = True

    if need_bench:
        bench_summary = benchmark.run_full_benchmark(engine=engine, active_rules=promoted_rules)
    else:
        bench_summary = json.loads(benchmark.RESULTS_PATH.read_text(encoding="utf-8"))
        logger.info("Reused up-to-date benchmark_results.json for %s", archive_end)

    # Step 5: Compute today's leak-free head-to-head prediction & solve
    today_card = _solve_today_head_to_head(engine, archive, original_curated, base_editorial_3158, promoted_rules)

    # Step 6: Assemble plain-English dashboard payload
    r500_wb = bench_summary["rolling_last_500_puzzles"]["wordleball_solver"]
    r500_bot = bench_summary["rolling_last_500_puzzles"]["flat_prior_wordlebot_baseline"]
    y26_wb = bench_summary["all_2026_puzzles"]["wordleball_solver"]
    y26_bot = bench_summary["all_2026_puzzles"]["flat_prior_wordlebot_baseline"]
    rep_era = bench_summary["all_2026_puzzles"]["post_feb2_repeat_era"]

    r500_wb_23 = _two_three_stats(r500_wb["guess_distribution"], int(r500_wb["puzzles"]))
    r500_bot_23 = _two_three_stats(r500_bot["guess_distribution"], int(r500_bot["puzzles"]))
    y26_wb_23 = _two_three_stats(y26_wb["guess_distribution"], int(y26_wb["puzzles"]))
    y26_bot_23 = _two_three_stats(y26_bot["guess_distribution"], int(y26_bot["puzzles"]))

    pool_counts = data_summary["word_pool"]["tier_counts"]
    orig_total = int(data_summary["word_pool"]["original_curated_count"])
    unused_rem = int(pool_counts["unused"])
    mean_gap_puzzles = data_summary["archive"].get("mean_repeat_gap_puzzles") or 1670.0

    # Format rules lab cleanly for layman UI
    def _format_rule_card(r: Dict[str, object]) -> Dict[str, object]:
        f1 = r.get("flight1_result")
        f1_500 = f1.get("rolling_500") if isinstance(f1, dict) else None
        return {
            "id": r["id"],
            "name": r["name"],
            "status": r["status"],
            "beta": r["beta"],
            "summary": r.get("plain_english_summary", ""),
            "hypothesis": r.get("hypothesis", ""),
            "updated_at": r.get("updated_at"),
            "flight1_delta": f1_500["mean_paired_delta"] if f1_500 else None,
            "flight1_ci_95": [f1_500["ci_95_low"], f1_500["ci_95_high"]] if f1_500 else None,
            "flight1_wins_losses": f"{f1_500['wins']}W / {f1_500['losses']}L" if f1_500 else None,
            "flight1_gate_notes": f1_500["gate_notes"] if f1_500 else "Queued for Flight 1",
        }

    all_rules = registry.get("rules", [])
    rules_by_tier = {
        "promoted_main": [_format_rule_card(r) for r in all_rules if r.get("status") == "promoted_main"],
        "flight2_staging": [_format_rule_card(r) for r in all_rules if r.get("status") == "flight2_staging"],
        "flight1_isolated": [_format_rule_card(r) for r in all_rules if r.get("status") == "flight1_isolated"],
        "rejected": [_format_rule_card(r) for r in all_rules if r.get("status") == "rejected"],
    }

    next_top_unused = opener_cache.get("top_unused_opener")
    dashboard_payload = {
        "brand": "Wordleball",
        "tagline": "Beating WordleBot by playing the live 2026 NYT word pool, not a static dictionary.",
        "version": registry["main_version"],
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "today": today_card,
        "next_puzzle": {
            "date": opener_cache["reference_date"],
            "puzzle_index": opener_cache["reference_puzzle_index"],
            "recommended_opener": {
                "word": str(opener_cache["best_opener"]).upper(),
                "entropy_bits": round(float(opener_cache["best_opener_entropy_bits"]), 3),
                "status": opener_cache["top_openers"][0]["status"],
            },
            "top_unused_opener": {
                "word": str(next_top_unused["word"]).upper(),
                "entropy_bits": round(float(next_top_unused["entropy_bits"]), 3),
                "status": "unused",
            } if next_top_unused else None,
            "top_5_openers": [
                {
                    "rank": item["rank"],
                    "word": str(item["word"]).upper(),
                    "entropy_bits": round(float(item["entropy_bits"]), 3),
                    "status": item["status"],
                }
                for item in opener_cache["top_openers"][:5]
            ],
            "effective_target_pool": opener_cache["effective_target_pool"],
            "prior_entropy_bits": round(float(opener_cache["prior_entropy_bits"]), 3),
        },
        "scorecard": {
            "rolling_500": {
                "label": "Last 500 Puzzles (Leak-Free)",
                "puzzles": r500_wb["puzzles"],
                "date_range": bench_summary["benchmark_meta"]["rolling_500_range"],
                "wordleball_avg": r500_wb["average_guesses"],
                "wordlebot_avg": r500_bot["average_guesses"],
                "guesses_saved": round(float(r500_bot["average_guesses"]) - float(r500_wb["average_guesses"]), 4),
                "delta": bench_summary["rolling_last_500_puzzles"]["score_delta_vs_flat_baseline"],
                "win_rate_pct": r500_wb["win_rate_pct"],
                "failures": r500_wb["failure_count"],
                "wordlebot_failures": r500_bot["failure_count"],
                "wordleball_2_3": r500_wb_23,
                "wordlebot_2_3": r500_bot_23,
                "wordleball_dist": r500_wb["guess_distribution"],
                "wordlebot_dist": r500_bot["guess_distribution"],
            },
            "all_2026": {
                "label": "All 2026 Puzzles",
                "puzzles": y26_wb["puzzles"],
                "date_range": bench_summary["benchmark_meta"]["all_2026_range"],
                "wordleball_avg": y26_wb["average_guesses"],
                "wordlebot_avg": y26_bot["average_guesses"],
                "guesses_saved": round(float(y26_bot["average_guesses"]) - float(y26_wb["average_guesses"]), 4),
                "delta": bench_summary["all_2026_puzzles"]["score_delta_vs_flat_baseline"],
                "win_rate_pct": y26_wb["win_rate_pct"],
                "failures": y26_wb["failure_count"],
                "wordlebot_failures": y26_bot["failure_count"],
                "wordleball_2_3": y26_wb_23,
                "wordlebot_2_3": y26_bot_23,
                "wordleball_dist": y26_wb["guess_distribution"],
                "wordlebot_dist": y26_bot["guess_distribution"],
                "repeat_era_puzzles": rep_era["puzzles"],
                "repeat_era_wordleball_avg": rep_era["wordleball_avg"],
                "repeat_era_wordlebot_avg": rep_era["flat_baseline_avg"],
                "repeat_era_saved": round(float(rep_era["flat_baseline_avg"]) - float(rep_era["wordleball_avg"]), 4),
            },
        },
        "pool_countdown": {
            "total_puzzles_played": data_summary["archive"]["total_puzzles"],
            "original_curated_total": orig_total,
            "unused_remaining": unused_rem,
            "unused_pct_of_original": round(100.0 * unused_rem / max(1, orig_total), 1),
            "used_vintage": int(pool_counts["used_vintage"]),
            "used_recent": int(pool_counts["used_recent"]),
            "editorial_extra": int(pool_counts["editorial_extra"]),
            "valid_guess_only": int(pool_counts["valid_guess_only"]),
            "tier_prob_mass_pct": {
                k: round(100.0 * float(v), 1)
                for k, v in data_summary["word_pool"]["tier_prob_mass"].items()
            },
            "repeats_in_2026": data_summary["archive"]["repeats_since_2026_02_02"],
            "repeat_rate_pct": data_summary["archive"]["repeat_rate_since_feb2_pct"],
            "mean_repeat_gap_years": round(float(mean_gap_puzzles) / 365.25, 1),
        },
        "recent_14_days": bench_summary["recent_14_days"],
        "rules_lab": {
            "main_version": registry["main_version"],
            "v1_0_baseline_avg": registry["v1_0_baseline"]["rolling_500_avg"],
            "current_main_avg": registry["current_main_metrics"]["rolling_500_avg"],
            "changelog": list(reversed(registry.get("changelog", []))),
            "tiers": rules_by_tier,
        },
    }

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    js_content = (
        "// Auto-generated by Wordleball publish_dashboard.py\n"
        "// Safe for cross-origin <script src=\"...\"> embedding (e.g. GitHub Pages or bstr.video)\n"
        "(function (global) {\n"
        f"  global.WORDLEBALL_DATA = {json.dumps(dashboard_payload, indent=2)};\n"
        "})(typeof window !== \"undefined\" ? window : globalThis);\n"
    )
    DASHBOARD_JS_PATH.write_text(js_content, encoding="utf-8")

    elapsed = round(time.time() - t0, 2)
    logger.info("Published %s (%d bytes) in %.2fs", DASHBOARD_JS_PATH, len(js_content), elapsed)

    return {
        "brand": "Wordleball",
        "status": "ok",
        "version": registry["main_version"],
        "archive_end_date": archive_end,
        "today_puzzle": {
            "date": today_card["date"],
            "puzzle_index": today_card["puzzle_index"],
            "answer": today_card["answer"],
            "recommended_opener": today_card["recommended_opener"]["word"],
            "top_unused_opener": today_card["top_unused_opener"]["word"] if today_card["top_unused_opener"] else None,
            "wordleball_guesses": today_card["wordleball_solve"]["guesses_used"],
            "wordlebot_guesses": today_card["wordlebot_solve"]["guesses_used"],
            "outcome": today_card["outcome"],
        },
        "next_puzzle_opener": dashboard_payload["next_puzzle"]["recommended_opener"]["word"],
        "next_puzzle_unused_opener": dashboard_payload["next_puzzle"]["top_unused_opener"]["word"] if dashboard_payload["next_puzzle"]["top_unused_opener"] else None,
        "rolling_500_avg": dashboard_payload["scorecard"]["rolling_500"]["wordleball_avg"],
        "rolling_500_delta_vs_wordlebot": dashboard_payload["scorecard"]["rolling_500"]["delta"],
        "all_2026_avg": dashboard_payload["scorecard"]["all_2026"]["wordleball_avg"],
        "all_2026_delta_vs_wordlebot": dashboard_payload["scorecard"]["all_2026"]["delta"],
        "unused_remaining": unused_rem,
        "dashboard_data_js_bytes": len(js_content),
        "runtime_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wordleball Daily Update & GitHub Pages Publisher")
    parser.add_argument("--force-benchmark", action="store_true", help="Force full rolling-500 benchmark recomputation.")
    args = parser.parse_args()
    summary = publish(force_benchmark=args.force_benchmark)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

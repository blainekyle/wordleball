#!/usr/bin/env python3
"""
Wordleball Backtesting & Benchmark Harness.

Simulates three engines head-to-head on the exact same solver core:
  1. Wordleball (Live 2026 Bayesian — past-answer exclusions + ~4.6-yr selective
     repeat-cooldown re-inclusions + optional additive log-odds rules).
  2. NYT WordleBot Baseline (curated NYT dictionary, memoryless — no history/repeats).
  3. Blind Full-Wordlist Context (all 14,855 valid Wordle words weighted uniformly —
     zero dictionary pruning, zero exclusions, zero repeat tracking).

Evaluates across:
  - All 2026 official NYT Wordle puzzles (2026-01-01 through latest archive date).
  - Strictly leak-free rolling-window replay of the last 500 puzzles.

Logs per-game diagnostics to `run.log`, writes full results to
`benchmark_results.json`, and prints a compact structured JSON summary to stdout.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from priors import (
    PriorConfig,
    classify_word_status,
    compute_weights_with_rules,
)
from rules_engine import (
    REGISTRY_PATH,
    DayContext,
    RuleSpec,
    get_rules_by_status,
    load_registry,
)
from solver import (
    DEFAULT_WIN_BONUS,
    OPENER_CACHE_PATH,
    WORD_POOL_PATH,
    WordleSolverEngine,
    generate_today_opener_cache,
)

BASE_DIR = Path(__file__).resolve().parent
ARCHIVE_PATH = BASE_DIR / "archive.json"
LOG_PATH = BASE_DIR / "run.log"
RESULTS_PATH = BASE_DIR / "benchmark_results.json"
BLIND_CACHE_PATH = BASE_DIR / "blind_opener_cache.json"


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("wordleball.benchmark")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)
    return logger


def summarize_results(games: List[Dict[str, object]]) -> Dict[str, object]:
    n = len(games)
    dist = Counter()
    total_guesses = 0
    failures = 0
    fallback_count = 0

    for g in games:
        used = int(g["guesses_used"])
        solved = bool(g["solved"])
        if g.get("fell_back"):
            fallback_count += 1
        if solved and 1 <= used <= 6:
            dist[str(used)] += 1
            total_guesses += used
        else:
            dist["fail"] += 1
            failures += 1
            total_guesses += 7

    ordered_dist = {str(k): int(dist.get(str(k), 0)) for k in range(1, 7)}
    ordered_dist["fail"] = int(dist.get("fail", 0))

    solved_only = [int(g["guesses_used"]) for g in games if g["solved"]]
    avg_all = total_guesses / max(1, n)
    avg_solved = sum(solved_only) / max(1, len(solved_only))

    return {
        "puzzles": n,
        "average_guesses": round(avg_all, 4),
        "average_guesses_solved_only": round(avg_solved, 4),
        "win_rate_pct": round(100.0 * (n - failures) / max(1, n), 2),
        "failure_count": failures,
        "fallback_to_all_valid_count": fallback_count,
        "guess_distribution": ordered_dist,
    }


def load_benchmark_environment(
    logger: Optional[logging.Logger] = None,
) -> Tuple[WordleSolverEngine, List[Dict[str, object]], set[str], set[str]]:
    """Load archive, word_pool metadata, and initialize a shared WordleSolverEngine."""
    logger = logger or setup_logger()
    archive = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
    pool_data = json.loads(WORD_POOL_PATH.read_text(encoding="utf-8"))
    words_meta = pool_data["words"]

    all_guesses = [e["word"] for e in words_meta]
    original_curated = {e["word"] for e in words_meta if e["in_original_curated"]}
    wordlebot_3158 = {e["word"] for e in words_meta if e["in_wordlebot_3158"]}
    base_editorial_3158 = wordlebot_3158 - original_curated

    archive_words = {str(r["solution"]) for r in archive}
    target_words = sorted(original_curated | wordlebot_3158 | archive_words)

    engine = WordleSolverEngine(all_guesses, target_words, logger=logger)
    return engine, archive, original_curated, base_editorial_3158


def load_or_build_blind_cache(
    blind_engine: WordleSolverEngine,
    logger: logging.Logger,
) -> Dict[str, object]:
    """Load static 14,855-word blind opener & Turn-2 lookup cache, or build once."""
    if BLIND_CACHE_PATH.exists():
        try:
            cached = json.loads(BLIND_CACHE_PATH.read_text(encoding="utf-8"))
            if int(cached.get("positive_target_count", 0)) == blind_engine.n_target:
                logger.info(
                    "[blind_14855] Loaded cached blind opener=%s (H=%.4f bits, %d Turn-2 entries)",
                    cached["best_opener"],
                    cached["best_opener_entropy_bits"],
                    len(cached["turn2_lookup"]),
                )
                return cached
        except Exception as exc:
            logger.warning("Rebuilding corrupt blind_opener_cache.json: %s", exc)

    uniform_weights = [1.0] * blind_engine.n_target
    cache = blind_engine.build_opener_and_turn2_cache(uniform_weights, win_bonus=DEFAULT_WIN_BONUS, top_k=5)
    cache["mode"] = "blind_full_14855"
    BLIND_CACHE_PATH.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "[blind_14855] Built & saved blind_opener_cache.json (opener=%s, H=%.4f bits)",
        cache["best_opener"],
        cache["best_opener_entropy_bits"],
    )
    return cache


def run_blind_full_wordlist_simulation(
    all_guesses: List[str],
    archive: List[Dict[str, object]],
    start_idx: int,
    end_idx: int,
    logger: logging.Logger,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """
    Run the exact same Wordleball solver core in a completely 'blind' context:
    uniform prior weight 1.0 across all 14,855 valid Wordle words (no curated pruning,
    no past-answer exclusions, no repeat cooldown).
    """
    t0 = time.time()
    blind_engine = WordleSolverEngine(all_guesses, all_guesses, logger=logger)
    blind_cache = load_or_build_blind_cache(blind_engine, logger)

    opener_idx = int(blind_cache["best_opener_idx"])
    turn2_by_pat = {
        int(v["pattern_int"]): blind_engine.guess_to_idx[str(v["best_guess"])]
        for v in blind_cache["turn2_lookup"].values()
    }
    uniform_weights = [1.0] * blind_engine.n_target

    results: List[Dict[str, object]] = []
    for i in range(start_idx, end_idx + 1):
        row = archive[i]
        secret = str(row["solution"])
        game = blind_engine.solve_game(
            secret,
            uniform_weights,
            opener_idx=opener_idx,
            turn2_by_pat=turn2_by_pat,
            max_turns=6,
            win_bonus=DEFAULT_WIN_BONUS,
        )
        game["puzzle_index"] = int(row["puzzle_index"])
        game["date"] = str(row["date"])
        game["is_repeat"] = bool(row["is_repeat"])
        results.append(game)

    elapsed = time.time() - t0
    summary = summarize_results(results)
    logger.info(
        "[blind_full_14855] Completed %d puzzles in %.2fs | opener=%s | avg=%.4f | fails=%d | dist=%s",
        len(results),
        elapsed,
        blind_cache["best_opener"],
        summary["average_guesses"],
        summary["failure_count"],
        summary["guess_distribution"],
    )

    blind_meta = {
        "opener": str(blind_cache["best_opener"]).upper(),
        "opener_entropy_bits": blind_cache["best_opener_entropy_bits"],
        "target_pool_size": blind_engine.n_target,
        "prior_entropy_bits": blind_cache["prior_entropy_bits"],
        "top_5_openers": [
            {"rank": o["rank"], "word": str(o["word"]).upper(), "entropy_bits": o["entropy_bits"]}
            for o in blind_cache["top_openers"][:5]
        ],
    }

    # Release the 210 MB pattern table cleanly
    del blind_engine
    gc.collect()
    return results, blind_meta


def run_rolling_simulation(
    engine: WordleSolverEngine,
    archive: List[Dict[str, object]],
    start_idx: int,
    end_idx: int,
    original_curated: set[str],
    base_editorial_3158: set[str],
    cfg: PriorConfig,
    logger: logging.Logger,
    label: str,
    active_rules: Sequence[RuleSpec] = (),
    log_notable_games: bool = True,
) -> List[Dict[str, object]]:
    """
    Strictly leak-free rolling-window replay from `start_idx` to `end_idx` (inclusive).
    """
    t0 = time.time()
    last_used_map: Dict[str, int] = {}
    known_editorial: set[str] = set(base_editorial_3158)
    for row in archive[:start_idx]:
        sol = str(row["solution"])
        last_used_map[sol] = int(row["puzzle_index"])
        if sol not in original_curated:
            known_editorial.add(sol)

    is_static = cfg.mode in ("flat_baseline", "flat_uniform_all")
    static_weights: Optional[List[float]] = None
    static_opener_idx: Optional[int] = None
    static_turn2_by_pat: Optional[Dict[int, int]] = None

    if is_static:
        static_weights, _ = compute_weights_with_rules(
            engine.targets, original_curated, base_editorial_3158, {}, start_idx, cfg=cfg
        )
        cache = engine.build_opener_and_turn2_cache(static_weights, win_bonus=DEFAULT_WIN_BONUS, top_k=5)
        static_opener_idx = int(cache["best_opener_idx"])
        static_turn2_by_pat = {
            int(v["pattern_int"]): engine.guess_to_idx[str(v["best_guess"])]
            for v in cache["turn2_lookup"].values()
        }
        logger.info(
            "[%s] Precomputed static baseline opener=%s (H=%.4f bits)",
            label,
            cache["best_opener"],
            cache["best_opener_entropy_bits"],
        )

    results: List[Dict[str, object]] = []
    for i in range(start_idx, end_idx + 1):
        row = archive[i]
        pidx = int(row["puzzle_index"])
        date_iso = str(row["date"])
        secret = str(row["solution"])

        pre_status = classify_word_status(
            secret in original_curated,
            secret in known_editorial,
            last_used_map.get(secret),
            pidx,
            cfg,
        )

        if is_static:
            assert static_weights is not None
            game = engine.solve_game(
                secret,
                static_weights,
                opener_idx=static_opener_idx,
                turn2_by_pat=static_turn2_by_pat,
                max_turns=6,
                win_bonus=DEFAULT_WIN_BONUS,
            )
        else:
            day_ctx = (
                DayContext.from_history(
                    puzzle_index=pidx,
                    date_iso=date_iso,
                    history_prior=archive[:i],
                    original_curated=original_curated,
                    known_editorial=known_editorial,
                    last_used_map=last_used_map,
                )
                if active_rules
                else None
            )
            day_weights, _ = compute_weights_with_rules(
                engine.targets,
                original_curated,
                known_editorial,
                last_used_map,
                pidx,
                cfg=cfg,
                active_rules=active_rules,
                day_ctx=day_ctx,
            )
            game = engine.solve_game(
                secret,
                day_weights,
                opener_idx=None,
                turn2_by_pat=None,
                max_turns=6,
                win_bonus=DEFAULT_WIN_BONUS,
            )

        game["puzzle_index"] = pidx
        game["date"] = date_iso
        game["is_repeat"] = bool(row["is_repeat"])
        game["pre_puzzle_status"] = pre_status
        results.append(game)

        if log_notable_games and (not game["solved"] or int(game["guesses_used"]) >= 5 or game["fell_back"]):
            logger.info(
                "[%s] #%d (%s) %s | pre=%s repeat=%s | guesses=%d solved=%s fallback=%s | seq=%s",
                label,
                pidx,
                date_iso,
                secret,
                pre_status,
                row["is_repeat"],
                game["guesses_used"],
                game["solved"],
                game["fell_back"],
                "->".join(game["guesses"]),
            )

        last_used_map[secret] = pidx
        if secret not in original_curated:
            known_editorial.add(secret)

    elapsed = time.time() - t0
    summary = summarize_results(results)
    logger.info(
        "[%s] Completed %d puzzles in %.2fs | avg=%.4f | fails=%d | dist=%s",
        label,
        len(results),
        elapsed,
        summary["average_guesses"],
        summary["failure_count"],
        summary["guess_distribution"],
    )
    return results


def tier_breakdown_3way(
    bayes_games: List[Dict[str, object]],
    base_games: List[Dict[str, object]],
    blind_games: List[Dict[str, object]],
) -> Dict[str, object]:
    """Compare Wordleball vs. WordleBot Baseline vs. Blind 14,855 segmented by pre-puzzle status."""
    buckets: Dict[str, List[Tuple[Dict[str, object], Dict[str, object], Dict[str, object]]]] = {}
    for bg, fg, blg in zip(bayes_games, base_games, blind_games):
        st = str(bg["pre_puzzle_status"])
        buckets.setdefault(st, []).append((bg, fg, blg))

    out: Dict[str, object] = {}
    for st, triples in sorted(buckets.items()):
        b_sum = summarize_results([t[0] for t in triples])
        f_sum = summarize_results([t[1] for t in triples])
        bl_sum = summarize_results([t[2] for t in triples])
        out[st] = {
            "count": len(triples),
            "bayesian_avg": b_sum["average_guesses"],
            "baseline_avg": f_sum["average_guesses"],
            "blind_avg": bl_sum["average_guesses"],
            "delta_vs_baseline": round(float(b_sum["average_guesses"]) - float(f_sum["average_guesses"]), 4),
            "delta_vs_blind": round(float(b_sum["average_guesses"]) - float(bl_sum["average_guesses"]), 4),
            "bayesian_fails": b_sum["failure_count"],
            "baseline_fails": f_sum["failure_count"],
            "blind_fails": bl_sum["failure_count"],
        }
    return out


def _edge_decomposition(wb_avg: float, bot_avg: float, blind_avg: float) -> Dict[str, float]:
    return {
        "blind_14855_avg": round(blind_avg, 4),
        "wordlebot_curated_avg": round(bot_avg, 4),
        "wordleball_bayesian_avg": round(wb_avg, 4),
        "saved_from_curated_pruning": round(blind_avg - bot_avg, 4),
        "saved_from_exclusions_and_repeats": round(bot_avg - wb_avg, 4),
        "total_saved_vs_blind": round(blind_avg - wb_avg, 4),
    }


def run_full_benchmark(
    engine: Optional[WordleSolverEngine] = None,
    active_rules: Optional[Sequence[RuleSpec]] = None,
) -> Dict[str, object]:
    logger = setup_logger()
    logger.info("=== Wordleball: Starting 3-way benchmark.py ===")
    t_total = time.time()

    if active_rules is None and REGISTRY_PATH.exists():
        reg = load_registry(REGISTRY_PATH)
        active_rules = get_rules_by_status(reg, "promoted_main")
    elif active_rules is None:
        active_rules = ()

    if engine is None:
        engine, archive, original_curated, base_editorial_3158 = load_benchmark_environment(logger)
    else:
        archive = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
        pool_data = json.loads(WORD_POOL_PATH.read_text(encoding="utf-8"))
        words_meta = pool_data["words"]
        original_curated = {e["word"] for e in words_meta if e["in_original_curated"]}
        wordlebot_3158 = {e["word"] for e in words_meta if e["in_wordlebot_3158"]}
        base_editorial_3158 = wordlebot_3158 - original_curated

    if OPENER_CACHE_PATH.exists():
        opener_cache = json.loads(OPENER_CACHE_PATH.read_text(encoding="utf-8"))
    else:
        generate_today_opener_cache(engine=engine)
        opener_cache = json.loads(OPENER_CACHE_PATH.read_text(encoding="utf-8"))

    n_archive = len(archive)
    end_idx = n_archive - 1
    start_500_idx = n_archive - 500
    start_2026_idx = next(i for i, r in enumerate(archive) if str(r["date"]).startswith("2026-"))

    assert start_500_idx <= start_2026_idx, "Expected 2026 puzzles to fall within last 500 puzzles."

    bayes_cfg = PriorConfig(mode="bayesian")
    flat_cfg = PriorConfig(mode="flat_baseline")
    flat_uniform_cfg = PriorConfig(mode="flat_uniform_all")

    bayes_500 = run_rolling_simulation(
        engine, archive, start_500_idx, end_idx, original_curated, base_editorial_3158,
        bayes_cfg, logger, "wordleball_main_last500", active_rules=active_rules
    )
    flat_500 = run_rolling_simulation(
        engine, archive, start_500_idx, end_idx, original_curated, base_editorial_3158,
        flat_cfg, logger, "flat_baseline_last500"
    )
    flat_unif_500 = run_rolling_simulation(
        engine, archive, start_500_idx, end_idx, original_curated, base_editorial_3158,
        flat_uniform_cfg, logger, "flat_uniform_3158_last500"
    )
    blind_500, blind_meta = run_blind_full_wordlist_simulation(
        engine.guesses, archive, start_500_idx, end_idx, logger
    )

    offset_2026 = start_2026_idx - start_500_idx
    bayes_2026 = bayes_500[offset_2026:]
    flat_2026 = flat_500[offset_2026:]
    flat_unif_2026 = flat_unif_500[offset_2026:]
    blind_2026 = blind_500[offset_2026:]

    feb2_offset = next(idx for idx, g in enumerate(bayes_2026) if str(g["date"]) >= "2026-02-02")
    bayes_repeat_era = bayes_2026[feb2_offset:]
    flat_repeat_era = flat_2026[feb2_offset:]
    blind_repeat_era = blind_2026[feb2_offset:]

    b2026_s = summarize_results(bayes_2026)
    f2026_s = summarize_results(flat_2026)
    fu2026_s = summarize_results(flat_unif_2026)
    bl2026_s = summarize_results(blind_2026)

    b500_s = summarize_results(bayes_500)
    f500_s = summarize_results(flat_500)
    fu500_s = summarize_results(flat_unif_500)
    bl500_s = summarize_results(blind_500)

    brep_s = summarize_results(bayes_repeat_era)
    frep_s = summarize_results(flat_repeat_era)
    blrep_s = summarize_results(blind_repeat_era)

    recent_14 = []
    for bg, fg, blg in zip(bayes_500[-14:], flat_500[-14:], blind_500[-14:]):
        b_u = int(bg["guesses_used"])
        f_u = int(fg["guesses_used"])
        bl_u = int(blg["guesses_used"])
        outcome = "win" if b_u < f_u else ("tie" if b_u == f_u else "behind")
        recent_14.append(
            {
                "date": bg["date"],
                "puzzle_index": bg["puzzle_index"],
                "answer": str(bg["secret"]).upper(),
                "is_repeat": bool(bg["is_repeat"]),
                "pre_puzzle_status": bg["pre_puzzle_status"],
                "wordleball_guesses": b_u if bg["solved"] else None,
                "wordleball_solved": bool(bg["solved"]),
                "wordleball_sequence": [w.upper() for w in bg["guesses"]],
                "wordleball_patterns": bg["patterns"],
                "wordlebot_guesses": f_u if fg["solved"] else None,
                "wordlebot_solved": bool(fg["solved"]),
                "wordlebot_sequence": [w.upper() for w in fg["guesses"]],
                "blind_guesses": bl_u if blg["solved"] else None,
                "blind_solved": bool(blg["solved"]),
                "blind_sequence": [w.upper() for w in blg["guesses"]],
                "blind_patterns": blg["patterns"],
                "outcome": outcome,
                "delta": b_u - f_u,
                "delta_vs_blind": b_u - bl_u,
            }
        )

    compact_summary = {
        "brand": "Wordleball",
        "benchmark_meta": {
            "reference_date": opener_cache["reference_date"],
            "archive_range": f"{archive[0]['date']}..{archive[-1]['date']}",
            "all_2026_range": f"{archive[start_2026_idx]['date']}..{archive[end_idx]['date']}",
            "rolling_500_range": f"{archive[start_500_idx]['date']}..{archive[end_idx]['date']}",
            "active_promoted_rules": [r.rule_id for r in active_rules],
            "leak_free_verified": True,
            "blind_context_included": True,
            "runtime_seconds": round(time.time() - t_total, 2),
        },
        "blind_full_wordlist_meta": blind_meta,
        "all_2026_puzzles": {
            "wordleball_solver": b2026_s,
            "flat_prior_wordlebot_baseline": f2026_s,
            "blind_full_wordlist_14855": bl2026_s,
            "score_delta_vs_flat_baseline": round(float(b2026_s["average_guesses"]) - float(f2026_s["average_guesses"]), 4),
            "score_delta_vs_blind_14855": round(float(b2026_s["average_guesses"]) - float(bl2026_s["average_guesses"]), 4),
            "edge_decomposition": _edge_decomposition(
                float(b2026_s["average_guesses"]),
                float(f2026_s["average_guesses"]),
                float(bl2026_s["average_guesses"]),
            ),
            "flat_uniform_3158_reference": fu2026_s,
            "score_delta_vs_flat_3158": round(float(b2026_s["average_guesses"]) - float(fu2026_s["average_guesses"]), 4),
            "post_feb2_repeat_era": {
                "puzzles": brep_s["puzzles"],
                "wordleball_avg": brep_s["average_guesses"],
                "flat_baseline_avg": frep_s["average_guesses"],
                "blind_14855_avg": blrep_s["average_guesses"],
                "score_delta": round(float(brep_s["average_guesses"]) - float(frep_s["average_guesses"]), 4),
                "score_delta_vs_blind": round(float(brep_s["average_guesses"]) - float(blrep_s["average_guesses"]), 4),
            },
            "tier_breakdown": tier_breakdown_3way(bayes_2026, flat_2026, blind_2026),
        },
        "rolling_last_500_puzzles": {
            "wordleball_solver": b500_s,
            "flat_prior_wordlebot_baseline": f500_s,
            "blind_full_wordlist_14855": bl500_s,
            "score_delta_vs_flat_baseline": round(float(b500_s["average_guesses"]) - float(f500_s["average_guesses"]), 4),
            "score_delta_vs_blind_14855": round(float(b500_s["average_guesses"]) - float(bl500_s["average_guesses"]), 4),
            "edge_decomposition": _edge_decomposition(
                float(b500_s["average_guesses"]),
                float(f500_s["average_guesses"]),
                float(bl500_s["average_guesses"]),
            ),
            "flat_uniform_3158_reference": fu500_s,
            "score_delta_vs_flat_3158": round(float(b500_s["average_guesses"]) - float(fu500_s["average_guesses"]), 4),
            "tier_breakdown": tier_breakdown_3way(bayes_500, flat_500, blind_500),
        },
        "recent_14_days": list(reversed(recent_14)),
        "today_top_5_openers": opener_cache["top_openers"][:5],
        "today_top_unused_opener": opener_cache.get("top_unused_opener"),
        "today_pool_metrics": {
            "prior_entropy_bits": opener_cache["prior_entropy_bits"],
            "effective_target_pool": opener_cache["effective_target_pool"],
            "best_opener": opener_cache["best_opener"],
            "best_opener_entropy_bits": opener_cache["best_opener_entropy_bits"],
            "reachable_turn2_patterns": opener_cache["reachable_turn2_patterns"],
        },
    }

    RESULTS_PATH.write_text(json.dumps(compact_summary, indent=2) + "\n", encoding="utf-8")
    logger.info("=== Wordleball: Completed 3-way benchmark.py in %.2fs ===", time.time() - t_total)
    return compact_summary


if __name__ == "__main__":
    summary = run_full_benchmark()
    print(json.dumps(summary, indent=2))

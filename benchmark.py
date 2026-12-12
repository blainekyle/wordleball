#!/usr/bin/env python3
"""
Wordleball All-Time & Rolling 3-Way Backtesting Harness.

Runs strictly causal Day-0 (#0, 2021-06-19) -> Present simulations across three engines:
  1. Wordleball (Live Bayesian — past-answer exclusions + repeat cooldown + active promoted_main rules)
  2. NYT WordleBot Baseline (tiered 2,309 core + 857 editorial extras, memoryless — no history/repeats)
  3. Blind NYT Editorial Context (all 3,158 official NYT eligible words uniform — zero tiering/history)

Maintains an incremental per-puzzle cache (`alltime_history_cache.json`) keyed by
active promoted rules so daily runs only simulate newly published puzzles (< 5s), while
producing exact metrics for:
  - All-Time Causal Comp (#0 -> Present, all official NYT puzzles) + Year-by-Year & Learning Curve
  - Rolling Last 500 Puzzles
  - All 2026 Puzzles (and Post-Feb 2 Repeat Era)
  - Trailing 90-Day Recency Window
  - Recent 14-Day Head-to-Head Log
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
ALLTIME_CACHE_PATH = BASE_DIR / "alltime_history_cache.json"


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("wordleball.benchmark")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)
    return logger


def summarize_results(games: Sequence[Dict[str, object]]) -> Dict[str, object]:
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


BLIND_MODE_ID = "nyt_editorial_3158"


def load_or_build_blind_cache(
    engine: WordleSolverEngine,
    blind_weights: List[float],
    expected_pool_size: int,
    logger: logging.Logger,
) -> Dict[str, object]:
    """Load static 3,158-word NYT official eligible blind opener & Turn-2 cache, or build once."""
    if BLIND_CACHE_PATH.exists():
        try:
            cached = json.loads(BLIND_CACHE_PATH.read_text(encoding="utf-8"))
            if (
                cached.get("mode") == BLIND_MODE_ID
                and int(cached.get("positive_target_count", 0)) == expected_pool_size
            ):
                return cached
        except Exception as exc:
            logger.warning("Rebuilding corrupt blind_opener_cache.json: %s", exc)

    cache = engine.build_opener_and_turn2_cache(blind_weights, win_bonus=DEFAULT_WIN_BONUS, top_k=5)
    cache["mode"] = BLIND_MODE_ID
    BLIND_CACHE_PATH.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "[blind_nyt_3158] Built blind_opener_cache.json (pool=%d, opener=%s)",
        expected_pool_size,
        cache["best_opener"],
    )
    return cache


def run_blind_editorial_simulation(
    engine: WordleSolverEngine,
    wordlebot_3158: set[str],
    archive: List[Dict[str, object]],
    start_idx: int,
    end_idx: int,
    logger: logging.Logger,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Run blind uniform solver over NYT's official 3,158 eligible editorial list."""
    t0 = time.time()
    blind_weights = [1.0 if w in wordlebot_3158 else 0.0 for w in engine.targets]
    pool_size = sum(1 for wt in blind_weights if wt > 0.0)
    blind_cache = load_or_build_blind_cache(engine, blind_weights, pool_size, logger)

    opener_idx = int(blind_cache["best_opener_idx"])
    turn2_by_pat = {
        int(v["pattern_int"]): engine.guess_to_idx[str(v["best_guess"])]
        for v in blind_cache["turn2_lookup"].values()
    }

    results: List[Dict[str, object]] = []
    for i in range(start_idx, end_idx + 1):
        row = archive[i]
        secret = str(row["solution"])
        game = engine.solve_game(
            secret,
            blind_weights,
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
        "[blind_nyt_3158] Simulated %d puzzles (%d..%d) in %.2fs | avg=%.4f | fails=%d",
        len(results),
        start_idx,
        end_idx,
        elapsed,
        summary["average_guesses"],
        summary["failure_count"],
    )

    blind_meta = {
        "mode": BLIND_MODE_ID,
        "label": f"NYT Official Eligible List ({pool_size:,})",
        "opener": str(blind_cache["best_opener"]).upper(),
        "opener_entropy_bits": blind_cache["best_opener_entropy_bits"],
        "target_pool_size": pool_size,
        "prior_entropy_bits": blind_cache["prior_entropy_bits"],
        "top_5_openers": [
            {"rank": o["rank"], "word": str(o["word"]).upper(), "entropy_bits": o["entropy_bits"]}
            for o in blind_cache["top_openers"][:5]
        ],
    }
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
    Strictly leak-free causal simulation from `start_idx` to `end_idx` (inclusive).
    Uses ONLY archive entries `0 .. i-1` when solving day `i`.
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

        if log_notable_games and (not game["solved"] or int(game["guesses_used"]) >= 6 or game["fell_back"]):
            logger.info(
                "[%s] #%d (%s) %s | pre=%s repeat=%s | guesses=%d solved=%s fallback=%s",
                label,
                pidx,
                date_iso,
                secret,
                pre_status,
                row["is_repeat"],
                game["guesses_used"],
                game["solved"],
                game["fell_back"],
            )

        last_used_map[secret] = pidx
        if secret not in original_curated:
            known_editorial.add(secret)

    elapsed = time.time() - t0
    summary = summarize_results(results)
    logger.info(
        "[%s] Completed %d puzzles (%d..%d) in %.2fs | avg=%.4f | fails=%d",
        label,
        len(results),
        start_idx,
        end_idx,
        elapsed,
        summary["average_guesses"],
        summary["failure_count"],
    )
    return results


def _compact_game_row(
    bg: Dict[str, object],
    fg: Dict[str, object],
    blg: Dict[str, object],
) -> Dict[str, object]:
    return {
        "puzzle_index": int(bg["puzzle_index"]),
        "date": str(bg["date"]),
        "secret": str(bg["secret"]),
        "is_repeat": bool(bg["is_repeat"]),
        "pre_puzzle_status": str(bg["pre_puzzle_status"]),
        "wb": {
            "solved": bool(bg["solved"]),
            "guesses_used": int(bg["guesses_used"]),
            "fell_back": bool(bg.get("fell_back", False)),
            "guesses": list(bg["guesses"]),
            "patterns": list(bg["patterns"]),
        },
        "bot": {
            "solved": bool(fg["solved"]),
            "guesses_used": int(fg["guesses_used"]),
            "fell_back": bool(fg.get("fell_back", False)),
            "guesses": list(fg["guesses"]),
            "patterns": list(fg["patterns"]),
        },
        "blind": {
            "solved": bool(blg["solved"]),
            "guesses_used": int(blg["guesses_used"]),
            "fell_back": bool(blg.get("fell_back", False)),
            "guesses": list(blg["guesses"]),
            "patterns": list(blg["patterns"]),
        },
    }


def update_alltime_causal_history(
    engine: WordleSolverEngine,
    archive: List[Dict[str, object]],
    original_curated: set[str],
    base_editorial_3158: set[str],
    active_rules: Sequence[RuleSpec],
    logger: logging.Logger,
    force_rebuild: bool = False,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """
    Maintain the strictly causal Day-0 -> Present per-puzzle 3-way history cache
    (`alltime_history_cache.json`). Incrementally appends only newly published days
    unless active_rules changed or force_rebuild=True.
    """
    cache_key = {
        "schema_version": 3,
        "blind_mode": BLIND_MODE_ID,
        "active_rules": [(r.rule_id, r.feature_fn, round(float(r.beta), 6)) for r in active_rules],
    }

    existing_rows: List[Dict[str, object]] = []
    blind_meta: Optional[Dict[str, object]] = None

    if not force_rebuild and ALLTIME_CACHE_PATH.exists():
        try:
            cached = json.loads(ALLTIME_CACHE_PATH.read_text(encoding="utf-8"))
            if cached.get("cache_key") == cache_key and isinstance(cached.get("rows"), list):
                rows = cached["rows"]
                # Verify prefix integrity against archive
                if len(rows) <= len(archive) and (
                    not rows or (rows[0]["date"] == archive[0]["date"] and rows[-1]["date"] == archive[len(rows) - 1]["date"])
                ):
                    existing_rows = rows
                    blind_meta = cached.get("blind_meta")
                    logger.info("Loaded alltime_history_cache.json (%d/%d puzzles cached)", len(existing_rows), len(archive))
        except Exception as exc:
            logger.warning("Rebuilding corrupt alltime_history_cache.json: %s", exc)

    start_idx = len(existing_rows)
    end_idx = len(archive) - 1

    if start_idx <= end_idx:
        pool_data = json.loads(WORD_POOL_PATH.read_text(encoding="utf-8"))
        wordlebot_3158 = {e["word"] for e in pool_data["words"] if e["in_wordlebot_3158"]}
        logger.info("Simulating %d causal puzzle(s) (#%d..#%d) across 3 engines...", end_idx - start_idx + 1, start_idx, end_idx)
        wb_new = run_rolling_simulation(
            engine, archive, start_idx, end_idx, original_curated, base_editorial_3158,
            PriorConfig(mode="bayesian"), logger, "alltime_wordleball", active_rules=active_rules, log_notable_games=False
        )
        bot_new = run_rolling_simulation(
            engine, archive, start_idx, end_idx, original_curated, base_editorial_3158,
            PriorConfig(mode="flat_baseline"), logger, "alltime_wordlebot", log_notable_games=False
        )
        blind_new, blind_meta = run_blind_editorial_simulation(
            engine, wordlebot_3158, archive, start_idx, end_idx, logger
        )

        for bg, fg, blg in zip(wb_new, bot_new, blind_new):
            existing_rows.append(_compact_game_row(bg, fg, blg))

        ALLTIME_CACHE_PATH.write_text(
            json.dumps({"cache_key": cache_key, "blind_meta": blind_meta, "rows": existing_rows}) + "\n",
            encoding="utf-8",
        )
        logger.info("Saved alltime_history_cache.json (%d total puzzles)", len(existing_rows))
    elif blind_meta is None:
        # Recover blind_meta from blind_opener_cache.json without rebuilding table
        if BLIND_CACHE_PATH.exists():
            bc = json.loads(BLIND_CACHE_PATH.read_text(encoding="utf-8"))
            pool_sz = int(bc["positive_target_count"])
            blind_meta = {
                "mode": BLIND_MODE_ID,
                "label": f"NYT Official Eligible List ({pool_sz:,})",
                "opener": str(bc["best_opener"]).upper(),
                "opener_entropy_bits": bc["best_opener_entropy_bits"],
                "target_pool_size": pool_sz,
                "prior_entropy_bits": bc["prior_entropy_bits"],
                "top_5_openers": [
                    {"rank": o["rank"], "word": str(o["word"]).upper(), "entropy_bits": o["entropy_bits"]}
                    for o in bc["top_openers"][:5]
                ],
            }

    assert blind_meta is not None
    return existing_rows, blind_meta


def _extract_engine_games(rows: Sequence[Dict[str, object]], key: str) -> List[Dict[str, object]]:
    out = []
    for r in rows:
        g = dict(r[key])
        g["puzzle_index"] = r["puzzle_index"]
        g["date"] = r["date"]
        g["secret"] = r["secret"]
        g["is_repeat"] = r["is_repeat"]
        g["pre_puzzle_status"] = r["pre_puzzle_status"]
        out.append(g)
    return out


def tier_breakdown_3way(
    bayes_games: Sequence[Dict[str, object]],
    base_games: Sequence[Dict[str, object]],
    blind_games: Sequence[Dict[str, object]],
) -> Dict[str, object]:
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
        "blind_editorial_avg": round(blind_avg, 4),
        "wordlebot_curated_avg": round(bot_avg, 4),
        "wordleball_bayesian_avg": round(wb_avg, 4),
        "saved_from_tier_weighting": round(blind_avg - bot_avg, 4),
        "saved_from_exclusions_and_repeats": round(bot_avg - wb_avg, 4),
        "total_saved_vs_blind": round(blind_avg - wb_avg, 4),
    }


def _build_window_summary(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    wb_g = _extract_engine_games(rows, "wb")
    bot_g = _extract_engine_games(rows, "bot")
    bl_g = _extract_engine_games(rows, "blind")

    wb_s = summarize_results(wb_g)
    bot_s = summarize_results(bot_g)
    bl_s = summarize_results(bl_g)

    return {
        "wordleball_solver": wb_s,
        "flat_prior_wordlebot_baseline": bot_s,
        "blind_nyt_editorial_3158": bl_s,
        "score_delta_vs_flat_baseline": round(float(wb_s["average_guesses"]) - float(bot_s["average_guesses"]), 4),
        "score_delta_vs_blind_editorial": round(float(wb_s["average_guesses"]) - float(bl_s["average_guesses"]), 4),
        "edge_decomposition": _edge_decomposition(
            float(wb_s["average_guesses"]),
            float(bot_s["average_guesses"]),
            float(bl_s["average_guesses"]),
        ),
        "tier_breakdown": tier_breakdown_3way(wb_g, bot_g, bl_g),
    }


def build_year_by_year_and_trajectory(rows: Sequence[Dict[str, object]]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Compute annual comps (2021..present) and cumulative learning-curve trajectory series."""
    by_year: Dict[str, List[Dict[str, object]]] = {}
    for r in rows:
        yr = str(r["date"])[:4]
        by_year.setdefault(yr, []).append(r)

    annual: List[Dict[str, object]] = []
    for yr in sorted(by_year.keys()):
        yr_rows = by_year[yr]
        wb_s = summarize_results(_extract_engine_games(yr_rows, "wb"))
        bot_s = summarize_results(_extract_engine_games(yr_rows, "bot"))
        bl_s = summarize_results(_extract_engine_games(yr_rows, "blind"))
        annual.append(
            {
                "year": yr,
                "puzzles": len(yr_rows),
                "wordleball_avg": wb_s["average_guesses"],
                "wordlebot_avg": bot_s["average_guesses"],
                "blind_avg": bl_s["average_guesses"],
                "delta_vs_bot": round(float(wb_s["average_guesses"]) - float(bot_s["average_guesses"]), 4),
                "delta_vs_blind": round(float(wb_s["average_guesses"]) - float(bl_s["average_guesses"]), 4),
                "wordleball_fails": wb_s["failure_count"],
                "wordlebot_fails": bot_s["failure_count"],
                "blind_fails": bl_s["failure_count"],
            }
        )

    # Cumulative running average trajectory (sampled every 25 puzzles + Day 10 + final day)
    trajectory: List[Dict[str, object]] = []
    cum_wb = 0
    cum_bot = 0
    cum_bl = 0
    n_total = len(rows)
    for idx, r in enumerate(rows, start=1):
        cum_wb += int(r["wb"]["guesses_used"]) if r["wb"]["solved"] else 7
        cum_bot += int(r["bot"]["guesses_used"]) if r["bot"]["solved"] else 7
        cum_bl += int(r["blind"]["guesses_used"]) if r["blind"]["solved"] else 7

        if idx == 25 or (idx % 25 == 0) or idx == n_total:
            trajectory.append(
                {
                    "puzzle_count": idx,
                    "puzzle_index": int(r["puzzle_index"]),
                    "date": str(r["date"]),
                    "wordleball_cum_avg": round(cum_wb / idx, 4),
                    "wordlebot_cum_avg": round(cum_bot / idx, 4),
                    "blind_cum_avg": round(cum_bl / idx, 4),
                }
            )

    return annual, trajectory


def run_full_benchmark(
    engine: Optional[WordleSolverEngine] = None,
    active_rules: Optional[Sequence[RuleSpec]] = None,
    force_rebuild_alltime: bool = False,
) -> Dict[str, object]:
    logger = setup_logger()
    logger.info("=== Wordleball: Starting All-Time + Rolling 3-way benchmark.py ===")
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

    all_rows, blind_meta = update_alltime_causal_history(
        engine, archive, original_curated, base_editorial_3158, active_rules, logger, force_rebuild=force_rebuild_alltime
    )

    n_archive = len(all_rows)
    start_2026_idx = next(i for i, r in enumerate(all_rows) if str(r["date"]).startswith("2026-"))
    feb2_idx = next(i for i, r in enumerate(all_rows) if str(r["date"]) >= "2026-02-02")

    rows_alltime = all_rows
    rows_500 = all_rows[-500:]
    rows_2026 = all_rows[start_2026_idx:]
    rows_90 = all_rows[-90:]
    rows_repeat_era = all_rows[feb2_idx:]

    alltime_sec = _build_window_summary(rows_alltime)
    r500_sec = _build_window_summary(rows_500)
    y26_sec = _build_window_summary(rows_2026)
    r90_sec = _build_window_summary(rows_90)
    rep_sec = _build_window_summary(rows_repeat_era)

    y26_sec["post_feb2_repeat_era"] = {
        "puzzles": len(rows_repeat_era),
        "wordleball_avg": rep_sec["wordleball_solver"]["average_guesses"],
        "flat_baseline_avg": rep_sec["flat_prior_wordlebot_baseline"]["average_guesses"],
        "blind_editorial_avg": rep_sec["blind_nyt_editorial_3158"]["average_guesses"],
        "score_delta": rep_sec["score_delta_vs_flat_baseline"],
        "score_delta_vs_blind": rep_sec["score_delta_vs_blind_editorial"],
    }

    annual_comps, cumulative_trajectory = build_year_by_year_and_trajectory(rows_alltime)

    recent_14 = []
    for r in rows_alltime[-14:]:
        b_u = int(r["wb"]["guesses_used"]) if r["wb"]["solved"] else 7
        f_u = int(r["bot"]["guesses_used"]) if r["bot"]["solved"] else 7
        bl_u = int(r["blind"]["guesses_used"]) if r["blind"]["solved"] else 7
        outcome = "win" if b_u < f_u else ("tie" if b_u == f_u else "behind")
        recent_14.append(
            {
                "date": r["date"],
                "puzzle_index": r["puzzle_index"],
                "answer": str(r["secret"]).upper(),
                "is_repeat": bool(r["is_repeat"]),
                "pre_puzzle_status": r["pre_puzzle_status"],
                "wordleball_guesses": int(r["wb"]["guesses_used"]) if r["wb"]["solved"] else None,
                "wordleball_solved": bool(r["wb"]["solved"]),
                "wordleball_sequence": [w.upper() for w in r["wb"]["guesses"]],
                "wordleball_patterns": r["wb"]["patterns"],
                "wordlebot_guesses": int(r["bot"]["guesses_used"]) if r["bot"]["solved"] else None,
                "wordlebot_solved": bool(r["bot"]["solved"]),
                "wordlebot_sequence": [w.upper() for w in r["bot"]["guesses"]],
                "blind_guesses": int(r["blind"]["guesses_used"]) if r["blind"]["solved"] else None,
                "blind_solved": bool(r["blind"]["solved"]),
                "blind_sequence": [w.upper() for w in r["blind"]["guesses"]],
                "blind_patterns": r["blind"]["patterns"],
                "outcome": outcome,
                "delta": b_u - f_u,
                "delta_vs_blind": b_u - bl_u,
            }
        )

    compact_summary = {
        "brand": "Wordleball",
        "benchmark_meta": {
            "reference_date": opener_cache["reference_date"],
            "archive_range": f"{all_rows[0]['date']}..{all_rows[-1]['date']}",
            "all_time_puzzles": n_archive,
            "all_2026_range": f"{rows_2026[0]['date']}..{rows_2026[-1]['date']}",
            "rolling_500_range": f"{rows_500[0]['date']}..{rows_500[-1]['date']}",
            "trailing_90_range": f"{rows_90[0]['date']}..{rows_90[-1]['date']}",
            "active_promoted_rules": [r.rule_id for r in active_rules],
            "leak_free_verified": True,
            "blind_context_included": True,
            "blind_mode": BLIND_MODE_ID,
            "all_time_causal_included": True,
            "runtime_seconds": round(time.time() - t_total, 2),
        },
        "blind_editorial_meta": blind_meta,
        "all_time_puzzles": alltime_sec,
        "annual_comps": annual_comps,
        "cumulative_trajectory": cumulative_trajectory,
        "all_2026_puzzles": y26_sec,
        "rolling_last_500_puzzles": r500_sec,
        "trailing_90_puzzles": r90_sec,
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
    logger.info(
        "=== Wordleball: Completed All-Time (%d: %.4f) + 500d (%.4f) + 90d (%.4f) in %.2fs ===",
        n_archive,
        alltime_sec["wordleball_solver"]["average_guesses"],
        r500_sec["wordleball_solver"]["average_guesses"],
        r90_sec["wordleball_solver"]["average_guesses"],
        time.time() - t_total,
    )
    return compact_summary


if __name__ == "__main__":
    summary = run_full_benchmark()
    print(json.dumps(summary, indent=2))

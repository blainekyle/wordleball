#!/usr/bin/env python3
"""
Wordleball Gated Two-Flight Experimental Harness & Promotion Pipeline.

State Machine (`rules_registry.json`):
  flight1_isolated -> flight2_staging -> promoted_main | rejected | archived

Evaluates every candidate rule against `main` across:
  - Rolling 500-puzzle primary gate (1,000-resample paired bootstrap: mean_delta < 0,
    95% upper CI < 0.000, net new failures <= 0)
  - Trailing 90-day recency benchmark
  - All 2026 window
  - Optional `--include-alltime` full Day-0 -> Present causal comp

Supports automated weekly Flight 1/2 runs and incremental monthly freeze dates
(`--monthly-freeze-check` enables `--freeze` on days 1..7 of the month).
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from benchmark import (
    load_benchmark_environment,
    run_rolling_simulation,
    summarize_results,
)
from priors import PriorConfig
from rules_engine import (
    REGISTRY_PATH,
    RuleSpec,
    get_rules_by_status,
    load_registry,
    save_registry,
)
from solver import WordleSolverEngine

BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "run.log"
MAIN_CACHE_PATH = BASE_DIR / "main_baseline_cache.json"


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("wordleball.flight_runner")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)
    return logger


def _effective_guess_count(game: Dict[str, object]) -> int:
    return int(game["guesses_used"]) if game.get("solved") else 7


def paired_bootstrap_audit(
    cand_games: Sequence[Dict[str, object]],
    main_games: Sequence[Dict[str, object]],
    n_resamples: int = 1000,
    seed: int = 20261211,
) -> Dict[str, object]:
    """Compute paired per-puzzle deltas and run deterministic 1,000-resample paired bootstrap."""
    assert len(cand_games) == len(main_games) and len(cand_games) > 0
    n = len(cand_games)

    deltas: List[int] = []
    wins = 0
    losses = 0
    ties = 0
    cand_fails = 0
    main_fails = 0

    for cg, mg in zip(cand_games, main_games):
        assert cg["puzzle_index"] == mg["puzzle_index"], "Paired puzzle mismatch!"
        gc = _effective_guess_count(cg)
        gm = _effective_guess_count(mg)
        if not cg.get("solved"):
            cand_fails += 1
        if not mg.get("solved"):
            main_fails += 1
        d = gc - gm
        deltas.append(d)
        if d < 0:
            wins += 1
        elif d > 0:
            losses += 1
        else:
            ties += 1

    mean_delta = sum(deltas) / n
    net_new_failures = cand_fails - main_fails

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_resamples):
        total = 0
        for _j in range(n):
            total += deltas[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()

    low_idx = int(0.025 * (n_resamples - 1))
    high_idx = int(0.975 * (n_resamples - 1))
    ci_low = boot_means[low_idx]
    ci_high = boot_means[high_idx]
    p_one_sided = sum(1 for m in boot_means if m >= 0.0) / n_resamples

    passed_gate = (mean_delta < 0.0) and (ci_high < 0.0) and (net_new_failures <= 0)
    reasons: List[str] = []
    if not (mean_delta < 0.0):
        reasons.append(f"mean_delta ({mean_delta:+.4f}) >= 0")
    if not (ci_high < 0.0):
        reasons.append(f"95%_ci_upper ({ci_high:+.4f}) >= 0.000")
    if not (net_new_failures <= 0):
        reasons.append(f"net_new_failures ({net_new_failures:+d}) > 0")

    cand_sum = summarize_results(list(cand_games))
    main_sum = summarize_results(list(main_games))

    return {
        "puzzles": n,
        "candidate_avg": cand_sum["average_guesses"],
        "main_avg": main_sum["average_guesses"],
        "mean_paired_delta": round(mean_delta, 5),
        "bootstrap_resamples": n_resamples,
        "ci_95_low": round(ci_low, 5),
        "ci_95_high": round(ci_high, 5),
        "p_value_one_sided": round(p_one_sided, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "candidate_failures": cand_fails,
        "main_failures": main_fails,
        "net_new_failures": net_new_failures,
        "passed_gate": passed_gate,
        "gate_notes": "PASS" if passed_gate else "; ".join(reasons),
    }


def _bump_minor_version(ver: str) -> str:
    clean = ver.lstrip("v")
    parts = clean.split(".")
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    return f"v{major}.{minor + 1}"


def evaluate_rule_set(
    engine: WordleSolverEngine,
    archive: List[Dict[str, object]],
    original_curated: set[str],
    base_editorial_3158: set[str],
    rules: Sequence[RuleSpec],
    logger: logging.Logger,
    label: str,
    include_alltime: bool = False,
) -> Dict[str, List[Dict[str, object]]]:
    """Run leak-free simulation and slice rolling-500, trailing-90, all-2026 (and optional all-time)."""
    n_archive = len(archive)
    end_idx = n_archive - 1
    start_500_idx = n_archive - 500
    start_2026_idx = next(i for i, r in enumerate(archive) if str(r["date"]).startswith("2026-"))

    sim_start = 0 if include_alltime else start_500_idx
    games = run_rolling_simulation(
        engine,
        archive,
        sim_start,
        end_idx,
        original_curated,
        base_editorial_3158,
        PriorConfig(mode="bayesian"),
        logger,
        label,
        active_rules=rules,
        log_notable_games=False,
    )

    out: Dict[str, List[Dict[str, object]]] = {
        "rolling_500": games[-500:],
        "trailing_90": games[-90:],
        "all_2026": games[start_2026_idx - sim_start :],
    }
    if include_alltime:
        out["all_time"] = games
    return out


def load_or_compute_main_baseline(
    registry: Dict[str, object],
    engine: WordleSolverEngine,
    archive: List[Dict[str, object]],
    original_curated: set[str],
    base_editorial_3158: set[str],
    logger: logging.Logger,
    force_recompute: bool = False,
    include_alltime: bool = False,
) -> Dict[str, List[Dict[str, object]]]:
    """Return cached per-puzzle `main` results or compute fresh."""
    promoted = get_rules_by_status(registry, "promoted_main")
    cache_key = {
        "main_version": registry["main_version"],
        "promoted_rules": [(r.rule_id, r.feature_fn, r.beta) for r in promoted],
        "archive_len": len(archive),
        "archive_end_date": archive[-1]["date"],
        "include_alltime": include_alltime,
    }

    if not force_recompute and MAIN_CACHE_PATH.exists():
        try:
            cached = json.loads(MAIN_CACHE_PATH.read_text(encoding="utf-8"))
            if cached.get("cache_key") == cache_key:
                logger.info("Loaded cached main baseline (%s)", cache_key["main_version"])
                return cached["slices"]
        except Exception as exc:
            logger.warning("Ignoring stale main cache: %s", exc)

    slices = evaluate_rule_set(
        engine, archive, original_curated, base_editorial_3158, promoted, logger,
        f"main_{registry['main_version']}", include_alltime=include_alltime
    )
    MAIN_CACHE_PATH.write_text(json.dumps({"cache_key": cache_key, "slices": slices}) + "\n", encoding="utf-8")
    return slices


def run_flight1(
    registry: Dict[str, object],
    engine: WordleSolverEngine,
    archive: List[Dict[str, object]],
    original_curated: set[str],
    base_editorial_3158: set[str],
    main_slices: Dict[str, List[Dict[str, object]]],
    logger: logging.Logger,
    mutate_registry: bool = True,
    include_alltime: bool = False,
    only_rule_ids: Optional[set[str]] = None,
) -> Dict[str, object]:
    """Run isolated single-rule Flight 1 trials for every `flight1_isolated` rule."""
    promoted = get_rules_by_status(registry, "promoted_main")
    n_resamples = int(registry.get("gate_policy", {}).get("bootstrap_resamples", 1000))
    today_str = dt.date.today().isoformat()

    outcomes: List[Dict[str, object]] = []
    for entry in registry.get("rules", []):
        if entry.get("status") != "flight1_isolated":
            continue
        if only_rule_ids and str(entry["id"]) not in only_rule_ids:
            continue
        spec = RuleSpec(
            rule_id=str(entry["id"]),
            name=str(entry["name"]),
            feature_fn=str(entry["feature_fn"]),
            beta=float(entry["beta"]),
            status="flight1_isolated",
            plain_english_summary=str(entry.get("plain_english_summary", "")),
            hypothesis=str(entry.get("hypothesis", "")),
        )
        cand_slices = evaluate_rule_set(
            engine, archive, original_curated, base_editorial_3158, [*promoted, spec],
            logger, f"flight1_{spec.rule_id}", include_alltime=include_alltime
        )
        audit_500 = paired_bootstrap_audit(cand_slices["rolling_500"], main_slices["rolling_500"], n_resamples=n_resamples)
        audit_90 = paired_bootstrap_audit(cand_slices["trailing_90"], main_slices["trailing_90"], n_resamples=n_resamples)
        audit_2026 = paired_bootstrap_audit(cand_slices["all_2026"], main_slices["all_2026"], n_resamples=n_resamples)
        audit_alltime = (
            paired_bootstrap_audit(cand_slices["all_time"], main_slices["all_time"], n_resamples=n_resamples)
            if include_alltime and "all_time" in main_slices
            else None
        )

        new_status = "flight2_staging" if audit_500["passed_gate"] else "rejected"
        result_record: Dict[str, object] = {
            "evaluated_against_main": registry["main_version"],
            "evaluated_at": today_str,
            "rolling_500": audit_500,
            "trailing_90": audit_90,
            "all_2026": audit_2026,
            "decision": new_status,
        }
        if audit_alltime is not None:
            result_record["all_time"] = audit_alltime

        if mutate_registry:
            entry["flight1_result"] = result_record
            entry["status"] = new_status
            entry["updated_at"] = today_str

        logger.info(
            "[Flight 1] rule=%s | 500_d=%+.5f CI=[%+.5f,%+.5f] | 90_d=%+.5f | 2026_d=%+.5f | decision=%s",
            spec.rule_id,
            audit_500["mean_paired_delta"],
            audit_500["ci_95_low"],
            audit_500["ci_95_high"],
            audit_90["mean_paired_delta"],
            audit_2026["mean_paired_delta"],
            new_status,
        )
        item: Dict[str, object] = {
            "rule_id": spec.rule_id,
            "decision": new_status,
            "rolling_500": audit_500,
            "trailing_90": audit_90,
            "all_2026": audit_2026,
        }
        if audit_alltime is not None:
            item["all_time"] = audit_alltime
        outcomes.append(item)

    return {"trials_run": len(outcomes), "results": outcomes}


def run_flight2(
    registry: Dict[str, object],
    engine: WordleSolverEngine,
    archive: List[Dict[str, object]],
    original_curated: set[str],
    base_editorial_3158: set[str],
    main_slices: Dict[str, List[Dict[str, object]]],
    logger: logging.Logger,
    freeze_and_merge: bool = False,
    mutate_registry: bool = True,
) -> Dict[str, object]:
    """Run Flight 2 combined staging + leave-one-out ablation + optional freeze/promotion."""
    promoted = get_rules_by_status(registry, "promoted_main")
    staged = get_rules_by_status(registry, "flight2_staging")
    n_resamples = int(registry.get("gate_policy", {}).get("bootstrap_resamples", 1000))
    today_str = dt.date.today().isoformat()

    if not staged:
        return {"staged_count": 0, "status": "no_staged_rules"}

    comb_slices = evaluate_rule_set(
        engine, archive, original_curated, base_editorial_3158, [*promoted, *staged], logger, "flight2_combined"
    )
    comb_audit_500 = paired_bootstrap_audit(comb_slices["rolling_500"], main_slices["rolling_500"], n_resamples=n_resamples)
    comb_audit_90 = paired_bootstrap_audit(comb_slices["trailing_90"], main_slices["trailing_90"], n_resamples=n_resamples)
    comb_audit_2026 = paired_bootstrap_audit(comb_slices["all_2026"], main_slices["all_2026"], n_resamples=n_resamples)
    comb_avg = float(comb_audit_500["candidate_avg"])

    ablation_records: List[Dict[str, object]] = []
    surviving: List[RuleSpec] = []
    dropped_ids: List[str] = []

    for rule in staged:
        without = [r for r in staged if r.rule_id != rule.rule_id]
        if without:
            loo_slices = evaluate_rule_set(
                engine, archive, original_curated, base_editorial_3158, [*promoted, *without], logger, f"flight2_loo_drop_{rule.rule_id}"
            )
            loo_avg = float(summarize_results(loo_slices["rolling_500"])["average_guesses"])
        else:
            loo_avg = float(summarize_results(main_slices["rolling_500"])["average_guesses"])

        removal_hurts = loo_avg > comb_avg + 1e-9
        ablation_records.append(
            {
                "rule_id": rule.rule_id,
                "combined_avg": comb_avg,
                "avg_without_rule": loo_avg,
                "marginal_contribution": round(comb_avg - loo_avg, 5),
                "kept_after_ablation": removal_hurts,
            }
        )
        if removal_hurts:
            surviving.append(rule)
        else:
            dropped_ids.append(rule.rule_id)

    final_audit_500 = comb_audit_500
    final_audit_90 = comb_audit_90
    final_audit_2026 = comb_audit_2026
    if dropped_ids and surviving:
        surv_slices = evaluate_rule_set(
            engine, archive, original_curated, base_editorial_3158, [*promoted, *surviving], logger, "flight2_surviving_bundle"
        )
        final_audit_500 = paired_bootstrap_audit(surv_slices["rolling_500"], main_slices["rolling_500"], n_resamples=n_resamples)
        final_audit_90 = paired_bootstrap_audit(surv_slices["trailing_90"], main_slices["trailing_90"], n_resamples=n_resamples)
        final_audit_2026 = paired_bootstrap_audit(surv_slices["all_2026"], main_slices["all_2026"], n_resamples=n_resamples)

    promoted_now = False
    new_version = str(registry["main_version"])

    if mutate_registry:
        ablation_by_id = {a["rule_id"]: a for a in ablation_records}
        for entry in registry.get("rules", []):
            rid = str(entry["id"])
            if rid in ablation_by_id:
                entry["flight2_result"] = {
                    "evaluated_at": today_str,
                    "combined_500": final_audit_500,
                    "combined_90": final_audit_90,
                    "ablation": ablation_by_id[rid],
                }
                if rid in dropped_ids:
                    entry["status"] = "rejected"
                    entry["updated_at"] = today_str

        if freeze_and_merge and surviving and final_audit_500["passed_gate"]:
            new_version = _bump_minor_version(str(registry["main_version"]))
            surv_ids = [r.rule_id for r in surviving]
            for entry in registry.get("rules", []):
                if str(entry["id"]) in surv_ids:
                    entry["status"] = "promoted_main"
                    entry["updated_at"] = today_str
                elif entry.get("status") in ("flight1_isolated", "flight2_staging"):
                    entry["flight1_result"] = None
                    entry["flight2_result"] = None
                    entry["status"] = "flight1_isolated"
                    entry["updated_at"] = today_str

            v1_base_500 = float(registry["v1_0_baseline"]["rolling_500_avg"])
            v1_base_2026 = float(registry["v1_0_baseline"]["all_2026_avg"])
            new_avg_500 = float(final_audit_500["candidate_avg"])
            new_avg_2026 = float(final_audit_2026["candidate_avg"])
            all_promoted_ids = [r["id"] for r in registry["rules"] if r.get("status") == "promoted_main"]

            registry["main_version"] = new_version
            registry["current_main_metrics"] = {
                "version": new_version,
                "rolling_500_avg": new_avg_500,
                "all_2026_avg": new_avg_2026,
                "wins_vs_prev_main": final_audit_500["wins"],
                "losses_vs_prev_main": final_audit_500["losses"],
                "failures_500": final_audit_500["candidate_failures"],
                "failures_2026": final_audit_2026["candidate_failures"],
                "delta_vs_v1_0_500": round(new_avg_500 - v1_base_500, 4),
                "delta_vs_v1_0_2026": round(new_avg_2026 - v1_base_2026, 4),
                "promoted_rule_ids": all_promoted_ids,
                "updated_at": today_str,
            }
            registry.setdefault("changelog", []).append(
                {
                    "version": new_version,
                    "date": today_str,
                    "title": f"Promoted {', '.join(surv_ids)}",
                    "plain_english_description": " ".join(r.plain_english_summary for r in surviving),
                    "promoted_rule_ids": surv_ids,
                    "rolling_500_avg": new_avg_500,
                    "all_2026_avg": new_avg_2026,
                    "failures_500": final_audit_500["candidate_failures"],
                    "delta_vs_v1_0": round(new_avg_500 - v1_base_500, 4),
                    "paired_wins_losses_vs_prev": f"{final_audit_500['wins']}W/{final_audit_500['losses']}L",
                }
            )
            promoted_now = True

    return {
        "staged_count": len(staged),
        "surviving_rule_ids": [r.rule_id for r in surviving],
        "dropped_in_ablation": dropped_ids,
        "combined_rolling_500": final_audit_500,
        "combined_trailing_90": final_audit_90,
        "combined_all_2026": final_audit_2026,
        "ablation": ablation_records,
        "promoted_to_main": promoted_now,
        "main_version": new_version,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wordleball Two-Flight Rule Auditing & Promotion Harness")
    parser.add_argument("--dry-run", action="store_true", help="Audit without mutating rules_registry.json.")
    parser.add_argument("--verify-baseline", action="store_true", help="Recompute main baseline cache.")
    parser.add_argument("--run-flight1", action="store_true", help="Run Flight 1 isolated trials.")
    parser.add_argument("--run-flight2", action="store_true", help="Run Flight 2 combined staging + LOO ablation.")
    parser.add_argument("--freeze", action="store_true", help="Promote passing Flight 2 bundle to promoted_main.")
    parser.add_argument("--monthly-freeze-check", action="store_true", help="Auto-enable --freeze during days 1..7 of the month (first Sunday cadence).")
    parser.add_argument("--include-alltime", action="store_true", help="Also evaluate full Day-0 -> Present causal comp.")
    parser.add_argument("--rule", action="append", default=None, help="Limit Flight 1 to specific rule id(s).")
    args = parser.parse_args()

    logger = setup_logger()
    t0 = time.time()
    registry = load_registry(REGISTRY_PATH)
    engine, archive, original_curated, base_editorial_3158 = load_benchmark_environment(logger)

    main_slices = load_or_compute_main_baseline(
        registry, engine, archive, original_curated, base_editorial_3158, logger,
        force_recompute=args.verify_baseline, include_alltime=args.include_alltime,
    )

    do_freeze = args.freeze or (args.monthly_freeze_check and dt.date.today().day <= 7)
    only_ids = set(args.rule) if args.rule else None

    output: Dict[str, object] = {
        "brand": "Wordleball",
        "main_version": registry["main_version"],
        "freeze_active": do_freeze,
        "main_baseline": {
            "rolling_500_avg": summarize_results(main_slices["rolling_500"])["average_guesses"],
            "trailing_90_avg": summarize_results(main_slices["trailing_90"])["average_guesses"],
            "all_2026_avg": summarize_results(main_slices["all_2026"])["average_guesses"],
            "all_time_avg": summarize_results(main_slices["all_time"])["average_guesses"] if "all_time" in main_slices else None,
        },
    }

    if args.dry_run:
        reg_copy = copy.deepcopy(registry)
        output["dry_run"] = True
        if args.run_flight1 or not args.run_flight2:
            output["flight1_preview"] = run_flight1(
                reg_copy, engine, archive, original_curated, base_editorial_3158,
                main_slices, logger, mutate_registry=True, include_alltime=args.include_alltime, only_rule_ids=only_ids
            )
        output["flight2_preview"] = run_flight2(
            reg_copy, engine, archive, original_curated, base_editorial_3158,
            main_slices, logger, freeze_and_merge=do_freeze, mutate_registry=True
        )
    else:
        if args.run_flight1:
            output["flight1"] = run_flight1(
                registry, engine, archive, original_curated, base_editorial_3158,
                main_slices, logger, mutate_registry=True, include_alltime=args.include_alltime, only_rule_ids=only_ids
            )
            save_registry(registry, REGISTRY_PATH)
        if args.run_flight2:
            output["flight2"] = run_flight2(
                registry, engine, archive, original_curated, base_editorial_3158,
                main_slices, logger, freeze_and_merge=do_freeze, mutate_registry=True
            )
            save_registry(registry, REGISTRY_PATH)

    output["runtime_seconds"] = round(time.time() - t0, 2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

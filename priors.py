"""
Wordleball Bayesian prior weighting model for 2026 NYT Wordle editorial mechanics.

Models the live 2026 NYT answer-selection process:
  - unused:           original curated solutions never used yet (baseline weight 1.0)
  - used_vintage:     previously used solutions beyond the 3-year cooldown (>= 1095 puzzles),
                      base weight ~0.12 modulated by a cooldown curve peaking around
                      ~4.6 years (~1670 puzzles) since last appearance
  - used_recent:      solutions used within the last 3 years (< 1095 puzzles),
                      decaying sharply toward near-zero (small epsilon floor so rare
                      early repeats like SANDY remain strictly positive)
  - editorial_extra:  unused NYT editorial additions beyond the original 2,309 list (~0.05)
  - valid_guess_only: non-solution valid guesses (weight 0.0 as targets, active as guesses)

Supports additive log-odds heuristic rule modifiers via `rules_engine.apply_log_odds_rules`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

from rules_engine import DayContext, RuleSpec, apply_log_odds_rules


@dataclass(frozen=True)
class PriorConfig:
    """Configurable parameters for the Wordleball 2026 NYT Bayesian prior model."""

    unused_weight: float = 1.0
    repeat_base_weight: float = 0.12
    editorial_extra_weight: float = 0.05
    valid_guess_only_weight: float = 0.0

    # Cooldown curve parameters (in puzzles / days since last appearance)
    recent_cutoff_puzzles: int = 1095        # 3.0 years
    cooldown_peak_puzzles: float = 1670.0    # ~4.58 years (~4.6 yrs)
    cooldown_sigma_left: float = 230.0       # steep drop from 4.6 yrs down to 3.0 yrs
    cooldown_sigma_right: float = 550.0      # broad high plateau for oldest 2021 vintage words
    recent_decay_scale: float = 120.0        # sharp exponential decay inside 3-year window
    recent_floor: float = 1e-4               # strictly positive floor for freak early repeats
    editorial_repeat_multiplier: float = 0.25  # if an editorial addition was already used

    # Mode switch: "bayesian" (2026 history-aware), "flat_baseline" (WordleBot-like static), or "flat_uniform_all"
    mode: str = "bayesian"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def cooldown_multiplier(age_puzzles: int, cfg: PriorConfig) -> float:
    """
    Smooth cooldown curve peaking at ~1,670 puzzles (~4.6 years) since last appearance,
    maintaining high weight for older 2021 vintage words, and decaying sharply below
    1,095 puzzles (3 years) toward near-zero.
    """
    if age_puzzles <= 0:
        return 0.0

    if age_puzzles >= cfg.recent_cutoff_puzzles:
        delta = float(age_puzzles) - cfg.cooldown_peak_puzzles
        sigma = cfg.cooldown_sigma_left if delta < 0.0 else cfg.cooldown_sigma_right
        return math.exp(-0.5 * (delta / sigma) ** 2)

    boundary_delta = float(cfg.recent_cutoff_puzzles) - cfg.cooldown_peak_puzzles
    boundary_val = math.exp(-0.5 * (boundary_delta / cfg.cooldown_sigma_left) ** 2)
    deficit = float(cfg.recent_cutoff_puzzles - age_puzzles)
    return boundary_val * math.exp(-deficit / cfg.recent_decay_scale)


def classify_word_status(
    in_original_curated: bool,
    in_editorial_list: bool,
    last_puzzle_index: Optional[int],
    reference_puzzle_index: int,
    cfg: PriorConfig = PriorConfig(),
) -> str:
    """
    Assign one of the 5 canonical status tiers as of `reference_puzzle_index`:
      - 'unused'
      - 'used_vintage'
      - 'used_recent'
      - 'editorial_extra'
      - 'valid_guess_only'
    """
    if last_puzzle_index is not None:
        age = reference_puzzle_index - last_puzzle_index
        if age >= cfg.recent_cutoff_puzzles:
            return "used_vintage"
        return "used_recent"

    if in_original_curated:
        return "unused"
    if in_editorial_list:
        return "editorial_extra"
    return "valid_guess_only"


def compute_single_weight(
    status: str,
    in_original_curated: bool,
    in_editorial_list: bool,
    last_puzzle_index: Optional[int],
    reference_puzzle_index: int,
    cfg: PriorConfig = PriorConfig(),
) -> float:
    """Compute unnormalized base prior weight W_base(w, t) for a single word."""
    if cfg.mode == "flat_baseline":
        if in_original_curated:
            return cfg.unused_weight
        if in_editorial_list:
            return cfg.editorial_extra_weight
        return cfg.valid_guess_only_weight

    if cfg.mode == "flat_uniform_all":
        if in_original_curated or in_editorial_list:
            return 1.0
        return 0.0

    if status == "unused":
        return cfg.unused_weight

    if status == "editorial_extra":
        return cfg.editorial_extra_weight

    if status == "valid_guess_only":
        return cfg.valid_guess_only_weight

    assert last_puzzle_index is not None
    age = reference_puzzle_index - last_puzzle_index
    mult = cooldown_multiplier(age, cfg)
    base = cfg.repeat_base_weight
    if not in_original_curated:
        base *= cfg.editorial_repeat_multiplier

    if status == "used_vintage":
        return base * mult

    return max(cfg.recent_floor, base * mult)


def compute_weights_with_rules(
    words: Sequence[str],
    original_curated: set[str],
    editorial_extras: set[str],
    last_used_map: Dict[str, int],
    reference_puzzle_index: int,
    cfg: PriorConfig = PriorConfig(),
    active_rules: Sequence[RuleSpec] = (),
    day_ctx: Optional[DayContext] = None,
) -> Tuple[List[float], List[str]]:
    """
    Compute unnormalized weights W_total(w, t) and tier statuses for `words`.
    If `active_rules` is non-empty (and cfg.mode == 'bayesian'), applies additive
    log-odds modifiers using the strictly leak-free `day_ctx`.
    """
    base_weights: List[float] = []
    statuses: List[str] = []

    for w in words:
        in_orig = w in original_curated
        in_ed = w in editorial_extras
        last_idx = last_used_map.get(w)
        status = classify_word_status(in_orig, in_ed, last_idx, reference_puzzle_index, cfg)
        wt = compute_single_weight(status, in_orig, in_ed, last_idx, reference_puzzle_index, cfg)
        statuses.append(status)
        base_weights.append(wt)

    if cfg.mode == "bayesian" and active_rules:
        if day_ctx is None:
            raise ValueError("day_ctx is required when applying active_rules in Bayesian mode.")
        total_weights = apply_log_odds_rules(words, base_weights, active_rules, day_ctx)
        return total_weights, statuses

    return base_weights, statuses


def build_prior_weights(
    words: List[str],
    original_curated: set[str],
    editorial_extras: set[str],
    last_used_map: Dict[str, int],
    reference_puzzle_index: int,
    cfg: PriorConfig = PriorConfig(),
    active_rules: Sequence[RuleSpec] = (),
    day_ctx: Optional[DayContext] = None,
) -> Tuple[List[float], List[str]]:
    """Compute normalized Bayesian prior probabilities and status tags for all `words`."""
    raw_weights, statuses = compute_weights_with_rules(
        words,
        original_curated,
        editorial_extras,
        last_used_map,
        reference_puzzle_index,
        cfg=cfg,
        active_rules=active_rules,
        day_ctx=day_ctx,
    )
    total = sum(raw_weights)
    if total <= 0.0:
        raise ValueError("Total prior weight is non-positive.")
    probs = [wt / total for wt in raw_weights]
    return probs, statuses

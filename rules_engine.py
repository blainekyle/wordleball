#!/usr/bin/env python3
"""
Wordleball Additive Log-Odds Rule Engine (Zero-Leakage Heuristic Prior Layer).

Modifies base Bayesian word weights multiplicatively in log-odds space:

    log W_total(w, t) = log W_base(w, t) + sum_{k in active_rules} beta_k * f_k(w, history_<t, date_t)

Zero-Leakage Guarantee:
  Every feature function f_k receives a read-only `DayContext` built strictly from
  archive entries with `puzzle_index < t` and calendar metadata for `date_t`.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
REGISTRY_PATH = BASE_DIR / "rules_registry.json"

LOG_ODDS_CLAMP = 12.0
VOWELS = frozenset("aeiou")

# Calendar-only seasonal word affinity buckets (strictly date_t metadata, zero archive leakage)
SEASONAL_KEYWORDS: Dict[int, Set[str]] = {
    1: {"frost", "snowy", "chill", "flake", "icily", "sleet", "polar", "renew", "fresh", "start"},
    2: {"heart", "lover", "crush", "sweet", "candy", "cupid", "adore", "blush", "tryst", "amour"},
    3: {"green", "march", "bloom", "petal", "rainy", "windy", "gusty", "robin", "tulip", "sprig"},
    4: {"april", "rainy", "bloom", "bunny", "chick", "lilac", "petal", "flora", "grass", "shower"},
    5: {"bloom", "flora", "daisy", "lilac", "sunny", "picnic", "patio", "porch", "mower", "fresh"},
    6: {"sunny", "beach", "ocean", "bride", "groom", "shade", "humid", "patio", "grill", "yacht"},
    7: {"beach", "spark", "flare", "blaze", "sunny", "coral", "sandy", "waves", "kayak", "yacht"},
    8: {"humid", "sweat", "beach", "solar", "sultry", "baked", "parch", "sunny", "towel", "mango"},
    9: {"apple", "cider", "maple", "acorn", "amber", "crisp", "class", "chalk", "study", "essay"},
    10: {"ghost", "witch", "spook", "scary", "haunt", "ghoul", "eerie", "skull", "candy", "carve"},
    11: {"feast", "gravy", "roast", "pecan", "acorn", "amber", "cider", "maple", "thank", "crisp"},
    12: {"holly", "jolly", "merry", "carol", "frost", "snowy", "sleigh", "angel", "mirth", "feast"},
}


@dataclass(frozen=True)
class RuleSpec:
    """Immutable specification of a single log-odds prior rule."""

    rule_id: str
    name: str
    feature_fn: str
    beta: float
    status: str = "flight1_isolated"
    plain_english_summary: str = ""
    hypothesis: str = ""


@dataclass
class DayContext:
    """
    Strictly leak-free daily context passed to all feature functions f_k.
    Built exclusively from archive records with puzzle_index < t and calendar date_t.
    """

    puzzle_index: int
    date_iso: str
    date_obj: dt.date
    original_curated: Set[str]
    known_editorial: Set[str]
    last_used_map: Dict[str, int]
    recent_solutions: Tuple[str, ...]  # Up to last 30 answers, newest last (index -1 = yesterday)
    trailing_90_editorial_rate: float
    trailing_repeat_mean_gap: float
    trailing_repeat_count: int
    # Precomputed fast lookup structures for the day
    last_1_word: Optional[str] = None
    last_2_words: Tuple[str, ...] = ()
    last_3_endings: Set[str] = field(default_factory=set)
    last_2_starts: Set[str] = field(default_factory=set)
    recent_double_letter_streak: int = 0

    @classmethod
    def from_history(
        cls,
        puzzle_index: int,
        date_iso: str,
        history_prior: Sequence[Dict[str, object]],
        original_curated: Set[str],
        known_editorial: Set[str],
        last_used_map: Dict[str, int],
    ) -> "DayContext":
        # Strict anti-leakage assertion on boundary
        if history_prior:
            last_hist_idx = int(history_prior[-1]["puzzle_index"])
            assert last_hist_idx < puzzle_index, (
                f"DATA LEAKAGE BLOCKED: history contains puzzle #{last_hist_idx} >= target #{puzzle_index}"
            )

        date_obj = dt.date.fromisoformat(date_iso)
        tail_30 = tuple(str(r["solution"]).lower() for r in history_prior[-30:])

        # Trailing 90-day editorial (non-original) rate
        tail_90 = history_prior[-90:]
        if tail_90:
            ed_hits = sum(1 for r in tail_90 if str(r["solution"]).lower() not in original_curated)
            ed_rate = ed_hits / len(tail_90)
        else:
            ed_rate = 0.0

        # Trailing observed repeat gaps (strictly < puzzle_index)
        gaps = [
            int(r["gap_puzzles"])
            for r in history_prior
            if r.get("is_repeat") and r.get("gap_puzzles") is not None
        ]
        mean_gap = (sum(gaps) / len(gaps)) if gaps else 1670.0

        last_1 = tail_30[-1] if len(tail_30) >= 1 else None
        last_2 = tail_30[-2:] if len(tail_30) >= 2 else tail_30
        last_3 = tail_30[-3:] if len(tail_30) >= 3 else tail_30

        last_3_endings = {w[-2:] for w in last_3 if len(w) == 5}
        last_2_starts = {w[0] for w in last_2 if len(w) == 5}

        dbl_streak = 0
        for w in reversed(tail_30):
            if len(set(w)) < 5:
                dbl_streak += 1
            else:
                break

        return cls(
            puzzle_index=puzzle_index,
            date_iso=date_iso,
            date_obj=date_obj,
            original_curated=original_curated,
            known_editorial=known_editorial,
            last_used_map=last_used_map,
            recent_solutions=tail_30,
            trailing_90_editorial_rate=ed_rate,
            trailing_repeat_mean_gap=mean_gap,
            trailing_repeat_count=len(gaps),
            last_1_word=last_1,
            last_2_words=last_2,
            last_3_endings=last_3_endings,
            last_2_starts=last_2_starts,
            recent_double_letter_streak=dbl_streak,
        )


# ---------------------------------------------------------------------------
# Feature Function Library: f_k(word, ctx) -> float
# Every feature is strictly leak-free (depends only on word + DayContext).
# ---------------------------------------------------------------------------

def feat_recent_start_letter_cooldown(word: str, ctx: DayContext) -> float:
    """1.0 if word shares starting letter with yesterday's answer, 0.5 if 2 days ago."""
    if ctx.last_1_word and word[0] == ctx.last_1_word[0]:
        return 1.0
    if len(ctx.last_2_words) >= 2 and word[0] == ctx.last_2_words[0][0]:
        return 0.5
    return 0.0


def feat_recent_ending_cooldown(word: str, ctx: DayContext) -> float:
    """1.0 if word shares its 2-letter suffix (e.g., -ER, -LY, -CK) with any of the last 3 puzzles."""
    return 1.0 if word[-2:] in ctx.last_3_endings else 0.0


def feat_double_letter_anti_clump(word: str, ctx: DayContext) -> float:
    """Triggers (1.0) for duplicate-letter words when the prior 2+ consecutive puzzles had duplicate letters."""
    if ctx.recent_double_letter_streak >= 2 and len(set(word)) < 5:
        return 1.0
    return 0.0


def feat_editorial_momentum_90d(word: str, ctx: DayContext) -> float:
    """
    Applies only to unused editorial_extra words: returns the trailing 90-day observed
    non-original editorial answer rate (scaled 0..1), allowing dynamic adjustment as
    NYT's 2026 editorial insertion cadence fluctuates.
    """
    if word in ctx.original_curated or word not in ctx.known_editorial:
        return 0.0
    if word in ctx.last_used_map:
        return 0.0
    return ctx.trailing_90_editorial_rate


def feat_vintage_gap_alignment(word: str, ctx: DayContext) -> float:
    """
    For vintage previously-used words (>= 1,095 puzzles ago), scores proximity to the
    trailing observed mean repeat gap (strictly from past repeats < t) via a tight
    Gaussian kernel (sigma = 180 puzzles).
    """
    last_idx = ctx.last_used_map.get(word)
    if last_idx is None:
        return 0.0
    age = ctx.puzzle_index - last_idx
    if age < 1095 or ctx.trailing_repeat_count < 3:
        return 0.0
    z = (float(age) - ctx.trailing_repeat_mean_gap) / 180.0
    return math.exp(-0.5 * z * z)


def feat_weekend_complexity_tilt(word: str, ctx: DayContext) -> float:
    """1.0 on Sat/Sun if word contains a repeated letter or rare letter (j, q, x, z, v, k)."""
    if ctx.date_obj.weekday() not in (5, 6):
        return 0.0
    has_dup = len(set(word)) < 5
    has_rare = any(ch in "jqxzvk" for ch in word)
    return 1.0 if (has_dup or has_rare) else 0.0


def feat_seasonal_calendar_affinity(word: str, ctx: DayContext) -> float:
    """1.0 if word matches calendar-month thematic vocabulary (strictly date_t metadata)."""
    month_words = SEASONAL_KEYWORDS.get(ctx.date_obj.month)
    return 1.0 if (month_words and word in month_words) else 0.0


FEATURE_REGISTRY: Dict[str, Callable[[str, DayContext], float]] = {
    "recent_start_letter_cooldown": feat_recent_start_letter_cooldown,
    "recent_ending_cooldown": feat_recent_ending_cooldown,
    "double_letter_anti_clump": feat_double_letter_anti_clump,
    "editorial_momentum_90d": feat_editorial_momentum_90d,
    "vintage_gap_alignment": feat_vintage_gap_alignment,
    "weekend_complexity_tilt": feat_weekend_complexity_tilt,
    "seasonal_calendar_affinity": feat_seasonal_calendar_affinity,
}


def apply_log_odds_rules(
    words: Sequence[str],
    base_weights: Sequence[float],
    active_rules: Sequence[RuleSpec],
    ctx: DayContext,
) -> List[float]:
    """
    Apply active rules additively in log-odds space:
        log W_total(w, t) = log W_base(w, t) + sum_k beta_k * f_k(w, ctx)

    When `active_rules` is empty, returns `list(base_weights)` identically.
    Words with `base_weight <= 0.0` remain strictly `0.0`.
    """
    if not active_rules:
        return list(base_weights)

    resolved: List[Tuple[float, Callable[[str, DayContext], float]]] = []
    for rule in active_rules:
        if rule.feature_fn not in FEATURE_REGISTRY:
            raise KeyError(f"Unknown feature_fn '{rule.feature_fn}' for rule '{rule.rule_id}'")
        if rule.beta != 0.0:
            resolved.append((float(rule.beta), FEATURE_REGISTRY[rule.feature_fn]))

    if not resolved:
        return list(base_weights)

    out: List[float] = []
    for w, wb in zip(words, base_weights):
        if wb <= 0.0:
            out.append(0.0)
            continue
        delta = 0.0
        for beta, fn in resolved:
            fv = fn(w, ctx)
            if fv != 0.0:
                delta += beta * fv
        if delta == 0.0:
            out.append(wb)
        else:
            if delta > LOG_ODDS_CLAMP:
                delta = LOG_ODDS_CLAMP
            elif delta < -LOG_ODDS_CLAMP:
                delta = -LOG_ODDS_CLAMP
            out.append(math.exp(math.log(wb) + delta))
    return out


def load_registry(path: Path = REGISTRY_PATH) -> Dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Rules registry not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(registry: Dict[str, object], path: Path = REGISTRY_PATH) -> None:
    path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")


def get_rules_by_status(registry: Dict[str, object], status: str) -> List[RuleSpec]:
    specs: List[RuleSpec] = []
    for r in registry.get("rules", []):
        if r.get("status") == status:
            specs.append(
                RuleSpec(
                    rule_id=str(r["id"]),
                    name=str(r["name"]),
                    feature_fn=str(r["feature_fn"]),
                    beta=float(r["beta"]),
                    status=str(r["status"]),
                    plain_english_summary=str(r.get("plain_english_summary", "")),
                    hypothesis=str(r.get("hypothesis", "")),
                )
            )
    return specs

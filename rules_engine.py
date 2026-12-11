#!/usr/bin/env python3
"""
Wordleball Additive Log-Odds Rule Engine (Zero-Leakage Heuristic Prior Layer).

Modifies base Bayesian word weights multiplicatively in log-odds space:

    log W_total(w, t) = log W_base(w, t) + sum_{k in active_rules} beta_k * f_k(w, history_<t, date_t)

Includes:
  - Strictly leak-free DayContext (asserts all history indices < puzzle_index).
  - Empirical Bayes + depletion-coupled `dynamic_repeat_crossfade` feature that smoothly
    calibrates repeat mass from ~0% in 2021–2025 -> ~11% in late 2026 -> 50–90%+ as the
    virgin curated dictionary depletes.
  - Deterministic virgin-dictionary runway projector comparing No Repeats, Flat 10.6%,
    and Dynamic Cross-Fade interleaving curves.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
REGISTRY_PATH = BASE_DIR / "rules_registry.json"

LOG_ODDS_CLAMP = 12.0
ORIGINAL_CURATED_TOTAL = 2309.0

# Structural depletion cross-fade parameters: r_prior(u) = 1 / (1 + (u / u_50)^gamma)
# Calibrated so u=0.184 (426 virgin words left) -> ~10.7% repeat rate, u=0.085 (~196 left) -> 50%
CROSSFADE_U50 = 0.085
CROSSFADE_GAMMA = 2.75
CROSSFADE_BETA_PRIOR_N = 45.0
CROSSFADE_PRE_REPEAT_CAP = 0.004  # 0.4% vigilance floor before any repeat has ever occurred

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


def depletion_crossfade_prior(virgin_fraction: float, u50: float = CROSSFADE_U50, gamma: float = CROSSFADE_GAMMA) -> float:
    """Smooth structural repeat-rate cross-fade r_prior(u) = 1 / (1 + (u / u50)^gamma)."""
    u = max(virgin_fraction, 1e-4)
    return 1.0 / (1.0 + (u / u50) ** gamma)


def _base_vintage_cooldown(age: int) -> float:
    """Matches priors.cooldown_multiplier for age >= 1095 (peak 1670, sigma_L=230, sigma_R=550)."""
    delta = float(age) - 1670.0
    sigma = 230.0 if delta < 0.0 else 550.0
    return math.exp(-0.5 * (delta / sigma) ** 2)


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
    recent_solutions: Tuple[str, ...]
    trailing_90_editorial_rate: float
    trailing_repeat_mean_gap: float
    trailing_repeat_count: int
    # Cross-fade & pool depletion state (strictly < puzzle_index)
    virgin_remaining_count: int = 2309
    dynamic_target_repeat_rate: float = 0.0
    crossfade_vintage_log_shift: float = 0.0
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
        if history_prior:
            last_hist_idx = int(history_prior[-1]["puzzle_index"])
            assert last_hist_idx < puzzle_index, (
                f"DATA LEAKAGE BLOCKED: history contains puzzle #{last_hist_idx} >= target #{puzzle_index}"
            )

        date_obj = dt.date.fromisoformat(date_iso)
        tail_30 = tuple(str(r["solution"]).lower() for r in history_prior[-30:])

        tail_90 = history_prior[-90:]
        if tail_90:
            ed_hits = sum(1 for r in tail_90 if str(r["solution"]).lower() not in original_curated)
            ed_rate = ed_hits / len(tail_90)
        else:
            ed_rate = 0.0

        repeat_indices: List[int] = []
        gaps: List[int] = []
        for idx_pos, r in enumerate(history_prior):
            if r.get("is_repeat"):
                repeat_indices.append(idx_pos)
                if r.get("gap_puzzles") is not None:
                    gaps.append(int(r["gap_puzzles"]))

        mean_gap = (sum(gaps) / len(gaps)) if gaps else 1670.0

        # Remaining virgin curated count & editorial count strictly before puzzle_index
        used_orig = 0
        used_ed = 0
        vintage_cool_mass = 0.0
        for w, last_i in last_used_map.items():
            in_orig = w in original_curated
            if in_orig:
                used_orig += 1
            elif w in known_editorial:
                used_ed += 1
            age = puzzle_index - last_i
            if age >= 1095:
                mult = _base_vintage_cooldown(age)
                vintage_cool_mass += mult if in_orig else (0.25 * mult)

        virgin_rem = max(0, len(original_curated) - used_orig)
        unused_ed = max(0, len(known_editorial) - used_ed)
        virgin_frac = virgin_rem / max(1.0, float(len(original_curated)))

        # Empirical Bayes Beta-Binomial + depletion cross-fade target repeat rate r_post(t)
        r_prior = depletion_crossfade_prior(virgin_frac)
        if not repeat_indices:
            # Before NYT has ever repeated a word, stay near-zero (zero premature lag in 2024–2025)
            r_target = min(r_prior, CROSSFADE_PRE_REPEAT_CAP)
        else:
            first_rep_pos = repeat_indices[0]
            window_start = max(first_rep_pos, len(history_prior) - 180)
            n_win = len(history_prior) - window_start
            k_rep = sum(1 for pos in repeat_indices if pos >= window_start)
            r_target = (CROSSFADE_BETA_PRIOR_N * r_prior + float(k_rep)) / (CROSSFADE_BETA_PRIOR_N + float(n_win))

        r_target = min(max(r_target, 1e-4), 0.98)

        # Exact log-odds shift to move aggregate vintage mass from base (0.12 * cool) to target share r_target
        fresh_mass = float(virgin_rem) + 0.05 * float(unused_ed)
        base_vintage_mass = 0.12 * vintage_cool_mass
        if base_vintage_mass > 1e-9 and fresh_mass > 1e-9:
            target_vintage_mass = (r_target / (1.0 - r_target)) * fresh_mass
            crossfade_shift = math.log(target_vintage_mass / base_vintage_mass)
            if not repeat_indices:
                # Before NYT has ever repeated a word, never inflate vintage mass above base
                crossfade_shift = min(0.0, crossfade_shift)
            crossfade_shift = max(-LOG_ODDS_CLAMP, min(LOG_ODDS_CLAMP, crossfade_shift))
        else:
            crossfade_shift = 0.0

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
            virgin_remaining_count=virgin_rem,
            dynamic_target_repeat_rate=r_target,
            crossfade_vintage_log_shift=crossfade_shift,
            last_1_word=last_1,
            last_2_words=last_2,
            last_3_endings=last_3_endings,
            last_2_starts=last_2_starts,
            recent_double_letter_streak=dbl_streak,
        )


# ---------------------------------------------------------------------------
# Feature Function Library: f_k(word, ctx) -> float
# ---------------------------------------------------------------------------

def feat_dynamic_repeat_crossfade(word: str, ctx: DayContext) -> float:
    """
    Exact log-odds shift on `used_vintage` words (age >= 1,095 puzzles) to calibrate
    aggregate vintage repeat mass to the causal Empirical Bayes + depletion cross-fade
    target r_post(t). Returns 0.0 for all non-vintage words.
    """
    last_idx = ctx.last_used_map.get(word)
    if last_idx is None:
        return 0.0
    if (ctx.puzzle_index - last_idx) < 1095:
        return 0.0
    return ctx.crossfade_vintage_log_shift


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
    """Scales unused editorial_extra words by trailing 90-day observed editorial insertion rate."""
    if word in ctx.original_curated or word not in ctx.known_editorial:
        return 0.0
    if word in ctx.last_used_map:
        return 0.0
    return ctx.trailing_90_editorial_rate


def feat_vintage_gap_alignment(word: str, ctx: DayContext) -> float:
    """Scores vintage repeat candidates by proximity to trailing observed mean repeat gap."""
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
    "dynamic_repeat_crossfade": feat_dynamic_repeat_crossfade,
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


def project_virgin_runway(
    unused_remaining: int,
    start_date_iso: str,
    editorial_rate: float = 0.15,
    flat_repeat_rate: float = 0.106,
    horizon_days: int = 2200,
) -> Dict[str, object]:
    """
    Deterministic forward projection of remaining virgin curated words from `start_date_iso`
    under three editorial repeat regimes (out ~6 years to 2032):
      1. no_repeats:     0% repeats (pre-2026 baseline)
      2. flat_2026_rate: constant 10.6% repeat rate (current 2026 pace)
      3. crossfade:      smooth depletion cross-fade r(u) = 1 / (1 + (u / 0.085)^2.75)
    """
    start_d = dt.date.fromisoformat(start_date_iso)

    def _simulate(mode: str) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
        u_rem = float(unused_remaining)
        milestones: Dict[str, object] = {
            "under_100": None,
            "under_50": None,
            "exhausted_lt_1": None,
            "remaining_2030_01_01": None,
            "remaining_end_horizon": None,
        }
        series: List[Dict[str, object]] = []
        for day in range(horizon_days + 1):
            cur_d = start_d + dt.timedelta(days=day)
            if mode == "no_repeats":
                r = 0.0
            elif mode == "flat_2026_rate":
                r = flat_repeat_rate
            else:
                r = depletion_crossfade_prior(u_rem / ORIGINAL_CURATED_TOTAL)

            if day % 90 == 0 or day == horizon_days:
                series.append(
                    {
                        "day_offset": day,
                        "date": cur_d.isoformat(),
                        "year_label": f"{cur_d.year}-Q{(cur_d.month - 1) // 3 + 1}",
                        "virgin_remaining": round(max(0.0, u_rem), 1),
                        "repeat_rate_pct": round(100.0 * r, 1),
                    }
                )

            if cur_d == dt.date(2030, 1, 1):
                milestones["remaining_2030_01_01"] = round(max(0.0, u_rem), 1)
            if milestones["under_100"] is None and u_rem <= 100.0:
                milestones["under_100"] = cur_d.isoformat()
            if milestones["under_50"] is None and u_rem <= 50.0:
                milestones["under_50"] = cur_d.isoformat()
            if milestones["exhausted_lt_1"] is None and u_rem < 1.0:
                milestones["exhausted_lt_1"] = cur_d.isoformat()

            virgin_draw = max(0.0, (1.0 - r) * (1.0 - editorial_rate))
            u_rem = max(0.0, u_rem - virgin_draw)

        milestones["remaining_end_horizon"] = round(max(0.0, u_rem), 1)
        return series, milestones

    no_rep_s, no_rep_m = _simulate("no_repeats")
    flat_s, flat_m = _simulate("flat_2026_rate")
    cf_s, cf_m = _simulate("crossfade")

    extension_to_50_yrs = None
    if flat_m["under_50"] and cf_m["under_50"]:
        d_flat = dt.date.fromisoformat(str(flat_m["under_50"]))
        d_cf = dt.date.fromisoformat(str(cf_m["under_50"]))
        extension_to_50_yrs = round((d_cf - d_flat).days / 365.25, 1)

    return {
        "start_date": start_date_iso,
        "starting_unused": unused_remaining,
        "horizon_end_date": (start_d + dt.timedelta(days=horizon_days)).isoformat(),
        "assumptions": {
            "editorial_share_of_fresh_pct": round(100.0 * editorial_rate, 1),
            "flat_repeat_rate_pct": round(100.0 * flat_repeat_rate, 1),
            "crossfade_u50": CROSSFADE_U50,
            "crossfade_gamma": CROSSFADE_GAMMA,
        },
        "milestones": {
            "no_repeats": no_rep_m,
            "flat_2026_rate": flat_m,
            "crossfade": cf_m,
        },
        "crossfade_extension_years_to_50_left": extension_to_50_yrs,
        "series": {
            "no_repeats": no_rep_s,
            "flat_2026_rate": flat_s,
            "crossfade": cf_s,
        },
    }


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

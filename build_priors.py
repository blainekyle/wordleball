#!/usr/bin/env python3
"""
Wordleball Data Ingestion & State Pipeline (2026 NYT Mechanics).

Fetches and assembles:
  1. Full list of 14,855 valid Wordle guess words.
  2. Original 2,309 NYT curated solution list + expanded NYT editorial additions
     (WordleBot 3,158 list plus any non-original official archive solutions).
  3. Complete chronological archive of official NYT Wordle answers from
     2021-06-19 (#0) through the target end date (default: latest NYT US Eastern date)
     via the official NYT Wordle v2 API, fetching incrementally when archive.json exists.

Outputs:
  - archive.json: complete chronological archive with repeat & gap metadata
  - word_pool.json: all 14,855 words tagged with status tier, last_used_date,
    puzzle_index, and Bayesian prior weights/probabilities (including promoted_main rules)
  - run.log: detailed ingestion & validation diagnostics

Prints only compact structured JSON validation metrics to stdout.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import http.client
import json
import logging
import ssl
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from priors import (
    PriorConfig,
    compute_weights_with_rules,
)
from rules_engine import (
    REGISTRY_PATH,
    DayContext,
    RuleSpec,
    get_rules_by_status,
    load_registry,
)

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_data"
LOG_PATH = BASE_DIR / "run.log"
ARCHIVE_PATH = BASE_DIR / "archive.json"
WORD_POOL_PATH = BASE_DIR / "word_pool.json"

START_DATE = dt.date(2021, 6, 19)
NYT_TZ = ZoneInfo("America/New_York")

URLS = {
    "valid_all": [
        "https://raw.githubusercontent.com/alex1770/wordle/main/wordlist_nyt20220830_all",
        "https://gist.githubusercontent.com/dracos/dd0668f281e685bad51479e5acaadb93/raw/valid-wordle-words.txt",
    ],
    "original_curated": [
        "https://raw.githubusercontent.com/alex1770/wordle/main/wordlist_nyt20220830_hidden",
    ],
    "wordlebot_3158": [
        "https://raw.githubusercontent.com/alex1770/wordle/main/wordlist_nyt20230701_hidden",
    ],
}

_tls = threading.local()


def get_nyt_today() -> dt.date:
    return dt.datetime.now(NYT_TZ).date()


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("wordleball.build_priors")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)
    return logger


def fetch_word_list(name: str, candidate_urls: List[str], logger: logging.Logger) -> List[str]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = RAW_DIR / f"{name}.txt"
    if cache_file.exists() and cache_file.stat().st_size > 1000:
        words = [w.strip().lower() for w in cache_file.read_text(encoding="utf-8").splitlines() if w.strip()]
        logger.info("Loaded cached %s (%d words) from %s", name, len(words), cache_file.name)
        return words

    last_err: Optional[Exception] = None
    for url in candidate_urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "wordleball/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                text = resp.read().decode("utf-8")
            words = sorted({w.strip().lower() for w in text.splitlines() if len(w.strip()) == 5 and w.strip().isalpha()})
            cache_file.write_text("\n".join(words) + "\n", encoding="utf-8")
            logger.info("Fetched %s (%d words) from %s", name, len(words), url)
            return words
        except Exception as exc:
            last_err = exc
            logger.warning("Failed fetching %s from %s: %s", name, url, exc)
    raise RuntimeError(f"Could not fetch {name}: {last_err}")


def _get_nyt_conn() -> http.client.HTTPSConnection:
    conn: Optional[http.client.HTTPSConnection] = getattr(_tls, "conn", None)
    if conn is None:
        ctx = ssl.create_default_context()
        conn = http.client.HTTPSConnection("www.nytimes.com", 443, timeout=8, context=ctx)
        _tls.conn = conn
    return conn


def _reset_nyt_conn() -> None:
    conn: Optional[http.client.HTTPSConnection] = getattr(_tls, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    _tls.conn = None


def _fetch_single_nyt_day(date_iso: str, allow_404: bool = False) -> Optional[Dict[str, object]]:
    path = f"/svc/wordle/v2/{date_iso}.json"
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; wordleball/1.0)",
        "Accept": "application/json",
        "Connection": "keep-alive",
    }
    last_exc: Optional[Exception] = None
    for attempt in range(5):
        try:
            conn = _get_nyt_conn()
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                data = json.loads(body.decode("utf-8"))
                return {
                    "date": data["print_date"],
                    "solution": data["solution"].strip().lower(),
                    "puzzle_index": int(data["days_since_launch"]),
                    "nyt_id": int(data["id"]),
                    "editor": data.get("editor"),
                }
            _reset_nyt_conn()
            if resp.status == 404 and allow_404:
                return None
            last_exc = RuntimeError(f"HTTP {resp.status} for {date_iso}")
            if resp.status in (429, 500, 502, 503, 504):
                time.sleep(0.3 * (attempt + 1))
                continue
            raise last_exc
        except Exception as exc:
            last_exc = exc
            _reset_nyt_conn()
            if attempt == 4:
                if allow_404:
                    return None
                raise
            time.sleep(0.25 * (attempt + 1))
    if allow_404:
        return None
    raise RuntimeError(f"Exhausted retries for {date_iso}: {last_exc}")


def fetch_nyt_archive(
    start_date: dt.date,
    end_date: dt.date,
    original_curated: set[str],
    wordlebot_3158: set[str],
    logger: logging.Logger,
    incremental_tail_allow_404: bool = False,
) -> List[Dict[str, object]]:
    total_days = (end_date - start_date).days + 1
    expected_dates = [(start_date + dt.timedelta(days=i)).isoformat() for i in range(total_days)]

    cached_by_date: Dict[str, Dict[str, object]] = {}
    if ARCHIVE_PATH.exists():
        try:
            existing = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                for row in existing:
                    if isinstance(row, dict) and "date" in row and "solution" in row:
                        cached_by_date[row["date"]] = row
        except Exception as exc:
            logger.warning("Ignoring corrupt archive cache: %s", exc)

    missing_dates = [d for d in expected_dates if d not in cached_by_date]
    if missing_dates:
        t0 = time.time()
        logger.info("Fetching %d official NYT Wordle puzzles (%s .. %s)...", len(missing_dates), missing_dates[0], missing_dates[-1])
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(10, len(missing_dates))) as pool:
            futs = {
                pool.submit(_fetch_single_nyt_day, d, incremental_tail_allow_404 and d == expected_dates[-1]): d
                for d in missing_dates
            }
            for fut in concurrent.futures.as_completed(futs):
                item = fut.result()
                if item is not None:
                    cached_by_date[item["date"]] = item
                done += 1
                if done % 500 == 0 or done == len(missing_dates):
                    logger.info("Fetched %d/%d puzzles (%.1fs)", done, len(missing_dates), time.time() - t0)
        logger.info("Fetched %d puzzles from NYT v2 API in %.2fs", len(missing_dates), time.time() - t0)
    else:
        logger.info("Using cached official NYT archive (%d puzzles)", len(cached_by_date))

    # Trim trailing dates if today's NYT puzzle hasn't published yet
    while expected_dates and expected_dates[-1] not in cached_by_date:
        expected_dates.pop()

    archive: List[Dict[str, object]] = []
    seen_last_idx: Dict[str, int] = {}

    for expected_idx, date_iso in enumerate(expected_dates):
        raw = cached_by_date[date_iso]
        sol = str(raw["solution"]).strip().lower()
        pidx = int(raw["puzzle_index"])
        assert pidx == expected_idx, f"Puzzle index mismatch on {date_iso}: got {pidx}, expected {expected_idx}"
        assert raw["date"] == date_iso, f"Date mismatch: got {raw['date']}, expected {date_iso}"

        prev_idx = seen_last_idx.get(sol)
        is_repeat = prev_idx is not None
        gap = (pidx - prev_idx) if prev_idx is not None else None
        seen_last_idx[sol] = pidx

        archive.append(
            {
                "puzzle_index": pidx,
                "nyt_id": int(raw["nyt_id"]),
                "date": date_iso,
                "solution": sol,
                "editor": raw.get("editor"),
                "is_repeat": is_repeat,
                "prev_puzzle_index": prev_idx,
                "gap_puzzles": gap,
                "in_original_curated": sol in original_curated,
                "in_wordlebot_3158": sol in wordlebot_3158,
            }
        )

    ARCHIVE_PATH.write_text(json.dumps(archive, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote chronological archive (%d puzzles) to %s", len(archive), ARCHIVE_PATH.name)
    return archive


def build_and_validate(
    cfg: PriorConfig = PriorConfig(),
    end_date: Optional[dt.date] = None,
    active_rules: Optional[Sequence[RuleSpec]] = None,
    incremental_tail_allow_404: bool = True,
) -> Dict[str, object]:
    logger = setup_logger()
    logger.info("=== Wordleball: Starting build_priors.py ===")

    target_end = end_date or get_nyt_today()

    if active_rules is None and REGISTRY_PATH.exists():
        reg = load_registry(REGISTRY_PATH)
        active_rules = get_rules_by_status(reg, "promoted_main")
    elif active_rules is None:
        active_rules = ()

    valid_all = fetch_word_list("valid_all", URLS["valid_all"], logger)
    orig_list = fetch_word_list("original_curated", URLS["original_curated"], logger)
    wb3158_list = fetch_word_list("wordlebot_3158", URLS["wordlebot_3158"], logger)

    valid_set = set(valid_all)
    orig_set = set(orig_list)
    wb3158_set = set(wb3158_list)

    archive = fetch_nyt_archive(
        START_DATE, target_end, orig_set, wb3158_set, logger, incremental_tail_allow_404=incremental_tail_allow_404
    )
    actual_end_date = dt.date.fromisoformat(str(archive[-1]["date"]))

    archive_non_orig = sorted({row["solution"] for row in archive if row["solution"] not in orig_set})
    editorial_set = (wb3158_set - orig_set) | set(archive_non_orig)

    assert len(valid_all) == 14855, f"Expected 14,855 valid words, got {len(valid_all)}"
    assert len(orig_set) == 2309, f"Expected 2,309 original curated solutions, got {len(orig_set)}"
    assert orig_set.issubset(valid_set), "Original curated words missing from valid_all!"
    assert editorial_set.issubset(valid_set), f"Editorial words missing from valid_all: {editorial_set - valid_set}"
    for row in archive:
        assert row["solution"] in valid_set, f"Archive answer {row['solution']} missing from valid_all!"

    expected_len = (actual_end_date - START_DATE).days + 1
    assert len(archive) == expected_len, f"Expected {expected_len} days, got {len(archive)}"
    for i, row in enumerate(archive):
        exp_d = (START_DATE + dt.timedelta(days=i)).isoformat()
        assert row["date"] == exp_d, f"Date discontinuity at index {i}: {row['date']} != {exp_d}"
        assert row["puzzle_index"] == i, f"Puzzle index discontinuity at {i}: {row['puzzle_index']}"

    appearances: Dict[str, List[Tuple[int, str]]] = {}
    last_used_map: Dict[str, int] = {}
    for row in archive:
        sol = str(row["solution"])
        pidx = int(row["puzzle_index"])
        appearances.setdefault(sol, []).append((pidx, str(row["date"])))
        last_used_map[sol] = pidx

    reference_puzzle_index = len(archive)
    reference_date = (actual_end_date + dt.timedelta(days=1)).isoformat()

    day_ctx = DayContext.from_history(
        puzzle_index=reference_puzzle_index,
        date_iso=reference_date,
        history_prior=archive,
        original_curated=orig_set,
        known_editorial=editorial_set,
        last_used_map=last_used_map,
    )

    weights, statuses = compute_weights_with_rules(
        valid_all,
        orig_set,
        editorial_set,
        last_used_map,
        reference_puzzle_index,
        cfg=cfg,
        active_rules=active_rules,
        day_ctx=day_ctx,
    )

    raw_entries: List[Dict[str, object]] = []
    total_weight = sum(weights)
    tier_counts: Dict[str, int] = {
        "unused": 0,
        "used_vintage": 0,
        "used_recent": 0,
        "editorial_extra": 0,
        "valid_guess_only": 0,
    }
    tier_weight_sums: Dict[str, float] = {k: 0.0 for k in tier_counts}

    for w, status, weight in zip(valid_all, statuses, weights):
        in_orig = w in orig_set
        in_ed = w in editorial_set
        hist = appearances.get(w)
        if hist:
            first_idx, first_date = hist[0]
            last_idx, last_date = hist[-1]
            times_used = len(hist)
        else:
            first_idx = first_date = last_idx = last_date = None
            times_used = 0

        tier_counts[status] += 1
        tier_weight_sums[status] += weight
        raw_entries.append(
            {
                "word": w,
                "status": status,
                "in_original_curated": in_orig,
                "in_editorial_list": in_ed,
                "in_wordlebot_3158": w in wb3158_set,
                "last_used_date": last_date,
                "puzzle_index": last_idx,
                "first_used_date": first_date,
                "first_puzzle_index": first_idx,
                "appearances_count": times_used,
                "prior_weight": round(weight, 8),
                "prior_prob": weight / total_weight,
            }
        )

    assert sum(tier_counts.values()) == len(valid_all)
    for tier, cnt in tier_counts.items():
        assert cnt > 0, f"Tier {tier} unexpectedly empty!"
    prob_sum = sum(float(e["prior_prob"]) for e in raw_entries)
    assert abs(prob_sum - 1.0) < 1e-6, f"Prior probabilities sum to {prob_sum}, expected 1.0"

    tier_prob_mass = {k: round(v / total_weight, 6) for k, v in tier_weight_sums.items()}

    puzzles_2026 = [r for r in archive if str(r["date"]).startswith("2026-")]
    repeats_2026 = [r for r in puzzles_2026 if r["is_repeat"]]
    repeats_since_feb2 = [r for r in archive if str(r["date"]) >= "2026-02-02" and r["is_repeat"]]
    puzzles_since_feb2 = [r for r in archive if str(r["date"]) >= "2026-02-02"]
    repeat_gaps = [int(r["gap_puzzles"]) for r in repeats_2026 if r["gap_puzzles"] is not None]
    editorial_2026 = [r for r in puzzles_2026 if not r["in_original_curated"]]

    word_pool_payload = {
        "metadata": {
            "brand": "Wordleball",
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "archive_start_date": START_DATE.isoformat(),
            "archive_end_date": actual_end_date.isoformat(),
            "archive_puzzle_count": len(archive),
            "reference_puzzle_index": reference_puzzle_index,
            "reference_date": reference_date,
            "active_promoted_rules": [r.rule_id for r in active_rules],
            "total_valid_guesses": len(valid_all),
            "original_curated_count": len(orig_set),
            "wordlebot_3158_count": len(wb3158_set),
            "editorial_additions_total": len(editorial_set),
            "archive_non_original_answers": archive_non_orig,
            "prior_config": cfg.to_dict(),
            "tier_counts": tier_counts,
            "tier_prob_mass": tier_prob_mass,
        },
        "words": raw_entries,
    }
    WORD_POOL_PATH.write_text(json.dumps(word_pool_payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote word_pool.json (%d words, active_rules=%s). Tier counts: %s", len(raw_entries), [r.rule_id for r in active_rules], tier_counts)

    by_word = {e["word"]: e for e in raw_entries}
    latest_sol = str(archive[-1]["solution"])
    spot_candidates = {
        "unused": next((e for e in raw_entries if e["status"] == "unused" and e["word"] in ("saner", "abled", "crane", "slate")), next(e for e in raw_entries if e["status"] == "unused")),
        "used_vintage": next((e for e in raw_entries if e["status"] == "used_vintage" and e["puzzle_index"] is not None and e["puzzle_index"] <= 500), next(e for e in raw_entries if e["status"] == "used_vintage")),
        "used_recent": by_word[latest_sol] if by_word[latest_sol]["status"] == "used_recent" else next(e for e in raw_entries if e["status"] == "used_recent"),
        "editorial_extra": next((e for e in raw_entries if e["status"] == "editorial_extra"), None),
        "valid_guess_only": by_word.get("salet") if by_word.get("salet", {}).get("status") == "valid_guess_only" else next(e for e in raw_entries if e["status"] == "valid_guess_only"),
    }
    spot_check = [
        {
            "word": e["word"],
            "status": e["status"],
            "last_used_date": e["last_used_date"],
            "puzzle_index": e["puzzle_index"],
            "prior_weight": e["prior_weight"],
            "prior_prob": round(float(e["prior_prob"]), 7),
        }
        for e in spot_candidates.values()
        if e is not None
    ]

    return {
        "brand": "Wordleball",
        "status": "ok",
        "assertions_passed": True,
        "active_promoted_rules": [r.rule_id for r in active_rules],
        "archive": {
            "start_date": START_DATE.isoformat(),
            "end_date": actual_end_date.isoformat(),
            "total_puzzles": len(archive),
            "date_continuity_ok": True,
            "puzzles_2026": len(puzzles_2026),
            "repeats_2026": len(repeats_2026),
            "repeats_since_2026_02_02": len(repeats_since_feb2),
            "repeat_rate_since_feb2_pct": round(100.0 * len(repeats_since_feb2) / max(1, len(puzzles_since_feb2)), 2),
            "mean_repeat_gap_puzzles": round(sum(repeat_gaps) / max(1, len(repeat_gaps)), 1) if repeat_gaps else None,
            "editorial_answers_in_archive_count": len(archive_non_orig),
            "editorial_answers_in_2026_count": len(editorial_2026),
        },
        "word_pool": {
            "total_valid_guesses": len(valid_all),
            "original_curated_count": len(orig_set),
            "wordlebot_3158_count": len(wb3158_set),
            "editorial_additions_total": len(editorial_set),
            "tier_counts": tier_counts,
            "tier_prob_mass": tier_prob_mass,
        },
        "spot_check_5_tiers": spot_check,
    }


if __name__ == "__main__":
    result = build_and_validate()
    print(json.dumps(result, indent=2))

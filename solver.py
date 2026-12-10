#!/usr/bin/env python3
"""
Wordleball Weighted Shannon Entropy + Exact Expected-Remaining-Guesses Solver.

Features:
  - Exact NYT Wordle feedback pattern matching (duplicate-letter accurate),
    verified against a pure-Python reference implementation.
  - OpenMP-accelerated C kernel (_wordle_core.so) for pattern matrix construction,
    weighted Shannon entropy over normalized Bayesian posteriors, and branch-and-bound
    exact expected-remaining-guesses lookahead when remaining candidates drop below 15
    (or effective candidates 2^H < 15 with <= 64 raw candidates).
  - Precomputes and caches today's optimal Turn 1 opener, top ace-eligible unused opener,
    and full Turn 2 response lookup table to `opener_cache.json`.
"""

from __future__ import annotations

import ctypes
import json
import logging
import math
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
C_SRC_PATH = BASE_DIR / "_wordle_core.c"
SO_PATH = BASE_DIR / "_wordle_core.so"
WORD_POOL_PATH = BASE_DIR / "word_pool.json"
OPENER_CACHE_PATH = BASE_DIR / "opener_cache.json"
LOG_PATH = BASE_DIR / "run.log"

WIN_PATTERN = 242
LOOKAHEAD_RAW_THRESHOLD = 15
LOOKAHEAD_EFF_THRESHOLD = 15.0
LOOKAHEAD_MAX_RAW_FOR_EFF = 64
DEFAULT_WIN_BONUS = 4.0


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("wordleball.solver")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)
    return logger


def score_word_py(guess: str, secret: str) -> int:
    """
    Pure-Python reference implementation of exact NYT Wordle feedback scoring.
    Returns base-3 integer in [0, 242]: 0=gray (B), 1=yellow (Y), 2=green (G).
    """
    res = [0, 0, 0, 0, 0]
    counts: Dict[str, int] = {}
    for i in range(5):
        if guess[i] == secret[i]:
            res[i] = 2
        else:
            ch = secret[i]
            counts[ch] = counts.get(ch, 0) + 1
    for i in range(5):
        if res[i] == 0:
            ch = guess[i]
            rem = counts.get(ch, 0)
            if rem > 0:
                res[i] = 1
                counts[ch] = rem - 1
    return res[0] + 3 * res[1] + 9 * res[2] + 27 * res[3] + 81 * res[4]


def pattern_to_str(pat: int) -> str:
    """Convert base-3 pattern int (0..242) to 5-char string using B(gray), Y(yellow), G(green)."""
    chars = []
    v = pat
    for _ in range(5):
        t = v % 3
        chars.append("B" if t == 0 else ("Y" if t == 1 else "G"))
        v //= 3
    return "".join(chars)


def str_to_pattern(s: str) -> int:
    """Convert 5-char B/Y/G string to base-3 pattern int (0..242)."""
    mapping = {"B": 0, "Y": 1, "G": 2}
    val = 0
    mult = 1
    for ch in s.upper():
        val += mapping[ch] * mult
        mult *= 3
    return val


def _load_c_lib() -> ctypes.CDLL:
    if not SO_PATH.exists() or (C_SRC_PATH.exists() and C_SRC_PATH.stat().st_mtime > SO_PATH.stat().st_mtime):
        try:
            subprocess.run(
                ["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", "-o", str(SO_PATH), str(C_SRC_PATH), "-lm"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            subprocess.run(
                ["gcc", "-O3", "-shared", "-fPIC", "-o", str(SO_PATH), str(C_SRC_PATH), "-lm"],
                check=True,
            )
    lib = ctypes.CDLL(str(SO_PATH))

    lib.score_word_c.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.score_word_c.restype = ctypes.c_uint8

    lib.build_pattern_table.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.build_pattern_table.restype = None

    lib.score_guesses_entropy.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.score_guesses_entropy.restype = None

    lib.solve_exact_lookahead.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.solve_exact_lookahead.restype = ctypes.c_double
    return lib


def verify_duplicate_letter_rules(lib: ctypes.CDLL) -> None:
    """Assert exact agreement between C kernel and Python reference on tricky duplicate-letter pairs."""
    checked = [
        ("speed", "abide", "BBYBY"),
        ("speed", "erase", "YBYYB"),
        ("geese", "those", "BBBGG"),
        ("eerie", "steer", "YYYBB"),
        ("eerie", "these", "YBBBG"),
        ("llama", "aloha", "BGYBG"),
        ("mummy", "yummy", "BGGGG"),
        ("sassy", "sappy", "GGBBG"),
        ("robot", "floor", "YYBGB"),
        ("civic", "vivid", "BGGGB"),
        ("cigar", "cigar", "GGGGG"),
    ]
    for g, s, expected_str in checked:
        py_p = score_word_py(g, s)
        c_p = int(lib.score_word_c(g.encode("ascii"), s.encode("ascii")))
        assert py_p == c_p, f"C/Py mismatch for ({g}, {s}): py={pattern_to_str(py_p)}, c={pattern_to_str(c_p)}"
        assert pattern_to_str(py_p) == expected_str, f"Rule mismatch for ({g}, {s}): got {pattern_to_str(py_p)}, expected {expected_str}"


class WordleSolverEngine:
    """
    Fast reusable Wordleball Bayesian solver engine.

    Maintains the full 14,855 valid guess space and the active target space
    (all words with potential non-zero target status), precomputing the exact
    pattern matrix once.
    """

    def __init__(self, all_guesses: List[str], target_words: List[str], logger: Optional[logging.Logger] = None):
        self.logger = logger or setup_logger()
        self.lib = _load_c_lib()
        verify_duplicate_letter_rules(self.lib)

        self.guesses: List[str] = list(all_guesses)
        self.targets: List[str] = list(target_words)
        self.n_guess = len(self.guesses)
        self.n_target = len(self.targets)

        self.guess_to_idx: Dict[str, int] = {w: i for i, w in enumerate(self.guesses)}
        self.target_to_idx: Dict[str, int] = {w: i for i, w in enumerate(self.targets)}

        self.target_to_guess_list = [self.guess_to_idx[w] for w in self.targets]
        self._target_to_guess_arr = (ctypes.c_int * self.n_target)(*self.target_to_guess_list)

        t0 = time.time()
        g_bytes = "".join(self.guesses).encode("ascii")
        t_bytes = "".join(self.targets).encode("ascii")
        self._table = (ctypes.c_uint8 * (self.n_guess * self.n_target))()
        self.lib.build_pattern_table(g_bytes, self.n_guess, t_bytes, self.n_target, self._table)
        self._table_mv = memoryview(self._table).cast("B")

        self._out_entropy = (ctypes.c_double * self.n_guess)()
        self._out_score = (ctypes.c_double * self.n_guess)()

        self.logger.info(
            "Initialized Wordleball engine (%d guesses x %d targets, pattern table built in %.3fs)",
            self.n_guess,
            self.n_target,
            time.time() - t0,
        )

    def get_pattern(self, guess_idx: int, target_idx: int) -> int:
        return int(self._table_mv[guess_idx * self.n_target + target_idx])

    def rank_guesses_entropy(
        self,
        cand_indices: Sequence[int],
        cand_probs: Sequence[float],
        win_bonus: float = DEFAULT_WIN_BONUS,
        top_k: int = 10,
    ) -> Tuple[int, float, float, List[Tuple[int, float, float]]]:
        """
        Score all 14,855 guesses by weighted Shannon entropy H(g) and composite score
        H(g) + win_bonus * p_win(g). Returns (best_guess_idx, best_entropy, best_score, top_k_list).
        """
        n_cand = len(cand_indices)
        c_idx = (ctypes.c_int * n_cand)(*cand_indices)
        c_pr = (ctypes.c_double * n_cand)(*cand_probs)

        self.lib.score_guesses_entropy(
            self._table,
            self.n_guess,
            self.n_target,
            c_idx,
            c_pr,
            n_cand,
            self._target_to_guess_arr,
            ctypes.c_double(win_bonus),
            self._out_entropy,
            self._out_score,
        )

        scores = self._out_score
        entropies = self._out_entropy
        best_g = 0
        best_s = -1.0
        top: List[Tuple[float, float, int]] = []
        min_top_s = -1.0
        for g in range(self.n_guess):
            s = scores[g]
            if s > best_s:
                best_s = s
                best_g = g
            if len(top) < top_k:
                top.append((s, entropies[g], g))
                if len(top) == top_k:
                    top.sort(reverse=True)
                    min_top_s = top[-1][0]
            elif s > min_top_s:
                top[-1] = (s, entropies[g], g)
                top.sort(reverse=True)
                min_top_s = top[-1][0]

        top.sort(reverse=True)
        top_formatted = [(g, ent, sc) for (sc, ent, g) in top]
        return best_g, float(entropies[best_g]), float(best_s), top_formatted

    def find_best_subset_opener(
        self,
        allowed_words: set[str],
    ) -> Optional[Dict[str, object]]:
        """
        Using the most recent `score_guesses_entropy` buffer, return the highest-scoring
        opener belonging to `allowed_words` (e.g. 'unused' ace-eligible solutions).
        """
        best_g = -1
        best_s = -1.0
        scores = self._out_score
        entropies = self._out_entropy
        for w in allowed_words:
            g = self.guess_to_idx.get(w)
            if g is not None:
                s = scores[g]
                if s > best_s:
                    best_s = s
                    best_g = g
        if best_g < 0:
            return None
        return {
            "word": self.guesses[best_g],
            "entropy_bits": round(float(entropies[best_g]), 5),
            "composite_score": round(float(best_s), 5),
        }

    def choose_best_guess(
        self,
        cand_indices: List[int],
        cand_weights: List[float],
        turns_left: int,
        win_bonus: float = DEFAULT_WIN_BONUS,
    ) -> Tuple[int, str, float]:
        """
        Choose the optimal next guess over all 14,855 valid words given remaining
        target indices and unnormalized weights.
        """
        n_cand = len(cand_indices)
        assert n_cand > 0

        if n_cand == 1:
            return self.target_to_guess_list[cand_indices[0]], "singleton", 1.0

        total_w = sum(cand_weights)
        if total_w <= 0.0:
            norm_probs = [1.0 / n_cand] * n_cand
        else:
            inv_w = 1.0 / total_w
            norm_probs = [w * inv_w for w in cand_weights]

        if turns_left <= 1:
            best_i = max(range(n_cand), key=lambda i: norm_probs[i])
            return self.target_to_guess_list[cand_indices[best_i]], "final_turn_map", norm_probs[best_i]

        if n_cand == 2:
            best_i = 0 if norm_probs[0] >= norm_probs[1] else 1
            return self.target_to_guess_list[cand_indices[best_i]], "exact_lookahead", 2.0 - norm_probs[best_i]

        post_h = 0.0
        for p in norm_probs:
            if p > 0.0:
                post_h -= p * math.log2(p)
        eff_cand = 2.0 ** post_h

        use_lookahead = (n_cand < LOOKAHEAD_RAW_THRESHOLD) or (
            eff_cand < LOOKAHEAD_EFF_THRESHOLD and n_cand <= LOOKAHEAD_MAX_RAW_FOR_EFF
        )

        if use_lookahead:
            c_idx = (ctypes.c_int * n_cand)(*cand_indices)
            c_pr = (ctypes.c_double * n_cand)(*norm_probs)
            out_g = ctypes.c_int(-1)
            exp_rem = self.lib.solve_exact_lookahead(
                self._table,
                self.n_guess,
                self.n_target,
                self._target_to_guess_arr,
                c_idx,
                c_pr,
                n_cand,
                int(turns_left),
                ctypes.byref(out_g),
            )
            return int(out_g.value), "exact_lookahead", float(exp_rem)

        best_g, best_ent, _best_sc, _ = self.rank_guesses_entropy(
            cand_indices, norm_probs, win_bonus=win_bonus, top_k=1
        )
        return best_g, "weighted_entropy", best_ent

    def build_opener_and_turn2_cache(
        self,
        target_weights: List[float],
        win_bonus: float = DEFAULT_WIN_BONUS,
        top_k: int = 10,
        unused_words: Optional[set[str]] = None,
    ) -> Dict[str, object]:
        """
        Precompute optimal Turn 1 opener rankings, top ace-eligible unused opener,
        and full Turn 2 response lookup table for a given target prior weight vector.
        """
        t0 = time.time()
        cand_indices = [i for i, w in enumerate(target_weights) if w > 0.0]
        total_w = sum(target_weights[i] for i in cand_indices)
        cand_probs = [target_weights[i] / total_w for i in cand_indices]

        prior_entropy = -sum(p * math.log2(p) for p in cand_probs if p > 0.0)

        best_g, best_ent, best_sc, top_list = self.rank_guesses_entropy(
            cand_indices, cand_probs, win_bonus=win_bonus, top_k=top_k
        )
        top_unused = self.find_best_subset_opener(unused_words) if unused_words else None

        buckets: Dict[int, List[int]] = {}
        row_offset = best_g * self.n_target
        for ti in cand_indices:
            p = int(self._table_mv[row_offset + ti])
            buckets.setdefault(p, []).append(ti)

        turn2_lookup: Dict[str, Dict[str, object]] = {}
        for pat, sub_indices in sorted(buckets.items()):
            pat_str = pattern_to_str(pat)
            if pat == WIN_PATTERN:
                turn2_lookup[pat_str] = {
                    "pattern_int": pat,
                    "solved": True,
                    "best_guess": self.guesses[best_g],
                    "remaining_count": 1,
                    "effective_candidates": 1.0,
                    "posterior_entropy_bits": 0.0,
                    "mode": "solved",
                    "metric": 0.0,
                }
                continue

            sub_weights = [target_weights[ti] for ti in sub_indices]
            sub_sum = sum(sub_weights)
            sub_h = -sum((w / sub_sum) * math.log2(w / sub_sum) for w in sub_weights if w > 0.0)
            g2, mode2, metric2 = self.choose_best_guess(
                sub_indices, sub_weights, turns_left=5, win_bonus=win_bonus
            )
            turn2_lookup[pat_str] = {
                "pattern_int": pat,
                "solved": False,
                "best_guess": self.guesses[g2],
                "remaining_count": len(sub_indices),
                "effective_candidates": round(2.0 ** sub_h, 3),
                "posterior_entropy_bits": round(sub_h, 5),
                "mode": mode2,
                "metric": round(metric2, 5),
            }

        elapsed = time.time() - t0
        self.logger.info(
            "Built opener & Turn-2 cache: best_opener=%s (H=%.4f bits), %d reachable patterns in %.3fs",
            self.guesses[best_g],
            best_ent,
            len(turn2_lookup),
            elapsed,
        )

        return {
            "brand": "Wordleball",
            "best_opener": self.guesses[best_g],
            "best_opener_idx": best_g,
            "best_opener_entropy_bits": round(best_ent, 5),
            "best_opener_score": round(best_sc, 5),
            "top_unused_opener": top_unused,
            "prior_entropy_bits": round(prior_entropy, 5),
            "effective_target_pool": round(2.0 ** prior_entropy, 2),
            "positive_target_count": len(cand_indices),
            "reachable_turn2_patterns": len(turn2_lookup),
            "compute_seconds": round(elapsed, 3),
            "top_openers": [
                {
                    "rank": r + 1,
                    "word": self.guesses[g],
                    "entropy_bits": round(ent, 5),
                    "composite_score": round(sc, 5),
                }
                for r, (g, ent, sc) in enumerate(top_list)
            ],
            "turn2_lookup": turn2_lookup,
        }

    def solve_game(
        self,
        secret: str,
        target_weights: List[float],
        opener_idx: Optional[int] = None,
        turn2_by_pat: Optional[Dict[int, int]] = None,
        max_turns: int = 6,
        win_bonus: float = DEFAULT_WIN_BONUS,
    ) -> Dict[str, object]:
        """Simulate a single Wordle game against `secret` under `target_weights`."""
        cand_indices = [i for i, w in enumerate(target_weights) if w > 0.0]
        cand_weights = [target_weights[i] for i in cand_indices]

        guesses_made: List[str] = []
        patterns_seen: List[str] = []
        history: List[Tuple[str, int]] = []
        fell_back = False

        for turn in range(1, max_turns + 1):
            turns_left = max_turns - turn + 1

            if len(cand_indices) > 0:
                if turn == 1 and opener_idx is not None:
                    g_idx = opener_idx
                elif turn == 2 and turn2_by_pat is not None and history[0][1] in turn2_by_pat:
                    g_idx = turn2_by_pat[history[0][1]]
                else:
                    g_idx, _mode, _metric = self.choose_best_guess(
                        cand_indices, cand_weights, turns_left=turns_left, win_bonus=win_bonus
                    )
                g_word = self.guesses[g_idx]
            else:
                fell_back = True
                consistent = [
                    w for w in self.guesses
                    if all(score_word_py(prev_g, w) == prev_p for prev_g, prev_p in history)
                ]
                assert len(consistent) > 0, f"No consistent word found for secret={secret}!"
                g_word = consistent[0]
                g_idx = self.guess_to_idx[g_word]

            pat = score_word_py(g_word, secret)
            guesses_made.append(g_word)
            patterns_seen.append(pattern_to_str(pat))
            history.append((g_word, pat))

            if pat == WIN_PATTERN:
                return {
                    "secret": secret,
                    "solved": True,
                    "guesses_used": turn,
                    "guesses": guesses_made,
                    "patterns": patterns_seen,
                    "fell_back": fell_back,
                }

            if len(cand_indices) > 0:
                row_offset = g_idx * self.n_target
                new_indices: List[int] = []
                new_weights: List[float] = []
                for ti, tw in zip(cand_indices, cand_weights):
                    if int(self._table_mv[row_offset + ti]) == pat:
                        new_indices.append(ti)
                        new_weights.append(tw)
                cand_indices = new_indices
                cand_weights = new_weights

        return {
            "secret": secret,
            "solved": False,
            "guesses_used": max_turns + 1,
            "guesses": guesses_made,
            "patterns": patterns_seen,
            "fell_back": fell_back,
        }


def generate_today_opener_cache(engine: Optional[WordleSolverEngine] = None) -> Dict[str, object]:
    """Load word_pool.json, build today's opener & Turn 2 lookup cache, and save opener_cache.json."""
    logger = setup_logger()
    logger.info("=== Wordleball: Starting solver.py (opener_cache generation) ===")
    pool_data = json.loads(WORD_POOL_PATH.read_text(encoding="utf-8"))
    words_meta = pool_data["words"]

    all_guesses = [e["word"] for e in words_meta]
    entry_by_word = {e["word"]: e for e in words_meta}
    unused_words = {e["word"] for e in words_meta if e["status"] == "unused"}

    if engine is None:
        target_entries = [e for e in words_meta if e["prior_weight"] > 0.0]
        target_words = [e["word"] for e in target_entries]
        engine = WordleSolverEngine(all_guesses, target_words, logger=logger)
        target_weights = [float(e["prior_weight"]) for e in target_entries]
    else:
        target_weights = [float(entry_by_word[w]["prior_weight"]) for w in engine.targets]

    cache = engine.build_opener_and_turn2_cache(
        target_weights, win_bonus=DEFAULT_WIN_BONUS, top_k=10, unused_words=unused_words
    )

    for item in cache["top_openers"]:
        e = entry_by_word[item["word"]]
        item["status"] = e["status"]
        item["prior_prob"] = round(float(e["prior_prob"]), 6)
    if cache.get("top_unused_opener"):
        uw = cache["top_unused_opener"]["word"]
        cache["top_unused_opener"]["status"] = entry_by_word[uw]["status"]
        cache["top_unused_opener"]["prior_prob"] = round(float(entry_by_word[uw]["prior_prob"]), 6)

    cache["reference_date"] = pool_data["metadata"]["reference_date"]
    cache["reference_puzzle_index"] = pool_data["metadata"]["reference_puzzle_index"]
    cache["active_promoted_rules"] = pool_data["metadata"].get("active_promoted_rules", [])
    cache["prior_config"] = pool_data["metadata"]["prior_config"]

    OPENER_CACHE_PATH.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved opener_cache.json (best=%s, top_unused=%s, %d Turn-2 entries)", cache["best_opener"], cache.get("top_unused_opener", {}).get("word"), len(cache["turn2_lookup"]))

    return {
        "brand": "Wordleball",
        "status": "ok",
        "duplicate_letter_tests_passed": True,
        "reference_date": cache["reference_date"],
        "reference_puzzle_index": cache["reference_puzzle_index"],
        "prior_entropy_bits": cache["prior_entropy_bits"],
        "effective_target_pool": cache["effective_target_pool"],
        "best_opener": cache["best_opener"],
        "best_opener_entropy_bits": cache["best_opener_entropy_bits"],
        "top_unused_opener": cache.get("top_unused_opener"),
        "reachable_turn2_patterns": cache["reachable_turn2_patterns"],
        "top_5_openers": cache["top_openers"][:5],
        "cache_file": OPENER_CACHE_PATH.name,
    }


if __name__ == "__main__":
    summary = generate_today_opener_cache()
    print(json.dumps(summary, indent=2))

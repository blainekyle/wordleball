/*
 * Wordleball high-performance exact Wordle scoring, weighted Shannon entropy,
 * and branch-and-bound expected-remaining-guesses lookahead kernel.
 *
 * Compiled with: gcc -O3 -fopenmp -shared -fPIC -o _wordle_core.so _wordle_core.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define NUM_PATTERNS 243
#define WIN_PATTERN  242
#define FAIL_PENALTY 10.0

/* Exact NYT Wordle feedback pattern (0=gray, 1=yellow, 2=green), base-3 packed. */
uint8_t score_word_c(const char *guess, const char *secret) {
    uint8_t res[5] = {0, 0, 0, 0, 0};
    uint8_t counts[26] = {0};

    for (int i = 0; i < 5; i++) {
        if (guess[i] == secret[i]) {
            res[i] = 2;
        } else {
            counts[(unsigned char)(secret[i] - 'a')]++;
        }
    }
    for (int i = 0; i < 5; i++) {
        if (res[i] == 0) {
            int c = (unsigned char)(guess[i] - 'a');
            if (counts[c] > 0) {
                res[i] = 1;
                counts[c]--;
            }
        }
    }
    return (uint8_t)(res[0] + 3 * res[1] + 9 * res[2] + 27 * res[3] + 81 * res[4]);
}

/* Precompute full (n_guess x n_target) pattern matrix. */
void build_pattern_table(
    const char *guesses,
    int n_guess,
    const char *targets,
    int n_target,
    uint8_t *out_table
) {
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < n_guess; g++) {
        const char *gw = guesses + g * 5;
        uint8_t *row = out_table + (size_t)g * (size_t)n_target;
        for (int t = 0; t < n_target; t++) {
            row[t] = score_word_c(gw, targets + t * 5);
        }
    }
}

/*
 * Compute weighted Shannon entropy H(g) = -sum_r P_r log2(P_r) over the normalized
 * posterior probabilities of remaining candidates `cand_idx[0..n_cand-1]`.
 *
 * Also computes `out_score[g] = H(g) + win_bonus * p_win(g)` where p_win(g) is the
 * posterior probability that guess g itself is the answer.
 */
void score_guesses_entropy(
    const uint8_t *table,
    int n_guess,
    int n_target,
    const int *cand_idx,
    const double *cand_probs,
    int n_cand,
    const int *target_to_guess,
    double win_bonus,
    double *out_entropy,
    double *out_score
) {
    double *guess_win_prob = (double *)calloc((size_t)n_guess, sizeof(double));
    for (int i = 0; i < n_cand; i++) {
        int g = target_to_guess[cand_idx[i]];
        if (g >= 0 && g < n_guess) {
            guess_win_prob[g] = cand_probs[i];
        }
    }

    if (n_cand >= 64) {
        /* Dense branchless path with OpenMP across guesses */
        #pragma omp parallel for schedule(static)
        for (int g = 0; g < n_guess; g++) {
            double bprob[NUM_PATTERNS];
            memset(bprob, 0, sizeof(bprob));
            const uint8_t *row = table + (size_t)g * (size_t)n_target;
            for (int i = 0; i < n_cand; i++) {
                bprob[row[cand_idx[i]]] += cand_probs[i];
            }
            double h = 0.0;
            for (int p = 0; p < NUM_PATTERNS; p++) {
                double pr = bprob[p];
                if (pr > 0.0) {
                    h -= pr * log2(pr);
                }
            }
            out_entropy[g] = h;
            out_score[g] = h + win_bonus * guess_win_prob[g];
        }
    } else {
        /* Sparse path for small candidate sets */
        double bprob[NUM_PATTERNS];
        int used_pats[NUM_PATTERNS];
        memset(bprob, 0, sizeof(bprob));
        for (int g = 0; g < n_guess; g++) {
            const uint8_t *row = table + (size_t)g * (size_t)n_target;
            int n_used = 0;
            for (int i = 0; i < n_cand; i++) {
                uint8_t p = row[cand_idx[i]];
                if (bprob[p] == 0.0) {
                    used_pats[n_used++] = p;
                }
                bprob[p] += cand_probs[i];
            }
            double h = 0.0;
            for (int u = 0; u < n_used; u++) {
                int p = used_pats[u];
                double pr = bprob[p];
                if (pr > 0.0) {
                    h -= pr * log2(pr);
                }
                bprob[p] = 0.0;
            }
            out_entropy[g] = h;
            out_score[g] = h + win_bonus * guess_win_prob[g];
        }
    }

    free(guess_win_prob);
}

/* Helper struct for sorting candidate guesses by admissible lower bound. */
typedef struct {
    int guess_idx;
    double lb;
    int max_bucket;
} GuessBound;

static int cmp_guess_bound(const void *a, const void *b) {
    const GuessBound *ga = (const GuessBound *)a;
    const GuessBound *gb = (const GuessBound *)b;
    if (ga->lb < gb->lb) return -1;
    if (ga->lb > gb->lb) return 1;
    if (ga->max_bucket < gb->max_bucket) return -1;
    if (ga->max_bucket > gb->max_bucket) return 1;
    return ga->guess_idx - gb->guess_idx;
}

/*
 * Recursive exact expected-remaining-guesses solver with branch-and-bound pruning.
 * Assumes cand_probs sum to 1.0 over cand_idx[0..n_cand-1].
 */
static double solve_recursive(
    const uint8_t *table,
    int n_guess,
    int n_target,
    const int *target_to_guess,
    const int *cand_idx,
    const double *cand_probs,
    int n_cand,
    int turns_left,
    int depth,
    double alpha_cutoff,
    int *out_best_guess
) {
    if (n_cand <= 0) {
        if (out_best_guess) *out_best_guess = -1;
        return 0.0;
    }
    if (n_cand == 1) {
        if (out_best_guess) *out_best_guess = target_to_guess[cand_idx[0]];
        return 1.0;
    }

    int top_i = 0;
    double top_p = cand_probs[0];
    for (int i = 1; i < n_cand; i++) {
        if (cand_probs[i] > top_p) {
            top_p = cand_probs[i];
            top_i = i;
        }
    }

    if (turns_left <= 1) {
        if (out_best_guess) *out_best_guess = target_to_guess[cand_idx[top_i]];
        return 1.0 + FAIL_PENALTY * (1.0 - top_p);
    }

    if (n_cand == 2) {
        if (out_best_guess) *out_best_guess = target_to_guess[cand_idx[top_i]];
        return 2.0 - top_p;
    }

    int k_limit = (depth == 0) ? 96 : ((depth == 1) ? 24 : 12);
    if (k_limit < n_cand + 12) k_limit = n_cand + 12;

    uint8_t *is_cand_guess = (uint8_t *)calloc((size_t)n_guess, sizeof(uint8_t));
    for (int i = 0; i < n_cand; i++) {
        int cg = target_to_guess[cand_idx[i]];
        if (cg >= 0 && cg < n_guess) is_cand_guess[cg] = 1;
    }

    int b_cnt[NUM_PATTERNS];
    double b_sum[NUM_PATTERNS];
    double b_max[NUM_PATTERNS];
    int used_pats[NUM_PATTERNS];
    memset(b_cnt, 0, sizeof(b_cnt));
    memset(b_sum, 0, sizeof(b_sum));
    memset(b_max, 0, sizeof(b_max));

    GuessBound *shortlist = (GuessBound *)malloc((size_t)(k_limit + n_cand + 4) * sizeof(GuessBound));
    int n_short = 0;
    double worst_short_lb = 1e30;
    int worst_short_pos = -1;

    for (int g = 0; g < n_guess; g++) {
        const uint8_t *row = table + (size_t)g * (size_t)n_target;
        int n_used = 0;
        int max_b = 0;
        for (int i = 0; i < n_cand; i++) {
            uint8_t p = row[cand_idx[i]];
            double pr = cand_probs[i];
            if (b_cnt[p] == 0) {
                used_pats[n_used++] = p;
                b_max[p] = pr;
            } else if (pr > b_max[p]) {
                b_max[p] = pr;
            }
            b_cnt[p]++;
            b_sum[p] += pr;
            if (p != WIN_PATTERN && b_cnt[p] > max_b) {
                max_b = b_cnt[p];
            }
        }

        int informative = !(n_used == 1 && used_pats[0] != WIN_PATTERN);
        double lb = 1.0;

        if (informative) {
            for (int u = 0; u < n_used; u++) {
                int p = used_pats[u];
                if (p == WIN_PATTERN) continue;
                int c = b_cnt[p];
                double s = b_sum[p];
                double m = b_max[p];
                if (c == 1) {
                    lb += s;
                } else if (turns_left == 2) {
                    lb += s + FAIL_PENALTY * (s - m);
                } else {
                    lb += 2.0 * s - m;
                }
            }
        }

        for (int u = 0; u < n_used; u++) {
            int p = used_pats[u];
            b_cnt[p] = 0;
            b_sum[p] = 0.0;
            b_max[p] = 0.0;
        }

        if (!informative) continue;
        if (lb >= alpha_cutoff + 1e-12) continue;

        if (is_cand_guess[g] || n_short < k_limit) {
            shortlist[n_short].guess_idx = g;
            shortlist[n_short].lb = lb;
            shortlist[n_short].max_bucket = max_b;
            n_short++;
            if (worst_short_pos == -1 && n_short >= k_limit) {
                worst_short_lb = -1.0;
                for (int j = 0; j < n_short; j++) {
                    if (!is_cand_guess[shortlist[j].guess_idx] && shortlist[j].lb > worst_short_lb) {
                        worst_short_lb = shortlist[j].lb;
                        worst_short_pos = j;
                    }
                }
            }
        } else if (worst_short_pos >= 0 && lb < worst_short_lb) {
            shortlist[worst_short_pos].guess_idx = g;
            shortlist[worst_short_pos].lb = lb;
            shortlist[worst_short_pos].max_bucket = max_b;
            worst_short_lb = -1.0;
            worst_short_pos = -1;
            for (int j = 0; j < n_short; j++) {
                if (!is_cand_guess[shortlist[j].guess_idx] && shortlist[j].lb > worst_short_lb) {
                    worst_short_lb = shortlist[j].lb;
                    worst_short_pos = j;
                }
            }
        }
    }

    free(is_cand_guess);

    if (n_short == 0) {
        free(shortlist);
        if (out_best_guess) *out_best_guess = target_to_guess[cand_idx[top_i]];
        return 1.0 + FAIL_PENALTY;
    }

    qsort(shortlist, (size_t)n_short, sizeof(GuessBound), cmp_guess_bound);

    double best_cost = alpha_cutoff;
    int best_g = shortlist[0].guess_idx;

    int *sub_idx = (int *)malloc((size_t)n_cand * sizeof(int));
    double *sub_probs = (double *)malloc((size_t)n_cand * sizeof(double));
    uint8_t *cand_pat = (uint8_t *)malloc((size_t)n_cand * sizeof(uint8_t));

    for (int s_i = 0; s_i < n_short; s_i++) {
        if (shortlist[s_i].lb >= best_cost - 1e-12) {
            break;
        }

        int g = shortlist[s_i].guess_idx;
        if (turns_left == 2 || shortlist[s_i].max_bucket <= 2 || depth >= 2) {
            if (shortlist[s_i].lb < best_cost) {
                best_cost = shortlist[s_i].lb;
                best_g = g;
            }
            continue;
        }

        const uint8_t *row = table + (size_t)g * (size_t)n_target;
        int n_used = 0;
        for (int i = 0; i < n_cand; i++) {
            uint8_t p = row[cand_idx[i]];
            cand_pat[i] = p;
            double pr = cand_probs[i];
            if (b_cnt[p] == 0) {
                used_pats[n_used++] = p;
                b_max[p] = pr;
            } else if (pr > b_max[p]) {
                b_max[p] = pr;
            }
            b_cnt[p]++;
            b_sum[p] += pr;
        }

        double cost = 1.0;
        double rem_lb = shortlist[s_i].lb - 1.0;

        for (int u = 0; u < n_used; u++) {
            int p = used_pats[u];
            if (p == WIN_PATTERN) continue;
            int c = b_cnt[p];
            double s = b_sum[p];
            double m = b_max[p];
            if (c == 1) {
                cost += s;
                rem_lb -= s;
            } else if (c == 2) {
                double c2 = 2.0 * s - m;
                cost += c2;
                rem_lb -= c2;
            }
        }

        int pruned = 0;
        for (int u = 0; u < n_used; u++) {
            int p = used_pats[u];
            if (p == WIN_PATTERN) continue;
            int c = b_cnt[p];
            if (c < 3) continue;

            double s = b_sum[p];
            double m = b_max[p];
            double bucket_lb = 2.0 * s - m;
            rem_lb -= bucket_lb;

            double budget = (best_cost - cost - rem_lb) / s;
            if (budget <= 1.0 + 1e-12) {
                pruned = 1;
                break;
            }

            int m_sub = 0;
            double inv_s = 1.0 / s;
            for (int i = 0; i < n_cand; i++) {
                if (cand_pat[i] == p) {
                    sub_idx[m_sub] = cand_idx[i];
                    sub_probs[m_sub] = cand_probs[i] * inv_s;
                    m_sub++;
                }
            }

            double sub_cost = solve_recursive(
                table, n_guess, n_target, target_to_guess,
                sub_idx, sub_probs, m_sub,
                turns_left - 1, depth + 1, budget, NULL
            );
            cost += s * sub_cost;
            if (cost + rem_lb >= best_cost - 1e-12) {
                pruned = 1;
                break;
            }
        }

        for (int u = 0; u < n_used; u++) {
            int p = used_pats[u];
            b_cnt[p] = 0;
            b_sum[p] = 0.0;
            b_max[p] = 0.0;
        }

        if (!pruned && cost < best_cost) {
            best_cost = cost;
            best_g = g;
        }
    }

    free(cand_pat);
    free(sub_probs);
    free(sub_idx);
    free(shortlist);

    if (out_best_guess) *out_best_guess = best_g;
    return best_cost;
}

/* Public ctypes entry point for exact lookahead (packs compact L2-cache sub-table). */
double solve_exact_lookahead(
    const uint8_t *table,
    int n_guess,
    int n_target,
    const int *target_to_guess,
    const int *cand_idx,
    const double *cand_probs,
    int n_cand,
    int turns_left,
    int *out_best_guess
) {
    if (n_cand <= 2 || turns_left <= 1) {
        return solve_recursive(
            table, n_guess, n_target, target_to_guess,
            cand_idx, cand_probs, n_cand,
            turns_left, 0, 1e18, out_best_guess
        );
    }

    /* Pack (n_guess x n_cand) contiguous sub-table (~200 KB) for L2-cache locality */
    uint8_t *packed = (uint8_t *)malloc((size_t)n_guess * (size_t)n_cand);
    int *local_idx = (int *)malloc((size_t)n_cand * sizeof(int));
    int *local_t2g = (int *)malloc((size_t)n_cand * sizeof(int));
    for (int i = 0; i < n_cand; i++) {
        local_idx[i] = i;
        local_t2g[i] = target_to_guess[cand_idx[i]];
    }
    #pragma omp parallel for schedule(static)
    for (int g = 0; g < n_guess; g++) {
        const uint8_t *src = table + (size_t)g * (size_t)n_target;
        uint8_t *dst = packed + (size_t)g * (size_t)n_cand;
        for (int i = 0; i < n_cand; i++) {
            dst[i] = src[cand_idx[i]];
        }
    }

    double res = solve_recursive(
        packed, n_guess, n_cand, local_t2g,
        local_idx, cand_probs, n_cand,
        turns_left, 0, 1e18, out_best_guess
    );

    free(local_t2g);
    free(local_idx);
    free(packed);
    return res;
}

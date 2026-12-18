#!/usr/bin/env python3
"""Fit and evaluate the 5-state Franks et al. (2015) defensive positioning HMM.

Each defender is modeled as occupying one of 5 hidden states at every frame,
corresponding to which offensive player he is guarding. Given a matchup, his
expected spot is a convex combination of that attacker, the ball, and the hoop,
and his actual position is drawn from a circular 2D Gaussian around that spot.
Across consecutive frames, he stays on his current matchup with probability
`rho` or switches uniformly to one of the other four attackers.

Parameters `(g_o, g_b, g_h, sigma, rho)` are fit without matchup labels using
Expectation-Maximization (EM) with an exact forward-backward E-step and closed-
form M-step. Evaluation uses 10-fold leave-one-game-out (LOGO) testing on held-
out marginal log-likelihood and label-free positioning error.

Outputs written to `outputs/02_franks_baseline/`:
  - `franks_logo_fold_params.csv`: per-fold parameters and held-out metrics
  - `franks_logo_summary.csv`: overall LOGO positioning error and log-likelihood
"""

from __future__ import annotations

import time
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HOOP = np.array([-40.75, 0.0], dtype=np.float64)
DEFAULT_GAMES = (114086, 114099, 114169, 114234, 114243, 178442, 179612, 184439, 188630, 191313)
PERMS_5 = np.array(list(permutations(range(5))), dtype=np.int64)  # all 5! = 120 1-to-1 matchings

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_processed"
OUT_DIR = ROOT / "outputs" / "02_franks_baseline"

REQUIRED_KEYS = ("frame", "chance", "O", "D", "B")


def load_games(data_dir: Path = DATA_DIR) -> List[Dict]:
    """Load only the arrays needed by the Franks baseline from each prepared game."""
    games: List[Dict] = []
    for game_id in DEFAULT_GAMES:
        with np.load(data_dir / f"{game_id}_halfcourt.npz", allow_pickle=False) as z:
            game = {k: z[k] for k in REQUIRED_KEYS}
            game["game"] = int(z["game"])
        games.append(game)
    return games


# ---------------------------------------------------------------------------
# 1. Expected spots, Gaussian emissions, and segment packing
# ---------------------------------------------------------------------------


def sequence_resets(frames: np.ndarray, chances: np.ndarray) -> np.ndarray:
    """Return True where a new contiguous half-court sequence begins.

    The Markov chain resets whenever a new chance starts or a frame is skipped,
    so a defender's matchup state never bleeds across separate plays or gaps.
    """
    is_reset = np.zeros(len(frames), dtype=np.bool_)
    if len(frames) > 0:
        is_reset[0] = True
    if len(frames) > 1:
        is_reset[1:] = (np.diff(frames) != 1) | (np.diff(chances) != 0)
    return is_reset


def franks_centroids(O: np.ndarray, B: np.ndarray, g_o: float, g_b: float) -> np.ndarray:
    """Compute each attacker's expected defender spot as a blend of attacker, ball, and hoop.

    Because the three weights sum to 1 (g_h = 1 - g_o - g_b), the weighted average
    `g_o * O + g_b * B + g_h * H` simplifies to `H + g_o * (O - H) + g_b * (B - H)`.
    """
    return HOOP + g_o * (O - HOOP) + g_b * (B[:, None, :] - HOOP)


def emission_loglik(D: np.ndarray, expected_spots: np.ndarray, sigma: float) -> np.ndarray:
    """Compute isotropic 2D Gaussian log-densities log N(D[t, j] | spot[t, k], sigma^2 I_2).

    Returns shape `(n_frames, 5, 5)` where entry `[t, j, k]` measures how well
    defender `j`'s position at frame `t` fits offensive player `k`'s expected spot.
    """
    diff = D[:, :, None, :] - expected_spots[:, None, :, :]
    var = sigma * sigma
    return -0.5 * (diff * diff).sum(axis=-1) / var - np.log(2.0 * np.pi * var)


def pack_segments(reset: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Pack variable-length segments longest-first for batched forward-backward.

    Rather than looping over ~1,500 chances x 5 defenders in Python, we place all
    segments side by side in a padded `(max_len, n_segments, 5, K)` grid ordered
    from longest to shortest. At step `t`, only the first `n_active[t]` segments
    are still running, so the active slice shrinks as shorter possessions end.
    """
    n_frames = len(reset)
    starts = np.flatnonzero(reset)
    lengths = np.r_[starts[1:], n_frames] - starts
    order = np.argsort(-lengths)
    starts, lengths = starts[order], lengths[order]

    n_segs, max_len = len(starts), int(lengths[0])
    offsets = np.cumsum(np.r_[0, lengths[:-1]])
    seg_id = np.repeat(np.arange(n_segs), lengths)
    t_in_seg = np.arange(n_frames) - np.repeat(offsets, lengths)
    orig_idx = np.repeat(starts, lengths) + t_in_seg
    n_active = np.searchsorted(-lengths, -np.arange(1, max_len + 1), side="right")
    return seg_id, t_in_seg, orig_idx, n_active, n_segs, max_len


# ---------------------------------------------------------------------------
# 2. E-step: exact forward-backward algorithm (filtering + smoothing)
# ---------------------------------------------------------------------------


def forward_backward(
    log_emissions: np.ndarray,
    seg_index: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int],
    rho: float,
) -> Tuple[np.ndarray, float, float, float]:
    """Run the HMM E-step across all `(segment, defender)` chains in vectorized NumPy.

    Given per-frame emission log-densities and stay probability `rho`, computes:
      - `post[t, j, k]`: smoothed matchup probability P(z_{t,j} = k | full segment),
        combining evidence from frames both before and after `t`;
      - `stay_exp`: expected number of consecutive frame pairs where a defender
        stayed on the same matchup, used in the M-step to update `rho`;
      - `n_transitions`: total frame-to-frame transitions across all chains;
      - `total_ll`: exact marginal log-likelihood summed over all frames and defenders.
    """
    n_frames, n_defenders, n_states = log_emissions.shape
    seg_id, t_in_seg, orig_idx, n_active, n_segs, max_len = seg_index

    # Transition matrix T: row i holds probabilities of moving from matchup i to matchup k.
    trans = np.full((n_states, n_states), (1.0 - rho) / (n_states - 1), dtype=np.float64)
    np.fill_diagonal(trans, rho)

    # Shift each frame's log-emissions by its max over k so exp() stays in (0, 1] and
    # cannot underflow to zero. We add `log_max` back into `total_ll` at the end.
    log_max = log_emissions.max(axis=2, keepdims=True)
    emit_pad = np.zeros((max_len, n_segs, n_defenders, n_states), dtype=np.float64)
    emit_pad[t_in_seg, seg_id] = np.exp(log_emissions - log_max)[orig_idx]
    emit = emit_pad.reshape(max_len, n_segs * n_defenders, n_states)

    # Forward pass (filtering): step from t = 0 to max_len - 1.
    # At each frame, propagate the previous state probabilities through `trans`, multiply by
    # the new frame's emission likelihoods (Bayes' rule), and normalize by `scale[t]`
    # (Rabiner scaling). Normalized `alpha[t]` is P(z_t | D_{1:t}).
    n_chains = n_segs * n_defenders
    alpha = np.empty((max_len, n_chains, n_states), dtype=np.float64)
    scale = np.ones((max_len, n_chains), dtype=np.float64)
    alpha0 = emit[0] / float(n_states)  # uniform 1/5 prior at the start of every segment
    scale[0] = alpha0.sum(axis=1)
    alpha[0] = alpha0 / scale[0, :, None]

    for t in range(1, max_len):
        n_active_chains = int(n_active[t]) * n_defenders
        alpha_unnorm = (alpha[t - 1, :n_active_chains] @ trans) * emit[t, :n_active_chains]
        step_scale = alpha_unnorm.sum(axis=1)
        alpha[t, :n_active_chains] = alpha_unnorm / step_scale[:, None]
        scale[t, :n_active_chains] = step_scale

    # Backward pass (smoothing): step backward from the end of each segment to t = 0.
    # Multiplying `alpha[t]` by `bwd` brings in evidence from future frames so
    # `post[t]` has neither per-frame flicker nor forward-filtering lag.
    bwd = np.ones((n_chains, n_states), dtype=np.float64)
    post_pad = np.empty((max_len, n_chains, n_states), dtype=np.float64)
    n_end = int(n_active[max_len - 1]) * n_defenders
    post_pad[max_len - 1, :n_end] = alpha[max_len - 1, :n_end]
    stay_exp = 0.0

    for t in range(max_len - 2, -1, -1):
        n_cur = int(n_active[t]) * n_defenders
        n_next = int(n_active[t + 1]) * n_defenders
        if n_cur > n_next:
            # Chains whose segment ends at frame t start their backward pass with bwd = 1.
            bwd[n_next:n_cur] = 1.0
            post_pad[t, n_next:n_cur] = alpha[t, n_next:n_cur]

        # Scaled backward message from frame t + 1; also yields the expected diagonal
        # transition count sum_k xi_t(k, k) = rho * sum_k alpha[t, k] * emit_bwd[k].
        emit_bwd = emit[t + 1, :n_next] * bwd[:n_next] / scale[t + 1, :n_next, None]
        stay_exp += float((alpha[t, :n_next] * emit_bwd).sum()) * rho
        bwd[:n_next] = emit_bwd @ trans.T
        post_pad[t, :n_next] = alpha[t, :n_next] * bwd[:n_next]

    # Unpack smoothed posteriors to original frame order and recover exact log-likelihood.
    post = np.empty((n_frames, n_defenders, n_states), dtype=np.float64)
    post[orig_idx] = post_pad.reshape(max_len, n_segs, n_defenders, n_states)[t_in_seg, seg_id]
    total_ll = float(log_max.sum() + np.log(scale.reshape(max_len, n_segs, n_defenders)[t_in_seg, seg_id]).sum())
    n_transitions = float((n_frames - n_segs) * n_defenders)
    return post, stay_exp, n_transitions, total_ll


# ---------------------------------------------------------------------------
# 3. M-step and EM training loop
# ---------------------------------------------------------------------------


def fit_gamma_wls(D: np.ndarray, O: np.ndarray, B: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    """Update `(g_o, g_b)` by weighted least squares on the convex triangle.

    Given soft matchup weights `weights[t, j, k] = post[t, j, k]`, minimizes the weighted
    squared distance between `(D - H)` and `g_o * (O - H) + g_b * (B - H)` subject to
    `g_o >= 0`, `g_b >= 0`, and `g_o + g_b <= 1`.
    """
    def_offset, off_offset, ball_offset = D - HOOP, O - HOOP, B - HOOP
    weight_per_spot = weights.sum(axis=1)
    weighted_def_sum = np.einsum("njk,njc->nkc", weights, def_offset)

    # Assemble the 2x2 weighted normal equations A @ g = c.
    a00 = float(np.einsum("nk,nkc,nkc->", weight_per_spot, off_offset, off_offset))
    a01 = float(np.einsum("nc,nc->", np.einsum("nk,nkc->nc", weight_per_spot, off_offset), ball_offset))
    a11 = float(np.einsum("n,nc,nc->", weight_per_spot.sum(axis=1), ball_offset, ball_offset))
    A = np.array([[a00, a01], [a01, a11]], dtype=np.float64)
    c = np.array(
        [
            np.einsum("nkc,nkc->", weighted_def_sum, off_offset),
            np.einsum("nc,nc->", weighted_def_sum.sum(axis=1), ball_offset),
        ],
        dtype=np.float64,
    )

    g = np.linalg.solve(A, c)
    if g[0] >= 0.0 and g[1] >= 0.0 and (g[0] + g[1]) <= 1.0:
        return float(g[0]), float(g[1])

    # If the unconstrained optimum falls outside the triangle, check all three edges.
    edge_denom = a00 - 2.0 * a01 + a11
    edge_g_o = float(np.clip((c[0] - c[1] + a11 - a01) / edge_denom, 0.0, 1.0)) if edge_denom > 0 else 0.0
    edge_candidates = [
        (float(np.clip(c[0] / a00, 0.0, 1.0)), 0.0),
        (0.0, float(np.clip(c[1] / a11, 0.0, 1.0))),
        (edge_g_o, 1.0 - edge_g_o),
    ]
    best = min(edge_candidates, key=lambda p: 0.5 * np.array(p) @ A @ np.array(p) - c @ np.array(p))
    return float(best[0]), float(best[1])


def fit_franks_hmm(train_games: List[Dict], max_iter: int = 100, tol: float = 1e-7) -> Dict[str, float]:
    """Fit the unsupervised 5-state Franks (2015) HMM via EM until convergence."""
    D, O, B = (np.concatenate([g[k] for g in train_games]) for k in ("D", "O", "B"))
    seg_idx = pack_segments(np.concatenate([sequence_resets(g["frame"], g["chance"]) for g in train_games]))

    # Start from neutral parameters: equal weights on attacker/ball/hoop, 6 ft spread, 0.90 stay chance.
    g_o, g_b, sigma, rho = 1.0 / 3.0, 1.0 / 3.0, 6.0, 0.90
    expected_spots = franks_centroids(O, B, g_o, g_b)
    prev_ll: Optional[float] = None
    min_ll_step = np.inf

    for it in range(1, max_iter + 1):
        # E-step: turn the current parameters into smoothed matchup weights `post`.
        log_emissions = emission_loglik(D, expected_spots, sigma)
        post, stay_exp, n_transitions, ll = forward_backward(log_emissions, seg_idx, rho)
        if prev_ll is not None:
            min_ll_step = min(min_ll_step, ll - prev_ll)
        prev_ll = ll

        # M-step: turn `post` back into updated parameters in closed form.
        new_g_o, new_g_b = fit_gamma_wls(D, O, B, post)
        new_spots = franks_centroids(O, B, new_g_o, new_g_b)
        diff = D[:, :, None, :] - new_spots[:, None, :, :]
        # Divide by 2 * post.sum() because each 2D residual has two coordinates (x and y).
        new_sigma = float(np.sqrt(max((post * (diff * diff).sum(axis=-1)).sum() / (2.0 * post.sum()), 1e-12)))
        new_rho = float(np.clip(stay_exp / n_transitions, 1e-6, 1.0 - 1e-6))

        delta = max(abs(new_g_o - g_o), abs(new_g_b - g_b), abs(new_sigma - sigma), abs(new_rho - rho))
        g_o, g_b, sigma, rho, expected_spots = new_g_o, new_g_b, new_sigma, new_rho, new_spots
        if delta < tol:
            break

    # Evaluate exact log-likelihood at the converged parameters to verify EM monotonicity (min_ll_step >= 0).
    _, _, _, final_ll = forward_backward(emission_loglik(D, expected_spots, sigma), seg_idx, rho)
    min_ll_step = min(min_ll_step, final_ll - prev_ll) if prev_ll is not None else 0.0
    return dict(
        g_o=g_o,
        g_b=g_b,
        g_h=1.0 - g_o - g_b,
        sigma=sigma,
        rho=rho,
        n_iter=it,
        train_ll=float(final_ll / (len(D) * 5)),
        min_ll_step=float(min_ll_step),
    )


# ---------------------------------------------------------------------------
# 4. Label-free 10-fold leave-one-game-out evaluation
# ---------------------------------------------------------------------------


def mean_positioning_error(D: np.ndarray, expected_spots: np.ndarray) -> float:
    """Average frame positioning error: smallest mean distance over all 5! = 120 1-to-1 matchings."""
    dist = np.linalg.norm(D[:, :, None, :] - expected_spots[:, None, :, :], axis=-1)
    frame_err = np.empty(len(dist), dtype=np.float64)
    def_idx = np.arange(5)[None, :]
    for start in range(0, len(dist), 8192):
        frame_err[start : start + 8192] = dist[start : start + 8192][:, def_idx, PERMS_5].mean(axis=2).min(axis=1)
    return float(frame_err.mean())


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    games = load_games()

    fold_rows: List[Dict[str, float]] = []
    for i, test_game in enumerate(games):
        game_id = int(test_game["game"])
        train_games = [g for j, g in enumerate(games) if j != i]

        # Fit on the 9 training games and evaluate on the held-out game.
        params = fit_franks_hmm(train_games)
        expected_spots = franks_centroids(test_game["O"], test_game["B"], params["g_o"], params["g_b"])
        test_segments = pack_segments(sequence_resets(test_game["frame"], test_game["chance"]))
        _, _, _, test_ll = forward_backward(
            emission_loglik(test_game["D"], expected_spots, params["sigma"]),
            test_segments,
            params["rho"],
        )
        n_frames = len(test_game["frame"])
        test_ll_per_def_frame = float(test_ll / (n_frames * 5))
        pos_err_ft = mean_positioning_error(test_game["D"], expected_spots)

        fold_rows.append(
            dict(
                heldout_game=game_id,
                n_frames=n_frames,
                **params,
                test_ll=test_ll_per_def_frame,
                positioning_error_ft=pos_err_ft,
            )
        )

    fold_df = pd.DataFrame(fold_rows)
    summary_df = pd.DataFrame(
        [
            dict(
                model="Franks baseline (5-state)",
                positioning_error_ft=float(np.average(fold_df["positioning_error_ft"], weights=fold_df["n_frames"])),
                mean_log_likelihood=float(fold_df["test_ll"].mean()),
            )
        ]
    )

    fold_out = fold_df.copy()
    for col in ("g_o", "g_b", "g_h", "sigma", "train_ll", "test_ll", "positioning_error_ft"):
        fold_out[col] = fold_out[col].round(4)
    fold_out["rho"] = fold_out["rho"].round(5)
    fold_out["min_ll_step"] = fold_out["min_ll_step"].map(lambda x: f"{x:.2e}")
    fold_out.to_csv(OUT_DIR / "franks_logo_fold_params.csv", index=False)

    summary_out = summary_df.copy()
    for col in ("positioning_error_ft", "mean_log_likelihood"):
        summary_out[col] = summary_out[col].round(4)
    summary_out.to_csv(OUT_DIR / "franks_logo_summary.csv", index=False)

    print(f"Step 02 — Franks (2015) 10-Fold LOGO Baseline ({time.perf_counter() - t0:.1f}s)\n")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        f"\nLOGO params: g_o={fold_df['g_o'].mean():.4f} [{fold_df['g_o'].min():.4f}, {fold_df['g_o'].max():.4f}], "
        f"g_b={fold_df['g_b'].mean():.4f}, g_h={fold_df['g_h'].mean():.4f}, "
        f"sigma={fold_df['sigma'].mean():.3f} ft, rho={fold_df['rho'].mean():.5f} "
        f"(iters={int(fold_df['n_iter'].min())}-{int(fold_df['n_iter'].max())}, "
        f"min_ll_step={fold_df['min_ll_step'].min():.2e})"
    )


if __name__ == "__main__":
    main()

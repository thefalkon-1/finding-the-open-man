#!/usr/bin/env python3
"""Fit and evaluate the 6-state anisotropic shell defensive positioning HMM.

Extends the 5-state Franks baseline (Step 02) in four ways:
  1. Adaptive weights: smoothly blends three regime-specific `(g_o, g_b, g_a)`
     weight triples (perimeter off-ball, paint-collapse off-ball, and near-ball)
     based on attacker-to-ball and ball-to-hoop distances, anchored 2 ft in
     front of the rim.
  2. Lagged positions: predicts defender spots at frame `t` from offensive and
     ball positions 8 frames (0.32 s) earlier to reflect reaction delay.
  3. Directional variation: replaces the circular Gaussian with an elliptical
     Gaussian aligned with each attacker's line to the rim (`sigma_rad` along
     depth, `sigma_tan` laterally).
  4. Sixth "nobody" state: adds a flat half-court background state during EM
     fitting so off-script defenders do not pull the five expected spots or
     inflate their spreads.

Evaluated with 10-fold leave-one-game-out (LOGO) testing, plus one full 10-game
fit saved for scoring new games with `scripts/score_games.py`.

Outputs written to `outputs/03_shell_spots/`:
  - `shell6_oof_<game_id>.npz`: held-out expected spots and oval spreads `(mu6, sigma_rad, sigma_tan)`
  - `shell6_full_params.npz`: full 10-game fit `(beta, sigma_rad, sigma_tan, train_games)` for new-game scoring
  - `shell6_logo_fold_params.csv`: per-fold parameters and held-out metrics
  - `shell6_logo_summary.csv`: head-to-head LOGO comparison against the Franks baseline
"""

from __future__ import annotations

import time
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Fixed court geometry and shell scales (feet, attacking left hoop at 25 Hz).
HOOP = np.array([-40.75, 0.0], dtype=np.float64)
ANCHOR = HOOP + np.array([2.0, 0.0], dtype=np.float64)  # midpoint of 4.10 ft FIBA restricted area
LAG_FRAMES = 8                                           # 0.32 s causal defender reaction lag
BALL_PROXIMITY_SCALE_FT = 15.0                           # attacker-to-ball proximity scale (ft)
PAINT_DEPTH_SCALE_FT = 22.15                             # ball-to-hoop paint-depth scale: 6.75 m FIBA 3PT arc (ft)
LOG_UNIF_HALFCOURT = float(-np.log(49.21 * 45.93))       # uniform log-density over 15 m x 14 m FIBA half-court

DEFAULT_GAMES = (114086, 114099, 114169, 114234, 114243, 178442, 179612, 184439, 188630, 191313)
PERMS_5 = np.array(list(permutations(range(5))), dtype=np.int64)  # all 5! = 120 1-to-1 matchings

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_processed"
FRANKS_SUMMARY = ROOT / "outputs" / "02_franks_baseline" / "franks_logo_summary.csv"
FRANKS_FOLDS = ROOT / "outputs" / "02_franks_baseline" / "franks_logo_fold_params.csv"
OUT_DIR = ROOT / "outputs" / "03_shell_spots"
FULL_PARAMS_NAME = "shell6_full_params.npz"

REQUIRED_KEYS = ("frame", "chance", "O", "D", "B", "Oid")


def load_games(data_dir: Path = DATA_DIR) -> List[Dict]:
    """Load only the arrays needed by the 6-state shell HMM from each prepared game."""
    games: List[Dict] = []
    for game_id in DEFAULT_GAMES:
        with np.load(data_dir / f"{game_id}_halfcourt.npz", allow_pickle=False) as z:
            game = {k: z[k] for k in REQUIRED_KEYS}
            game["game"] = int(z["game"])
        games.append(game)
    return games


# ---------------------------------------------------------------------------
# 1. Causal lag, 3-regime shell weights, and local attacker-to-hoop frame
# ---------------------------------------------------------------------------


def sequence_resets(frames: np.ndarray, chances: np.ndarray) -> np.ndarray:
    """Return True where a new contiguous half-court sequence begins."""
    is_reset = np.zeros(len(frames), dtype=np.bool_)
    if len(frames) > 0:
        is_reset[0] = True
    if len(frames) > 1:
        is_reset[1:] = (np.diff(frames) != 1) | (np.diff(chances) != 0)
    return is_reset


def lag_ob(game: Dict, lag: int = LAG_FRAMES) -> Tuple[np.ndarray, np.ndarray]:
    """Return offensive and ball positions from `lag` frames earlier, clamped to segment start.

    Clamping to each segment's first frame keeps predictions strictly causal and prevents
    positions from bleeding across separate chances, frame gaps, or lineup changes.
    """
    O, B = game["O"], game["B"]
    n_frames = len(O)
    if lag <= 0 or n_frames == 0:
        return O, B
    is_reset = sequence_resets(game["frame"], game["chance"])
    if n_frames > 1:
        is_reset[1:] |= (game["Oid"][1:] != game["Oid"][:-1]).any(axis=1)
    idx = np.arange(n_frames, dtype=np.int64)
    seg_starts = np.maximum.accumulate(np.where(is_reset, idx, 0))
    lagged_idx = np.maximum(idx - lag, seg_starts)
    return O[lagged_idx], B[lagged_idx]


def regime_weights(O_lag: np.ndarray, B_lag: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth 3-regime mixing weights `(w_perim, w_paint, w_near)` that sum to 1.

    `near_ball` approaches 1 when attacker `k` is close to the ball; `ball_in_paint`
    approaches 1 when the ball is close to the rim. The three mutually exclusive blends are:
      - `w_perim = (1 - near_ball) * (1 - ball_in_paint)`: off-ball defender, ball on perimeter
      - `w_paint = (1 - near_ball) * ball_in_paint`:       off-ball defender, ball near paint
      - `w_near  = near_ball`:                             on-ball or near-ball defender
    """
    dist_off_ball_sq = ((O_lag - B_lag[:, None, :]) ** 2).sum(axis=-1)
    dist_ball_hoop_sq = ((B_lag - HOOP[None, :]) ** 2).sum(axis=-1)
    near_ball = np.exp(-0.5 * dist_off_ball_sq / (BALL_PROXIMITY_SCALE_FT ** 2))
    ball_in_paint = np.exp(-0.5 * dist_ball_hoop_sq / (PAINT_DEPTH_SCALE_FT ** 2))[:, None]
    w_perim = (1.0 - near_ball) * (1.0 - ball_in_paint)
    w_paint = (1.0 - near_ball) * ball_in_paint
    return w_perim, w_paint, near_ball


def local_hoop_basis(O_lag: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build a local orthonormal basis `(unit_rad, unit_tan)` from each lagged attacker to the rim.

    Projecting residuals onto `(unit_rad, unit_tan)` aligns the elliptical Gaussian with the
    defender's depth axis (toward/away from the hoop) and lateral axis (side-to-side).
    """
    to_hoop = HOOP[None, None, :] - O_lag
    norm = np.hypot(to_hoop[..., 0], to_hoop[..., 1])
    safe_norm = np.maximum(norm, 1e-6)
    unit_rad_x = np.where(norm > 1e-6, to_hoop[..., 0] / safe_norm, 1.0)
    unit_rad_y = np.where(norm > 1e-6, to_hoop[..., 1] / safe_norm, 0.0)
    unit_rad = np.stack([unit_rad_x, unit_rad_y], axis=-1)
    unit_tan = np.stack([-unit_rad_y, unit_rad_x], axis=-1)
    return unit_rad, unit_tan


def predict_spots(game: Dict, beta: np.ndarray) -> np.ndarray:
    """Predict expected defender spots `mu[n, 5, 2]` from lagged offensive and ball positions.

    `beta` packs six weights `[gO_perim, gB_perim, gO_paint, gB_paint, gO_near, gB_near]`,
    with each regime's anchor weight given by `gA = 1 - gO - gB`.
    """
    O_lag, B_lag = lag_ob(game)
    w_perim, w_paint, w_near = regime_weights(O_lag, B_lag)
    g_off = (w_perim * beta[0] + w_paint * beta[2] + w_near * beta[4])[..., None]
    g_ball = (w_perim * beta[1] + w_paint * beta[3] + w_near * beta[5])[..., None]
    return ANCHOR + g_off * (O_lag - ANCHOR) + g_ball * (B_lag[:, None, :] - ANCHOR)


def precompute_local_design(
    games: List[Dict],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project defender offsets and the 6 regime features onto `(unit_rad, unit_tan)` once before EM.

    Because `(unit_rad, unit_tan)` and the regime weights depend only on fixed lagged positions,
    every spot coordinate is linear in `beta` (`spot_rad = phi_rad @ beta`, `spot_tan = phi_tan @ beta`).
    Precomputing these projections turns each EM iteration into fast matrix algebra.
    """
    D = np.concatenate([g["D"] for g in games])
    lagged_pairs = [lag_ob(g) for g in games]
    O_lag = np.concatenate([pair[0] for pair in lagged_pairs])
    B_lag = np.concatenate([pair[1] for pair in lagged_pairs])
    is_reset = np.concatenate([sequence_resets(g["frame"], g["chance"]) for g in games])

    unit_rad, unit_tan = local_hoop_basis(O_lag)
    w_perim, w_paint, w_near = regime_weights(O_lag, B_lag)
    off_offset, ball_offset = O_lag - ANCHOR, B_lag - ANCHOR
    off_rad = (off_offset * unit_rad).sum(axis=-1)
    off_tan = (off_offset * unit_tan).sum(axis=-1)
    ball_rad = (ball_offset[:, None, :] * unit_rad).sum(axis=-1)
    ball_tan = (ball_offset[:, None, :] * unit_tan).sum(axis=-1)

    phi_rad = np.stack(
        [w_perim * off_rad, w_perim * ball_rad, w_paint * off_rad, w_paint * ball_rad, w_near * off_rad, w_near * ball_rad],
        axis=-1,
    )
    phi_tan = np.stack(
        [w_perim * off_tan, w_perim * ball_tan, w_paint * off_tan, w_paint * ball_tan, w_near * off_tan, w_near * ball_tan],
        axis=-1,
    )

    def_offset = D - ANCHOR
    def_rad = np.einsum("njc,nkc->njk", def_offset, unit_rad)
    def_tan = np.einsum("njc,nkc->njk", def_offset, unit_tan)
    return def_rad, def_tan, phi_rad, phi_tan, is_reset


# ---------------------------------------------------------------------------
# 2. E-step: 6-state batched forward-backward (5 attacker spots + "nobody")
# ---------------------------------------------------------------------------


def pack_segments(reset: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Pack contiguous segments longest-first so NumPy runs all chains in one batched pass."""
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


def build_trans6(
    stay_attacker: float,
    enter_nobody: float,
    stay_nobody: float,
    init_nobody: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the tied 6x6 transition matrix and initial-frame prior `pi`.

    States 0..4 are the five offensive spots; state 5 is "nobody":
      - `stay_attacker`: probability of staying on the same offensive spot
      - `enter_nobody`:  probability of leaving an offensive spot for "nobody"
      - `(1 - stay_attacker - enter_nobody) / 4`: probability of switching to another spot
      - `stay_nobody`:   probability of staying in "nobody" (`(1 - stay_nobody) / 5` to enter each spot)
      - `init_nobody`:   initial-frame prior on "nobody" (`(1 - init_nobody) / 5` on each spot)
    """
    trans = np.empty((6, 6), dtype=np.float64)
    trans[:5, :5] = (1.0 - stay_attacker - enter_nobody) / 4.0
    np.fill_diagonal(trans[:5, :5], stay_attacker)
    trans[:5, 5] = enter_nobody
    trans[5, :5] = (1.0 - stay_nobody) / 5.0
    trans[5, 5] = stay_nobody
    init_prior = np.array([(1.0 - init_nobody) / 5.0] * 5 + [init_nobody], dtype=np.float64)
    return trans, init_prior


def forward_backward_6(
    log_emissions: np.ndarray,
    seg_index: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int],
    trans: np.ndarray,
    init_prior: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run the 6-state HMM E-step (forward filtering + backward smoothing) with Rabiner scaling.

    Returns:
      - `post[t, j, k]`: smoothed state probabilities over states {0..4, nobody}
      - `xi[6, 6]`:      expected frame-to-frame transition counts summed over all chains
      - `init_counts[6]`: expected initial-frame state counts across all segments, for updating `init_nobody`
      - `total_ll`:      exact marginal log-likelihood summed over all frames and defenders
    """
    n_frames, n_defenders, n_states = log_emissions.shape
    seg_id, t_in_seg, orig_idx, n_active, n_segs, max_len = seg_index

    # Shift each frame's log-emissions by its max over the 6 states to prevent exp() underflow.
    log_max = log_emissions.max(axis=2, keepdims=True)
    emit_pad = np.zeros((max_len, n_segs, n_defenders, n_states), dtype=np.float64)
    emit_pad[t_in_seg, seg_id] = np.exp(log_emissions - log_max)[orig_idx]
    emit = emit_pad.reshape(max_len, n_segs * n_defenders, n_states)

    # Forward pass (filtering): start with `init_prior`, then apply Bayes' rule frame by frame.
    n_chains = n_segs * n_defenders
    alpha = np.empty((max_len, n_chains, n_states), dtype=np.float64)
    scale = np.ones((max_len, n_chains), dtype=np.float64)
    alpha0 = emit[0] * init_prior[None, :]
    scale[0] = alpha0.sum(axis=1)
    alpha[0] = alpha0 / scale[0, :, None]

    for t in range(1, max_len):
        n_active_chains = int(n_active[t]) * n_defenders
        alpha_unnorm = (alpha[t - 1, :n_active_chains] @ trans) * emit[t, :n_active_chains]
        step_scale = alpha_unnorm.sum(axis=1)
        alpha[t, :n_active_chains] = alpha_unnorm / step_scale[:, None]
        scale[t, :n_active_chains] = step_scale

    # Backward pass (smoothing): combine future evidence with `alpha` and accumulate the
    # full 6x6 expected transition count matrix `xi` needed to update transition probabilities.
    bwd = np.ones((n_chains, n_states), dtype=np.float64)
    post_pad = np.empty((max_len, n_chains, n_states), dtype=np.float64)
    n_end = int(n_active[max_len - 1]) * n_defenders
    post_pad[max_len - 1, :n_end] = alpha[max_len - 1, :n_end]
    xi = np.zeros((n_states, n_states), dtype=np.float64)

    for t in range(max_len - 2, -1, -1):
        n_cur = int(n_active[t]) * n_defenders
        n_next = int(n_active[t + 1]) * n_defenders
        if n_cur > n_next:
            bwd[n_next:n_cur] = 1.0
            post_pad[t, n_next:n_cur] = alpha[t, n_next:n_cur]

        # Scaled backward message from frame t + 1; outer product with alpha[t] times trans gives xi_t.
        emit_bwd = emit[t + 1, :n_next] * bwd[:n_next] / scale[t + 1, :n_next, None]
        xi += (alpha[t, :n_next].T @ emit_bwd) * trans
        bwd[:n_next] = emit_bwd @ trans.T
        post_pad[t, :n_next] = alpha[t, :n_next] * bwd[:n_next]

    init_counts = post_pad[0].sum(axis=0)
    post = np.empty((n_frames, n_defenders, n_states), dtype=np.float64)
    post[orig_idx] = post_pad.reshape(max_len, n_segs, n_defenders, n_states)[t_in_seg, seg_id]
    total_ll = float(log_max.sum() + np.log(scale.reshape(max_len, n_segs, n_defenders)[t_in_seg, seg_id]).sum())
    return post, xi, init_counts, total_ll


# ---------------------------------------------------------------------------
# 3. M-step (3-simplex GLS + oval spreads + transitions) and EM loop
# ---------------------------------------------------------------------------


def solve_three_simplex_qp(A: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Minimize `0.5 * b^T A b - c^T b` over three convex triangles (`gO>=0, gB>=0, gO+gB<=1`).

    Returns the unconstrained GLS solution directly when it already sits inside all three
    regime triangles; otherwise projects onto the feasible triangles with SLSQP.
    """
    A_sym = 0.5 * (A + A.T)
    reg = 1e-11 * max(float(np.trace(A_sym)) / 6.0, 1.0)
    b_unconstrained = np.linalg.solve(A_sym + reg * np.eye(6), c)
    if all(
        b_unconstrained[2 * m] >= 0
        and b_unconstrained[2 * m + 1] >= 0
        and b_unconstrained[2 * m] + b_unconstrained[2 * m + 1] <= 1
        for m in range(3)
    ):
        return b_unconstrained

    scale = max(float(np.trace(A_sym)), 1.0)
    A_scaled, c_scaled = A_sym / scale, c / scale
    x0 = np.clip(b_unconstrained, 0.0, 1.0)
    for m in range(3):
        if x0[2 * m : 2 * m + 2].sum() > 1.0:
            x0[2 * m : 2 * m + 2] /= x0[2 * m : 2 * m + 2].sum()
    constraints = [
        {
            "type": "ineq",
            "fun": lambda b, m=m: 1.0 - b[2 * m] - b[2 * m + 1],
            "jac": lambda b, m=m: np.array([-1.0 if i in (2 * m, 2 * m + 1) else 0.0 for i in range(6)]),
        }
        for m in range(3)
    ]
    res = minimize(
        lambda b: 0.5 * float(b @ (A_scaled @ b)) - float(c_scaled @ b),
        x0,
        jac=lambda b: A_scaled @ b - c_scaled,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 6,
        constraints=constraints,
        options={"ftol": 1e-14, "maxiter": 500},
    )
    b_sol = np.clip(res.x, 0.0, 1.0)
    for m in range(3):
        if b_sol[2 * m : 2 * m + 2].sum() > 1.0:
            b_sol[2 * m : 2 * m + 2] /= b_sol[2 * m : 2 * m + 2].sum()
    return b_sol


def build_log_emissions_6(
    resid_rad: np.ndarray,
    resid_tan: np.ndarray,
    var_rad: float,
    var_tan: float,
) -> np.ndarray:
    """Evaluate 6-state emission log-densities from local radial/tangential residuals."""
    log_norm = -np.log(2.0 * np.pi) - 0.5 * np.log(var_rad * var_tan)
    log_emissions = np.empty(resid_rad.shape[:2] + (6,), dtype=np.float64)
    log_emissions[:, :, :5] = log_norm - 0.5 * (resid_rad * resid_rad / var_rad + resid_tan * resid_tan / var_tan)
    log_emissions[:, :, 5] = LOG_UNIF_HALFCOURT
    return log_emissions


def fit_shell6_hmm(train_games: List[Dict], max_iter: int = 300, tol: float = 1e-6) -> Dict[str, object]:
    """Fit the unsupervised 6-state anisotropic shell HMM via EM until convergence."""
    def_rad, def_tan, phi_rad, phi_tan, is_reset = precompute_local_design(train_games)
    seg_idx = pack_segments(is_reset)
    phi_rad_2d, phi_tan_2d = phi_rad.reshape(-1, 6), phi_tan.reshape(-1, 6)

    # Start from neutral parameters: all 3 regimes at equal (1/3, 1/3, 1/3) weights,
    # 6 ft circular spread (var_rad = var_tan = 36), and modest "nobody" entry/prior rates.
    beta = np.full(6, 1.0 / 3.0, dtype=np.float64)
    var_rad, var_tan = 36.0, 36.0
    stay_attacker, enter_nobody, stay_nobody, init_nobody = 0.90, 0.01, 0.90, 0.05
    resid_rad = def_rad - (phi_rad @ beta)[:, None, :]
    resid_tan = def_tan - (phi_tan @ beta)[:, None, :]
    prev_vec: Optional[np.ndarray] = None
    prev_ll: Optional[float] = None
    min_ll_step = np.inf

    for it in range(1, max_iter + 1):
        # E-step: compute smoothed 6-state posteriors and expected transition counts.
        trans, init_prior = build_trans6(stay_attacker, enter_nobody, stay_nobody, init_nobody)
        log_emissions = build_log_emissions_6(resid_rad, resid_tan, var_rad, var_tan)
        post, xi, init_counts, ll = forward_backward_6(log_emissions, seg_idx, trans, init_prior)
        if prev_ll is not None:
            min_ll_step = min(min_ll_step, ll - prev_ll)
        prev_ll = ll

        # M-step (spots and ovals): slice only the 5 attacker columns so probability mass
        # assigned to the 6th "nobody" state drops out and does not distort the shell.
        attacker_weights = post[:, :, :5]
        weight_per_spot = attacker_weights.sum(axis=1).ravel()
        weighted_rad = (attacker_weights * def_rad).sum(axis=1).ravel()
        weighted_tan = (attacker_weights * def_tan).sum(axis=1).ravel()

        # Generalized Least Squares weights radial and tangential normal equations by 1/var_rad and 1/var_tan.
        A_gls = (1.0 / var_rad) * ((weight_per_spot[:, None] * phi_rad_2d).T @ phi_rad_2d) + (
            1.0 / var_tan
        ) * ((weight_per_spot[:, None] * phi_tan_2d).T @ phi_tan_2d)
        c_gls = (1.0 / var_rad) * (weighted_rad @ phi_rad_2d) + (1.0 / var_tan) * (weighted_tan @ phi_tan_2d)
        beta = solve_three_simplex_qp(A_gls, c_gls)

        resid_rad = def_rad - (phi_rad @ beta)[:, None, :]
        resid_tan = def_tan - (phi_tan @ beta)[:, None, :]
        total_weight = max(float(attacker_weights.sum()), 1e-12)
        var_rad = max(float((attacker_weights * resid_rad * resid_rad).sum()) / total_weight, 1e-6)
        var_tan = max(float((attacker_weights * resid_tan * resid_tan).sum()) / total_weight, 1e-6)

        # M-step (transitions and reset prior): closed-form MLE from expected counts (xi, init_counts).
        from_attacker = float(xi[:5].sum())
        stay_attacker = float(np.trace(xi[:5, :5]) / from_attacker)
        enter_nobody = float(xi[:5, 5].sum() / from_attacker)
        stay_nobody = float(xi[5, 5] / xi[5].sum())
        init_nobody = float(init_counts[5] / init_counts.sum())

        param_vec = np.r_[
            beta,
            np.sqrt(var_rad),
            np.sqrt(var_tan),
            stay_attacker,
            enter_nobody,
            stay_nobody,
            init_nobody,
        ]
        if prev_vec is not None and np.abs(param_vec - prev_vec).max() < tol:
            break
        prev_vec = param_vec

    # Final log-likelihood at converged parameters verifies EM monotonicity (min_ll_step >= 0).
    trans, init_prior = build_trans6(stay_attacker, enter_nobody, stay_nobody, init_nobody)
    post, _, _, final_ll = forward_backward_6(
        build_log_emissions_6(resid_rad, resid_tan, var_rad, var_tan), seg_idx, trans, init_prior
    )
    min_ll_step = min(min_ll_step, final_ll - prev_ll) if prev_ll is not None else 0.0
    return dict(
        beta=beta,
        sigma_rad=float(np.sqrt(var_rad)),
        sigma_tan=float(np.sqrt(var_tan)),
        stay_attacker=stay_attacker,
        enter_nobody=enter_nobody,
        stay_nobody=stay_nobody,
        init_nobody=init_nobody,
        iters=int(it),
        train_ll=float(final_ll / (len(def_rad) * 5)),
        min_ll_step=float(min_ll_step),
        train_null_share=float(post[:, :, 5].mean()),
    )


# ---------------------------------------------------------------------------
# 4. Label-free 10-fold LOGO evaluation and full-sample parameter fit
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

    fold_rows: List[Dict[str, object]] = []
    for i, test_game in enumerate(games):
        t_fold = time.perf_counter()
        game_id = int(test_game["game"])
        train_games = [g for j, g in enumerate(games) if j != i]

        # Fit 6-state shell HMM on the 9 training games and score the held-out game.
        params = fit_shell6_hmm(train_games)
        beta = np.asarray(params["beta"], dtype=np.float64)
        sigma_rad = float(params["sigma_rad"])
        sigma_tan = float(params["sigma_tan"])
        expected_spots = predict_spots(test_game, beta)

        def_rad_te, def_tan_te, phi_rad_te, phi_tan_te, reset_te = precompute_local_design([test_game])
        resid_rad_te = def_rad_te - (phi_rad_te @ beta)[:, None, :]
        resid_tan_te = def_tan_te - (phi_tan_te @ beta)[:, None, :]
        trans_te, prior_te = build_trans6(
            float(params["stay_attacker"]),
            float(params["enter_nobody"]),
            float(params["stay_nobody"]),
            float(params["init_nobody"]),
        )
        log_emissions_te = build_log_emissions_6(resid_rad_te, resid_tan_te, sigma_rad ** 2, sigma_tan ** 2)
        _, _, _, test_ll = forward_backward_6(log_emissions_te, pack_segments(reset_te), trans_te, prior_te)

        n_frames = len(test_game["frame"])
        test_ll_per_def_frame = float(test_ll / (n_frames * 5))
        pos_err_ft = mean_positioning_error(test_game["D"], expected_spots)

        # Save only the three fields Step 04 needs to compute held-out defensive attention.
        np.savez_compressed(
            OUT_DIR / f"shell6_oof_{game_id}.npz",
            mu6=expected_spots.astype(np.float32),
            sigma_rad=np.asarray(sigma_rad),
            sigma_tan=np.asarray(sigma_tan),
        )

        fold_rows.append(
            dict(
                heldout_game=game_id,
                n_frames=n_frames,
                g_o_perim=beta[0],
                g_b_perim=beta[1],
                g_a_perim=1.0 - beta[0] - beta[1],
                g_o_paint=beta[2],
                g_b_paint=beta[3],
                g_a_paint=1.0 - beta[2] - beta[3],
                g_o_near=beta[4],
                g_b_near=beta[5],
                g_a_near=1.0 - beta[4] - beta[5],
                sigma_rad=sigma_rad,
                sigma_tan=sigma_tan,
                stay_attacker=params["stay_attacker"],
                enter_nobody=params["enter_nobody"],
                stay_nobody=params["stay_nobody"],
                init_nobody=params["init_nobody"],
                n_iter=params["iters"],
                min_ll_step=params["min_ll_step"],
                train_ll=params["train_ll"],
                test_ll=test_ll_per_def_frame,
                positioning_error_ft=pos_err_ft,
                train_null_share=params["train_null_share"],
            )
        )
        print(
            f"  [{i + 1:2d}/10] Game {game_id}: {params['iters']:2d} iters ({time.perf_counter() - t_fold:4.1f}s) | "
            f"ovals {sigma_rad:.2f}x{sigma_tan:.2f} ft | err={pos_err_ft:.3f} ft | test_ll={test_ll_per_def_frame:.4f}",
            flush=True,
        )

    # Fit once on all 10 games and save the parameters needed by score_games.py.
    full_params = fit_shell6_hmm(games)
    np.savez_compressed(
        OUT_DIR / FULL_PARAMS_NAME,
        beta=np.asarray(full_params["beta"], dtype=np.float64),
        sigma_rad=np.asarray(float(full_params["sigma_rad"])),
        sigma_tan=np.asarray(float(full_params["sigma_tan"])),
        train_games=np.array([int(g["game"]) for g in games], dtype=np.int64),
    )
    print(
        f"  [all] Fit on all {len(games)} games: {full_params['iters']} iters | "
        f"ovals {full_params['sigma_rad']:.2f}x{full_params['sigma_tan']:.2f} ft -> {FULL_PARAMS_NAME}",
        flush=True,
    )

    fold_df = pd.DataFrame(fold_rows)
    shell_err = float(np.average(fold_df["positioning_error_ft"], weights=fold_df["n_frames"]))
    shell_ll = float(fold_df["test_ll"].mean())
    shell_row = pd.DataFrame(
        [
            dict(
                model="Shell model (6-state)",
                positioning_error_ft=shell_err,
                mean_log_likelihood=shell_ll,
            )
        ]
    )
    summary_df = (
        pd.concat([pd.read_csv(FRANKS_SUMMARY), shell_row], ignore_index=True)
        if FRANKS_SUMMARY.exists()
        else shell_row
    )

    fold_out = fold_df.copy()
    four_dec_cols = (
        "g_o_perim", "g_b_perim", "g_a_perim",
        "g_o_paint", "g_b_paint", "g_a_paint",
        "g_o_near", "g_b_near", "g_a_near",
        "sigma_rad", "sigma_tan", "train_ll", "test_ll", "positioning_error_ft", "train_null_share",
    )
    for col in four_dec_cols:
        fold_out[col] = fold_out[col].round(4)
    for col in ("stay_attacker", "enter_nobody", "stay_nobody", "init_nobody"):
        fold_out[col] = fold_out[col].round(5)
    fold_out["min_ll_step"] = fold_out["min_ll_step"].map(lambda x: f"{x:.2e}")
    fold_out.to_csv(OUT_DIR / "shell6_logo_fold_params.csv", index=False)

    summary_out = summary_df.copy()
    for col in ("positioning_error_ft", "mean_log_likelihood"):
        summary_out[col] = summary_out[col].round(4)
    summary_out.to_csv(OUT_DIR / "shell6_logo_summary.csv", index=False)

    print(f"\nStep 03 — 6-State Anisotropic Shell HMM ({time.perf_counter() - t0:.1f}s)\n")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if FRANKS_FOLDS.exists():
        franks_df = pd.read_csv(FRANKS_FOLDS).set_index("heldout_game")
        shell_df = fold_df.set_index("heldout_game")
        franks_err = float(np.average(franks_df["positioning_error_ft"], weights=franks_df["n_frames"]))
        err_wins = int((shell_df["positioning_error_ft"] < franks_df.loc[shell_df.index, "positioning_error_ft"]).sum())
        ll_wins = int((shell_df["test_ll"] > franks_df.loc[shell_df.index, "test_ll"]).sum())
        pct_drop = 100.0 * (franks_err - shell_err) / franks_err
        print(
            f"\nvs. Franks baseline: positioning error {franks_err:.2f} -> {shell_err:.2f} ft (-{pct_drop:.1f}%, "
            f"better in {err_wins}/{len(shell_df)} games) | "
            f"log-likelihood {franks_df['test_ll'].mean():.2f} -> {shell_ll:.2f} (better in {ll_wins}/{len(shell_df)} games)"
        )
    print(
        f"Ovals: sigma_rad={fold_df['sigma_rad'].min():.2f}-{fold_df['sigma_rad'].max():.2f} ft, "
        f"sigma_tan={fold_df['sigma_tan'].min():.2f}-{fold_df['sigma_tan'].max():.2f} ft | "
        f"nobody train={100 * fold_df['train_null_share'].mean():.1f}% | "
        f"min_ll_step={fold_df['min_ll_step'].min():.2e}"
    )


if __name__ == "__main__":
    main()

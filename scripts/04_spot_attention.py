#!/usr/bin/env python3
"""Compute per-frame defensive attention `A[t, k]` from held-out shell spots.

For each frame and each defender `j`, evaluates the five fitted elliptical
Gaussian likelihoods from Step 03 at `j`'s position and normalizes them to sum
to 1 across the five offensive players. Summing those shares across all five
defenders gives each offensive player `k` an attention score `A[t, k]`, with
total floor attention conserved at `sum_k A[t, k] = 5.0`.

Both the EM-only "nobody" state and HMM transition memory are dropped here:
dropping "nobody" keeps every unit of attention allocated to offensive players,
and scoring each frame independently keeps openings free of filtering lag.

Outputs written to `outputs/04_spot_attention/`:
  - `spot_attention_<game_id>.npz`: per-frame attention `A[n, 5]` and pairwise
    defender-to-attacker shares `share[n, 5, 5]`
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.special import logsumexp

HOOP = np.array([-40.75, 0.0], dtype=np.float64)
LAG_FRAMES = 8               # 0.32 s causal lag for oval axes (matches Step 03)
TAU_A = 0.50                 # open-man attention threshold (under half a defender)
SCORE_RADIUS_FT = 27.5       # max distance from rim to count as an open threat
MIN_BALL_DIST_FT = 6.0       # min distance from the ball (off-ball requirement)
MIN_DEFENDER_DIST_FT = 6.0   # min distance from nearest defender
DEFAULT_GAMES = (114086, 114099, 114169, 114234, 114243, 178442, 179612, 184439, 188630, 191313)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_processed"
SPOTS_DIR = ROOT / "outputs" / "03_shell_spots"
OUT_DIR = ROOT / "outputs" / "04_spot_attention"

REQUIRED_KEYS = ("frame", "chance", "O", "D", "B", "Oid")


def lag_offense(game: Dict, lag: int = LAG_FRAMES) -> np.ndarray:
    """Return offensive positions from `lag` frames earlier, clamped to each segment start."""
    O = game["O"]
    n_frames = len(O)
    if lag <= 0 or n_frames == 0:
        return O
    is_reset = np.zeros(n_frames, dtype=np.bool_)
    is_reset[0] = True
    if n_frames > 1:
        is_reset[1:] = (
            (np.diff(game["frame"]) != 1)
            | (np.diff(game["chance"]) != 0)
            | (game["Oid"][1:] != game["Oid"][:-1]).any(axis=1)
        )
    idx = np.arange(n_frames, dtype=np.int64)
    seg_starts = np.maximum.accumulate(np.where(is_reset, idx, 0))
    return O[np.maximum(idx - lag, seg_starts)]


def compute_spot_attention(
    game: Dict,
    expected_spots: np.ndarray,
    sigma_rad: float,
    sigma_tan: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute defender shares `share[n, 5, 5]` and player attention totals `attn[n, 5]`.

    Each defender's five elliptical Gaussian log-densities are normalized with a
    frame-by-frame softmax (`logsumexp` prevents underflow), so every defender
    contributes exactly 1.0 unit of attention split across the five attackers.
    """
    D = game["D"].astype(np.float64)
    O_lag = lag_offense(game).astype(np.float64)
    spots_f64 = np.asarray(expected_spots, dtype=np.float64)

    # Local unit radial (toward hoop) and tangential (lateral) axes for each lagged attacker.
    vec_x = HOOP[0] - O_lag[:, :, 0]
    vec_y = HOOP[1] - O_lag[:, :, 1]
    dist_to_hoop = np.hypot(vec_x, vec_y)
    safe_dist = np.maximum(dist_to_hoop, 1e-6)
    unit_rad_x = np.where(dist_to_hoop > 1e-6, vec_x / safe_dist, 1.0)
    unit_rad_y = np.where(dist_to_hoop > 1e-6, vec_y / safe_dist, 0.0)
    unit_tan_x, unit_tan_y = -unit_rad_y, unit_rad_x

    # Elliptical Gaussian log-density of defender j at attacker k's expected spot: shape (n, 5, 5).
    diff_x = D[:, :, None, 0] - spots_f64[:, None, :, 0]
    diff_y = D[:, :, None, 1] - spots_f64[:, None, :, 1]
    resid_rad = diff_x * unit_rad_x[:, None, :] + diff_y * unit_rad_y[:, None, :]
    resid_tan = diff_x * unit_tan_x[:, None, :] + diff_y * unit_tan_y[:, None, :]
    var_rad, var_tan = float(sigma_rad) ** 2, float(sigma_tan) ** 2
    log_density = (
        -np.log(2.0 * np.pi)
        - 0.5 * np.log(var_rad * var_tan)
        - 0.5 * (resid_rad * resid_rad / var_rad + resid_tan * resid_tan / var_tan)
    )

    # Normalize across the 5 spots (no "nobody", no memory), then sum across the 5 defenders.
    share = np.exp(log_density - logsumexp(log_density, axis=2, keepdims=True))
    attn = share.sum(axis=1)
    return attn, share


def wide_open_offball_mask(game: Dict) -> np.ndarray:
    """Boolean mask of off-ball attackers meeting the rim, ball, and defender distance thresholds."""
    O, D, B = game["O"], game["D"], game["B"]
    dist_to_hoop = np.linalg.norm(O - HOOP[None, None, :], axis=-1)
    dist_to_ball = np.linalg.norm(O - B[:, None, :], axis=-1)
    nearest_def_dist = np.linalg.norm(D[:, :, None, :] - O[:, None, :, :], axis=-1).min(axis=1)
    return (
        (dist_to_hoop <= SCORE_RADIUS_FT)
        & (dist_to_ball >= MIN_BALL_DIST_FT)
        & (nearest_def_dist >= MIN_DEFENDER_DIST_FT)
    )


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_attn, wide_attn = [], []
    max_conservation_err = 0.0

    for game_id in DEFAULT_GAMES:
        with np.load(DATA_DIR / f"{game_id}_halfcourt.npz", allow_pickle=False) as z:
            game = {k: z[k] for k in REQUIRED_KEYS}
        with np.load(SPOTS_DIR / f"shell6_oof_{game_id}.npz", allow_pickle=False) as s:
            expected_spots = s["mu6"]
            sigma_rad = float(s["sigma_rad"])
            sigma_tan = float(s["sigma_tan"])

        attn, share = compute_spot_attention(game, expected_spots, sigma_rad, sigma_tan)
        conservation_err = float(np.max(np.abs(attn.sum(axis=1) - 5.0)))
        max_conservation_err = max(max_conservation_err, conservation_err)
        if conservation_err >= 1e-11:
            raise ValueError(f"Attention conservation failed on game {game_id}: max error {conservation_err:.2e}")

        np.savez_compressed(
            OUT_DIR / f"spot_attention_{game_id}.npz",
            A=attn.astype(np.float32),
            share=share.astype(np.float32),
        )

        all_attn.append(attn.ravel())
        wide_attn.append(attn[wide_open_offball_mask(game)])

    attn_all = np.concatenate(all_attn)
    attn_wide = np.concatenate(wide_attn)

    print(f"Step 04 — Defensive Attention ({time.perf_counter() - t0:.1f}s)")
    print(f"  Max conservation error |sum_k A - 5|: {max_conservation_err:.2e}")
    for label, arr in [("All half-court attacker-frames", attn_all), ("Wide-open off-ball frames", attn_wide)]:
        quantiles = np.quantile(arr, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        print(
            f"  {label:32s}: N={len(arr):9,d} | mean={arr.mean():.3f} | "
            f"A<{TAU_A:.2f}: {100 * (arr < TAU_A).mean():5.2f}% | "
            f"A in [0.8,1.2]: {100 * ((arr >= 0.8) & (arr <= 1.2)).mean():5.2f}% | "
            f"q05..q95={np.round(quantiles, 2)}"
        )


if __name__ == "__main__":
    main()

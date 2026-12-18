#!/usr/bin/env python3
"""Evaluate defensive attention and open-man openings against game outcomes.

Reads the prepared half-court tracking arrays (Step 01), per-frame defensive
attention scores `A[t, k]` (Step 04), and raw SkillCorner Dynamic Events to
reproduce the three empirical analyses in the writeup:
  1. Value Beyond Distance: 1-second snapshots of off-ball players meeting the
     distance and duration thresholds, comparing open (`mean A < 0.50`) against
     all others with chance-clustered OLS controlling for five distances and
     game fixed effects.
  2. Offensive Payoff: complete openings (`A < 0.50` for >= 10 frames, bridging
     <= 5-frame gaps), comparing chance expected points and 2PT/3PT shot quality
     when the ball reaches an open man within 2 seconds versus otherwise.
  3. How Openings Happen: offensive action triggers and ball-screen opening rates
     by screener coverage (`show`, `soft`, `switch`).

Outputs written to `outputs/05_open_man/`:
  - `open_man_summary.json`: all headline writeup metrics in one structured file
  - `value_beyond_distance.csv`: 1-second snapshot raw and adjusted lift table
  - `open_man_payoff.csv`: chance-level expected points and CR1 regression table
  - `open_man_shot_quality.csv`: 2PT and 3PT expected FG% comparison
  - `open_man_cause_ledger.csv`: openings by triggering offensive action
  - `open_man_pnr_ledger.csv`: ball-screen opening rates by screener coverage
  - `open_man_episodes.csv`: episode-level table of all openings
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

HOOP = np.array([-40.75, 0.0], dtype=np.float64)
FPS = 25.0
DEFAULT_GAMES = (114086, 114099, 114169, 114234, 114243, 178442, 179612, 184439, 188630, 191313)
SNAPSHOT_CTRL_COLS = ("closest_d", "second_d", "d_ball", "ball_r_hoop", "r_hoop")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_processed"
ATTN_DIR = ROOT / "outputs" / "04_spot_attention"
OUT_DIR = ROOT / "outputs" / "05_open_man"
MATCHES_DIR = Path(
    os.environ.get("SKILLCORNER_MATCHES_DIR")
    or (ROOT.parent / "opendata-basketball-main" / "data" / "matches")
)

GAME_KEYS = ("frame", "chance", "chance_ids", "O", "D", "B", "Oid", "Ospd", "shot_clock", "off_team", "def_team")
ACTION_EVENT_KEYS = (
    ("picks", "pick"),
    ("drives", "drive"),
    ("off_ball_screens", "obs"),
    ("handoffs", "handoff"),
    ("posts", "post"),
    ("isolations", "iso"),
)


@dataclass(frozen=True)
class OpenManConfig:
    """Openness definition, exclusion rules, outcome windows, and trigger thresholds."""

    tau_a: float = 0.50               # attention threshold (under half a defender)
    min_frames: int = 10              # 0.40 s minimum sustained openness at 25 Hz
    max_gap: int = 5                  # bridge brief <= 0.20 s flickers inside segments
    score_radius_ft: float = 27.5     # max distance from rim
    offball_min_ft: float = 6.0       # min distance from ball
    wide_open_ft: float = 6.0         # min distance from nearest defender
    reach_frames: int = 50            # 2.00 s window for ball to reach the open player
    ball_reach_ft: float = 3.5        # proximity threshold for ball reaching player
    shot_frames: int = 75             # 3.00 s window for the open player to shoot
    grid_stride: int = 25             # 1.00 s sampling stride for Value Beyond Distance
    min_shot_clock: float = 2.0       # exclude end-of-clock desperation frames
    min_sec_to_shot: float = 0.50     # exclude plays where offense shoots within 0.5 s
    cause_pre_frames: int = 50        # lookback window (-2.0 s) for triggering action
    cause_post_frames: int = 5        # overlap tolerance (+0.2 s) for triggering action
    pass_rotation_pre_frames: int = 38  # lookback window (-1.52 s) for pass-rotation trigger
    cut_lookback_frames: int = 30     # lookback window (-1.20 s) for cut displacement and speed
    cut_disp_ft: float = 6.0          # displacement threshold for classifying a cut
    cut_peak_spd_fps: float = 8.0     # peak speed threshold for classifying a cut
    paint_radius_ft: float = 12.0     # rim radius defining ball-in-paint control
    pick_match_tol_frames: int = 8    # max frame gap when matching a pick to half-court tracking
    pick_pre_frames: int = 5          # window before pick (-0.20 s) for attributing an opening
    pick_post_frames: int = 50        # window after pick (+2.00 s) for attributing an opening
    min_picks_per_coverage: int = 20  # min picks required to report a screener coverage type


# ---------------------------------------------------------------------------
# 1. Segment helpers, court geometry, chance expected points, and CR1 OLS
# ---------------------------------------------------------------------------


def sequence_resets(frames: np.ndarray, chances: np.ndarray) -> np.ndarray:
    """Return True where a new contiguous half-court segment begins."""
    is_reset = np.zeros(len(frames), dtype=np.bool_)
    if len(frames) > 0:
        is_reset[0] = True
    if len(frames) > 1:
        is_reset[1:] = (np.diff(frames) != 1) | (np.diff(chances) != 0)
    return is_reset


def canon_id(raw_id: Any, alias_map: Dict[int, int]) -> int:
    """Map a raw SkillCorner playerId to its canonical ID (-1 if missing)."""
    if raw_id is None or (isinstance(raw_id, (float, np.floating)) and not np.isfinite(raw_id)):
        return -1
    raw_int = int(raw_id)
    return -1 if raw_int < 0 else int(alias_map.get(raw_int, raw_int))


def classify_spot(ox: float, oy: float, r_hoop: float) -> str:
    """Classify an attacking-left coordinate into five FIBA/ACB court zones."""
    abs_y = abs(float(oy))
    if r_hoop < 12.0:
        return "dunker_rim"
    if ox <= -35.5 and abs_y >= 19.5:
        return "corner_3"
    if r_hoop >= 21.4:
        return "top_3" if abs_y < 9.0 else "wing_3"
    return "midrange"


def close_short_gaps(mask: np.ndarray, reset: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """Bridge False gaps of length <= `max_gap` strictly within contiguous segments."""
    out = mask.copy()
    n_frames, i = len(out), 0
    while i < n_frames:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n_frames and not out[j]:
            j += 1
        if i > 0 and j < n_frames and (j - i) <= max_gap and not reset[i : j + 1].any():
            out[i:j] = True
        i = j
    return out


def contiguous_runs(mask: np.ndarray, reset: np.ndarray, min_len: int = 10) -> List[Tuple[int, int]]:
    """Return inclusive `(start, end)` indices of True runs of length >= `min_len` within segments."""
    runs: List[Tuple[int, int]] = []
    start = -1
    for pos, is_open in enumerate(mask):
        is_break = pos > 0 and bool(reset[pos])
        if is_open and not is_break:
            if start < 0:
                start = pos
        else:
            if start >= 0 and (pos - start) >= min_len:
                runs.append((start, pos - 1))
            start = pos if (is_open and is_break) else -1
    if start >= 0 and (len(mask) - start) >= min_len:
        runs.append((start, len(mask) - 1))
    return runs


def empirical_ft_pct(raw_events: Dict[int, Dict[str, Any]]) -> Tuple[float, int, int]:
    """Compute sample free-throw make rate across all games for valuing fouled chances."""
    made, total = 0, 0
    for events in raw_events.values():
        for ft in events.get("free_throws", []):
            total += 1
            if ft.get("outcome") is True or str(ft.get("outcome", "")).upper() in ("MAKE", "MADE"):
                made += 1
    return (float(made / total) if total else 0.7651), made, total


def chance_expected_points(raw_ev: Dict[str, Any], ft_pct: float) -> Dict[str, Dict[str, Any]]:
    """Assign expected points to each chance from SkillCorner shot quality, FTs, and turnovers.

    Shots are valued at `2 * shotQuality` (twos) or `3 * shotQuality` (threes), free
    throws at the sample FT make rate (`ft_pct * n_fts`), and turnovers at `0.0`.
    Chances without a shot, free throw, or turnover (e.g., non-shooting fouls or
    end-of-quarter expirations) receive NaN.
    """
    shots_by_chance: Dict[str, List[dict]] = {}
    for shot in raw_ev.get("shots", []):
        shots_by_chance.setdefault(str(shot["chanceId"]), []).append(shot)
    fts_by_chance: Dict[str, List[dict]] = {}
    for ft in raw_ev.get("free_throws", []):
        fts_by_chance.setdefault(str(ft["chanceId"]), []).append(ft)
    turnovers_by_chance: Dict[str, List[dict]] = {}
    for turnover in raw_ev.get("turnovers", []):
        turnovers_by_chance.setdefault(str(turnover["chanceId"]), []).append(turnover)

    out: Dict[str, Dict[str, Any]] = {}
    for chance in raw_ev.get("chances", []):
        chance_id = str(chance["id"])
        chance_shots = shots_by_chance.get(chance_id, [])
        chance_fts = fts_by_chance.get(chance_id, [])
        chance_turnovers = turnovers_by_chance.get(chance_id, [])
        outcome = str(chance.get("outcome") or "")
        n_fts = len(chance_fts)

        shot_start_frames = [int(s["startFrame"]) for s in chance_shots if s.get("startFrame") is not None]
        first_shot_frame: Optional[int] = min(shot_start_frames) if shot_start_frames else None
        first_shot = (
            min(
                chance_shots,
                key=lambda s: (s.get("startFrame") is None, int(s["startFrame"]) if s.get("startFrame") is not None else 0),
            )
            if chance_shots
            else None
        )

        if first_shot is not None and first_shot.get("shotQuality") is not None:
            is_three = bool(first_shot.get("three", False))
            shot_quality = float(first_shot["shotQuality"]) / 100.0
            shot_xpts = (3.0 if is_three else 2.0) * shot_quality
            expected_pts = shot_xpts + ft_pct * n_fts
            has_shot, first_is_3 = 1, (1.0 if is_three else 0.0)
        else:
            has_shot, first_is_3, shot_quality = 0, np.nan, np.nan
            if first_shot is None and n_fts > 0:
                expected_pts = ft_pct * n_fts
            elif first_shot is None and (outcome.upper() == "TO" or len(chance_turnovers) > 0):
                expected_pts = 0.0
            else:
                expected_pts = np.nan

        out[chance_id] = dict(
            chance_has_shot=has_shot,
            chance_expected_pts=expected_pts,
            chance_first_is_3=first_is_3,
            chance_first_sq=shot_quality,
            first_shot_frame=first_shot_frame,
        )
    return out


def cluster_robust_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: Sequence[str],
    cluster_cols: Sequence[str],
    *,
    add_game_fe: bool = True,
) -> Dict[str, Any]:
    """OLS with Liang-Zeger CR1 cluster-robust standard errors and optional game fixed effects.

    Standard errors are clustered by chance because multiple 1-second snapshots or
    multiple openings during the same chance share the same defensive sequence and
    possession outcome. Missing numeric controls (e.g., occasional missing shot-clock
    readings) are median-imputed so rows are not dropped.
    """
    valid = np.isfinite(df[y_col].to_numpy(dtype=np.float64))
    work = df.loc[valid].reset_index(drop=True)
    y = work[y_col].to_numpy(dtype=np.float64)

    names = ["intercept"]
    design_cols = [np.ones((len(work), 1), dtype=np.float64)]
    for col in x_cols:
        vals = work[col].to_numpy(dtype=np.float64).copy()
        if np.any(~np.isfinite(vals)):
            vals = np.where(np.isfinite(vals), vals, float(np.nanmedian(vals)))
        design_cols.append(vals[:, None])
        names.append(col)
    if add_game_fe:
        for game_id in np.sort(work["game"].unique())[1:]:
            design_cols.append((work["game"].to_numpy() == game_id).astype(np.float64)[:, None])
            names.append(f"fe_game_{int(game_id)}")

    X = np.concatenate(design_cols, axis=1)
    n_obs, n_params = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # Sum score vectors X_i * e_i within each cluster and apply the CR1 small-sample correction.
    cluster_keys = work[list(cluster_cols)].astype(str).agg("_".join, axis=1).to_numpy()
    _, cluster_inv = np.unique(cluster_keys, return_inverse=True)
    n_clusters = int(cluster_inv.max()) + 1
    scores = np.zeros((n_clusters, n_params), dtype=np.float64)
    np.add.at(scores, cluster_inv, X * resid[:, None])
    dof_scale = (n_clusters / max(n_clusters - 1, 1)) * ((n_obs - 1) / max(n_obs - n_params, 1))
    cov_cr1 = dof_scale * (XtX_inv @ (scores.T @ scores) @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov_cr1), 0.0))

    df_t = max(n_clusters - 1, 1)
    t_crit = float(stats.t.ppf(0.975, df=df_t))
    t_vals = np.where(se > 1e-12, beta / np.maximum(se, 1e-12), 0.0)
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_t)
    coefs = {
        name: dict(
            coef=float(beta[i]),
            se=float(se[i]),
            p_val=float(p_vals[i]),
            ci95_lo=float(beta[i] - t_crit * se[i]),
            ci95_hi=float(beta[i] + t_crit * se[i]),
        )
        for i, name in enumerate(names)
    }
    return dict(n_obs=n_obs, n_clusters=n_clusters, coefs=coefs)


# ---------------------------------------------------------------------------
# 2. Opening episode extraction and 1-second wide-open snapshot sampling
# ---------------------------------------------------------------------------


def _classify_trigger_action(
    chance_actions: Dict[str, List[dict]],
    chance_passes: List[dict],
    onset_frame: int,
    confirm_frame: int,
    cut_disp: float,
    cut_speed: float,
    cfg: OpenManConfig,
) -> str:
    """Assign each opening to its closest-in-time offensive trigger within [-2.0 s, +0.2 s]."""
    window_lo = onset_frame - cfg.cause_pre_frames
    window_hi = confirm_frame + cfg.cause_post_frames
    priority = {"pick": 0, "drive": 1, "obs": 2, "handoff": 3, "post": 4, "iso": 5}
    candidates: List[Tuple[int, int, str]] = []

    for kind in ("pick", "drive", "obs", "handoff", "post", "iso"):
        for item in chance_actions.get(kind, []):
            if kind in ("pick", "obs", "handoff"):
                event_frame = item.get("frame")
                if event_frame is None:
                    continue
                action_start = action_end = int(event_frame)
            else:
                start_val, end_val = item.get("startFrame"), item.get("endFrame")
                if start_val is None and end_val is None:
                    continue
                action_start = int(start_val) if start_val is not None else int(end_val)
                action_end = int(end_val) if end_val is not None else int(start_val)
            if action_end < window_lo or action_start > window_hi:
                continue
            if action_start <= onset_frame <= action_end:
                frame_gap = 0
            elif action_end < onset_frame:
                frame_gap = onset_frame - action_end
            else:
                frame_gap = action_start - onset_frame
            candidates.append((frame_gap, priority[kind], kind))

    if candidates:
        candidates.sort()
        return "off_ball_screen" if candidates[0][2] == "obs" else candidates[0][2]
    if (cut_disp >= cfg.cut_disp_ft) or (cut_speed >= cfg.cut_peak_spd_fps):
        return "cut"
    has_recent_pass = any(
        p.get("complete")
        and p.get("endFrame") is not None
        and (onset_frame - cfg.pass_rotation_pre_frames) <= int(p["endFrame"]) <= window_hi
        for p in chance_passes
    )
    return "pass_rotation" if has_recent_pass else "other_shell"


def _pass_already_in_flight(
    chance_passes: List[dict],
    player_id: int,
    onset_frame: int,
    confirm_frame: int,
    alias_map: Dict[int, int],
) -> bool:
    """True if a pass to `player_id` was thrown before onset and arrives after confirmation."""
    return any(
        p.get("startFrame") is not None
        and p.get("endFrame") is not None
        and int(p["startFrame"]) < onset_frame
        and confirm_frame < int(p["endFrame"])
        and canon_id(p.get("receiverId"), alias_map) == player_id
        for p in chance_passes
    )


def _ball_reaches_player(
    dist_to_ball: np.ndarray,
    chance_rows: np.ndarray,
    chance_frames: np.ndarray,
    chance_passes: List[dict],
    slot: int,
    player_id: int,
    confirm_frame: int,
    alias_map: Dict[int, int],
    cfg: OpenManConfig,
) -> int:
    """1 if a pass completes to `player_id` or the ball comes within 3.5 ft in the next 2 seconds."""
    future_rows = chance_rows[(chance_frames > confirm_frame) & (chance_frames <= confirm_frame + cfg.reach_frames)]
    ball_near = bool(len(future_rows) > 0 and np.min(dist_to_ball[future_rows, slot]) <= cfg.ball_reach_ft)
    pass_caught = any(
        p.get("complete")
        and p.get("endFrame") is not None
        and canon_id(p.get("receiverId"), alias_map) == player_id
        and confirm_frame < int(p["endFrame"]) <= confirm_frame + cfg.reach_frames
        for p in chance_passes
    )
    return int(ball_near or pass_caught)


def _player_shoots_within_window(
    chance_shots: List[dict],
    player_id: int,
    confirm_frame: int,
    alias_map: Dict[int, int],
    cfg: OpenManConfig,
) -> int:
    """1 if `player_id` attempts a shot within 3 seconds after `confirm_frame`."""
    return int(
        any(
            sh.get("startFrame") is not None
            and confirm_frame < int(sh["startFrame"]) <= confirm_frame + cfg.shot_frames
            and canon_id(sh.get("shooterId"), alias_map) == player_id
            for sh in chance_shots
        )
    )


def _is_clean_timing(shot_clock: float, first_shot_frame: Optional[int], confirm_frame: int, cfg: OpenManConfig) -> bool:
    """True when shot clock >= 2.0 s (or missing) and the offense does not shoot within 0.5 s."""
    sec_to_shot = float((first_shot_frame - confirm_frame) / FPS) if first_shot_frame is not None else float("inf")
    return (np.isnan(shot_clock) or shot_clock >= cfg.min_shot_clock) and (sec_to_shot >= cfg.min_sec_to_shot)


def _index_chance_events(
    raw_ev: Dict[str, Any],
) -> Tuple[Dict[str, List[dict]], Dict[str, List[dict]], Dict[str, Dict[str, List[dict]]]]:
    """Group Dynamic Events shots, passes, and offensive actions by `chanceId`."""
    shots_by_chance: Dict[str, List[dict]] = {}
    passes_by_chance: Dict[str, List[dict]] = {}
    actions_by_chance: Dict[str, Dict[str, List[dict]]] = {}
    for shot in raw_ev.get("shots", []):
        shots_by_chance.setdefault(str(shot["chanceId"]), []).append(shot)
    for ps in raw_ev.get("passes", []):
        passes_by_chance.setdefault(str(ps["chanceId"]), []).append(ps)
    for event_key, action_name in ACTION_EVENT_KEYS:
        for item in raw_ev.get(event_key, []):
            actions_by_chance.setdefault(str(item.get("chanceId") or ""), {}).setdefault(action_name, []).append(item)
    return shots_by_chance, passes_by_chance, actions_by_chance


def _extract_chance_openings(
    game_id: int,
    chance_idx: int,
    chance_id: str,
    chance_rows: np.ndarray,
    chance_reset: np.ndarray,
    seg_starts: np.ndarray,
    geom: Dict[str, np.ndarray],
    game: Dict[str, Any],
    attention: np.ndarray,
    chance_shots: List[dict],
    chance_passes: List[dict],
    chance_actions: Dict[str, List[dict]],
    chance_outcome: Dict[str, Any],
    alias_map: Dict[int, int],
    team_names: Dict[int, str],
    player_names: Dict[int, str],
    cfg: OpenManConfig,
) -> List[Dict[str, Any]]:
    """Extract all complete open-man episodes (A < 0.50 for >= 10 frames) inside one chance."""
    rows: List[Dict[str, Any]] = []
    frames = game["frame"]
    chance_frames = frames[chance_rows]
    first_shot_frame: Optional[int] = chance_outcome["first_shot_frame"]

    for slot in range(5):
        bridged_open = close_short_gaps(geom["open_mask"][chance_rows, slot], chance_reset, cfg.max_gap)
        for run_start, run_end in contiguous_runs(bridged_open, chance_reset, cfg.min_frames):
            confirm_pos = run_start + cfg.min_frames - 1
            onset_row = int(chance_rows[run_start])
            confirm_row = int(chance_rows[confirm_pos])
            end_row = int(chance_rows[run_end])
            onset_frame = int(frames[onset_row])
            confirm_frame = int(frames[confirm_row])
            end_frame = int(frames[end_row])
            if first_shot_frame is not None and confirm_frame >= first_shot_frame:
                continue

            shot_clock = float(game["shot_clock"][confirm_row]) if np.isfinite(game["shot_clock"][confirm_row]) else np.nan
            player_id = canon_id(int(game["Oid"][confirm_row, slot]), alias_map)
            pass_in_flight = _pass_already_in_flight(chance_passes, player_id, onset_frame, confirm_frame, alias_map)
            is_clean = int(_is_clean_timing(shot_clock, first_shot_frame, confirm_frame, cfg) and not pass_in_flight)

            reached_2s = _ball_reaches_player(
                geom["dist_to_ball"], chance_rows, chance_frames, chance_passes, slot, player_id, confirm_frame, alias_map, cfg
            )
            shot_3s = _player_shoots_within_window(chance_shots, player_id, confirm_frame, alias_map, cfg)

            cut_start_pos = max(int(seg_starts[run_start]), run_start - cfg.cut_lookback_frames)
            cut_disp = float(np.linalg.norm(game["O"][confirm_row, slot] - game["O"][int(chance_rows[cut_start_pos]), slot]))
            cut_speed = float(np.nanmax(game["Ospd"][chance_rows[cut_start_pos : confirm_pos + 1], slot]))
            cause_action = _classify_trigger_action(
                chance_actions, chance_passes, onset_frame, confirm_frame, cut_disp, cut_speed, cfg
            )

            ox, oy = float(game["O"][confirm_row, slot, 0]), float(game["O"][confirm_row, slot, 1])
            dist_hoop = float(geom["dist_to_hoop"][confirm_row, slot])
            ball_dist_hoop = float(geom["ball_dist_to_hoop"][confirm_row])
            init_rows = chance_rows[run_start : confirm_pos + 1]
            off_team_id = int(game["off_team"][confirm_row])
            def_team_id = int(game["def_team"][confirm_row])

            rows.append(
                dict(
                    game=game_id,
                    chance_idx=chance_idx,
                    chance_id=chance_id,
                    offense_team=team_names.get(off_team_id, str(off_team_id)),
                    defense_team=team_names.get(def_team_id, str(def_team_id)),
                    player_id=player_id,
                    player_name=player_names.get(player_id, str(player_id)),
                    frame_onset=onset_frame,
                    frame_confirm=confirm_frame,
                    frame_end=end_frame,
                    duration_s=float((run_end - run_start + 1) / FPS),
                    is_clean=is_clean,
                    court_zone=classify_spot(ox, oy, dist_hoop),
                    trigger_action=cause_action,
                    dist_to_rim_ft=dist_hoop,
                    dist_to_ball_ft=float(geom["dist_to_ball"][confirm_row, slot]),
                    ball_dist_to_rim_ft=ball_dist_hoop,
                    nearest_defender_ft=float(geom["closest_def_dist"][confirm_row, slot]),
                    shot_clock_s=shot_clock,
                    ball_in_paint=int(ball_dist_hoop <= cfg.paint_radius_ft),
                    attention_confirm=float(attention[confirm_row, slot]),
                    attention_init_mean=float(attention[init_rows, slot].mean()),
                    reached_2s=reached_2s,
                    shot_3s=shot_3s,
                    chance_has_shot=chance_outcome["chance_has_shot"],
                    chance_expected_pts=chance_outcome["chance_expected_pts"],
                    chance_first_shot_is_3=chance_outcome["chance_first_is_3"],
                    chance_first_shot_quality=chance_outcome["chance_first_sq"],
                )
            )
    return rows


def _sample_chance_snapshots(
    game_id: int,
    chance_idx: int,
    chance_rows: np.ndarray,
    chance_reset: np.ndarray,
    geom: Dict[str, np.ndarray],
    game: Dict[str, Any],
    attention: np.ndarray,
    chance_shots: List[dict],
    chance_passes: List[dict],
    first_shot_frame: Optional[int],
    alias_map: Dict[int, int],
    cfg: OpenManConfig,
) -> List[Dict[str, Any]]:
    """Sample 1-second snapshots of off-ball players meeting distance & duration rules regardless of attention."""
    rows: List[Dict[str, Any]] = []
    frames = game["frame"]
    chance_frames = frames[chance_rows]

    for slot in range(5):
        wide_open_k = geom["wide_open"][chance_rows, slot]
        for confirm_pos in range(cfg.min_frames - 1, len(chance_rows), cfg.grid_stride):
            onset_pos = confirm_pos - cfg.min_frames + 1
            if not (wide_open_k[confirm_pos] and wide_open_k[onset_pos : confirm_pos + 1].all()):
                continue
            if chance_reset[onset_pos + 1 : confirm_pos + 1].any():
                continue

            onset_row = int(chance_rows[onset_pos])
            confirm_row = int(chance_rows[confirm_pos])
            onset_frame = int(frames[onset_row])
            confirm_frame = int(frames[confirm_row])
            if first_shot_frame is not None and confirm_frame >= first_shot_frame:
                continue

            shot_clock = float(game["shot_clock"][confirm_row]) if np.isfinite(game["shot_clock"][confirm_row]) else np.nan
            if not _is_clean_timing(shot_clock, first_shot_frame, confirm_frame, cfg):
                continue
            player_id = canon_id(int(game["Oid"][confirm_row, slot]), alias_map)
            if _pass_already_in_flight(chance_passes, player_id, onset_frame, confirm_frame, alias_map):
                continue

            init_rows = chance_rows[onset_pos : confirm_pos + 1]
            rows.append(
                dict(
                    game=game_id,
                    chance_idx=chance_idx,
                    frame_eval=confirm_frame,
                    slot_k=slot,
                    r_hoop=float(geom["dist_to_hoop"][confirm_row, slot]),
                    d_ball=float(geom["dist_to_ball"][confirm_row, slot]),
                    ball_r_hoop=float(geom["ball_dist_to_hoop"][confirm_row]),
                    closest_d=float(geom["closest_def_dist"][confirm_row, slot]),
                    second_d=float(geom["second_def_dist"][confirm_row, slot]),
                    attn_init=float(attention[init_rows, slot].mean()),
                    reached_2s=_ball_reaches_player(
                        geom["dist_to_ball"], chance_rows, chance_frames, chance_passes, slot, player_id, confirm_frame, alias_map, cfg
                    ),
                    shot_3s=_player_shoots_within_window(chance_shots, player_id, confirm_frame, alias_map, cfg),
                )
            )
    return rows


def extract_openings_and_snapshots(
    games: Sequence[Dict[str, Any]],
    attn_by_game: Dict[int, np.ndarray],
    raw_events: Dict[int, Dict[str, Any]],
    ft_pct: float,
    alias_map: Dict[int, int],
    team_names: Dict[int, str],
    player_names: Dict[int, str],
    cfg: OpenManConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract all open-man episodes and the 1-second wide-open snapshot table across all games."""
    ep_rows: List[Dict[str, Any]] = []
    snap_rows: List[Dict[str, Any]] = []
    default_outcome = dict(
        chance_has_shot=0,
        chance_expected_pts=np.nan,
        chance_first_is_3=np.nan,
        chance_first_sq=np.nan,
        first_shot_frame=None,
    )

    for game in games:
        game_id = int(game["game"])
        events = raw_events[game_id]
        attention = np.asarray(attn_by_game[game_id], dtype=np.float64)
        chance_arr = game["chance"]
        chance_ids = [str(x) for x in game["chance_ids"]]
        O, D, B = game["O"].astype(np.float64), game["D"].astype(np.float64), game["B"].astype(np.float64)

        reset = sequence_resets(game["frame"], chance_arr)
        dist_to_hoop = np.linalg.norm(O - HOOP[None, None, :], axis=-1)
        dist_to_ball = np.linalg.norm(O - B[:, None, :], axis=-1)
        sorted_def_dists = np.sort(np.linalg.norm(D[:, :, None, :] - O[:, None, :, :], axis=-1), axis=1)
        wide_open = (
            (dist_to_hoop <= cfg.score_radius_ft)
            & (dist_to_ball >= cfg.offball_min_ft)
            & (sorted_def_dists[:, 0, :] >= cfg.wide_open_ft)
        )
        geom = dict(
            dist_to_hoop=dist_to_hoop,
            dist_to_ball=dist_to_ball,
            ball_dist_to_hoop=np.linalg.norm(B - HOOP[None, :], axis=-1),
            closest_def_dist=sorted_def_dists[:, 0, :],
            second_def_dist=sorted_def_dists[:, 1, :],
            wide_open=wide_open,
            open_mask=wide_open & (attention < cfg.tau_a),
        )

        outcomes_by_chance = chance_expected_points(events, ft_pct)
        shots_by_chance, passes_by_chance, actions_by_chance = _index_chance_events(events)

        for chance_idx in np.unique(chance_arr):
            chance_rows = np.where(chance_arr == chance_idx)[0]
            if len(chance_rows) < cfg.min_frames:
                continue
            chance_id = chance_ids[int(chance_idx)]
            chance_shots = shots_by_chance.get(chance_id, [])
            chance_passes = passes_by_chance.get(chance_id, [])
            chance_actions = actions_by_chance.get(chance_id, {})
            chance_outcome = outcomes_by_chance.get(chance_id, default_outcome)

            chance_reset = reset[chance_rows]
            seg_starts = np.maximum.accumulate(np.where(chance_reset, np.arange(len(chance_rows)), 0))
            seg_starts[0] = 0

            ep_rows.extend(
                _extract_chance_openings(
                    game_id, int(chance_idx), chance_id, chance_rows, chance_reset, seg_starts,
                    geom, game, attention, chance_shots, chance_passes, chance_actions,
                    chance_outcome, alias_map, team_names, player_names, cfg,
                )
            )
            snap_rows.extend(
                _sample_chance_snapshots(
                    game_id, int(chance_idx), chance_rows, chance_reset, geom, game, attention,
                    chance_shots, chance_passes, chance_outcome["first_shot_frame"], alias_map, cfg,
                )
            )

    return pd.DataFrame(ep_rows), pd.DataFrame(snap_rows)


# ---------------------------------------------------------------------------
# 3. Statistical audits: Value Beyond Distance, Offensive Payoff, and Triggers
# ---------------------------------------------------------------------------


def audit_value_beyond_distance(snapshots: pd.DataFrame, cfg: OpenManConfig) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compare open (`mean A < 0.50`) vs. other wide-open off-ball snapshots with CR1 OLS."""
    work = snapshots.copy()
    is_open = work["attn_init"] < cfg.tau_a
    work["is_open"] = is_open.astype(float)
    open_snaps, other_snaps = work[is_open], work[~is_open]

    rows = []
    summary_outcomes: Dict[str, Any] = {}
    for outcome in ("reached_2s", "shot_3s"):
        cr = cluster_robust_ols(work, outcome, ["is_open"] + list(SNAPSHOT_CTRL_COLS), ["game", "chance_idx"])[
            "coefs"
        ]["is_open"]
        open_pct = 100.0 * float(open_snaps[outcome].mean())
        other_pct = 100.0 * float(other_snaps[outcome].mean())
        row = dict(
            outcome=outcome,
            n_open=len(open_snaps),
            n_other=len(other_snaps),
            open_pct=open_pct,
            other_pct=other_pct,
            raw_diff_pp=open_pct - other_pct,
            adj_diff_pp=100.0 * cr["coef"],
            se_pp=100.0 * cr["se"],
            p_val=cr["p_val"],
            ci95_lo_pp=100.0 * cr["ci95_lo"],
            ci95_hi_pp=100.0 * cr["ci95_hi"],
        )
        rows.append(row)
        summary_outcomes[outcome] = {
            "n_open": row["n_open"],
            "n_other": row["n_other"],
            "open_pct": round(row["open_pct"], 3),
            "other_pct": round(row["other_pct"], 3),
            "raw_diff_pp": round(row["raw_diff_pp"], 3),
            "adj_diff_pp": round(row["adj_diff_pp"], 3),
            "se_pp": round(row["se_pp"], 3),
            "p_val": float(f"{row['p_val']:.2e}"),
            "ci95_lo_pp": round(row["ci95_lo_pp"], 3),
            "ci95_hi_pp": round(row["ci95_hi_pp"], 3),
        }

    meta = dict(
        n_snapshots=len(work),
        n_open=len(open_snaps),
        open_share_pct=round(100.0 * float(is_open.mean()), 2),
        outcomes=summary_outcomes,
    )
    return pd.DataFrame(rows), meta


def audit_offensive_payoff(clean_ep: pd.DataFrame) -> Dict[str, Any]:
    """Compare chance expected points and 2PT/3PT shot quality when an open man is reached."""
    chances = (
        clean_ep.groupby(["game", "chance_idx"])
        .agg(
            reached=("reached_2s", "max"),
            chance_expected_pts=("chance_expected_pts", "first"),
            chance_has_shot=("chance_has_shot", "first"),
            chance_first_shot_is_3=("chance_first_shot_is_3", "first"),
            chance_first_shot_quality=("chance_first_shot_quality", "first"),
        )
        .reset_index()
    )
    reached_ch = chances[chances["reached"] == 1]
    other_ch = chances[chances["reached"] == 0]
    reached_shots = reached_ch[reached_ch["chance_has_shot"] == 1]
    other_shots = other_ch[other_ch["chance_has_shot"] == 1]

    r_2pt = reached_shots.loc[reached_shots["chance_first_shot_is_3"] == 0, "chance_first_shot_quality"]
    o_2pt = other_shots.loc[other_shots["chance_first_shot_is_3"] == 0, "chance_first_shot_quality"]
    r_3pt = reached_shots.loc[reached_shots["chance_first_shot_is_3"] == 1, "chance_first_shot_quality"]
    o_3pt = other_shots.loc[other_shots["chance_first_shot_is_3"] == 1, "chance_first_shot_quality"]

    shot_quality_df = pd.DataFrame(
        [
            dict(
                shot_type="2PT",
                n_reached=len(r_2pt),
                n_other=len(o_2pt),
                reached_expected_fg_pct=100.0 * float(r_2pt.mean()),
                other_expected_fg_pct=100.0 * float(o_2pt.mean()),
                diff_pp=100.0 * float(r_2pt.mean() - o_2pt.mean()),
            ),
            dict(
                shot_type="3PT",
                n_reached=len(r_3pt),
                n_other=len(o_3pt),
                reached_expected_fg_pct=100.0 * float(r_3pt.mean()),
                other_expected_fg_pct=100.0 * float(o_3pt.mean()),
                diff_pp=100.0 * float(r_3pt.mean() - o_3pt.mean()),
            ),
        ]
    )
    shot_quality = dict(
        two_pt_reached_pct=round(float(shot_quality_df.loc[0, "reached_expected_fg_pct"]), 2),
        two_pt_other_pct=round(float(shot_quality_df.loc[0, "other_expected_fg_pct"]), 2),
        three_pt_reached_pct=round(float(shot_quality_df.loc[1, "reached_expected_fg_pct"]), 2),
        three_pt_other_pct=round(float(shot_quality_df.loc[1, "other_expected_fg_pct"]), 2),
    )

    # Episode-level CR1 OLS controlling for court spot, action, spacing, shot clock, and game FE.
    work = clean_ep.copy().reset_index(drop=True)
    spot_dummies = pd.get_dummies(work["court_zone"], prefix="sp", drop_first=True, dtype=float)
    action_dummies = pd.get_dummies(work["trigger_action"], prefix="ca", drop_first=True, dtype=float)
    work = pd.concat([work, spot_dummies, action_dummies], axis=1)
    controls = (
        list(spot_dummies.columns)
        + list(action_dummies.columns)
        + [
            "nearest_defender_ft",
            "dist_to_ball_ft",
            "ball_dist_to_rim_ft",
            "dist_to_rim_ft",
            "shot_clock_s",
            "ball_in_paint",
        ]
    )
    cr1 = cluster_robust_ols(
        work[work["chance_expected_pts"].notna()],
        "chance_expected_pts",
        ["reached_2s"] + controls,
        ["game", "chance_idx"],
    )["coefs"]["reached_2s"]

    mean_reached = float(reached_ch["chance_expected_pts"].mean())
    mean_other = float(other_ch["chance_expected_pts"].mean())
    table = pd.DataFrame(
        [
            dict(
                metric="chance_expected_pts",
                n_reached=int(reached_ch["chance_expected_pts"].notna().sum()),
                n_other=int(other_ch["chance_expected_pts"].notna().sum()),
                mean_reached=mean_reached,
                mean_other=mean_other,
                raw_diff=mean_reached - mean_other,
                adj_diff=cr1["coef"],
                se=cr1["se"],
                p_val=cr1["p_val"],
                ci95_lo=cr1["ci95_lo"],
                ci95_hi=cr1["ci95_hi"],
            )
        ]
    )
    return dict(
        n_chances_total=len(chances),
        n_chances_epts=int(chances["chance_expected_pts"].notna().sum()),
        epts_reached=mean_reached,
        epts_other=mean_other,
        shot_quality=shot_quality,
        shot_quality_table=shot_quality_df,
        table=table,
        cr1=cr1,
    )


def build_cause_and_pnr_ledgers(
    games: Sequence[Dict[str, Any]],
    clean_ep: pd.DataFrame,
    raw_events: Dict[int, Dict[str, Any]],
    cfg: OpenManConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize openings by triggering action and ball-screen rate by screener coverage."""
    total_openings = max(len(clean_ep), 1)
    causes = ["pick", "drive", "off_ball_screen", "handoff", "post", "iso", "cut", "pass_rotation", "other_shell"]
    cause_rows = [
        dict(
            trigger_action=cause,
            n_openings=len(sub),
            share_pct=100.0 * len(sub) / total_openings,
        )
        for cause in causes
        for sub in [clean_ep[clean_ep["trigger_action"] == cause]]
        if len(sub)
    ]
    cause_rows.sort(key=lambda r: -r["n_openings"])
    cause_rows.append(dict(trigger_action="ALL", n_openings=len(clean_ep), share_pct=100.0))
    cause_df = pd.DataFrame(cause_rows)

    onsets_by_chance: Dict[Tuple[int, int], List[int]] = {}
    for row in clean_ep.itertuples(index=False):
        onsets_by_chance.setdefault((int(row.game), int(row.chance_idx)), []).append(int(row.frame_onset))

    pick_rows = []
    for game in games:
        game_id = int(game["game"])
        chance_id_to_idx = {str(cid): idx for idx, cid in enumerate(game["chance_ids"])}
        frames, chance_arr = game["frame"], game["chance"]
        for pick in raw_events[game_id].get("picks", []):
            chance_idx = chance_id_to_idx.get(str(pick.get("chanceId") or ""))
            pick_frame = pick.get("frame")
            if chance_idx is None or pick_frame is None:
                continue
            chance_rows = np.where(chance_arr == chance_idx)[0]
            if len(chance_rows) == 0 or int(np.min(np.abs(frames[chance_rows] - int(pick_frame)))) > cfg.pick_match_tol_frames:
                continue
            pick_frame_int = int(pick_frame)
            has_opening = any(
                (pick_frame_int - cfg.pick_pre_frames) <= onset <= (pick_frame_int + cfg.pick_post_frames)
                for onset in onsets_by_chance.get((game_id, chance_idx), ())
            )
            pick_rows.append(
                dict(
                    coverage=str(pick.get("scrDefType") or "none"),
                    has_opening=int(has_opening),
                )
            )
    picks_df = pd.DataFrame(pick_rows)
    pnr_df = (
        pd.DataFrame(
            [
                dict(
                    coverage=cov,
                    n_screens=len(grp),
                    opening_pct=100.0 * float(grp["has_opening"].mean()),
                )
                for cov, grp in picks_df.groupby("coverage")
                if len(grp) >= cfg.min_picks_per_coverage
            ]
        )
        .sort_values("opening_pct", ascending=False)
        .reset_index(drop=True)
    )
    return cause_df, pnr_df


def load_inputs() -> Tuple[List[Dict[str, Any]], Dict[int, np.ndarray], Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """Load prepared game arrays, Step 04 attention scores, Dynamic Events, and roster metadata."""
    roster = json.loads((DATA_DIR / "roster_metadata.json").read_text(encoding="utf-8"))
    games: List[Dict[str, Any]] = []
    attn_by_game: Dict[int, np.ndarray] = {}
    raw_events: Dict[int, Dict[str, Any]] = {}

    for game_id in DEFAULT_GAMES:
        with np.load(DATA_DIR / f"{game_id}_halfcourt.npz", allow_pickle=False) as z:
            game = {k: z[k] for k in GAME_KEYS}
            game["game"] = int(z["game"])
        games.append(game)
        with np.load(ATTN_DIR / f"spot_attention_{game_id}.npz", allow_pickle=False) as a:
            attn_by_game[game_id] = a["A"].astype(np.float64)
        raw_events[game_id] = json.loads(
            (MATCHES_DIR / str(game_id) / f"{game_id}_dynamic_events.json").read_text(encoding="utf-8")
        )
    return games, attn_by_game, raw_events, roster


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = OpenManConfig()

    games, attn_by_game, raw_events, roster = load_inputs()
    alias_map = {int(k): int(v) for k, v in roster["aliases"].items()}
    team_names = {int(k): str(v) for k, v in roster["teams"].items()}
    player_names = {int(k): str(v) for k, v in roster["players"].items()}

    ft_pct, ft_made, ft_tot = empirical_ft_pct(raw_events)
    ep_all, snapshots = extract_openings_and_snapshots(
        games, attn_by_game, raw_events, ft_pct, alias_map, team_names, player_names, cfg
    )
    ep_clean = ep_all[ep_all["is_clean"] == 1].reset_index(drop=True)

    # Run all statistical audits on full-precision in-memory frames before formatting outputs.
    vbd_df, vbd_meta = audit_value_beyond_distance(snapshots, cfg)
    payoff = audit_offensive_payoff(ep_clean)
    cause_df, pnr_df = build_cause_and_pnr_ledgers(games, ep_clean, raw_events, cfg)

    ep_out = ep_all.copy()
    for col in ("duration_s", "dist_to_rim_ft", "dist_to_ball_ft", "ball_dist_to_rim_ft", "nearest_defender_ft", "shot_clock_s"):
        ep_out[col] = ep_out[col].round(2)
    for col in ("attention_confirm", "attention_init_mean", "chance_expected_pts", "chance_first_shot_quality"):
        ep_out[col] = ep_out[col].round(4)
    ep_out.to_csv(OUT_DIR / "open_man_episodes.csv", index=False)

    vbd_out = vbd_df.copy()
    for col in ("open_pct", "other_pct", "raw_diff_pp", "adj_diff_pp", "se_pp", "ci95_lo_pp", "ci95_hi_pp"):
        vbd_out[col] = vbd_out[col].round(3)
    vbd_out["p_val"] = vbd_out["p_val"].map(lambda x: f"{x:.2e}")
    vbd_out.to_csv(OUT_DIR / "value_beyond_distance.csv", index=False)

    payoff_out = payoff["table"].copy()
    for col in ("mean_reached", "mean_other", "raw_diff", "adj_diff", "se", "ci95_lo", "ci95_hi"):
        payoff_out[col] = payoff_out[col].round(4)
    payoff_out["p_val"] = payoff_out["p_val"].map(lambda x: f"{x:.2e}")
    payoff_out.to_csv(OUT_DIR / "open_man_payoff.csv", index=False)

    sq_out = payoff["shot_quality_table"].copy()
    for col in ("reached_expected_fg_pct", "other_expected_fg_pct", "diff_pp"):
        sq_out[col] = sq_out[col].round(2)
    sq_out.to_csv(OUT_DIR / "open_man_shot_quality.csv", index=False)

    cause_out = cause_df.copy()
    cause_out["share_pct"] = cause_out["share_pct"].round(2)
    cause_out.to_csv(OUT_DIR / "open_man_cause_ledger.csv", index=False)

    pnr_out = pnr_df.copy()
    pnr_out["opening_pct"] = pnr_out["opening_pct"].round(2)
    pnr_out.to_csv(OUT_DIR / "open_man_pnr_ledger.csv", index=False)

    ep_cr = payoff["cr1"]
    summary = dict(
        attention_threshold=cfg.tau_a,
        empirical_ft_pct=round(100.0 * ft_pct, 2),
        ft_made=ft_made,
        ft_total=ft_tot,
        value_beyond_distance=vbd_meta,
        openings=dict(
            n_raw=len(ep_all),
            n_clean=len(ep_clean),
            n_chances=payoff["n_chances_total"],
            n_chances_expected_pts=payoff["n_chances_epts"],
            reached_2s_pct=round(100.0 * float(ep_clean["reached_2s"].mean()), 2),
            shot_3s_pct=round(100.0 * float(ep_clean["shot_3s"].mean()), 2),
            expected_pts_reached=round(payoff["epts_reached"], 4),
            expected_pts_other=round(payoff["epts_other"], 4),
            shot_quality=payoff["shot_quality"],
            payoff_cr1=dict(
                adj_diff=round(ep_cr["coef"], 4),
                se=round(ep_cr["se"], 4),
                p_val=float(f"{ep_cr['p_val']:.2e}"),
                ci95_lo=round(ep_cr["ci95_lo"], 4),
                ci95_hi=round(ep_cr["ci95_hi"], 4),
            ),
        ),
        triggers=dict(
            cause_share_pct={
                r["trigger_action"]: round(float(r["share_pct"]), 2)
                for r in cause_df[cause_df["trigger_action"] != "ALL"].to_dict(orient="records")
            },
            pnr_opening_pct={
                r["coverage"]: round(float(r["opening_pct"]), 2) for r in pnr_df.to_dict(orient="records")
            },
        ),
    )
    (OUT_DIR / "open_man_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Terminal verification report matching Section 3 of the writeup (formatted from unrounded values).
    vbd_raw = vbd_df.set_index("outcome")
    reach_row = vbd_raw.loc["reached_2s"]
    shot_row = vbd_raw.loc["shot_3s"]
    sq_raw = payoff["shot_quality_table"].set_index("shot_type")
    sq_2 = sq_raw.loc["2PT"]
    sq_3 = sq_raw.loc["3PT"]

    print(f"Step 05 — Open-Man Analysis ({time.perf_counter() - t0:.1f}s)")
    print(f"  Empirical FT%: {ft_made}/{ft_tot} ({100 * ft_pct:.1f}%)\n")

    print("--- Value Beyond Distance (1-second wide-open snapshots) ---")
    print(
        f"  Snapshots: {vbd_meta['n_snapshots']:,d} total | "
        f"{vbd_meta['n_open']:,d} ({100.0 * vbd_meta['n_open'] / vbd_meta['n_snapshots']:.1f}%) open (mean A < {cfg.tau_a:.2f})"
    )
    print(
        f"  Ball within 2s: {reach_row['open_pct']:.1f}% vs. {reach_row['other_pct']:.1f}% | "
        f"adjusted +{reach_row['adj_diff_pp']:.1f} pp (95% CI {reach_row['ci95_lo_pp']:.1f}-{reach_row['ci95_hi_pp']:.1f})"
    )
    print(
        f"  Shot within 3s: {shot_row['open_pct']:.1f}% vs. {shot_row['other_pct']:.1f}% | "
        f"adjusted +{shot_row['adj_diff_pp']:.1f} pp (95% CI {shot_row['ci95_lo_pp']:.1f}-{shot_row['ci95_hi_pp']:.1f})\n"
    )

    print("--- Offensive Payoff ---")
    print(
        f"  Openings: {len(ep_clean):,d} across {payoff['n_chances_total']:,d} chances "
        f"({payoff['n_chances_epts']:,d} with expected points)"
    )
    print(
        f"  Expected points: {payoff['epts_reached']:.2f} vs. {payoff['epts_other']:.2f} | "
        f"adjusted +{ep_cr['coef']:.2f} (95% CI {ep_cr['ci95_lo']:.2f}-{ep_cr['ci95_hi']:.2f})"
    )
    print(
        f"  Shot quality: 2PT {sq_2['reached_expected_fg_pct']:.1f}% vs. {sq_2['other_expected_fg_pct']:.1f}% | "
        f"3PT {sq_3['reached_expected_fg_pct']:.1f}% vs. {sq_3['other_expected_fg_pct']:.1f}%\n"
    )

    print("--- How Openings Happen ---")
    print(cause_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print()
    print(pnr_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))


if __name__ == "__main__":
    main()

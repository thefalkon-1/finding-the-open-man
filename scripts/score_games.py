#!/usr/bin/env python3
"""Score any SkillCorner basketball game for defensive attention and openings.

Applies the 6-state shell model fit on all 10 games by Step 03
(`outputs/03_shell_spots/shell6_full_params.npz`) to arbitrary SkillCorner games
without refitting or matchup labels. Each game requires `<game_id>_game_data.json`,
`<game_id>_dynamic_events.json`, and `<game_id>_tracking_data.jsonl[.gz]` under
`--matches-dir` (or `--tracking-dir`).

Usage (once `outputs/03_shell_spots/shell6_full_params.npz` exists):
  python scripts/score_games.py --games 188630
  python scripts/score_games.py --games 111111 222222 --matches-dir /path/to/data/matches

Outputs written to `outputs/scored_games/` (override with `--out-dir`):
  - `openings.csv`: one row per opening (`A < 0.50` for >= 10 frames bridging
    <= 5-frame gaps, within 27.5 ft of the rim and >= 6 ft from ball and defense)
  - `attention_<game_id>.parquet`: per-player, per-frame attention score and flag

Note: Step 05's empirical analysis exclusions (shot clock < 2 s, imminent shot,
pass already in flight) are not applied here; `shot_clock_start` is included in
`openings.csv` so downstream users can filter as needed.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DEFAULT_PARAMS = ROOT / "outputs" / "03_shell_spots" / "shell6_full_params.npz"
DEFAULT_OUT_DIR = ROOT / "outputs" / "scored_games"
FPS = 25.0

OPENING_COLS = (
    "game",
    "chance_id",
    "player_id",
    "player_name",
    "offense_team",
    "defense_team",
    "start_frame",
    "end_frame",
    "duration_s",
    "attention_mean",
    "attention_min",
    "shot_clock_start",
)


def _load_step(filename: str) -> ModuleType:
    """Import a numbered pipeline script by file name."""
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


prep = _load_step("01_prepare_data.py")
spots = _load_step("03_fit_shell_spots.py")
attention = _load_step("04_spot_attention.py")
openman = _load_step("05_open_man_analysis.py")


def find_openings(game: Dict[str, Any], attn: np.ndarray, cfg: Any) -> List[Dict[str, Any]]:
    """Extract openings using Step 05's openness definition (before analysis exclusions)."""
    reset = openman.sequence_resets(game["frame"], game["chance"])
    open_mask = attention.wide_open_offball_mask(game) & (attn < cfg.tau_a)
    rows: List[Dict[str, Any]] = []
    for chance_idx in np.unique(game["chance"]):
        chance_rows = np.where(game["chance"] == chance_idx)[0]
        if len(chance_rows) < cfg.min_frames:
            continue
        chance_reset = reset[chance_rows]
        for slot in range(5):
            bridged_mask = openman.close_short_gaps(open_mask[chance_rows, slot], chance_reset, cfg.max_gap)
            for run_start, run_end in openman.contiguous_runs(bridged_mask, chance_reset, cfg.min_frames):
                start_idx, end_idx = int(chance_rows[run_start]), int(chance_rows[run_end])
                rows.append(
                    dict(
                        chance_idx=int(chance_idx),
                        slot=slot,
                        start_idx=start_idx,
                        end_idx=end_idx,
                        attn_mean=float(attn[start_idx : end_idx + 1, slot].mean()),
                        attn_min=float(attn[start_idx : end_idx + 1, slot].min()),
                    )
                )
    return rows


def canonicalize_ids(raw_ids: np.ndarray, alias_map: Dict[int, int]) -> np.ndarray:
    """Map raw SkillCorner player IDs to canonical IDs (safe on empty arrays)."""
    out = raw_ids.astype(np.int64, copy=True)
    for raw_id, canon in alias_map.items():
        if raw_id != canon:
            out[raw_ids == raw_id] = canon
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Score SkillCorner basketball games for defensive attention and openings.")
    ap.add_argument("--games", type=int, nargs="+", required=True, help="SkillCorner game IDs to score.")
    ap.add_argument(
        "--matches-dir",
        type=Path,
        default=None,
        help="Folder with `<game_id>/` subfolders (default: ../opendata-basketball-main/data/matches).",
    )
    ap.add_argument(
        "--tracking-dir",
        type=Path,
        default=None,
        help="Optional separate folder for tracking files (default: check --matches-dir, then ../tracking).",
    )
    ap.add_argument("--aliases-csv", type=Path, default=None, help="Path to SkillCorner `player_id_aliases.csv`.")
    ap.add_argument(
        "--params",
        type=Path,
        default=DEFAULT_PARAMS,
        help="Fitted 6-state model parameters (default: Step 03's full 10-game fit).",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"Output directory (default: {DEFAULT_OUT_DIR}).")
    return ap.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    if not args.params.exists():
        sys.exit(f"Missing {args.params}. Run `python scripts/03_fit_shell_spots.py` first.")
    with np.load(args.params, allow_pickle=False) as params:
        beta = params["beta"].astype(np.float64)
        sigma_rad = float(params["sigma_rad"])
        sigma_tan = float(params["sigma_tan"])

    paths = prep.DataPaths.resolve(
        tracking_dir=args.tracking_dir,
        matches_dir=args.matches_dir,
        aliases_csv=args.aliases_csv,
        out_dir=args.out_dir,
    )
    for game_id in args.games:
        for fname in (f"{game_id}_game_data.json", f"{game_id}_dynamic_events.json"):
            target = paths.matches_dir / str(game_id) / fname
            if not target.exists():
                sys.exit(f"Missing {target}. Check the game ID or --matches-dir.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    roster = prep.build_roster_metadata(args.games, paths)
    alias_map = {int(k): int(v) for k, v in roster["aliases"].items()}
    names = {int(k): str(v) for k, v in roster["players"].items()}
    teams = {int(k): str(v) for k, v in roster["teams"].items()}
    cfg = openman.OpenManConfig()

    opening_rows: List[Dict[str, Any]] = []
    for game_id in args.games:
        t0 = time.perf_counter()
        game, _ = prep.process_game(int(game_id), paths)
        game["game"] = int(game["game"])
        expected_spots = spots.predict_spots(game, beta)
        attn, _ = attention.compute_spot_attention(game, expected_spots, sigma_rad, sigma_tan)
        # Match Step 04's float32 precision so threshold comparisons stay identical to Step 05.
        attn = attn.astype(np.float32).astype(np.float64)

        n_frames = len(game["frame"])
        chance_ids = [str(c) for c in game["chance_ids"]]
        player_ids = canonicalize_ids(game["Oid"], alias_map)
        flagged = attention.wide_open_offball_mask(game) & (attn < cfg.tau_a)

        pd.DataFrame(
            dict(
                game=int(game_id),
                frame=np.repeat(game["frame"], 5),
                chance_id=np.repeat(np.array(chance_ids, dtype=str)[game["chance"]], 5),
                player_id=player_ids.ravel(),
                attention=attn.ravel().astype(np.float32),
                below_threshold_and_spaced=flagged.ravel(),
            )
        ).to_parquet(args.out_dir / f"attention_{game_id}.parquet", index=False)

        found = find_openings(game, attn, cfg)
        for opening in found:
            start_idx, end_idx = opening["start_idx"], opening["end_idx"]
            player_id = int(player_ids[start_idx, opening["slot"]])
            opening_rows.append(
                dict(
                    game=int(game_id),
                    chance_id=chance_ids[opening["chance_idx"]],
                    player_id=player_id,
                    player_name=names.get(player_id, ""),
                    offense_team=teams.get(int(game["off_team"][start_idx]), ""),
                    defense_team=teams.get(int(game["def_team"][start_idx]), ""),
                    start_frame=int(game["frame"][start_idx]),
                    end_frame=int(game["frame"][end_idx]),
                    duration_s=round((end_idx - start_idx + 1) / FPS, 2),
                    attention_mean=round(opening["attn_mean"], 3),
                    attention_min=round(opening["attn_min"], 3),
                    shot_clock_start=float(game["shot_clock"][start_idx]),
                )
            )
        print(
            f"  Game {game_id}: {n_frames:,} half-court frames, {len(np.unique(game['chance']))} chances, "
            f"{len(found)} openings [{time.perf_counter() - t0:.1f}s]",
            flush=True,
        )

    out_csv = args.out_dir / "openings.csv"
    pd.DataFrame(opening_rows, columns=list(OPENING_COLS)).to_csv(out_csv, index=False)
    print(f"Saved {len(opening_rows)} openings -> {out_csv} ({time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()

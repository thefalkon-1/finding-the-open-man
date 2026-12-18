#!/usr/bin/env python3
"""Prepare clean 5v5 half-court tracking arrays from raw SkillCorner ACB games.

For each game, filters Dynamic Events chances to usable non-transition half-court
windows ending before the first shot, turnover, or foul, then streams the 25 Hz
tracking JSONL and keeps live-clock frames with complete 5v5 rosters inside the
attacking half-court. Right-hoop possessions are rotated 180 degrees so every
frame attacks the left hoop at (-40.75, 0.0) ft while preserving sideline handedness.

Outputs written to `data_processed/`:
  - `<game_id>_halfcourt.npz`: per-frame tracking and chance arrays
  - `roster_metadata.json`: canonical player ID aliases, team names, and player names
  - `halfcourt_funnel.csv`: per-game chance and frame filtering counts
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

import numpy as np

FPS = 25.0
DEFAULT_GAMES: Tuple[int, ...] = (
    114086,
    114099,
    114169,
    114234,
    114243,
    178442,
    179612,
    184439,
    188630,
    191313,
)

# Unresolved Git LFS pointer stubs are ~130 bytes; real tracking files are tens of MB.
MIN_VALID_TRACKING_BYTES = 1024
FRAME_IDX_PREFIX = b'{"frameIdx":'

SUBMISSION_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = SUBMISSION_ROOT / "data_processed"


@dataclass(frozen=True)
class DataPaths:
    tracking_dir: Path
    matches_dir: Path
    aliases_csv: Optional[Path]
    out_dir: Path
    prefer_tracking_dir: bool = False

    @classmethod
    def resolve(
        cls,
        *,
        tracking_dir: Optional[Path] = None,
        matches_dir: Optional[Path] = None,
        aliases_csv: Optional[Path] = None,
        out_dir: Optional[Path] = None,
    ) -> "DataPaths":
        """Resolve raw data and output paths from CLI args, env vars, or repo defaults."""
        parent = SUBMISSION_ROOT.parent
        explicit_tracking = tracking_dir or os.environ.get("SKILLCORNER_TRACKING_DIR")

        matches_path = Path(
            matches_dir
            or os.environ.get("SKILLCORNER_MATCHES_DIR")
            or (parent / "opendata-basketball-main" / "data" / "matches")
        )
        tracking_path = Path(explicit_tracking or (parent / "tracking"))
        aliases_path = Path(
            aliases_csv
            or os.environ.get("SKILLCORNER_ALIASES_CSV")
            or (matches_path.parent / "player_id_aliases.csv")
        )
        return cls(
            tracking_dir=tracking_path,
            matches_dir=matches_path,
            aliases_csv=aliases_path if aliases_path.exists() else None,
            out_dir=Path(out_dir or DEFAULT_OUT_DIR),
            prefer_tracking_dir=bool(explicit_tracking),
        )


def resolve_tracking_path(game_id: int, paths: DataPaths) -> Path:
    """Find a real (non-LFS-pointer) `.jsonl` or `.jsonl.gz` tracking file for `game_id`."""
    search_roots = (
        (paths.tracking_dir, paths.matches_dir)
        if paths.prefer_tracking_dir
        else (paths.matches_dir, paths.tracking_dir)
    )
    candidates = [
        base / str(game_id) / f"{game_id}_tracking_data.{ext}"
        for base in search_roots
        for ext in ("jsonl", "jsonl.gz")
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.stat().st_size > MIN_VALID_TRACKING_BYTES:
            return candidate
    checked = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"No valid tracking file (> {MIN_VALID_TRACKING_BYTES} B) found for game {game_id}.\n"
        f"If using SkillCorner/opendata-basketball, ensure Git LFS files are pulled (`git lfs pull`).\n"
        f"Checked:\n  - {checked}"
    )


def _open_binary_stream(path: Path) -> BinaryIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rb")  # type: ignore[return-value]
    return path.open("rb")


def _optional_float(val: Any) -> float:
    return float(val) if val is not None else math.nan


def _peek_frame_idx(line: bytes) -> Optional[int]:
    """Read leading `frameIdx` from raw bytes to skip out-of-window lines before JSON parsing."""
    if not line.startswith(FRAME_IDX_PREFIX):
        return None
    comma = line.find(b",", len(FRAME_IDX_PREFIX))
    if comma == -1:
        return None
    try:
        return int(line[len(FRAME_IDX_PREFIX) : comma])
    except ValueError:
        return None


def _extract_team_xy(
    players: Sequence[Dict[str, Any]],
    flip_sign: float,
) -> Optional[Tuple[List[Tuple[float, float]], float]]:
    """Extract and rotate (x, y) coordinates for 5 players, returning None if any are missing."""
    coords: List[Tuple[float, float]] = []
    max_x = -math.inf
    for player in players:
        xyz = player.get("xyz")
        if not xyz or len(xyz) < 2:
            return None
        px = float(xyz[0]) * flip_sign
        py = float(xyz[1]) * flip_sign
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        if px > max_x:
            max_x = px
        coords.append((px, py))
    return coords, max_x


def load_alias_map(aliases_csv: Optional[Path]) -> Dict[int, int]:
    """Load SkillCorner's `player_id -> canonical_player_id` alias table."""
    if aliases_csv is None or not aliases_csv.exists():
        return {}
    with aliases_csv.open(newline="", encoding="utf-8") as fh:
        return {int(row["player_id"]): int(row["canonical_player_id"]) for row in csv.DictReader(fh)}


def build_roster_metadata(game_ids: Sequence[int], paths: DataPaths) -> Dict[str, Any]:
    """Build unified alias, team-name, and canonical player-name lookups across `game_ids`."""
    alias_map = load_alias_map(paths.aliases_csv)
    teams: Dict[str, str] = {}
    players: Dict[str, str] = {}

    for game_id in game_ids:
        game_data_path = paths.matches_dir / str(game_id) / f"{game_id}_game_data.json"
        game_data = json.loads(game_data_path.read_text(encoding="utf-8"))
        for side in ("homeTeam", "awayTeam"):
            team = game_data[side]
            team_id = int(team["teamId"])
            teams[str(team_id)] = str(team.get("teamName") or team.get("name") or team_id)
            for player in team["players"]:
                raw_player_id = int(player["playerId"])
                canonical_id = alias_map.get(raw_player_id, raw_player_id)
                first = str(player.get("firstName") or "").strip()
                last = str(player.get("lastName") or "").strip()
                full_name = f"{first} {last}".strip() or str(player.get("name") or raw_player_id)
                players.setdefault(str(canonical_id), full_name)

    return {
        "aliases": {str(k): int(v) for k, v in sorted(alias_map.items())},
        "teams": dict(sorted(teams.items(), key=lambda kv: int(kv[0]))),
        "players": dict(sorted(players.items(), key=lambda kv: int(kv[0]))),
    }


def select_eligible_chances(
    game_id: int,
    events: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filter Dynamic Events chances to live pre-shot half-court windows and verify no overlap.

    Each chance stops at the earliest of `endFrame`, first shot release, first turnover,
    or first foul so rebounding scrambles and dead-ball frames never enter the model.
    """
    left_hoop_by_poss = {p["id"]: p.get("leftHoop") for p in events.get("possessions") or ()}

    earliest_stop: Dict[Any, int] = {}
    for event_key, frame_field in (("shots", "startFrame"), ("turnovers", "frame"), ("fouls", "frame")):
        for item in events.get(event_key) or ():
            val = item.get(frame_field)
            if val is None or not math.isfinite(val):
                continue
            chance_id = item["chanceId"]
            event_frame = int(val)
            if chance_id not in earliest_stop or event_frame < earliest_stop[chance_id]:
                earliest_stop[chance_id] = event_frame

    chances_raw = events.get("chances") or ()
    n_transition = 0
    n_unusable = 0
    eligible: List[Dict[str, Any]] = []

    for chance in chances_raw:
        if bool(chance.get("transition")):
            n_transition += 1
            continue
        if not bool(chance.get("usable")):
            n_unusable += 1
            continue

        frontcourt_val = chance.get("frontcourtFrame")
        left_hoop = left_hoop_by_poss.get(chance.get("possessionId"))
        off_ids = chance.get("offPlayerIds")
        def_ids = chance.get("defPlayerIds")
        if (
            frontcourt_val is None
            or not math.isfinite(frontcourt_val)
            or left_hoop is None
            or not isinstance(off_ids, list)
            or len(off_ids) != 5
            or not isinstance(def_ids, list)
            or len(def_ids) != 5
        ):
            continue

        stop_bounds = [
            int(v)
            for v in (chance.get("endFrame"), earliest_stop.get(chance["id"]))
            if v is not None and math.isfinite(v)
        ]
        frontcourt_frame = int(frontcourt_val)
        if not stop_bounds or min(stop_bounds) <= frontcourt_frame:
            continue

        eligible.append(
            {
                "id": str(chance["id"]),
                "frontcourt_frame": frontcourt_frame,
                "stop_frame": min(stop_bounds),
                "left_hoop": bool(left_hoop),
                "off_team": int(chance["offTeamId"]),
                "def_team": int(chance["defTeamId"]),
                "off_set": frozenset(int(x) for x in off_ids),
                "def_set": frozenset(int(x) for x in def_ids),
            }
        )

    eligible.sort(key=lambda c: c["frontcourt_frame"])
    for prev_chance, curr_chance in zip(eligible, eligible[1:]):
        if curr_chance["frontcourt_frame"] < prev_chance["stop_frame"]:
            raise ValueError(
                f"Game {game_id}: overlapping chance windows "
                f"({prev_chance['id']} ends {prev_chance['stop_frame']}, "
                f"{curr_chance['id']} starts {curr_chance['frontcourt_frame']})"
            )

    stats = {
        "game": int(game_id),
        "chances_all": len(chances_raw),
        "chances_transition": n_transition,
        "chances_unusable": n_unusable,
        "chances_eligible": len(eligible),
    }
    return eligible, stats


def process_game(
    game_id: int,
    paths: DataPaths,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Stream, filter, and normalize one SkillCorner ACB game into half-court NumPy arrays."""
    events_path = paths.matches_dir / str(game_id) / f"{game_id}_dynamic_events.json"
    game_data_path = paths.matches_dir / str(game_id) / f"{game_id}_game_data.json"
    tracking_file = resolve_tracking_path(game_id, paths)

    events = json.loads(events_path.read_text(encoding="utf-8"))
    home_team_id = int(json.loads(game_data_path.read_text(encoding="utf-8"))["homeTeam"]["teamId"])

    chances, stats = select_eligible_chances(game_id, events)

    frame_to_chance: Dict[int, int] = {}
    for chance_idx, chance in enumerate(chances):
        for frame_idx in range(chance["frontcourt_frame"], chance["stop_frame"]):
            frame_to_chance[frame_idx] = chance_idx

    min_frame = chances[0]["frontcourt_frame"] if chances else 0
    max_frame = chances[-1]["stop_frame"] - 1 if chances else -1

    frames_live_5v5 = 0
    frames_halfcourt = 0
    frames_rotated_180 = 0

    out_frame: List[int] = []
    out_chance: List[int] = []
    out_game_clock: List[float] = []
    out_shot_clock: List[float] = []
    out_O: List[List[Tuple[float, float]]] = []
    out_D: List[List[Tuple[float, float]]] = []
    out_B: List[Tuple[float, float]] = []
    out_Bz: List[float] = []
    out_Oid: List[List[int]] = []
    out_Did: List[List[int]] = []
    out_Ospd: List[List[float]] = []

    with _open_binary_stream(tracking_file) as fh:
        for line in fh:
            frame_idx = _peek_frame_idx(line)
            if frame_idx is not None:
                if frame_idx < min_frame or frame_idx > max_frame or frame_idx not in frame_to_chance:
                    continue
                frame_data = json.loads(line)
            else:
                frame_data = json.loads(line)
                frame_idx = int(frame_data["frameIdx"])
                if frame_idx not in frame_to_chance:
                    continue

            if frame_data.get("gameClockStopped", True):
                continue

            ball = frame_data.get("ball")
            ball_xyz = ball.get("xyz") if ball else None
            if not ball_xyz or len(ball_xyz) < 2:
                continue
            bx_raw, by_raw = float(ball_xyz[0]), float(ball_xyz[1])
            bz_raw = float(ball_xyz[2]) if len(ball_xyz) >= 3 else math.nan
            if not (math.isfinite(bx_raw) and math.isfinite(by_raw)):
                continue

            home_players = frame_data.get("homePlayers") or ()
            away_players = frame_data.get("awayPlayers") or ()
            if len(home_players) != 5 or len(away_players) != 5:
                continue

            chance_idx = frame_to_chance[frame_idx]
            chance = chances[chance_idx]
            off_players, def_players = (
                (home_players, away_players)
                if chance["off_team"] == home_team_id
                else (away_players, home_players)
            )
            if (
                {int(p["playerId"]) for p in off_players} != chance["off_set"]
                or {int(p["playerId"]) for p in def_players} != chance["def_set"]
            ):
                continue

            # Sort players by ascending ID so each team's 5 slots stay consistent across frames.
            off_sorted = sorted(off_players, key=lambda p: int(p["playerId"]))
            def_sorted = sorted(def_players, key=lambda p: int(p["playerId"]))

            # Rotate right-hoop possessions 180 degrees rather than mirroring x so court handedness stays intact.
            flip_sign = 1.0 if chance["left_hoop"] else -1.0
            bx, by = bx_raw * flip_sign, by_raw * flip_sign
            off_xy = _extract_team_xy(off_sorted, flip_sign)
            def_xy = _extract_team_xy(def_sorted, flip_sign) if off_xy is not None else None
            if off_xy is None or def_xy is None:
                continue
            frames_live_5v5 += 1

            off_coords, off_max_x = off_xy
            def_coords, def_max_x = def_xy
            if max(bx, off_max_x, def_max_x) >= 0.0:
                continue

            frames_halfcourt += 1
            if not chance["left_hoop"]:
                frames_rotated_180 += 1

            out_frame.append(frame_idx)
            out_chance.append(chance_idx)
            out_game_clock.append(_optional_float(frame_data.get("gameClock")))
            out_shot_clock.append(_optional_float(frame_data.get("shotClock")))
            out_O.append(off_coords)
            out_D.append(def_coords)
            out_B.append((bx, by))
            out_Bz.append(bz_raw)
            out_Oid.append([int(p["playerId"]) for p in off_sorted])
            out_Did.append([int(p["playerId"]) for p in def_sorted])
            out_Ospd.append([_optional_float(p.get("speed")) for p in off_sorted])

    raw_arrays: Sequence[Tuple[str, List[Any], Any, Tuple[int, ...]]] = (
        ("frame", out_frame, np.int64, (0,)),
        ("chance", out_chance, np.int64, (0,)),
        ("game_clock", out_game_clock, np.float64, (0,)),
        ("shot_clock", out_shot_clock, np.float64, (0,)),
        ("O", out_O, np.float64, (0, 5, 2)),
        ("D", out_D, np.float64, (0, 5, 2)),
        ("B", out_B, np.float64, (0, 2)),
        ("Bz", out_Bz, np.float64, (0,)),
        ("Oid", out_Oid, np.int64, (0, 5)),
        ("Did", out_Did, np.int64, (0, 5)),
        ("Ospd", out_Ospd, np.float64, (0, 5)),
    )
    arrays: Dict[str, np.ndarray] = {
        name: np.asarray(vals, dtype=dtype) if out_frame else np.empty(empty_shape, dtype=dtype)
        for name, vals, dtype, empty_shape in raw_arrays
    }

    frame_arr = arrays["frame"]
    if len(frame_arr) > 1 and not np.all(np.diff(frame_arr) > 0):
        order = np.argsort(frame_arr, kind="mergesort")
        for name in arrays:
            arrays[name] = arrays[name][order]
        frame_arr = arrays["frame"]
        if not np.all(np.diff(frame_arr) > 0):
            raise ValueError(f"Game {game_id}: duplicate frameIdx values detected")

    if len(frame_arr) > 0:
        if not (
            np.isfinite(arrays["O"]).all()
            and np.isfinite(arrays["D"]).all()
            and np.isfinite(arrays["B"]).all()
        ):
            raise ValueError(f"Game {game_id}: non-finite coordinates remained after filtering")
        if max(float(arrays["O"][..., 0].max()), float(arrays["D"][..., 0].max()), float(arrays["B"][..., 0].max())) >= 0.0:
            raise ValueError(f"Game {game_id}: found coordinates outside the attacking half-court (x >= 0)")

    chance_arr = arrays["chance"]
    chance_off_team = np.array([c["off_team"] for c in chances], dtype=np.int64)
    chance_def_team = np.array([c["def_team"] for c in chances], dtype=np.int64)
    chance_ids = np.array([c["id"] for c in chances], dtype=str)

    stats.update(
        {
            "chances_halfcourt": int(len(np.unique(chance_arr))),
            "frames_window": len(frame_to_chance),
            "frames_live_5v5": frames_live_5v5,
            "frames_halfcourt": frames_halfcourt,
            "frames_rotated_180": frames_rotated_180,
        }
    )

    data: Dict[str, np.ndarray] = {
        "game": np.int64(game_id),
        **arrays,
        "off_team": chance_off_team[chance_arr],
        "def_team": chance_def_team[chance_arr],
        "chance_ids": chance_ids,
    }
    return data, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare clean 5v5 half-court SkillCorner tracking data.")
    parser.add_argument(
        "--matches-dir",
        type=Path,
        default=None,
        help="Directory with `<game_id>/` Dynamic Events, game data, and tracking files.",
    )
    parser.add_argument(
        "--tracking-dir",
        type=Path,
        default=None,
        help="Optional separate directory for `<game_id>/<game_id>_tracking_data.jsonl[.gz]`.",
    )
    parser.add_argument(
        "--aliases-csv",
        type=Path,
        default=None,
        help="Path to SkillCorner `player_id_aliases.csv`.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--games",
        type=int,
        nargs="+",
        default=list(DEFAULT_GAMES),
        help="SkillCorner game IDs to prepare (default: all 10 ACB games).",
    )
    return parser.parse_args()


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    paths = DataPaths.resolve(
        tracking_dir=args.tracking_dir,
        matches_dir=args.matches_dir,
        aliases_csv=args.aliases_csv,
        out_dir=args.out_dir,
    )
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    game_ids = [int(g) for g in args.games]

    roster_meta = build_roster_metadata(game_ids, paths)
    roster_path = paths.out_dir / "roster_metadata.json"
    roster_path.write_text(json.dumps(roster_meta, indent=2), encoding="utf-8")

    print(f"Step 01 — Preparing {len(game_ids)} games -> {paths.out_dir}")
    print(
        f"  Roster metadata: {len(roster_meta['teams'])} teams, "
        f"{len(roster_meta['players'])} players, {len(roster_meta['aliases'])} ID aliases"
    )

    funnel_rows: List[Dict[str, int]] = []
    for i, game_id in enumerate(game_ids, start=1):
        t0 = time.perf_counter()
        data, stats = process_game(game_id, paths)
        np.savez_compressed(paths.out_dir / f"{game_id}_halfcourt.npz", **data)
        funnel_rows.append(stats)
        rotated_pct = 100.0 * stats["frames_rotated_180"] / max(stats["frames_halfcourt"], 1)
        print(
            f"  [{i:2d}/{len(game_ids)}] Game {game_id}: "
            f"{stats['chances_halfcourt']:3d}/{stats['chances_all']:3d} chances | "
            f"{stats['frames_halfcourt']:6,d} frames ({stats['frames_halfcourt'] / FPS / 60.0:4.1f} min, "
            f"{rotated_pct:4.1f}% rotated) [{time.perf_counter() - t0:4.1f}s]"
        )

    funnel_path = paths.out_dir / "halfcourt_funnel.csv"
    if funnel_rows:
        with funnel_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(funnel_rows[0].keys()))
            writer.writeheader()
            writer.writerows(funnel_rows)

    tot_chances = sum(r["chances_halfcourt"] for r in funnel_rows)
    tot_frames = sum(r["frames_halfcourt"] for r in funnel_rows)
    print(
        f"\nDone: {tot_chances:,d} half-court chances, {tot_frames:,d} frames "
        f"({tot_frames / FPS / 60.0:.1f} min) in {time.perf_counter() - t_start:.1f}s"
    )


if __name__ == "__main__":
    main()

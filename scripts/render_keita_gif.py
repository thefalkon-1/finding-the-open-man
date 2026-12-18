#!/usr/bin/env python3
"""Render an animated GIF of the Núñez–Keita pick-and-roll opening for README.md.

Reads the prepared half-court tracking arrays (Step 01), per-frame defensive
attention and pairwise shares (Step 04), cleaned opening episodes (Step 05),
and the SkillCorner dynamic events + post-shot tracking frames for game 188630
(`chance-188630-4-174`).

Writes `figures/keita_open_man.gif` (960x540, half speed with a brief hold
on the final frame). Uses the bundled IBM Plex Sans fonts. Set PLEX_FONTS
to override the directory.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data_processed"
OUT_DIR = ROOT / "outputs"
DEFAULT_GIF_PATH = ROOT / "figures" / "keita_open_man.gif"

# Play configuration: Barcelona vs. Gran Canaria (Q4, chance-188630-4-174)
GAME_ID = 188630
CHANCE_ID = "chance-188630-4-174"
OFFENSE_TEAM = "Barcelona"
DEFENSE_TEAM = "Gran Canaria"
FOCUS_FULL_NAME = "Sayon Keita"
PLAYER_NAMES = ("Norris", "Parra", "Keita", "González", "Núñez")
PLAYER_NUMBERS = (5, 44, 41, 47, 17)
EXPECTED_OIDS = (15680, 59164, 59229, 59246, 59290)
FOCUS_SLOT = 2  # Keita
HANDLER_SLOT = 4  # Núñez
GONZALEZ_SLOT = 3
ALOCEN_ID = 59295
ROW_ORDER = (FOCUS_SLOT, HANDLER_SLOT, GONZALEZ_SLOT, 0, 1)
PREFIX_FRAMES = 25  # 1.00 s before the screen
FINISH_PAD_FRAMES = 6
ORIENTATION_SIGN = -1  # Match Step 01's normalized left-hoop coordinate frame
MIN_VALID_TRACKING_BYTES = 1024

# Canvas and palette (logical 1920x1080 drawn at 2x, downsampled cleanly to 960x540)
CANVAS_W = 1920
CANVAS_H = 1080
SUPERSAMPLE = 2
OUT_W = 960
OUT_H = 540
FRAME_DURATION_MS = 80  # Half speed (25 Hz source -> 12.5 fps)
FINAL_HOLD_MS = 1400  # Pause briefly on the finish before looping

# Slide palette. Reserve mint for the opening and the defender tracking González.
BACKGROUND = "#151515"
PAINT = "#202020"
LINE = "#494949"
BOUNDARY = "#747474"
TRACK = "#363636"
WHITE = "#FFFFFF"
PALE = "#D2D2D2"
MUTED = "#B4B4B4"
BLUE = "#8DC5FF"
GOLD = "#FFD17D"
MINT = "#65E6C1"

# Keep the score next to its bar, with distance in a separate column.
BAR_X0, BAR_X1 = 1344, 1520
SCORE_X = 1634
DIVIDER_X = 1672
DISTANCE_X = 1830
BAR_UNIT_PX = (BAR_X1 - BAR_X0) / 2.0
BAR_THRESHOLD_X = BAR_X0 + 0.50 * BAR_UNIT_PX


def resolve_matches_dir() -> Path:
    env = os.environ.get("SKILLCORNER_MATCHES_DIR")
    if env:
        return Path(env)
    return ROOT.parent / "opendata-basketball-main" / "data" / "matches"


def resolve_tracking_path(game_id: int, matches_dir: Path) -> Path:
    """Find the full tracking file, skipping <1 KB Git LFS pointer stubs."""
    bases: List[Path] = []
    env_trk = os.environ.get("SKILLCORNER_TRACKING_DIR")
    if env_trk:
        bases.append(Path(env_trk))
    bases.append(matches_dir)
    bases.append(ROOT.parent / "tracking")

    for base in bases:
        for suffix in ("jsonl", "jsonl.gz"):
            candidate = base / str(game_id) / f"{game_id}_tracking_data.{suffix}"
            if candidate.is_file() and candidate.stat().st_size >= MIN_VALID_TRACKING_BYTES:
                return candidate
    raise FileNotFoundError(
        f"Could not locate tracking data for game {game_id}. "
        "Run `git lfs pull` inside opendata-basketball-main or set SKILLCORNER_TRACKING_DIR."
    )


@lru_cache(maxsize=None)
def get_font(size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    fonts = Path(os.getenv("PLEX_FONTS", ROOT / "fonts" / "ibm-plex-sans"))
    return ImageFont.truetype(str(fonts / f"IBMPlexSans-{weight}.ttf"), size * SUPERSAMPLE)


def _xy(x: float, y: float) -> Tuple[int, int]:
    return round(x * SUPERSAMPLE), round(y * SUPERSAMPLE)


def _court_xy(pt: np.ndarray | Tuple[float, float]) -> Tuple[float, float]:
    """Map Step 01 half-court coordinates (hoop at x=-40.75, y=0) to upward court pixels."""
    x, y = float(pt[0]), float(pt[1])
    return 560.0 + y * 20.0, 1010.0 + x * 20.0


def _text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    label: str,
    size: int = 30,
    color: str = WHITE,
    weight: str = "Regular",
    align: str = "l",
    halo: int = 0,
) -> None:
    draw.text(
        _xy(x, y),
        label,
        font=get_font(size, weight),
        fill=color,
        anchor=align + "m",
        stroke_width=halo * SUPERSAMPLE,
        stroke_fill=BACKGROUND,
    )


def _rect(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str,
    radius: float = 0,
) -> None:
    draw.rounded_rectangle([_xy(x0, y0), _xy(x1, y1)], radius=radius * SUPERSAMPLE, fill=color)


def _stroke(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str,
    width: float,
) -> None:
    draw.line([_xy(x0, y0), _xy(x1, y1)], fill=color, width=max(1, round(width * SUPERSAMPLE)))


def _dashed_vline(
    draw: ImageDraw.ImageDraw,
    x: float,
    y0: float,
    y1: float,
    color: str,
    width: float = 2.0,
    dash: float = 8.0,
    gap: float = 8.0,
) -> None:
    y = y0
    while y < y1:
        _stroke(draw, x, y, x, min(y + dash, y1), color, width)
        y += dash + gap


def _circle(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    r: float,
    fill: Optional[str],
    outline: Optional[str] = None,
    width: float = 1.0,
) -> None:
    draw.ellipse(
        [_xy(x - r, y - r), _xy(x + r, y + r)],
        fill=fill,
        outline=outline,
        width=round(width * SUPERSAMPLE),
    )


def _arc(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    r: float,
    start_deg: float,
    end_deg: float,
    color: str,
    width: float,
) -> None:
    draw.arc(
        [_xy(x - r, y - r), _xy(x + r, y + r)],
        start_deg,
        end_deg,
        fill=color,
        width=round(width * SUPERSAMPLE),
    )


def _cross(draw: ImageDraw.ImageDraw, x: float, y: float, r: float) -> None:
    for color, w in ((BACKGROUND, 14), (GOLD, 7)):
        for sign in (-1, 1):
            _stroke(draw, x - r, y - sign * r, x + r, y + sign * r, color, w)


def build_base_canvas(period: int) -> Image.Image:
    """Draw the slide's court and the fixed labels once, in logical pixels."""
    base = Image.new("RGB", _xy(CANVAS_W, CANVAS_H), BACKGROUND)
    d = ImageDraw.Draw(base)
    _circle(d, 86, 48, 12, BLUE)
    _text(d, 112, 48, OFFENSE_TEAM, 29, PALE, "Medium")
    _cross(d, 321, 48, 10)
    _text(d, 346, 48, DEFENSE_TEAM, 29, PALE, "Medium")
    _circle(d, 608, 48, 9, WHITE)
    _text(d, 630, 48, "Ball", 29, PALE, "Medium")
    _text(d, 976, 48, f"Q{period}  /", 29, PALE, "Medium", "r")

    # The rim is at (-40.75, 0) in the normalized tracking coordinates.
    cx, cy = _court_xy((-40.75, 0))
    _rect(d, 399, 92, 721, 472, PAINT)
    for sign in (-1, 1):
        x = cx + 161 * sign
        _stroke(d, x, 92, x, 472, LINE, 3)
        for y in (230, 282, 334, 386):
            _stroke(d, x, y, x + sign * 10, y, LINE, 3)
        x = cx + 433 * sign
        _stroke(d, x, 92, x, cy + np.sqrt(443**2 - 433**2), LINE, 4)
        x = cx + 82 * sign
        _stroke(d, x, 170, x, cy, LINE, 3)
    _stroke(d, 399, 472, 721, 472, LINE, 3)
    _arc(d, cx, 472, 118, 0, 180, LINE, 3)
    for deg in range(180, 360, 15):
        _arc(d, cx, 472, 118, deg, deg + 7, LINE, 3)
    theta = float(np.degrees(np.arccos(21.65 / 22.15)))
    _arc(d, cx, cy, 443, theta, 180 - theta, LINE, 4)
    _arc(d, cx, cy, 82, 0, 180, LINE, 3)
    _arc(d, cx, 1010, 118, 180, 360, LINE, 3)
    d.rectangle([_xy(68, 92), _xy(1052, 1010)], outline=BOUNDARY, width=3 * SUPERSAMPLE)
    _stroke(d, 500, 170, 620, 170, PALE, 6)
    _stroke(d, cx, 170, cx, 180, PALE, 4)
    _circle(d, cx, cy, 16, None, PALE, 4)

    _text(d, 1152, 121, "FINDING THE OPEN MAN", 30, MINT, "SemiBold")
    _text(d, 1150, 215, FOCUS_FULL_NAME, 78, WHITE, "SemiBold")
    _text(d, 1152, 430, "Player", 29, MUTED, "Medium")
    _text(d, BAR_X0, 430, "Defensive attention", 30, BLUE, "SemiBold")
    _text(d, DISTANCE_X, 412, "Nearest", 29, MUTED, "Medium", "r")
    _text(d, DISTANCE_X, 446, "defender", 29, MUTED, "Medium", "r")
    _stroke(d, 1152, 475, DISTANCE_X, 475, LINE, 2)
    _stroke(d, DIVIDER_X, 397, DIVIDER_X, 925, LINE, 2)
    for j in range(len(ROW_ORDER)):
        y = 536 + j * 87
        _rect(d, BAR_X0, y - 10, BAR_X1, y + 10, TRACK)
    _text(d, BAR_THRESHOLD_X, 972, "0.50 cutoff", 27, PALE, "Medium", "m")
    _text(d, 1152, 1047, "SkillCorner  /  Liga Endesa ACB 2025–26", 26, MUTED)
    return base


def load_play_data() -> Dict[str, object]:
    """Load tracking, attention, opening window, and post-shot finish frames."""
    matches_dir = resolve_matches_dir()
    events = json.loads((matches_dir / str(GAME_ID) / f"{GAME_ID}_dynamic_events.json").read_text())

    def find_event(kind: str, **where: object) -> Dict[str, object]:
        matches = [
            item
            for item in events[kind]
            if item.get("chanceId") == CHANCE_ID and all(item.get(key) == val for key, val in where.items())
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 {kind} event matching {where}, found {len(matches)}")
        return matches[0]

    shot = find_event("shots", shooterId=EXPECTED_OIDS[FOCUS_SLOT], complexShotType="dunk", outcome=True)
    assist = find_event(
        "passes",
        passerId=EXPECTED_OIDS[HANDLER_SLOT],
        receiverId=EXPECTED_OIDS[FOCUS_SLOT],
        complete=True,
    )
    pick = find_event("picks", screenerId=EXPECTED_OIDS[FOCUS_SLOT])

    start_frame = int(pick["frame"]) - PREFIX_FRAMES
    end_frame = int(shot["endFrame"]) + FINISH_PAD_FRAMES
    shot_start = int(shot["startFrame"])

    with np.load(DATA_DIR / f"{GAME_ID}_halfcourt.npz") as g_npz:
        game = {k: g_npz[k] for k in ("frame", "O", "D", "B", "Bz", "Oid", "Did", "game_clock")}
    with np.load(OUT_DIR / "04_spot_attention" / f"spot_attention_{GAME_ID}.npz") as a_npz:
        attn = {"A": a_npz["A"], "share": a_npz["share"]}

    episodes = pd.read_csv(OUT_DIR / "05_open_man" / "open_man_episodes.csv")
    ep_rows = episodes[
        (episodes["chance_id"] == CHANCE_ID)
        & (episodes["player_id"] == EXPECTED_OIDS[FOCUS_SLOT])
        & (episodes["is_clean"] == 1)
    ]
    if len(ep_rows) != 1:
        raise ValueError(f"Expected 1 clean Keita opening in {CHANCE_ID}, found {len(ep_rows)}")
    ep = ep_rows.iloc[0]
    window = (int(ep["frame_onset"]), int(ep["frame_confirm"]), int(ep["frame_end"]))

    frame_to_idx = {int(f): i for i, f in enumerate(game["frame"]) if start_frame <= int(f) < shot_start}
    last_idx = frame_to_idx[shot_start - 1]
    if tuple(int(x) for x in game["Oid"][last_idx]) != EXPECTED_OIDS:
        raise ValueError(f"Unexpected offensive lineup order: {list(game['Oid'][last_idx])}")

    alocen_slot = list(game["Did"][last_idx]).index(ALOCEN_ID)
    if not np.all(game["Did"][list(frame_to_idx.values()), alocen_slot] == ALOCEN_ID):
        raise ValueError("Alocén changed tracking slots during the play.")

    # Step 01 stops before shot release; stream the remaining finish frames from raw tracking.
    tracking_path = resolve_tracking_path(GAME_ID, matches_dir)
    opener = gzip.open if tracking_path.suffix == ".gz" else open
    finish: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    last_oids = game["Oid"][last_idx]
    last_dids = game["Did"][last_idx]
    with opener(tracking_path, "rb") as stream:
        for line in stream:
            item = json.loads(line)
            f = int(item["frameIdx"])
            if f < shot_start:
                continue
            if f > end_frame:
                break
            players = {int(p["playerId"]): p["xyz"][:2] for p in item["homePlayers"] + item["awayPlayers"]}
            O_fin = ORIENTATION_SIGN * np.array([players[int(pid)] for pid in last_oids], dtype=float)
            D_fin = ORIENTATION_SIGN * np.array([players[int(pid)] for pid in last_dids], dtype=float)
            B_fin = np.array(item["ball"]["xyz"], dtype=float) * np.array(
                [ORIENTATION_SIGN, ORIENTATION_SIGN, 1.0]
            )
            finish[f] = (O_fin, D_fin, B_fin, float(item["gameClock"]))

    return {
        "shot": shot,
        "assist": assist,
        "pick": pick,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "window": window,
        "game": game,
        "attn": attn,
        "frame_to_idx": frame_to_idx,
        "last_idx": last_idx,
        "alocen_slot": alocen_slot,
        "finish": finish,
    }


def render_frame(f: int, base: Image.Image, play: Dict[str, object]) -> Image.Image:
    """Render a single frame at 2x resolution and downsample cleanly to OUT_W x OUT_H."""
    frame = base.copy()
    d = ImageDraw.Draw(frame)

    game = play["game"]
    attn = play["attn"]
    finish = play["finish"]
    frame_to_idx = play["frame_to_idx"]
    last_idx = int(play["last_idx"])
    shot = play["shot"]
    assist = play["assist"]
    pick = play["pick"]
    onset, confirmed, closed = play["window"]

    release = int(assist["startFrame"])
    catch = int(assist["endFrame"])
    shot_start = int(shot["startFrame"])
    pick_frame = int(pick["frame"])

    def get_pos(fr: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        if fr in finish:
            return finish[fr]
        idx = frame_to_idx[fr]
        return (
            game["O"][idx],
            game["D"][idx],
            np.r_[game["B"][idx], game["Bz"][idx]],
            float(game["game_clock"][idx]),
        )

    O, D, B, clock = get_pos(f)
    seconds = int(np.ceil(clock))
    _text(d, 1052, 48, f"{seconds // 60}:{seconds % 60:02}", 29, PALE, "Medium", "r")

    i = frame_to_idx.get(f, last_idx)
    scores = attn["A"][i]
    shares = attn["share"][i]
    nearest_dist = np.linalg.norm(game["O"][i, :, None, :] - game["D"][i, None, :, :], axis=-1).min(axis=1)

    in_window = onset <= f <= closed
    is_open = in_window and f >= confirmed
    is_dunk = f >= shot_start

    # The arc fills from onset. Only a confirmed opening gets a full ring and OPEN label.
    alocen = int(play["alocen_slot"])
    if is_dunk:
        state = "Dunk"
    elif f >= catch:
        state = "Catch"
    elif is_open:
        state = "OPEN"
    elif in_window:
        state = "Checking"
    elif f >= release:
        state = "Receiving"
    elif f >= pick_frame + 10:
        state = "Roll"
    elif f >= pick_frame - 4:
        state = "Screen"
    else:
        state = "Setting up"
    _text(d, 1152, 316, state, 54, MINT if is_open or is_dunk else WHITE, "SemiBold")
    if in_window and not is_open:
        for tick in range(confirmed - onset + 1):
            x = 1540 + tick * 29
            _rect(d, x, 307, x + 23, 325, MINT if tick <= f - onset else LINE)
    else:
        if is_dunk:
            detail = "Assist by Juan Núñez"
        elif f >= catch:
            detail = "At the rim"
        elif f >= release:
            detail = "Pass in flight"
        elif is_open:
            detail = "On the roll"
        else:
            detail = "Pick-and-roll"
        _text(d, 1830, 316, detail, 34, PALE, "Medium", "r")

    # Keep the original five-player comparison. The chart stops at the shot.
    for j, k in enumerate(ROW_ORDER):
        y = 536 + j * 87
        highlight = k == FOCUS_SLOT and is_open
        color = MINT if highlight else BLUE
        _text(d, 1152, y, PLAYER_NAMES[k], 36, MINT if highlight else WHITE, "Medium")
        value = float(scores[k])
        if value >= 0.01:
            _rect(d, BAR_X0, y - 10, BAR_X0 + min(value, 2) * BAR_UNIT_PX, y + 10, color)
        label = "<0.01" if 0 < value < 0.005 else f"{value:.2f}"
        _text(d, SCORE_X, y, label, 35, color, "SemiBold", "r")
        _text(d, DISTANCE_X, y, f"{nearest_dist[k]:.1f} ft", 35, WHITE, "Medium", "r")
    _dashed_vline(d, BAR_THRESHOLD_X, 503, 925, PALE, 3, 9, 8)
    if is_dunk:
        _text(d, 68, 1047, "Values held at the last pre-shot frame", 26, MUTED)
    else:
        _stroke(d, 68, 1047, 121, 1047, BOUNDARY, 6)
        _text(d, 138, 1047, "Line width shows each defender’s share of attention", 26, MUTED)
        for (def_j, off_k), weight in np.ndenumerate(shares):
            if weight < 0.05:
                continue
            # Emphasize the matchup that explains why Keita is free.
            key_pair = def_j == alocen and off_k == GONZALEZ_SLOT
            color = MINT if is_open and key_pair else BOUNDARY
            _stroke(d, *_court_xy(D[def_j]), *_court_xy(O[off_k]), color, float(weight) * 6)

    # Trail behind the ball, underneath the players and labels.
    if release <= f <= catch + 4:
        for past in range(max(release, f - 5), f):
            p0 = _court_xy(get_pos(past)[2])
            p1 = _court_xy(get_pos(past + 1)[2])
            _stroke(d, *p0, *p1, PALE, 7 + past - f)

    tx, ty = _court_xy(O[FOCUS_SLOT])
    if in_window:
        _circle(d, tx, ty, 37, None, BACKGROUND, 9)
        progress = min(1.0, (f - onset + 1) / (confirmed - onset + 1))
        _arc(d, tx, ty, 36, -90, -90 + 360 * progress, MINT, 5)
    for pt in D:
        _cross(d, *_court_xy(pt), 17)
    for k in reversed(ROW_ORDER):
        px, py = _court_xy(O[k])
        _circle(d, px, py, 25, BLUE, BACKGROUND, 3)
        _text(d, px, py, str(PLAYER_NUMBERS[k]), 24, BACKGROUND, "Bold", "m")

    # Keep the central matchup legible at README width.
    _text(
        d,
        tx + 47,
        ty - (32 if in_window else 21),
        "OPEN" if is_open else "Keita",
        34,
        MINT if is_open else WHITE,
        "Bold" if is_open else "SemiBold",
        "l",
        halo=5,
    )
    hx, hy = _court_xy(O[HANDLER_SLOT])
    _text(d, hx, hy + 66, "Núñez", 32, WHITE, "SemiBold", "m", halo=5)
    gx, gy = _court_xy(O[GONZALEZ_SLOT])
    _text(d, gx, gy + 57, "González", 32, WHITE, "SemiBold", "m", halo=5)
    ax, ay = _court_xy(D[alocen])
    _text(d, ax + 40, ay - 5, "Alocén", 32, GOLD, "SemiBold", halo=5)
    _circle(d, *_court_xy(B), 11 + float(B[2]) * 0.23, WHITE, BACKGROUND, 2.5)

    return frame.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)


def _hex_to_rgb(code: str) -> Tuple[int, int, int]:
    code = code.lstrip("#")
    return int(code[0:2], 16), int(code[2:4], 16), int(code[4:6], 16)


def save_gif(frames: List[Image.Image], output_path: Path) -> None:
    """Quantize with a shared 256-color palette (pinned accents + median-cut AA) and delta-compress."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Pin the slide colors so small moving details retain their hues across frames.
    pinned_hex = (BACKGROUND, PAINT, LINE, BOUNDARY, TRACK, WHITE, PALE, MUTED, BLUE, GOLD, MINT)
    pinned_rgb = [_hex_to_rgb(c) for c in pinned_hex]
    n_adaptive = 255 - len(pinned_rgb)

    sample_indices = sorted({0, len(frames) // 4, len(frames) // 2, (3 * len(frames)) // 4, len(frames) - 1})
    mosaic = Image.new("RGB", (OUT_W, OUT_H * len(sample_indices)))
    for row_i, idx in enumerate(sample_indices):
        mosaic.paste(frames[idx], (0, row_i * OUT_H))
    adaptive_img = mosaic.quantize(
        colors=n_adaptive, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    adaptive_pal = adaptive_img.getpalette()[: n_adaptive * 3]

    combined_pal: List[int] = []
    for r, g, b in pinned_rgb:
        combined_pal.extend((r, g, b))
    combined_pal.extend(adaptive_pal)
    combined_pal.extend([0] * (768 - len(combined_pal)))

    palette_img = Image.new("P", (1, 1))
    palette_img.putpalette(combined_pal)

    quantized = [img.quantize(palette=palette_img, dither=Image.Dither.NONE) for img in frames]
    durations = [FRAME_DURATION_MS] * (len(quantized) - 1) + [FINAL_HOLD_MS]
    quantized[0].save(
        output_path,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the Núñez–Keita open-man GIF.")
    parser.add_argument("--out", type=Path, default=DEFAULT_GIF_PATH, help="Output GIF path.")
    parser.add_argument(
        "--stills-dir",
        type=Path,
        default=None,
        help="Optional directory to also save key PNG still frames (confirm, pass, dunk).",
    )
    return parser.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    play = load_play_data()
    base = build_base_canvas(int(play["shot"]["period"]))

    start_frame = int(play["start_frame"])
    end_frame = int(play["end_frame"])
    onset, confirmed, _ = play["window"]
    shot_start = int(play["shot"]["startFrame"])

    frames: List[Image.Image] = []
    for f in range(start_frame, end_frame + 1):
        img = render_frame(f, base, play)
        frames.append(img)
        if args.stills_dir is not None:
            args.stills_dir.mkdir(parents=True, exist_ok=True)
            if f == onset + 4:
                img.save(args.stills_dir / "keita_checking.png")
            elif f == confirmed:
                img.save(args.stills_dir / "keita_open.png")
            elif f == int(play["assist"]["startFrame"]) + 3:
                img.save(args.stills_dir / "keita_pass.png")
            elif f == shot_start + 3:
                img.save(args.stills_dir / "keita_dunk.png")

    save_gif(frames, args.out)
    size_kb = args.out.stat().st_size / 1024.0
    print(
        f"Saved {args.out} ({len(frames)} frames, {OUT_W}x{OUT_H}, "
        f"{size_kb:.0f} KB, {time.time() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()

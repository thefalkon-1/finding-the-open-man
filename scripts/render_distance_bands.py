"""Render the second README figure from the same snapshots as Step 05.

Uses the bundled IBM Plex Sans fonts. Set PLEX_FONTS to override the directory.
The plotted rates are unadjusted. Each distance band includes its lower endpoint.
"""

import importlib
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGURE = ROOT / "figures" / "ball_arrival_by_distance.png"
m = importlib.import_module("05_open_man_analysis")


def get_data():
    games, attention, events, roster = m.load_inputs()
    cfg = m.OpenManConfig()
    aliases, teams, players = [
        {int(k): v for k, v in roster[key].items()} for key in ("aliases", "teams", "players")
    ]
    _, d = m.extract_openings_and_snapshots(
        games, attention, events, m.empirical_ft_pct(events)[0], aliases, teams, players, cfg
    )
    d["open"] = d.attn_init < cfg.tau_a
    d["distance_ft"] = pd.cut(d.closest_d, [6, 8, 10, 12, 14, 16, np.inf], right=False)
    groups = d.groupby(["distance_ft", "open"], observed=True).reached_2s.agg(
        ["size", "sum", "mean"]
    )
    assert groups["size"].sum() == len(d)
    audit = (
        pd.read_csv(m.OUT_DIR / "value_beyond_distance.csv").set_index("outcome").loc["reached_2s"]
    )
    for flag, name in [(True, "open"), (False, "other")]:
        g = groups.xs(flag, level="open")
        assert g["size"].sum() == audit["n_" + name]
        assert round(100 * g["sum"].sum() / g["size"].sum(), 3) == audit[name + "_pct"]
    return groups


def plot(groups):
    fonts = Path(os.getenv("PLEX_FONTS", ROOT / "fonts" / "ibm-plex-sans"))

    def plex(weight):
        return font_manager.FontProperties(fname=str(fonts / f"IBMPlexSans-{weight}.ttf"))

    bg, ink, sub, green, blue = "#151515", "#ffffff", "#cdcdcd", "#65e6c1", "#8dc5ff"
    fig = plt.figure(figsize=(10, 5.8), dpi=180, facecolor=bg)
    ax = fig.add_axes([0.101, 0.187, 0.865, 0.475], facecolor=bg)

    def label(x, y, s, size, col=ink, weight="Medium", align="left"):
        fig.text(
            x, y, s, fontsize=size, fontproperties=plex(weight), color=col, ha=align, va="center"
        )

    label(
        0.047,
        0.925,
        "Players flagged as open get the ball more often at every distance",
        20,
        ink,
        "SemiBold",
    )
    label(
        0.047,
        0.842,
        "Share of snapshots in which the player gets the ball within two seconds",
        14,
        sub,
        "Regular",
    )
    rates = groups["mean"].unstack() * 100
    for flag, name, color, marker, x in [
        (True, "Flagged as open", green, "o", 0.06),
        (False, "Other", blue, "s", 0.555),
    ]:
        n = groups.xs(flag, level="open")["size"].sum()
        ax.scatter(
            x, 0.745, transform=fig.transFigure, s=69, marker=marker, color=color, clip_on=False
        )
        label(x + 0.022, 0.745, f"{name} ({n:,} snapshots)", 12.4, color)
    ax.set(xlim=(-0.53, 5.53), ylim=(-1, 32))
    ax.axis("off")
    for y in range(0, 31, 10):
        ax.axhline(y, color="#3c3c3c" if y else "#666666", lw=0.75)
        ax.text(
            -0.635,
            y,
            f"{y}%",
            ha="right",
            va="center",
            color=sub,
            fontproperties=plex("Regular"),
            fontsize=11,
        )
    for i, (lo, hi) in enumerate(zip(rates[False], rates[True])):
        ax.plot([i, i], [lo, hi], color="#777777", lw=2, zorder=2)
        for val, offset, c, marker in [(lo, -14, blue, "s"), (hi, 14, green, "o")]:
            ax.scatter(i, val, s=85, marker=marker, color=c, edgecolor=bg, lw=1.3, zorder=3)
            ax.annotate(
                f"{val:.1f}%",
                (i, val),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va="center",
                color=c,
                fontproperties=plex("SemiBold"),
                fontsize=12.4,
                bbox=dict(facecolor=bg, edgecolor="none", pad=1.5),
            )
        ax.text(
            i,
            -3.62,
            f"{6+2*i}–{8+2*i}" if i < 5 else "16+",
            color=ink,
            ha="center",
            va="center",
            fontsize=12.5,
            fontproperties=plex("Medium"),
        )
    label(0.533, 0.063, "Distance to nearest defender (ft)", 13, sub, "Medium", "center")
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE)
    plt.close(fig)


if __name__ == "__main__":
    data = get_data()
    data.to_csv(m.OUT_DIR / "ball_arrival_by_distance.csv")
    plot(data)
    print(f"Saved {FIGURE}")

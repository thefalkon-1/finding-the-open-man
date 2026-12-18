# Appendix — Finding the Open Man

*Supplementary technical notes for [README.md](README.md). The main README and three-minute video are self-contained without this appendix.*

---

## 1. Fitted Parameters & Transition Matrices (10-Fold LOGO Averages)

All values below are averaged across the 10 leave-one-game-out (LOGO) fits produced by `scripts/02_franks_baseline.py` and `scripts/03_fit_shell_spots.py` (full per-fold values are saved in `outputs/02_franks_baseline/franks_logo_fold_params.csv` and `outputs/03_shell_spots/shell6_logo_fold_params.csv`).

### Expected-Position Weights

| Model | Regime | Player ($\gamma_O$) | Ball ($\gamma_B$) | Rim / Anchor ($\gamma_H$ or $\gamma_A$) |
| :---- | :---- | ----: | ----: | ----: |
| **Franks baseline** | Fixed weights | `0.648` | `0.134` | `0.219` |
| **Six-state model** | Player near ball ($w_{tk}$) | `0.720` | `0.092` | `0.188` |
| **Six-state model** | Ball near paint ($(1 - w_{tk}) v_t$) | `0.500` | `0.145` | `0.355` |
| **Six-state model** | Ball on perimeter ($(1 - w_{tk})(1 - v_t)$) | `0.670` | `0.060` | `0.270` |

### Gaussian Emission Spreads & Sixth "Guarding Nobody" State

| Parameter | Mean across 10 folds | Range across 10 folds |
| :---- | ----: | ----: |
| Franks circular spread ($\sigma$) | `2.79 ft` | `2.76–2.81 ft` |
| Six-state radial spread ($\sigma_{\text{rad}}$, player–rim axis) | `2.51 ft` | `2.49–2.54 ft` |
| Six-state lateral spread ($\sigma_{\text{tan}}$, perpendicular axis) | `1.77 ft` | `1.75–1.78 ft` |
| Six-state initial "nobody" probability ($\pi_N$) | `10.4%` | `10.0%–10.7%` |
| Six-state mean training posterior in "nobody" state | `5.9%` | `5.7%–6.0%` |

### Per-Frame Matchup Transition Matrices (% per frame at 25 Hz)

Rows are the current state and columns are the next state (`1–5` = offensive players, `N` = uniform "nobody" state).

**Franks baseline (5-state):**

| From / To | 1 | 2 | 3 | 4 | 5 |
| :---- | ----: | ----: | ----: | ----: | ----: |
| **1** | **99.499** | 0.125 | 0.125 | 0.125 | 0.125 |
| **2** | 0.125 | **99.499** | 0.125 | 0.125 | 0.125 |
| **3** | 0.125 | 0.125 | **99.499** | 0.125 | 0.125 |
| **4** | 0.125 | 0.125 | 0.125 | **99.499** | 0.125 |
| **5** | 0.125 | 0.125 | 0.125 | 0.125 | **99.499** |

**Six-state model (5 players + "nobody"):**

| From / To | 1 | 2 | 3 | 4 | 5 | N |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: |
| **1** | **99.508** | 0.084 | 0.084 | 0.084 | 0.084 | 0.156 |
| **2** | 0.084 | **99.508** | 0.084 | 0.084 | 0.084 | 0.156 |
| **3** | 0.084 | 0.084 | **99.508** | 0.084 | 0.084 | 0.156 |
| **4** | 0.084 | 0.084 | 0.084 | **99.508** | 0.084 | 0.156 |
| **5** | 0.084 | 0.084 | 0.084 | 0.084 | **99.508** | 0.156 |
| **N** | 0.541 | 0.541 | 0.541 | 0.541 | 0.541 | **97.295** |

---

## 2. More Details on Hand-Set Numbers

### Six-State Expected Position Model (`03_fit_shell_spots.py`)

- **15 feet** (attacker-to-ball proximity scale in $w_{tk}$): Hand-set proximity scale reflecting a common basketball spacing principle.
- **22.15 feet** (ball-to-hoop depth scale in $v_t$): FIBA three-point line distance

### Openness Definition (`04_spot_attention.py`, `05_open_man_analysis.py`)

- **0.50** (defensive attention cutoff $\tau_A$): Half a defender's worth of attention
- **27.5 feet** is the maximum distance from the rim, based on the 95th percentile of three-point shot distances in the retained half-court chances.
- **6 feet** from the ball is the minimum separation used to identify off-ball players.
- **6 feet** (minimum distance from the nearest defender): "Wide open" threshold [NBA Shooting Dashboard](https://www.nba.com/stats/players/shots-closest-defender-10)

---

## 3. Formulas

### Franks et al. (2015) Baseline

Expected position of a defender guarding offensive player $k$ at frame $t$:

$$
\mu_{tk} = \gamma_O O_{tk} + \gamma_B B_t + \gamma_H H, \qquad \gamma_O + \gamma_B + \gamma_H = 1, \quad \gamma_O, \gamma_B, \gamma_H \ge 0
$$

### Six-State Shell Model

**1. Expected defender position** (using lagged positions $s = t - 8$, clamped at segment start):

$$
\mu_{tk} = \gamma_{O,tk} O_{sk} + \gamma_{B,tk} B_s + \gamma_{A,tk} A, \qquad \gamma_{O,tk} + \gamma_{B,tk} + \gamma_{A,tk} = 1, \quad \gamma_{O,tk}, \gamma_{B,tk}, \gamma_{A,tk} \ge 0
$$

**2. Adaptive three-regime weight blend:**

$$
\gamma_{tk} = w_{tk}\,\gamma^{\text{near}} + (1 - w_{tk})\Bigl[v_t\,\gamma^{\text{paint}} + (1 - v_t)\,\gamma^{\text{perimeter}}\Bigr]
$$

**3. Proximity gate functions** (distances in feet at frame $s$):

$$
w_{tk} = \exp\!\left[-\frac{\lVert O_{sk} - B_s \rVert^2}{2(15)^2}\right], \qquad v_t = \exp\!\left[-\frac{\lVert B_s - H \rVert^2}{2(22.15)^2}\right]
$$

*Notation:* $O_{tk}$ = position of offensive player $k$ at frame $t$; $B_t$ = ball position at frame $t$; $H = (-40.75, 0)$ = hoop center; $A = H + (2, 0)$ = anchor 2 ft in front of the rim; $s = t - 8$ (0.32 s earlier at 25 Hz); $\gamma^{\text{near}}, \gamma^{\text{paint}}, \gamma^{\text{perimeter}}$ = learned 3-element simplex weight vectors for near-ball, ball-in-paint, and ball-on-perimeter defense.

### Defensive Attention

Let $D_{tj}$ denote defender $j$'s actual position and $\mu_{tk}$ the expected position of a defender guarding offensive player $k$. Let $r_{tjk}$ and $l_{tjk}$ be the components of $D_{tj}-\mu_{tk}$ along and perpendicular to the lagged offensive player-to-hoop axis.

The positional likelihood is

$$
L_{tjk} = \frac{1}{2\pi\sigma_r\sigma_l} \exp\left[ -\frac{1}{2} \left( \frac{r_{tjk}^2}{\sigma_r^2} + \frac{l_{tjk}^2}{\sigma_l^2} \right) \right].
$$

Each defender's attention share is

$$
s_{tjk} = \frac{L_{tjk}} {\sum_{m=1}^{5} L_{tjm}}.
$$

An offensive player's total defensive attention is

$$
A_{tk}=\sum_{j=1}^{5}s_{tjk}, \qquad \sum_{k=1}^{5}A_{tk}=5.
$$

Each defender splits one unit of attention among the five offensive players. The calculation uses the fitted positional distributions and excludes the sixth state and HMM assignment history.

---

## 4. Further Limitations

- The main limitation of this research is the lack of hand-tracked, ground-truth "open" labels to check the open man indicator against. Without that comparison, the open man indicator may be overly conservative (missing openings that do occur) or too aggressive (flagging openings that don't exist). For example, the indicator requires an offensive player to be no closer than six feet from the nearest defender and the ball. This may obscure openings that actually happen in the paint and closer to the rim, where a player may be open but has a nearest defender within four or five feet. On the other hand, players may be flagged as "open" during scramble situations after an offensive rebound even if they aren't open. As such, the open man indicator metric should be read as defined: a continuous stretch where a player receives less than half a defender's worth of attention and meets the prescribed distance and duration thresholds. Those thresholds may be adjusted to change the sensitivity of the indicator.
- While the research does quantify how often open players receive the ball and the rate of openings produced by given actions, caution is warranted when interpreting the inverse of those statements, such as *offenses didn't find the open man 73.4% of the time*. Why? This research doesn't quantify where it was *feasible* to get the open man the ball; passing lanes may be obstructed, and certain cross-court passes may be borderline impossible. This research also doesn't quantify whether passing to the open man is a good decision for a possession's expected value. As such, it's better to avoid reading "the open man *didn't* get the ball" solely as missed opportunities.

---

## 5. Implementation Details

### Data Preparation

Of the 2,055 chances across ten games, 1,514 met the initial criteria and 1,501 contributed at least one frame to the analysis. For each usable, non-transition chance, [`01_prepare_data.py`](scripts/01_prepare_data.py) starts at the first frontcourt frame and stops before the first shot release, turnover, foul, or end of the chance, whichever comes first. Each chance must have a known direction of play, five players listed for each team and a valid frame interval.

| Filtering step | Frames remaining |
| :---- | ----: |
| Eligible frontcourt sequences | 308,883 |
| Clock running, ball tracked and all ten players matched to the listed lineups | 306,536 |
| Ball and all ten players in the offensive half | 291,633 |

For teams attacking the right basket, the script rotates the court 180° so every offense attacks the same basket. It records the counts for each game in `data_processed/halfcourt_funnel.csv`.

### Identifying Continuous Openings

A player may briefly fall outside the openness criteria as defenders move or his attention score fluctuates around 0.50. To avoid counting a single opening multiple times, interruptions of up to five frames (0.20 seconds) are treated as part of the same opening before applying the 10-frame minimum.

Of the 1,475 openings, 1,474 contained at least 10 consecutive qualifying frames. In the sole exception, the nearest defender came less than 0.2 inches inside the six-foot threshold for two frames. Requiring 10 uninterrupted qualifying frames yields similar results (1,483 openings and an adjusted expected-points difference of +0.177).

### Ball Arrival and Completed Passes

In [`05_open_man_analysis.py`](scripts/05_open_man_analysis.py), `_ball_reaches_player()` counts a player as reached if he receives a completed pass or the ball comes within 3.5 feet of him in the next two seconds. The second column shows the results if only completed passes over the same two seconds were counted.

| Metric | Current ball-arrival definition | Completed passes only |
| :---- | ----: | ----: |
| Clean openings | 1,475 | 1,475 |
| Open player reached | 393 | 359 |
| Open player reached within 2s | 26.6% | 24.3% |
| Adjusted ball-arrival difference | +8.17 pp | +6.64 pp |
| 95% CI | 5.48–10.86 | 4.03–9.25 |
| Adjusted expected-points difference | +0.171 | +0.184 |

### Expected Points

The analysis values the first shot of each chance by multiplying its point value (two or three) by SkillCorner’s estimated make probability (`shotQuality`). Each free throw adds 0.765 expected points, based on the sample’s free-throw percentage (329 of 430). Turnovers are worth zero. The analysis excludes chances without a measurable outcome.

The unadjusted comparison counts each of the 789 chances once. A chance counts as reached if the ball reaches at least one open player within two seconds of the model confirming his opening.

The adjusted comparison uses the 1,337 openings in those 789 chances. Each opening has its own ball-arrival result. Openings in the same chance share the same expected-points outcome, so the analysis clusters standard errors by chance.

---

## 6. Scoring new SkillCorner games

Running `bash run.sh` saves a model fitted on all ten games to `outputs/03_shell_spots/shell6_full_params.npz`. [`score_games.py`](scripts/score_games.py) uses this fit without retraining. Scores for a game in the original sample may differ from the leave-one-game-out results in the README.

To try the scorer on the Barcelona–Gran Canaria game from the introduction, run this command from the project root.

```sh
.venv/bin/python scripts/score_games.py --games 188630
```

For new games, replace the example IDs and point `--matches-dir` to the folder containing one subfolder per game ID.

```sh
.venv/bin/python scripts/score_games.py --games 111111 222222 --matches-dir /path/to/data/matches
```

Each `<game_id>/` folder should contain `<game_id>_game_data.json`, `<game_id>_dynamic_events.json` and `<game_id>_tracking_data.jsonl` or its compressed `.jsonl.gz` equivalent.

The scorer writes two types of files to `outputs/scored_games/` by default.

- `openings.csv` lists each opening's player, chance, start and end frames, duration, attention and shot clock. It includes openings before the timing and pass-in-flight exclusions used in the README.
- `attention_<game_id>.parquet` gives each offensive player's attention score for every retained frame. The `below_threshold_and_spaced` flag checks only that frame. Use `openings.csv` for openings that meet the duration requirement.

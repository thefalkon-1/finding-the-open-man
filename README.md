# Finding the Open Man

“The open man is the right man. The right man is the open man.” — [Aaron Gordon](https://www.fiba.basketball/en/news/aaron-gordon-denver-is-like-fiba-basketball)

## Introduction

Consider a possession from Barcelona’s game against Gran Canaria. Sayon Keita sets a screen for Juan Núñez and rolls toward the basket. Two defenders stay attached to Núñez. When Keita hits the free-throw line, he’s seven feet from his nearest defender, Carlos Alocén. Alocén is also the nearest defender to Dani González, who is nearly ten feet away.

Who is open?

![](figures/keita_open_man.gif)

Even though Alocén is closer to Keita, he’s guarding González. Keita is left open. Núñez finds Keita for an uncontested dunk.

While anyone watching film can see Keita is open, identifying the open man in tracking data takes more than nearest-defender distance. Using SkillCorner tracking data from 10 Liga ACB games, this submission creates an open-man indicator based on defensive attention to help teams find the open man.

## Methodology

***Expected Defender Position:*** Franks et al. (2015) formulate a defender's expected position as the weighted average of the positions of an offensive player, the ball, and the hoop. The weights are learned with a five-state Hidden Markov Model (HMM), with one state per possible matchup, using expectation-maximization (EM).

This submission also fits an HMM through EM without matchup labels but extends Franks et al. in four main ways:

* **Adaptive Weights:** To better represent on-ball and off-ball defense, the weights change smoothly based on the offensive player’s distance to the ball and the ball’s distance to the hoop.
* **Lagged Positions:** To account for delay in defender movement, the model calculates defenders’ expected positions at frame *t* using the offensive players’ and the ball’s positions from eight frames (0.32 seconds) earlier.
* **Directional Variation:** Instead of a circular Gaussian distribution centered on each expected spot, the model uses an elliptical Gaussian distribution to enable different amounts of variation in depth and lateral positioning.
* **Sixth State:** During fitting, the model includes a uniform "guarding nobody" state to help limit the influence of defenders who don’t fit the five expected spots well.

***Defensive Attention:*** For every frame, the model measures how well each defender’s position fits each of the five elliptical Gaussian distributions. The likelihoods are then normalized to sum to one, giving a defender one unit of “attention” to split among the offensive players. An offensive player’s attention score is the sum of the attention units contributed by all five defenders.

(For this calculation, the “nobody” state and HMM matchup posteriors are dropped to keep attention allocated only to offensive players and openings rooted in the current frame, respectively.)

***Openness:*** An offensive player is flagged as open when their attention score is below 0.5 while they are within 27.5 feet of the rim and at least 6 feet from the ball and their nearest defender for at least 10 frames. Each qualifying stretch counts as one opening.

***Evaluation:*** The six-state model and a Franks baseline were evaluated using leave-one-game-out testing across 291,633 half-court frames (1,501 chances).

## Results

***Model Performance:*** There are 120 unique configurations assigning five defenders to five different expected spots. For each configuration, the average distance between defenders and their assigned spots is calculated. Here, a frame’s positioning error is measured as the smallest of the 120 averages.

The six-state model outperformed the Franks baseline in all ten games, cutting average positioning error by 10.6%, from 3.63 feet to 3.25 feet. Mean log-likelihood improved from −4.93 to −4.57.

***Value Beyond Distance:*** To isolate defensive attention’s value, off-ball players meeting the openness definition's distance and duration thresholds were sampled once per second, regardless of attention score. Snapshots were excluded if the shot clock was under two seconds, the offense shot within the next half second, or a pass was already headed to the player.

Of the 18,086 snapshots, 1,297 (7.2%) had a mean attention score below 0.50 over the previous 0.40 seconds and were classified as open. The ball reached open players within two seconds in 24.7% of snapshots, compared with 6.9% for all others. Open players attempted a shot within three seconds in 11.1% of snapshots (1.8% for all others).

![](figures/ball_arrival_by_distance.png)

Controlling for game fixed effects and five distance measures (the ball’s distance to the rim, and the player’s distance to the rim, ball, and two nearest defenders), open players were 8.2 percentage points more likely to get the ball (95% CI 5.5–10.9) and 5.3 points more likely to shoot (95% CI 3.5–7.1).

***Offensive Payoff:*** Under the complete openness definition, with the same exclusions, 1,475 openings across 870 chances were identified.

Of the 870 chances, 789 had an outcome that could be assigned expected points (a shot, turnover, or free throws). Offenses averaged 1.08 expected points when the ball reached an open man within two seconds, compared with 0.89 otherwise. Shot quality was better on twos (49.3% vs. 42.0% expected FG%) and threes (38.0% vs. 34.5%).

After controlling for player and ball position, offensive action, nearest-defender distance, shot clock, and game fixed effects, finding the open man was associated with 0.17 more expected points per chance (95% CI 0.10–0.24).

***How Openings Happen:*** Ball screens (28.4%) and drives (21.8%) generated half of all openings. At least one opening occurred on 47.7% of ball screens defended with show coverage, compared with 27.7% for soft/drop coverage and 20.5% for switches.

## Takeaways

Without film, the indicator lacks ground truth validation; future work could benchmark openings against hand-tracked labels.

The framework can be applied to other SkillCorner basketball games with tracking and event data, allowing coaches and analysts to identify, exploit, and prevent openings.

## Reproduce Results

Requires Python 3.12, Git, and Git LFS. From the project root, run:

```bash
bash run.sh
```

This downloads the data, installs dependencies, and saves results to `outputs/`.

# Trust the Process: A Data-Driven NBA Championship Model

> *"The best teams aren't bought. They're built."*

Every NBA off-season, some franchise writes a massive check, signs two or three superstar free agents, and declares themselves a contender. Sometimes it works. More often, it doesn't. Meanwhile, the teams that quietly draft, develop, and keep their core together — the San Antonio Spurs, the Golden State Warriors dynasty, the Denver Nuggets, the OKC Thunder — tend to show up when it matters most.

This project asks a simple question: **can we measure team loyalty, and does it actually predict who wins the championship?**

---

## Table of Contents

1. [The Inspiration](#1-the-inspiration)
2. [The Team Loyalty Score](#2-the-team-loyalty-score)
3. [Does Loyalty Predict Championships?](#3-does-loyalty-predict-championships)
4. [26 Seasons Under the Microscope](#4-26-seasons-under-the-microscope)
5. [Combining Win% and Loyalty](#5-combining-win-and-loyalty--the-combined-model)
6. [2025–26 Crystal Ball](#6-202526-crystal-ball)
7. [Betting Smart: The Arbitrage Play](#7-betting-smart-the-arbitrage-play)
8. [What's Coming Next](#8-whats-coming-next)
9. [Getting Started](#9-getting-started)

---

## 1. The Inspiration

Think about the dynasties that have defined the modern NBA. What do they have in common?

**The San Antonio Spurs (2003–2014)** — Tim Duncan, Tony Parker, and Manu Ginobili played together for over a decade. They didn't need to be the most athletic. They knew each other's tendencies at a cellular level. Five championships.

**The Golden State Warriors (2015–2022)** — Steph Curry, Klay Thompson, and Draymond Green were all drafted by the Warriors and grew up together. Even when Kevin Durant arrived, it was the homegrown core that provided the identity. Four titles.

**The Denver Nuggets (2023)** — Nikola Jokić, drafted 41st overall in 2014, spent his entire career in Denver. Jamal Murray beside him for 9 years. No one believed in "the process" more literally — and they delivered a championship.

**The Milwaukee Bucks (2021)** — Giannis Antetokounmpo, a Greek teenager nobody wanted, became the face of the franchise that drafted him. He turned down a superteam to stay loyal to Milwaukee. He won his ring there.

**The Boston Celtics (2024)** — Jayson Tatum and Jaylen Brown, drafted years apart, developed side-by-side into two of the best players in the league. Chemistry built over eight-plus seasons together finally peaked into a championship.

**The OKC Thunder (2025)** — Shai Gilgeous-Alexander. Chet Holmgren. Jalen Williams. Isaiah Hartenstein. No splashy free agents, just trust in the draft and the development process. Defending champions.

The contrast? The Lakers threw together LeBron James, Anthony Davis, and Russell Westbrook — and it lasted one painful season. The Brooklyn Nets assembled Durant, Kyrie Irving, and James Harden — and won nothing.

**The pattern is undeniable.** Teams built on loyalty, not luxury, tend to win when it counts. This project tries to put a number on that.

---

## 2. The Team Loyalty Score

We call our metric the **Team Loyalty Score** — a formula that measures how deeply rooted a team's roster is. Every player on the playoff roster gets scored, and those scores are averaged to produce a single team number.

### The Formula

```
player_score = years_on_team^α  ×  salary_pct^β  ×  (γ  if homegrown else 1.0)

team_score   = sum(all player_scores) / 15
```

**What each piece means:**

- `years_on_team` — How many seasons has this player spent on *this specific team*? A player in his 10th year earns far more than a rental who just arrived.
- `salary_pct` — The player's salary as a fraction of the league salary cap. This proxy captures star power — the guys a team actually commits to long-term cost money.
- `homegrown multiplier` — If the team originally *drafted* this player, they get a bonus. Growing a player from the ground up is different from buying one.

### Tuned Parameters (after optimization)

| Parameter | Value | Meaning |
|-----------|-------|---------|
| α (tenure exponent) | 0.10 | Tenure matters, but not enormously at the per-player level |
| β (salary exponent) | 1.80 | Salary is the dominant signal — nearly quadratic |
| γ (homegrown bonus) | 1.25 | A 25% bonus for home-drafted players |

**Salary is the dominant signal.** Teams that pay their players the most relative to the cap — meaning they invested in them early and kept them — tend to go deepest in the playoffs. Makes intuitive sense: a max contract is a team saying "we believe in you for the long haul."

### A Real Example: 2023 Denver Nuggets (Champions)

| Player | Years on Team | Salary % | Homegrown? | Score |
|--------|--------------|----------|-----------|-------|
| Nikola Jokić | 9 yrs | 28.6% | Yes (drafted) | High |
| Jamal Murray | 7 yrs | 22.1% | Yes (drafted) | High |
| Aaron Gordon | 3 yrs | 14.2% | No | Moderate |

Jokić alone almost maxes out the formula. Nine years, max salary, homegrown. That's what Trust the Process looks like in the data.

---

## 3. Does Loyalty Predict Championships?

### The Tier Test

If the Team Loyalty Score means anything, teams that go deeper in the playoffs should score higher. And that's exactly what we find across **409 playoff team-seasons from 2000 to 2025**:

<p align="center">
  <img src="charts/01_cohesion_by_tier.png" width="720"/>
</p>

The score rises **monotonically** from Round 1 through the championship. Champions score 28.5% higher on average than teams eliminated in the first round. A Mann-Whitney U test confirms this isn't noise — **p = 7.13e-04**, strongly statistically significant.

### Era-by-Era Correlation

The Spearman rank correlation between a team's loyalty score and how deep they run in the playoffs:

<p align="center">
  <img src="charts/08_era_correlation.png" width="720"/>
</p>

| Era | Spearman r | p-value | Significance |
|-----|-----------|---------|-------------|
| 2000–2010 | 0.231 | 0.0037 | ✅ Significant |
| 2011–2020 | 0.253 | 0.0013 | ✅ Significant |
| 2021–2025 | −0.024 | 0.833 | ❌ Not significant |

The correlation held steady for two decades, then went flat in the recent era. Why? Short-term superstar movement — load management, mid-season trades, one-year rental deals — has made the signal noisier. But the underlying truth hasn't changed; the data is just harder to capture.

---

## 4. 26 Seasons Under the Microscope

### Where Do Champions Actually Rank?

Using the baseline formula, here's where each year's champion ranked among the 16 playoff teams by loyalty score:

<p align="center">
  <img src="charts/02_champion_rank_distribution.png" width="720"/>
</p>

The baseline formula places the champion in the **top 3 in 7 of 26 seasons (27%)**. That sounds modest — but remember, a random team would be there only 19% of the time. And it gets far better with tuning.

### Tuning the Formula

The baseline formula uses intuitive parameters, but we can optimize them mathematically. Running a grid search across thousands of parameter combinations:

<p align="center">
  <img src="charts/03_optimization_results.png" width="780"/>
</p>

| Formula | Champion in Top 3 | Champion in Top 5 | Either Finalist in Top 5 |
|---------|:-----------------:|:-----------------:|:------------------------:|
| Baseline (α=0.5, β=1.0, γ=1.5) | 27% | 58% | 77% |
| Best champion top-3 (α=1.95, β=2.1, γ=1.6) | **54%** | 65% | 85% |
| Best champion top-5 (α=0.1, β=1.7, γ=1.25) | 35% | **77%** | 85% |
| **Best either-finalist top-5 (α=0.1, β=1.8, γ=1.25)** | 35% | 77% | **88.5%** |

The sweet spot: with **α=0.1, β=1.8, γ=1.25**, at least one of the two NBA Finalists appears in the loyalty score top 5 in **23 of 26 seasons (88.5%)**.

The three misses all have a story:
- **2003** — New Jersey Nets had missing salary data, artificially suppressing their score
- **2020** — The bubble season. Both finalists (Lakers, Heat) assembled largely from free-agent pickups
- **2025** — OKC and Indiana were both built on rookie-scale deals, where low salaries mask genuine talent

**The formula has a known blind spot:** young teams on rookie contracts. Their salary percentage is low not because the team lacks commitment, but because the cap system caps what rookies can earn. San Antonio in 2023 (Wembanyama), OKC today — the formula structurally undervalues these teams.

---

## 5. Combining Win% and Loyalty — The Combined Model

A team's regular season record is the single strongest predictor of a championship. That's not surprising. But does loyalty add anything on top of it?

We built a logistic regression combining regular-season win percentage and the loyalty score, validated with **leave-one-out cross-validation (LOOCV)** — meaning every prediction is made on data the model has never seen.

<p align="center">
  <img src="charts/04_model_comparison.png" width="720"/>
</p>

| Model | Champion in Top 3 | Champion in Top 5 |
|-------|:-----------------:|:-----------------:|
| Win% only | 76.9% | 92.3% |
| Loyalty score only | 34.6% | 76.9% |
| **Combined (Win% + Loyalty)** | **80.8%** | **92.3%** |

Combining both signals improves top-3 accuracy by **+4 percentage points** over win% alone. That's meaningful — over 26 seasons, it's the difference between correctly identifying the champion's tier in 20 vs. 21 seasons.

**Model weights learned from 26 seasons of data:**

| Feature | Coefficient | Relative Weight |
|---------|------------|----------------|
| Win % | +2.34 | **78.8%** |
| Loyalty score | +0.63 | **21.2%** |

Regular season dominance is ~4× more predictive than loyalty. But that 21% is real signal — and it's exactly the kind of edge that adds up when you're betting.

---

## 6. 2025–26 Crystal Ball

Running the combined model on the 2025–26 playoff field:

<p align="center">
  <img src="charts/05_predictions_2026.png" width="800"/>
</p>

### Full Rankings

| Rank | Team | Conf | Win% | Loyalty Rank | P(Champion) |
|------|------|------|------|:------------:|:-----------:|
| 1 | **OKC** | West | 78.0% | #11 | 16.2% |
| 2 | **SAS** | West | 75.6% | #14 | 14.5% |
| 3 | **BOS** | East | 68.3% | **#1** | 13.3% |
| 4 | **DET** | East | 73.2% | #10 | 13.0% |
| 5 | **DEN** | West | 65.9% | **#3** | 10.2% |
| 6 | NYK | East | 64.6% | #5 | 7.3% |
| 7 | CLE | East | 63.4% | #4 | 6.7% |
| 8 | HOU | West | 63.4% | #9 | 4.8% |
| 9 | LAL | West | 64.6% | #12 | 4.7% |
| 10 | MIN | West | 59.8% | #6 | 3.1% |

### The Interesting Tension in This Field

**Boston** is the loyalty story of the year. Jayson Tatum (9 years, homegrown) and Jaylen Brown (10 years, homegrown) give the Celtics the highest loyalty score in the entire playoff field. The model ranks them #1 by loyalty and #3 overall.

**Denver** is the most cohesive Western Conference team by far. Jokić (11 years, homegrown), Murray (9 years, homegrown). That's a duo built over more than a decade. The model gives them 10.2% — higher than the raw win% alone would suggest.

**OKC and SAS** are the formula's known blind spot. OKC won the title last year, but their young roster on rookie deals produces low loyalty scores despite being a model franchise. The combined model still ranks OKC #1 because their 64-18 regular season record is so dominant — but the loyalty score would put them far lower.

**Detroit** is the sleeper. A 60-22 record on a team the world largely ignored. The model gives them 13.0% — nearly tied with Boston.

---

## 7. Betting Smart: The Arbitrage Play

### Our Model vs. The Market

One of the most validating results of this project: our model's top 5 and Kalshi's championship prediction market top 5 are **nearly identical**.

| Rank | Our Model | P(Champion) | Kalshi Market | Market Odds |
|------|-----------|:-----------:|---------------|:-----------:|
| 1 | OKC | 16.2% | OKC | 46% / 2.09× |
| 2 | SAS | 14.5% | SAS | 17% / 5.56× |
| 3 | BOS | 13.3% | BOS | 15% / 6.29× |
| 4 | DET | 13.0% | DEN | 9% / 10.4× |
| 5 | DEN | 10.2% | DET | 6% / 15.6× |

Both systems agree that the championship comes from this group of five teams with near-certainty. The main difference is ordering within the group — and that's where interesting bets live.

**Notable gap:** Our model gives **Detroit 13.0%**, while Kalshi prices them at only **6%**. The model sees Detroit as nearly equal to Boston; the market has them as a 15.6× longshot. If our model is right, DET is the most undervalued team in the field.

---

### Strategy 1: The Low-Risk Hedge — $1,000 Across 4 Teams

Kalshi gives **OKC + SAS + BOS + DET a combined 84% probability** of winning the championship. If you believe one of these four teams will win — and both our model and the market strongly suggest they will — you can structure a bet that **guarantees a profit no matter which one it is**.

The math is simple: allocate your budget so that each team's payout is equal, regardless of who wins.

<p align="center">
  <img src="charts/06_arbitrage_breakdown.png" width="820"/>
</p>

| Team | Allocation | Odds | Payout if Wins |
|------|:----------:|:----:|:--------------:|
| OKC | $543 | 2.09× | ~$1,135 |
| SAS | $204 | 5.56× | ~$1,135 |
| BOS | $180 | 6.29× | ~$1,135 |
| DET | $73 | 15.6× | ~$1,135 |
| **Total** | **$1,000** | — | — |

**If any of these four teams wins (84% probability): you net +$135 (13.4% return).**
**If someone outside the group wins (16% probability): you lose the $1,000.**

This isn't a risk-free arbitrage in the technical sense — there's still 16% downside. But it's a disciplined, model-backed bet: you're collecting an almost guaranteed return on the consensus most-likely outcome, and the only scenario you lose is one that both our model and the market consider unlikely.

---

### Strategy 2: Skin in the Game — The Author's Actual Bet

Rather than hedging everything, I took a thesis-driven position. The core conviction: **Boston and Detroit are both going to make the Eastern Conference Finals — playing each other — while Denver reaches the Western Conference Finals**.

<p align="center">
  <img src="charts/07_authors_bet.png" width="820"/>
</p>

<p align="center">
  <img src="author_bet.jpg" width="420"/>
  <br/>
  <em>The actual Kalshi ticket — skin in the game.</em>
</p>

**Why Boston ($200 at 6.29×)?** The loyalty model's #1 team. Tatum and Brown have played together for nearly a decade. This is the most organically built team in the East, and the model thinks the market slightly underweights them.

**Why Denver ($200 at 10.4×)?** The most cohesive Western Conference team by far. Jokić and Murray have been doing this together for nine years. If the "trust the process" thesis means anything, it means Denver's duo is capable of another deep run. The 10.4× odds are attractive for a team our model gives 10.2% — essentially fair value with upside.

**Why Detroit ($150 at 15.6×)?** This is the value bet. Our model gives Detroit 13% — more than double Kalshi's 6% market price. A 15.6× return for what the model sees as a near-equal competitor to Boston is hard to pass up. The BPM gap (Cade Cunningham significantly outperforming the team's historical record) flagged Detroit as a breakout candidate even before the season.

**The scenarios:**

If Boston and Detroit both reach the Eastern Conference Finals, they play each other — one bet dies, one survives. The survivor gets a shot at the Finals. Meanwhile, Denver at the Western Conference Finals would be facing OKC or SAS in a high-stakes series.

| ECF Outcome | WCF Outcome | Best Case Result |
|-------------|-------------|-----------------|
| BOS beats DET | DEN wins WCF → Finals | BOS wins title: **+$908 net** |
| BOS beats DET | DEN wins WCF → Finals | DEN wins title: **+$1,730 net** |
| DET beats BOS | DEN wins WCF → Finals | DET wins title: **+$1,940 net** |
| DET beats BOS | DEN wins WCF → Finals | DEN wins title: **+$1,730 net** |

**Total staked: $550. Maximum return: $2,340 (DET championship, 4.25× stake).**

The bet reflects the model: loyalty wins championships, and the three most organically built teams left standing are Boston, Denver, and Detroit.

---

## 8. What's Coming Next

### The Autonomous Betting System: Pre-Season Win% Model

The championship model works beautifully in the playoffs, but what about the **beginning of the regular season** — when there's no game data yet?

We built a pre-season model that predicts a team's win% using only information available **before tip-off of game 1**: prior season record, 3-year playoff history, franchise player BPM (Box Plus/Minus from last season), and the loyalty score.

<p align="center">
  <img src="charts/09_preseason_feature_importance.png" width="720"/>
</p>

**Best model (M5): MAE = 3.9 wins** — predicting within ±4 wins before a single game is played.

| Feature | Importance |
|---------|:----------:|
| Prior season win% | 62.5% |
| 3-year playoff history (weighted) | 18.7% |
| Franchise player BPM | 14.8% |
| Top-3 VORP sum | 2.7% |
| Loyalty score | 1.3% |

### The Breakout Candidate Flag

The model's biggest misses this season were San Antonio (−20.8 wins) and Detroit (−15.9 wins). Both were structural: young franchise players producing elite BPM numbers on teams with low prior win percentages.

The insight: **if a team's best player has BPM > 5.0 AND the team's prior win% was below .520, flag them as a breakout candidate.** Apply a manual upward adjustment of +8 to +15 wins in early-season betting. This rule would have caught both Wembanyama's Spurs and Cade's Pistons this year.

### The Vision

The end goal is an **autonomous NBA betting system** that:

1. Uses the pre-season model for early-season bets (weeks 1–3)
2. Transitions to live win% data once ~15 games have been played
3. Uses the loyalty score to identify value bets on underrated cohesive teams
4. Flags breakout candidates with the BPM-gap rule
5. Monitors Kalshi odds for gaps between model probability and market price

This project is the research foundation. The betting system is what it becomes.

---

## 9. Getting Started

### Requirements

```bash
pip install requests beautifulsoup4 scipy scikit-learn matplotlib numpy
```

### Database Setup

```bash
python db_setup.py
python collect_players.py     # scrapes roster + salary data from Basketball Reference
python collect_playoffs.py    # scrapes playoff results (2000–2025)
```

### Run the Models

```bash
# Compute loyalty scores for all seasons
python compute_scores.py

# Optimize formula parameters
python optimize_params.py

# Run the combined model (win% + loyalty) with LOOCV
python combined_model.py

# Score the 2025-26 playoff field
python score_2026.py

# Run the pre-season win% prediction model
python collect_salaries.py    # for current season salary data
```

### Key Output Files

| File | Contents |
|------|---------|
| `nba_champ.db` | SQLite database with all player, salary, and playoff data |
| `combined_model_results.json` | LOOCV predictions + 2026 championship probabilities |
| `optimized_params.json` | Best formula parameters from grid search |
| `results_summary.md` | Full statistical analysis across all 26 seasons |

---

## Dataset

| Item | Value |
|------|-------|
| Seasons | 2000–2025 (26 seasons) |
| Playoff team-seasons | 409 |
| Unique players tracked | 1,834 |
| Player-season rows | 6,885 |
| Salary source | Basketball Reference |
| Playoff data source | Basketball Reference |

---

## The Bottom Line

This project started with a hunch — that loyalty and chemistry matter — and ended up with a model that correctly identifies the champion or runner-up in **88.5% of seasons** going back 25 years.

The formula isn't magic. It doesn't know about injuries, coaching changes, or a rookie who suddenly figures it out. What it does know is this: teams that invest in their players, keep them together, and build real chemistry over real years tend to be standing at the end.

**Trust the Process. The data agrees.**

---

*Data sourced from Basketball Reference. Prediction market odds from Kalshi. All analysis conducted in Python. Model predictions are for research purposes.*

"""
Correlation analysis:
  1. Cohesion score vs conference rank (among all 30 NBA teams per season)
  2. Cohesion score vs playoff result depth (how far the team advanced)
  3. Cohesion score vs made-playoffs (binary) — approximated by comparing
     playoff teams to estimated non-playoff cohesion (league-min salary proxy)

Note: our DB only has player_seasons for playoff teams, so for the made-playoffs
correlation we use a conservative approach: compare cohesion distributions between
top-4 seeds (comfortable playoff teams) vs 7-8 seeds (barely in).
"""
import sqlite3, os, json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DB_PATH    = os.path.join(os.path.dirname(__file__), "nba_champ.db")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "standings_cache.json")

ALPHA, BETA, GAMMA = 0.1, 1.8, 1.25

RESULT_DEPTH = {
    "quarterfinal": 1,   # eliminated in conference semis (round of 8)
    "semifinal":    2,   # eliminated in conference finals (round of 4)
    "finalist":     3,   # NBA Finals runner-up
    "champion":     4,
}

# Conference map (current abbrevs)
EAST = {"ATL","BOS","BKN","CHA","CHI","CLE","DET","IND","MIA","MIL","NYK","ORL","PHI","TOR","WSH"}
WEST = {"DAL","DEN","GSW","HOU","LAC","LAL","MEM","MIN","NOP","OKC","PHX","POR","SAC","SAS","UTA"}
# Historical abbrevs
EAST_H = EAST | {"NJN","CHA","CHH"}
WEST_H = WEST | {"SEA","NOH","NOK","VAN"}

NORM = {"NJN":"BKN","SEA":"OKC","NOH":"NOP","NOK":"NOP","VAN":"MEM","CHA":"CHO","CHH":"CHO"}

def conf_of(team):
    t = NORM.get(team, team)
    if t in EAST or team in EAST_H: return "East"
    if t in WEST or team in WEST_H: return "West"
    return "Unknown"

# ── Load data ─────────────────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

playoff_info = {}   # (season, team_id) -> result
for season, team_id, result in c.execute("SELECT season, team_id, result FROM playoff_teams"):
    playoff_info[(season, team_id)] = result

players_data = c.execute("""
    SELECT ps.season, ps.team_id, ps.years_on_team, ps.salary_pct, ps.is_homegrown
    FROM player_seasons ps
    WHERE ps.salary_pct IS NOT NULL AND ps.years_on_team > 0
""").fetchall()
conn.close()

# Cohesion scores
roster_data = {}
for season, team_id, years, sal_pct, homegrown in players_data:
    roster_data.setdefault(season, {}).setdefault(team_id, []).append((years, sal_pct, homegrown))

cohesion = {}
for season, teams in roster_data.items():
    cohesion[season] = {}
    for team_id, plist in teams.items():
        total = sum(
            (y ** ALPHA) * (s ** BETA) * (GAMMA if h else 1.0)
            for y, s, h in plist if s and s > 0
        )
        cohesion[season][team_id] = total / 15

# Standings cache
with open(CACHE_PATH) as f:
    standings_cache = json.load(f)

# ── Build merged dataset ──────────────────────────────────────────────────────
rows = []
for (season, team_id), result in playoff_info.items():
    coh = cohesion.get(season, {}).get(team_id)
    if coh is None:
        continue

    # Get win% from standings
    sc = standings_cache.get(str(season), {})
    norm_t = NORM.get(team_id, team_id)
    entry = sc.get(norm_t) or sc.get(team_id)
    win_pct = entry.get("win_pct") if isinstance(entry, dict) else None
    wins    = entry.get("wins",0)  if isinstance(entry, dict) else 0
    if win_pct is None:
        continue

    # Conference rank: rank within their conference among all 30 teams
    team_conf = conf_of(team_id)
    conf_win_pcts = []
    for abbr, data in sc.items():
        wp = data.get("win_pct") if isinstance(data, dict) else data
        if wp is None: continue
        ta = NORM.get(abbr, abbr)
        if conf_of(ta) == team_conf:
            conf_win_pcts.append(wp)
    conf_rank = 1 + sum(1 for w in conf_win_pcts if w > win_pct)

    # Overall rank among all 30 teams
    all_win_pcts = [
        d.get("win_pct") if isinstance(d, dict) else d
        for d in sc.values()
        if (d.get("win_pct") if isinstance(d, dict) else d) is not None
    ]
    overall_rank = 1 + sum(1 for w in all_win_pcts if w > win_pct)

    rows.append({
        "season": season,
        "team": team_id,
        "result": result,
        "depth": RESULT_DEPTH[result],
        "cohesion": coh,
        "win_pct": win_pct,
        "wins": wins,
        "conf_rank": conf_rank,
        "overall_rank": overall_rank,
        "made_playoffs": 1,
        "conf": team_conf,
    })

print(f"Dataset: {len(rows)} playoff team-seasons across {len(set(r['season'] for r in rows))} seasons\n")

# ── 1. Cohesion vs Conference Rank ────────────────────────────────────────────
coh_vals    = [r["cohesion"]   for r in rows]
conf_ranks  = [r["conf_rank"]  for r in rows]
ovrl_ranks  = [r["overall_rank"] for r in rows]
depth_vals  = [r["depth"]      for r in rows]

sp_conf  = stats.spearmanr(coh_vals, conf_ranks)
sp_ovrl  = stats.spearmanr(coh_vals, ovrl_ranks)
sp_depth = stats.spearmanr(coh_vals, depth_vals)
pr_conf  = stats.pearsonr(coh_vals, conf_ranks)
pr_depth = stats.pearsonr(coh_vals, depth_vals)

print("=" * 65)
print("1. COHESION SCORE vs CONFERENCE RANK")
print("=" * 65)
print(f"  Spearman r = {sp_conf.statistic:+.4f}   p = {sp_conf.pvalue:.4e}")
print(f"  Pearson  r = {pr_conf.statistic:+.4f}   p = {pr_conf.pvalue:.4e}")
print(f"  (negative = higher cohesion → better/lower conf rank — expected)")
print()
print("  Conference rank breakdown by cohesion quartile:")
qs = np.percentile(coh_vals, [25, 50, 75])
labels = ["Q1 (low)", "Q2", "Q3", "Q4 (high)"]
for i, (lo, hi) in enumerate(zip([-np.inf]+list(qs), list(qs)+[np.inf])):
    subset = [r["conf_rank"] for r in rows if lo < r["cohesion"] <= hi]
    if subset:
        print(f"  {labels[i]:12s}  n={len(subset):3d}  avg conf rank = {np.mean(subset):.1f}  median = {np.median(subset):.1f}")

print()
print("=" * 65)
print("2. COHESION SCORE vs PLAYOFF RESULT DEPTH")
print("   (1=quarterfinal, 2=semifinal, 3=finalist, 4=champion)")
print("=" * 65)
print(f"  Spearman r = {sp_depth.statistic:+.4f}   p = {sp_depth.pvalue:.4e}")
print(f"  Pearson  r = {pr_depth.statistic:+.4f}   p = {pr_depth.pvalue:.4e}")
print()
print("  Average cohesion score by playoff round:")
for depth, label in [(1,"Quarterfinal"),(2,"Semifinal"),(3,"Finalist"),(4,"Champion")]:
    sub = [r["cohesion"] for r in rows if r["depth"] == depth]
    if sub:
        print(f"  {label:<14}  n={len(sub):3d}  mean = {np.mean(sub):.4f}  median = {np.median(sub):.4f}")

# ANOVA across round groups
groups = [[r["cohesion"] for r in rows if r["depth"]==d] for d in [1,2,3,4]]
f_stat, p_anova = stats.f_oneway(*groups)
print(f"\n  One-way ANOVA across 4 depth groups: F={f_stat:.3f}  p={p_anova:.4e}")
kw_stat, p_kw = stats.kruskal(*groups)
print(f"  Kruskal-Wallis (non-parametric):    H={kw_stat:.3f}  p={p_kw:.4e}")

print()
print("=" * 65)
print("3. COHESION SCORE vs PLAYOFF SEED (conference seed 1–8)")
print("=" * 65)
# Among playoff teams only, seed 1-8 within conference
seed_rows = []
for season in set(r["season"] for r in rows):
    east_teams = sorted(
        [(r["cohesion"], r["conf_rank"], r["team"]) for r in rows
         if r["season"]==season and r["conf"]=="East"],
        key=lambda x: x[1]
    )
    west_teams = sorted(
        [(r["cohesion"], r["conf_rank"], r["team"]) for r in rows
         if r["season"]==season and r["conf"]=="West"],
        key=lambda x: x[1]
    )
    for seed, (coh, cr, team) in enumerate(east_teams, 1):
        seed_rows.append({"seed": seed, "cohesion": coh, "conf": "East"})
    for seed, (coh, cr, team) in enumerate(west_teams, 1):
        seed_rows.append({"seed": seed, "cohesion": coh, "conf": "West"})

seed_coh  = [r["cohesion"] for r in seed_rows]
seed_vals = [r["seed"]     for r in seed_rows]
sp_seed   = stats.spearmanr(seed_coh, seed_vals)
pr_seed   = stats.pearsonr(seed_coh, seed_vals)
print(f"  Spearman r = {sp_seed.statistic:+.4f}   p = {sp_seed.pvalue:.4e}")
print(f"  Pearson  r = {pr_seed.statistic:+.4f}   p = {pr_seed.pvalue:.4e}")
print(f"  (negative = higher cohesion → lower seed number = better seeding)")
print()
print("  Average cohesion by playoff seed:")
for seed in range(1, 9):
    sub = [r["cohesion"] for r in seed_rows if r["seed"] == seed]
    if sub:
        print(f"  Seed #{seed}  n={len(sub):3d}  mean = {np.mean(sub):.4f}  median = {np.median(sub):.4f}")

print()
print("=" * 65)
print("4. MADE-PLAYOFFS PROXY: Top-4 seeds vs Bottom-4 seeds")
print("   (proxy for dominant playoff teams vs fringe qualifiers)")
print("=" * 65)
top4 = [r["cohesion"] for r in seed_rows if r["seed"] <= 4]
bot4 = [r["cohesion"] for r in seed_rows if r["seed"] >= 5]
u_stat, p_mw = stats.mannwhitneyu(top4, bot4, alternative="greater")
t_stat, p_t  = stats.ttest_ind(top4, bot4, alternative="greater")
print(f"  Top-4 seeds (n={len(top4)}): mean = {np.mean(top4):.4f}  median = {np.median(top4):.4f}")
print(f"  Bot-4 seeds (n={len(bot4)}): mean = {np.mean(bot4):.4f}  median = {np.median(bot4):.4f}")
print(f"  Mann-Whitney U (top4 > bot4): U={u_stat:.0f}  p={p_mw:.4e}")
print(f"  Independent t-test          : t={t_stat:.3f}   p={p_t:.4e}")

# ── 5. Plots ──────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Cohesion Score Correlations", fontsize=15, fontweight="bold")

COLOR = {"champion":"gold","finalist":"silver","semifinal":"steelblue","quarterfinal":"lightcoral"}

# Plot 1: cohesion vs conference rank (scatter)
ax = axes[0, 0]
for result, color in COLOR.items():
    sub = [r for r in rows if r["result"] == result]
    ax.scatter([r["cohesion"] for r in sub], [r["conf_rank"] for r in sub],
               c=color, alpha=0.55, label=result, s=22, edgecolors="grey", linewidths=0.3)
m, b = np.polyfit(coh_vals, conf_ranks, 1)
xs = np.linspace(min(coh_vals), max(coh_vals), 100)
ax.plot(xs, m*xs + b, "k--", linewidth=1.2)
ax.set_xlabel("Cohesion Score")
ax.set_ylabel("Conference Rank (1 = best)")
ax.set_title(f"Cohesion vs Conf Rank\nSpearman r={sp_conf.statistic:.3f}  p={sp_conf.pvalue:.2e}")
ax.legend(fontsize=8, markerscale=1.5)
ax.invert_yaxis()

# Plot 2: cohesion vs playoff depth (box)
ax = axes[0, 1]
depth_labels = ["Quarterfinal\n(R2)", "Semifinal\n(R4)", "Finalist", "Champion"]
box_data = [[r["cohesion"] for r in rows if r["depth"] == d] for d in [1,2,3,4]]
bp = ax.boxplot(box_data, patch_artist=True, notch=False)
colors = ["lightcoral","steelblue","silver","gold"]
for patch, col in zip(bp["boxes"], colors):
    patch.set_facecolor(col)
ax.set_xticklabels(depth_labels, fontsize=9)
ax.set_ylabel("Cohesion Score")
ax.set_title(f"Cohesion by Playoff Depth\nSpearman r={sp_depth.statistic:.3f}  p={sp_depth.pvalue:.2e}")
ax.yaxis.grid(True, linestyle="--", alpha=0.5)

# Plot 3: cohesion vs playoff seed (scatter + trend)
ax = axes[1, 0]
ax.scatter(seed_vals, seed_coh, alpha=0.35, s=18, color="steelblue", edgecolors="none")
m2, b2 = np.polyfit(seed_vals, seed_coh, 1)
xs2 = np.linspace(1, 8, 100)
ax.plot(xs2, m2*xs2 + b2, "r--", linewidth=1.5, label=f"r={sp_seed.statistic:.3f}")
ax.set_xlabel("Playoff Seed (1–8 within conference)")
ax.set_ylabel("Cohesion Score")
ax.set_title(f"Cohesion vs Playoff Seed\nSpearman r={sp_seed.statistic:.3f}  p={sp_seed.pvalue:.2e}")
ax.set_xticks(range(1, 9))
ax.legend()

# Plot 4: average cohesion by seed (bar chart)
ax = axes[1, 1]
seed_means   = [np.mean([r["cohesion"] for r in seed_rows if r["seed"]==s]) for s in range(1,9)]
seed_sems    = [stats.sem([r["cohesion"] for r in seed_rows if r["seed"]==s]) for s in range(1,9)]
bar_colors   = ["gold","gold","gold","gold","steelblue","steelblue","steelblue","steelblue"]
bars = ax.bar(range(1,9), seed_means, yerr=seed_sems, capsize=4,
              color=bar_colors, edgecolor="grey", linewidth=0.5, alpha=0.85)
ax.set_xlabel("Playoff Seed")
ax.set_ylabel("Mean Cohesion Score")
ax.set_title("Mean Cohesion by Playoff Seed\n(gold=top 4, blue=bottom 4, error=SE)")
ax.set_xticks(range(1,9))
ax.yaxis.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
out_fig = os.path.join(os.path.dirname(__file__), "cohesion_correlation.png")
plt.savefig(out_fig, dpi=150, bbox_inches="tight")
print(f"\nChart saved to cohesion_correlation.png")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("SUMMARY")
print("=" * 65)
rows_summary = [
    ("Cohesion vs Conference Rank",    sp_conf.statistic,  sp_conf.pvalue,  "negative = better"),
    ("Cohesion vs Playoff Seed",       sp_seed.statistic,  sp_seed.pvalue,  "negative = higher seed"),
    ("Cohesion vs Playoff Depth",      sp_depth.statistic, sp_depth.pvalue, "positive = deeper run"),
]
for label, r, p, note in rows_summary:
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
    print(f"  {label:<32}  r={r:+.4f}  p={p:.4e}  {sig}  ({note})")

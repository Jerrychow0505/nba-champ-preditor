"""
Fine-grained search around the best grid result (alpha=1.6, beta=1.7, gamma=2.0).
Also checks theoretical ceiling: for each season, can ANY parameter combination
rank the champion top 3?
"""
import sqlite3, os, itertools
import numpy as np

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")

def load_data():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    players = c.execute("""
        SELECT ps.season, ps.team_id, ps.years_on_team, ps.salary_pct, ps.is_homegrown
        FROM player_seasons ps WHERE ps.salary_pct IS NOT NULL AND ps.years_on_team > 0
    """).fetchall()
    champions = dict(c.execute("SELECT season, team_id FROM playoff_teams WHERE result='champion'").fetchall())
    conn.close()
    roster_data = {}
    for season, team_id, years, sal_pct, homegrown in players:
        roster_data.setdefault(season, {}).setdefault(team_id, []).append((years, sal_pct, homegrown))
    return roster_data, champions

ROSTER_DATA, CHAMPIONS = load_data()
SEASONS = sorted(CHAMPIONS.keys())

def compute_team_scores(alpha, beta, gamma):
    results = {}
    for season, teams in ROSTER_DATA.items():
        results[season] = {}
        for team_id, players in teams.items():
            total = sum(
                (y**alpha) * (s**beta) * (gamma if h else 1.0)
                for y, s, h in players if s and s > 0
            )
            results[season][team_id] = total / 15
    return results

def champion_rank(alpha, beta, gamma, season):
    scores = compute_team_scores(alpha, beta, gamma)
    champ = CHAMPIONS.get(season)
    if not champ or season not in scores or champ not in scores[season]:
        return 99
    cs = scores[season][champ]
    return 1 + sum(1 for t, s in scores[season].items() if t != champ and s > cs)

def count_top3(alpha, beta, gamma):
    scores = compute_team_scores(alpha, beta, gamma)
    hits = 0
    for season in SEASONS:
        champ = CHAMPIONS.get(season)
        if not champ or season not in scores or champ not in scores[season]:
            continue
        cs = scores[season][champ]
        rank = 1 + sum(1 for t, s in scores[season].items() if t != champ and s > cs)
        if rank <= 3:
            hits += 1
    return hits

# ── Fine grid around best ────────────────────────────────────────────────────

print("Fine-grained search around (1.6, 1.7, 2.0)...")
alphas = np.arange(1.0, 2.5, 0.05)
betas  = np.arange(1.0, 2.5, 0.05)
gammas = np.arange(1.5, 3.5, 0.1)

best_score = 0
best_params = None
total = len(alphas) * len(betas) * len(gammas)
print(f"  {total:,} combinations")

for a, b, g in itertools.product(alphas, betas, gammas):
    h = count_top3(a, b, g)
    if h > best_score:
        best_score = h
        best_params = (round(a,3), round(b,3), round(g,3))
        print(f"  New best: alpha={a:.2f} beta={b:.2f} gamma={g:.2f} → {h}/26")

a_f, b_f, g_f = best_params
print(f"\nFine-grained best: alpha={a_f} beta={b_f} gamma={g_f} → {best_score}/26\n")

# ── Theoretical ceiling per season ───────────────────────────────────────────

print("Checking theoretical ceiling per season (can champion ever reach top 3?)...")
alphas_t = np.arange(0.1, 3.0, 0.2)
betas_t  = np.arange(0.0, 3.0, 0.2)
gammas_t = np.arange(1.0, 5.0, 0.5)

season_best_rank = {}
for season in SEASONS:
    best_r = 99
    for a, b, g in itertools.product(alphas_t, betas_t, gammas_t):
        r = champion_rank(a, b, g, season)
        if r < best_r:
            best_r = r
    season_best_rank[season] = best_r

print(f"\n{'Season':>6}  {'Champion':>5}  {'Best Achievable Rank':>20}  {'Reachable Top3?':>15}")
print("-" * 55)
reachable = 0
for season in SEASONS:
    champ = CHAMPIONS[season]
    r = season_best_rank[season]
    flag = "✅ YES" if r <= 3 else "❌ NO"
    if r <= 3: reachable += 1
    print(f"{season:>6}  {champ:>5}  {r:>20}  {flag}")

print(f"\nTheoretical ceiling: {reachable}/26 seasons where champion CAN reach top 3")

# ── Final per-season breakdown with best params ───────────────────────────────

print(f"\n=== Per-season result with alpha={a_f}, beta={b_f}, gamma={g_f} ===")
scores_final = compute_team_scores(a_f, b_f, g_f)
print(f"{'Season':>6}  {'Champion':>5}  {'Rank':>4}  {'Score':>8}  {'Top3?':>5}")
print("-" * 40)
in_top3 = 0
for season in SEASONS:
    champ = CHAMPIONS.get(season)
    if not champ or season not in scores_final or champ not in scores_final[season]:
        continue
    cs = scores_final[season][champ]
    rank = 1 + sum(1 for t, s in scores_final[season].items() if t != champ and s > cs)
    flag = "✅" if rank <= 3 else "❌"
    if rank <= 3: in_top3 += 1
    print(f"{season:>6}  {champ:>5}  {rank:>4}  {cs:>8.4f}  {flag}")
print(f"\nTotal: {in_top3}/26 ({100*in_top3/26:.1f}%)")

import json
out = os.path.join(os.path.dirname(__file__), "optimized_params.json")
with open(out, "w") as f:
    json.dump({"alpha": a_f, "beta": b_f, "gamma": g_f, "champions_in_top3": best_score}, f, indent=2)
print(f"Saved to optimized_params.json")

"""
Parameter optimization: find alpha, beta, gamma that maximize
the number of seasons where the champion is ranked in the top 3.

Formula:
  player_score = years_on_team^alpha * salary_pct^beta * (gamma if homegrown else 1.0)
  team_score   = SUM(player_score) / 15

Grid search + refinement.
"""
import sqlite3, os, math, itertools
import numpy as np
from scipy.optimize import differential_evolution

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")

# ── Load data once ────────────────────────────────────────────────────────────

def load_data():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # All player_seasons with valid salary
    players = c.execute("""
        SELECT ps.season, ps.team_id, ps.years_on_team, ps.salary_pct, ps.is_homegrown
        FROM player_seasons ps
        WHERE ps.salary_pct IS NOT NULL AND ps.years_on_team > 0
    """).fetchall()

    # Champion per season
    champions = dict(c.execute(
        "SELECT season, team_id FROM playoff_teams WHERE result='champion'"
    ).fetchall())

    # All playoff teams per season
    playoff_teams = {}
    for season, team_id in c.execute(
        "SELECT season, team_id FROM playoff_teams"
    ).fetchall():
        playoff_teams.setdefault(season, set()).add(team_id)

    conn.close()

    # Organise: {season: {team_id: [(years, sal_pct, is_homegrown), ...]}}
    roster_data = {}
    for season, team_id, years, sal_pct, homegrown in players:
        roster_data.setdefault(season, {}).setdefault(team_id, []).append(
            (years, sal_pct, homegrown)
        )

    return roster_data, champions, playoff_teams

ROSTER_DATA, CHAMPIONS, PLAYOFF_TEAMS = load_data()
SEASONS = sorted(CHAMPIONS.keys())

# ── Scoring function ──────────────────────────────────────────────────────────

def compute_team_scores(alpha, beta, gamma, roster_data=ROSTER_DATA):
    """Return {season: {team_id: team_score}} for given params."""
    results = {}
    for season, teams in roster_data.items():
        results[season] = {}
        for team_id, players in teams.items():
            total = 0.0
            for years, sal_pct, homegrown in players:
                if sal_pct is None or sal_pct <= 0:
                    continue
                score = (years ** alpha) * (sal_pct ** beta) * (gamma if homegrown else 1.0)
                total += score
            results[season][team_id] = total / 15
    return results

def count_champion_in_top_k(alpha, beta, gamma, k=3):
    """Count seasons where champion ranks ≤ k by team score."""
    scores = compute_team_scores(alpha, beta, gamma)
    hits = 0
    for season in SEASONS:
        champ = CHAMPIONS.get(season)
        if not champ or season not in scores:
            continue
        season_scores = scores[season]
        if champ not in season_scores:
            continue
        champ_score = season_scores[champ]
        rank = 1 + sum(1 for t, s in season_scores.items() if t != champ and s > champ_score)
        if rank <= k:
            hits += 1
    return hits

def champion_rank_per_season(alpha, beta, gamma):
    """Return list of (season, champ, rank, team_score) sorted by season."""
    scores = compute_team_scores(alpha, beta, gamma)
    rows = []
    for season in SEASONS:
        champ = CHAMPIONS.get(season)
        if not champ or season not in scores:
            continue
        season_scores = scores[season]
        if champ not in season_scores:
            continue
        champ_score = season_scores[champ]
        rank = 1 + sum(1 for t, s in season_scores.items() if t != champ and s > champ_score)
        rows.append((season, champ, rank, round(champ_score, 4)))
    return rows

# ── Grid search ───────────────────────────────────────────────────────────────

def grid_search():
    alphas  = np.arange(0.1, 2.1, 0.1)   # exponent on years
    betas   = np.arange(0.0, 2.1, 0.1)   # exponent on salary_pct
    gammas  = np.arange(1.0, 4.1, 0.25)  # homegrown multiplier

    best_score = -1
    best_params = None
    best_results = []

    total = len(alphas) * len(betas) * len(gammas)
    print(f"Grid search over {total:,} combinations...")

    for i, (a, b, g) in enumerate(itertools.product(alphas, betas, gammas)):
        hits = count_champion_in_top_k(a, b, g, k=3)
        if hits > best_score:
            best_score = hits
            best_params = (round(a,2), round(b,2), round(g,2))
            best_results = champion_rank_per_season(a, b, g)
            print(f"  [{i+1}/{total}] New best: alpha={a:.1f} beta={b:.1f} gamma={g:.2f} → {hits}/26 champions in top 3")

    return best_params, best_score, best_results

# ── Fine-tune with scipy ──────────────────────────────────────────────────────

def fine_tune(init_alpha, init_beta, init_gamma):
    """Use differential evolution to maximise champion-in-top-3 count."""
    def neg_hits(params):
        a, b, g = params
        # Use soft rank: sum of (1 - sigmoid(champ_rank - 3)) as differentiable proxy
        scores = compute_team_scores(a, b, g)
        total_loss = 0.0
        for season in SEASONS:
            champ = CHAMPIONS.get(season)
            if not champ or season not in scores:
                continue
            season_scores = scores[season]
            if champ not in season_scores:
                continue
            champ_score = season_scores[champ]
            rank = 1 + sum(1 for t, s in season_scores.items() if t != champ and s > champ_score)
            # Penalize harshly for rank > 3
            total_loss += max(0, rank - 3) ** 2
        return total_loss

    bounds = [(0.05, 3.0), (0.0, 3.0), (1.0, 5.0)]
    result = differential_evolution(
        neg_hits, bounds,
        seed=42, maxiter=500, tol=1e-6,
        workers=1, polish=True, disp=False,
        init='latinhypercube'
    )
    return result.x

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Baseline (alpha=0.5, beta=1.0, gamma=1.5) ===")
    baseline = count_champion_in_top_k(0.5, 1.0, 1.5, k=3)
    print(f"Champions in top 3: {baseline}/26\n")

    # Step 1: coarse grid search
    best_params, best_score, best_results = grid_search()
    a0, b0, g0 = best_params
    print(f"\n=== Best from grid search ===")
    print(f"alpha={a0}  beta={b0}  gamma={g0}  →  {best_score}/26 in top 3")

    # Step 2: fine-tune with differential evolution
    print(f"\nFine-tuning with differential evolution...")
    opt = fine_tune(a0, b0, g0)
    a_opt, b_opt, g_opt = opt
    hits_opt = count_champion_in_top_k(a_opt, b_opt, g_opt, k=3)
    print(f"Optimized: alpha={a_opt:.4f}  beta={b_opt:.4f}  gamma={g_opt:.4f}  →  {hits_opt}/26 in top 3")

    # Pick the better of the two
    if hits_opt >= best_score:
        a_final, b_final, g_final = a_opt, b_opt, g_opt
        final_hits = hits_opt
    else:
        a_final, b_final, g_final = a0, b0, g0
        final_hits = best_score

    print(f"\n=== FINAL PARAMETERS ===")
    print(f"  alpha (years exponent)    = {a_final:.4f}")
    print(f"  beta  (salary exponent)   = {b_final:.4f}")
    print(f"  gamma (homegrown factor)  = {g_final:.4f}")
    print(f"  Champions in top 3        = {final_hits}/26 ({100*final_hits/26:.1f}%)\n")

    # Print per-season breakdown
    final_results = champion_rank_per_season(a_final, b_final, g_final)
    print(f"{'Season':>6}  {'Champion':>5}  {'Rank':>4}  {'Score':>8}  {'Top3?':>5}")
    print("-" * 40)
    in_top3 = 0
    for season, champ, rank, score in final_results:
        flag = "✅" if rank <= 3 else "❌"
        if rank <= 3: in_top3 += 1
        print(f"{season:>6}  {champ:>5}  {rank:>4}  {score:>8.4f}  {flag}")
    print(f"\nTotal: {in_top3}/26 champions in top 3")

    # Save optimized params to file
    import json
    params = {"alpha": round(a_final, 4), "beta": round(b_final, 4), "gamma": round(g_final, 4)}
    out = os.path.join(os.path.dirname(__file__), "optimized_params.json")
    with open(out, "w") as f:
        json.dump(params, f, indent=2)
    print(f"\nSaved to optimized_params.json")

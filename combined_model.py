"""
Combined Championship Prediction Model
Features: Regular Season Win% + Cohesion Score
Method: Logistic regression with leave-one-out cross-validation (by season)
         + calibrated probability ranking per season

Goal: for each held-out season, which team has the highest predicted P(champion)?
      Report champion's rank by that probability.
"""
import sqlite3, os, json, time, warnings
import numpy as np
from nba_api.stats.endpoints import LeagueStandingsV3
from nba_api.stats.static import teams as nba_teams_static
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
warnings.filterwarnings("ignore")

DB_PATH   = os.path.join(os.path.dirname(__file__), "nba_champ.db")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "standings_cache.json")

ALPHA, BETA, GAMMA = 0.1, 1.8, 1.25  # optimized cohesion params

# ── Team abbrev normalisation (nba_api uses current abbrevs) ──────────────────
NORM = {
    "NJN": "BKN", "SEA": "OKC", "NOH": "NOP", "NOK": "NOP",
    "VAN": "MEM", "CHA": "CHO", "CHH": "CHO",
}

abbr_to_id = {t["abbreviation"]: t["id"] for t in nba_teams_static.get_teams()}

def season_str(year):
    """2003 -> '2002-03'"""
    return f"{year-1}-{str(year)[2:].zfill(2)}"

# ── 1. Fetch / load regular-season win% for every playoff team ───────────────
def fetch_standings(seasons):
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            cache = json.load(f)

    # id → abbr map, including historical relocations
    id_to_abbr = {t["id"]: t["abbreviation"] for t in nba_teams_static.get_teams()}

    missing = [y for y in seasons if str(y) not in cache]
    if missing:
        print(f"Fetching standings for {len(missing)} seasons via nba_api...")
        for year in missing:
            ss = season_str(year)
            for attempt in range(4):
                try:
                    time.sleep(1.0)
                    r = LeagueStandingsV3(season=ss, season_type="Regular Season")
                    df = r.get_data_frames()[0]
                    season_data = {}
                    for _, row in df.iterrows():
                        team_id = int(row["TeamID"])
                        abbr = id_to_abbr.get(team_id)
                        if not abbr:
                            continue
                        abbr = NORM.get(abbr, abbr)
                        w = int(row["WINS"])
                        l = int(row["LOSSES"])
                        win_pct = w / (w + l) if (w + l) > 0 else 0.0
                        season_data[abbr] = {"wins": w, "losses": l, "win_pct": round(win_pct, 4)}
                    cache[str(year)] = season_data
                    print(f"  {year} ({ss}): {len(season_data)} teams")
                    break
                except Exception as e:
                    print(f"  {year} attempt {attempt+1}: {e}")
                    time.sleep(3 + attempt * 2)
            else:
                print(f"  ✗ Failed {year}")

        with open(CACHE_PATH, "w") as f:
            json.dump(cache, f, indent=2)

    return cache

# ── 2. Load cohesion scores from DB ─────────────────────────────────────────
def load_cohesion():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    champions = dict(c.execute(
        "SELECT season, team_id FROM playoff_teams WHERE result='champion'"
    ).fetchall())

    playoff_teams = {}
    for season, team_id, result in c.execute(
        "SELECT season, team_id, result FROM playoff_teams"
    ).fetchall():
        playoff_teams.setdefault(season, {})[team_id] = result

    players = c.execute("""
        SELECT ps.season, ps.team_id, ps.years_on_team, ps.salary_pct, ps.is_homegrown
        FROM player_seasons ps
        WHERE ps.salary_pct IS NOT NULL AND ps.years_on_team > 0
    """).fetchall()
    conn.close()

    roster_data = {}
    for season, team_id, years, sal_pct, homegrown in players:
        roster_data.setdefault(season, {}).setdefault(team_id, []).append(
            (years, sal_pct, homegrown)
        )

    cohesion = {}
    for season, teams in roster_data.items():
        cohesion[season] = {}
        for team_id, plist in teams.items():
            total = sum(
                (y ** ALPHA) * (s ** BETA) * (GAMMA if h else 1.0)
                for y, s, h in plist if s and s > 0
            )
            cohesion[season][team_id] = total / 15

    return champions, playoff_teams, cohesion

# ── 3. Build dataset ─────────────────────────────────────────────────────────
def build_dataset(standings_cache, champions, playoff_teams, cohesion):
    """
    Returns list of dicts: {season, team, win_pct, cohesion_score, is_champion}
    Only includes seasons where we have both standings and cohesion data.
    """
    rows = []
    for season in sorted(champions.keys()):
        sc = standings_cache.get(str(season), {})
        coh = cohesion.get(season, {})
        teams_this_season = playoff_teams.get(season, {})

        for team_id, result in teams_this_season.items():
            norm_team = NORM.get(team_id, team_id)
            # Try both the raw abbr and the normalised abbr
            entry = sc.get(norm_team) or sc.get(team_id)
            win_pct = entry.get("win_pct") if isinstance(entry, dict) else entry
            coh_score = coh.get(team_id) or coh.get(norm_team)
            if win_pct is None or coh_score is None:
                continue
            rows.append({
                "season": season,
                "team": team_id,
                "win_pct": float(win_pct),
                "cohesion": coh_score,
                "is_champion": 1 if result == "champion" else 0,
            })
    return rows

# ── 4. Leave-one-out CV by season ────────────────────────────────────────────
def loocv_by_season(rows):
    seasons = sorted(set(r["season"] for r in rows))
    results = []

    for held_out in seasons:
        train = [r for r in rows if r["season"] != held_out]
        test  = [r for r in rows if r["season"] == held_out]

        if not any(r["is_champion"] for r in train):
            continue

        X_train = np.array([[r["win_pct"], r["cohesion"]] for r in train])
        y_train = np.array([r["is_champion"] for r in train])
        X_test  = np.array([[r["win_pct"], r["cohesion"]] for r in test])

        # Logistic regression with L2 regularisation
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs",
                                       class_weight="balanced")),
        ])
        model.fit(X_train, y_train)

        probs = model.predict_proba(X_test)[:, 1]
        # Rank teams: highest P(champion) = rank 1
        order = np.argsort(-probs)  # descending
        ranks = np.empty(len(probs), dtype=int)
        ranks[order] = np.arange(1, len(probs) + 1)

        for i, r in enumerate(test):
            if r["is_champion"]:
                champ_prob  = probs[i]
                champ_rank  = int(ranks[i])
                champ_team  = r["team"]

        # Also record win_pct rank and cohesion rank for comparison
        win_pcts = [r["win_pct"] for r in test]
        coh_scores = [r["cohesion"] for r in test]
        teams = [r["team"] for r in test]

        champ_idx = next(i for i, r in enumerate(test) if r["is_champion"])
        win_rank = 1 + sum(1 for w in win_pcts if w > win_pcts[champ_idx])
        coh_rank = 1 + sum(1 for c in coh_scores if c > coh_scores[champ_idx])

        results.append({
            "season": held_out,
            "champion": champ_team,
            "win_rank": win_rank,
            "coh_rank": coh_rank,
            "combined_rank": champ_rank,
            "combined_prob": round(champ_prob, 3),
            "n_teams": len(test),
        })

    return results

# ── 5. Summary stats ─────────────────────────────────────────────────────────
def summarise(results, label, rank_col, n_total):
    top3 = sum(1 for r in results if r[rank_col] <= 3)
    top5 = sum(1 for r in results if r[rank_col] <= 5)
    top1 = sum(1 for r in results if r[rank_col] == 1)
    print(f"  {label:<22} #1: {top1}/{n_total} ({top1/n_total:.1%})   "
          f"top-3: {top3}/{n_total} ({top3/n_total:.1%})   "
          f"top-5: {top5}/{n_total} ({top5/n_total:.1%})")

# ─────────────────────────────────────────────────────────────────────────────

champions, playoff_teams, cohesion = load_cohesion()
SEASONS = sorted(champions.keys())

standings_cache = fetch_standings(SEASONS)
rows = build_dataset(standings_cache, champions, playoff_teams, cohesion)

print(f"\nDataset: {len(rows)} team-seasons across {len(SEASONS)} seasons")
print(f"  (some seasons may have fewer teams due to missing data)\n")

results = loocv_by_season(rows)
n = len(results)

print("=" * 75)
print("LEAVE-ONE-OUT CV — Champion Rank by Each Model")
print("=" * 75)
header = f"{'Season':>6}  {'Champ':>5}  {'N':>2}  {'Win Rank':>8}  {'Coh Rank':>8}  {'Combined':>8}  {'P(champ)':>8}"
print(header)
print("-" * 75)

for r in results:
    w_str = f"#{r['win_rank']}"
    c_str = f"#{r['coh_rank']}"
    m_str = f"#{r['combined_rank']}"
    win_flag = " ✓" if r["win_rank"] <= 3 else ""
    coh_flag = " ✓" if r["coh_rank"] <= 3 else ""
    comb_flag = " ✓" if r["combined_rank"] <= 3 else ""
    print(f"{r['season']:>6}  {r['champion']:>5}  {r['n_teams']:>2}  "
          f"{w_str:>8}{win_flag:<2}  {c_str:>8}{coh_flag:<2}  {m_str:>8}{comb_flag:<2}  {r['combined_prob']:>8.3f}")

print("-" * 75)
print()
print("Summary:")
summarise(results, "Win% only",        "win_rank",      n)
summarise(results, "Cohesion only",    "coh_rank",      n)
summarise(results, "Combined (LOOCV)", "combined_rank", n)

# ── 6. Feature weights from full-data model ──────────────────────────────────
print()
print("=" * 75)
print("Full-data logistic regression weights (informational, not used for LOOCV)")
print("=" * 75)

X_all = np.array([[r["win_pct"], r["cohesion"]] for r in rows])
y_all = np.array([r["is_champion"] for r in rows])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_all)
lr = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", class_weight="balanced")
lr.fit(X_scaled, y_all)
coef = lr.coef_[0]
print(f"  win_pct coefficient   : {coef[0]:+.4f}  (scaled)")
print(f"  cohesion coefficient  : {coef[1]:+.4f}  (scaled)")
print(f"  intercept             : {lr.intercept_[0]:+.4f}")
print(f"  Relative importance   : win_pct={abs(coef[0])/(abs(coef[0])+abs(coef[1])):.1%}  "
      f"cohesion={abs(coef[1])/(abs(coef[0])+abs(coef[1])):.1%}")

# ── 7. 2025-26 prediction ────────────────────────────────────────────────────
print()
print("=" * 75)
print("2025-26 COMBINED MODEL PREDICTION")
print("=" * 75)

PLAYOFF_TEAMS_2026 = [
    "DET","BOS","NYK","CLE","TOR","ATL","PHI","ORL",
    "OKC","SAS","DEN","LAL","HOU","MIN","PHX","POR",
]
CAP_2026 = 157.0

# Load 2026 standings from cache (or fetch)
standings_2026_cache = {}
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH) as f:
        standings_2026_cache = json.load(f).get("2026", {})

if not standings_2026_cache:
    print("Fetching 2025-26 standings...")
    id_to_abbr = {t["id"]: t["abbreviation"] for t in nba_teams_static.get_teams()}
    try:
        time.sleep(1.0)
        r = LeagueStandingsV3(season="2025-26", season_type="Regular Season")
        df = r.get_data_frames()[0]
        for _, row in df.iterrows():
            team_id = int(row["TeamID"])
            abbr = id_to_abbr.get(team_id)
            if not abbr:
                continue
            abbr = NORM.get(abbr, abbr)
            w = int(row["WINS"])
            l = int(row["LOSSES"])
            win_pct = w / (w + l) if (w + l) > 0 else 0.0
            standings_2026_cache[abbr] = {"wins": w, "losses": l, "win_pct": round(win_pct, 4)}
        # Save to cache
        with open(CACHE_PATH) as f:
            full_cache = json.load(f)
        full_cache["2026"] = standings_2026_cache
        with open(CACHE_PATH, "w") as f:
            json.dump(full_cache, f, indent=2)
        print(f"  Fetched: {len(standings_2026_cache)} teams")
    except Exception as e:
        print(f"  ✗ Failed to fetch 2026 standings: {e}")

# 2026 cohesion scores (pre-computed by score_2026.py, α=0.1 β=1.8 γ=1.25)
coh_2026_raw = {
    "BOS": 0.0368, "PHI": 0.0351, "DEN": 0.0335, "CLE": 0.0299,
    "NYK": 0.0275, "MIN": 0.0261, "ORL": 0.0243, "TOR": 0.0237,
    "HOU": 0.0217, "DET": 0.0176, "OKC": 0.0173, "LAL": 0.0168,
    "ATL": 0.0166, "SAS": 0.0156, "POR": 0.0134, "PHX": 0.0120,
}

# Build feature rows for 2026 playoff teams
rows_2026 = []
for team in PLAYOFF_TEAMS_2026:
    norm_team = NORM.get(team, team)
    sd = standings_2026_cache.get(team, standings_2026_cache.get(norm_team, {}))
    win_pct_2026 = sd.get("win_pct") if isinstance(sd, dict) else None
    coh_2026 = coh_2026_raw.get(team, coh_2026_raw.get(norm_team))

    if win_pct_2026 is None:
        print(f"  ⚠ no standings for {team}")
        win_pct_2026 = 0.5  # fallback
    if coh_2026 is None:
        print(f"  ⚠ no cohesion for {team}")
        coh_2026 = 0.01  # fallback

    rows_2026.append({"team": team, "win_pct": win_pct_2026, "cohesion": coh_2026})

if rows_2026:
    X_2026 = np.array([[r["win_pct"], r["cohesion"]] for r in rows_2026])
    X_2026_scaled = scaler.transform(X_2026)
    probs_2026 = lr.predict_proba(X_2026_scaled)[:, 1]

    # Normalise to sum to 1 (soft probabilities)
    probs_norm = probs_2026 / probs_2026.sum()

    order = np.argsort(-probs_norm)
    conf = {t: "East" if t in ["DET","BOS","NYK","CLE","TOR","ATL","PHI","ORL"] else "West"
            for t in PLAYOFF_TEAMS_2026}

    print(f"\n{'Rank':>4}  {'Team':>5}  {'Conf':>4}  {'Win%':>6}  {'Cohesion':>8}  {'P(champ)':>8}  {'Win Rank':>8}  {'Coh Rank':>8}")
    print("-" * 72)

    win_pcts_2026 = [r["win_pct"] for r in rows_2026]
    coh_scores_2026 = [r["cohesion"] for r in rows_2026]

    for rank, idx in enumerate(order, 1):
        team = rows_2026[idx]["team"]
        wp = rows_2026[idx]["win_pct"]
        ch = rows_2026[idx]["cohesion"]
        pr = probs_norm[idx]
        wr = 1 + sum(1 for w in win_pcts_2026 if w > wp)
        cr = 1 + sum(1 for c in coh_scores_2026 if c > ch)
        print(f"{rank:>4}  {team:>5}  {conf[team]:>4}  {wp:>6.3f}  {ch:>8.4f}  {pr:>8.3f}  {wr:>8}  {cr:>8}")

    print()
    print("Note: P(champ) normalised across 16 playoff teams; trained on 2000-2025 LOOCV.")
    winner = rows_2026[order[0]]["team"]
    print(f"\nCombined model pick: {winner} ({conf[winner]})")

# ── Save results ──────────────────────────────────────────────────────────────
out_path = os.path.join(os.path.dirname(__file__), "combined_model_results.json")
output_data = {
        "loocv_results": results,
        "full_model_weights": {
            "win_pct": round(float(coef[0]), 4),
            "cohesion": round(float(coef[1]), 4),
            "intercept": round(float(lr.intercept_[0]), 4),
        },
        "predictions_2026": [
            {"team": rows_2026[i]["team"],
             "win_pct": rows_2026[i]["win_pct"],
             "cohesion": rows_2026[i]["cohesion"],
             "prob_champion": round(float(probs_norm[i]), 4)}
            for i in order
        ] if rows_2026 else []
    }
with open(out_path, "w") as f:
    json.dump(output_data, f, indent=2)
print(f"\nResults saved to combined_model_results.json")

"""
Pre-season win% prediction model.
Input:  cohesion score (fully knowable before the season starts)
Output: predicted regular season win%

Approach:
  1. Linear regression: cohesion → win_pct   (simple baseline)
  2. Add prior-season win% as a second feature (better if available)
  3. LOOCV by season for honest out-of-sample evaluation
  4. Predict 2025-26 win% for all 16 playoff teams

Dataset: 395 playoff team-seasons (2000–2025)
Limitation: trained only on playoff-quality teams (win% ~0.40–0.88).
            Predictions outside that range should be treated cautiously.
"""
import sqlite3, os, json
import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

DB_PATH    = os.path.join(os.path.dirname(__file__), "nba_champ.db")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "standings_cache.json")

ALPHA, BETA, GAMMA = 0.1, 1.8, 1.25
NORM = {"NJN":"BKN","SEA":"OKC","NOH":"NOP","NOK":"NOP","VAN":"MEM","CHA":"CHO","CHH":"CHO"}

# ── Load data ─────────────────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
players_data = conn.execute("""
    SELECT ps.season, ps.team_id, ps.years_on_team, ps.salary_pct, ps.is_homegrown
    FROM player_seasons ps
    WHERE ps.salary_pct IS NOT NULL AND ps.years_on_team > 0
""").fetchall()
conn.close()

with open(CACHE_PATH) as f:
    standings_cache = json.load(f)

# Cohesion scores: {season: {team_id: score}}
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

# Win% from standings cache
def get_win_pct(season, team_id):
    sc = standings_cache.get(str(season), {})
    norm_t = NORM.get(team_id, team_id)
    entry = sc.get(norm_t) or sc.get(team_id)
    if isinstance(entry, dict):
        return entry.get("win_pct"), entry.get("wins", 0), entry.get("losses", 0)
    return None, 0, 0

# ── Build dataset ─────────────────────────────────────────────────────────────
rows = []
for season in sorted(cohesion.keys()):
    for team_id, coh_score in cohesion[season].items():
        win_pct, wins, losses = get_win_pct(season, team_id)
        if win_pct is None:
            continue

        # Prior-season win% (season-1) for same team
        prior_wp, _, _ = get_win_pct(season - 1, team_id)

        rows.append({
            "season": season,
            "team": team_id,
            "cohesion": coh_score,
            "win_pct": win_pct,
            "wins": wins,
            "losses": losses,
            "prior_win_pct": prior_wp,   # None if first season in data
        })

rows_full   = [r for r in rows if r["prior_win_pct"] is not None]   # 2-feature model
rows_coh    = rows                                                   # 1-feature model
SEASONS_ALL = sorted(set(r["season"] for r in rows))

print(f"Dataset (cohesion only):      {len(rows_coh)} team-seasons")
print(f"Dataset (+ prior win%):       {len(rows_full)} team-seasons")
print()

# ── Simple linear regression (cohesion only, all data) ───────────────────────
coh_arr = np.array([r["cohesion"] for r in rows_coh])
wp_arr  = np.array([r["win_pct"]  for r in rows_coh])

slope, intercept, r_val, p_val, se = stats.linregress(coh_arr, wp_arr)
r2   = r_val ** 2
rmse = np.sqrt(np.mean((wp_arr - (slope * coh_arr + intercept)) ** 2))
mae  = np.mean(np.abs(wp_arr - (slope * coh_arr + intercept)))

print("=" * 60)
print("MODEL 1: cohesion → win%  (OLS linear regression)")
print("=" * 60)
print(f"  slope     = {slope:.4f}")
print(f"  intercept = {intercept:.4f}")
print(f"  R²        = {r2:.4f}  ({r2*100:.1f}% variance explained)")
print(f"  Pearson r = {r_val:.4f}   p = {p_val:.2e}")
print(f"  RMSE      = {rmse:.4f}  ({rmse*82:.1f} wins in an 82-game season)")
print(f"  MAE       = {mae:.4f}  ({mae*82:.1f} wins)")
print()

# ── LOOCV by season (cohesion only) ──────────────────────────────────────────
print("=" * 60)
print("LOOCV by season — Model 1 (cohesion only)")
print("=" * 60)
print(f"{'Season':>6}  {'N':>2}  {'RMSE':>6}  {'MAE':>6}  {'R²':>6}")
print("-" * 38)

loocv_preds_1 = []
for held in SEASONS_ALL:
    train = [r for r in rows_coh if r["season"] != held]
    test  = [r for r in rows_coh if r["season"] == held]
    if len(train) < 10 or len(test) < 2:
        continue
    X_tr = np.array([r["cohesion"] for r in train]).reshape(-1, 1)
    y_tr = np.array([r["win_pct"]  for r in train])
    X_te = np.array([r["cohesion"] for r in test]).reshape(-1, 1)
    y_te = np.array([r["win_pct"]  for r in test])

    model = Pipeline([("sc", StandardScaler()), ("lr", Ridge(alpha=1.0))])
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)

    rmse_s = np.sqrt(mean_absolute_error(y_te, preds)**2)  # approx
    rmse_s = np.sqrt(np.mean((y_te - preds)**2))
    mae_s  = np.mean(np.abs(y_te - preds))
    r2_s   = r2_score(y_te, preds) if len(y_te) > 1 else float("nan")
    print(f"{held:>6}  {len(test):>2}  {rmse_s:.4f}  {mae_s:.4f}  {r2_s:>6.3f}")

    for r, p in zip(test, preds):
        loocv_preds_1.append({"season": r["season"], "team": r["team"],
                               "actual": r["win_pct"], "pred": p,
                               "cohesion": r["cohesion"]})

all_act  = np.array([x["actual"] for x in loocv_preds_1])
all_pred = np.array([x["pred"]   for x in loocv_preds_1])
print("-" * 38)
print(f"{'Overall':>6}  {'':>2}  {np.sqrt(np.mean((all_act-all_pred)**2)):.4f}  "
      f"{np.mean(np.abs(all_act-all_pred)):.4f}  {r2_score(all_act,all_pred):>6.3f}")

# ── Model 2: cohesion + prior win% ────────────────────────────────────────────
print()
print("=" * 60)
print("MODEL 2: cohesion + prior win% → win%  (Ridge regression)")
print("=" * 60)
X2  = np.array([[r["cohesion"], r["prior_win_pct"]] for r in rows_full])
y2  = np.array([r["win_pct"] for r in rows_full])
sc2 = StandardScaler()
lr2 = Ridge(alpha=1.0)
Xs2 = sc2.fit_transform(X2)
lr2.fit(Xs2, y2)
preds2 = lr2.predict(Xs2)
r2_m2   = r2_score(y2, preds2)
rmse_m2 = np.sqrt(np.mean((y2 - preds2)**2))
mae_m2  = np.mean(np.abs(y2 - preds2))
rel_imp = np.abs(lr2.coef_) / np.abs(lr2.coef_).sum()
print(f"  R²   = {r2_m2:.4f}  ({r2_m2*100:.1f}% variance explained)")
print(f"  RMSE = {rmse_m2:.4f}  ({rmse_m2*82:.1f} wins)")
print(f"  MAE  = {mae_m2:.4f}  ({mae_m2*82:.1f} wins)")
print(f"  Feature importance:  cohesion={rel_imp[0]:.1%}   prior_win_pct={rel_imp[1]:.1%}")

# LOOCV model 2
print()
print("LOOCV by season — Model 2 (cohesion + prior win%)")
print("-" * 38)
SEASONS_FULL = sorted(set(r["season"] for r in rows_full))
loocv_preds_2 = []
for held in SEASONS_FULL:
    train = [r for r in rows_full if r["season"] != held]
    test  = [r for r in rows_full if r["season"] == held]
    if len(train) < 10 or len(test) < 2:
        continue
    X_tr = np.array([[r["cohesion"], r["prior_win_pct"]] for r in train])
    y_tr = np.array([r["win_pct"] for r in train])
    X_te = np.array([[r["cohesion"], r["prior_win_pct"]] for r in test])
    y_te = np.array([r["win_pct"] for r in test])
    m = Pipeline([("sc", StandardScaler()), ("lr", Ridge(alpha=1.0))])
    m.fit(X_tr, y_tr); preds = m.predict(X_te)
    for r, p in zip(test, preds):
        loocv_preds_2.append({"season": r["season"], "team": r["team"],
                               "actual": r["win_pct"], "pred": p})

all_act2  = np.array([x["actual"] for x in loocv_preds_2])
all_pred2 = np.array([x["pred"]   for x in loocv_preds_2])
print(f"  Overall LOOCV  RMSE={np.sqrt(np.mean((all_act2-all_pred2)**2)):.4f}  "
      f"MAE={np.mean(np.abs(all_act2-all_pred2)):.4f}  "
      f"R²={r2_score(all_act2,all_pred2):.4f}")

# ── 2025-26 predictions ───────────────────────────────────────────────────────
print()
print("=" * 60)
print("2025-26 PREDICTED WIN% (pre-season, cohesion only)")
print("=" * 60)

PLAYOFF_TEAMS_2026 = [
    "DET","BOS","NYK","CLE","TOR","ATL","PHI","ORL",
    "OKC","SAS","DEN","LAL","HOU","MIN","PHX","POR",
]
COH_2026 = {
    "BOS":0.0368,"PHI":0.0351,"DEN":0.0335,"CLE":0.0299,
    "NYK":0.0275,"MIN":0.0261,"ORL":0.0243,"TOR":0.0237,
    "HOU":0.0217,"DET":0.0176,"OKC":0.0173,"LAL":0.0168,
    "ATL":0.0166,"SAS":0.0156,"POR":0.0134,"PHX":0.0120,
}

# Actual 2025-26 win% from cache
sc_2026 = standings_cache.get("2026", {})
actual_2026 = {}
for team in PLAYOFF_TEAMS_2026:
    entry = sc_2026.get(NORM.get(team, team)) or sc_2026.get(team)
    if isinstance(entry, dict):
        actual_2026[team] = entry.get("win_pct")

# Predict with Model 1 (cohesion only)
pred_rows = []
for team in PLAYOFF_TEAMS_2026:
    coh = COH_2026.get(team, 0.015)
    pred_wp = slope * coh + intercept

    # Prior season win% for model 2
    prior_wp_2026, _, _ = get_win_pct(2025, team)

    # Confidence interval from OLS residual SE
    ci_half = 1.96 * se * np.sqrt(1 + 1/len(coh_arr) +
              (coh - np.mean(coh_arr))**2 / np.sum((coh_arr - np.mean(coh_arr))**2))

    actual = actual_2026.get(team)
    conf = "East" if team in ["DET","BOS","NYK","CLE","TOR","ATL","PHI","ORL"] else "West"
    pred_rows.append({
        "team": team, "conf": conf, "cohesion": coh,
        "pred_wp": pred_wp, "ci": ci_half,
        "pred_wins": round(pred_wp * 82),
        "actual_wp": actual,
        "actual_wins": round(actual * 82) if actual else None,
        "prior_wp": prior_wp_2026,
    })

pred_rows.sort(key=lambda x: -x["pred_wp"])

print(f"{'Team':>5}  {'Conf':>4}  {'Cohesion':>8}  {'PredWin%':>8}  {'CI±':>5}  "
      f"{'PredW':>5}  {'ActualW%':>8}  {'ActualW':>7}  {'Err':>5}")
print("-" * 80)
errs = []
for r in pred_rows:
    act_str  = f"{r['actual_wp']:.3f}" if r['actual_wp'] else "  N/A"
    actw_str = f"{r['actual_wins']:>7}" if r['actual_wins'] else "    N/A"
    err_str  = ""
    if r['actual_wp']:
        err = r['pred_wp'] - r['actual_wp']
        errs.append(err)
        err_str = f"{err:+.3f}"
    print(f"{r['team']:>5}  {r['conf']:>4}  {r['cohesion']:>8.4f}  "
          f"{r['pred_wp']:>8.3f}  {r['ci']:.3f}  "
          f"{r['pred_wins']:>5}  {act_str:>8}  {actw_str}  {err_str:>5}")

if errs:
    print("-" * 80)
    print(f"  2025-26 prediction error:  MAE={np.mean(np.abs(errs)):.3f}  "
          f"({np.mean(np.abs(errs))*82:.1f} wins)  "
          f"RMSE={np.sqrt(np.mean(np.array(errs)**2)):.3f}")
    print(f"  (note: model trained on playoff teams only — predictions outside ~0.40–0.75 may be off)")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Cohesion Score → Regular Season Win% Prediction", fontsize=13, fontweight="bold")

# Plot 1: scatter all data + regression line
ax = axes[0]
ax.scatter(coh_arr, wp_arr, alpha=0.35, s=18, color="steelblue", edgecolors="none", label="Historical")
xs = np.linspace(coh_arr.min(), coh_arr.max(), 200)
ax.plot(xs, slope*xs + intercept, "r-", lw=2, label=f"OLS fit (R²={r2:.2f})")
# Prediction band
pi = 1.96 * rmse * np.sqrt(1 + 1/len(coh_arr) +
     (xs - np.mean(coh_arr))**2 / np.sum((coh_arr - np.mean(coh_arr))**2))
ax.fill_between(xs, slope*xs+intercept-pi, slope*xs+intercept+pi, alpha=0.12, color="red", label="95% PI")
# 2026 teams
for r in pred_rows:
    color = "gold" if r["conf"] == "West" else "limegreen"
    ax.scatter(r["cohesion"], r["pred_wp"], s=55, color=color,
               edgecolors="black", linewidths=0.6, zorder=5)
    ax.annotate(r["team"], (r["cohesion"], r["pred_wp"]),
                fontsize=6.5, ha="left", va="bottom",
                xytext=(3, 2), textcoords="offset points")
ax.set_xlabel("Cohesion Score"); ax.set_ylabel("Regular Season Win%")
ax.set_title(f"Cohesion → Win%\nr={r_val:.3f}  p={p_val:.2e}")
ax.legend(fontsize=8)

# Plot 2: LOOCV predicted vs actual
ax = axes[1]
ax.scatter(all_pred, all_act, alpha=0.4, s=16, color="steelblue", edgecolors="none")
lims = [min(all_pred.min(), all_act.min())-0.02, max(all_pred.max(), all_act.max())+0.02]
ax.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
ax.set_xlabel("Predicted Win%"); ax.set_ylabel("Actual Win%")
ax.set_title(f"LOOCV: Predicted vs Actual\nR²={r2_score(all_act, all_pred):.3f}  "
             f"MAE={np.mean(np.abs(all_act-all_pred)):.3f}")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.legend(fontsize=9)

# Plot 3: 2026 predicted vs actual (where available)
ax = axes[2]
teams_with_actual = [r for r in pred_rows if r["actual_wp"]]
if teams_with_actual:
    colors = ["gold" if r["conf"]=="West" else "limegreen" for r in teams_with_actual]
    ax.scatter([r["pred_wp"] for r in teams_with_actual],
               [r["actual_wp"] for r in teams_with_actual],
               c=colors, s=60, edgecolors="black", linewidths=0.7, zorder=4)
    for r in teams_with_actual:
        ax.annotate(r["team"], (r["pred_wp"], r["actual_wp"]),
                    fontsize=7.5, ha="left", xytext=(3,2), textcoords="offset points")
    lims2 = [0.40, 0.85]
    ax.plot(lims2, lims2, "r--", lw=1.5)
    ax.set_xlabel("Predicted Win% (pre-season)"); ax.set_ylabel("Actual Win%")
    ax.set_title(f"2025-26: Predicted vs Actual\n(gold=West, green=East)")
    ax.set_xlim(lims2); ax.set_ylim(lims2)

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), "predict_winpct.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nChart saved to predict_winpct.png")

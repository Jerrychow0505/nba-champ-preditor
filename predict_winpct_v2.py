"""
Pre-season win% prediction — v2
Features (all knowable before the season tip-off):
  1. Cohesion score
  2. Prior season win%
  3. Prior season playoff depth  (0=missed, 1=quarterfinal, 2=conf-finals, 3=finalist, 4=champion)
  4. Rolling 3-year playoff score (weighted recency: 0.6/0.3/0.1)

Compare four models:
  M1 — cohesion only
  M2 — cohesion + prior win%
  M3 — cohesion + prior win% + prior playoff depth
  M4 — cohesion + prior win% + 3yr rolling playoff score

Evaluation: LOOCV by season (train on 25, predict on 1).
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

DEPTH_MAP = {"quarterfinal": 1, "semifinal": 2, "finalist": 3, "champion": 4}

# ── Load raw data ─────────────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
players_data = conn.execute("""
    SELECT ps.season, ps.team_id, ps.years_on_team, ps.salary_pct, ps.is_homegrown
    FROM player_seasons ps WHERE ps.salary_pct IS NOT NULL AND ps.years_on_team > 0
""").fetchall()

# All playoff results: {(season, team_id): depth}
playoff_depth = {}
for season, team_id, result in conn.execute("SELECT season, team_id, result FROM playoff_teams"):
    norm_t = NORM.get(team_id, team_id)
    playoff_depth[(season, team_id)]  = DEPTH_MAP.get(result, 0)
    playoff_depth[(season, norm_t)]   = DEPTH_MAP.get(result, 0)

conn.close()

with open(CACHE_PATH) as f:
    standings_cache = json.load(f)

# Cohesion scores
roster_data = {}
for season, team_id, years, sal_pct, homegrown in players_data:
    roster_data.setdefault(season, {}).setdefault(team_id, []).append((years, sal_pct, homegrown))

cohesion = {}
for season, teams in roster_data.items():
    cohesion[season] = {}
    for team_id, plist in teams.items():
        total = sum(
            (y**ALPHA)*(s**BETA)*(GAMMA if h else 1.0)
            for y, s, h in plist if s and s > 0
        )
        cohesion[season][team_id] = total / 15

def get_win_pct(season, team_id):
    sc = standings_cache.get(str(season), {})
    norm_t = NORM.get(team_id, team_id)
    entry = sc.get(norm_t) or sc.get(team_id)
    if isinstance(entry, dict):
        return entry.get("win_pct")
    return None

def get_prior_depth(season, team_id):
    """Playoff depth achieved the previous season (0 if missed)."""
    norm_t = NORM.get(team_id, team_id)
    return playoff_depth.get((season-1, team_id),
           playoff_depth.get((season-1, norm_t), 0))

def get_rolling_playoff(season, team_id, years=3, weights=(0.6, 0.3, 0.1)):
    """Weighted rolling playoff score over last `years` seasons."""
    norm_t = NORM.get(team_id, team_id)
    score = 0.0
    for i, w in enumerate(weights, 1):
        d = playoff_depth.get((season-i, team_id),
            playoff_depth.get((season-i, norm_t), 0))
        score += w * d
    return score

# ── Build dataset ─────────────────────────────────────────────────────────────
rows = []
for season in sorted(cohesion.keys()):
    for team_id, coh in cohesion[season].items():
        wp      = get_win_pct(season, team_id)
        prior_wp= get_win_pct(season-1, team_id)
        if wp is None or prior_wp is None:
            continue
        pd_prev  = get_prior_depth(season, team_id)
        roll3    = get_rolling_playoff(season, team_id)
        rows.append({
            "season": season, "team": team_id,
            "cohesion": coh, "win_pct": wp,
            "prior_wp": prior_wp,
            "prior_depth": float(pd_prev),
            "roll3": roll3,
        })

SEASONS = sorted(set(r["season"] for r in rows))
print(f"Dataset: {len(rows)} team-seasons across {len(SEASONS)} seasons\n")

# ── LOOCV engine ──────────────────────────────────────────────────────────────
def loocv(rows, feature_keys):
    preds_all, acts_all = [], []
    for held in SEASONS:
        train = [r for r in rows if r["season"] != held]
        test  = [r for r in rows if r["season"] == held]
        if len(train) < 10 or len(test) < 2:
            continue
        X_tr = np.array([[r[k] for k in feature_keys] for r in train])
        y_tr = np.array([r["win_pct"] for r in train])
        X_te = np.array([[r[k] for k in feature_keys] for r in test])
        y_te = np.array([r["win_pct"] for r in test])
        m = Pipeline([("sc", StandardScaler()), ("lr", Ridge(alpha=1.0))])
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)
        preds_all.extend(preds.tolist())
        acts_all.extend(y_te.tolist())
    p = np.array(preds_all); a = np.array(acts_all)
    return p, a, {
        "rmse": float(np.sqrt(np.mean((a-p)**2))),
        "mae":  float(np.mean(np.abs(a-p))),
        "r2":   float(r2_score(a, p)),
    }

models = {
    "M1 cohesion":                    ["cohesion"],
    "M2 + prior win%":                ["cohesion", "prior_wp"],
    "M3 + prior playoff depth":       ["cohesion", "prior_wp", "prior_depth"],
    "M4 + 3yr rolling playoff score": ["cohesion", "prior_wp", "roll3"],
}

print("=" * 68)
print("MODEL COMPARISON  (LOOCV by season)")
print("=" * 68)
print(f"{'Model':<36}  {'RMSE':>6}  {'MAE':>6}  {'R²':>6}  {'RMSE(W)':>7}  {'MAE(W)':>6}")
print("-" * 68)

model_results = {}
for label, feats in models.items():
    pred, act, m = loocv(rows, feats)
    model_results[label] = (pred, act, m, feats)
    print(f"{label:<36}  {m['rmse']:.4f}  {m['mae']:.4f}  {m['r2']:>6.3f}"
          f"  {m['rmse']*82:>5.1f}W  {m['mae']*82:>4.1f}W")

# ── Feature importance for best model ────────────────────────────────────────
best_label = "M4 + 3yr rolling playoff score"
feat_keys = models[best_label]
X_all = np.array([[r[k] for k in feat_keys] for r in rows])
y_all = np.array([r["win_pct"] for r in rows])
sc = StandardScaler(); lr = Ridge(alpha=1.0)
lr.fit(sc.fit_transform(X_all), y_all)
rel_imp = np.abs(lr.coef_) / np.abs(lr.coef_).sum()

print()
print(f"Feature importance in {best_label}:")
for feat, imp in zip(feat_keys, rel_imp):
    print(f"  {feat:<30}  {imp:.1%}")

# ── Per-season RMSE for M2 vs M4 ─────────────────────────────────────────────
print()
print("=" * 68)
print("Per-season RMSE: M2 (prior win% only) vs M4 (+ 3yr playoff score)")
print("=" * 68)
print(f"{'Season':>6}  {'N':>2}  {'M2 RMSE':>8}  {'M4 RMSE':>8}  {'Δ (M4-M2)':>10}  {'Better':>6}")
print("-" * 55)

m2_feats = models["M2 + prior win%"]
m4_feats = models["M4 + 3yr rolling playoff score"]

for held in SEASONS:
    train2 = [r for r in rows if r["season"] != held]
    test   = [r for r in rows if r["season"] == held]
    if len(train2) < 10 or len(test) < 2:
        continue
    y_te = np.array([r["win_pct"] for r in test])

    def season_rmse(feat_keys):
        X_tr = np.array([[r[k] for k in feat_keys] for r in train2])
        y_tr = np.array([r["win_pct"] for r in train2])
        X_te = np.array([[r[k] for k in feat_keys] for r in test])
        m = Pipeline([("sc", StandardScaler()), ("lr", Ridge(alpha=1.0))])
        m.fit(X_tr, y_tr)
        return np.sqrt(np.mean((y_te - m.predict(X_te))**2))

    r2_rmse = season_rmse(m2_feats)
    r4_rmse = season_rmse(m4_feats)
    delta = r4_rmse - r2_rmse
    winner = "M4 ✓" if delta < -0.001 else ("M2 ✓" if delta > 0.001 else "tie")
    print(f"{held:>6}  {len(test):>2}  {r2_rmse:>8.4f}  {r4_rmse:>8.4f}  {delta:>+10.4f}  {winner:>6}")

# ── 2025-26 prediction ────────────────────────────────────────────────────────
print()
print("=" * 68)
print("2025-26 PREDICTED WIN%  (pre-season, M4: cohesion + prior win% + 3yr playoffs)")
print("=" * 68)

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

# Train full model on all 2000-2025 data
X_train = np.array([[r[k] for k in m4_feats] for r in rows])
y_train = np.array([r["win_pct"] for r in rows])
full_model = Pipeline([("sc", StandardScaler()), ("lr", Ridge(alpha=1.0))])
full_model.fit(X_train, y_train)

sc_2026 = standings_cache.get("2026", {})

pred_rows = []
for team in PLAYOFF_TEAMS_2026:
    coh     = COH_2026.get(team, 0.015)
    prior_wp_val = get_win_pct(2025, team)
    prior_d = get_prior_depth(2026, team)    # 2025 playoff depth
    roll3_v = get_rolling_playoff(2026, team) # weighted 2025/2024/2023

    if prior_wp_val is None:
        prior_wp_val = 0.5  # fallback

    feats_2026 = np.array([[coh, prior_wp_val, roll3_v]])
    pred_wp = float(full_model.predict(feats_2026)[0])
    pred_wp = max(0.25, min(0.85, pred_wp))

    # Actual 2025-26 win%
    norm_t = NORM.get(team, team)
    entry = sc_2026.get(norm_t) or sc_2026.get(team)
    actual_wp = entry.get("win_pct") if isinstance(entry, dict) else None

    conf = "East" if team in ["DET","BOS","NYK","CLE","TOR","ATL","PHI","ORL"] else "West"
    pred_rows.append({
        "team": team, "conf": conf,
        "cohesion": coh,
        "prior_wp": prior_wp_val,
        "prior_depth": prior_d,
        "roll3": round(roll3_v, 3),
        "pred_wp": pred_wp,
        "actual_wp": actual_wp,
    })

pred_rows.sort(key=lambda x: -x["pred_wp"])

conf_sym = {"East": "E", "West": "W"}
print(f"{'Rk':>2}  {'Team':>5}  {'C':>1}  {'PriorWin%':>9}  {'PriorDepth':>10}  "
      f"{'Roll3Ply':>8}  {'PredWin%':>8}  {'PredW':>5}  {'ActualW%':>8}  {'Err':>5}")
print("-" * 85)

errs = []
for i, r in enumerate(pred_rows, 1):
    depth_str = {0:"missed",1:"QF",2:"SF",3:"Final",4:"Champ"}.get(int(r["prior_depth"]), "?")
    act_str = f"{r['actual_wp']:.3f}" if r['actual_wp'] else "  N/A"
    err_str = ""
    if r['actual_wp']:
        e = r['pred_wp'] - r['actual_wp']
        errs.append(e)
        err_str = f"{e:+.3f}"
    print(f"{i:>2}  {r['team']:>5}  {conf_sym[r['conf']]}  "
          f"{r['prior_wp']:>9.3f}  {depth_str:>10}  "
          f"{r['roll3']:>8.3f}  {r['pred_wp']:>8.3f}  "
          f"{round(r['pred_wp']*82):>5}  {act_str:>8}  {err_str:>5}")

if errs:
    print("-" * 85)
    mae_26 = np.mean(np.abs(errs))
    rmse_26 = np.sqrt(np.mean(np.array(errs)**2))
    print(f"  2025-26 error:  MAE={mae_26:.3f} ({mae_26*82:.1f}W)   RMSE={rmse_26:.3f} ({rmse_26*82:.1f}W)")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Pre-Season Win% Prediction — Adding Playoff History", fontsize=13, fontweight="bold")

# Plot 1: LOOCV R² comparison bar
ax = axes[0]
labels_short = ["M1\nCohesion", "M2\n+Prior W%", "M3\n+Playoff\nDepth", "M4\n+3yr\nPlayoff"]
r2s = [model_results[k][2]["r2"] for k in models]
maes = [model_results[k][2]["mae"]*82 for k in models]
colors = ["#c0c0c0", "#7fbfff", "#4fa0e0", "#1a6dbf"]
bars = ax.bar(labels_short, r2s, color=colors, edgecolor="grey", linewidth=0.6)
for bar, v in zip(bars, r2s):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
            f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_ylabel("R² (LOOCV)")
ax.set_title("Model Comparison — R²")
ax.set_ylim(0, max(r2s)*1.3)
ax.yaxis.grid(True, linestyle="--", alpha=0.4)

# Plot 2: LOOCV MAE comparison
ax = axes[1]
bars2 = ax.bar(labels_short, maes, color=colors, edgecolor="grey", linewidth=0.6)
for bar, v in zip(bars2, maes):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
            f"{v:.1f}W", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_ylabel("MAE (wins in 82-game season)")
ax.set_title("Model Comparison — MAE")
ax.yaxis.grid(True, linestyle="--", alpha=0.4)

# Plot 3: 2025-26 predicted vs actual (M4)
ax = axes[2]
teams_w_actual = [r for r in pred_rows if r["actual_wp"]]
if teams_w_actual:
    colors_2026 = ["gold" if r["conf"]=="West" else "limegreen" for r in teams_w_actual]
    ax.scatter([r["pred_wp"] for r in teams_w_actual],
               [r["actual_wp"] for r in teams_w_actual],
               c=colors_2026, s=65, edgecolors="black", linewidths=0.7, zorder=4)
    for r in teams_w_actual:
        ax.annotate(r["team"], (r["pred_wp"], r["actual_wp"]),
                    fontsize=7, ha="left", xytext=(3,2), textcoords="offset points")
    lims = [0.42, 0.82]
    ax.plot(lims, lims, "r--", lw=1.5, label="Perfect")
    ax.set_xlabel("Predicted Win% (M4, pre-season)")
    ax.set_ylabel("Actual Win% 2025-26")
    ax.set_title(f"2025-26: M4 Prediction\nMAE={mae_26:.3f} ({mae_26*82:.1f}W)")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.legend(fontsize=9)

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), "predict_winpct_v2.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nChart saved to predict_winpct_v2.png")

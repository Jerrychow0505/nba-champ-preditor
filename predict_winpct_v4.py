"""
Pre-season win% prediction — v4
Captures the "elite player on underperforming team → breakout" pattern.

Key insight: Wembanyama had BPM +6.5 but SAS won only 34 games (.415).
A model that sees both signals linearly gets anchored on .415.
We need it to learn: big BPM gap above team record = future improvement.

New features:
  bpm_gap  = max_bpm × (1 - prior_win_pct)
             High when franchise player outperforms their team.
             Wemby: 6.5 × 0.585 = 3.8   SGA: 11.5 × 0.171 = 2.0

Models compared (all LOOCV):
  M5c  — linear: cohesion + prior_wp + roll3 + max_bpm + vorp_top3
  M6a  — M5c + bpm_gap interaction term (manual)
  M6b  — all features × polynomial degree-2 + Ridge (all interactions)
  M6c  — Random Forest
  M6d  — Gradient Boosting
"""
import sqlite3, os, json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

DB_PATH     = os.path.join(os.path.dirname(__file__), "nba_champ.db")
CACHE_PATH  = os.path.join(os.path.dirname(__file__), "standings_cache.json")
STATS_CACHE = os.path.join(os.path.dirname(__file__), "player_stats_cache.json")

ALPHA, BETA, GAMMA = 0.1, 1.8, 1.25
NORM = {"NJN":"BKN","SEA":"OKC","NOH":"NOP","NOK":"NOP","VAN":"MEM","CHA":"CHO","CHH":"CHO"}
DEPTH_MAP = {"quarterfinal":1,"semifinal":2,"finalist":3,"champion":4}

# ── Load data ─────────────────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
players_data = conn.execute("""
    SELECT ps.season, ps.team_id, ps.years_on_team, ps.salary_pct, ps.is_homegrown
    FROM player_seasons ps WHERE ps.salary_pct IS NOT NULL AND ps.years_on_team > 0
""").fetchall()
playoff_depth = {}
for season, team_id, result in conn.execute("SELECT season, team_id, result FROM playoff_teams"):
    d = DEPTH_MAP.get(result, 0)
    t = NORM.get(team_id, team_id)
    playoff_depth[(season, t)] = d
    playoff_depth[(season, team_id)] = d
conn.close()

with open(CACHE_PATH)  as f: standings_cache = json.load(f)
with open(STATS_CACHE) as f: stats_cache     = json.load(f)

# Cohesion
roster_data = {}
for season, team_id, years, sal_pct, hg in players_data:
    roster_data.setdefault(season, {}).setdefault(team_id, []).append((years, sal_pct, hg))
cohesion = {}
for season, teams in roster_data.items():
    cohesion[season] = {}
    for team_id, plist in teams.items():
        total = sum((y**ALPHA)*(s**BETA)*(GAMMA if h else 1.0)
                    for y, s, h in plist if s and s > 0)
        cohesion[season][team_id] = total / 15

def get_win_pct(season, team_id):
    sc = standings_cache.get(str(season), {})
    entry = sc.get(NORM.get(team_id, team_id)) or sc.get(team_id)
    return entry.get("win_pct") if isinstance(entry, dict) else None

def get_rolling_playoff(season, team_id, weights=(0.6, 0.3, 0.1)):
    t = NORM.get(team_id, team_id)
    return sum(w * playoff_depth.get((season-i, t),
                   playoff_depth.get((season-i, team_id), 0))
               for i, w in enumerate(weights, 1))

def get_star_features(prior_season, team_id, min_mp=500):
    data = stats_cache.get(str(prior_season), [])
    t = NORM.get(team_id, team_id)
    team_rows = [r for r in data
                 if (r["team"] == t or r["team"] == team_id)
                 and r.get("mp", 0) >= min_mp]
    if not team_rows:
        return 0.0, 0.0
    bpms  = sorted([r["bpm"]  for r in team_rows], reverse=True)
    vorps = sorted([r["vorp"] for r in team_rows], reverse=True)
    return bpms[0], sum(vorps[:3])

# ── Build dataset ─────────────────────────────────────────────────────────────
rows = []
for season in sorted(cohesion.keys()):
    for team_id, coh in cohesion[season].items():
        wp       = get_win_pct(season, team_id)
        prior_wp = get_win_pct(season - 1, team_id)
        if wp is None or prior_wp is None:
            continue
        roll3          = get_rolling_playoff(season, team_id)
        max_bpm, vorp3 = get_star_features(season - 1, team_id)
        # Interaction: franchise player quality ABOVE what team record suggests
        bpm_gap = max_bpm * (1.0 - prior_wp)
        rows.append({
            "season": season, "team": team_id,
            "win_pct":   wp,
            "cohesion":  coh,
            "prior_wp":  prior_wp,
            "roll3":     roll3,
            "max_bpm":   max_bpm,
            "vorp_top3": vorp3,
            "bpm_gap":   bpm_gap,
        })

SEASONS = sorted(set(r["season"] for r in rows))
print(f"Dataset: {len(rows)} team-seasons across {len(SEASONS)} seasons\n")

# ── LOOCV engine ──────────────────────────────────────────────────────────────
def loocv_linear(rows, feature_keys, alpha=1.0):
    preds_all, acts_all = [], []
    for held in SEASONS:
        train = [r for r in rows if r["season"] != held]
        test  = [r for r in rows if r["season"] == held]
        if len(train) < 10 or not test:
            continue
        X_tr = np.array([[r[k] for k in feature_keys] for r in train])
        y_tr = np.array([r["win_pct"] for r in train])
        X_te = np.array([[r[k] for k in feature_keys] for r in test])
        y_te = np.array([r["win_pct"] for r in test])
        m = Pipeline([("sc", StandardScaler()), ("lr", Ridge(alpha=alpha))])
        m.fit(X_tr, y_tr)
        preds_all.extend(m.predict(X_te).tolist())
        acts_all.extend(y_te.tolist())
    p, a = np.array(preds_all), np.array(acts_all)
    return p, a

def loocv_tree(rows, feature_keys, model_fn):
    preds_all, acts_all = [], []
    for held in SEASONS:
        train = [r for r in rows if r["season"] != held]
        test  = [r for r in rows if r["season"] == held]
        if len(train) < 10 or not test:
            continue
        X_tr = np.array([[r[k] for k in feature_keys] for r in train])
        y_tr = np.array([r["win_pct"] for r in train])
        X_te = np.array([[r[k] for k in feature_keys] for r in test])
        y_te = np.array([r["win_pct"] for r in test])
        m = model_fn()
        m.fit(X_tr, y_tr)
        preds_all.extend(m.predict(X_te).tolist())
        acts_all.extend(y_te.tolist())
    p, a = np.array(preds_all), np.array(acts_all)
    return p, a

def metrics(p, a):
    return {"rmse": float(np.sqrt(np.mean((a-p)**2))),
            "mae":  float(np.mean(np.abs(a-p))),
            "r2":   float(r2_score(a, p))}

BASE_FEATS = ["cohesion","prior_wp","roll3","max_bpm","vorp_top3"]
GAP_FEATS  = BASE_FEATS + ["bpm_gap"]

# Build poly features
X_base = np.array([[r[k] for k in GAP_FEATS] for r in rows])
y_all  = np.array([r["win_pct"] for r in rows])

print("=" * 70)
print("MODEL COMPARISON  (LOOCV by season)")
print("=" * 70)
print(f"{'Model':<44}  {'RMSE':>6}  {'MAE':>6}  {'R²':>6}  {'MAE(W)':>7}")
print("-" * 70)

model_runs = {}

# M5c baseline
p, a = loocv_linear(rows, BASE_FEATS)
m = metrics(p, a)
model_runs["M5c  linear (no interaction)"] = (p, a, m)
print(f"{'M5c  linear (no interaction)':<44}  {m['rmse']:.4f}  {m['mae']:.4f}  {m['r2']:.3f}  {m['mae']*82:>5.1f}W")

# M6a: + bpm_gap
p, a = loocv_linear(rows, GAP_FEATS)
m = metrics(p, a)
model_runs["M6a  + bpm_gap interaction"] = (p, a, m)
print(f"{'M6a  + bpm_gap interaction':<44}  {m['rmse']:.4f}  {m['mae']:.4f}  {m['r2']:.3f}  {m['mae']*82:>5.1f}W")

# M6b: polynomial degree-2 + Ridge
def poly_loocv(rows, feat_keys, degree=2, alpha=5.0):
    preds_all, acts_all = [], []
    for held in SEASONS:
        train = [r for r in rows if r["season"] != held]
        test  = [r for r in rows if r["season"] == held]
        if len(train) < 10 or not test: continue
        X_tr = np.array([[r[k] for k in feat_keys] for r in train])
        y_tr = np.array([r["win_pct"] for r in train])
        X_te = np.array([[r[k] for k in feat_keys] for r in test])
        y_te = np.array([r["win_pct"] for r in test])
        m = Pipeline([("sc", StandardScaler()),
                      ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                      ("lr", Ridge(alpha=alpha))])
        m.fit(X_tr, y_tr)
        preds_all.extend(m.predict(X_te).tolist())
        acts_all.extend(y_te.tolist())
    return np.array(preds_all), np.array(acts_all)

p, a = poly_loocv(rows, GAP_FEATS, degree=2, alpha=5.0)
m = metrics(p, a)
model_runs["M6b  polynomial deg-2 + Ridge"] = (p, a, m)
print(f"{'M6b  polynomial deg-2 + Ridge':<44}  {m['rmse']:.4f}  {m['mae']:.4f}  {m['r2']:.3f}  {m['mae']*82:>5.1f}W")

# M6c: Random Forest
p, a = loocv_tree(rows, GAP_FEATS,
    lambda: RandomForestRegressor(n_estimators=300, max_depth=4,
                                  min_samples_leaf=5, random_state=42))
m = metrics(p, a)
model_runs["M6c  Random Forest"] = (p, a, m)
print(f"{'M6c  Random Forest':<44}  {m['rmse']:.4f}  {m['mae']:.4f}  {m['r2']:.3f}  {m['mae']*82:>5.1f}W")

# M6d: Gradient Boosting
p, a = loocv_tree(rows, GAP_FEATS,
    lambda: GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                      learning_rate=0.05, subsample=0.8,
                                      min_samples_leaf=5, random_state=42))
m = metrics(p, a)
model_runs["M6d  Gradient Boosting"] = (p, a, m)
print(f"{'M6d  Gradient Boosting':<44}  {m['rmse']:.4f}  {m['mae']:.4f}  {m['r2']:.3f}  {m['mae']*82:>5.1f}W")

# ── Feature importance (best linear) ─────────────────────────────────────────
print()
print("Feature importance — M6a (linear + bpm_gap):")
sc_fi = StandardScaler(); lr_fi = Ridge(alpha=1.0)
lr_fi.fit(sc_fi.fit_transform(np.array([[r[k] for k in GAP_FEATS] for r in rows])), y_all)
imp = np.abs(lr_fi.coef_) / np.abs(lr_fi.coef_).sum()
for feat, i in sorted(zip(GAP_FEATS, imp), key=lambda x: -x[1]):
    print(f"  {feat:<25}  {i:.1%}")

# ── RF feature importance ─────────────────────────────────────────────────────
print()
print("Feature importance — M6c (Random Forest):")
rf_fi = RandomForestRegressor(n_estimators=300, max_depth=4,
                               min_samples_leaf=5, random_state=42)
rf_fi.fit(np.array([[r[k] for k in GAP_FEATS] for r in rows]), y_all)
rf_imp = rf_fi.feature_importances_
for feat, i in sorted(zip(GAP_FEATS, rf_imp), key=lambda x: -x[1]):
    print(f"  {feat:<25}  {i:.1%}")

# ── 2025-26 predictions using best model (M6a or M6d, whichever is better) ───
best_model_label = min(model_runs, key=lambda k: model_runs[k][2]["mae"])
print(f"\nBest LOOCV model: {best_model_label}")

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

def predict_2026(model_label):
    feats = GAP_FEATS
    X_tr  = np.array([[r[k] for k in feats] for r in rows])
    y_tr  = np.array([r["win_pct"] for r in rows])

    if "Random Forest" in model_label:
        mdl = RandomForestRegressor(n_estimators=300, max_depth=4,
                                     min_samples_leaf=5, random_state=42)
        mdl.fit(X_tr, y_tr)
    elif "Gradient" in model_label:
        mdl = GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                         learning_rate=0.05, subsample=0.8,
                                         min_samples_leaf=5, random_state=42)
        mdl.fit(X_tr, y_tr)
    elif "poly" in model_label.lower() or "polynomial" in model_label.lower():
        mdl = Pipeline([("sc", StandardScaler()),
                        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                        ("lr", Ridge(alpha=5.0))])
        mdl.fit(X_tr, y_tr)
    else:
        mdl = Pipeline([("sc", StandardScaler()), ("lr", Ridge(alpha=1.0))])
        mdl.fit(X_tr, y_tr)

    sc_2026 = standings_cache.get("2026", {})
    pred_rows = []
    for team in PLAYOFF_TEAMS_2026:
        coh      = COH_2026.get(team, 0.015)
        prior_wp = get_win_pct(2025, team) or 0.5
        roll3    = get_rolling_playoff(2026, team)
        max_bpm, vorp3 = get_star_features(2025, team)
        bpm_gap  = max_bpm * (1.0 - prior_wp)

        fv = np.array([[coh, prior_wp, roll3, max_bpm, vorp3, bpm_gap]])
        pred_wp = float(mdl.predict(fv)[0])
        pred_wp = max(0.25, min(0.88, pred_wp))

        entry = sc_2026.get(NORM.get(team, team)) or sc_2026.get(team)
        actual_wp = entry.get("win_pct") if isinstance(entry, dict) else None
        conf = "E" if team in ["DET","BOS","NYK","CLE","TOR","ATL","PHI","ORL"] else "W"
        pred_rows.append({
            "team": team, "conf": conf,
            "prior_wp": prior_wp, "max_bpm": max_bpm, "bpm_gap": round(bpm_gap, 2),
            "pred_wp": pred_wp, "actual_wp": actual_wp,
        })
    return pred_rows

# Show predictions for all models side-by-side
print()
print("=" * 88)
print("2025-26 PREDICTIONS — ALL MODELS  (focus: SAS and DET)")
print("=" * 88)
model_preds = {}
for label in model_runs:
    model_preds[label] = predict_2026(label)

# Header
team_order = PLAYOFF_TEAMS_2026  # will sort by best model
header = f"{'Team':>4}  {'BPM':>5}  {'Gap':>5}  {'Actual':>6}  "
header += "  ".join(f"{k.split()[0]:>6}" for k in model_runs)
print(header)
print("-" * 88)

# Sort by actual win% for clarity
all_preds_by_team = {
    team: {label: next(r["pred_wp"] for r in model_preds[label] if r["team"]==team)
           for label in model_runs}
    for team in PLAYOFF_TEAMS_2026
}
bpm_map  = {r["team"]: r["max_bpm"] for r in model_preds[list(model_runs.keys())[0]]}
gap_map  = {r["team"]: r["bpm_gap"] for r in model_preds[list(model_runs.keys())[0]]}
act_map  = {r["team"]: r["actual_wp"] for r in model_preds[list(model_runs.keys())[0]]}
teams_sorted = sorted(PLAYOFF_TEAMS_2026, key=lambda t: -(act_map.get(t) or 0))

for team in teams_sorted:
    act = act_map.get(team)
    act_str = f"{act:.3f}" if act else "  N/A"
    pred_strs = "  ".join(f"{all_preds_by_team[team][k]:.3f}" for k in model_runs)
    print(f"{team:>4}  {bpm_map[team]:>+5.1f}  {gap_map[team]:>5.2f}  {act_str:>6}  {pred_strs}")

# Error summary per model
print()
print("MAE per model (2025-26):")
for label in model_runs:
    errs = [abs(r["pred_wp"] - r["actual_wp"])
            for r in model_preds[label] if r["actual_wp"]]
    print(f"  {label:<44}  MAE={np.mean(errs):.3f}  ({np.mean(errs)*82:.1f}W)")

# ── Charts ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("v4 Model: Interaction Term + Nonlinear Methods", fontsize=13, fontweight="bold")

labels_short = ["M5c\nLinear", "M6a\n+BPM Gap", "M6b\nPoly-2", "M6c\nRandom\nForest", "M6d\nGrad.\nBoost"]
r2s  = [model_runs[k][2]["r2"]      for k in model_runs]
maes = [model_runs[k][2]["mae"]*82  for k in model_runs]
colors = ["#aacfea","#5aafdb","#2a85bf","#1a5f8a","#0d3d5e"]

# Plot 1: R² bar
ax = axes[0,0]
bars = ax.bar(labels_short, r2s, color=colors, edgecolor="grey", linewidth=0.5)
for bar, v in zip(bars, r2s):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
            f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_ylabel("R² (LOOCV)"); ax.set_title("R² — LOOCV")
ax.set_ylim(0, max(r2s)*1.35); ax.yaxis.grid(True, linestyle="--", alpha=0.4)

# Plot 2: MAE bar
ax = axes[0,1]
bars = ax.bar(labels_short, maes, color=colors, edgecolor="grey", linewidth=0.5)
for bar, v in zip(bars, maes):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
            f"{v:.1f}W", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.set_ylabel("MAE (wins)"); ax.set_title("MAE — LOOCV")
ax.yaxis.grid(True, linestyle="--", alpha=0.4)

# Plot 3: bpm_gap vs win% improvement (scatter)
ax = axes[1,0]
bpm_gaps = [r["bpm_gap"] for r in rows]
wp_improvements = []
for r in rows:
    prior = r["prior_wp"]
    curr  = r["win_pct"]
    wp_improvements.append(curr - prior)
ax.scatter(bpm_gaps, wp_improvements, alpha=0.35, s=14, color="steelblue", edgecolors="none")
# Highlight SAS 2026 and DET 2026
highlights = {"SAS": (3.8, 0.341, "gold"), "DET": (1.8, 0.195, "limegreen")}
for label, (gx, gy, col) in highlights.items():
    ax.scatter(gx, gy, c=col, s=80, edgecolors="black", linewidths=0.8, zorder=5)
    ax.annotate(f"{label} 2026", (gx, gy), fontsize=8, xytext=(4,4), textcoords="offset points")
m_g, b_g = np.polyfit(bpm_gaps, wp_improvements, 1)
xs = np.linspace(min(bpm_gaps), max(bpm_gaps), 100)
ax.plot(xs, m_g*xs+b_g, "r-", lw=1.5)
ax.axhline(0, color="grey", lw=0.8, linestyle="--")
ax.set_xlabel("BPM Gap  (max_bpm × (1−prior_win%))")
ax.set_ylabel("Win% change (current − prior)")
ax.set_title(f"BPM Gap predicts breakouts\nr={np.corrcoef(bpm_gaps,wp_improvements)[0,1]:.3f}")

# Plot 4: 2025-26 SAS/DET predictions across models
ax = axes[1,1]
focus_teams = ["SAS","DET","OKC","BOS","DEN"]
x = np.arange(len(focus_teams))
width = 0.15
cmap = ["#aacfea","#5aafdb","#2a85bf","#1a5f8a","#0d3d5e"]
for mi, (label, color) in enumerate(zip(model_runs, cmap)):
    preds = [all_preds_by_team[t][label] for t in focus_teams]
    ax.bar(x + mi*width, preds, width, label=label.split()[0], color=color,
           edgecolor="grey", linewidth=0.4)
actuals = [act_map.get(t, 0) for t in focus_teams]
ax.plot(x + 2*width, actuals, "r*", markersize=12, label="Actual", zorder=5)
ax.set_xticks(x + 2*width)
ax.set_xticklabels(focus_teams)
ax.set_ylabel("Win%")
ax.set_title("SAS/DET/OKC/BOS/DEN — Model vs Actual")
ax.legend(fontsize=7, ncol=3)
ax.yaxis.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), "predict_winpct_v4.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nChart saved to predict_winpct_v4.png")

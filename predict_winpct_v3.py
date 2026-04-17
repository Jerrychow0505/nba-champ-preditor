"""
Pre-season win% prediction — v3
Adds franchise player features on top of v2:
  5. max_bpm       : prior season best player BPM (star ceiling)
  6. vorp_top3     : prior season top-3 VORP sum (star depth)
  7. has_franchise : 1 if any player had BPM >= 4.0 (All-Star caliber)

Model comparison:
  M4 — cohesion + prior win% + 3yr rolling playoff (baseline from v2)
  M5 — M4 + franchise player features

Key hypothesis: Wembanyama (SAS) and Cade (DET) had elite BPM in 2024-25
despite low salaries — adding BPM should fix those mispredictions.
"""
import sqlite3, os, json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

DB_PATH      = os.path.join(os.path.dirname(__file__), "nba_champ.db")
CACHE_PATH   = os.path.join(os.path.dirname(__file__), "standings_cache.json")
STATS_CACHE  = os.path.join(os.path.dirname(__file__), "player_stats_cache.json")

ALPHA, BETA, GAMMA = 0.1, 1.8, 1.25
NORM = {"NJN":"BKN","SEA":"OKC","NOH":"NOP","NOK":"NOP","VAN":"MEM","CHA":"CHO","CHH":"CHO"}
DEPTH_MAP = {"quarterfinal": 1, "semifinal": 2, "finalist": 3, "champion": 4}

# ── Load data ─────────────────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
players_data = conn.execute("""
    SELECT ps.season, ps.team_id, ps.years_on_team, ps.salary_pct, ps.is_homegrown
    FROM player_seasons ps WHERE ps.salary_pct IS NOT NULL AND ps.years_on_team > 0
""").fetchall()
playoff_depth = {}
for season, team_id, result in conn.execute("SELECT season, team_id, result FROM playoff_teams"):
    d = DEPTH_MAP.get(result, 0)
    playoff_depth[(season, NORM.get(team_id, team_id))] = d
    playoff_depth[(season, team_id)] = d
conn.close()

with open(CACHE_PATH) as f:
    standings_cache = json.load(f)

with open(STATS_CACHE) as f:
    stats_cache = json.load(f)

# Cohesion scores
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

def get_prior_depth(season, team_id):
    t = NORM.get(team_id, team_id)
    return playoff_depth.get((season-1, t), playoff_depth.get((season-1, team_id), 0))

def get_rolling_playoff(season, team_id, weights=(0.6, 0.3, 0.1)):
    t = NORM.get(team_id, team_id)
    return sum(w * playoff_depth.get((season-i, t),
                   playoff_depth.get((season-i, team_id), 0))
               for i, w in enumerate(weights, 1))

def get_star_features(prior_season, team_id, min_mp=500):
    """
    Uses PRIOR season stats (knowable before the new season starts).
    Returns (max_bpm, vorp_top3, has_franchise).
    """
    data = stats_cache.get(str(prior_season), [])
    t = NORM.get(team_id, team_id)
    team_rows = [r for r in data
                 if (r["team"] == t or r["team"] == team_id)
                 and r.get("mp", 0) >= min_mp]

    if not team_rows:
        return 0.0, 0.0, 0

    bpms  = sorted([r["bpm"]  for r in team_rows], reverse=True)
    vorps = sorted([r["vorp"] for r in team_rows], reverse=True)
    max_bpm   = bpms[0]
    vorp_top3 = sum(vorps[:3])
    has_franchise = 1 if max_bpm >= 4.0 else 0
    return max_bpm, vorp_top3, has_franchise

# ── Build dataset ─────────────────────────────────────────────────────────────
rows = []
for season in sorted(cohesion.keys()):
    for team_id, coh in cohesion[season].items():
        wp       = get_win_pct(season, team_id)
        prior_wp = get_win_pct(season - 1, team_id)
        if wp is None or prior_wp is None:
            continue
        roll3  = get_rolling_playoff(season, team_id)
        max_bpm, vorp_top3, has_fran = get_star_features(season - 1, team_id)
        rows.append({
            "season": season, "team": team_id,
            "cohesion": coh, "win_pct": wp,
            "prior_wp": prior_wp,
            "roll3": roll3,
            "max_bpm": max_bpm,
            "vorp_top3": vorp_top3,
            "has_franchise": float(has_fran),
        })

SEASONS = sorted(set(r["season"] for r in rows))
rows_with_stars = [r for r in rows if r["max_bpm"] != 0.0 or r["vorp_top3"] != 0.0]
print(f"Total rows: {len(rows)}  |  rows with star data: {len(rows_with_stars)}")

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
        preds_all.extend(m.predict(X_te).tolist())
        acts_all.extend(y_te.tolist())
    p, a = np.array(preds_all), np.array(acts_all)
    return p, a, {"rmse": float(np.sqrt(np.mean((a-p)**2))),
                  "mae":  float(np.mean(np.abs(a-p))),
                  "r2":   float(r2_score(a, p))}

models = {
    "M4  cohesion+priorW%+roll3":         ["cohesion","prior_wp","roll3"],
    "M5a +max_bpm":                        ["cohesion","prior_wp","roll3","max_bpm"],
    "M5b +vorp_top3":                      ["cohesion","prior_wp","roll3","vorp_top3"],
    "M5c +max_bpm+vorp_top3":             ["cohesion","prior_wp","roll3","max_bpm","vorp_top3"],
    "M5d +max_bpm+vorp_top3+has_franch":  ["cohesion","prior_wp","roll3","max_bpm","vorp_top3","has_franchise"],
}

print()
print("=" * 72)
print("MODEL COMPARISON  (LOOCV by season)")
print("=" * 72)
print(f"{'Model':<42}  {'RMSE':>6}  {'MAE':>6}  {'R²':>6}  {'RMSE(W)':>7}  {'MAE(W)':>6}")
print("-" * 72)

results = {}
for label, feats in models.items():
    p, a, m = loocv(rows, feats)
    results[label] = (p, a, m, feats)
    print(f"{label:<42}  {m['rmse']:.4f}  {m['mae']:.4f}  {m['r2']:>6.3f}"
          f"  {m['rmse']*82:>5.1f}W  {m['mae']*82:>4.1f}W")

# ── Feature importance for best model ────────────────────────────────────────
best_label = "M5c +max_bpm+vorp_top3"
best_feats = models[best_label]
X_all = np.array([[r[k] for k in best_feats] for r in rows])
y_all = np.array([r["win_pct"] for r in rows])
sc_all = StandardScaler(); lr_all = Ridge(alpha=1.0)
lr_all.fit(sc_all.fit_transform(X_all), y_all)
imp = np.abs(lr_all.coef_) / np.abs(lr_all.coef_).sum()

print()
print(f"Feature importance — {best_label}:")
for feat, i in sorted(zip(best_feats, imp), key=lambda x: -x[1]):
    print(f"  {feat:<25}  {i:.1%}")

# ── 2025-26 predictions ───────────────────────────────────────────────────────
print()
print("=" * 72)
print("2025-26 PREDICTED WIN%  (M5c: cohesion + prior win% + roll3 + star BPM)")
print("=" * 72)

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

# Train on full 2000-2025 data
full_model = Pipeline([("sc", StandardScaler()), ("lr", Ridge(alpha=1.0))])
full_model.fit(X_all, y_all)

sc_2026 = standings_cache.get("2026", {})
pred_rows = []
for team in PLAYOFF_TEAMS_2026:
    coh      = COH_2026.get(team, 0.015)
    prior_wp = get_win_pct(2025, team) or 0.5
    roll3    = get_rolling_playoff(2026, team)
    max_bpm, vorp_top3, has_fran = get_star_features(2025, team)  # use 2024-25 stats

    feats_vec = np.array([[coh, prior_wp, roll3, max_bpm, vorp_top3]])
    pred_wp   = float(full_model.predict(feats_vec)[0])
    pred_wp   = max(0.25, min(0.85, pred_wp))

    entry = sc_2026.get(NORM.get(team, team)) or sc_2026.get(team)
    actual_wp = entry.get("win_pct") if isinstance(entry, dict) else None
    conf = "E" if team in ["DET","BOS","NYK","CLE","TOR","ATL","PHI","ORL"] else "W"

    pred_rows.append({
        "team": team, "conf": conf,
        "prior_wp": prior_wp, "roll3": round(roll3, 2),
        "max_bpm": round(max_bpm, 1), "vorp_top3": round(vorp_top3, 1),
        "pred_wp": pred_wp, "actual_wp": actual_wp,
    })

pred_rows.sort(key=lambda x: -x["pred_wp"])

print(f"{'Rk':>2}  {'Team':>4}  {'C':>1}  {'PriorW%':>7}  {'Roll3':>5}  {'MaxBPM':>6}  "
      f"{'VORP3':>5}  {'PredW%':>6}  {'PredW':>5}  {'ActualW%':>8}  {'Err':>5}")
print("-" * 82)

errs = []
for i, r in enumerate(pred_rows, 1):
    act_str = f"{r['actual_wp']:.3f}" if r['actual_wp'] else "   N/A"
    err_str = ""
    if r['actual_wp']:
        e = r['pred_wp'] - r['actual_wp']
        errs.append(e)
        err_str = f"{e:+.3f}"
    print(f"{i:>2}  {r['team']:>4}  {r['conf']}  {r['prior_wp']:>7.3f}  "
          f"{r['roll3']:>5.2f}  {r['max_bpm']:>+6.1f}  {r['vorp_top3']:>5.1f}  "
          f"{r['pred_wp']:>6.3f}  {round(r['pred_wp']*82):>5}  {act_str:>8}  {err_str:>5}")

if errs:
    mae_26  = np.mean(np.abs(errs))
    rmse_26 = np.sqrt(np.mean(np.array(errs)**2))
    print("-" * 82)
    print(f"  MAE={mae_26:.3f} ({mae_26*82:.1f}W)   RMSE={rmse_26:.3f} ({rmse_26*82:.1f}W)")

# ── Franchise player spotlight ────────────────────────────────────────────────
print()
print("=" * 72)
print("FRANCHISE PLAYER SPOTLIGHT — 2024-25 stars entering 2025-26 playoffs")
print("=" * 72)
print(f"  {'Team':>4}  {'MaxBPM':>6}  {'VORP3':>5}  {'PredW%':>6}  {'ActualW%':>8}  Key Player")
data_2025 = stats_cache.get("2025", [])
for r in sorted(pred_rows, key=lambda x: -x["max_bpm"]):
    t = NORM.get(r["team"], r["team"])
    team_rows = [p for p in data_2025 if p["team"] == t and p.get("mp", 0) >= 500]
    team_rows.sort(key=lambda x: -x["bpm"])
    top_player = team_rows[0]["player"] if team_rows else "N/A"
    act = f"{r['actual_wp']:.3f}" if r['actual_wp'] else "  N/A"
    print(f"  {r['team']:>4}  {r['max_bpm']:>+6.1f}  {r['vorp_top3']:>5.1f}  "
          f"{r['pred_wp']:>6.3f}  {act:>8}  {top_player}")

# ── Charts ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("v3 Model: Adding Franchise Player (BPM/VORP) Features", fontsize=13, fontweight="bold")

# Plot 1: R² progression
ax = axes[0]
labels  = ["M4\nBaseline", "M5a\n+MaxBPM", "M5b\n+VORP3", "M5c\n+Both", "M5d\n+Franchise\nFlag"]
r2s     = [results[k][2]["r2"] for k in models]
colors  = ["#aacfea","#7fbfff","#4fa0e0","#1a6dbf","#0d3d7a"]
bars    = ax.bar(labels, r2s, color=colors, edgecolor="grey", linewidth=0.6)
for bar, v in zip(bars, r2s):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
            f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_ylabel("R² (LOOCV)")
ax.set_title("R² by Model Version")
ax.set_ylim(0, max(r2s)*1.35)
ax.yaxis.grid(True, linestyle="--", alpha=0.4)

# Plot 2: 2025-26 predicted vs actual
ax = axes[1]
twa = [r for r in pred_rows if r["actual_wp"]]
colors_conf = ["gold" if r["conf"]=="W" else "limegreen" for r in twa]
ax.scatter([r["pred_wp"] for r in twa], [r["actual_wp"] for r in twa],
           c=colors_conf, s=65, edgecolors="black", linewidths=0.7, zorder=4)
for r in twa:
    ax.annotate(r["team"], (r["pred_wp"], r["actual_wp"]),
                fontsize=7.5, ha="left", xytext=(3, 2), textcoords="offset points")
lims = [0.42, 0.82]
ax.plot(lims, lims, "r--", lw=1.5)
ax.set_xlabel("Predicted Win% (M5c)")
ax.set_ylabel("Actual Win% 2025-26")
if errs:
    ax.set_title(f"2025-26: Pred vs Actual\nMAE={mae_26:.3f} ({mae_26*82:.1f}W)")
ax.set_xlim(lims); ax.set_ylim(lims)

# Plot 3: MaxBPM vs win% (scatter with team labels)
ax = axes[2]
all_bpms = [r["max_bpm"] for r in rows if r["max_bpm"] != 0]
all_wps  = [r["win_pct"] for r in rows if r["max_bpm"] != 0]
ax.scatter(all_bpms, all_wps, alpha=0.3, s=14, color="steelblue", edgecolors="none")
m_bpm, b_bpm, r_bpm, p_bpm, _ = __import__("scipy.stats", fromlist=["stats"]).stats.linregress(all_bpms, all_wps)
xs = np.linspace(min(all_bpms), max(all_bpms), 100)
ax.plot(xs, m_bpm*xs+b_bpm, "r-", lw=2)
# Overlay 2025-26 teams
for r in pred_rows:
    if r["max_bpm"] != 0:
        col = "gold" if r["conf"]=="W" else "limegreen"
        ax.scatter(r["max_bpm"], r["actual_wp"] or r["pred_wp"],
                   c=col, s=55, edgecolors="black", linewidths=0.6, zorder=5)
        ax.annotate(r["team"], (r["max_bpm"], r["actual_wp"] or r["pred_wp"]),
                    fontsize=6.5, ha="left", xytext=(3,2), textcoords="offset points")
ax.set_xlabel("Best Player BPM (prior season)")
ax.set_ylabel("Regular Season Win%")
ax.set_title(f"Max BPM vs Win%\nr={r_bpm:.3f}  p={p_bpm:.2e}")

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), "predict_winpct_v3.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"\nChart saved to predict_winpct_v3.png")

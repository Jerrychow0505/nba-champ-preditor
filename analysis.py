"""
Phase 6 — Correlation analysis and visualization.

Outputs:
  - Spearman correlation + p-values to console
  - 4 PNG charts to nbaChamp/charts/
  - results_summary.md
"""
import sqlite3, os, math
import pandas as pd
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")
CHARTS_DIR = os.path.join(os.path.dirname(__file__), "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)

RESULT_RANK = {
    "quarterfinal": 1,
    "semifinal": 2,
    "finalist": 3,
    "champion": 4,
}

ERA_LABELS = {
    (2000, 2010): "2000–2010",
    (2011, 2020): "2011–2020",
    (2021, 2025): "2021–2025",
}

def get_era(season):
    if season <= 2010: return "2000–2010"
    if season <= 2020: return "2011–2020"
    return "2021–2025"

def load_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT season, team_id, team_score, roster_count, result FROM team_scores WHERE team_score IS NOT NULL",
        conn
    )
    conn.close()
    df["result_rank"] = df["result"].map(RESULT_RANK)
    df["era"] = df["season"].apply(get_era)
    return df

def statistical_analysis(df):
    print("=" * 60)
    print("STATISTICAL ANALYSIS")
    print("=" * 60)

    # Overall Spearman correlation
    rho, pval = stats.spearmanr(df["team_score"], df["result_rank"])
    print(f"\nOverall Spearman r = {rho:.4f}, p = {pval:.4e} (n={len(df)})")

    # By era
    print("\nSpearman correlation by era:")
    for era in ["2000–2010", "2011–2020", "2021–2025"]:
        sub = df[df["era"] == era]
        if len(sub) < 10:
            continue
        r, p = stats.spearmanr(sub["team_score"], sub["result_rank"])
        print(f"  {era}: r={r:.4f}, p={p:.4e} (n={len(sub)})")

    # Mann-Whitney: champions vs others
    champ_scores = df[df["result"] == "champion"]["team_score"]
    other_scores = df[df["result"] != "champion"]["team_score"]
    mw_stat, mw_p = stats.mannwhitneyu(champ_scores, other_scores, alternative="greater")
    print(f"\nMann-Whitney U (champions > others): stat={mw_stat:.1f}, p={mw_p:.4e}")

    # Average score by result tier
    print("\nAverage team score by result tier:")
    avg = df.groupby("result")["team_score"].mean().reindex(
        ["quarterfinal", "semifinal", "finalist", "champion"]
    )
    for tier, score in avg.items():
        print(f"  {tier:15s}: {score:.4f}")

    return rho, pval, mw_p, avg

def plot_scatter(df):
    fig, ax = plt.subplots(figsize=(10, 6))
    era_colors = {"2000–2010": "#2196F3", "2011–2020": "#FF9800", "2021–2025": "#4CAF50"}
    for era, grp in df.groupby("era"):
        ax.scatter(grp["team_score"], grp["result_rank"] + (grp.index % 10) * 0.03 - 0.15,
                   label=era, alpha=0.6, s=30, color=era_colors[era])
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(["Quarterfinal", "Semifinal", "Finalist", "Champion"])
    ax.set_xlabel("Team Cohesion Score")
    ax.set_ylabel("Playoff Result")
    ax.set_title("Team Cohesion Score vs Playoff Result (2000–2025)")
    ax.legend(title="Era")
    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, "scatter_score_vs_result.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

def plot_boxplot(df):
    fig, ax = plt.subplots(figsize=(9, 6))
    order = ["quarterfinal", "semifinal", "finalist", "champion"]
    palette = {"quarterfinal": "#90CAF9", "semifinal": "#FFF176",
               "finalist": "#FFCC80", "champion": "#A5D6A7"}
    sns.boxplot(data=df, x="result", y="team_score", order=order,
                palette=palette, ax=ax, width=0.5)
    ax.set_xticklabels(["Quarterfinal", "Semifinal", "Finalist", "Champion"])
    ax.set_xlabel("Playoff Result")
    ax.set_ylabel("Team Cohesion Score")
    ax.set_title("Distribution of Team Cohesion Score by Playoff Tier (2000–2025)")
    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, "boxplot_score_by_tier.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

def plot_line(df):
    champ_avg = df[df["result"] == "champion"].groupby("season")["team_score"].mean()
    other_avg = df[df["result"] != "champion"].groupby("season")["team_score"].mean()

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(champ_avg.index, champ_avg.values, "o-", color="#4CAF50", linewidth=2,
            label="Champions", markersize=6)
    ax.plot(other_avg.index, other_avg.values, "s--", color="#9E9E9E", linewidth=1.5,
            label="Other playoff teams", markersize=4, alpha=0.8)
    ax.set_xlabel("Season")
    ax.set_ylabel("Avg Team Cohesion Score")
    ax.set_title("Average Cohesion Score: Champions vs All Other Playoff Teams (2000–2025)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, "line_champs_vs_others.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

def plot_top10(df):
    top10 = df.nlargest(10, "team_score")
    labels = [f"{row.team_id} {row.season}\n({row.result})" for _, row in top10.iterrows()]
    colors = ["gold" if r == "champion" else "#FF9800" if r == "finalist"
              else "#2196F3" for r in top10["result"]]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(top10)), top10["team_score"], color=colors, edgecolor="white")
    ax.set_xticks(range(len(top10)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Team Cohesion Score")
    ax.set_title("Top 10 Highest Team Cohesion Scores (2000–2025)")
    from matplotlib.patches import Patch
    legend = [Patch(color="gold", label="Champion"),
              Patch(color="#FF9800", label="Finalist"),
              Patch(color="#2196F3", label="Other")]
    ax.legend(handles=legend)
    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, "bar_top10_teams.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

def write_summary(rho, pval, mw_p, avg):
    lines = [
        "# NBA Championship Cohesion Score — Results Summary",
        "",
        "## Hypothesis",
        "Teams with longer shared player history, higher salary investment, and homegrown talent",
        "perform better in the playoffs. This is quantified as a **Team Cohesion Score**.",
        "",
        "## Scoring Formula",
        "```",
        "player_score = sqrt(years_on_team) × salary_pct × (1.5 if homegrown else 1.0)",
        "team_score   = Σ(player_scores) / 15",
        "```",
        "",
        "## Key Findings",
        "",
        f"**Spearman rank correlation** (team_score vs playoff depth): "
        f"r = {rho:.4f}, p = {pval:.2e}",
        "",
        "**Mann-Whitney U test** (champions vs all other playoff teams): "
        f"p = {mw_p:.2e}",
        "",
        "**Average team score by playoff tier:**",
        "| Tier | Avg Cohesion Score |",
        "|---|---|",
    ]
    for tier in ["quarterfinal", "semifinal", "finalist", "champion"]:
        val = avg.get(tier, float("nan"))
        lines.append(f"| {tier.capitalize()} | {val:.4f} |")

    conclusion = "positive" if rho > 0 else "negative"
    sig = "statistically significant" if pval < 0.05 else "not statistically significant"
    lines += [
        "",
        "## Conclusion",
        f"There is a **{conclusion}** correlation between team cohesion score and playoff success. "
        f"The relationship is **{sig}** (p={pval:.2e}). "
        f"{'Champions score meaningfully higher than other playoff teams.' if mw_p < 0.05 else 'Champions do not score significantly higher than other playoff teams.'}",
        "",
        "## Charts",
        "- `charts/scatter_score_vs_result.png` — Scatter plot by era",
        "- `charts/boxplot_score_by_tier.png` — Box plot by playoff tier",
        "- `charts/line_champs_vs_others.png` — Champions vs others over time",
        "- `charts/bar_top10_teams.png` — Top 10 highest-scoring teams",
    ]
    path = os.path.join(os.path.dirname(__file__), "results_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n✅ Saved: {path}")


if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} team-season rows for analysis\n")

    rho, pval, mw_p, avg = statistical_analysis(df)

    print("\nGenerating charts...")
    plot_scatter(df)
    plot_boxplot(df)
    plot_line(df)
    plot_top10(df)

    write_summary(rho, pval, mw_p, avg)
    print("\n✅ Phase 6 complete.")

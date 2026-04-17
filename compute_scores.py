"""
Phase 5 — Compute player_score and aggregate to team_scores.

player_score = sqrt(years_on_team) * salary_pct * (1.5 if is_homegrown else 1.0)
team_score   = SUM(player_score) / 15
"""
import sqlite3, os, math

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")

def get_conn():
    return sqlite3.connect(DB_PATH)

def compute_player_scores():
    conn = get_conn()
    c = conn.cursor()
    rows = c.execute(
        "SELECT id, years_on_team, salary_pct, is_homegrown FROM player_seasons"
    ).fetchall()

    updates = []
    for row_id, years, salary_pct, is_homegrown in rows:
        if salary_pct is None:
            continue
        score = math.sqrt(years) * salary_pct * (1.5 if is_homegrown else 1.0)
        updates.append((score, row_id))

    c.executemany("UPDATE player_seasons SET player_score=? WHERE id=?", updates)
    conn.commit()
    conn.close()
    print(f"✅ player_score computed for {len(updates)} rows")

def aggregate_team_scores():
    conn = get_conn()
    c = conn.cursor()

    playoff_pairs = c.execute(
        "SELECT season, team_id, result FROM playoff_teams"
    ).fetchall()

    team_rows = []
    for season, team_id, result in playoff_pairs:
        scores = c.execute(
            """SELECT player_score FROM player_seasons
               WHERE season=? AND team_id=? AND player_score IS NOT NULL""",
            (season, team_id)
        ).fetchall()
        scores = [s[0] for s in scores]
        roster_count = len(scores)
        if roster_count == 0:
            team_score = None
        else:
            team_score = sum(scores) / 15  # always divide by 15 per spec
        team_rows.append((season, team_id, team_score, roster_count, result))

    c.executemany(
        "INSERT OR REPLACE INTO team_scores (season, team_id, team_score, roster_count, result) VALUES (?, ?, ?, ?, ?)",
        team_rows
    )
    conn.commit()

    total = c.execute("SELECT COUNT(*) FROM team_scores").fetchone()[0]
    conn.close()
    print(f"✅ team_scores: {total} rows")

def verify():
    conn = get_conn()
    c = conn.cursor()
    print("\n--- Top 5 team scores ---")
    rows = c.execute(
        """SELECT season, team_id, team_score, result FROM team_scores
           ORDER BY team_score DESC LIMIT 5"""
    ).fetchall()
    for r in rows:
        print(f"  {r[0]} {r[1]:5s} score={r[2]:.4f} result={r[3]}")

    print("\n--- Bottom 5 team scores ---")
    rows = c.execute(
        """SELECT season, team_id, team_score, result FROM team_scores
           WHERE team_score IS NOT NULL ORDER BY team_score ASC LIMIT 5"""
    ).fetchall()
    for r in rows:
        print(f"  {r[0]} {r[1]:5s} score={r[2]:.4f} result={r[3]}")

    print("\n--- 2014 SAS (Duncan/Parker/Ginobili check) ---")
    row = c.execute(
        "SELECT team_score, roster_count FROM team_scores WHERE season=2014 AND team_id='SAS'"
    ).fetchone()
    score_str = f"{row[0]:.4f}" if row and row[0] is not None else "N/A"
    print(f"  SAS 2014: score={score_str}, roster={row[1] if row else 'N/A'}")
    conn.close()

if __name__ == "__main__":
    compute_player_scores()
    aggregate_team_scores()
    verify()

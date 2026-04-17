"""
Phase 3 — Build players table and player_seasons tenure data.
  3a: Collect rosters for every playoff team × season
  3b: Collect draft info per player
  3c: Compute cumulative years_on_team and is_homegrown per player-team

Requires nba_api. Uses 0.7s sleep between calls to avoid rate limits.
"""
import sqlite3, time, os
from nba_api.stats.endpoints import CommonTeamRoster, PlayerCareerStats, DraftHistory
from nba_api.stats.static import teams as nba_teams_static

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")

# NBA team abbreviation → nba_api team_id mapping
# Build a comprehensive map from static data + extras
def build_team_id_map():
    mapping = {}  # abbrev → nba_api numeric id
    for t in nba_teams_static.get_teams():
        mapping[t["abbreviation"]] = t["id"]
    # Historical / alternate abbreviations
    extras = {
        "NJN": 1610612751,  # Brooklyn Nets
        "BKN": 1610612751,
        "NOH": 1610612740,  # New Orleans Pelicans
        "NOK": 1610612740,
        "NOP": 1610612740,
        "SEA": 1610612760,  # OKC
        "OKC": 1610612760,
        "CHH": 1610612766,  # Charlotte
        "CHA": 1610612766,
        "CHO": 1610612766,
        "VAN": 1610612763,  # Memphis
        "MEM": 1610612763,
        "WSB": 1610612764,  # Washington
        "WAS": 1610612764,
        "GSW": 1610612744,
        "GLD": 1610612744,
        "PHX": 1610612756,
        "SAS": 1610612759,
        "TIM": 1610612750,  # early Timberwolves abbreviation error, treat as MIN
    }
    mapping.update(extras)
    return mapping

TEAM_ID_MAP = build_team_id_map()

# nba_api season string format: "1999-00", "2000-01", etc.
def season_str(year):
    return f"{year-1}-{str(year)[-2:]}"

def get_conn():
    return sqlite3.connect(DB_PATH)

def safe_call(fn, *args, retries=3, **kwargs):
    for attempt in range(retries):
        try:
            time.sleep(0.7)
            return fn(*args, **kwargs)
        except Exception as e:
            print(f"   Attempt {attempt+1} failed: {e}")
            time.sleep(2 + attempt * 2)
    return None

# ─── 3a: Collect rosters ─────────────────────────────────────────────────────

def collect_rosters():
    conn = get_conn()
    c = conn.cursor()
    playoff_pairs = c.execute(
        "SELECT season, team_id FROM playoff_teams ORDER BY season, team_id"
    ).fetchall()
    conn.close()

    print(f"Collecting rosters for {len(playoff_pairs)} team-seasons...")
    all_players = {}  # player_id → player_name

    for idx, (season, team_abbr) in enumerate(playoff_pairs):
        nba_team_id = TEAM_ID_MAP.get(team_abbr)
        if not nba_team_id:
            print(f"  ⚠ No team_id for {team_abbr} {season}, skipping")
            continue

        result = safe_call(CommonTeamRoster, team_id=nba_team_id, season=season_str(season))
        if not result:
            print(f"  ✗ Failed roster for {team_abbr} {season}")
            continue

        df = result.get_data_frames()[0]
        for _, row in df.iterrows():
            pid = int(row["PLAYER_ID"])
            pname = row["PLAYER"]
            all_players[pid] = pname

        if (idx + 1) % 20 == 0:
            print(f"  Processed {idx+1}/{len(playoff_pairs)} team-seasons, {len(all_players)} unique players so far")

    print(f"\n✅ Found {len(all_players)} unique players across all playoff rosters")

    conn = get_conn()
    c = conn.cursor()
    c.executemany(
        "INSERT OR IGNORE INTO players (player_id, player_name) VALUES (?, ?)",
        list(all_players.items())
    )
    conn.commit()
    total = c.execute("SELECT COUNT(*) FROM players").fetchone()[0]
    conn.close()
    print(f"   players table: {total} rows")

# ─── 3b: Collect draft info ───────────────────────────────────────────────────

def collect_draft_info():
    conn = get_conn()
    c = conn.cursor()
    players = c.execute(
        "SELECT player_id, player_name FROM players WHERE draft_team IS NULL"
    ).fetchall()
    conn.close()

    print(f"\nCollecting draft info for {len(players)} players...")

    # Fetch full draft history once (more efficient than per-player calls)
    draft_map = {}  # player_id → (draft_team_abbr, draft_year)

    # Pull draft history year by year (DraftHistory supports season filter)
    for year in range(1980, 2026):
        result = safe_call(DraftHistory, season_year_nullable=str(year))
        if not result:
            continue
        df = result.get_data_frames()[0]
        for _, row in df.iterrows():
            pid = int(row["PERSON_ID"])
            team = row.get("TEAM_ABBREVIATION", None)
            if team and pid not in draft_map:
                draft_map[pid] = (team, year)
        if year % 5 == 0:
            print(f"  Loaded draft class {year}, {len(draft_map)} players mapped")

    # Update players
    conn = get_conn()
    c = conn.cursor()
    updated = 0
    for player_id, player_name in players:
        if player_id in draft_map:
            team, yr = draft_map[player_id]
            c.execute(
                "UPDATE players SET draft_team=?, draft_year=? WHERE player_id=?",
                (team, yr, player_id)
            )
            updated += 1
    conn.commit()
    conn.close()
    print(f"✅ Draft info updated for {updated}/{len(players)} players")

# ─── 3c: Build career history & compute tenure ───────────────────────────────

def build_tenure():
    conn = get_conn()
    c = conn.cursor()
    # Skip players already processed
    done_ids = set(
        row[0] for row in c.execute("SELECT DISTINCT player_id FROM player_seasons").fetchall()
    )
    players = c.execute("SELECT player_id, player_name, draft_team FROM players").fetchall()
    playoff_pairs = set(
        c.execute("SELECT season, team_id FROM playoff_teams").fetchall()
    )
    conn.close()

    remaining = [(pid, pname, dt) for pid, pname, dt in players if pid not in done_ids]
    print(f"\nBuilding tenure for {len(remaining)} players (skipping {len(done_ids)} already done)...")

    BATCH_SIZE = 50
    batch = []

    def flush(batch):
        if not batch:
            return
        conn = get_conn()
        c = conn.cursor()
        c.executemany(
            """INSERT OR IGNORE INTO player_seasons
               (player_id, season, team_id, years_on_team, tenure_scale, is_homegrown)
               VALUES (:player_id, :season, :team_id, :years_on_team,
                       CASE
                         WHEN :years_on_team <= 3 THEN 1
                         WHEN :years_on_team <= 7 THEN 2
                         ELSE 3
                       END,
                       :is_homegrown)""",
            batch
        )
        conn.commit()
        conn.close()

    for idx, (player_id, player_name, draft_team) in enumerate(remaining):
        result = safe_call(PlayerCareerStats, player_id=player_id, per_mode36="Totals")
        if not result:
            print(f"  ✗ Failed career stats for {player_name} ({player_id})")
            continue

        df = result.get_data_frames()[0]  # SeasonTotalsRegularSeason

        season_history = []
        for _, row in df.iterrows():
            season_label = row.get("SEASON_ID", "")
            team_abbr = row.get("TEAM_ABBREVIATION", "")
            if not season_label or not team_abbr or len(season_label) < 7:
                continue
            try:
                year = int(season_label[:4]) + 1  # "1999-00" → 2000
            except:
                continue
            if team_abbr == "TOT":
                continue
            season_history.append((year, team_abbr))

        for year, team_abbr in season_history:
            if (year, team_abbr) not in playoff_pairs:
                continue
            cumulative = sum(
                1 for (y, t) in season_history if t == team_abbr and y <= year
            )
            is_homegrown = 1 if draft_team and draft_team == team_abbr else 0
            batch.append({
                "player_id": player_id,
                "season": year,
                "team_id": team_abbr,
                "years_on_team": cumulative,
                "is_homegrown": is_homegrown,
            })

        if len(batch) >= BATCH_SIZE:
            flush(batch)
            batch = []

        if (idx + 1) % 100 == 0:
            conn = get_conn()
            total_so_far = conn.execute("SELECT COUNT(*) FROM player_seasons").fetchone()[0]
            conn.close()
            print(f"  {idx+1}/{len(remaining)} players done, {total_so_far} player_season rows in DB")

    flush(batch)
    conn = get_conn()
    total = conn.execute("SELECT COUNT(*) FROM player_seasons").fetchone()[0]
    conn.close()
    print(f"✅ player_seasons: {total} rows inserted")

    # Spot-check
    conn = get_conn()
    c = conn.cursor()
    checks = [
        ("Tim Duncan", "SAS", 2014),
        ("Kobe Bryant", "LAL", 2010),
        ("LeBron James", "MIA", 2012),
    ]
    for pname, team, season in checks:
        row = c.execute(
            """SELECT ps.years_on_team, ps.is_homegrown
               FROM player_seasons ps
               JOIN players p ON ps.player_id = p.player_id
               WHERE p.player_name LIKE ? AND ps.team_id=? AND ps.season=?""",
            (f"%{pname.split()[0]}%", team, season)
        ).fetchone()
        if row:
            print(f"   {pname} ({team} {season}): {row[0]} yrs, homegrown={row[1]}")
        else:
            print(f"   {pname} ({team} {season}): NOT FOUND")
    conn.close()


if __name__ == "__main__":
    import sys
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("all", "rosters"):
        collect_rosters()
    if step in ("all", "draft"):
        collect_draft_info()
    if step in ("all", "tenure"):
        build_tenure()

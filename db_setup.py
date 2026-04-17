import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")

def get_conn():
    return sqlite3.connect(DB_PATH)

def setup_db():
    conn = get_conn()
    c = conn.cursor()

    c.executescript("""
        CREATE TABLE IF NOT EXISTS salary_cap (
            season      INTEGER PRIMARY KEY,  -- e.g. 2000 = 1999-2000 season
            cap_amount  REAL NOT NULL          -- in millions USD
        );

        CREATE TABLE IF NOT EXISTS players (
            player_id   INTEGER PRIMARY KEY,
            player_name TEXT NOT NULL,
            draft_team  TEXT,   -- abbreviation of drafting team, NULL if undrafted
            draft_year  INTEGER
        );

        CREATE TABLE IF NOT EXISTS player_seasons (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id       INTEGER NOT NULL,
            season          INTEGER NOT NULL,  -- year season ended, e.g. 2000
            team_id         TEXT NOT NULL,     -- team abbreviation
            years_on_team   INTEGER NOT NULL,  -- cumulative seasons with this team
            tenure_scale    INTEGER NOT NULL,  -- 1 (1-4yr), 2 (4-8yr), 3 (>8yr)
            salary          REAL,              -- actual salary in millions
            salary_pct      REAL,              -- salary / salary cap that year
            is_homegrown    INTEGER NOT NULL DEFAULT 0,  -- 1 if drafted by this team
            player_score    REAL,              -- tenure_scale * salary_pct * (1.5 if homegrown else 1.0)
            UNIQUE(player_id, season, team_id),
            FOREIGN KEY(player_id) REFERENCES players(player_id)
        );

        CREATE TABLE IF NOT EXISTS playoff_teams (
            season      INTEGER NOT NULL,
            team_id     TEXT NOT NULL,
            result      TEXT NOT NULL,  -- 'champion', 'finalist', 'semifinal', 'quarterfinal'
            PRIMARY KEY (season, team_id)
        );

        CREATE TABLE IF NOT EXISTS team_scores (
            season          INTEGER NOT NULL,
            team_id         TEXT NOT NULL,
            team_score      REAL,       -- avg player score across 15-man roster
            roster_count    INTEGER,    -- actual players found
            result          TEXT,       -- from playoff_teams
            PRIMARY KEY (season, team_id)
        );
    """)

    # Salary cap history (in millions), season = year the season ENDED
    # Source: Basketball Reference / HoopsHype
    cap_data = [
        (2000, 34.0), (2001, 35.5), (2002, 40.3), (2003, 40.3), (2004, 43.9),
        (2005, 43.9), (2006, 49.5), (2007, 53.1), (2008, 55.6), (2009, 58.7),
        (2010, 57.7), (2011, 58.0), (2012, 58.0), (2013, 58.0), (2014, 58.7),
        (2015, 63.1), (2016, 70.0), (2017, 94.1), (2018, 99.1), (2019, 101.9),
        (2020, 109.1), (2021, 109.1), (2022, 112.4), (2023, 123.6), (2024, 136.0),
        (2025, 141.0),
    ]
    c.executemany("INSERT OR IGNORE INTO salary_cap VALUES (?, ?)", cap_data)

    conn.commit()
    conn.close()
    print("✅ Database created at", DB_PATH)
    print(f"   Tables: salary_cap, players, player_seasons, playoff_teams, team_scores")

if __name__ == "__main__":
    setup_db()

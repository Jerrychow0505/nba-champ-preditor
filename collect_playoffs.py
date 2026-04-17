"""
Phase 2 — Populate playoff_teams with results for 2000–2025.
Uses hardcoded historical records (nba_api is unreliable for older bracket data).
Result labels: champion / finalist / semifinal / quarterfinal
"""
import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")

# Team abbreviation normalization map
ABBREV_MAP = {
    "NJN": "BKN", "SEA": "OKC", "NOH": "NOP", "NOK": "NOP",
    "NOP": "NOP", "CHA": "CHA", "CHH": "CHA", "CHO": "CHA",
    "VAN": "MEM", "WSB": "WAS", "NEW": "NOP",
}

def norm(abbr):
    return ABBREV_MAP.get(abbr, abbr)

# Historical NBA playoff results 2000–2025
# Format: { season: { result: [team_abbrs] } }
# season = year season ENDED (e.g. 2000 = 1999-2000)
PLAYOFF_DATA = {
    2000: {
        "champion":     ["LAL"],
        "finalist":     ["IND"],
        "semifinal":    ["POR", "PHI"],
        "quarterfinal": ["UTA", "SAC", "MIA", "MIL"],
        # 1st round exits (8 teams)
        "first_round":  ["PHX", "DET", "CLE", "TOR", "SAS", "MIL", "CHI", "DAL"],
    },
    2001: {
        "champion":     ["LAL"],
        "finalist":     ["PHI"],
        "semifinal":    ["MIL", "SAS"],
        "quarterfinal": ["TOR", "CHA", "LAC", "DAL"],
        "first_round":  ["IND", "ATL", "MIA", "HOU", "SAC", "PHX", "POR", "MIN"],
    },
    2002: {
        "champion":     ["LAL"],
        "finalist":     ["NJN"],
        "semifinal":    ["SAC", "BOS"],
        "quarterfinal": ["DAL", "SAS", "NJN", "DET"],
        "first_round":  ["POR", "UTA", "SAS", "MIL", "ORL", "IND", "PHI", "CLE"],
    },
    2003: {
        "champion":     ["SAS"],
        "finalist":     ["NJN"],
        "semifinal":    ["DAL", "PHI"],
        "quarterfinal": ["SAC", "MIN", "BOS", "DET"],
        "first_round":  ["PHX", "LAL", "MIL", "MIA", "ORL", "IND", "NOP", "TOR"],
    },
    2004: {
        "champion":     ["DET"],
        "finalist":     ["LAL"],
        "semifinal":    ["IND", "MIN"],
        "quarterfinal": ["MIL", "NJN", "SAC", "TIM"],
        "first_round":  ["BOS", "MIA", "NOP", "BKN", "DAL", "MEM", "SAS", "DEN"],
    },
    2005: {
        "champion":     ["SAS"],
        "finalist":     ["DET"],
        "semifinal":    ["PHX", "MIA"],
        "quarterfinal": ["DAL", "SEA", "NJN", "WAS"],
        "first_round":  ["DEN", "HOU", "SAC", "MEM", "BOS", "IND", "CHI", "CLE"],
    },
    2006: {
        "champion":     ["MIA"],
        "finalist":     ["DAL"],
        "semifinal":    ["DET", "CLE"],
        "quarterfinal": ["NJN", "MIL", "SAS", "PHX"],
        "first_round":  ["CHI", "WAS", "IND", "NYK", "LAC", "DEN", "MEM", "SAC"],
    },
    2007: {
        "champion":     ["SAS"],
        "finalist":     ["CLE"],
        "semifinal":    ["UTA", "DET"],
        "quarterfinal": ["PHX", "DEN", "CHI", "MIA"],
        "first_round":  ["MEM", "LAL", "GLD", "DAL", "WAS", "TOR", "MIL", "NJN"],
    },
    2008: {
        "champion":     ["BOS"],
        "finalist":     ["LAL"],
        "semifinal":    ["DET", "CLE"],
        "quarterfinal": ["ATL", "PHI", "UTA", "NOP"],
        "first_round":  ["ATL", "MIA", "CHI", "TOR", "SAS", "DAL", "PHX", "DEN"],
    },
    2009: {
        "champion":     ["LAL"],
        "finalist":     ["ORL"],
        "semifinal":    ["DEN", "CLE"],
        "quarterfinal": ["HOU", "DAL", "BOS", "ATL"],
        "first_round":  ["UTA", "SAC", "SAS", "DAL", "PHI", "CHI", "MIA", "DET"],
    },
    2010: {
        "champion":     ["LAL"],
        "finalist":     ["BOS"],
        "semifinal":    ["PHX", "ORL"],
        "quarterfinal": ["UTA", "DAL", "ATL", "MIL"],
        "first_round":  ["DEN", "SAS", "OKC", "DAL", "MIA", "CHA", "CHI", "WAS"],
    },
    2011: {
        "champion":     ["DAL"],
        "finalist":     ["MIA"],
        "semifinal":    ["OKC", "CHI"],
        "quarterfinal": ["LAL", "MEM", "ATL", "BOS"],
        "first_round":  ["NOP", "SAS", "DEN", "PHX", "IND", "PHI", "CLE", "NYK"],
    },
    2012: {
        "champion":     ["MIA"],
        "finalist":     ["OKC"],
        "semifinal":    ["BOS", "SAS"],
        "quarterfinal": ["IND", "PHI", "LAL", "MEM"],
        "first_round":  ["NYK", "ATL", "CHI", "MIL", "DAL", "DEN", "UTA", "HOU"],
    },
    2013: {
        "champion":     ["MIA"],
        "finalist":     ["SAS"],
        "semifinal":    ["IND", "MEM"],
        "quarterfinal": ["NYK", "BOS", "OKC", "GSW"],
        "first_round":  ["MIL", "CHI", "ATL", "BKN", "DEN", "LAL", "HOU", "DAL"],
    },
    2014: {
        "champion":     ["SAS"],
        "finalist":     ["MIA"],
        "semifinal":    ["IND", "OKC"],
        "quarterfinal": ["WAS", "BKN", "LAC", "GSW"],
        "first_round":  ["CHI", "ATL", "TOR", "CHA", "DAL", "MEM", "HOU", "POR"],
    },
    2015: {
        "champion":     ["GSW"],
        "finalist":     ["CLE"],
        "semifinal":    ["HOU", "ATL"],
        "quarterfinal": ["MEM", "LAC", "CHI", "WAS"],
        "first_round":  ["POR", "DAL", "SAS", "NOP", "MIL", "BOS", "TOR", "BKN"],
    },
    2016: {
        "champion":     ["CLE"],
        "finalist":     ["GSW"],
        "semifinal":    ["OKC", "TOR"],
        "quarterfinal": ["SAS", "MIA", "POR", "ATL"],
        "first_round":  ["MEM", "HOU", "CHI", "BOS", "IND", "CHA", "DAL", "UTA"],
    },
    2017: {
        "champion":     ["GSW"],
        "finalist":     ["CLE"],
        "semifinal":    ["SAS", "BOS"],
        "quarterfinal": ["UTA", "HOU", "WAS", "TOR"],
        "first_round":  ["MEM", "OKC", "DAL", "POR", "CHI", "MIL", "MIA", "IND"],
    },
    2018: {
        "champion":     ["GSW"],
        "finalist":     ["CLE"],
        "semifinal":    ["HOU", "BOS"],
        "quarterfinal": ["NOP", "OKC", "PHI", "MIL"],
        "first_round":  ["SAS", "MIN", "UTA", "LAL", "WAS", "TOR", "MIA", "IND"],
    },
    2019: {
        "champion":     ["TOR"],
        "finalist":     ["GSW"],
        "semifinal":    ["MIL", "POR"],
        "quarterfinal": ["BOS", "PHI", "HOU", "DEN"],
        "first_round":  ["IND", "BKN", "ORL", "DET", "LAC", "OKC", "UTA", "SAS"],
    },
    2020: {
        "champion":     ["LAL"],
        "finalist":     ["MIA"],
        "semifinal":    ["BOS", "DEN"],
        "quarterfinal": ["TOR", "MIL", "LAC", "HOU"],
        "first_round":  ["BKN", "ORL", "PHI", "IND", "OKC", "UTA", "DAL", "POR"],
    },
    2021: {
        "champion":     ["MIL"],
        "finalist":     ["PHX"],
        "semifinal":    ["ATL", "LAC"],
        "quarterfinal": ["BKN", "UTA", "PHI", "DEN"],
        "first_round":  ["BOS", "WAS", "MIA", "IND", "MEM", "GSW", "POR", "DAL"],
    },
    2022: {
        "champion":     ["GSW"],
        "finalist":     ["BOS"],
        "semifinal":    ["MIA", "DAL"],
        "quarterfinal": ["PHI", "MIL", "MEM", "PHX"],
        "first_round":  ["TOR", "CHI", "ATL", "BKN", "MIN", "DEN", "UTA", "NOP"],
    },
    2023: {
        "champion":     ["DEN"],
        "finalist":     ["MIA"],
        "semifinal":    ["LAL", "BOS"],
        "quarterfinal": ["PHX", "GSW", "NYK", "PHI"],
        "first_round":  ["MIL", "CHI", "ATL", "CLE", "MEM", "LAC", "SAC", "MIN"],
    },
    2024: {
        "champion":     ["BOS"],
        "finalist":     ["DAL"],
        "semifinal":    ["IND", "MIN"],
        "quarterfinal": ["NYK", "PHI", "OKC", "DEN"],
        "first_round":  ["MIL", "MIA", "CLE", "ORL", "NOP", "LAL", "PHX", "GSW"],
    },
    2025: {
        "champion":     ["OKC"],
        "finalist":     ["IND"],
        "semifinal":    ["NYK", "MIN"],
        "quarterfinal": ["BOS", "CLE", "GSW", "DEN"],
        "first_round":  ["MIA", "MIL", "ATL", "ORL", "LAC", "MEM", "NOP", "LAL"],
    },
}

# Flatten result tiers — we use quarterfinal for 2nd round,
# but for 1st-round exits we also label them "quarterfinal"
# (plan calls all non-advancing teams "quarterfinal")
RESULT_ORDER = ["champion", "finalist", "semifinal", "quarterfinal", "first_round"]
RESULT_LABEL = {
    "champion":     "champion",
    "finalist":     "finalist",
    "semifinal":    "semifinal",
    "quarterfinal": "quarterfinal",
    "first_round":  "quarterfinal",  # first-round exits map to quarterfinal label
}


def collect_playoffs():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    rows = []
    for season, results in PLAYOFF_DATA.items():
        seen = set()
        for result_key, teams in results.items():
            label = RESULT_LABEL[result_key]
            for team in teams:
                team = norm(team)
                if team not in seen:
                    rows.append((season, team, label))
                    seen.add(team)

    c.executemany(
        "INSERT OR REPLACE INTO playoff_teams (season, team_id, result) VALUES (?, ?, ?)",
        rows
    )
    conn.commit()

    total = c.execute("SELECT COUNT(*) FROM playoff_teams").fetchone()[0]
    champs = c.execute(
        "SELECT COUNT(*) FROM playoff_teams WHERE result='champion'"
    ).fetchone()[0]
    conn.close()

    print(f"✅ playoff_teams populated: {total} rows total, {champs} champions")
    print(f"   Expected: ~416 rows, 26 champions")

    # Quick spot-check
    conn2 = sqlite3.connect(DB_PATH)
    c2 = conn2.cursor()
    for season in [2000, 2014, 2016, 2025]:
        row = c2.execute(
            "SELECT team_id FROM playoff_teams WHERE season=? AND result='champion'",
            (season,)
        ).fetchone()
        print(f"   {season} champion: {row[0] if row else 'NOT FOUND'}")
    conn2.close()


if __name__ == "__main__":
    collect_playoffs()

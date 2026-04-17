"""
Phase 4 — Scrape salary data from Basketball Reference team pages.
For each playoff (season, team), scrape the BBRef team page and extract
the salary table (hidden in HTML comments).

Only scrapes 409 team-season pages (playoff teams only), not all 30 teams.
"""
import sqlite3, os, re, time, unicodedata
import requests
from bs4 import BeautifulSoup, Comment
from difflib import SequenceMatcher

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
    )
}

# League minimum salaries by season (year season ended)
LEAGUE_MIN = {
    2000: 0.287, 2001: 0.301, 2002: 0.332, 2003: 0.349, 2004: 0.366,
    2005: 0.385, 2006: 0.398, 2007: 0.427, 2008: 0.442, 2009: 0.457,
    2010: 0.473, 2011: 0.473, 2012: 0.457, 2013: 0.490, 2014: 0.507,
    2015: 0.525, 2016: 0.543, 2017: 0.562, 2018: 0.582, 2019: 0.898,
    2020: 0.898, 2021: 0.898, 2022: 0.925, 2023: 0.953, 2024: 1.119,
    2025: 1.166,
}

# BBRef uses different abbreviations for some teams
BBREF_ABBREV = {
    "BKN": "NJN",   # Nets were NJN until 2012-13
    "NOP": "NOH",   # Pelicans were NOH/NOK earlier
    "OKC": "SEA",   # OKC was SEA before 2009
    "CHA": "CHH",   # Charlotte had CHH before expansion
}

def bbref_team(team_id: str, season: int) -> str:
    """Return the BBRef team abbreviation for a given team/season."""
    if team_id == "BKN" and season <= 2012:
        return "NJN"
    if team_id == "NOP" and season <= 2005:
        return "NOH"
    if team_id == "NOP" and season <= 2007:
        return "NOK"
    if team_id == "OKC" and season <= 2008:
        return "SEA"
    if team_id == "CHA" and season <= 2002:
        return "CHH"
    if team_id == "MEM" and season <= 2001:
        return "VAN"
    return team_id

def get_conn():
    return sqlite3.connect(DB_PATH)

def normalize_name(name: str) -> str:
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    name = re.sub(r"[^a-z ]", "", name.lower())
    return " ".join(name.split())

def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

def scrape_team_salaries(team_id: str, season: int):
    """
    Scrape salary table from BBRef team page (season = year season ended).
    Returns dict: {normalized_player_name: salary_in_millions}
    """
    bbref = bbref_team(team_id, season)
    url = f"https://www.basketball-reference.com/teams/{bbref}/{season}.html"
    time.sleep(3.5)

    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            return {}, url
    except Exception as e:
        return {}, url

    soup = BeautifulSoup(resp.text, "html.parser")

    # Salary table is hidden in HTML comments
    comments = soup.find_all(string=lambda text: isinstance(text, Comment))
    salary_table = None
    for comment in comments:
        if "salary" in comment.lower():
            inner = BeautifulSoup(comment, "html.parser")
            t = inner.find("table")
            if t:
                salary_table = t
                break

    if not salary_table:
        return {}, url

    result = {}
    for row in salary_table.find_all("tr"):
        cols = row.find_all(["td", "th"])
        if len(cols) < 2:
            continue
        name_td = row.find("td", {"data-stat": "player"})
        salary_td = row.find("td", {"data-stat": "salary"})
        if not name_td or not salary_td:
            # fallback: positional — col 1 = name, col 2 = salary
            if len(cols) >= 2 and cols[0].name == "td":
                name_td = cols[0]
                salary_td = cols[1]
            else:
                continue

        name = name_td.get_text(strip=True)
        salary_str = salary_td.get_text(strip=True).replace("$", "").replace(",", "")
        try:
            salary_m = float(salary_str) / 1_000_000
        except:
            continue
        if name and salary_m > 0:
            result[normalize_name(name)] = salary_m

    return result, url


def update_salaries(season: int, salary_map: dict, cap_amount: float):
    """Match scraped salaries to player_seasons for this season and update."""
    conn = get_conn()
    c = conn.cursor()
    rows = c.execute(
        """SELECT ps.id, p.player_name
           FROM player_seasons ps
           JOIN players p ON ps.player_id = p.player_id
           WHERE ps.season = ?""",
        (season,)
    ).fetchall()
    conn.close()

    league_min = LEAGUE_MIN.get(season, 0.5)
    updates = []
    fallbacks = 0

    for row_id, player_name in rows:
        norm = normalize_name(player_name)
        salary_m = salary_map.get(norm)

        if salary_m is None:
            # Fuzzy match
            best_score, best_val = 0, None
            for key, val in salary_map.items():
                s = similarity(norm, key)
                if s > best_score:
                    best_score, best_val = s, val
            if best_score >= 0.82:
                salary_m = best_val
            else:
                salary_m = league_min
                fallbacks += 1

        salary_pct = salary_m / cap_amount
        updates.append((salary_m, salary_pct, row_id))

    conn = get_conn()
    c = conn.cursor()
    c.executemany(
        "UPDATE player_seasons SET salary=?, salary_pct=? WHERE id=?",
        updates
    )
    conn.commit()
    conn.close()
    return len(updates), fallbacks


def collect_salaries():
    conn = get_conn()
    c = conn.cursor()
    playoff_pairs = c.execute(
        "SELECT DISTINCT season, team_id FROM playoff_teams ORDER BY season, team_id"
    ).fetchall()
    cap_data = dict(c.execute("SELECT season, cap_amount FROM salary_cap").fetchall())
    conn.close()

    # Clear previous (incorrect) salary data
    conn = get_conn()
    conn.execute("UPDATE player_seasons SET salary=NULL, salary_pct=NULL")
    conn.commit()
    conn.close()
    print(f"Cleared existing salary data. Scraping {len(playoff_pairs)} team pages...")

    # Aggregate salary maps per season (multiple teams → one merged map per season)
    season_salary_maps = {}
    for idx, (season, team_id) in enumerate(playoff_pairs):
        salary_map, url = scrape_team_salaries(team_id, season)
        if season not in season_salary_maps:
            season_salary_maps[season] = {}
        season_salary_maps[season].update(salary_map)

        status = f"{len(salary_map)} players" if salary_map else "FAILED"
        print(f"  [{idx+1:3d}/{len(playoff_pairs)}] {season} {team_id:5s}: {status}")

    print("\nUpdating database...")
    total_updated = 0
    total_fallbacks = 0
    for season, salary_map in sorted(season_salary_maps.items()):
        cap = cap_data.get(season, 58.0)
        n, fb = update_salaries(season, salary_map, cap)
        total_updated += n
        total_fallbacks += fb
        print(f"  {season}: {n} rows, {fb} fallbacks, {len(salary_map)} salary entries scraped")

    print(f"\n✅ Done: {total_updated} rows updated, {total_fallbacks} used league-min fallback")

    # Sanity checks
    conn = get_conn()
    c = conn.cursor()
    stats = c.execute(
        """SELECT COUNT(*) total,
                  ROUND(AVG(salary),2) avg_sal,
                  ROUND(MAX(salary),2) max_sal,
                  ROUND(AVG(salary_pct),4) avg_pct,
                  ROUND(MAX(salary_pct),4) max_pct,
                  COUNT(CASE WHEN salary_pct > 0.40 THEN 1 END) outliers
           FROM player_seasons"""
    ).fetchone()
    conn.close()
    print(f"\n   Total rows: {stats[0]}")
    print(f"   Avg salary: ${stats[1]}M, Max: ${stats[2]}M")
    print(f"   Avg salary_pct: {stats[3]}, Max: {stats[4]}")
    print(f"   Outliers (>40% cap): {stats[5]}")


if __name__ == "__main__":
    collect_salaries()

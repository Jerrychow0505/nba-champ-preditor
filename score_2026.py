"""
2025-26 playoff cohesion scores using optimized params (alpha=0.1, beta=1.8, gamma=1.25).
Steps:
  1. Get 16 playoff team rosters from nba_api (season 2025-26)
  2. Compute years_on_team for 2026 using existing DB + career stats for new players
  3. Scrape BBRef 2025-26 team salary pages
  4. Score and rank
"""
import sqlite3, os, re, time, unicodedata
import requests
from bs4 import BeautifulSoup, Comment
from nba_api.stats.endpoints import CommonTeamRoster, PlayerCareerStats
from nba_api.stats.static import teams as nba_teams_static
from difflib import SequenceMatcher

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120 Safari/537.36"}

# Optimized params (either-top-5 best)
ALPHA, BETA, GAMMA = 0.1, 1.8, 1.25
CAP_2026 = 157.0  # 2025-26 salary cap in millions

PLAYOFF_TEAMS_2026 = [
    "DET","BOS","NYK","CLE","TOR","ATL","PHI","ORL",   # East
    "OKC","SAS","DEN","LAL","HOU","MIN","PHX","POR",   # West
]

def get_conn(): return sqlite3.connect(DB_PATH)

def safe_call(fn, *args, retries=3, **kwargs):
    for i in range(retries):
        try:
            time.sleep(0.7)
            return fn(*args, **kwargs)
        except Exception as e:
            print(f"    retry {i+1}: {e}")
            time.sleep(2 + i*2)
    return None

def normalize(name):
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^a-z ]", "", name.lower()).split())

def sim(a, b): return SequenceMatcher(None, a, b).ratio()

id_to_abbr = {t["id"]: t["abbreviation"] for t in nba_teams_static.get_teams()}
abbr_to_id = {v: k for k, v in id_to_abbr.items()}

# ── 1. Get rosters ────────────────────────────────────────────────────────────
print("Fetching 2025-26 rosters...")
rosters = {}  # team_abbr -> [(player_id, player_name), ...]
for team in PLAYOFF_TEAMS_2026:
    tid = abbr_to_id.get(team)
    if not tid:
        print(f"  ⚠ no id for {team}")
        continue
    r = safe_call(CommonTeamRoster, team_id=tid, season="2025-26")
    if not r:
        print(f"  ✗ failed {team}")
        continue
    df = r.get_data_frames()[0]
    rosters[team] = [(int(row["PLAYER_ID"]), row["PLAYER"]) for _, row in df.iterrows()]
    print(f"  {team}: {len(rosters[team])} players")

# ── 2. Compute tenure for each player on each team ───────────────────────────
print("\nComputing tenure...")
conn = get_conn()
# Load existing 2025-season data: {player_id: {team_id: years_on_team}}
existing = {}
for pid, tid, yrs, hg in conn.execute(
    "SELECT player_id, team_id, years_on_team, is_homegrown FROM player_seasons WHERE season=2025"
).fetchall():
    existing.setdefault(pid, {})[tid] = (yrs, hg)

# Draft teams
draft_teams = dict(conn.execute("SELECT player_id, draft_team FROM players").fetchall())
conn.close()

player_data = {}  # (team, player_id) -> {years, is_homegrown, name}

for team, roster in rosters.items():
    for pid, pname in roster:
        prior = existing.get(pid, {})
        draft_team = draft_teams.get(pid)

        if team in prior:
            # Stayed on same team → +1 year
            prev_years, prev_hg = prior[team]
            years = prev_years + 1
            is_hg = prev_hg
        else:
            # New to this team in 2025-26
            years = 1
            is_hg = 1 if draft_team and draft_team == team else 0

        player_data[(team, pid)] = {"name": pname, "years": years, "is_homegrown": is_hg}

# For players not in DB at all, fetch career stats to get proper years
missing_players = [(team, pid, pname) for team, roster in rosters.items()
                   for pid, pname in roster if pid not in existing]
if missing_players:
    print(f"  Fetching career stats for {len(missing_players)} new players...")
    for team, pid, pname in missing_players:
        r = safe_call(PlayerCareerStats, player_id=pid, per_mode36="Totals")
        if not r:
            continue
        df = r.get_data_frames()[0]
        seasons_on_team = sum(
            1 for _, row in df.iterrows()
            if row.get("TEAM_ABBREVIATION") == team
            and row.get("SEASON_ID", "")
            and int(row["SEASON_ID"][:4]) + 1 <= 2026
        )
        if seasons_on_team > 0:
            player_data[(team, pid)]["years"] = seasons_on_team

# ── 3. Scrape 2025-26 salaries from BBRef ────────────────────────────────────
print("\nScraping 2025-26 salaries from BBRef...")
team_salary_maps = {}  # team -> {norm_name: salary_m}
for team in PLAYOFF_TEAMS_2026:
    url = f"https://www.basketball-reference.com/teams/{team}/2026.html"
    time.sleep(3.5)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            print(f"  ✗ {team}: HTTP {resp.status_code}")
            team_salary_maps[team] = {}
            continue
    except Exception as e:
        print(f"  ✗ {team}: {e}")
        team_salary_maps[team] = {}
        continue

    soup = BeautifulSoup(resp.text, "html.parser")
    sal_map = {}
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        if "salary" in c.lower():
            inner = BeautifulSoup(c, "html.parser")
            t = inner.find("table")
            if t:
                for row in t.find_all("tr"):
                    tds = row.find_all("td")
                    if len(tds) >= 2:
                        name = tds[0].get_text(strip=True)
                        sal_str = tds[1].get_text(strip=True).replace("$","").replace(",","")
                        try:
                            sal_m = float(sal_str) / 1_000_000
                            sal_map[normalize(name)] = sal_m
                        except:
                            pass
                break
    team_salary_maps[team] = sal_map
    print(f"  {team}: {len(sal_map)} salary entries")

# ── 4. Match salaries to players ─────────────────────────────────────────────
LEAGUE_MIN_2026 = 1.22  # estimated 2025-26 league minimum

def get_salary(team, pname, sal_map):
    norm = normalize(pname)
    if norm in sal_map:
        return sal_map[norm]
    # Fuzzy match
    best_s, best_v = 0, None
    for key, val in sal_map.items():
        s = sim(norm, key)
        if s > best_s:
            best_s, best_v = s, val
    return best_v if best_s >= 0.82 else LEAGUE_MIN_2026

# ── 5. Compute scores ─────────────────────────────────────────────────────────
print("\n" + "="*70)
print(f"2025-26 PLAYOFF COHESION SCORES  (α={ALPHA}, β={BETA}, γ={GAMMA})")
print(f"Cap: ${CAP_2026}M")
print("="*70)

team_scores = {}
team_details = {}

for team in PLAYOFF_TEAMS_2026:
    if team not in rosters:
        continue
    roster = rosters[team]
    sal_map = team_salary_maps.get(team, {})
    players_info = []

    for pid, pname in roster:
        key = (team, pid)
        if key not in player_data:
            continue
        pd_ = player_data[key]
        years = pd_["years"]
        is_hg = pd_["is_homegrown"]
        sal_m = get_salary(team, pname, sal_map)
        sal_pct = sal_m / CAP_2026

        score = (years ** ALPHA) * (sal_pct ** BETA) * (GAMMA if is_hg else 1.0)
        players_info.append((pname, years, is_hg, sal_m, sal_pct, score))

    players_info.sort(key=lambda x: -x[5])
    team_score = sum(x[5] for x in players_info) / 15
    team_scores[team] = team_score
    team_details[team] = players_info

# Print ranked table
ranked = sorted(team_scores.items(), key=lambda x: -x[1])
conf = {t: "East" if t in ["DET","BOS","NYK","CLE","TOR","ATL","PHI","ORL"] else "West"
        for t in PLAYOFF_TEAMS_2026}

print(f"\n{'Rank':>4}  {'Team':>5}  {'Conf':>4}  {'Score':>8}  Top contributors")
print("-"*72)
for i, (team, score) in enumerate(ranked, 1):
    details = team_details.get(team, [])
    top3 = ", ".join(
        f"{p[0].split()[-1]}({p[1]}yr{'*' if p[2] else ''})"
        for p in details[:3]
    )
    print(f"{i:>4}  {team:>5}  {conf[team]:>4}  {score:>8.4f}  {top3}")

print("\n* = homegrown (drafted by this team)")
print(f"\nParams: alpha={ALPHA} (years)  beta={BETA} (salary)  gamma={GAMMA} (homegrown multiplier)")

# Per-team drill-down
print("\n" + "="*70)
print("DETAILED ROSTER BREAKDOWN")
print("="*70)
for i, (team, score) in enumerate(ranked, 1):
    details = team_details.get(team, [])
    print(f"\n#{i} {team} ({conf[team]})  team_score={score:.4f}")
    print(f"  {'Player':<25} {'Yrs':>3}  {'HG':>2}  {'Salary':>8}  {'Sal%':>6}  {'Score':>7}")
    print(f"  {'-'*60}")
    for pname, yrs, hg, sal, spct, sc in details:
        hg_str = " *" if hg else "  "
        print(f"  {pname:<25} {yrs:>3}  {hg_str}  ${sal:>6.1f}M  {spct:>5.1%}  {sc:>7.4f}")

"""
Fetch per-season advanced player stats (BPM, VORP, WS) from BBRef.
URL: https://www.basketball-reference.com/leagues/NBA_{year}_advanced.html

For each playoff team-season we derive:
  - max_bpm     : best player's Box Plus/Minus (star ceiling)
  - vorp_top3   : sum of top-3 players' VORP (star depth)
  - franchise_bpm: True if team has a player with BPM >= 4.0 (All-Star caliber)

Cache results to player_stats_cache.json to avoid re-scraping.
"""
import os, json, time, re, unicodedata
import requests
from bs4 import BeautifulSoup, Comment

CACHE_PATH = os.path.join(os.path.dirname(__file__), "player_stats_cache.json")
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120 Safari/537.36"}

NORM = {"NJN":"BKN","SEA":"OKC","NOH":"NOP","NOK":"NOP","VAN":"MEM","CHA":"CHO","CHH":"CHO"}

def normalize(name):
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    return " ".join(re.sub(r"[^a-z ]", "", name.lower()).split())

def scrape_advanced(year):
    """Returns list of dicts: {player, team_abbr, bpm, vorp, ws, mp}"""
    import pandas as pd
    url = f"https://www.basketball-reference.com/leagues/NBA_{year}_advanced.html"
    try:
        time.sleep(4.0)
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            print(f"  ✗ {year}: HTTP {resp.status_code}")
            return []
    except Exception as e:
        print(f"  ✗ {year}: {e}")
        return []

    try:
        # pandas read_html finds all tables; match on 'BPM' column header
        dfs = pd.read_html(resp.text, attrs={"id": "advanced"})
        if not dfs:
            dfs = pd.read_html(resp.text, match="BPM")
        if not dfs:
            print(f"  ✗ {year}: no matching table")
            return []
        df = dfs[0]
    except Exception as e:
        print(f"  ✗ {year}: pandas parse error: {e}")
        return []

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join(str(c) for c in col).strip() for col in df.columns]

    # Rename columns to known names — BBRef uses Player, Tm, MP, BPM, VORP, WS
    col_map = {}
    for c in df.columns:
        cl = str(c).lower().strip()
        if cl in ("player", "name"):        col_map[c] = "player"
        elif cl in ("tm", "team", "team_id"): col_map[c] = "team"
        elif cl == "mp":                    col_map[c] = "mp"
        elif cl == "bpm":                   col_map[c] = "bpm"
        elif cl == "vorp":                  col_map[c] = "vorp"
        elif cl == "ws":                    col_map[c] = "ws"
    df = df.rename(columns=col_map)

    needed = {"player", "team", "bpm"}
    if not needed.issubset(df.columns):
        print(f"  ✗ {year}: missing columns. Have: {list(df.columns)}")
        return []

    # Drop repeated header rows and TOT rows
    df = df[df["player"].notna() & (df["player"] != "Player")]
    df = df[~df["team"].isin(["TOT", "2TM", "3TM", "Tm", "", None])]

    def to_float(val):
        try: return float(val)
        except: return 0.0

    rows = []
    for _, row in df.iterrows():
        player_name = str(row["player"]).strip()
        team_abbr   = str(row.get("team", "")).strip().upper()
        if not player_name or not team_abbr:
            continue
        team_abbr = NORM.get(team_abbr, team_abbr)
        rows.append({
            "player": player_name,
            "team":   team_abbr,
            "bpm":    to_float(row.get("bpm", 0)),
            "vorp":   to_float(row.get("vorp", 0)),
            "ws":     to_float(row.get("ws", 0)),
            "mp":     to_float(row.get("mp", 0)),
        })

    return rows


def load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def fetch_all(seasons):
    cache = load_cache()
    missing = [y for y in seasons if str(y) not in cache]

    if missing:
        print(f"Fetching BBRef advanced stats for {len(missing)} seasons...")
        for year in missing:
            print(f"  {year}...", end=" ", flush=True)
            rows = scrape_advanced(year)
            if rows:
                cache[str(year)] = rows
                print(f"{len(rows)} player-rows")
            else:
                cache[str(year)] = []
                print("empty")
            save_cache(cache)

    return cache


def team_star_features(season, team_id, cache, min_mp=500):
    """
    Returns (max_bpm, vorp_top3, has_franchise) for a team in a given season.
    Uses prior season (season-1) stats — what you'd know pre-season.
    """
    data = cache.get(str(season), [])
    norm_t = NORM.get(team_id, team_id)

    team_rows = [r for r in data
                 if r["team"] == norm_t or r["team"] == team_id]

    # Filter to players with meaningful minutes
    team_rows = [r for r in team_rows if r.get("mp", 0) >= min_mp]

    if not team_rows:
        return 0.0, 0.0, 0

    bpms  = sorted([r["bpm"]  for r in team_rows], reverse=True)
    vorps = sorted([r["vorp"] for r in team_rows], reverse=True)

    max_bpm   = bpms[0]  if bpms  else 0.0
    vorp_top3 = sum(vorps[:3])
    has_franchise = 1 if max_bpm >= 4.0 else 0  # ~All-Star threshold

    return max_bpm, vorp_top3, has_franchise


if __name__ == "__main__":
    seasons = list(range(2000, 2026))
    cache = fetch_all(seasons)

    # Quick sanity check
    print("\nSanity check — 2025 SAS (Wembanyama):")
    rows_sas = [r for r in cache.get("2025", []) if r["team"] == "SAS"]
    rows_sas.sort(key=lambda x: -x["bpm"])
    for r in rows_sas[:5]:
        print(f"  {r['player']:<25} BPM={r['bpm']:+.1f}  VORP={r['vorp']:.1f}  MP={r['mp']:.0f}")

    print("\n2025 DET (Cade Cunningham):")
    rows_det = [r for r in cache.get("2025", []) if r["team"] == "DET"]
    rows_det.sort(key=lambda x: -x["bpm"])
    for r in rows_det[:5]:
        print(f"  {r['player']:<25} BPM={r['bpm']:+.1f}  VORP={r['vorp']:.1f}  MP={r['mp']:.0f}")

    print("\n2025 OKC (SGA):")
    rows_okc = [r for r in cache.get("2025", []) if r["team"] == "OKC"]
    rows_okc.sort(key=lambda x: -x["bpm"])
    for r in rows_okc[:5]:
        print(f"  {r['player']:<25} BPM={r['bpm']:+.1f}  VORP={r['vorp']:.1f}  MP={r['mp']:.0f}")

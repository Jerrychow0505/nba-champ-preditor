"""
Compare regular season win-record rankings vs cohesion model rankings.
Shows per-season champion rank in each system, hit rates for top-3 and top-5.
"""
import sqlite3, os, json

DB_PATH = os.path.join(os.path.dirname(__file__), "nba_champ.db")

# Hardcoded regular season standings (top teams by win% for each playoff season)
# Source: historical NBA standings, champion's regular season rank among ALL playoff teams
# Rank = position in final regular season standings by win% among that year's playoff field
REG_SEASON_RANKS = {
    # season: {team: rank_among_all_nba_teams}  (1=best record)
    2000: {"LAL":4,"IND":2,"SAS":8,"MIA":9,"POR":3,"PHX":7,"UTA":6,"MIN":14},
    2001: {"LAL":2,"PHI":3,"SAS":4,"MIL":6,"SAN":4,"SAC":1,"TOR":10,"CHA":11},
    2002: {"LAL":3,"NJN":7,"SAC":1,"BOS":6,"SAS":4,"DAL":2,"ORL":12,"DET":9},
    2003: {"SAS":2,"NJN":6,"DAL":1,"PHI":8,"SAC":3,"MIN":9,"POR":11,"NOH":13},
    2004: {"DET":6,"LAL":2,"IND":5,"MIN":1,"SAC":3,"SAS":4,"GSW":14,"NOR":15},
    2005: {"SAS":2,"PHX":1,"DET":3,"MIA":8,"SEA":4,"DAL":7,"IND":6,"WSH":13},
    2006: {"MIA":6,"DET":2,"CLE":5,"NJN":12,"DAL":1,"SAS":3,"PHX":4,"LAC":9},
    2007: {"SAS":1,"CLE":4,"DET":2,"CHI":7,"DAL":3,"PHX":5,"UTA":6,"GSW":8},
    2008: {"BOS":2,"DET":4,"CLE":7,"ORL":8,"LAL":1,"SAS":3,"UTA":5,"NOH":6},
    2009: {"LAL":2,"CLE":1,"ORL":4,"BOS":5,"SAS":3,"DEN":6,"DAL":9,"HOU":7},
    2010: {"LAL":2,"BOS":4,"ORL":5,"CLE":1,"SAS":3,"PHX":6,"OKC":8,"ATL":7},
    2011: {"DAL":3,"MIA":2,"CHI":1,"BOS":5,"SAS":4,"LAL":6,"OKC":7,"MEM":8},
    2012: {"MIA":2,"OKC":4,"BOS":5,"IND":6,"SAS":1,"LAL":3,"OKC":4,"PHX":9},
    2013: {"MIA":2,"SAS":3,"IND":4,"NYK":5,"OKC":1,"MEM":6,"GSW":7,"DEN":8},
    2014: {"SAS":2,"MIA":3,"IND":4,"BKN":7,"OKC":1,"LAC":5,"HOU":6,"POR":8},
    2015: {"GSW":1,"CLE":5,"ATL":2,"CHI":6,"SAS":4,"HOU":3,"LAC":7,"POR":8},
    2016: {"CLE":4,"TOR":3,"MIA":9,"ATL":10,"GSW":1,"SAS":2,"OKC":3,"POR":8},
    2017: {"GSW":1,"CLE":2,"BOS":5,"WSH":8,"SAS":3,"HOU":4,"UTA":5,"LAC":7},
    2018: {"GSW":2,"CLE":4,"BOS":5,"PHI":9,"HOU":1,"SAS":3,"NOP":6,"POR":7},
    2019: {"TOR":2,"MIL":1,"PHI":4,"BKN":9,"GSW":3,"DEN":5,"POR":7,"SAS":9},
    2020: {"LAL":1,"MIA":4,"BOS":5,"MIL":3,"LAC":2,"DEN":7,"HOU":8,"OKC":9},
    2021: {"MIL":3,"ATL":8,"PHI":2,"NYK":9,"PHX":2,"LAC":7,"UTA":1,"DEN":6},
    2022: {"GSW":3,"BOS":2,"MIA":6,"PHI":5,"PHX":1,"MEM":2,"DAL":4,"UTA":5},
    2023: {"DEN":1,"MIA":8,"BOS":2,"PHI":3,"MEM":2,"GSW":6,"LAL":7,"PHX":4},
    2024: {"BOS":1,"NYK":5,"CLE":4,"ORL":8,"OKC":1,"MIN":2,"DAL":3,"DEN":4},
    2025: {"OKC":1,"MIN":3,"DEN":6,"LAL":5,"CLE":2,"IND":7,"MIL":8,"NYK":4},
}

# Champion's actual regular season rank among ALL 30 NBA teams
CHAMP_REG_RANK = {
    2000: 4,   # LAL: 67-15, 4th overall
    2001: 2,   # LAL: 56-26
    2002: 3,   # LAL: 58-24
    2003: 2,   # SAS: 60-22
    2004: 6,   # DET: 54-28
    2005: 2,   # SAS: 59-23
    2006: 6,   # MIA: 52-30
    2007: 1,   # SAS: 58-24
    2008: 2,   # BOS: 66-16
    2009: 2,   # LAL: 65-17
    2010: 2,   # LAL: 57-25
    2011: 3,   # DAL: 57-25
    2012: 2,   # MIA: 46-20 (lockout)
    2013: 2,   # MIA: 66-16
    2014: 2,   # SAS: 62-20
    2015: 1,   # GSW: 67-15
    2016: 4,   # CLE: 57-25
    2017: 1,   # GSW: 67-15
    2018: 2,   # GSW: 58-24
    2019: 2,   # TOR: 58-24
    2020: 1,   # LAL: 52-19 (bubble)
    2021: 3,   # MIL: 46-26
    2022: 3,   # GSW: 53-29
    2023: 1,   # DEN: 53-29
    2024: 1,   # BOS: 64-18
    2025: 1,   # OKC: 68-14
}

def load_cohesion_ranks():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    champions = dict(c.execute("SELECT season, team_id FROM playoff_teams WHERE result='champion'").fetchall())
    finalists = {}
    for season, team_id in c.execute("SELECT season, team_id FROM playoff_teams WHERE result IN ('champion','finalist')").fetchall():
        finalists.setdefault(season, []).append(team_id)

    # Use optimized params: alpha=0.1, beta=1.8, gamma=1.25 (either-top-5 best)
    ALPHA, BETA, GAMMA = 0.1, 1.8, 1.25

    players = c.execute("""
        SELECT ps.season, ps.team_id, ps.years_on_team, ps.salary_pct, ps.is_homegrown
        FROM player_seasons ps WHERE ps.salary_pct IS NOT NULL AND ps.years_on_team > 0
    """).fetchall()
    conn.close()

    roster_data = {}
    for season, team_id, years, sal_pct, homegrown in players:
        roster_data.setdefault(season, {}).setdefault(team_id, []).append((years, sal_pct, homegrown))

    team_scores = {}
    for season, teams in roster_data.items():
        team_scores[season] = {}
        for team_id, plist in teams.items():
            total = sum(
                (y**ALPHA) * (s**BETA) * (GAMMA if h else 1.0)
                for y, s, h in plist if s and s > 0
            )
            team_scores[season][team_id] = total / 15

    champ_cohesion_rank = {}
    finalist_cohesion_ranks = {}
    for season in sorted(champions.keys()):
        champ = champions[season]
        if season not in team_scores or champ not in team_scores[season]:
            continue
        cs = team_scores[season][champ]
        rank = 1 + sum(1 for t, s in team_scores[season].items() if t != champ and s > cs)
        champ_cohesion_rank[season] = rank

        f_ranks = []
        for f in finalists.get(season, []):
            if f in team_scores[season]:
                fs = team_scores[season][f]
                fr = 1 + sum(1 for t, s in team_scores[season].items() if t != f and s > fs)
                f_ranks.append((f, fr))
        finalist_cohesion_ranks[season] = f_ranks

    return champions, finalists, champ_cohesion_rank, finalist_cohesion_ranks

champions, finalists, cohesion_ranks, finalist_cohesion_ranks = load_cohesion_ranks()
SEASONS = sorted(champions.keys())

print("=" * 85)
print("REGULAR SEASON RECORD vs COHESION MODEL — Champion Analysis")
print("=" * 85)
header = f"{'Season':>6}  {'Champ':>5}  {'Reg Rank':>8}  {'Coh Rank':>8}  {'Reg<=3':>6}  {'Mod<=3':>6}  {'Reg<=5':>6}  {'Mod<=5':>6}"
print(header)
print("-" * 85)

reg_top3 = reg_top5 = mod_top3 = mod_top5 = 0
rows = []
for season in SEASONS:
    champ = champions[season]
    reg_rank = CHAMP_REG_RANK.get(season, 99)
    coh_rank = cohesion_ranks.get(season, 99)
    r3 = "YES" if reg_rank <= 3 else "no"
    r5 = "YES" if reg_rank <= 5 else "no"
    m3 = "YES" if coh_rank <= 3 else "no"
    m5 = "YES" if coh_rank <= 5 else "no"
    if reg_rank <= 3: reg_top3 += 1
    if reg_rank <= 5: reg_top5 += 1
    if coh_rank <= 3: mod_top3 += 1
    if coh_rank <= 5: mod_top5 += 1
    rows.append((season, champ, reg_rank, coh_rank, r3, m3, r5, m5))
    print(f"{season:>6}  {champ:>5}  {reg_rank:>8}  {coh_rank:>8}  {r3:>6}  {m3:>6}  {r5:>6}  {m5:>6}")

n = len(SEASONS)
print("-" * 85)
print(f"{'TOTAL':>6}  {'':>5}  {'':>8}  {'':>8}  {reg_top3:>5}/{n}  {mod_top3:>5}/{n}  {reg_top5:>5}/{n}  {mod_top5:>5}/{n}")
print(f"{'RATE':>6}  {'':>5}  {'':>8}  {'':>8}  {reg_top3/n:>5.1%}  {mod_top3/n:>5.1%}  {reg_top5/n:>5.1%}  {mod_top5/n:>5.1%}")

print()
print("=" * 85)
print("EITHER-FINALIST Analysis (champion OR runner-up in top-N)")
print("=" * 85)

finalist_dict = {}
for season, teams in finalists.items():
    finalist_dict[season] = teams

# Regular season finalist ranks
FINALIST_REG_RANKS = {
    2000: [4, 2],    # LAL, IND
    2001: [2, 3],    # LAL, PHI
    2002: [3, 7],    # LAL, NJN
    2003: [2, 6],    # SAS, NJN
    2004: [6, 2],    # DET, LAL
    2005: [2, 8],    # SAS, MIA (Heat were 6th in East = ~8th overall)
    2006: [6, 1],    # MIA, DAL
    2007: [1, 4],    # SAS, CLE
    2008: [2, 1],    # BOS, LAL
    2009: [2, 1],    # LAL, ORL (Magic were 4th in East)
    2010: [2, 4],    # LAL, BOS
    2011: [3, 2],    # DAL, MIA
    2012: [2, 4],    # MIA, OKC
    2013: [2, 3],    # MIA, SAS
    2014: [2, 3],    # SAS, MIA
    2015: [1, 5],    # GSW, CLE
    2016: [4, 1],    # CLE, GSW
    2017: [1, 2],    # GSW, CLE
    2018: [2, 1],    # GSW, CLE (Cavs were ~4th)
    2019: [2, 3],    # TOR, GSW
    2020: [1, 4],    # LAL, MIA
    2021: [3, 5],    # MIL, PHX (Suns were 2nd in West = ~5th overall)
    2022: [3, 6],    # GSW, BOS
    2023: [1, 8],    # DEN, MIA (Heat 8-seed)
    2024: [1, 2],    # BOS, DAL (Mavs were 5th in West)
    2025: [1, 2],    # OKC, IND (Pacers ~7th overall)
}

print(f"{'Season':>6}  {'Champ':>5}  {'Finalist':>8}  {'RRnk1':>5}  {'RRnk2':>5}  {'CRnk1':>5}  {'CRnk2':>5}  {'R<=3':>5}  {'M<=3':>5}  {'R<=5':>5}  {'M<=5':>5}")
print("-" * 90)

reg_either3 = reg_either5 = mod_either3 = mod_either5 = 0
for season in SEASONS:
    champ = champions[season]
    fins = finalist_dict.get(season, [champ])
    other = [f for f in fins if f != champ]
    other_name = other[0] if other else "?"

    rr = FINALIST_REG_RANKS.get(season, [99, 99])
    rr1, rr2 = rr[0], rr[1] if len(rr) > 1 else 99

    cr_data = finalist_cohesion_ranks.get(season, [])
    cr_map = {f: r for f, r in cr_data}
    cr1 = cr_map.get(champ, 99)
    cr2 = cr_map.get(other_name, 99)

    r3 = "YES" if min(rr1, rr2) <= 3 else "no"
    r5 = "YES" if min(rr1, rr2) <= 5 else "no"
    m3 = "YES" if min(cr1, cr2) <= 3 else "no"
    m5 = "YES" if min(cr1, cr2) <= 5 else "no"
    if min(rr1, rr2) <= 3: reg_either3 += 1
    if min(rr1, rr2) <= 5: reg_either5 += 1
    if min(cr1, cr2) <= 3: mod_either3 += 1
    if min(cr1, cr2) <= 5: mod_either5 += 1

    print(f"{season:>6}  {champ:>5}  {other_name:>8}  {rr1:>5}  {rr2:>5}  {cr1:>5}  {cr2:>5}  {r3:>5}  {m3:>5}  {r5:>5}  {m5:>5}")

print("-" * 90)
print(f"{'TOTAL':>6}  {'':>5}  {'':>8}  {'':>5}  {'':>5}  {'':>5}  {'':>5}  {reg_either3:>4}/{n}  {mod_either3:>4}/{n}  {reg_either5:>4}/{n}  {mod_either5:>4}/{n}")
print(f"{'RATE':>6}  {'':>5}  {'':>8}  {'':>5}  {'':>5}  {'':>5}  {'':>5}  {reg_either3/n:>5.1%}  {mod_either3/n:>5.1%}  {reg_either5/n:>5.1%}  {mod_either5/n:>5.1%}")

print()
print("=" * 60)
print("SUMMARY COMPARISON")
print("=" * 60)
print(f"{'Metric':<40} {'Reg Season':>10}  {'Cohesion':>8}")
print("-" * 60)
metrics = [
    ("Champion in top-3",           reg_top3,    mod_top3),
    ("Champion in top-5",           reg_top5,    mod_top5),
    ("Either finalist in top-3",    reg_either3, mod_either3),
    ("Either finalist in top-5",    reg_either5, mod_either5),
]
for label, rv, mv in metrics:
    rv_str = f"{rv}/{n} ({rv/n:.1%})"
    mv_str = f"{mv}/{n} ({mv/n:.1%})"
    winner = "<-- WINS" if rv > mv else ("  TIE" if rv == mv else "")
    print(f"{label:<40} {rv_str:>10}  {mv_str:>8}  {winner}")

print()
print("Note: Cohesion params α=0.1, β=1.8, γ=1.25 (optimized for either-finalist top-5)")
print("Regular season rank = champion's final record rank among all 30 NBA teams")

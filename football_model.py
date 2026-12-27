# ============================================================
# FOOTBALL NINE-CATEGORY MODEL  v14  -  NFL + COLLEGE
# v11: college comes from CollegeFootballData.com (needs the key): every FBS
#      game back to 2013, plus OPENING lines and a test against them
# v10: CollegeFootballData.com key turned on: college EPA + success rate and
#      missing Vegas lines, also added to college files you already saved;
#      loads old NFL seasons from football_nfl_v10.csv; writes one big CSV
# v14: NFL primetime follows the starting quarterback's own night record
# v13: main NFL model now checks who is actually starting at quarterback
#      (benchings, injured reserve, returns), not only the injury report
# v12: main NFL model now adjusts when a starting quarterback is out
# v9: fixes missing stats for OAK/SD/STL seasons, fixes 2012 injuries,
#     adds an underdog-pick scorecard, same answer every run (QB tie-break)
# v8: NFL back to 1999, injuries (2009+), QB-out flag, road trips,
#     rest days, home/road splits
# v7: works in Colab AND in the weekly GitHub pipeline (update.py)
# v6: VEGAS-MISS model - learns which stats spot where Vegas is wrong,
#     always tested on seasons it never saw
# v5: advanced stats (EPA, success rate, explosives, CPOE, 3rd down,
#     turnovers, sack rate...) in the CSV and in the model
# Google Colab - paste into ONE cell and run
# Each test season is predicted with a scale learned ONLY from earlier seasons
# ============================================================

import os, re, math, time, difflib
import numpy as np
import pandas as pd
import requests

# ---------------- SETTINGS ----------------
# Seasons downloaded, and the first season that gets GRADED.
# Earlier seasons are only used to learn from.
def current_season(today=None):
    """Football seasons start in August: Jan 2027 is still the 2026 season."""
    t = today or pd.Timestamp.today()
    return t.year if t.month >= 8 else t.year - 1


CUR_SEASON     = current_season()
NFL_FIRST_SEASON = 1999   # nflverse play-by-play, EPA and Vegas lines go back this far
LEAGUE_SEASONS = {"nfl": list(range(NFL_FIRST_SEASON, CUR_SEASON + 1)),
                  "college": list(range(CUR_SEASON - 4, CUR_SEASON + 1))}
# Graded seasons. NFL: learns from 1999-2009, graded 2010 on (~4,500 games)
TEST_FROM      = {"nfl": 2010, "college": CUR_SEASON - 2}

# Your original nine weights (kept so we can compare)
ORIGINAL_WEIGHTS = {
    "pass_def":   0.22,
    "run_def":    0.19,
    "run_off":    0.15,
    "pass_off":   0.12,
    "primetime":  0.10,
    "point_diff": 0.08,
    "record":     0.06,
    "sor":        0.05,
    "qb":         0.03,
}

# NEW weights - still built on how teams PLAY (yards, QB, scoring),
# just evened out. Record + strength of record stay small (11%).
WEIGHTS = {
    "pass_def":   0.15,
    "run_def":    0.13,
    "run_off":    0.13,
    "pass_off":   0.14,
    "primetime":  0.04,
    "point_diff": 0.18,
    "record":     0.05,
    "sor":        0.06,
    "qb":         0.12,
}
assert abs(sum(WEIGHTS.values()) - 1) < 1e-9, "weights must add to 1"
CATS = list(WEIGHTS)

RECENT_SHARE = 0.35      # weight on the last RECENT_GAMES vs whole season
RECENT_GAMES = 4
MIN_GAMES    = 2         # both teams need this many games before we predict
HOME_EDGE    = {"nfl": 2.0, "college": 3.0}
PRIME_PRIOR  = 4         # pretend .500 games so 1-0 in primetime isn't "perfect"
Z_CAP        = 3.0       # no single category can count more than 3 std devs

DATA_DIR      = os.environ.get("FOOTBALL_DATA_DIR", "football_data")  # one CSV per league per season
# Colab: save the data in your Google Drive so it survives the session ending
# (asks you to sign in to Google once). False = keep it in Colab only.
USE_GOOGLE_DRIVE = True
TEMPLATE_FILE = "football_template.csv"  # empty template
RESULTS_FILE  = "backtest_results.csv"
NFL_SEED_FILE = "football_nfl_v10.csv"   # upload next to the notebook to skip the NFL download
ALL_GAMES_FILE = "football_all_games_v11.csv"   # everything in one CSV, NFL + college
REFRESH_LATEST = os.environ.get("REFRESH_LATEST", "0") == "1"  # True = re-download newest season

# OPTIONAL, free: a CollegeFootballData.com key adds college EPA + success
# rate and fills missing college Vegas lines. NFL needs no key at all.
# Get one at collegefootballdata.com/key (just an email), paste it here.
CFBD_API_KEY = os.environ.get("CFBD_API_KEY", "")   # or paste your key between the quotes
if CFBD_API_KEY:                          # full college history, graded from 2016
    LEAGUE_SEASONS["college"] = list(range(2013, CUR_SEASON + 1))
    TEST_FROM["college"] = 2016
OPP_SHRINK    = 2         # opponents with few games count less in adjustments

# One row per TEAM per GAME
TEMPLATE_COLUMNS = [
    "season", "league", "season_type", "week", "game_id", "date",
    "kickoff_et", "primetime", "neutral", "home_away",
    "team", "opponent", "points_for", "points_against", "win",
    "pass_yds", "rush_yds", "pass_yds_allowed", "rush_yds_allowed",
    "pass_att", "pass_cmp", "pass_td", "pass_int", "qb_name",
    "team_line_margin", "total_line",
] + [
    # advanced offense (this team)
    "epa_play", "pass_epa_play", "rush_epa_play", "success_rate",
    "explosive_rate", "cpoe", "air_yds_att", "yac_per_catch", "sack_rate",
    "third_down_rate", "turnovers", "yds_per_pass", "yds_per_rush",
    # advanced defense (what this team allowed / forced)
    "epa_play_allowed", "pass_epa_play_allowed", "rush_epa_play_allowed",
    "success_rate_allowed", "explosive_rate_allowed", "sack_rate_forced",
    "third_down_rate_allowed", "takeaways", "yds_per_pass_allowed",
    "yds_per_rush_allowed",
    # situation (v8)
    "rest_days", "road_streak", "inj_score", "inj_players_out", "injured_qbs", "qb_out",
    "opp_rest_days", "opp_road_streak", "opp_inj_score", "opp_qb_out",
    "open_line_margin",          # opening line, same sign as team_line_margin
]
# Allowed/forced = the opponent's offense in the same game
ALLOWED_FROM = {
    "epa_play_allowed": "epa_play", "pass_epa_play_allowed": "pass_epa_play",
    "rush_epa_play_allowed": "rush_epa_play", "success_rate_allowed": "success_rate",
    "explosive_rate_allowed": "explosive_rate", "sack_rate_forced": "sack_rate",
    "third_down_rate_allowed": "third_down_rate", "takeaways": "turnovers",
    "yds_per_pass_allowed": "yds_per_pass", "yds_per_rush_allowed": "yds_per_rush",
}
# team_line_margin = Vegas expected margin for THIS team (+7 = favored by 7)


def show(x):
    try:
        display(x)          # Colab / Jupyter
    except NameError:
        print(x.to_string())


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return np.nan


# ============================================================
# 1. NFL DATA  (nflverse: schedule, Vegas lines, play-by-play)
# ============================================================

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "SL": "LA", "LAR": "LA"}
POST_TYPES = {"WC", "DIV", "CON", "SB", "POST"}
PBP_COLS = {
    "game_id", "posteam", "pass_attempt", "sack", "complete_pass",
    "passing_yards", "rushing_yards", "pass_touchdown", "interception",
    "two_point_attempt", "passer_player_name",
    # advanced
    "epa", "success", "pass", "rush", "cpoe", "air_yards",
    "yards_after_catch", "yards_gained", "third_down_converted",
    "third_down_failed", "fumble_lost",
}
ZERO_FILL = ["pass_attempt", "sack", "complete_pass", "passing_yards",
             "rushing_yards", "pass_touchdown", "interception",
             "two_point_attempt", "pass", "rush", "third_down_converted",
             "third_down_failed", "fumble_lost"]
MAYBE_BLANK = ["epa", "success", "cpoe", "air_yards", "yards_after_catch",
               "yards_gained"]


def load_nfl(seasons):
    print("NFL: schedule + Vegas lines...")
    g = pd.read_csv(f"{NFLVERSE}/schedules/games.csv")
    g = g[g["season"].isin(seasons)
          & g["home_score"].notna() & g["away_score"].notna()].copy()

    # Old city codes -> the codes play-by-play uses (else those teams have no stats)
    for c in ["home_team", "away_team"]:
        g[c] = g[c].replace(TEAM_FIX)

    print("NFL: play-by-play (yards, QB, EPA and other advanced stats)...")
    frames = []
    for s in seasons:
        try:
            frames.append(pd.read_csv(
                f"{NFLVERSE}/pbp/play_by_play_{s}.csv.gz",
                usecols=lambda c: c in PBP_COLS, low_memory=False))
            print("  play-by-play", s, "ok")
        except Exception as e:
            print("  play-by-play", s, "FAILED:", str(e)[:120])
    if not frames:
        raise RuntimeError("No NFL play-by-play downloaded.")

    p = pd.concat(frames, ignore_index=True)
    p = p[p["posteam"].notna()].copy()
    for c in ZERO_FILL:
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0) if c in p else 0
    for c in MAYBE_BLANK:
        p[c] = pd.to_numeric(p[c], errors="coerce") if c in p else np.nan

    normal = p["two_point_attempt"] == 0
    p["att"] = ((p["pass_attempt"] == 1) & (p["sack"] == 0) & normal).astype(int)
    p["cmp"] = ((p["complete_pass"] == 1) & normal).astype(int)
    p["pyds"] = p["passing_yards"].where(normal, 0)
    p["ryds"] = p["rushing_yards"].where(normal, 0)
    p["ptd"] = p["pass_touchdown"].where(normal, 0)
    p["pint"] = p["interception"].where(normal, 0)

    off = (p.groupby(["game_id", "posteam"])
             .agg(pass_yds=("pyds", "sum"), rush_yds=("ryds", "sum"),
                  pass_att=("att", "sum"), pass_cmp=("cmp", "sum"),
                  pass_td=("ptd", "sum"), pass_int=("pint", "sum"))
             .reset_index().rename(columns={"posteam": "team"}))

    # ---- advanced stats per team per game ----
    dropback = (p["pass"] == 1) & normal & p["epa"].notna()
    rushplay = (p["rush"] == 1) & (p["pass"] == 0) & normal & p["epa"].notna()
    play = dropback | rushplay
    a = pd.DataFrame({
        "game_id": p["game_id"], "team": p["posteam"],
        "epa_p": p["epa"].where(play), "epa_pass": p["epa"].where(dropback),
        "epa_rush": p["epa"].where(rushplay),
        "succ": p["success"].where(play),
        "expl": (((dropback & (p["yards_gained"] >= 20))
                  | (rushplay & (p["yards_gained"] >= 10))).astype(float)).where(play),
        "cpoe": p["cpoe"],
        "air": p["air_yards"].where(p["att"] == 1),
        "yac": p["yards_after_catch"].where(p["cmp"] == 1),
        "sk": p["sack"].where(dropback),
        "c3": p["third_down_converted"], "f3": p["third_down_failed"],
        "to": (p["interception"] + p["fumble_lost"]).where(normal, 0),
        "ypp": p["yards_gained"].where(dropback),
        "ypr": p["yards_gained"].where(rushplay),
    })
    adv = (a.groupby(["game_id", "team"])
             .agg(epa_play=("epa_p", "mean"), pass_epa_play=("epa_pass", "mean"),
                  rush_epa_play=("epa_rush", "mean"), success_rate=("succ", "mean"),
                  explosive_rate=("expl", "mean"), cpoe=("cpoe", "mean"),
                  air_yds_att=("air", "mean"), yac_per_catch=("yac", "mean"),
                  sack_rate=("sk", "mean"), c3=("c3", "sum"), f3=("f3", "sum"),
                  turnovers=("to", "sum"), yds_per_pass=("ypp", "mean"),
                  yds_per_rush=("ypr", "mean"))
             .reset_index())
    adv["third_down_rate"] = adv["c3"] / (adv["c3"] + adv["f3"]).replace(0, np.nan)
    adv = adv.drop(columns=["c3", "f3"])

    qb = (p[p["att"] == 1]
            .groupby(["game_id", "posteam", "passer_player_name"]).size()
            .reset_index(name="n").sort_values("n")
            .drop_duplicates(["game_id", "posteam"], keep="last")
            .rename(columns={"posteam": "team",
                             "passer_player_name": "qb_name"})
            [["game_id", "team", "qb_name"]])

    rows = []
    for r in g.itertuples(index=False):
        kick = str(r.gametime) if pd.notna(r.gametime) else ""
        neutral = int(str(getattr(r, "location", "Home")).lower() == "neutral")
        stype = "POST" if r.game_type in POST_TYPES else "REG"
        line = num(r.spread_line)            # + = home favored
        for side, team, opp, pf, pa in [
            ("home", r.home_team, r.away_team, r.home_score, r.away_score),
            ("away", r.away_team, r.home_team, r.away_score, r.home_score),
        ]:
            rows.append({
                "season": r.season, "league": "nfl", "season_type": stype,
                "week": r.week, "game_id": r.game_id, "date": r.gameday,
                "kickoff_et": kick, "primetime": int(kick >= "19:00"),
                "neutral": neutral, "home_away": side,
                "team": team, "opponent": opp,
                "points_for": pf, "points_against": pa,
                "win": 1.0 if pf > pa else 0.0 if pf < pa else 0.5,
                "team_line_margin": line if side == "home" else -line,
                "total_line": num(r.total_line),
            })

    t = pd.DataFrame(rows)
    t = t.merge(off, on=["game_id", "team"], how="left")
    t = t.merge(qb, on=["game_id", "team"], how="left")
    t = t.merge(adv, on=["game_id", "team"], how="left")
    inj = []
    for s in seasons:
        try:
            part = injury_scores(s)
            if len(part):
                inj.append(part)
                print("  injuries", s, "ok")
        except Exception as e:
            print("  injuries", s, "unavailable:", str(e)[:80])
    if inj:
        t = t.merge(pd.concat(inj), on=["season", "week", "team"], how="left")
        t["inj_score"] = t["inj_score"].fillna(0.0)
        t["inj_players_out"] = t["inj_players_out"].fillna(0)
    allowed = off[["game_id", "team", "pass_yds", "rush_yds"]].rename(
        columns={"team": "opponent", "pass_yds": "pass_yds_allowed",
                 "rush_yds": "rush_yds_allowed"})
    t = t.merge(allowed, on=["game_id", "opponent"], how="left")
    print("NFL team-games:", len(t))
    return t


# ============================================================
# 2. COLLEGE DATA  (ESPN scoreboard + box scores + odds)
# ============================================================

ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/college-football"
SESSION = requests.Session()


def espn(path, params):
    for attempt in range(3):
        try:
            r = SESSION.get(f"{ESPN}/{path}", params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def comp_att(x):
    m = re.match(r"\s*(\d+)\s*[-/]\s*(\d+)", str(x))
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def rate(x):
    """'5-12' -> 0.4167"""
    made, tries = comp_att(x)
    return made / tries if tries and tries == tries else np.nan


def college_box(summary):
    """team id -> passing/rushing box score stats"""
    out = {}
    box = summary.get("boxscore", {})
    for t in box.get("teams", []):
        tid = str(t.get("team", {}).get("id"))
        s = {x.get("name"): x.get("displayValue") for x in t.get("statistics", [])}
        cmp_, att = comp_att(s.get("completionAttempts"))
        out[tid] = {
            "pass_yds": num(s.get("netPassingYards")),
            "rush_yds": num(s.get("rushingYards")),
            "pass_cmp": cmp_, "pass_att": att,
            "pass_int": num(s.get("interceptions")),
            "pass_td": np.nan, "qb_name": None,
            "third_down_rate": rate(s.get("thirdDownEff")),
            "turnovers": num(s.get("turnovers")),
            "yds_per_pass": num(s.get("yardsPerPass")),
            "yds_per_rush": num(s.get("yardsPerRushAttempt")),
        }
    for blk in box.get("players", []):
        tid = str(blk.get("team", {}).get("id"))
        if tid not in out:
            continue
        for cat in blk.get("statistics", []):
            if cat.get("name") != "passing":
                continue
            keys = cat.get("keys", [])
            td_i = keys.index("passingTouchdowns") if "passingTouchdowns" in keys else None
            ca_i = (keys.index("completions/passingAttempts")
                    if "completions/passingAttempts" in keys else None)
            tds, best, best_att = 0.0, None, -1.0
            for a in cat.get("athletes", []):
                st = a.get("stats", [])
                if td_i is not None and td_i < len(st):
                    tds += np.nan_to_num(num(st[td_i]))
                if ca_i is not None and ca_i < len(st):
                    att = comp_att(st[ca_i])[1]
                    if att == att and att > best_att:
                        best = a.get("athlete", {}).get("displayName")
                        best_att = att
            out[tid]["pass_td"] = tds if td_i is not None else np.nan
            out[tid]["qb_name"] = best
    return out


def college_odds(summary):
    """(expected home margin, total) from ESPN's betting line, if listed"""
    for pc in summary.get("pickcenter") or []:
        spread, total = num(pc.get("spread")), num(pc.get("overUnder"))
        if spread != spread:
            continue
        if (pc.get("homeTeamOdds") or {}).get("favorite"):
            return abs(spread), total
        if (pc.get("awayTeamOdds") or {}).get("favorite"):
            return -abs(spread), total
        return -spread, total
    return np.nan, np.nan


def college_events(season):
    """Every completed game, found two ways (by day and by week) to miss none."""
    events = {}

    def add(data):
        for ev in (data or {}).get("events", []):
            if not ev.get("status", {}).get("type", {}).get("completed"):
                continue
            if ev.get("season", {}).get("year") not in (None, season):
                continue
            events[str(ev["id"])] = ev

    day, end = pd.Timestamp(f"{season}-08-20"), pd.Timestamp(f"{season + 1}-01-25")
    fails = 0
    while day <= min(end, pd.Timestamp.today()):
        data = espn("scoreboard", {"dates": day.strftime("%Y%m%d"),
                                   "groups": 80, "limit": 1000})
        fails = fails + 1 if data is None else 0
        if fails >= 5:
            raise RuntimeError("ESPN is not answering")
        add(data)
        day += pd.Timedelta(days=1)
    for stype, weeks in [(2, range(1, 17)), (3, range(1, 2))]:
        for wk in weeks:
            add(espn("scoreboard", {"dates": season, "seasontype": stype,
                                    "week": wk, "groups": 80, "limit": 1000}))
    return events


def load_college(seasons):
    rows = []
    for season in seasons:
        events = college_events(season)
        print(f"College {season}: {len(events)} games found - pulling box scores...")
        if len(events) < 600 and pd.Timestamp(f"{season + 1}-02-01") < pd.Timestamp.today():
            print("  WARNING: a full season should be ~800+ games. Some may be missing.")

        for i, (eid, ev) in enumerate(events.items(), 1):
            comp = (ev.get("competitions") or [{}])[0]
            sides = {c.get("homeAway"): c for c in comp.get("competitors", [])}
            if "home" not in sides or "away" not in sides:
                continue
            hs, aws = num(sides["home"].get("score")), num(sides["away"].get("score"))
            when = pd.to_datetime(ev.get("date"), utc=True, errors="coerce")
            if hs != hs or aws != aws or pd.isna(when):
                continue
            et = when.tz_convert("America/New_York")
            stype = ev.get("season", {}).get("type", 2)
            wk = ev.get("week", {}).get("number", np.nan)
            summary = espn("summary", {"event": eid}) or {}
            box = college_box(summary)
            home_line, total_line = college_odds(summary)

            for side, me, them, pf, pa in [
                ("home", sides["home"], sides["away"], hs, aws),
                ("away", sides["away"], sides["home"], aws, hs),
            ]:
                mine = box.get(str(me["team"]["id"]), {})
                theirs = box.get(str(them["team"]["id"]), {})
                rows.append({
                    "season": season, "league": "college",
                    "season_type": "POST" if stype == 3 else "REG",
                    "week": wk, "game_id": "cfb_" + eid,
                    "date": et.strftime("%Y-%m-%d"),
                    "kickoff_et": et.strftime("%H:%M"),
                    "primetime": int(et.hour >= 19),
                    "neutral": int(bool(comp.get("neutralSite"))),
                    "home_away": side,
                    "team": me["team"].get("displayName"),
                    "opponent": them["team"].get("displayName"),
                    "points_for": pf, "points_against": pa,
                    "win": 1.0 if pf > pa else 0.0 if pf < pa else 0.5,
                    "pass_yds": mine.get("pass_yds", np.nan),
                    "rush_yds": mine.get("rush_yds", np.nan),
                    "pass_yds_allowed": theirs.get("pass_yds", np.nan),
                    "rush_yds_allowed": theirs.get("rush_yds", np.nan),
                    "pass_att": mine.get("pass_att", np.nan),
                    "pass_cmp": mine.get("pass_cmp", np.nan),
                    "pass_td": mine.get("pass_td", np.nan),
                    "pass_int": mine.get("pass_int", np.nan),
                    "qb_name": mine.get("qb_name"),
                    "team_line_margin": home_line if side == "home" else -home_line,
                    "total_line": total_line,
                    "third_down_rate": mine.get("third_down_rate", np.nan),
                    "turnovers": mine.get("turnovers", np.nan),
                    "yds_per_pass": mine.get("yds_per_pass", np.nan),
                    "yds_per_rush": mine.get("yds_per_rush", np.nan),
                })
            if i % 200 == 0:
                print(f"  {i}/{len(events)}")
            time.sleep(0.05)

    t = pd.DataFrame(rows)
    if CFBD_API_KEY and len(t):
        for season in seasons:
            t = add_cfbd(t, season)
    print("College team-games:", len(t))
    return t


# ---------- optional CollegeFootballData.com add-on ----------
CFBD = "https://api.collegefootballdata.com"


def cfbd(path, params, must=False):
    for attempt in range(3):
        try:
            r = SESSION.get(CFBD + path, params=params, timeout=60,
                            headers={"Authorization": f"Bearer {CFBD_API_KEY}"})
            if r.status_code == 401:
                print("  CFBD key rejected - check CFBD_API_KEY")
                if must:
                    break
                return None
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(2 * (attempt + 1))
    print("  CFBD did not answer for", path, params)
    if must:
        raise RuntimeError(f"CFBD did not answer for {path} {params}")
    return None


def pick(d, *names):
    """First key that exists - the API has used both camelCase and snake_case."""
    for n in names:
        if isinstance(d, dict) and d.get(n) is not None:
            return d[n]
    return None


_CFBD_NAMES = {}
CFBD_SHORT = {}          # full name -> scoreboard abbreviation


def cfbd_names():
    """team id -> 'Georgia Bulldogs'"""
    if not _CFBD_NAMES:
        for x in cfbd("/teams", {}, must=True):
            CFBD_SHORT[f"{x.get('school')} {x.get('mascot') or ''}".strip()] = x.get("abbreviation")
            _CFBD_NAMES[pick(x, "id")] = f"{x.get('school')} {x.get('mascot') or ''}".strip()
    return _CFBD_NAMES


def cfbd_games(season):
    """Every game with an FBS team in it."""
    out = []
    for stype in ["regular", "postseason"]:
        for g in cfbd("/games", {"year": season, "seasonType": stype, "classification": "fbs"}, must=True):
            cls = [pick(g, "homeClassification", "home_division"), pick(g, "awayClassification", "away_division")]
            when = pd.to_datetime(pick(g, "startDate", "start_date"), utc=True, errors="coerce")
            if (any(cls) and "fbs" not in cls) or pd.isna(when):
                continue
            names = cfbd_names()
            sides = {}
            for sd in ["home", "away"]:
                school = pick(g, sd + "Team", sd + "_team")
                sides[sd] = names.get(pick(g, sd + "Id", sd + "_id"), school)
            out.append({"id": str(g["id"]), "stype": stype, "week": g.get("week"),
                        "et": when.tz_convert("America/New_York"),
                        "completed": bool(g.get("completed")),
                        "neutral": int(bool(pick(g, "neutralSite", "neutral_site"))),
                        "home": sides["home"], "away": sides["away"],
                        "hs": num(pick(g, "homePoints", "home_points")),
                        "as": num(pick(g, "awayPoints", "away_points"))})
    return out


def load_college_cfbd(seasons):
    """About 25 calls per season; the free key allows 1,000 a month."""
    rows = []
    for season in seasons:
        games = [g for g in cfbd_games(season) if g["completed"] and g["hs"] == g["hs"] and g["as"] == g["as"]]
        print(f"College {season}: {len(games)} finished games from CollegeFootballData")
        box = {}
        for stype, wk in sorted({(g["stype"], g["week"]) for g in games}):
            for item in cfbd("/games/teams", {"year": season, "week": wk, "seasonType": stype}, must=True):
                for tm in item.get("teams", []):
                    st = {str(x.get("category")).lower().replace("_", ""): x.get("stat") for x in tm.get("stats", [])}
                    box[(str(item["id"]), str(pick(tm, "homeAway", "home_away")).lower())] = st
        for g in games:
            for side, me, them, pf, pa in [("home", "home", "away", g["hs"], g["as"]),
                                           ("away", "away", "home", g["as"], g["hs"])]:
                a, b = box.get((g["id"], me), {}), box.get((g["id"], them), {})
                cmp_, att = comp_att(a.get("completionattempts"))
                rows.append({
                    "season": season, "league": "college",
                    "season_type": "POST" if g["stype"] == "postseason" else "REG",
                    "week": g["week"], "game_id": "cfb_" + g["id"],
                    "date": g["et"].strftime("%Y-%m-%d"), "kickoff_et": g["et"].strftime("%H:%M"),
                    "primetime": int(g["et"].hour >= 19), "neutral": g["neutral"],
                    "home_away": side, "team": g[me], "opponent": g[them],
                    "points_for": pf, "points_against": pa,
                    "win": 1.0 if pf > pa else 0.0 if pf < pa else 0.5,
                    "pass_yds": num(a.get("netpassingyards")), "rush_yds": num(a.get("rushingyards")),
                    "pass_yds_allowed": num(b.get("netpassingyards")),
                    "rush_yds_allowed": num(b.get("rushingyards")),
                    "pass_att": att, "pass_cmp": cmp_, "pass_td": num(a.get("passingtds")),
                    "pass_int": num(a.get("interceptions")),
                    "third_down_rate": rate(a.get("thirddowneff")), "turnovers": num(a.get("turnovers")),
                    "yds_per_pass": num(a.get("yardsperpass")),
                    "yds_per_rush": num(a.get("yardsperrushattempt")),
                })
    t = pd.DataFrame(rows)
    for season in seasons:
        if len(t):
            t = add_cfbd(t, season, must=True)
    print("College team-games:", len(t))
    return t


def add_cfbd(t, season, must=False):
    """College EPA (CFBD calls it PPA) + success rate, and missing Vegas lines."""
    print(f"  CFBD add-on for {season}...")
    t = t.reset_index(drop=True)
    for c in ["epa_play", "pass_epa_play", "rush_epa_play", "success_rate",
              "team_line_margin", "total_line", "open_line_margin"]:
        t[c] = pd.to_numeric(t[c], errors="coerce").astype(float) if c in t else np.nan
    sea = t["season"] == season

    # 1) advanced stats per team per game
    adv = []
    for stype in ["regular", "postseason"]:
        adv += cfbd("/stats/game/advanced", {"year": season, "seasonType": stype}, must) or []
    filled = 0
    by_game = {g: list(ix) for g, ix in t[sea].groupby("game_id").groups.items()}

    def like(a, b):
        a, b = str(a).lower(), str(b).lower()
        return difflib.SequenceMatcher(None, a, b).ratio() + (0.5 if b.startswith(a) else 0)

    for item in adv:
        rows = by_game.get("cfb_" + str(pick(item, "gameId", "game_id")), [])
        if not rows:
            continue
        # match CFBD's school name ("Georgia") to ESPN's ("Georgia Bulldogs"),
        # using both teams so the two rows can't get mixed up
        name, opp = pick(item, "team") or "", pick(item, "opponent") or ""
        best = max(rows, key=lambda i: like(name, t.at[i, "team"]) + like(opp, t.at[i, "opponent"]))
        off = pick(item, "offense") or {}
        passing = pick(off, "passingPlays", "passing_plays") or {}
        rushing = pick(off, "rushingPlays", "rushing_plays") or {}
        t.at[best, "epa_play"] = num(pick(off, "ppa"))
        t.at[best, "pass_epa_play"] = num(pick(passing, "ppa"))
        t.at[best, "rush_epa_play"] = num(pick(rushing, "ppa"))
        t.at[best, "success_rate"] = num(pick(off, "successRate", "success_rate"))
        filled += 1
    print(f"    advanced stats matched for {filled} team-games")

    # 2) Vegas lines where ESPN had none
    lines = []
    for stype in ["regular", "postseason"]:
        lines += cfbd("/lines", {"year": season, "seasonType": stype}, must) or []
    added = 0
    where = {(t.at[i, "game_id"], t.at[i, "home_away"]): i for i in t.index[sea]}
    for g in lines:
        gid = "cfb_" + str(pick(g, "id"))
        books = pick(g, "lines") or []
        books = sorted(books, key=lambda b: str(pick(b, "provider")).lower() != "consensus")
        for b in books:                            # opening line: first book that lists one
            op = num(pick(b, "spreadOpen", "spread_open"))
            if op == op:
                for side, val in [("home", -op), ("away", op)]:
                    if (gid, side) in where:
                        t.at[where[(gid, side)], "open_line_margin"] = val
                break
        for b in books:
            spread, total = num(pick(b, "spread")), num(pick(b, "overUnder", "over_under"))
            if spread != spread:
                continue
            home_margin = -spread                  # CFBD: -7 = home favored by 7
            for side, val in [("home", home_margin), ("away", -home_margin)]:
                m = sea & (t["game_id"] == gid) & (t["home_away"] == side) & t["team_line_margin"].isna()
                if m.any():
                    t.loc[m, "team_line_margin"] = val
                    t.loc[m & t["total_line"].isna(), "total_line"] = total
                    added += 1
            break
    print(f"    Vegas lines filled for {added} team-games")
    return t


def add_allowed(df):
    """Defense columns = the opponent's offense in the same game."""
    df = df.drop(columns=[c for c in ALLOWED_FROM if c in df.columns])
    opp = df[["game_id", "team"] + list(ALLOWED_FROM.values())].rename(
        columns={"team": "opponent", **{v: k for k, v in ALLOWED_FROM.items()}})
    opp = opp.drop_duplicates(["game_id", "opponent"])
    return df.merge(opp, on=["game_id", "opponent"], how="left")


# ============================================================
# 3b. INJURIES, ROAD TRIPS, REST, HOME/ROAD SPLITS
# ============================================================

INJURY_FIRST_SEASON = 2009     # nflverse weekly injury reports start here
SNAPS_FIRST_SEASON = 2012      # snap counts (who is a starter) start here
INJ_STATUS_W = {"out": 1.0, "doubtful": 0.75, "questionable": 0.25}
# How much one full-time starter at each spot matters (QB is its own flag)
POS_W = {
    "T": 0.35, "G": 0.30, "C": 0.30, "OL": 0.30, "OT": 0.35, "OG": 0.30,
    "WR": 0.30, "TE": 0.20, "RB": 0.20, "FB": 0.05,
    "DE": 0.35, "EDGE": 0.35, "DT": 0.25, "NT": 0.25, "DL": 0.30,
    "OLB": 0.30, "ILB": 0.25, "MLB": 0.25, "LB": 0.25,
    "CB": 0.35, "DB": 0.30, "S": 0.25, "FS": 0.25, "SS": 0.25, "SAF": 0.25,
    "K": 0.10, "P": 0.05, "LS": 0.02,
}
DEFAULT_SHARE = 0.5            # playing time when we don't know it (pre-2012)
SPLIT_PRIOR = 3                # home/road splits: pretend games at the team's normal level
ROAD_TRIP_MIN = 2              # "2nd straight road game or more"


def name_key(s):
    s = re.sub(r"[^a-z .]", "", str(s).lower())
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b\.?", "", s)
    return " ".join(s.replace(".", ". ").split())


def last_name(s):
    """'P.Mahomes' / 'Patrick Mahomes II' -> 'mahomes'"""
    parts = name_key(s).replace(".", " ").split()
    return parts[-1] if parts else ""


def injury_scores(season):
    """
    One row per team per week: how much talent is listed out.
    inj_score = sum over listed players of
                status weight (out 1, doubtful .75, questionable .25)
              x position weight x share of snaps he'd been playing.
    """
    if season < INJURY_FIRST_SEASON:
        return pd.DataFrame()
    inj = pd.read_csv(f"{NFLVERSE}/injuries/injuries_{season}.csv", low_memory=False)
    status_col = "report_status" if "report_status" in inj else "status"
    inj["status_w"] = inj[status_col].astype(str).str.strip().str.lower().map(INJ_STATUS_W)
    inj = inj[inj["status_w"].notna()].copy()
    inj["team"] = inj["team"].replace(TEAM_FIX)
    inj["week"] = pd.to_numeric(inj["week"], errors="coerce").astype("int64")
    inj["pos"] = inj["position"].astype(str).str.upper().str.strip()
    inj["key"] = inj["full_name"].map(name_key)

    # playing time from snap counts (share of snaps in his last 4 games before this week)
    inj["share"] = np.nan
    if season >= SNAPS_FIRST_SEASON:
        try:
            sn = pd.read_csv(f"{NFLVERSE}/snap_counts/snap_counts_{season}.csv", low_memory=False)
            sn["team"] = sn["team"].replace(TEAM_FIX)
            sn["week"] = pd.to_numeric(sn["week"], errors="coerce").astype("int64")
            sn["key"] = sn["player"].map(name_key)
            sn["pct"] = sn[["offense_pct", "defense_pct"]].max(axis=1)
            sn["pct"] = np.where(sn["pct"] > 1.5, sn["pct"] / 100, sn["pct"])   # 0-100 -> 0-1
            sn = sn.sort_values("week")
            sn["share"] = (sn.groupby(["team", "key"])["pct"]
                             .transform(lambda s: s.rolling(4, min_periods=1).mean()))
            sn = sn[["team", "key", "week", "share"]].dropna()
            left = inj.drop(columns="share").sort_values("week")
            inj = pd.merge_asof(left, sn.sort_values("week"), on="week", by=["team", "key"],
                                direction="backward", allow_exact_matches=False)
        except Exception as e:
            print(f"  snap counts {season} unavailable ({str(e)[:60]}) - using default playing time")
    inj["share"] = inj["share"].fillna(DEFAULT_SHARE)

    qb = inj["pos"] == "QB"
    inj["value"] = np.where(qb, 0.0, inj["status_w"] * inj["pos"].map(POS_W).fillna(0.15) * inj["share"])
    inj["starter_out"] = ((inj["status_w"] >= 0.75) & (inj["share"] >= 0.5) & ~qb).astype(int)
    qb_rows = inj[qb & (inj["status_w"] >= 0.75)]

    out = (inj.groupby(["season", "week", "team"])
              .agg(inj_score=("value", "sum"), inj_players_out=("starter_out", "sum"))
              .reset_index())
    qbs = (qb_rows.groupby(["season", "week", "team"])["full_name"]
                  .agg(lambda s: ";".join(last_name(x) for x in s)).rename("injured_qbs").reset_index())
    return out.merge(qbs, on=["season", "week", "team"], how="left")


def add_context(df):
    """Rest days, road streak, QB-out flag, and the opponent's versions."""
    df = df.sort_values(["date", "kickoff_et"]).reset_index(drop=True)
    df["is_road"] = ((df["home_away"] == "away") | (df["neutral"] == 1)).astype(int)
    rest = np.full(len(df), np.nan)
    streak = np.zeros(len(df), dtype=int)
    qb_out = np.zeros(len(df), dtype=int)

    for (_, _), idx in df.groupby(["league", "team"], sort=False).groups.items():
        idx = list(idx)
        dates = df.loc[idx, "date"].to_numpy()
        road = df.loc[idx, "is_road"].to_numpy()
        qbn = df.loc[idx, "qb_name"].to_numpy()
        hurt = df.loc[idx, "injured_qbs"].to_numpy()
        prev_date, run, recent = None, 0, []
        for j, i in enumerate(idx):
            gap = None if prev_date is None else (dates[j] - prev_date) / np.timedelta64(1, "D")
            if gap is not None:
                rest[i] = gap
            if gap is None or gap > 60:            # new season: road trip resets
                run = 0                             # (last season's starting QB still counts)
            run = run + 1 if road[j] else 0
            streak[i] = run
            if recent and isinstance(hurt[j], str) and hurt[j]:
                starter = max(recent[::-1], key=recent.count)
                qb_out[i] = int(last_name(starter) in hurt[j].split(";"))
            if isinstance(qbn[j], str) and qbn[j]:
                recent = (recent + [qbn[j]])[-3:]
            prev_date = dates[j]

    df["rest_days"] = rest
    df["road_streak"] = streak
    df["qb_out"] = qb_out
    opp = df[["game_id", "team", "rest_days", "road_streak", "inj_score", "qb_out"]].rename(
        columns={"team": "opponent", "rest_days": "opp_rest_days", "road_streak": "opp_road_streak",
                 "inj_score": "opp_inj_score", "qb_out": "opp_qb_out"})
    df = df.drop(columns=[c for c in opp.columns if c.startswith("opp_") and c in df.columns])
    df = df.merge(opp.drop_duplicates(["game_id", "opponent"]), on=["game_id", "opponent"], how="left")
    return df.drop(columns="is_road")


def game_context(data, league, home, away, date, neutral):
    """Rest and road streak for an upcoming game, from each team's last game."""
    date = pd.Timestamp(date)
    out = {}
    for side, team, road_now in [("home", home, bool(neutral)), ("away", away, True)]:
        past = data[(data["league"] == league) & (data["team"] == team) & (data["date"] < date)]
        if past.empty:
            out[f"{side}_rest"], out[f"{side}_road_streak"] = np.nan, int(road_now)
            continue
        last = past.iloc[-1]
        gap = (date - last["date"]).days
        last_road = (last["home_away"] == "away") or (last["neutral"] == 1)
        run = (int(last["road_streak"]) if last_road and gap <= 60 else 0) + 1 if road_now else 0
        out[f"{side}_rest"], out[f"{side}_road_streak"] = gap, run
    return out


def live_injuries(data, season, week, team, date):
    """Injury score and QB-out flag for an upcoming NFL game."""
    key = (season, week)
    if key not in _INJ_CACHE:
        try:
            _INJ_CACHE[key] = injury_scores(season)
        except Exception:
            _INJ_CACHE[key] = pd.DataFrame()
    t = _INJ_CACHE[key]
    if t.empty:
        return 0.0, 0
    row = t[(t["week"] == week) & (t["team"] == team)]
    if row.empty:
        return 0.0, 0
    past = data[(data["league"] == "nfl") & (data["team"] == team) & (data["date"] < pd.Timestamp(date))]
    recent = [q for q in past["qb_name"].tail(3) if isinstance(q, str)]
    hurt = row["injured_qbs"].iloc[0]
    qb = int(bool(recent) and isinstance(hurt, str)
             and last_name(max(recent[::-1], key=recent.count)) in hurt.split(";"))
    return float(row["inj_score"].iloc[0]), qb


_INJ_CACHE = {}


def _hurt_qbs(season, week, team):
    """Quarterbacks listed out or doubtful this week, as 'name;name' (live_injuries fills the cache)."""
    t = _INJ_CACHE.get((season, week))
    if t is None or t.empty:
        return ""
    h = t[(t["week"] == week) & (t["team"] == team)]["injured_qbs"]
    return h.iloc[0] if len(h) and isinstance(h.iloc[0], str) else ""


# ============================================================
# 3. BUILD OR LOAD THE 2-SEASON CSV
# ============================================================

def use_drive():
    """In Colab, keep the data folder in Google Drive."""
    global DATA_DIR
    if not USE_GOOGLE_DRIVE or os.environ.get("FOOTBALL_DATA_DIR"):
        return
    try:
        from google.colab import drive
    except ImportError:
        return                                   # not in Colab
    try:
        drive.mount("/content/drive")
        DATA_DIR = "/content/drive/MyDrive/football_data"
        print("Saving data to Google Drive:", DATA_DIR)
    except Exception as e:
        print("Google Drive not available, keeping data in Colab:", str(e)[:80])


def refresh(league):
    """Re-download this league's newest season? SKIP_REFRESH="college" saves the college key's calls."""
    return REFRESH_LATEST and league not in os.environ.get("SKIP_REFRESH", "").split(",")


def get_data():
    use_drive()
    pd.DataFrame(columns=TEMPLATE_COLUMNS).to_csv(TEMPLATE_FILE, index=False)
    os.makedirs(DATA_DIR, exist_ok=True)
    loaders = {"nfl": load_nfl, "college": load_college_cfbd if CFBD_API_KEY else load_college}
    parts = []
    seed = None
    for p in (NFL_SEED_FILE, os.path.join(DATA_DIR, NFL_SEED_FILE)):
        if os.path.exists(p):
            seed = pd.read_csv(p, low_memory=False)
            print("Using NFL seasons from", p)
            break

    for league, seasons in LEAGUE_SEASONS.items():
        latest = max(seasons)
        for season in seasons:
            tag = "college_cfbd" if league == "college" and CFBD_API_KEY else league
            path = f"{DATA_DIR}/{tag}_{season}.csv"
            if os.path.exists(path) and not (refresh(league) and season == latest):
                cached = pd.read_csv(path)
                need = "epa_play" if league == "college" else "inj_score"
                stale = league == "nfl" and (cached["team"].isin(TEAM_FIX).any() or (
                    season >= INJURY_FIRST_SEASON and cached["inj_score"].isna().all()
                    if "inj_score" in cached else True))
                if need in cached.columns and not stale:   # older files lack newer stats
                    if (league == "college" and CFBD_API_KEY
                            and cached["epa_play"].notna().mean() < 0.5):
                        cached = add_cfbd(cached, season)     # saved before you had a key
                        cached.to_csv(path, index=False)
                    parts.append(cached)
                    continue
                print(f"  {path} is from an older version - downloading again")
            if league == "nfl" and seed is not None and not (refresh(league) and season == latest):
                part = seed[seed["season"] == season]
                if len(part):
                    part = part.reindex(columns=TEMPLATE_COLUMNS)
                    part.to_csv(path, index=False)
                    parts.append(part)
                    continue
            try:
                part = loaders[league]([season])
                for c in TEMPLATE_COLUMNS:
                    if c not in part:
                        part[c] = np.nan
                part = part[TEMPLATE_COLUMNS]
                if os.path.exists(path):
                    old = pd.read_csv(path)
                    if len(part) < len(old):
                        print(f"  {league} {season}: new download is smaller - keeping saved copy")
                        parts.append(old)
                        continue
                part.to_csv(path, index=False)
                print(f"  saved {path}")
                parts.append(part)
            except Exception as e:
                print(f"{league} {season} download failed: {str(e)[:150]}")
                if os.path.exists(path):
                    print("  using the saved copy instead")
                    parts.append(pd.read_csv(path))

    if not parts:
        raise RuntimeError("Nothing downloaded - check internet access.")
    df = pd.concat(parts, ignore_index=True)
    df = add_allowed(df)
    for c in TEMPLATE_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan

    missing = [c for c in TEMPLATE_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"CSV is missing columns: {missing}")

    df["date"] = pd.to_datetime(df["date"])
    df["kickoff_et"] = df["kickoff_et"].fillna("").astype(str)
    df["margin"] = df["points_for"] - df["points_against"]
    df["inj_score"] = pd.to_numeric(df["inj_score"], errors="coerce")
    df = add_context(df)
    df.to_csv(ALL_GAMES_FILE, index=False)
    print("Saved every game to", ALL_GAMES_FILE)
    return df


def coverage(df):
    cols = ["pass_yds", "rush_yds", "pass_att", "pass_td", "team_line_margin",
            "total_line", "epa_play", "success_rate", "explosive_rate", "cpoe",
            "third_down_rate", "turnovers", "yds_per_pass"]
    t = df.groupby(["league", "season"])[cols].agg(lambda s: s.notna().mean() * 100)
    t.insert(0, "team_games", df.groupby(["league", "season"]).size())
    return t.round(1)


# ============================================================
# 4. THE NINE CATEGORIES  (raw AND opponent-adjusted)
# ============================================================

AVG_COLS = ["points_for", "points_against", "margin", "pass_yds",
            "rush_yds", "pass_yds_allowed", "rush_yds_allowed",
            "pass_epa_play", "rush_epa_play", "pass_epa_play_allowed",
            "rush_epa_play_allowed", "yds_per_pass", "yds_per_rush",
            "yds_per_pass_allowed", "yds_per_rush_allowed"]

# Extra advanced stats - not in your nine, but checked to see if they help.
# +1 = higher is better for the team, -1 = lower is better
EXTRAS = {
    "epa_play": 1, "epa_play_allowed": -1,
    "success_rate": 1, "success_rate_allowed": -1,
    "explosive_rate": 1, "explosive_rate_allowed": -1,
    "cpoe": 1, "air_yds_att": 1, "yac_per_catch": 1,
    "sack_rate": -1, "sack_rate_forced": 1,
    "third_down_rate": 1, "third_down_rate_allowed": -1,
    "turnovers": -1, "takeaways": 1,
}
QB_COLS = ["pass_cmp", "pass_att", "pass_yds", "pass_td", "pass_int"]

# stat you gained -> the opponent's "allowed" average it's judged against
ADJUST_PAIRS = {
    "pass_yds": "pass_yds_allowed",
    "rush_yds": "rush_yds_allowed",
    "pass_yds_allowed": "pass_yds",
    "rush_yds_allowed": "rush_yds",
    "pass_epa_play": "pass_epa_play_allowed",
    "rush_epa_play": "rush_epa_play_allowed",
    "pass_epa_play_allowed": "pass_epa_play",
    "rush_epa_play_allowed": "rush_epa_play",
    "yds_per_pass": "yds_per_pass_allowed",
    "yds_per_rush": "yds_per_rush_allowed",
    "yds_per_pass_allowed": "yds_per_pass",
    "yds_per_rush_allowed": "yds_per_rush",
}

# Four ways to fill the nine categories. "eff" = EPA per play where we have
# it (all NFL, college with a CFBD key), otherwise yards per play.
CAT_SETS = {
    "z_":   {c: c for c in CATS},
    "za_":  {c: ("adj_" + c if c in {"pass_def", "run_def", "run_off", "pass_off", "point_diff"} else c) for c in CATS},
    "ze_":  {**{c: c for c in CATS}, "pass_off": "e_pass_off", "run_off": "e_run_off",
             "pass_def": "e_pass_def", "run_def": "e_run_def"},
    "zea_": {**{c: c for c in CATS}, "pass_off": "adj_e_pass_off", "run_off": "adj_e_run_off",
             "pass_def": "adj_e_pass_def", "run_def": "adj_e_run_def",
             "point_diff": "adj_point_diff"},
}
ADJUSTED_CATS = {"pass_def", "run_def", "run_off", "pass_off", "point_diff"}


def passer_rating(cmp_, att, yds, td, ints):
    att = np.asarray(att, float)
    att = np.where(att > 0, att, np.nan)
    clip = lambda x: np.clip(x, 0, 2.375)
    a = clip((np.asarray(cmp_, float) / att - 0.3) * 5)
    b = clip((np.asarray(yds, float) / att - 3) * 0.25)
    c = clip(np.asarray(td, float) / att * 20)
    d = clip(2.375 - np.asarray(ints, float) / att * 25)
    return (a + b + c + d) / 6 * 100


def blended(h, cols):
    grp = h.groupby("team")
    recent = grp.tail(RECENT_GAMES)
    return ((1 - RECENT_SHARE) * grp[cols].mean()
            + RECENT_SHARE * recent.groupby("team")[cols].mean())


def opponent_adjust(h):
    """
    300 yards vs a defense that allows 350 is worse than
    300 yards vs a defense that allows 200.
    Each game's stat is shifted by how easy/hard that opponent is,
    compared with an average team. Opponents with few games count less.
    """
    h = h.copy()
    grp = h.groupby("team")
    team_avg = grp[AVG_COLS].mean()
    n = grp.size()
    trust = (n / (n + OPP_SHRINK)).rename("trust")
    league_avg = team_avg.mean()

    opp = team_avg.reindex(h["opponent"]).set_index(h.index)
    opp_trust = trust.reindex(h["opponent"]).fillna(0).to_numpy()

    for stat, opp_col in ADJUST_PAIRS.items():
        if h[stat].isna().all():
            h["adj_" + stat] = np.nan
            continue
        easier_by = (opp[opp_col] - league_avg[opp_col]).fillna(0) * opp_trust
        h["adj_" + stat] = h[stat] - easier_by

    # Margin: beating a good team by 3 > beating a bad team by 3
    h["adj_margin"] = h["margin"] + (opp["margin"] - league_avg["margin"]).fillna(0) * opp_trust
    return h


def team_snapshot(season_hist, all_hist):
    """Every team's nine category values, from games ALREADY played."""
    h = opponent_adjust(season_hist)
    grp = h.groupby("team")

    adj_cols = ["adj_" + c for c in ADJUST_PAIRS] + ["adj_margin"]
    avg = blended(h, AVG_COLS + adj_cols + list(EXTRAS))

    snap = pd.DataFrame(index=avg.index)
    snap["games"] = grp.size()
    snap["pf"] = avg["points_for"]
    snap["pa"] = avg["points_against"]

    # raw versions
    snap["pass_def"] = -avg["pass_yds_allowed"]       # fewer allowed = better
    snap["run_def"] = -avg["rush_yds_allowed"]
    snap["run_off"] = avg["rush_yds"]
    snap["pass_off"] = avg["pass_yds"]
    snap["point_diff"] = avg["margin"]

    # opponent-adjusted versions
    snap["adj_pass_def"] = -avg["adj_pass_yds_allowed"]
    snap["adj_run_def"] = -avg["adj_rush_yds_allowed"]
    snap["adj_run_off"] = avg["adj_rush_yds"]
    snap["adj_pass_off"] = avg["adj_pass_yds"]
    snap["adj_point_diff"] = avg["adj_margin"]

    # efficiency versions: EPA per play if this league/season has it,
    # otherwise yards per play
    use_epa = h["pass_epa_play"].notna().mean() >= 0.5
    po, ro = ("pass_epa_play", "rush_epa_play") if use_epa else ("yds_per_pass", "yds_per_rush")
    for pre in ["", "adj_"]:
        snap[pre + "e_pass_off"] = avg[pre + po]
        snap[pre + "e_run_off"] = avg[pre + ro]
        snap[pre + "e_pass_def"] = -avg[pre + po + "_allowed"]
        snap[pre + "e_run_def"] = -avg[pre + ro + "_allowed"]

    for x, sign in EXTRAS.items():
        snap["x_" + x] = sign * avg[x]

    snap["record"] = grp["win"].mean()

    # Strength of record: your win % + how good your opponents are
    opp_wp = h["opponent"].map(snap["record"])
    snap["sor"] = snap["record"] + h.assign(o=opp_wp).groupby("team")["o"].mean()

    # QB: passer rating on season totals, blended with last few games
    def rating(df):
        s = df.groupby("team")[QB_COLS].sum(min_count=1)
        return pd.Series(passer_rating(s["pass_cmp"], s["pass_att"],
                                       s["pass_yds"], s["pass_td"],
                                       s["pass_int"]), index=s.index)
    snap["qb"] = ((1 - RECENT_SHARE) * rating(h)
                  + RECENT_SHARE * rating(grp.tail(RECENT_GAMES)))

    # Primetime: win % in night games across both seasons, pulled toward .500
    p = all_hist[all_hist["primetime"] == 1].groupby("team")["win"].agg(["sum", "count"])
    prime = (p["sum"] + 0.5 * PRIME_PRIOR) / (p["count"] + PRIME_PRIOR) - 0.5
    snap["primetime"] = prime.reindex(snap.index).fillna(0.0)

    # Home/road splits: how much better (or worse) than usual at home / on the road
    nn = h[h["neutral"] == 0]
    overall = h.groupby("team")["margin"].mean()
    for side, col in [("home", "home_split"), ("away", "road_split")]:
        s_ = nn[nn["home_away"] == side].groupby("team")["margin"].agg(["sum", "count"])
        dev = (s_["sum"] - s_["count"] * overall.reindex(s_.index)) / (s_["count"] + SPLIT_PRIOR)
        snap[col] = dev.reindex(snap.index).fillna(0.0)

    for c in CATS:
        if c not in ADJUSTED_CATS:
            snap["adj_" + c] = snap[c]

    value_cols = sorted({col for m in CAT_SETS.values() for col in m.values()}
                        | {"x_" + x for x in EXTRAS})
    scale = snap.loc[snap["games"] >= MIN_GAMES, value_cols].std().replace(0, np.nan)
    return snap, scale


def matchup(snap, scale, home, away, league, neutral, primetime):
    """Home-team edge in every category, in standard deviations."""
    if home not in snap.index or away not in snap.index:
        return None
    H, A = snap.loc[home], snap.loc[away]
    if H["games"] < MIN_GAMES or A["games"] < MIN_GAMES:
        return None

    out = {
        "edge": 0.0 if neutral else HOME_EDGE[league],
        "base_total": float((H["pf"] + A["pa"]) / 2 + (A["pf"] + H["pa"]) / 2),
        "split_edge": 0.0 if neutral else float(H["home_split"] - A["road_split"]),
    }
    for prefix, mapping in CAT_SETS.items():
        cols = [mapping[c] for c in CATS]
        z = ((H[cols] - A[cols]) / scale[cols]).astype(float)
        z = z.fillna(0.0).clip(-Z_CAP, Z_CAP)          # missing stat = no edge
        for c, v in zip(CATS, z):
            out[prefix + c] = 0.0 if (c == "primetime" and not primetime) else v
    xcols = ["x_" + x for x in EXTRAS]
    zx = ((H[xcols] - A[xcols]) / scale[xcols]).astype(float).clip(-Z_CAP, Z_CAP)
    for x, v in zip(EXTRAS, zx):
        out["zx_" + x] = v                                # NaN kept: shows as missing
    return out


# ============================================================
# 4b. WHO IS ACTUALLY STARTING AT QUARTERBACK (NFL)
# ============================================================
# Catches benchings, injured reserve and returns, not only names on the injury report.
#   value  the starter's EPA per play from his own past games, minus the value of the
#          quarterbacks who built this team's season numbers
#   new    1 = he is not the usual starter of the last three games

QB_HALF_LIFE, QB_PRIOR_PLAYS, QB_PRIOR = 300, 150, -0.10     # days, plays, EPA vs average
STARTER_COLS = ["qb_value_edge", "qb_new_edge"]
STARTERS = None                          # filled once per run
NIGHT_SD = 0.12                          # typical spread of night records between starters


class Starters:
    def __init__(self, first, last):
        cols = ["player_id", "season", "game_id", "attempts", "sacks_suffered",
                "passing_epa", "carries", "rushing_epa"]
        g = pd.read_csv(f"{NFLVERSE}/schedules/games.csv", low_memory=False)
        g = g[g["season"].between(first, last)].copy()
        g["date"] = pd.to_datetime(g["gameday"])
        p = pd.concat([pd.read_csv(f"{NFLVERSE}/stats_player/stats_player_week_{y}.csv",
                                   usecols=cols, low_memory=False) for y in range(first, last + 1)])
        p = p[p["attempts"].fillna(0) >= 1].copy()
        p["date"] = p["game_id"].map(g.set_index("game_id")["date"])
        p = p[p["date"].notna()].sort_values("date")
        p["n"] = p["attempts"] + p["sacks_suffered"].fillna(0).abs() + p["carries"].fillna(0)
        p["e"] = p["passing_epa"].fillna(0) + p["rushing_epa"].fillna(0)
        s = p.groupby("season")[["e", "n"]].sum()
        self.avg = (s["e"] / s["n"]).shift(1).bfill().to_dict()      # last season's average
        self.hist = {k: (x["date"].to_numpy(), x["e"].to_numpy(), x["n"].to_numpy())
                     for k, x in p.groupby("player_id")}
        self.games, self.nights = {}, {}
        for r in g.sort_values("date").itertuples(index=False):
            for team, qid, name in ((r.home_team, r.home_qb_id, r.home_qb_name),
                                    (r.away_team, r.away_qb_id, r.away_qb_name)):
                if isinstance(qid, str):
                    self.games.setdefault(TEAM_FIX.get(team, team), []).append(
                        (r.date, r.season, r.game_id, qid, name, pd.notna(r.home_score)))
                    if pd.notna(r.home_score) and str(r.gametime) >= "19:00":
                        mine = (r.home_score - r.away_score) * (1 if team == r.home_team else -1)
                        self.nights.setdefault(qid, []).append((r.date, 0.5 if mine == 0 else float(mine > 0)))
        self.memo = {}

    def night(self, team, game_id, hurt=""):
        """His career win % in night starts before this game, pulled toward .500."""
        me = next((x for x in self.games.get(team, []) if x[2] == game_id), None)
        if me is None or (hurt and last_name(me[4]) in hurt.split(";")):
            return 0.0
        w = [win for day, win in self.nights.get(me[3], []) if day < me[0]]
        return (sum(w) + 0.5 * PRIME_PRIOR) / (len(w) + PRIME_PRIOR) - 0.5

    def value(self, qb, day, season):
        """EPA per play against an average quarterback, from games before this day."""
        if (qb, day) not in self.memo:
            avg = self.avg.get(season) or 0.0
            e = n = 0.0
            if qb in self.hist:
                d, ep, pl = self.hist[qb]
                ok = d < np.datetime64(day)
                w = 0.5 ** ((np.datetime64(day) - d[ok]) / np.timedelta64(QB_HALF_LIFE, "D"))
                e, n = (w * ep[ok]).sum(), (w * pl[ok]).sum()
            self.memo[(qb, day)] = (e + (avg + QB_PRIOR) * QB_PRIOR_PLAYS) / (n + QB_PRIOR_PLAYS) - avg
        return self.memo[(qb, day)]

    def team(self, team, game_id, hurt=""):
        """(value change, new starter, his name, listed out) for one team in one game."""
        rows = self.games.get(team, [])
        me = next((x for x in rows if x[2] == game_id), None)
        if me is None:
            return 0.0, 0, None, 0
        day, season, _, qb, name, _ = me
        past = [x for x in rows if x[0] < day and x[5]]
        prev = [x[3] for x in past if x[1] == season]
        if not prev:
            return 0.0, 0, name, 0
        v = [self.value(q, day, season) for q in prev]
        built = (1 - RECENT_SHARE) * np.mean(v) + RECENT_SHARE * np.mean(v[-RECENT_GAMES:])
        if hurt and last_name(name) in hurt.split(";"):              # listed starter is out: plain backup
            return QB_PRIOR - built, 1, None, 1
        last3 = [x[3] for x in past[-3:]]
        usual = max(last3[::-1], key=last3.count)
        return self.value(qb, day, season) - built, int(qb != usual), name, 0


def night_edge(home, away):
    """Primetime category for the NFL: home starter's night record against the away starter's."""
    return float(np.clip((home - away) / NIGHT_SD, -Z_CAP, Z_CAP))


def add_starter_edges(raw):
    """Home-side starter edges for every game. Zero for college, or if the data is down."""
    global STARTERS
    for c in STARTER_COLS:
        raw[c] = 0.0
    if raw.empty or not (raw["league"] == "nfl").any():
        return raw
    try:
        nfl = raw["league"] == "nfl"
        STARTERS = STARTERS or Starters(int(raw.loc[nfl, "season"].min()), CUR_SEASON)
        rows = [(STARTERS.team(h, g), STARTERS.team(a, g))
                for h, a, g in zip(raw.loc[nfl, "home"], raw.loc[nfl, "away"], raw.loc[nfl, "game_id"])]
        raw.loc[nfl, "qb_value_edge"] = [h[0] - a[0] for h, a in rows]
        raw.loc[nfl, "qb_new_edge"] = [float(a[1] - h[1]) for h, a in rows]
        # primetime belongs to the quarterback, not the team
        late = nfl & (raw["primetime"] == 1)
        raw.loc[late, VARIANTS[MAIN["nfl"]][1] + "primetime"] = [
            night_edge(STARTERS.night(h, g), STARTERS.night(a, g))
            for h, a, g in zip(raw.loc[late, "home"], raw.loc[late, "away"], raw.loc[late, "game_id"])]
    except Exception as e:
        STARTERS = None
        print("Starting quarterbacks unavailable, using the injury report only:", repr(e)[:150])
    return raw


# ============================================================
# 5. WALK-FORWARD BACKTEST (no peeking at the future)
# ============================================================

def walk_forward(df):
    out = []
    homes = df[df["home_away"] == "home"]
    for league in ["nfl", "college"]:
        L = df[df["league"] == league]
        for d, day in homes[homes["league"] == league].groupby("date"):
            past = L[L["date"] < d]
            season = day["season"].iloc[0]
            season_hist = past[past["season"] == season]
            if season_hist.empty:
                continue
            snap, scale = team_snapshot(season_hist, past[past["season"] >= season - 1])
            for g in day.itertuples(index=False):
                f = matchup(snap, scale, g.team, g.opponent, league,
                            g.neutral, g.primetime)
                if f is None:
                    continue
                out.append({
                    "season": g.season, "league": league, "date": d,
                    "week": g.week, "game_id": g.game_id,
                    "home": g.team, "away": g.opponent,
                    "neutral": g.neutral, "primetime": g.primetime,
                    "actual_margin": g.margin,
                    "actual_total": g.points_for + g.points_against,
                    "line": g.team_line_margin, "total_line": g.total_line,
                    "open_line": g.open_line_margin,
                    "home_rest": g.rest_days, "away_rest": g.opp_rest_days,
                    "home_road_streak": g.road_streak, "away_road_streak": g.opp_road_streak,
                    "home_inj": g.inj_score, "away_inj": g.opp_inj_score,
                    "home_qb_out": g.qb_out, "away_qb_out": g.opp_qb_out,
                    **f,
                })
    return add_starter_edges(pd.DataFrame(out))


# All four combinations, graded side by side
VARIANTS = {
    "OLD weights, yards (original)":    (ORIGINAL_WEIGHTS, "z_"),
    "NEW weights, yards, opp-adjusted": (WEIGHTS, "za_"),
    "NEW weights, EPA/efficiency":      (WEIGHTS, "ze_"),
    "NEW weights, EPA, opp-adjusted":   (WEIGHTS, "zea_"),
}
# Which version predict_matchup() uses - change after you see the results
MAIN = {"nfl": "NEW weights, EPA, opp-adjusted", "college": "NEW weights, EPA, opp-adjusted"}
BREAK_EVEN = 52.4


def composite(df, weights, prefix):
    return sum(weights[c] * df[prefix + c] for c in CATS)


def norm_cdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2)))


QB_OUT_RIDGE = 0.02


def qb_out_edge(df):
    """+1 = away team's starting QB is out, -1 = home team's, 0 = neither or both. NFL only."""
    qb = (pd.to_numeric(df["away_qb_out"], errors="coerce").fillna(0)
          - pd.to_numeric(df["home_qb_out"], errors="coerce").fillna(0))
    return qb.where(df["league"] == "nfl", 0.0).astype(float)


def fit_params(train, weights, prefix):
    """Learn points-per-unit, total bias and spread of misses."""
    comp = composite(train, weights, prefix)
    y = train["actual_margin"] - train["edge"]
    a, q = (comp * y).sum() / (comp ** 2).sum(), 0.0
    if (weights, prefix) == VARIANTS[MAIN["nfl"]] and STARTER_COLS[0] in train and train[STARTER_COLS].any().all():
        # points for the starting quarterback, learned together with the scale and kept cautious
        x, sd = train[STARTER_COLS], train[STARTER_COLS].std()
        X = np.column_stack([comp, x / sd])
        b = np.linalg.solve(X.T @ X + np.diag([0, 1, 1]) * QB_OUT_RIDGE * len(train), X.T @ y)
        return dict(scale=b[0], qb_out=0.0, qb_value=b[1] / sd.iloc[0], qb_new=b[2] / sd.iloc[1],
                    total_bias=(train["actual_total"] - train["base_total"]).mean(), sigma=(y - X @ b).std())
    qb = qb_out_edge(train)
    if (qb != 0).any() and (weights, prefix) == VARIANTS[MAIN["nfl"]]:
        # points a missing starting QB is worth, learned together with the scale
        # (QB_OUT_RIDGE keeps it cautious; only seasons with injury reports count)
        pen = QB_OUT_RIDGE * int((train["season"] >= INJURY_FIRST_SEASON).sum())
        a, q = np.linalg.solve([[(comp ** 2).sum(), (comp * qb).sum()],
                                [(comp * qb).sum(), (qb ** 2).sum() + pen]],
                               [(comp * y).sum(), (qb * y).sum()])
    return dict(scale=a, qb_out=q,
                total_bias=(train["actual_total"] - train["base_total"]).mean(),
                sigma=(y - a * comp - q * qb).std())


def rolling_predictions(raw, weights, prefix):
    """Each test season uses a scale learned ONLY from the seasons before it."""
    out = []
    for league, first_test in TEST_FROM.items():
        L = raw[raw["league"] == league]
        for season in sorted(L["season"].unique()):
            if season < first_test:
                continue
            train = L[L["season"] < season]
            if len(train) < 100:
                print(f"  skip {league} {season}: not enough earlier games to learn from")
                continue
            p = fit_params(train, weights, prefix)
            r = L[L["season"] == season].copy()
            r["composite"] = composite(r, weights, prefix)
            r["pred_margin"] = r["edge"] + p["scale"] * r["composite"] + p["qb_out"] * qb_out_edge(r)
            if "qb_value" in p:
                r["pred_margin"] += p["qb_value"] * r["qb_value_edge"] + p["qb_new"] * r["qb_new_edge"]
            r["pred_total"] = r["base_total"] + p["total_bias"]
            r["home_win_prob"] = norm_cdf(r["pred_margin"] / p["sigma"])
            r["pred_winner"] = np.where(r["pred_margin"] >= 0, r["home"], r["away"])
            out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ============================================================
# 6. GRADING (vs Vegas, with a luck range)
# ============================================================

def luck_range(n):
    """+/- this many % is normal coin-flip noise at n games (95%)."""
    return 196 * math.sqrt(0.25 / n) if n else np.nan


def grade_one(x):
    dec = x[x["actual_margin"] != 0]
    row = {
        "games": len(x),
        "win_%": 100 * ((dec["pred_margin"] > 0) == (dec["actual_margin"] > 0)).mean(),
        "spread_miss": (x["actual_margin"] - x["pred_margin"]).abs().mean(),
        "total_miss": (x["actual_total"] - x["pred_total"]).abs().mean(),
    }
    v = x.dropna(subset=["line"])
    if len(v):
        row["vegas_spread_miss"] = (v["actual_margin"] - v["line"]).abs().mean()
        ats = v[v["actual_margin"] != v["line"]]
        row["ATS_games"] = len(ats)
        row["ATS_%"] = 100 * ((ats["pred_margin"] > ats["line"])
                              == (ats["actual_margin"] > ats["line"])).mean()
        row["luck_+/-"] = luck_range(len(ats))
        big = ats[(ats["pred_margin"] - ats["line"]).abs() >= 3]
        row["ATS_%_3pt_edge"] = (100 * ((big["pred_margin"] > big["line"])
                                 == (big["actual_margin"] > big["line"])).mean()
                                 if len(big) else np.nan)
        row["3pt_edge_games"] = len(big)
    vt = x.dropna(subset=["total_line"])
    if len(vt):
        row["vegas_total_miss"] = (vt["actual_total"] - vt["total_line"]).abs().mean()
        ou = vt[vt["actual_total"] != vt["total_line"]]
        row["over_under_%"] = 100 * ((ou["pred_total"] > ou["total_line"])
                                     == (ou["actual_total"] > ou["total_line"])).mean()
    return row


def verdict(g):
    ats, luck = g.get("ATS_%", np.nan), g.get("luck_+/-", np.nan)
    if ats != ats:
        return "no Vegas lines to check"
    if ats - luck > BREAK_EVEN:
        return "BEATING VEGAS - bigger than luck"
    if ats > BREAK_EVEN:
        return "above break-even, but could still be luck"
    return "not beating Vegas"


def grade_all(all_res):
    rows = []
    for name, r in all_res.items():
        for league in ["nfl", "college"]:
            x = r[r["league"] == league]
            if len(x):
                rows.append({"model": name, "league": league, **grade_one(x)})
    return pd.DataFrame(rows).round(1)


def by_season(r):
    """Is it steady year to year, or one lucky year?"""
    rows = []
    for (league, season), x in r.groupby(["league", "season"]):
        g = grade_one(x)
        rows.append({"league": league, "season": season, "games": g["games"],
                     "ATS_%": g.get("ATS_%", np.nan), "win_%": g["win_%"],
                     "spread_miss": g["spread_miss"],
                     "vegas_miss": g.get("vegas_spread_miss", np.nan)})
    return pd.DataFrame(rows).round(1)


def phone_summary(all_res):
    """Short lines that fit on a phone screen."""
    print("\n----- QUICK READ (test seasons only) -----")
    print(f"Break-even against the spread: {BREAK_EVEN}%")
    for league in ["nfl", "college"]:
        seasons = sorted(next(iter(all_res.values())).query("league == @league")["season"].unique())
        if not seasons:
            continue
        print(f"\n{league.upper()}  ({seasons[0]}-{seasons[-1]})")
        for name, r in all_res.items():
            x = r[r["league"] == league]
            if x.empty:
                continue
            g = grade_one(x)
            star = "  <- used for predictions" if MAIN[league] == name else ""
            print(f"  {name}{star}")
            print(f"    ATS {g.get('ATS_%', np.nan):.1f}% over {g.get('ATS_games', 0)} games"
                  f" (luck +/-{g.get('luck_+/-', np.nan):.1f})")
            print(f"    winners {g['win_%']:.1f}% | spread miss {g['spread_miss']:.1f}"
                  f" vs Vegas {g.get('vegas_spread_miss', np.nan):.1f}")
            print(f"    -> {verdict(g)}")


def category_check(raw):
    """
    'margin' = how well a stat lines up with who wins by how much.
    'vs_vegas' = how well it lines up with where VEGAS WAS WRONG
    (actual margin minus the line). That second number is the one
    that matters for beating Vegas - even 0.05 would be a real clue.
    """
    rows = {}
    for league, first_test in TEST_FROM.items():
        tr = raw[(raw["league"] == league) & (raw["season"] < first_test)]
        if tr.empty:
            continue
        miss = tr["actual_margin"] - tr["line"]
        for label, prefix in [("yards_adj", "za_"), ("eff_adj", "zea_")]:
            rows[f"{league}_{label}"] = {c: tr[prefix + c].corr(tr["actual_margin"]) for c in CATS}
            rows[f"{league}_{label}_vs_vegas"] = {c: tr[prefix + c].corr(miss) for c in CATS}
    t = pd.DataFrame(rows).round(3)
    t.insert(0, "new_w", pd.Series(WEIGHTS))
    t.insert(0, "old_w", pd.Series(ORIGINAL_WEIGHTS))
    return t


def factors_check(raw):
    """Injuries, QB out, road trips, rest, home/road splits."""
    rows = []
    X = vm_features(raw)
    miss = raw["actual_margin"] - raw["line"]
    for league in ["nfl", "college"]:
        m = raw["league"] == league
        for f in ["injuries", "qb_out", "road_trip_away", "rest", "home_road_split"]:
            x = X.loc[m, f]
            if x.abs().sum() == 0:
                rows.append({"league": league, "factor": f, "games_with_it": 0})
                continue
            rows.append({"league": league, "factor": f,
                         "games_with_it": int((x != 0).sum()),
                         "margin": round(x.corr(raw.loc[m, "actual_margin"]), 3),
                         "vs_vegas": round(x.corr(miss[m]), 3)})
    return pd.DataFrame(rows)


def road_trip_check(raw):
    """Away teams: 1st road game vs 2nd+ straight. Do they fade?"""
    v = raw[raw["line"].notna() & (raw["neutral"] == 0)].copy()
    v["trip"] = np.where(v["away_road_streak"] >= ROAD_TRIP_MIN, "2nd+ straight road game", "1st road game")
    v["away_won"] = v["actual_margin"] < 0
    v["away_vs_line"] = -(v["actual_margin"] - v["line"])          # + = away beat the spread
    pushes = v["away_vs_line"] == 0
    rows = []
    for (lg, trip), x in v.groupby(["league", "trip"]):
        nx = x[~pushes.loc[x.index]]
        rows.append({"league": lg, "away team": trip, "games": len(x),
                     "won_%": round(100 * x["away_won"].mean(), 1),
                     "covered_%": round(100 * (nx["away_vs_line"] > 0).mean(), 1),
                     "pts_vs_spread": round(x["away_vs_line"].mean(), 2),
                     "luck_+/-": round(luck_range(len(nx)), 1)})
    return pd.DataFrame(rows)


def extras_check(raw):
    rows = []
    for league, first_test in TEST_FROM.items():
        tr = raw[(raw["league"] == league) & (raw["season"] < first_test)]
        if tr.empty:
            continue
        miss = tr["actual_margin"] - tr["line"]
        for x in EXTRAS:
            z = tr["zx_" + x]
            rows.append({"league": league, "stat": x,
                         "have_%": round(100 * z.notna().mean()),
                         "margin": z.corr(tr["actual_margin"]),
                         "vs_vegas": z.corr(miss)})
    t = pd.DataFrame(rows)
    return t.sort_values(["league", "vs_vegas"], ascending=[False, False]).round(3)



# ============================================================
# 6b. VEGAS-MISS MODEL
#   Starts from the Vegas line and only predicts how far Vegas
#   will MISS, using your nine categories + the advanced stats.
#   Each season is predicted by a model fit ONLY on earlier
#   seasons - so every graded game is one it has never seen.
# ============================================================

VM_NAME = "VEGAS-MISS model"
RIDGE = 0.3          # higher = more cautious (smaller edges). Don't tune it
                     # to the test results - that's fooling yourself.
MIN_EDGE = [0, 1, 2, 3]   # only "bet" when the model disagrees by this many pts


def vm_features(df):
    X = pd.DataFrame(index=df.index)
    X["intercept"] = 1.0
    for c in CATS:
        X["cat_" + c] = df["zea_" + c].fillna(0.0)
    for x in EXTRAS:
        X["stat_" + x] = df["zx_" + x].fillna(0.0)
    X["vegas_line"] = df["line"] / 7.0          # are big favorites over/under-rated?

    def col(name, fill=0.0):
        return (pd.to_numeric(df[name], errors="coerce").fillna(fill)
                if name in df else pd.Series(fill, index=df.index, dtype=float))
    X["injuries"] = (col("away_inj") - col("home_inj")) / 1.5          # + = away team more banged up
    X["qb_out"] = col("away_qb_out") - col("home_qb_out")              # + = away starting QB out
    X["road_trip_away"] = (col("away_road_streak") >= ROAD_TRIP_MIN).astype(float)
    X["road_trip_home"] = (col("home_road_streak") >= ROAD_TRIP_MIN).astype(float)  # neutral sites
    X["rest"] = (col("home_rest", 7).clip(3, 14) - col("away_rest", 7).clip(3, 14)) / 7
    X["home_road_split"] = col("split_edge") / 7
    return X


def fit_vegas_miss(train):
    t = train.dropna(subset=["line"])
    X = vm_features(t)
    y = (t["actual_margin"] - t["line"]).to_numpy(float)
    A = X.to_numpy(float)
    pen = RIDGE * len(t) * np.eye(A.shape[1])
    pen[0, 0] = 0.0                               # don't shrink the intercept
    beta = np.linalg.solve(A.T @ A + pen, A.T @ y)
    return pd.Series(beta, index=X.columns)


def vegas_miss_predictions(raw, base):
    """base = results of the main version (fills games with no line)."""
    out = []
    for league, first_test in TEST_FROM.items():
        L = raw[raw["league"] == league]
        for season in sorted(base.loc[base["league"] == league, "season"].unique()):
            train = L[L["season"] < season]
            if train["line"].notna().sum() < 200:
                print(f"  Vegas-miss: skip {league} {season} (under 200 earlier games with lines)")
                continue
            beta = fit_vegas_miss(train)
            r = base[(base["league"] == league) & (base["season"] == season)].copy()
            r["miss_pred"] = vm_features(r) @ beta
            has = r["line"].notna()
            r.loc[has, "pred_margin"] = r.loc[has, "line"] + r.loc[has, "miss_pred"]
            r["pred_winner"] = np.where(r["pred_margin"] >= 0, r["home"], r["away"])
            out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def underdog_table(all_res):
    """Only games where the model picks the UNDERDOG to win outright."""
    rows = []
    for name, r in all_res.items():
        if r.empty:
            continue
        for league in ["nfl", "college"]:
            v = r[(r["league"] == league) & r["line"].notna() & (r["line"] != 0)
                  & (r["actual_margin"] != 0)]
            x = v[v["pred_margin"] * v["line"] < 0]
            if x.empty:
                continue
            rows.append({"model": name, "league": league, "dog_picks": len(x),
                         "dog_won_%": 100 * (x["pred_margin"] * x["actual_margin"] > 0).mean(),
                         "luck_+/-": luck_range(len(x)),
                         "all_dogs_won_%": 100 * (v["line"] * v["actual_margin"] < 0).mean()})
    return pd.DataFrame(rows).round(1)


def edge_table(r):
    """ATS when the model disagrees with Vegas by at least N points."""
    rows = []
    for league in ["nfl", "college"]:
        v = r[(r["league"] == league) & r["line"].notna() & (r["actual_margin"] != r["line"])]
        for m in MIN_EDGE:
            x = v[v["miss_pred"].abs() >= m]
            if x.empty:
                continue
            ats = 100 * ((x["miss_pred"] > 0) == (x["actual_margin"] > x["line"])).mean()
            luck = luck_range(len(x))
            rows.append({"league": league, "min_edge_pts": m, "games": len(x),
                         "ATS_%": ats, "luck_+/-": luck,
                         "verdict": verdict({"ATS_%": ats, "luck_+/-": luck})})
    return pd.DataFrame(rows).round(1)


def opening_line_test(raw, base):
    """Same Vegas-miss model, but taught and graded on the OPENING line."""
    if "open_line" not in raw or raw["open_line"].notna().sum() < 200:
        return pd.DataFrame()
    use = raw[raw["open_line"].notna()]
    use = use.assign(close=use["line"], line=use["open_line"])
    b = base[base["game_id"].isin(use["game_id"])]
    b = b.assign(close=b["line"], line=b["open_line"])
    return vegas_miss_predictions(use, b)


def consistency(r):
    """Does it beat break-even year after year, or was it one lucky year?"""
    rows = []
    for league in ["nfl", "college"]:
        v = r[(r["league"] == league) & r["line"].notna() & (r["actual_margin"] != r["line"])]
        years = []
        for season, x in v.groupby("season"):
            ats = 100 * ((x["pred_margin"] > x["line"]) == (x["actual_margin"] > x["line"])).mean()
            years.append(ats)
            rows.append({"league": league, "season": season, "games": len(x),
                         "ATS_%": round(ats, 1),
                         "beat_52.4": "YES" if ats > BREAK_EVEN else "no"})
        if years:
            won = sum(a > BREAK_EVEN for a in years)
            rows.append({"league": league, "season": "ALL", "games": len(v),
                         "ATS_%": None,
                         "beat_52.4": f"{won} of {len(years)} seasons"})
    return pd.DataFrame(rows)


def vm_weights_table(raw):
    """What the Vegas-miss model leans on (fit on the learning seasons)."""
    cols = {}
    for league, first_test in TEST_FROM.items():
        tr = raw[(raw["league"] == league) & (raw["season"] < first_test)]
        if tr["line"].notna().sum() >= 200:
            cols[league] = fit_vegas_miss(tr).drop("intercept")
    if not cols:
        return pd.DataFrame()
    t = pd.DataFrame(cols)
    t["size"] = t.abs().max(axis=1)
    return t.sort_values("size", ascending=False).drop(columns="size").head(12).round(2)

# ============================================================
# 7. PREDICT ANY MATCHUP (this is what the slot machine calls)
# ============================================================

def predict_matchup(home, away, league="nfl", neutral=False, primetime=False, line=None,
                    date=None, week=None):
    """line = points the HOME team is favored by (home -3.5 -> line=3.5, home +3.5 -> line=-3.5)"""
    L = DATA[DATA["league"] == league]
    season = L["season"].max()
    snap, scale = team_snapshot(L[L["season"] == season],
                                L[L["season"] >= season - 1])
    for name in (home, away):
        if name not in snap.index:
            print(f"'{name}' not found. Close matches:",
                  difflib.get_close_matches(name, list(snap.index), n=3, cutoff=0.4))
            return None
    f = matchup(snap, scale, home, away, league, neutral, primetime)
    if f is None:
        print("Not enough games played yet for one of these teams.")
        return None
    weights, prefix = VARIANTS[MAIN[league]]
    p = LIVE_PARAMS[league]
    if league == "nfl" and primetime and STARTERS and week is not None:
        gid = f"{season}_{int(week):02d}_{away}_{home}"
        f[prefix + "primetime"] = night_edge(*(STARTERS.night(t, gid, _hurt_qbs(season, week, t)) for t in (home, away)))
    comp = sum(weights[c] * f[prefix + c] for c in CATS)
    when = pd.Timestamp(date) if date else pd.Timestamp.today().normalize()
    inj = {}
    if league == "nfl" and week is not None:
        inj["home_inj"], inj["home_qb_out"] = live_injuries(DATA, season, week, home, when)
        inj["away_inj"], inj["away_qb_out"] = live_injuries(DATA, season, week, away, when)
    margin = (f["edge"] + p["scale"] * comp
              + p["qb_out"] * (inj.get("away_qb_out", 0) - inj.get("home_qb_out", 0)))
    starter = {}
    if "qb_value" in p and STARTERS and week is not None:
        for side, t in (("home", home), ("away", away)):
            dv, new, name, out_ = STARTERS.team(t, f"{season}_{int(week):02d}_{away}_{home}", _hurt_qbs(season, week, t))
            starter[side] = dict(pts=round(float(p["qb_value"] * dv - p["qb_new"] * new), 1), new=new, name=name, out=out_)
        margin += starter["home"]["pts"] - starter["away"]["pts"]
    total = f["base_total"] + p["total_bias"]
    prob = float(norm_cdf(margin / p["sigma"]))
    hp, ap = (total + margin) / 2, (total - margin) / 2
    print(f"\n{away} @ {home}  ({league.upper()} {season}, {MAIN[league]})")
    print(f"  Projected score: {home} {hp:.0f} - {away} {ap:.0f}")
    print(f"  Spread: {home} {-margin:+.1f}   Total: {total:.1f}")
    print(f"  {home} win chance: {100*prob:.0f}%")
    print("  Category edges for", home, "(std devs, + = advantage):")
    for c in CATS:
        print(f"    {c:<11} {f[prefix + c]:+.2f}   x weight {weights[c]:.2f}")
    miss = None
    if line is not None and league in LIVE_VM:
        ctx = {**game_context(DATA, league, home, away, when, neutral), **inj}
        print(f"  Rest: {home} {ctx['home_rest']} days, {away} {ctx['away_rest']} days | "
              f"{away} road game #{ctx['away_road_streak']} in a row")
        if "home_inj" in ctx:
            print(f"  Injuries: {home} {ctx['home_inj']:.2f}{' (QB OUT)' if ctx['home_qb_out'] else ''}, "
                  f"{away} {ctx['away_inj']:.2f}{' (QB OUT)' if ctx['away_qb_out'] else ''}")
        row = pd.DataFrame([{**f, **ctx, "line": float(line)}])
        miss = float((vm_features(row) @ LIVE_VM[league]).iloc[0])
        side = home if miss > 0 else away
        print(f"  Vegas has {home} by {line:+.1f}. Vegas-miss model: {miss:+.1f} pts")
        print(f"  -> lean {side}" + ("  (small edge - pass)" if abs(miss) < min(m for m in MIN_EDGE if m > 0) else ""))
    return {"home": home, "away": away, "home_pts": hp, "away_pts": ap,
            "margin": margin, "total": total, "home_win_prob": prob,
            "home_qb_out": bool(inj.get("home_qb_out", 0)), "away_qb_out": bool(inj.get("away_qb_out", 0)),
            "qb_out_pts": round(float(p["qb_out"]), 1), "starters": starter,
            "vegas_miss": miss, "cats": {c: round(float(f[prefix + c]), 2) for c in CATS}}


# ============================================================
# 8. RUN
# ============================================================

def run_backtest(raw):
    """Grade every version on seasons it never saw."""
    res = {name: rolling_predictions(raw, w, prefix) for name, (w, prefix) in VARIANTS.items()}
    print("\nTraining the Vegas-miss model season by season...")
    res[VM_NAME] = vegas_miss_predictions(
        raw, pd.concat([res[MAIN[lg]].query("league == @lg") for lg in ["nfl", "college"]],
                       ignore_index=True))
    return res


def fit_live(raw):
    """Models for upcoming games, learned from every finished game."""
    params, vm = {}, {}
    for league in ["nfl", "college"]:
        tr = raw[raw["league"] == league]
        if len(tr) >= 100:
            w, prefix = VARIANTS[MAIN[league]]
            params[league] = fit_params(tr, w, prefix)
        if tr["line"].notna().sum() >= 200:
            vm[league] = fit_vegas_miss(tr)
    return params, vm


if __name__ == "__main__":
    print("=" * 60)
    print("FOOTBALL NINE-CATEGORY MODEL v14")
    print("=" * 60)
    print("First run downloads several seasons. NFL is quick;")
    print("college box scores can take 20-40 minutes. Each season")
    print("is saved as it finishes, so a re-run picks up where it stopped.\n")

    DATA = get_data()

    print("\nDATA COVERAGE (% of team-games with each stat)")
    show(coverage(DATA))

    print("\nRunning walk-forward backtest (every game predicted from earlier games only)...")
    RAW = walk_forward(DATA)
    ALL_RESULTS = run_backtest(RAW)
    LIVE_PARAMS, LIVE_VM = fit_live(RAW)

    phone_summary(ALL_RESULTS)

    if not ALL_RESULTS[VM_NAME].empty:
        print("\n----- VEGAS-MISS MODEL -----")
        print("Every graded game was predicted by a model that never saw that season.")
        print("\nIs it consistent year to year?")
        show(consistency(ALL_RESULTS[VM_NAME]))
        print("\nWhen it disagrees with Vegas by more points, does it win more?")
        show(edge_table(ALL_RESULTS[VM_NAME]))
        print("\nWhat it leans on (points per 1 std dev; + = Vegas underrates the home side):")
        show(vm_weights_table(RAW))

    OPEN = opening_line_test(RAW, pd.concat(
        [ALL_RESULTS[MAIN[lg]].query("league == @lg") for lg in ["nfl", "college"]], ignore_index=True))
    if not OPEN.empty:
        print("\nOPENING LINE TEST (college) - what if you bet when the line first came out?")
        show(edge_table(OPEN))
        show(consistency(OPEN))

    print("\nUNDERDOG PICKS - only games where the model says the underdog wins outright")
    show(underdog_table(ALL_RESULTS))

    print("\nFULL TABLE (scroll sideways)")
    show(grade_all(ALL_RESULTS))

    print("\nYEAR BY YEAR - the versions used for predictions")
    show(pd.concat([by_season(ALL_RESULTS[MAIN[lg]].query("league == @lg"))
                    for lg in ["nfl", "college"]], ignore_index=True))

    print("\nCATEGORY CHECK (learning seasons)")
    print("margin = matches who wins | vs_vegas = matches where Vegas was WRONG")
    show(category_check(RAW))

    print("\nEXTRA ADVANCED STATS CHECK - best clues against Vegas at the top")
    show(extras_check(RAW))

    print("\nNEW FACTORS (injuries, QB out, road trips, rest, home/road)")
    print("margin = matches who wins | vs_vegas = matches where Vegas was WRONG")
    show(factors_check(RAW))

    print("\nROAD TRIPS - do away teams fade on their 2nd+ straight road game?")
    print("pts_vs_spread below 0 = they do worse than Vegas expected")
    show(road_trip_check(RAW))

    RESULTS = pd.concat([ALL_RESULTS[MAIN[lg]].query("league == @lg") for lg in ["nfl", "college"]],
                        ignore_index=True)
    RESULTS.to_csv(RESULTS_FILE, index=False)
    print(f"\nSaved: {DATA_DIR}/ (one CSV per season), {ALL_GAMES_FILE}, {RESULTS_FILE}")
    print("Colab files vanish when the session ends - download the football_data folder")
    print("or zip it:  !zip -r football_data.zip football_data")
    print('\nTry:  predict_matchup("KC", "BUF", "nfl")')
    print('      predict_matchup("KC", "BUF", "nfl", line=3.5, week=17)   # KC -3.5 at home, injuries from week 17')
    print('      predict_matchup("Georgia", "Alabama", "college", neutral=True)')

"""Builds stats.json: each team's season stats, rank and trend for the app.

Free public data, no keys: nflverse (NFL) and sportsdataverse (college).
Run:  python team_stats.py

Trend compares a team's rank now with the ranks when every team's last
three games are left out.
"""
import json
from math import erf
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import props

NFL = "https://github.com/nflverse/nflverse-data/releases/download"
CFB = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
ET = ZoneInfo("America/New_York")
RECENT = 3                               # games left out for the trend
NIGHT = 19                               # 7 PM Eastern or later
LOWER_IS_BETTER = {"pass_def", "run_def", "sor"}
EPA = ("pass_off", "run_off", "pass_def", "run_def")   # expected points added per play


def add_epa(d, path):
    """Passing and rushing EPA per play, from the same saved files the model learns from.

    Defense is the EPA the opponent had in that game. The newest games stay blank
    until the picks run has saved them.
    """
    e = pd.read_csv(path, usecols=["game_id", "home_away", "pass_epa_play", "rush_epa_play"])
    e = e.drop_duplicates(["game_id", "home_away"]).set_index(["game_id", "home_away"])
    for side, p, r in (("side", "pass_off", "run_off"), ("other", "pass_def", "run_def")):
        x = e.reindex(pd.MultiIndex.from_frame(d[["game_id", side]]))
        d[p], d[r] = x.pass_epa_play.to_numpy(), x.rush_epa_play.to_numpy()
    print(f"  EPA found for {d.pass_off.notna().mean():.0%} of rows in {path}")
    return d.drop(columns=["game_id", "side", "other"])


def load_nfl(season):
    t = pd.read_csv(f"{NFL}/stats_team/stats_team_week_{season}.csv", low_memory=False)
    g = pd.read_csv(f"{NFL}/schedules/games.csv", low_memory=False)
    g = g[(g.season == season) & (g.game_type == "REG") & g.home_score.notna()]
    box = t.set_index(["game_id", "team"])
    rows = []
    for x in g.itertuples():
        for me, opp, pf, pa, site in ((x.home_team, x.away_team, x.home_score, x.away_score, 1),
                                      (x.away_team, x.home_team, x.away_score, x.home_score, -1)):
            if (x.game_id, me) not in box.index or (x.game_id, opp) not in box.index:
                continue
            a, home = box.loc[(x.game_id, me)], me == x.home_team
            rows.append(dict(team=me, opp=opp, date=x.gameday, night=int(x.gametime[:2]) >= NIGHT,
                             site=0 if x.location == "Neutral" else site, pf=pf, pa=pa,
                             game_id=x.game_id, side="home" if home else "away", other="away" if home else "home",
                             cmp=a.completions, att=a.attempts, yds=a.passing_yards,
                             td=a.passing_tds, int_=a.passing_interceptions))
    return add_epa(pd.DataFrame(rows), f"data/nfl_{season}.csv"), set(t.team)


def load_college(season):
    b = pd.read_csv(f"{CFB}/espn_cfb_team_box/team_box_{season}.csv", low_memory=False)
    g = pd.read_csv(f"{CFB}/espn_cfb_schedules/cfb_schedule_{season}.csv", low_memory=False)
    g = g[g.status == "STATUS_FINAL"].drop_duplicates("game_id")
    b = b.drop_duplicates(["game_id", "team_id"]).set_index(["game_id", "team_id"])
    rows = []
    for x in g.itertuples():
        kick = datetime.fromisoformat(x.game_date.replace("Z", "+00:00")).astimezone(ET)
        for me, opp, mid, oid, pf, pa, site in (
                (x.home_team, x.away_team, x.home_id, x.away_id, x.home_score, x.away_score, 1),
                (x.away_team, x.home_team, x.away_id, x.home_id, x.away_score, x.home_score, -1)):
            r = dict(team=me, opp=opp, date=kick.strftime("%Y-%m-%d"), night=kick.hour >= NIGHT,
                     site=0 if x.neutral_site else site, pf=pf, pa=pa,
                     game_id=f"cfb_{x.game_id}", side="home" if site == 1 else "away", other="away" if site == 1 else "home")
            if (x.game_id, mid) in b.index:
                a = b.loc[(x.game_id, mid)]
                c = str(a.completionAttempts).replace("/", "-").split("-")
                r.update(yds=a.netPassingYards, att=float(c[1]) if len(c) == 2 else np.nan)
            rows.append(r)
    d = add_epa(pd.DataFrame(rows), f"data/college_cfbd_{season}.csv")
    # The file also holds some FCS games. A top-division team has nearly its whole season in it.
    n = d.groupby("team").size()
    pool = set(n[n >= 0.6 * n.max()].index)
    while True:                          # keep teams that mostly play others in the pool
        share = d[d.team.isin(pool)].groupby("team").opp.apply(lambda o: o.isin(pool).mean())
        keep = set(share[share >= 0.6].index)
        if keep == pool:
            break
        pool = keep
    return d, pool


def passer_rating(s):
    c = lambda v: float(np.clip(v, 0, 2.375))
    return (c((s.cmp / s.att - .3) * 5) + c((s.yds / s.att - 3) * .25)
            + c(s.td / s.att * 20) + c(2.375 - s.int_ / s.att * 25)) / 6 * 100


def strength_of_record(d, pool, league):
    """Wins compared with what a solid team would be expected to win on the same schedule."""
    cap, sd, hfa = (24, 13.5, 1.5) if league == "nfl" else (35, 16.0, 2.5)
    key = lambda t: t if t in pool else "_other"
    r = {key(t): 0.0 for t in set(d.team) | set(d.opp)}
    m = d.assign(k=d.team.map(key), o=d.opp.map(key), adj=(d.pf - d.pa).clip(-cap, cap) - d.site * hfa)
    for _ in range(60):
        new = (m.adj + m.o.map(r)).groupby(m.k).agg(["sum", "size"])
        new = new["sum"] / (new["size"] + 1.0)
        r = {k: float(v) for k, v in (new - new[[k for k in new.index if k != "_other"]].mean()).items()}
    base = 0.0 if league == "nfl" else float(np.mean(sorted((r[t] for t in pool), reverse=True)[:25]))
    p = [(1 + erf((base - r[o] + s * hfa) / sd / 2 ** .5)) / 2 for o, s in zip(m.o, m.site)]
    won = (d.pf > d.pa) + .5 * (d.pf == d.pa)
    return (won - np.array(p)).groupby(d.team).sum()


def add_starters(teams, season):
    """NFL quarterback row: this week's starter, scored 0 to 100 (50 = average).

    70% value per play (EPA) and 30% accuracy over expected (CPOE), counting
    recent games most and pulling quarterbacks with few plays toward below average.
    """
    cols = ["player_id", "player_name", "season", "team", "game_id", "attempts", "sacks_suffered",
            "passing_epa", "passing_cpoe", "carries", "rushing_epa"]
    p = pd.concat([pd.read_csv(f"{NFL}/stats_player/stats_player_week_{y}.csv", usecols=cols, low_memory=False)
                   for y in range(season - 3, season + 1)])
    p = p[p.attempts.fillna(0) >= 1].copy()
    every = pd.read_csv(f"{NFL}/schedules/games.csv", low_memory=False)
    g = every[every.season >= season - 3].sort_values(["gameday", "gametime"])
    p["date"] = pd.to_datetime(p.game_id.map(dict(zip(g.game_id, g.gameday))))
    p = p[p.date.notna()]
    p["n"] = p.attempts + p.sacks_suffered.fillna(0) + p.carries.fillna(0)
    p["epa"] = p.passing_epa.fillna(0) + p.rushing_epa.fillna(0)
    p["cn"] = p.attempts.where(p.passing_cpoe.notna(), 0)
    p["cp"] = p.passing_cpoe.fillna(0) * p.cn
    last = p[p.season == season - 1]
    avg = last.epa.sum() / last.n.sum()

    # night starts, whole career, for the primetime row (same rule as the model)
    done = every[every.home_score.notna() & (every.gametime.fillna("13:00") >= f"{NIGHT}:00")]
    nights = pd.concat([pd.DataFrame(dict(qb=done[f"{a}_qb_id"], day=pd.to_datetime(done.gameday),
                                          m=done[f"{a}_score"] - done[f"{b}_score"]))
                        for a, b in (("home", "away"), ("away", "home"))])

    starter = {}
    for x in g[g.season == season].itertuples():
        for t, i, name in ((x.home_team, x.home_qb_id, x.home_qb_name), (x.away_team, x.away_qb_id, x.away_qb_name)):
            if t in starter and starter[t][2]:
                continue                       # next game's starter already found
            if isinstance(i, str):
                starter[t] = (i, name, pd.isna(x.home_score))

    def score(i, day):
        x = p[(p.player_id == i) & (p.date < day)]
        w = .5 ** ((day - x.date).dt.days / 300)
        epa = ((w * x.epa).sum() + (avg - .10) * 150) / ((w * x.n).sum() + 150)
        acc = ((w * x.cp).sum() - 200) / ((w * x.cn).sum() + 100)
        r = (epa - avg) / .12 * .7 + acc / 3 * .3
        return (1 + erf((r + .1) / .65 / 2 ** .5)) / 2 * 100

    today = pd.Timestamp(datetime.now(ET).date()) + pd.Timedelta(days=1)
    now = pd.Series({t: score(s[0], today) for t, s in starter.items()})
    old = pd.Series({t: score(s[0], today - pd.Timedelta(days=21)) for t, s in starter.items()})
    a, b = now.rank(ascending=False, method="min"), old.rank(ascending=False, method="min")
    for t, s in starter.items():
        move, parts = b[t] - a[t], s[1].split()
        teams[t]["qb"] = dict(v=f"{now[t]:.0f}", n=f"{parts[0][0]}. {' '.join(parts[1:])}", r=int(a[t]),
                              t=0 if move == 0 else (1 if move > 0 else -1))

    def night(i, day):
        m = nights[(nights.qb == i) & (nights.day < day)].m
        return int((m > 0).sum()), int((m < 0).sum()), int((m == 0).sum())

    grade = lambda r: (r[0] + r[2] / 2 + 2) / (sum(r) + 4)      # pulled toward .500, like the model
    rec = {t: night(s[0], today) for t, s in starter.items()}
    a = pd.Series({t: grade(r) for t, r in rec.items()}).round(6).rank(ascending=False, method="min")
    b = pd.Series({t: grade(night(s[0], today - pd.Timedelta(days=21))) for t, s in starter.items()}
                  ).round(6).rank(ascending=False, method="min")
    for t, (w, l, tie) in rec.items():
        move = b[t] - a[t]
        teams[t]["primetime"] = dict(v=f"{w}-{l}" + (f"-{tie}" if tie else ""), n=teams[t]["qb"]["n"], r=int(a[t]),
                                     t=0 if move == 0 else (1 if move > 0 else -1))


def summarize(d, pool, league):
    out = {}
    sor = strength_of_record(d, pool, league)
    for t, x in d[d.team.isin(pool)].groupby("team"):
        rec = lambda y: (int((y.pf > y.pa).sum()), int((y.pf < y.pa).sum()), int((y.pf == y.pa).sum()))
        s = x[["yds", "att"] + (["cmp", "td", "int_"] if league == "nfl" else [])].dropna().sum()
        out[t] = dict(pass_def=x.pass_def.mean(), run_def=x.run_def.mean(), run_off=x.run_off.mean(),
                      pass_off=x.pass_off.mean(), point_diff=(x.pf - x.pa).mean(),
                      qb=passer_rating(s) if league == "nfl" else s.yds / s.att,
                      sor=-sor[t], record=rec(x), primetime=rec(x[x.night]))
    return out


def ranks(s, k):
    v = pd.Series({t: round(float(x[k]), 6 if k == "sor" or k in EPA else 2) for t, x in s.items()}).dropna()
    return v.rank(ascending=k in LOWER_IS_BETTER, method="min").astype(int)


def build(d, pool, league):
    d = d.sort_values("date").reset_index(drop=True)
    now = summarize(d, pool, league)
    last = d.groupby("team").cumcount(ascending=False) < RECENT
    before = summarize(d[~last], pool, league)
    steady = 0 if league == "nfl" else 2          # college has 130+ teams, so ignore tiny moves
    out = {t: {} for t in now}
    for k in ("pass_def", "run_def", "run_off", "pass_off", "point_diff", "sor", "qb"):
        a, b = ranks(now, k), ranks(before, k)
        for t in now:
            if t not in a:
                continue
            move = int(b.get(t, a[t]) - a[t])
            e = dict(r=int(a[t]), t=0 if abs(move) <= steady else (1 if move > 0 else -1))
            if k != "sor":
                e["v"] = (f"{now[t][k]:+.2f}".replace("-0.00", "+0.00") if k in EPA
                          else f"{now[t][k]:{'+' if k == 'point_diff' else ''}.1f}")
            out[t][k] = e
    for k in ("record", "primetime"):
        for t in now:
            w, l, tie = now[t][k]
            out[t][k] = dict(v=f"{w}-{l}" + (f"-{tie}" if tie else ""))
    return out


def main():
    today = datetime.now(ET)
    season = today.year if today.month >= 8 else today.year - 1
    res = dict(updated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), season=season)
    for name, load in (("nfl", load_nfl), ("college", load_college)):
        d, pool = load(season)
        res[name] = dict(teams=build(d, pool, name), count=len(pool), through=d.date.max())
        if name == "nfl":
            try:
                add_starters(res[name]["teams"], season)
            except Exception as e:             # keep the team passer rating instead
                print("starter scores unavailable:", repr(e)[:150])
        print(name, len(pool), "teams, games through", d.date.max())
    try:                                       # player picks for the parlay machine
        try:
            old = json.load(open("stats.json")).get("props") or json.load(open("props.json"))
        except Exception:
            old = {}
        games = props.build(season, pd.Timestamp(today.date()))
        res["props"] = dict(games=games, week=props.of_the_week(games, json.load(open("picks.json"))["picks"], old.get("week")))
        print("player picks for", len(games), "games")
    except Exception as e:
        print("player picks unavailable:", repr(e)[:200])
    with open("stats.json", "w") as f:
        json.dump(res, f, separators=(",", ":"))


if __name__ == "__main__":
    main()

"""Builds stats.json: each team's season stats, rank and trend for the app.

Free public data, no keys: nflverse (NFL) and sportsdataverse (college).
Run:  python team_stats.py

Trend compares a team's rank now with the ranks when every team's last
three games are left out.
"""
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NFL = "https://github.com/nflverse/nflverse-data/releases/download"
CFB = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
ET = ZoneInfo("America/New_York")
RECENT = 3                               # games left out for the trend
NIGHT = 19                               # 7 PM Eastern or later
LOWER_IS_BETTER = {"pass_def", "run_def", "sor"}


def load_nfl(season):
    t = pd.read_csv(f"{NFL}/stats_team/stats_team_week_{season}.csv", low_memory=False)
    g = pd.read_csv(f"{NFL}/schedules/games.csv", low_memory=False)
    g = g[(g.season == season) & (g.game_type == "REG") & g.home_score.notna()]
    # Team passing is net of sacks, the way the NFL ranks it
    t = t.assign(net=t.passing_yards - t.sack_yards_lost.abs()).copy()
    box = t.set_index(["game_id", "team"])
    rows = []
    for x in g.itertuples():
        for me, opp, pf, pa, site in ((x.home_team, x.away_team, x.home_score, x.away_score, 1),
                                      (x.away_team, x.home_team, x.away_score, x.home_score, -1)):
            if (x.game_id, me) not in box.index or (x.game_id, opp) not in box.index:
                continue
            a, b = box.loc[(x.game_id, me)], box.loc[(x.game_id, opp)]
            rows.append(dict(team=me, opp=opp, date=x.gameday, night=int(x.gametime[:2]) >= NIGHT,
                             site=0 if x.location == "Neutral" else site, pf=pf, pa=pa,
                             pass_off=a.net, run_off=a.rushing_yards, pass_def=b.net, run_def=b.rushing_yards,
                             cmp=a.completions, att=a.attempts, yds=a.passing_yards,
                             td=a.passing_tds, int_=a.passing_interceptions))
    return pd.DataFrame(rows), set(t.team)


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
                     site=0 if x.neutral_site else site, pf=pf, pa=pa)
            if (x.game_id, mid) in b.index and (x.game_id, oid) in b.index:
                a, o = b.loc[(x.game_id, mid)], b.loc[(x.game_id, oid)]
                c = str(a.completionAttempts).replace("/", "-").split("-")
                r.update(pass_off=a.netPassingYards, run_off=a.rushingYards,
                         pass_def=o.netPassingYards, run_def=o.rushingYards,
                         yds=a.netPassingYards, att=float(c[1]) if len(c) == 2 else np.nan)
            rows.append(r)
    d = pd.DataFrame(rows)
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
    from math import erf
    p = [(1 + erf((base - r[o] + s * hfa) / sd / 2 ** .5)) / 2 for o, s in zip(m.o, m.site)]
    won = (d.pf > d.pa) + .5 * (d.pf == d.pa)
    return (won - np.array(p)).groupby(d.team).sum()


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
    v = pd.Series({t: round(float(x[k]), 6 if k == "sor" else 2) for t, x in s.items()}).dropna()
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
                e["v"] = f"{now[t][k]:{'+' if k == 'point_diff' else ''}.1f}"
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
        print(name, len(pool), "teams, games through", d.date.max())
    with open("stats.json", "w") as f:
        json.dump(res, f, separators=(",", ":"))


if __name__ == "__main__":
    main()

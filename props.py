"""Player picks for the parlay machine: anytime touchdowns and yardage overs (NFL).

team_stats.py calls build() every morning and saves the result in stats.json.
Free nflverse data, no keys. These are our own chances, not sportsbook lines.

How it works: each player's recent games (newest count most), what the opponent
allows, and how many points Vegas expects his team to score.
Run `python props.py` to test it on past seasons.
"""
import numpy as np
import pandas as pd

NFL = "https://github.com/nflverse/nflverse-data/releases/download"
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}
SPAN = 5                         # recent-form half life, in games
MIN_GAMES = 4                    # games needed before a player is used
YARDS = {                        # stat: (column, positions, usage column, lines offered)
    "rec": ("receiving_yards", ("WR", "TE", "RB"), "targets", (25, 40, 50, 60, 70, 80, 100)),
    "rush": ("rushing_yards", ("RB", "QB"), "carries", (25, 40, 50, 60, 70, 80, 100)),
    "pass": ("passing_yards", ("QB",), "attempts", (175, 200, 225, 250, 275, 300)),
}
SAFE = .60                       # a yardage pick uses the highest line at least this likely
COLS = ["player_id", "player_display_name", "position", "season", "season_type", "week", "game_id", "team",
        "opponent_team", "attempts", "passing_yards", "carries", "rushing_yards", "rushing_tds",
        "targets", "receiving_yards", "receiving_tds", "special_teams_tds"]


def load(seasons):
    p = pd.concat([pd.read_csv(f"{NFL}/stats_player/stats_player_week_{y}.csv", usecols=COLS, low_memory=False)
                   for y in seasons], ignore_index=True)
    p = p[p.position.isin(["QB", "RB", "FB", "WR", "TE"])].copy()
    p["position"] = p.position.replace("FB", "RB")
    num = COLS[9:]
    p[num] = p[num].fillna(0)
    p["td"] = p.rushing_tds + p.receiving_tds + p.special_teams_tds
    p["scrim"] = p.rushing_yards + p.receiving_yards
    p["touch"] = p.carries + p.targets
    g = pd.read_csv(f"{NFL}/schedules/games.csv", low_memory=False)
    g = g[g.season.isin(seasons)].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(TEAM_FIX)
    return p, g


def implied(g):
    """Points Vegas expects from each side."""
    t, s = g.total_line, g.spread_line
    a = pd.DataFrame(dict(game_id=g.game_id, team=g.home_team, opp=g.away_team, pts=(t + s) / 2))
    b = pd.DataFrame(dict(game_id=g.game_id, team=g.away_team, opp=g.home_team, pts=(t - s) / 2))
    return pd.concat([a, b], ignore_index=True)


STATS = ["td", "scrim", "touch", "receiving_yards", "targets", "rushing_yards", "carries", "passing_yards", "attempts"]


def features(p, g, coming=()):
    """One row per player per game, using only what was known before kickoff."""
    order = g.assign(k=g.gameday + " " + g.gametime.fillna("13:00")).set_index("game_id").k
    im = implied(g).set_index(["game_id", "team"])
    p = p[p.game_id.isin(order.index)].copy()
    p["team"], p["opponent_team"] = p.team.replace(TEAM_FIX), p.opponent_team.replace(TEAM_FIX)
    if len(coming):                                  # blank rows for games not played yet
        p = pd.concat([p, coming], ignore_index=True)
    p["k"] = p.game_id.map(order)
    p = p.sort_values(["k", "player_id"]).reset_index(drop=True)
    by = p.groupby("player_id")
    p["n"] = by.cumcount()
    for c in STATS:
        p["f_" + c] = by[c].transform(lambda x: x.shift().ewm(halflife=SPAN, ignore_na=True).mean())
    # what each defense gives up to a position, compared with the league
    d = p.groupby(["opponent_team", "position", "game_id", "k"], as_index=False)[
        ["td", "receiving_yards", "rushing_yards", "passing_yards"]].sum(min_count=1).sort_values("k")
    for c in ("td", "receiving_yards", "rushing_yards", "passing_yards"):
        x = d.groupby(["opponent_team", "position"])[c].transform(
            lambda x: x.shift().ewm(halflife=8, ignore_na=True).mean())
        lg = d.groupby("position")[c].transform(lambda x: x.shift(32).ewm(halflife=200, ignore_na=True).mean())
        d["d_" + c] = (x / lg.clip(lower=.05)).clip(.4, 2.0).fillna(1.0)
    p = p.merge(d.drop(columns=["td", "receiving_yards", "rushing_yards", "passing_yards", "k"]),
                on=["opponent_team", "position", "game_id"], how="left")
    p["pts"] = im.pts.reindex(pd.MultiIndex.from_frame(p[["game_id", "team"]])).to_numpy()
    p["pts"] = p.pts.fillna(22.0)
    return p


def fit(X, y, ridge=1.0):
    """Plain logistic regression (Newton's method)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    b, R = np.zeros(Z.shape[1]), np.eye(Z.shape[1]) * ridge
    R[0, 0] = 0
    for _ in range(25):
        q = 1 / (1 + np.exp(-Z @ b))
        b = b + np.linalg.solve((Z * (q * (1 - q))[:, None]).T @ Z + R, Z.T @ (y - q) - R @ b)
    return mu, sd, b


def prob(m, X):
    mu, sd, b = m
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(X)), (X - mu) / sd] @ b)))


def td_x(d):
    return np.c_[np.log(d.f_td + .08), np.log(d.f_scrim.clip(lower=0) + 5), np.log(d.f_touch + 1),
                 np.log(d.d_td), np.log(d.pts.clip(lower=8)), d.position == "QB", d.position == "RB", d.position == "TE"].astype(float)


def yd_x(d, stat, line):
    c, _, use, _ = YARDS[stat]
    f = d["f_" + c].clip(lower=0) + 3
    return np.c_[np.log(f / line), np.full(len(d), np.log(line)), np.log(d["f_" + use] + 1),
                 np.log(d["d_" + c]), np.log(d.pts.clip(lower=8)), d.position == "TE", d.position == "RB"].astype(float)


def usable(d, stat=None):
    if stat is None:
        return d[(d.n >= MIN_GAMES) & (d.f_touch >= 3)]
    c, pos, use, lines = YARDS[stat]
    floor = {"rec": 3.5, "rush": 5, "pass": 18}[stat]
    return d[(d.n >= MIN_GAMES) & d.position.isin(pos) & (d["f_" + use] >= floor)]


def train(d):
    d = d[d.td.notna()]
    x = usable(d)
    ms = {"td": fit(td_x(x), (x.td > 0).to_numpy(float))}
    for s, (c, _, _, lines) in YARDS.items():
        x = usable(d, s)
        ms[s] = fit(np.vstack([yd_x(x, s, l) for l in lines]),
                    np.concatenate([(x[c] >= l).to_numpy(float) for l in lines]))
    return ms


def picks(ms, d):
    """Every touchdown and yardage pick for the rows given."""
    x = usable(d)
    keep = ["game_id", "team", "player_id", "player_display_name", "position"]
    out = [x[keep].assign(kind="td", line=1, p=prob(ms["td"], td_x(x)), hit=(x.td > 0).where(x.td.notna()))]
    for s, (c, _, _, lines) in YARDS.items():
        x = usable(d, s)
        if x.empty:
            continue
        P = np.column_stack([prob(ms[s], yd_x(x, s, l)) for l in lines])
        P = np.minimum.accumulate(P, axis=1)
        i = (P >= SAFE).sum(1) - 1                   # highest line that is still likely enough
        ok = i >= 0
        x, i, P = x[ok], i[ok], P[ok]
        ln = np.array(lines)[i]
        out.append(x[keep].assign(kind=s, line=ln, p=P[np.arange(len(i)), i], hit=(x[c] >= ln).where(x[c].notna())))
    return pd.concat(out, ignore_index=True)


def reasons(u, past):
    """The numbers behind each pick: {(player, kind): [[category, value, rank, out of, bar], ...]}

    Ranks are against this week's players at the same position (or this week's teams).
    The bar runs from -1 (works against the pick) to 1 (helps it).
    """
    u = u.copy()
    teams = u.drop_duplicates("team").set_index("team").pts
    trank, n = teams.rank(ascending=False, method="min"), len(teams)
    log = {k: v for k, v in past.sort_values(["season", "week"]).groupby("player_id")}
    bar = lambda rank, of: 0.0 if of < 2 else round(1 - 2 * (rank - 1) / (of - 1), 2)
    out = {}

    def add(x, kind, form, use, opp):
        pool = x.groupby("position")
        ra, rb = (pool[c].rank(ascending=False, method="min") for c in (form, use))
        of = pool[form].transform("size")
        # softest matchup = 1, among the defenses facing this position this week
        d = x.drop_duplicates(["opponent_team", "position"])
        soft = d.assign(rk=d.groupby("position")[opp].rank(ascending=False, method="min"),
                        of=d.groupby("position")[opp].transform("size")).set_index(["opponent_team", "position"])
        for i, y in x.iterrows():
            q, k = soft.loc[(y.opponent_team, y.position)], int(of[i])
            c = [["form", f"{y[form]:.2f}" if kind == "td" else f"{y[form]:.0f}", int(ra[i]), k, bar(ra[i], k)],
                 ["use", f"{y[use]:.1f}", int(rb[i]), k, bar(rb[i], k)],
                 ["opp", f"{(y[opp] - 1) * 100:+.0f}%", int(q.rk), int(q.of), bar(q.rk, q.of)],
                 ["pts", f"{y.pts:.1f}", int(trank[y.team]), n, bar(trank[y.team], n)]]
            out[(y.player_id, kind)] = c

    add(usable(u), "td", "f_td", "f_touch", "d_td")
    for s, (c, _, use, _) in YARDS.items():
        x = usable(u, s)
        if len(x):
            add(x, s, "f_" + c, "f_" + use, "d_" + c)

    def cats(x):
        g = log[x.player_id].tail(10)
        hit = int((g.td > 0).sum() if x.kind == "td" else (g[YARDS[x.kind][0]] >= x.line).sum())
        c = out[(x.player_id, x.kind)]
        return c[:1] + [["hit", f"{hit} of {len(g)}", 0, 0, round(2 * hit / len(g) - 1, 2)]] + c[1:]
    return cats


def build(season, now):
    """Picks for NFL games in the next 8 days: {game_id: [pick, ...]}"""
    p, g = load(range(season - 3, season + 1))
    day = pd.to_datetime(g.gameday)
    nxt = g[g.home_score.isna() & (day >= now.normalize()) & (day <= now.normalize() + pd.Timedelta(days=8))]
    # a team's next game only
    side = implied(nxt.sort_values(["gameday", "gametime"])).merge(nxt[["game_id", "week", "gameday"]], on="game_id")
    side = side.sort_values("gameday").drop_duplicates("team").set_index("team")

    r = pd.read_csv(f"{NFL}/rosters/roster_{season}.csv", low_memory=False)
    r = r[r.status == "ACT"].drop_duplicates("gsis_id", keep="last").set_index("gsis_id")
    hurt = set()
    try:
        i = pd.read_csv(f"{NFL}/injuries/injuries_{season}.csv", low_memory=False)
        i = i[i.week == i.team.replace(TEAM_FIX).map(side.week)]
        hurt = set(i[i.report_status.isin(["Out", "Doubtful", "Questionable"])
                     | i.practice_status.astype(str).str.startswith("Did Not")].gsis_id)
    except Exception as e:
        print("injury report unavailable:", repr(e)[:120])

    last = p[p.season == season].sort_values("week").drop_duplicates("player_id", keep="last")
    done = g[(g.season == season) & g.home_score.notna()]
    # only the quarterback who threw the most in his team's latest game
    q = last[last.position == "QB"].sort_values(["week", "attempts"])
    starters = set(q.drop_duplicates("team", keep="last").player_id)
    rows = []
    for x in last.itertuples():
        if x.position == "QB" and x.player_id not in starters:
            continue
        if x.player_id not in r.index or x.player_id in hurt:
            continue
        t = TEAM_FIX.get(r.team[x.player_id], r.team[x.player_id])
        if t not in side.index:
            continue
        wk = done[(done.home_team == t) | (done.away_team == t)].week.nlargest(2)
        if len(wk) and x.week < wk.min():            # missed his team's last two games
            continue
        s = side.loc[t]
        rows.append(dict(player_id=x.player_id, player_display_name=x.player_display_name, position=x.position,
                         season=season, week=s.week, game_id=s.game_id, team=t, opponent_team=s.opp))
    if not rows:
        return {}
    d = features(p, g, pd.DataFrame(rows))
    u = d[d.game_id.isin(side.game_id) & d.td.isna()]
    out = picks(train(d), u)
    cats = reasons(u, p)
    # only real options: likely scorers and each team's main yardage players
    out = out[(out.kind != "td") | (out.p >= .25)]
    res = {}
    for x in out.sort_values("p", ascending=False).itertuples():
        res.setdefault(x.game_id, []).append(dict(n=x.player_display_name, t=x.team, k=x.kind,
                                                  l=int(x.line), p=round(float(x.p), 3), c=cats(x)))
    return res


def of_the_week(games, picks, old=None):
    """One parlay from three games: a winner, a touchdown scorer and a yardage over.

    Locked for the NFL week. Only redone if a player on it gets hurt before anything kicks off.
    """
    now = pd.Timestamp.now(tz="UTC")
    pk = {p["game_id"]: p for p in picks if p["league"] == "nfl" and pd.Timestamp(p["kickoff_utc"]) > now}
    weeks = [int(i.split("_")[1]) for i in games]
    if not weeks:
        return old
    week = min(weeks)
    if old and old.get("week") == week:
        started = any(pd.Timestamp(x["at"]) <= now for x in old["legs"])
        fit_ = all(x["k"] == "win" or any(y["n"] == x["n"] and y["k"] == x["k"] for y in games.get(x["g"], []))
                   for x in old["legs"])
        if started or fit_:
            for x in old["legs"]:                    # keep the picks, refresh the numbers behind them
                for y in games.get(x["g"], []):
                    if (y["n"], y["k"], y["l"]) == (x.get("n"), x["k"], x["l"]):
                        x["c"] = y["c"]
            return old
    pool = {i: v for i, v in games.items() if i in pk and int(i.split("_")[1]) == week}
    legs, used = [], set()

    def add(options):
        for x in sorted(options, key=lambda x: -x["p"]):
            if x["g"] not in used:
                used.add(x["g"])
                p = pk[x["g"]]
                legs.append(dict(x, m=f"{p['away_short']} @ {p['home_short']}", at=p["kickoff_utc"]))
                return
    add([dict(x, g=i) for i, v in pool.items() for x in v if x["k"] == "td"])
    add([dict(g=i, k="win", t=pk[i]["winner_pick"], n=pk[i]["winner_pick"], l=0,
              p=max(pk[i]["home_win_prob"], 1 - pk[i]["home_win_prob"]))
         for i in pool if not pk[i]["is_underdog_pick"]])
    add([dict(x, g=i) for i, v in pool.items() for x in v if x["k"] in ("rec", "rush") and x["l"] >= 50])
    if len(legs) < 3:
        return None
    return dict(week=week, legs=[legs[1], legs[0], legs[2]])


def backtest(train_to=2024, tests=(2025, 2026)):
    p, g = load(range(2020, max(tests) + 1))
    d = features(p, g)
    ms = train(d[(d.season >= 2021) & (d.season <= train_to)])
    o = picks(ms, d[d.season.isin(tests)])
    o["hit"] = o.hit.astype(float)
    o = o[(o.kind != "td") | (o.p >= .25)]
    o["said"] = pd.cut(o.p, [0, .3, .4, .5, .6, .7, .8, 1])
    print(o.groupby(["kind", "said"], observed=True).agg(picks=("hit", "size"), said_pct=("p", "mean"), hit_pct=("hit", "mean")).round(3))
    return o, g


if __name__ == "__main__":
    backtest()

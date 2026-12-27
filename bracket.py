"""NFL playoff bracket for the app, saved inside picks.json by update.py.

Seeds come from the league's own tiebreakers (division, then wild card), so before the
season ends this is the bracket "if the season ended today". Chances are the main model's.
Test the seeding against past seasons:  python bracket.py
"""
import numpy as np
import pandas as pd

DIVISIONS = {
    "AFC": [["BUF", "MIA", "NE", "NYJ"], ["BAL", "CIN", "CLE", "PIT"], ["HOU", "IND", "JAX", "TEN"], ["DEN", "KC", "LAC", "LV"]],
    "NFC": [["DAL", "NYG", "PHI", "WAS"], ["CHI", "DET", "GB", "MIN"], ["ATL", "CAR", "NO", "TB"], ["ARI", "LA", "SEA", "SF"]],
}
DIV = {t: (c, i) for c, d in DIVISIONS.items() for i, x in enumerate(d) for t in x}
ROUNDS = ("WC", "DIV", "CON", "SB")


class Standings:
    def __init__(self, g):
        """g: finished regular season games."""
        self.log = {t: [] for t in DIV}                  # (opponent, win value, points for, against)
        for r in g.itertuples(index=False):
            w = 1.0 if r.home_score > r.away_score else 0.0 if r.home_score < r.away_score else 0.5
            self.log[r.home_team].append((r.away_team, w, r.home_score, r.away_score))
            self.log[r.away_team].append((r.home_team, 1 - w, r.away_score, r.home_score))
        self.pct = {t: self.rate(t) for t in DIV}
        pf = pd.Series({t: sum(x[2] for x in v) for t, v in self.log.items()})
        pa = pd.Series({t: sum(x[3] for x in v) for t, v in self.log.items()})
        self.points = {}
        for conf in DIVISIONS:                           # combined scoring rank, conference then league
            mine = [t for t in DIV if DIV[t][0] == conf]
            r = pf[mine].rank(ascending=False) + pa[mine].rank()
            self.points.update({t: -r[t] for t in mine})
        r = pf.rank(ascending=False) + pa.rank()
        self.points_all, self.net = {t: -r[t] for t in DIV}, (pf - pa).to_dict()

    def rate(self, t, keep=lambda o: True):
        w = [x[1] for x in self.log[t] if keep(x[0])]
        return round(sum(w) / len(w), 9) if w else 0.0

    def steps(self, tied, division):
        """Tiebreakers in league order; each gives a score per team, or None if it does not apply."""
        inside = lambda t: self.rate(t, lambda o: o in tied)
        met = {t: {x[0] for x in self.log[t]} for t in tied}
        common = set.intersection(*met.values())
        shared = lambda t: self.rate(t, lambda o: o in common)
        enough = all(sum(x[0] in common for x in self.log[t]) >= 4 for t in tied)
        conf = lambda t: self.rate(t, lambda o: DIV[o][0] == DIV[t][0])
        beaten = lambda t: round(sum(x[1] * self.pct[x[0]] for x in self.log[t]) / max(sum(x[1] for x in self.log[t]), 1), 9)
        faced = lambda t: round(float(np.mean([self.pct[x[0]] for x in self.log[t]] or [0])), 9)
        if division:
            yield {t: inside(t) for t in tied}
            yield {t: self.rate(t, lambda o: DIV[o] == DIV[t]) for t in tied}
            yield {t: shared(t) for t in tied}
            yield {t: conf(t) for t in tied}
        else:
            if len(tied) == 2:
                yield {t: inside(t) for t in tied} if tied[1] in met[tied[0]] else None
            else:                                        # only a sweep counts with three or more
                swept = {t: set(tied) - {t} <= met[t] and inside(t) for t in tied}
                yield {t: 1 if swept[t] is not False and swept[t] == 1 else
                       -1 if swept[t] is not False and swept[t] == 0 else 0 for t in tied}
            yield {t: conf(t) for t in tied}
            yield {t: shared(t) for t in tied} if enough else None
        yield {t: beaten(t) for t in tied}
        yield {t: faced(t) for t in tied}
        yield {t: self.points[t] for t in tied}
        yield {t: self.points_all[t] for t in tied}
        yield {t: self.net[t] for t in tied}

    def best(self, teams, division):
        top = max(self.pct[t] for t in teams)
        tied = sorted(t for t in teams if self.pct[t] == top)
        if not division:                                 # one club per division goes on
            groups = {}
            for t in tied:
                groups.setdefault(DIV[t], []).append(t)
            if len(groups) == 1:
                return self.best(tied, True)
            tied = sorted(self.best(x, True) for x in groups.values())
        while len(tied) > 1:
            for s in self.steps(tied, division):
                if s is None:
                    continue
                keep = [t for t in tied if s[t] == max(s.values())]
                if len(keep) < len(tied):
                    tied = keep                          # fewer clubs left: start the list again
                    break
            else:
                break
        return tied[0]

    def seeds(self, conf):
        firsts = [self.best(d, True) for d in DIVISIONS[conf]]
        rest = [t for d in DIVISIONS[conf] for t in d if t not in firsts]
        out = []
        for pool, n in ((firsts, 4), (rest, 3)):
            pool = list(pool)
            for _ in range(n):
                out.append(self.best(pool, False))
                pool.remove(out[-1])
        return out

    def record(self, t):
        w = [x[1] for x in self.log[t]]
        a, b, c = w.count(1.0), w.count(0.0), w.count(0.5)
        return f"{a}-{b}" + (f"-{c}" if c else "")


def pairings(alive):
    """Who plays whom, higher seed at home. alive: seeds still in, best first."""
    if len(alive) == 7:
        return [(2, 7), (3, 6), (4, 5)]
    return [(alive[i], alive[-1 - i]) for i in range(len(alive) // 2)]


def chances(m, seeds, season):
    """Home win chance and margin for every playoff game that could happen."""
    L = m.DATA[m.DATA["league"] == "nfl"]
    snap, scale = m.team_snapshot(L[L["season"] == season], L[L["season"] >= season - 1])
    weights, prefix = m.VARIANTS[m.MAIN["nfl"]]
    p = m.LIVE_PARAMS["nfl"]

    def qb(t):
        """Points for who is starting now. Week 18 is skipped when we can: clubs rest people."""
        if not m.STARTERS or "qb_value" not in p:
            return 0.0
        ids = [x[2] for x in m.STARTERS.games.get(t, []) if x[1] == season]
        ids = [i for i in ids if "_18_" not in i] or ids
        if not ids:
            return 0.0
        dv, new, _, _ = m.STARTERS.team(t, ids[-1])
        return float(p["qb_value"] * dv - p["qb_new"] * new)
    pts = {t: qb(t) for s in seeds.values() for t in s}

    def game(home, away, neutral):
        f = m.matchup(snap, scale, home, away, "nfl", neutral, False)
        mg = f["edge"] + p["scale"] * sum(weights[c] * f[prefix + c] for c in m.CATS) + pts[home] - pts[away]
        return [round(float(m.norm_cdf(mg / p["sigma"])), 3), round(float(mg), 1)]

    out = {}
    for s in seeds.values():
        for i, h in enumerate(s):
            for a in s[i + 1:]:
                out[f"{h}_{a}"] = game(h, a, False)
    for h in seeds["AFC"]:
        for a in seeds["NFC"]:
            out[f"{h}_{a}"] = game(h, a, True)
    return out


def title_odds(seeds, odds, results, runs=20000):
    """How often each club wins it all when every open game is played by the model's chances."""
    r, won = np.random.default_rng(7), {t: 0 for s in seeds.values() for t in s}
    for _ in range(runs):
        champs = []
        for conf in ("AFC", "NFC"):
            s, alive = seeds[conf], list(range(1, 8))
            while len(alive) > 1:
                out = set()
                for h, a in pairings(alive):
                    H, A = s[h - 1], s[a - 1]
                    w = results.get(f"{H}_{A}") or (H if r.random() < odds[f"{H}_{A}"][0] else A)
                    out.add(a if w == H else h)
                alive = [x for x in alive if x not in out]
            champs.append(s[alive[0] - 1])
        k = "_".join(champs)
        won[results.get(k) or (champs[0] if r.random() < odds[k][0] else champs[1])] += 1
    return {t: round(n / runs, 3) for t, n in won.items()}


def build(m, g, season):
    """g: nflverse games.csv"""
    g = g[g["season"] == season].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(m.TEAM_FIX)
    reg, post = g[g["game_type"] == "REG"], g[g["game_type"].isin(ROUNDS)]
    st = Standings(reg[reg["home_score"].notna()])
    seeds = {c: st.seeds(c) for c in DIVISIONS}
    results, ids = {}, {}
    for r in post.itertuples(index=False):
        h, a = r.home_team, r.away_team
        if r.game_type == "SB" and DIV[h][0] == "NFC":   # the app always lists the AFC club first
            h, a = a, h
        ids[f"{h}_{a}"] = r.game_id
        if pd.notna(r.home_score) and r.home_score != r.away_score:
            results[f"{h}_{a}"] = r.home_team if r.home_score > r.away_score else r.away_team
    odds = chances(m, seeds, season)
    sb = post.loc[post["game_type"] == "SB", "gameday"]
    return dict(season=season, final=bool(len(post)) or bool(reg["home_score"].notna().all()),
                ends=str(sb.iloc[0]) if len(sb) else None,
                seeds={c: [dict(t=t, r=st.record(t)) for t in s] for c, s in seeds.items()},
                odds=odds, results=results, ids=ids, title=title_odds(seeds, odds, results))


if __name__ == "__main__":
    g = pd.read_csv("https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv", low_memory=False)
    for y in range(2020, int(g["season"].max()) + 1):
        x = g[g["season"] == y].replace({"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"})
        s = Standings(x[(x["game_type"] == "REG") & x["home_score"].notna()])
        mine = {(s_[h - 1], s_[a - 1]) for s_ in (s.seeds("AFC"), s.seeds("NFC")) for h, a in pairings(list(range(1, 8)))}
        wc = x[x["game_type"] == "WC"]
        real = set(zip(wc["home_team"], wc["away_team"]))
        print(y, "matches" if mine == real else f"differs {mine ^ real}" if real else "not played yet", s.seeds("AFC"), s.seeds("NFC"))

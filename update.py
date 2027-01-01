"""Daily run: refresh data, retrain, write picks.json for the app.

Files it writes
  data/*.csv         one file per league per season (saved between runs)
  picks.json         picks for games in the next 8 days, and the playoff bracket (the app reads this)
  pick_history.csv   every pick, locked at kickoff, then graded
"""
import json, math, os

os.environ.setdefault("FOOTBALL_DATA_DIR", "data")
os.environ.setdefault("REFRESH_LATEST", "1")
import datetime
_u = datetime.datetime.now(datetime.timezone.utc)
if not (_u.weekday() in (1, 5) or (_u.weekday() == 6 and _u.hour >= 20) or (_u.weekday() == 0 and _u.hour < 6)):
    # the free college key allows 1,000 calls a month, so college results refresh on
    # Sunday evening (to bet the new openers), Tuesday and Saturday
    os.environ.setdefault("SKIP_REFRESH", "college")

import numpy as np
import pandas as pd
import bracket
import football_model as m

DAYS_AHEAD = 8
HISTORY = "pick_history.csv"
NOW = pd.Timestamp.now(tz="America/New_York").tz_localize(None)


def upcoming_nfl():
    g = pd.read_csv(f"{m.NFLVERSE}/schedules/games.csv")
    g = g[g["home_score"].isna()].copy()
    out = []
    for r in g.itertuples(index=False):
        kick = str(r.gametime) if pd.notna(r.gametime) else "13:00"
        out.append(dict(league="nfl", game_id=r.game_id, week=int(r.week),
                        start=pd.Timestamp(f"{r.gameday} {kick}"),
                        home=m.TEAM_FIX.get(r.home_team, r.home_team),
                        away=m.TEAM_FIX.get(r.away_team, r.away_team),
                        neutral=str(r.location).lower() == "neutral",
                        line=m.num(r.spread_line), total_line=m.num(r.total_line)))
    return out


def upcoming_college_cfbd():
    lines, totals = {}, {}
    for stype in ["regular", "postseason"]:
        for g in m.cfbd("/lines", {"year": m.CUR_SEASON, "seasonType": stype}) or []:
            books = sorted(g.get("lines") or [],
                           key=lambda b: str(b.get("provider")).lower() != "consensus")
            vals = [m.num(b.get("spread")) for b in books]
            vals = [v for v in vals if v == v]
            tots = [v for v in (m.num(b.get("overUnder")) for b in books) if v == v]
            if tots:
                totals[str(g["id"])] = tots[0]
            if vals:
                lines[str(g["id"])] = -vals[0]
    return [dict(league="college", game_id="cfb_" + g["id"], week=g["week"],
                 start=g["et"].tz_localize(None), home=g["home"], away=g["away"],
                 neutral=bool(g["neutral"]), line=lines.get(g["id"], float("nan")),
                 total_line=totals.get(g["id"], float("nan")))
            for g in m.cfbd_games(m.CUR_SEASON) if not g["completed"]]


def upcoming_college():
    if m.CFBD_API_KEY:
        try:
            return upcoming_college_cfbd()
        except Exception as e:
            print("College schedule unavailable:", str(e)[:120])
            return []
    out = []
    for d in range(DAYS_AHEAD + 1):
        day = (NOW + pd.Timedelta(days=d)).strftime("%Y%m%d")
        data = m.espn("scoreboard", {"dates": day, "groups": 80, "limit": 1000})
        if data is None:
            print("College schedule unavailable for", day)
            break
        for ev in data.get("events", []):
            if ev.get("status", {}).get("type", {}).get("state") != "pre":
                continue
            comp = (ev.get("competitions") or [{}])[0]
            side = {c.get("homeAway"): c["team"].get("displayName")
                    for c in comp.get("competitors", [])}
            if "home" not in side or "away" not in side:
                continue
            start = pd.to_datetime(ev["date"], utc=True).tz_convert("America/New_York").tz_localize(None)
            line, _ = m.college_odds(m.espn("summary", {"event": ev["id"]}) or {})
            out.append(dict(league="college", game_id="cfb_" + str(ev["id"]),
                            week=ev.get("week", {}).get("number"), start=start,
                            home=side["home"], away=side["away"],
                            neutral=bool(comp.get("neutralSite")), line=line))
    return out


def saved_lines():
    """Everything lines.py saved, by game."""
    try:
        with open("lines.json") as f:
            return json.load(f)["games"]
    except (OSError, ValueError, KeyError):
        return {}


def opening_lines():
    """DraftKings opening lines, saved by lines.py."""
    return {k: v["open"] for k, v in saved_lines().items() if v.get("open") is not None}


def closing_line_value(h, before):
    """Did the line move toward the pick we had when it opened?

    open_pick   our side when the opener came out, then frozen (only if we had a pick
                within a day of the opener: later picks would already know the move)
    close_line  the last DraftKings line before kickoff
    beat_close  1 the line moved our way, 0 it moved against us, blank if it never moved
    """
    for c in ("open_pick", "close_line", "beat_close"):
        if c not in h:
            h[c] = np.nan
        h[c] = h[c].astype(object)
    lines = saved_lines()
    for i, r in h.iterrows():
        g = lines.get(f"nfl_{r['away']}_{r['home']}" if r["league"] == "nfl" else r["game_id"], {})
        kicked = pd.Timestamp(r["kickoff_et"]) <= NOW
        if isinstance(before.get(r["game_id"]), str):
            h.at[i, "open_pick"] = before[r["game_id"]]
        elif not kicked and g.get("open_set") and isinstance(r["spread_pick"], str) and pd.notna(r["open_line"]) \
                and (NOW.normalize() - pd.Timestamp(g["open_set"])).days <= 1:
            h.at[i, "open_pick"] = r["spread_pick"]
        if kicked and pd.isna(h.at[i, "close_line"]) and g.get("dk") is not None:
            h.at[i, "close_line"] = g["dk"]
        pick, close, opened = h.at[i, "open_pick"], h.at[i, "close_line"], r["open_line"]
        if isinstance(pick, str) and pd.notna(close) and pd.notna(opened) and float(close) != float(opened):
            h.at[i, "beat_close"] = float((float(close) > float(opened)) == (pick == r["home"]))
    return h


def make_pick(g, opens={}):
    has_line = g["line"] == g["line"]
    opened = opens.get(f"nfl_{g['away']}_{g['home']}" if g["league"] == "nfl" else g["game_id"])
    p = m.predict_matchup(g["home"], g["away"], g["league"], neutral=g["neutral"],
                          primetime=g["start"].hour >= 19,
                          line=g["line"] if has_line else None,
                          date=g["start"].normalize(), week=g["week"])
    if p is None:
        return None
    home_wins = p["margin"] >= 0
    miss = p["vegas_miss"]
    # The spread pick is our projected margin against the OPENING line (or the
    # current line when we have no opener), the same rule the app uses.
    ref = opened if opened is not None else g["line"] if has_line else None
    gap = round(p["margin"], 1) - ref if ref is not None else None
    if gap is not None and abs(gap) < .05:
        gap = None
    hp, ap = round(p["home_pts"]), round(p["away_pts"])
    if home_wins and hp <= ap:            # rounding must not show a tie
        hp = ap + 1
    elif not home_wins and ap <= hp:
        ap = hp + 1
    return {
        "league": g["league"], "game_id": g["game_id"], "week": g["week"],
        "kickoff_et": g["start"].strftime("%Y-%m-%d %H:%M"),
        "kickoff_utc": g["start"].tz_localize("America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%MZ"),
        "home": g["home"], "away": g["away"],
        "home_short": m.CFBD_SHORT.get(g["home"]) or g["home"],
        "away_short": m.CFBD_SHORT.get(g["away"]) or g["away"],
        "home_favored_by": g["line"] if has_line else None, "open_line": opened,
        "home_pts": hp, "away_pts": ap,
        "model_margin": round(p["margin"], 1), "model_total": round(p["total"], 1),
        "vegas_total": g.get("total_line"),
        "cats": p["cats"],
        # app note: which starting QB is out, and the points we take off that team
        "home_qb_out": p["home_qb_out"], "away_qb_out": p["away_qb_out"], "qb_out_pts": p["qb_out_pts"],
        "starters": p["starters"],     # NFL: who starts, and the points that adds or takes off
        "home_win_prob": round(p["home_win_prob"], 3),
        "winner_pick": g["home"] if home_wins else g["away"],
        "is_underdog_pick": bool(has_line and p["margin"] * g["line"] < 0),
        "spread_pick": None if gap is None else (g["home"] if gap > 0 else g["away"]),
        "spread_edge_pts": None if gap is None else round(abs(gap), 1),
        "vegas_miss": None if miss is None else round(miss, 2),   # second model, kept for comparison only
    }


def same_rule(h):
    """Every saved pick, old or new, uses the same rule: projected margin against the opening line
    (the last line we saved when there is no opener)."""
    line, m = (pd.to_numeric(h[c], errors="coerce") for c in ("home_favored_by", "model_margin"))
    if "vegas_miss" not in h:
        h["vegas_miss"] = np.nan
    # rows from before Dec 23, 2026 hold the second model's pick: move it to its own column
    old = h["vegas_miss"].isna() & h["spread_pick"].notna()
    edge = pd.to_numeric(h["spread_edge_pts"], errors="coerce")
    h.loc[old, "vegas_miss"] = edge.where(h["spread_pick"] == h["home"], -edge)[old]
    if "open_line" not in h:
        h["open_line"] = np.nan
    line = pd.to_numeric(h["open_line"], errors="coerce").fillna(line)
    gap = (m - line).round(1)
    side = h["home"].where(gap > 0, h["away"]).astype(object)
    h["spread_pick"] = side.where(gap.abs() >= .05, None)
    h["spread_edge_pts"] = gap.abs()
    return h


def espn_finals(h):
    """Home margin of college games that have kicked off but have no result yet, from ESPN's scoreboard.

    College stats only refresh on some days (see SKIP_REFRESH at the top); this way picks still get graded
    every morning. It makes no CollegeFootballData calls and only feeds the record, not the model.
    """
    kick = pd.to_datetime(h["kickoff_et"])
    todo = h[(h["league"] == "college") & h["final_margin"].isna() & (kick <= NOW)]
    out = {}
    for day in sorted({k.strftime("%Y%m%d") for k in kick[todo.index]}):
        for ev in (m.espn("scoreboard", {"dates": day, "groups": 80, "limit": 300}) or {}).get("events", []):
            try:
                row = todo[todo["game_id"] == "cfb_" + str(ev["id"])]
                if row.empty or not ev["status"]["type"].get("completed"):
                    continue
                side = {c["homeAway"]: c for c in ev["competitions"][0]["competitors"]}
                margin = float(side["home"]["score"]) - float(side["away"]["score"])
                if side["home"]["team"].get("displayName") == row.iloc[0]["away"]:   # listed the other way round
                    margin = -margin
                out["cfb_" + str(ev["id"])] = margin
            except (KeyError, TypeError, ValueError, IndexError) as e:
                print("skipped result", ev.get("id"), repr(e)[:100])
    print(f"ESPN results: {len(out)} of {len(todo)} college games that had none")
    return out


def warn_if_behind(h):
    """A yellow warning on the GitHub run when a game is still ungraded 24 hours after kickoff."""
    late = h[h["final_margin"].isna() & (pd.to_datetime(h["kickoff_et"]) < NOW - pd.Timedelta(hours=24))]
    if len(late):
        names = ", ".join(f"{r.away} at {r.home}" for r in late.head(5).itertuples())
        print(f"::warning title=Results are behind::{len(late)} finished games have no result yet: {names}")


def update_history(picks, data):
    """Picks can change until kickoff, then they are locked and graded."""
    cols = list(picks[0]) if picks else []
    old = pd.read_csv(HISTORY) if os.path.exists(HISTORY) else pd.DataFrame()
    before = dict(zip(old["game_id"], old["open_pick"])) if "open_pick" in old else {}
    if len(old) and picks:
        old = old[~old["game_id"].isin([p["game_id"] for p in picks])]
    new = pd.DataFrame(picks, columns=[c for c in cols if c not in ("cats", "home_qb_out", "away_qb_out", "qb_out_pts", "starters")])
    h = pd.concat([x for x in (old, new) if len(x)], ignore_index=True) if len(old) or len(new) else new
    if h.empty:
        return h
    h = closing_line_value(same_rule(h), before)
    margin = (data[data["home_away"] == "home"].drop_duplicates("game_id")
              .set_index("game_id")["margin"])
    saved = pd.to_numeric(h["final_margin"], errors="coerce") if "final_margin" in h else np.nan
    h["final_margin"] = h["game_id"].map(margin).fillna(saved)
    h["final_margin"] = h["final_margin"].fillna(h["game_id"].map(espn_finals(h)))
    warn_if_behind(h)
    f, line = h["final_margin"], pd.to_numeric(h["open_line"], errors="coerce").fillna(
        pd.to_numeric(h["home_favored_by"], errors="coerce"))
    won = (h["winner_pick"] == h["home"]) == (f > 0)
    h["winner_right"] = won.astype(float).where(f.notna() & (f != 0))
    cover = (h["spread_pick"] == h["home"]) == (f > line)
    h["spread_right"] = cover.astype(float).where(
        f.notna() & line.notna() & (f != line) & h["spread_pick"].notna())
    h = h.sort_values(["kickoff_et", "game_id"])
    h.to_csv(HISTORY, index=False)
    return h


def live_record(h):
    out = {}
    if h.empty:
        return out
    for lg, x in h.groupby("league"):
        dogs = x[x["is_underdog_pick"].astype(str) == "True"]
        out[lg] = {}
        for name, s in [("winners", x["winner_right"]), ("spread", x["spread_right"]),
                        ("underdogs", dogs["winner_right"]), ("beat_close", x["beat_close"])]:
            s = pd.to_numeric(s, errors="coerce").dropna()
            out[lg][name] = {"right": int(s.sum()), "games": len(s)}
    return out


def clean(x):
    """JSON has no NaN."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def playoff_bracket():
    """Seeds, chances and results for the playoff bracket. Keeps the last good one if today's fails."""
    try:
        g = pd.read_csv(f"{m.NFLVERSE}/schedules/games.csv", low_memory=False)
        return bracket.build(m, g, m.CUR_SEASON)
    except Exception as e:
        print("Bracket unavailable:", repr(e)[:150])
        try:
            with open("picks.json") as f:
                return json.load(f).get("bracket")
        except (OSError, ValueError):
            return None


def main():
    data = m.get_data()
    raw = m.walk_forward(data)
    results = m.run_backtest(raw)
    m.DATA = data
    m.LIVE_PARAMS, m.LIVE_VM = m.fit_live(raw)

    games = upcoming_nfl() + (upcoming_college() if "college" in m.LIVE_PARAMS else [])
    end = NOW + pd.Timedelta(days=DAYS_AHEAD)
    games = [g for g in games if NOW < g["start"] <= end and g["league"] in m.LIVE_PARAMS]
    picks, opens = [], opening_lines()
    for g in sorted(games, key=lambda g: g["start"]):
        try:
            p = make_pick(g, opens)
            if p:
                picks.append(p)
        except Exception as e:
            print("skipped", g["game_id"], repr(e)[:150])
    if games and not picks:
        print("WARNING: games found but no picks made (normal in weeks 1-2)")

    hist = update_history(picks, data)
    out = {"updated_et": NOW.strftime("%Y-%m-%d %H:%M"), "picks": picks, "bracket": playoff_bracket(),
           "live_record": live_record(hist),
           "backtest": m.grade_all(results).to_dict("records"),
           "backtest_underdogs": m.underdog_table(results).to_dict("records")}
    with open("picks.json", "w") as f:
        json.dump(clean(out), f, indent=1, allow_nan=False)
    print(f"\nWrote picks.json: {len(picks)} picks from {len(games)} upcoming games")


if __name__ == "__main__":
    main()

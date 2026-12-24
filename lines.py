"""Every half hour: opening and live betting lines, saved to lines.json for the app.

  open   The week's opening line: DraftKings (from ESPN), then frozen. NFL: Tuesday morning,
         after the last games finish. College: from Sunday noon, when next week's lines come out. Our spread picks are measured against this. (DraftKings'
         own openers can be months old, so they are not used.)
  live   NFL: Kalshi's spread markets, the point where they sit at 50/50.
         College, or when Kalshi is too thin: DraftKings right now.
  dk     DraftKings right now. The last one before kickoff is the closing line.
  total  DraftKings over/under right now.

Lines are points the HOME team is favored by (home -3.5 -> 3.5), like the rest of the project.
"""
import json, os, re, time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/{}/scoreboard"
KALSHI = ["https://external-api.kalshi.com/trade-api/v2", "https://api.elections.kalshi.com/trade-api/v2"]
FILE = "lines.json"
DAYS_AHEAD = 8
FIX = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
ET = ZoneInfo("America/New_York")


def get(url, params):
    for i in range(3):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            err = e
            time.sleep(2 * (i + 1))
    print("no answer:", url, repr(err)[:140])
    return None


def points(x):
    """ESPN's home line, like '+7' or 'EVEN' -> home favored by -7 or 0"""
    if x is None:
        return None
    if str(x).strip().upper() in ("EVEN", "PK", "PICK"):
        return 0.0
    try:
        return -float(x) + 0.0
    except ValueError:
        return None


def week_start(kickoff_utc):
    """Tuesday 5 AM Eastern of the football week (Tuesday to Monday) this game is in."""
    k = datetime.fromisoformat(kickoff_utc.replace("Z", "+00:00")).astimezone(ET)
    t = (k - timedelta(days=(k.weekday() - 1) % 7)).replace(hour=5, minute=0, second=0, microsecond=0)
    return t if t <= k else t - timedelta(days=7)


def opener_time(key, kickoff_utc):
    """When this game's opener may be set. College lines come out the Sunday before."""
    t = week_start(kickoff_utc)
    return t if key.startswith("nfl_") else (t - timedelta(days=2)).replace(hour=12)


def set_openers(games, old, now):
    """Keep an opener once it is set; otherwise the first DraftKings line from opener_time on is it."""
    for key, g in games.items():
        was = old.get(key, {})
        if was.get("open_set"):
            g["open"], g["open_set"] = was["open"], was["open_set"]
        elif g["live"] is not None and now >= opener_time(key, g["kickoff_utc"]):
            g["open"], g["open_set"] = g["live"], now.astimezone(ET).strftime("%Y-%m-%d")


def espn_games(now):
    out = {}
    for lg, path, extra in [("nfl", "nfl", {}), ("college", "college-football", {"groups": 80})]:
        for d in range(DAYS_AHEAD + 1):
            day = (now.astimezone(ET) + timedelta(days=d)).strftime("%Y%m%d")
            for ev in (get(ESPN.format(path), {"dates": day, "limit": 300, **extra}) or {}).get("events", []):
                try:
                    if ev["status"]["type"]["state"] != "pre":
                        continue
                    comp = ev["competitions"][0]
                    side = {c["homeAway"]: c["team"]["abbreviation"] for c in comp["competitors"]}
                    h, a = (FIX.get(side[s], side[s]) for s in ("home", "away"))
                    odds = next((o for o in comp.get("odds") or [] if o), None) or {}
                    ps = (odds.get("pointSpread") or {}).get("home") or {}
                    live = points((ps.get("close") or {}).get("line"))
                    if live is None:
                        live = points(odds.get("spread"))
                    out[f"nfl_{a}_{h}" if lg == "nfl" else "cfb_" + str(ev["id"])] = {
                        "kickoff_utc": ev["date"], "open": None, "open_set": None,
                        "live": live, "dk": live, "total": odds.get("overUnder"),
                        "src": "DraftKings" if live is not None else None}
                except Exception as e:
                    print("skipped", ev.get("id"), repr(e)[:100])
    return out


def implied_line(ladder):
    """[(points, chance home wins by more than that)] -> the 50/50 point, to the half point"""
    x = sorted(ladder)
    for (s0, p0), (s1, p1) in zip(x, x[1:]):
        if p0 >= .5 > p1 and s1 - s0 <= 4:
            return round((s0 + (p0 - .5) / (p0 - p1) * (s1 - s0)) * 2) / 2 + 0.0
    return None


def kalshi_lines(games):
    markets = []
    for base in KALSHI:
        cursor = None
        for _ in range(20):
            r = get(base + "/markets", {"series_ticker": "KXNFLSPREAD", "status": "open", "limit": 1000,
                                        **({"cursor": cursor} if cursor else {})})
            if not r:
                break
            markets += r.get("markets") or []
            cursor = r.get("cursor")
            if not cursor:
                break
        if markets:
            break
    print("Kalshi markets:", len(markets))
    want = {}
    for key, g in games.items():
        if key.startswith("nfl_"):
            _, a, h = key.split("_")
            day = datetime.fromisoformat(g["kickoff_utc"].replace("Z", "+00:00")).astimezone(ET).strftime("%y%b%d").upper()
            want[(day, frozenset((a, h)))] = (key, h)
    ladders = {}
    for m in markets:
        try:
            _, event, pick = m["ticker"].split("-")
            day, teams = re.fullmatch(r"(\d{2}[A-Z]{3}\d{2})\d*([A-Z]+)", event).groups()
            team = re.match(r"[A-Z]+", pick)[0]
            other = teams[len(team):] if teams.startswith(team) else teams[:-len(team)]
            team, other = FIX.get(team, team), FIX.get(other, other)
            hit = want.get((day, frozenset((team, other))))
            bid, ask, s = float(m["yes_bid_dollars"]), float(m["yes_ask_dollars"]), float(m["floor_strike"])
            if not hit or not 0 < ask <= 1 or ask - bid > .10:      # nobody is really trading it
                continue
            key, home = hit
            p = (bid + ask) / 2
            ladders.setdefault(key, []).append((s, p) if team == home else (-s, 1 - p))
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return {k: implied_line(v) for k, v in ladders.items()}


def main():
    now = datetime.now(timezone.utc)
    old = json.load(open(FILE)) if os.path.exists(FILE) else {"games": {}}
    games = espn_games(now)
    set_openers(games, old["games"], now)          # before Kalshi replaces the live number
    for key, line in (kalshi_lines(games) if any(k.startswith("nfl_") for k in games) else {}).items():
        dk = games[key]["live"]
        if line is not None and (dk is None or abs(line - dk) <= 4):   # far apart = a bad read
            games[key].update(live=line, src="Kalshi")
    for key, was in old["games"].items():
        kick = datetime.fromisoformat(was["kickoff_utc"].replace("Z", "+00:00"))
        if key not in games and now - kick < timedelta(days=2):              # started or hiccup: keep the last numbers
            games[key] = was
    print(len(games), "games,", sum(g["src"] == "Kalshi" for g in games.values()), "live from Kalshi,",
          sum(g["open"] is not None for g in games.values()), "with an opening line")
    stamp = old.get("updated_utc")
    stale = not stamp or now - datetime.fromisoformat(stamp.replace("Z", "+00:00")) > timedelta(hours=2)
    if games == old["games"] and (not stale or not games):
        return print("nothing moved")
    with open(FILE, "w") as f:
        json.dump({"updated_utc": now.strftime("%Y-%m-%dT%H:%MZ"), "games": dict(sorted(games.items()))}, f, indent=0)


if __name__ == "__main__":
    main()

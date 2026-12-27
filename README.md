# Football picks

Runs by itself every morning, checks who is starting at quarterback, retrains the model and saves:

- `picks.json` - picks for the next 8 days (the app reads this)
- `pick_history.csv` - every pick, locked at kickoff, then graded
- `data/` - saved game stats (college refreshes Sunday evening, Tuesday and Saturday, to stay inside the free key)

About every half hour `lines.py` saves `lines.json`: opening lines (DraftKings, Tuesday morning for the NFL and Sunday for college), live lines from
Kalshi (NFL) or DraftKings (college). Spread picks are measured against the opening line.
`pick_history.csv` also keeps the closing line and whether it moved toward our opening pick.

## Setup
1. Make a new **public** repository on github.com.
2. Add file > Upload files: `football_model.py`, `update.py`, `requirements.txt`, `README.md`.
3. Add file > Create new file. Name it exactly `.github/workflows/weekly.yml` and paste in
   the contents of `weekly.yml`. Commit.
4. Actions tab > Update picks > Run workflow.

The first run downloads every season, so it can take a few hours. College is the slow part.
If a run fails, press Run workflow again: finished seasons are saved.

Before the first run, add your college key: Settings > Secrets and variables > Actions >
New repository secret. Name it `CFBD_API_KEY` and paste the key as the value.
Never put the key in the code, because this repository is public.

NFL data: nflverse. College data: ESPN.

## Playoff mode
The app switches to its playoff look and bracket by itself when the regular season ends, and back ten days after the final.
See it early by adding `?playoffs` to the app's address (`?playoffs=0` turns it off).
`bracket.py` works out the seeds with the league's tiebreakers; `update.py` saves the bracket inside `picks.json` every morning.

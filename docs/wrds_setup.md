# Setting up WRDS (once, about 10 minutes)

The study reads OptionMetrics (option quotes) and I/B/E/S (earnings dates and
times) from WRDS's PostgreSQL server. The code never sees your password: the
PostgreSQL driver reads it from a local file that only you write.

## 1. Install the new dependency

```powershell
cd C:\dev\earnings-move-checker
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt     # adds psycopg2-binary
```

## 2. Username in `.env`

Add one line to `.env` in the repo root (gitignored):

```
WRDS_USERNAME=your_wrds_username
```

While you are there, make sure `SEC_USER_AGENT` is set too (for example
`Your Name your@email`). The study uses SEC 8-K filings to confirm every
I/B/E/S date; without it every event stays unconfirmed and is left out.

## 3. Password in the pgpass file

Open the file in Notepad (this creates the folder if needed):

```powershell
New-Item -ItemType Directory -Force "$env:APPDATA\postgresql" | Out-Null
notepad "$env:APPDATA\postgresql\pgpass.conf"
```

Put exactly one line in it, with your own username and password, and save:

```
wrds-pgdata.wharton.upenn.edu:9737:wrds:your_wrds_username:your_wrds_password
```

This is the standard PostgreSQL password file. It lives in your Windows
profile, outside the repo, so it can never be committed. (On macOS/Linux the
file is `~/.pgpass` and needs `chmod 600 ~/.pgpass`.)

## 4. Duo

WRDS sends a Duo push when a script connects. Have your phone ready and approve
it. Each script run connects once.

## 5. Smoke test

```powershell
python scripts\wrds_check.py
```

It checks that every table and column the loader uses exists in your
subscription (`optionm.secnmd`, `optionm.secprd`, `optionm.opprcd2020`,
`ibes.actu_epsus`), then prints AAPL's I/B/E/S events and its option chain the
day before its 28 Jan 2020 results, with both implied moves. It also prints
three sanity checks on assumptions made without access to the data:

* `strike/spot median` should be about 1 (OptionMetrics stores strikes x 1000);
* the number of `impl_volatility < 0` rows (the -99.99 "not computed" code);
* how many rows were dropped as non-standard or crossed.

If a table is missing, your Warwick subscription may not include it (I/B/E/S
is the likeliest). Tell Claude what the check printed.

## 6. Run the study

```powershell
python scripts\run_study.py --tickers AAPL MSFT    # pilot: a few minutes
python scripts\run_study.py                        # all 36 tickers
```

The first full run downloads about 36 tickers x 64 announcements x 3 days of
option chains (one query per ticker per year) and caches them under
`data\cache\wrds\` (gitignored). Later runs, and `--analyse-only`, read the
cache. The summary goes to `results\stage3_summary.md` and `.json`, which hold
aggregates only and can be committed.

## Why not the `wrds` Python package?

The official package pins `pandas < 2.3`, and this repo uses pandas 3.1, so it
cannot be installed alongside. It is a thin wrapper around the same PostgreSQL
connection (`wrds-pgdata.wharton.upenn.edu`, port 9737, database `wrds`), so we
connect with `psycopg2` directly.

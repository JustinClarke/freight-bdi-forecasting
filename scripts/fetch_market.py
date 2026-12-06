"""
Downloads daily market prices (Brent crude, iron ore 62%) and builds a calendar table.

Input:  none (downloads from Yahoo Finance with yfinance)
Output: data/market_daily.csv    date, brent, iron_ore  (raw closes, no forward-fill)
        data/calendar_daily.csv  date, month, cny_window (every calendar day)

Usage:
    ~/.venvs/freight/bin/python scripts/fetch_market.py
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

PROJECT = Path(__file__).resolve().parent.parent
MARKET_CSV = PROJECT / "data" / "market_daily.csv"
CALENDAR_CSV = PROJECT / "data" / "calendar_daily.csv"
START, END = "2020-01-01", "2026-04-30"

# Yahoo ticker -> our column name
TICKERS = {"BZ=F": "brent", "TIO=F": "iron_ore"}

# Chinese New Year (first day). The BDI usually dips in the weeks around it,
# because Chinese factories and ports slow down for the holiday.
CNY_DATES = ["2020-01-25", "2021-02-12", "2022-02-01", "2023-01-22",
             "2024-02-10", "2025-01-29", "2026-02-17"]
CNY_BEFORE, CNY_AFTER = 14, 7   # window: 14 days before to 7 days after


def fetch_close(ticker: str) -> pd.Series:
    """Daily closing price for one ticker. Empty series if Yahoo has nothing."""
    # yfinance's `end` is exclusive, so add one day to include END itself
    end = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download(ticker, start=START, end=end, progress=False, auto_adjust=False)
    if df.empty:
        return pd.Series(dtype=float)
    close = df["Close"]
    if isinstance(close, pd.DataFrame):          # newer yfinance: one column per ticker
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close.dropna()


def build_calendar() -> pd.DataFrame:
    """One row per calendar day with month and a Chinese New Year flag."""
    cal = pd.DataFrame({"date": pd.date_range(START, END, freq="D")})
    cal["month"] = cal["date"].dt.month
    cal["cny_window"] = 0
    for d in pd.to_datetime(CNY_DATES):
        inside = cal["date"].between(d - pd.Timedelta(days=CNY_BEFORE),
                                     d + pd.Timedelta(days=CNY_AFTER))
        cal.loc[inside, "cny_window"] = 1
    return cal


def coverage(name: str, s: pd.Series):
    """Print first/last date, row count and any gaps longer than 7 calendar days."""
    if s.empty:
        print(f"{name}: NO DATA")
        return
    gaps = s.index.to_series().diff().dt.days
    big = gaps[gaps > 7]
    print(f"{name}: {s.index.min().date()} -> {s.index.max().date()}, {len(s)} days")
    for end_day, g in big.items():
        print(f"    gap of {int(g)} days ending {end_day.date()}")


def main():
    closes = {}
    for ticker, col in TICKERS.items():
        print(f"Downloading {ticker} ({col})...")
        closes[col] = fetch_close(ticker)

    # Outer join: keep a date if either price exists. Gaps stay empty here;
    # forward-filling to BDI trading days happens later in build_daily.py.
    market = pd.DataFrame(closes).sort_index()
    market = market.dropna(how="all").rename_axis("date").reset_index()
    market["date"] = market["date"].dt.strftime("%Y-%m-%d")
    market.to_csv(MARKET_CSV, index=False)
    print(f"\nSaved {len(market)} rows -> {MARKET_CSV.name}")

    cal = build_calendar()
    cal.assign(date=cal["date"].dt.strftime("%Y-%m-%d")).to_csv(CALENDAR_CSV, index=False)
    print(f"Saved {len(cal)} rows -> {CALENDAR_CSV.name} "
          f"({cal['cny_window'].sum()} days in CNY window)")

    print("\nCoverage:")
    for col, s in closes.items():
        coverage(col, s)


if __name__ == "__main__":
    main()

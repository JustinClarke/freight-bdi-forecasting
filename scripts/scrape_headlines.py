"""
Headline scraper for the BDI predictive project (runs locally, no Databricks).

Collects dry-bulk-relevant news headlines from Google News RSS, one month at a
time, for every search topic. Headlines only: no article bodies, which were
paywalled/blocked in the original run and are not needed for sentiment.

Usage:
    ~/.venvs/freight/bin/python scripts/scrape_headlines.py            # full run
    ~/.venvs/freight/bin/python scripts/scrape_headlines.py --test     # 1 month, quick check

Output: data/headlines_raw.csv  (resumable: re-running skips finished months)
"""

import argparse
import json
import random
import re
import time
import urllib.parse
from datetime import date, timedelta
from pathlib import Path

import feedparser
import pandas as pd
from bs4 import BeautifulSoup

PROJECT = Path(__file__).resolve().parent.parent
OUT_CSV = PROJECT / "data" / "headlines_raw.csv"
PROGRESS = PROJECT / "data" / ".scrape_progress.json"

START = date(2021, 4, 1)   # FY2021-22
END = date(2026, 3, 31)    # FY2025-26

# Focused on what moves the BDI: dry bulk ships, their cargoes, fuel, chokepoints.
# (Tanker and container queries from the old scraper were dropped: noise for the BDI.)
# Queries were tested month-by-month: Google News indexes little BDI-specific trade
# press, so "dry bulk market" style queries stand in for direct BDI coverage.
QUERIES = {
    "bdi":           '"Baltic Dry Index"',
    "dry_bulk_mkt":  '"dry bulk" (rates OR market OR index)',
    "bulkers":       'bulker OR bulkers (rates OR market OR charter)',
    "freight_rates": '"freight rates" (bulk OR capesize OR panamax)',
    "vessels":       'capesize OR panamax OR supramax OR handysize OR ultramax',
    "iron_ore":      '"iron ore" (China OR imports OR shipments OR Vale OR "Rio Tinto")',
    "coal":          'coal (imports OR exports OR shipments)',
    "grain":         '(grain OR soybean OR wheat) exports shipping',
    "china_steel":   '"steel output" OR "steel production" China',
    "fuel":          '"bunker fuel" OR VLSFO OR "marine fuel"',
    "chokepoints":   '("Red Sea" OR "Suez Canal" OR "Panama Canal" OR "Black Sea") shipping',
    "ports":         '"port congestion" OR "port strike" shipping',
}

COLUMNS = ["published_date", "topic", "source", "headline", "url", "window_start"]


def month_windows(start: date, end: date):
    cur = start
    while cur <= end:
        nxt = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        yield cur, min(nxt - timedelta(days=1), end)
        cur = nxt


def clean_headline(title: str, source: str) -> str:
    # Google appends " - Publisher" to every title
    if source and title.endswith(f" - {source}"):
        title = title[: -len(source) - 3]
    return re.sub(r"\s+", " ", title).strip()


def fetch(query: str, win_start: date, win_end: date, retries: int = 4):
    # Google's before: is exclusive, so add one day
    q = f"{query} after:{win_start} before:{win_end + timedelta(days=1)}"
    url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(q)
           + "&hl=en-US&gl=US&ceid=US:en")
    for attempt in range(retries):
        feed = feedparser.parse(url)
        status = getattr(feed, "status", 200)
        if status == 200 and not feed.bozo or feed.entries:
            return feed.entries
        wait = 30 * (attempt + 1)
        print(f"    status={status}, retrying in {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"Failed after {retries} tries: {q}")


def parse_entries(entries, topic, win_start, win_end):
    rows = []
    for e in entries:
        source = e.get("source", {}).get("title", "Unknown") if "source" in e else "Unknown"
        pub = pd.to_datetime(e.get("published", ""), errors="coerce", utc=True)
        if pd.isna(pub):
            continue
        # Google sometimes leaks results outside the window: drop them
        if not (win_start <= pub.date() <= win_end):
            continue
        rows.append({
            "published_date": pub.strftime("%Y-%m-%d %H:%M:%S"),
            "topic": topic,
            "source": source,
            "headline": clean_headline(BeautifulSoup(e.get("title", ""), "html.parser").get_text(), source),
            "url": e.get("link", ""),
            "window_start": str(win_start),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="scrape only the first month")
    args = ap.parse_args()

    OUT_CSV.parent.mkdir(exist_ok=True)
    done = set(json.loads(PROGRESS.read_text())) if PROGRESS.exists() and not args.test else set()
    windows = list(month_windows(START, END))[:1] if args.test else list(month_windows(START, END))
    out = OUT_CSV.with_name("headlines_test.csv") if args.test else OUT_CSV

    jobs = [(t, ws, we) for ws, we in windows for t in QUERIES if f"{t}|{ws}" not in done]
    print(f"{len(jobs)} requests to make ({len(done)} already done). Output: {out}")

    for i, (topic, ws, we) in enumerate(jobs, 1):
        rows = parse_entries(fetch(QUERIES[topic], ws, we), topic, ws, we)
        if rows:
            pd.DataFrame(rows, columns=COLUMNS).to_csv(
                out, mode="a", header=not out.exists(), index=False)
        if not args.test:
            done.add(f"{topic}|{ws}")
            PROGRESS.write_text(json.dumps(sorted(done)))
        print(f"[{i}/{len(jobs)}] {ws:%Y-%m} {topic:<12} {len(rows):>3} headlines")
        time.sleep(random.uniform(1.0, 2.5))  # be polite to Google

    # Final dedupe: same story is often syndicated under several URLs/topics
    df = pd.read_csv(out)
    before = len(df)
    df["key"] = df["headline"].str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.strip()
    df = (df.sort_values("published_date")
            .groupby("key", as_index=False)
            .agg(published_date=("published_date", "first"),
                 topics=("topic", lambda s: ",".join(sorted(set(s)))),
                 source=("source", "first"),
                 headline=("headline", "first"),
                 url=("url", "first"))
            .sort_values("published_date"))
    df.to_csv(out.with_name(out.stem + "_dedup.csv"), index=False)
    print(f"\nDone. {before} rows -> {len(df)} unique headlines "
          f"-> {out.with_name(out.stem + '_dedup.csv').name}")


if __name__ == "__main__":
    main()

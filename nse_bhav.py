#!/usr/bin/env python3
"""
Fill in the latest trading days from NSE's own end-of-day file when Yahoo Finance is late.

Yahoo sometimes posts NSE's daily candles hours late, or only the next day. NSE publishes the
official "full bhavcopy" every trading evening (about 6 PM IST):
    https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_DDMMYYYY.csv
For each stock whose Yahoo history stops before the latest trading day, the missing days are added
from that file (open / high / low / close / traded quantity). Yahoo replaces them with its own
candles on later runs. Prices from the bhavcopy are not adjusted for splits or bonuses on that day,
which only matters on the rare day of a corporate action.
"""
from __future__ import annotations

import datetime as dt
import io
import time

import pandas as pd

URLS = ("https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv",
        "https://archives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36", "Accept": "text/csv,*/*", "Referer": "https://www.nseindia.com/"}
SERIES = {"EQ", "BE", "BZ", "SM", "ST"}
_cache: dict = {}


def ist_now() -> dt.datetime:
    return dt.datetime.utcnow() + dt.timedelta(hours=5, minutes=30)


def expected_day(now: dt.datetime | None = None) -> dt.date:
    """Latest trading day whose bhavcopy should be out (after 6:30 PM IST: today; else the weekday before)."""
    now = now or ist_now()
    day = now.date() if (now.hour, now.minute) >= (18, 30) else now.date() - dt.timedelta(days=1)
    while day.weekday() >= 5:
        day -= dt.timedelta(days=1)
    return day


def fetch(day: dt.date, log=print) -> pd.DataFrame | None:
    """Bhavcopy for one day, indexed by symbol (None if NSE has none - a holiday - or is unreachable)."""
    if day in _cache:
        return _cache[day]
    import requests
    out = None
    for u in URLS:
        try:
            r = requests.get(u.format(d=day.strftime("%d%m%Y")), headers=UA, timeout=30)
        except Exception as e:
            log(f"  bhavcopy {day}: {e}")
            time.sleep(2)
            continue
        if r.status_code == 200 and "SYMBOL" in r.text[:200]:
            df = pd.read_csv(io.StringIO(r.text), skipinitialspace=True)
            df.columns = [c.strip() for c in df.columns]
            df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
            df["SERIES"] = df["SERIES"].astype(str).str.strip()
            df = df[df["SERIES"].isin(SERIES)]
            for c in ("OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "TTL_TRD_QNTY"):
                df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
            df = df.dropna(subset=["CLOSE_PRICE"]).drop_duplicates("SYMBOL").set_index("SYMBOL")
            out = df
            break
    _cache[day] = out
    return out


def patch(prices: dict, log=print, suffix: str = "", max_days: int = 5) -> int:
    """Add missing recent days to each DataFrame in `prices` (keys = NSE symbol + suffix).
    Returns the number of stock-days added."""
    if not prices:
        return 0
    target = expected_day()
    lasts = {k: d.index[-1].date() for k, d in prices.items() if len(d)}
    if not lasts or max(lasts.values()) >= target and min(lasts.values()) >= target:
        return 0
    start = max(min(lasts.values()), target - dt.timedelta(days=max_days + 3))
    days = [start + dt.timedelta(days=i) for i in range(1, (target - start).days + 1)]
    days = [d for d in days if d.weekday() < 5]
    added = 0
    for day in days:
        need = [k for k, last in lasts.items() if last < day]
        if not need:
            continue
        bc = fetch(day, log)
        if bc is None:
            continue
        for k in need:
            sym = k[:-len(suffix)] if suffix and k.endswith(suffix) else k
            if sym not in bc.index:
                continue
            r = bc.loc[sym]
            d = prices[k]
            ts = pd.Timestamp(day)
            if d.index.tz is not None:
                ts = ts.tz_localize(d.index.tz)
            row = pd.DataFrame({"Open": [r["OPEN_PRICE"]], "High": [r["HIGH_PRICE"]], "Low": [r["LOW_PRICE"]],
                                "Close": [r["CLOSE_PRICE"]], "Volume": [r["TTL_TRD_QNTY"]]}, index=[ts])
            prices[k] = pd.concat([d, row[[c for c in d.columns if c in row.columns]]]).sort_index()
            lasts[k] = day
            added += 1
        log(f"  NSE bhavcopy {day}: filled {sum(1 for k in need if lasts[k] == day)} stocks Yahoo had not posted yet")
    return added

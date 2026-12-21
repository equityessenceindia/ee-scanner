#!/usr/bin/env python3
"""
Monthly Elliott Wave 3 scan for the EQUITY ESSENCE app (used by app_scan.py).

Looks for stocks whose MONTHLY chart shows a completed wave 1 and wave 2 and a confirmed wave 3:

  Wave 1      From a major low (lowest low of the 24 months before it) up at least 40%, over 3+ months,
              to the wave-1 top (the highest monthly high before the pullback).
  Wave 2      The deepest pullback before the breakout: 30% - 90% of wave 1, at least 2 months,
              staying above the wave-1 start.
  Wave 3      Confirmed when a COMPLETED month closes above the top of wave 1 (the current month
              closing above it shows as "breaking out - month not closed").
              The confirmation must be within the last 12 months, price must still be at or above
              the wave-1 top (within 3%), and it must not have given back half of wave 3 since its
              high (that would point to wave 4 already running).
  Volume      Average monthly volume in wave 3 must be higher than in wave 1.
  Shown       How far wave 3 has run as a multiple of wave 1 (1.618x is the classic wave-3 target,
              2.618x an extended third), wave-3 vs wave-1 volume, and the levels:
              wave-1 top (support), wave-2 low (the count fails below it), 1.618x and 2.618x targets.

Elliott counts are subjective - this is one mechanical reading of the monthly chart.
Educational use only - not investment advice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

W1_MIN = 0.40
W1_MIN_MONTHS = 3
W2_MIN_MONTHS = 2
LOW_LOOKBACK = 24
RET_MIN, RET_MAX = 0.30, 0.90
CONFIRM_MONTHS = 12
VOL_MIN = 1.0


def monthly(d: pd.DataFrame) -> pd.DataFrame:
    m = d.resample("ME").agg({"High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    return m.dropna(subset=["Close"])


def _find(m: pd.DataFrame, month_complete: bool):
    """Most recent valid wave 1-2-3 structure on the monthly bars."""
    h, l, c = (m[k].values.astype(float) for k in ("High", "Low", "Close"))
    n = len(m)
    best = None
    for i0 in range(1, n - 6):
        # wave-1 start: a major low - lowest low of the prior 24 months (or since listing) and of the next 3
        if l[i0] > l[max(0, i0 - LOW_LOOKBACK):i0].min() or l[i0] > l[i0 + 1:i0 + 4].min():
            continue
        p0 = l[i0]
        for i1 in range(i0 + W1_MIN_MONTHS, n - 3):
            p1 = h[i1]
            if p1 / p0 - 1 < W1_MIN or p1 < h[i0:i1].max():
                continue                                  # wave-1 top = highest point so far
            b = next((j for j in range(i1 + 1, n) if c[j] > p1), None)
            if b is None or b - i1 < W2_MIN_MONTHS + 1:
                continue
            i2 = i1 + 1 + int(np.argmin(l[i1 + 1:b]))
            p2 = l[i2]
            ret = (p1 - p2) / (p1 - p0)
            if not (RET_MIN <= ret <= RET_MAX) or p2 <= p0:
                continue
            if n - 1 - b > CONFIRM_MONTHS or c[-1] < p1 * 0.97:
                continue
            peak_i = b + int(np.argmax(h[b:]))
            if peak_i < n - 1 and l[peak_i:].min() < h[peak_i] - 0.5 * (h[peak_i] - p2):
                continue                                  # gave back half of wave 3: wave 4 likely
            live = b == n - 1 and not month_complete
            cand = dict(i0=i0, p0=float(p0), i1=i1, p1=float(p1), i2=i2, p2=float(p2), ret=ret, b=b,
                        live=live, peak_i=peak_i, peak=float(h[peak_i]))
            if best is None or (b, p1 / p0) > (best["b"], best["p1"] / best["p0"]):
                best = cand
            break                                         # first qualifying wave-1 top for this low
    return best


def scan(d: pd.DataFrame, month_complete: bool) -> dict | None:
    d = d.dropna(subset=["High", "Low", "Close"])
    m = monthly(d)
    if len(m) < 30:
        return None
    w = _find(m, month_complete)
    if not w:
        return None
    idx = m.index
    f = lambda i: idx[i].strftime("%b %Y")
    w1 = w["p1"] - w["p0"]
    ext = (w["peak"] - w["p2"]) / w1
    px = float(d["Close"].iloc[-1])
    v = m["Volume"].values.astype(float)
    v1 = np.nanmean(v[w["i0"] + 1:w["i1"] + 1]) if w["i1"] > w["i0"] else np.nan
    v3 = np.nanmean(v[w["i2"] + 1:])
    vr = v3 / v1 if v1 and np.isfinite(v1) and v1 > 0 else np.nan
    if not (np.isfinite(vr) and vr >= VOL_MIN):
        return None                                      # wave 3 should trade on more volume than wave 1
    phase = ("early wave 3" if ext < 1.0 else "wave 3 running" if ext < 1.618 else
             "advanced wave 3" if ext < 2.618 else "extended wave 3 (past 2.618x)")
    status = (f"Wave 3 breaking out ({f(w['b'])}, month not closed)" if w["live"] else
              f"Wave 3 confirmed {f(w['b'])} · {phase}")
    facts = [
        ["Wave 1", f"{f(w['i0'])} ₹{w['p0']:,.1f} → {f(w['i1'])} ₹{w['p1']:,.1f} ({(w['p1'] / w['p0'] - 1) * 100:+.0f}%, {w['i1'] - w['i0']} months)"],
        ["Wave 2", f"low ₹{w['p2']:,.1f} in {f(w['i2'])} · retraced {w['ret'] * 100:.0f}% of wave 1 · {w['b'] - w['i1']} months"],
        ["Degree", "large (multi-year wave 1 - targets are far)" if w["i1"] - w["i0"] >= 30 else
                   "intermediate" if w["i1"] - w["i0"] >= 12 else "short (wave 1 under a year)"],
        ["Confirmation", f"monthly close above ₹{w['p1']:,.1f} in {f(w['b'])}" + (" (month not closed yet)" if w["live"] else "")],
        ["Wave 3 so far", f"{ext:.2f}x wave 1 (high ₹{w['peak']:,.1f}, {f(w['peak_i'])}) · now {(px / w['peak'] - 1) * 100:+.1f}% from it"],
        ["Volume", f"wave 3 months {vr:.1f}x wave 1 months" if np.isfinite(vr) else ""],
    ]
    levels = {"Wave-1 top": round(w["p1"], 2), "Wave-2 low (stop)": round(w["p2"], 2),
              "Target 1.618x": round(w["p2"] + 1.618 * w1, 2), "Target 2.618x": round(w["p2"] + 2.618 * w1, 2)}
    order = 0 if ext < 1.618 else 1 if ext < 2.618 else 2
    return {"status": status, "facts": facts, "levels": levels,
            "sort": order * 1000 + (len(m) - 1 - w["b"]) * 10 - (vr if np.isfinite(vr) else 0)}

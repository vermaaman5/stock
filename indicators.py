"""
indicators.py — extra technical indicators shared by the backtests and the
daily price update. Every value at bar i uses only bars 0..i (no lookahead).

Anchored VWAP (AVWAP): volume-weighted average of the typical price
(H+L+C)/3 from an anchor bar to today. Anchors used:
  avwap_hi   — the highest high of the last 252 bars (52-week high)
  avwap_lo   — the lowest low of the last 252 bars (52-week low)
  avwap_sl   — the most recent confirmed swing low  (lowest low of ±SWING bars)
  avwap_sh   — the most recent confirmed swing high (highest high of ±SWING bars)
A swing point is only known SWING bars after it happens, so it is used from then on.

Also: MACD(12,26,9), ADX/+DI/-DI(14), Supertrend(10,3), Bollinger(20,2) width,
Stochastic(14,3).
"""

import numpy as np
import pandas as pd

SWING = 10
YEAR = 252


def _avwap(tp, vol, anchor):
    """anchor[i] = bar index the VWAP starts from (or -1 for none)."""
    pv = np.concatenate([[0.0], np.cumsum(tp * vol)])
    cv = np.concatenate([[0.0], np.cumsum(vol)])
    i = np.arange(len(tp))
    a = np.where(anchor < 0, 0, anchor)
    num = pv[i + 1] - pv[a]
    den = cv[i + 1] - cv[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[(anchor < 0) | (den <= 0)] = np.nan
    return out


def _rolling_arg(arr, win, fn):
    """Index of the max/min over the trailing window (latest bar wins ties)."""
    n = len(arr)
    out = np.full(n, -1)
    for i in range(n):
        s = max(0, i - win + 1)
        seg = arr[s:i + 1]
        if np.all(np.isnan(seg)):
            continue
        k = fn(seg[::-1])  # reversed so the most recent extreme wins
        out[i] = i - k
    return out


def _last_pivot(arr, kind):
    """Anchor at the most recent confirmed swing pivot (known SWING bars later)."""
    n = len(arr)
    s = pd.Series(arr)
    w = 2 * SWING + 1
    if kind == "low":
        ext = s.rolling(w, center=True).min().to_numpy()
    else:
        ext = s.rolling(w, center=True).max().to_numpy()
    is_piv = arr == ext
    out = np.full(n, -1)
    last = -1
    for i in range(n):
        k = i - SWING  # pivot at k is confirmed at bar i
        if k >= 0 and is_piv[k]:
            last = k
        out[i] = last
    return out


def _supertrend(h, l, c, atr, mult=3.0):
    n = len(c)
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    fu, fl = ub.copy(), lb.copy()
    d = np.ones(n)  # 1 up, -1 down
    for i in range(1, n):
        if np.isnan(atr[i - 1]):
            continue
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if d[i - 1] == 1:
            d[i] = -1 if c[i] < fl[i] else 1
        else:
            d[i] = 1 if c[i] > fu[i] else -1
    line = np.where(d == 1, fl, fu)
    d[np.isnan(atr)] = np.nan
    return d, line


def add(df, x=None):
    """Return a DataFrame of extra indicators for OHLCV `df` (oldest → newest)."""
    o, h, l, c = (np.array(df[k], dtype=float) for k in ("Open", "High", "Low", "Close"))
    v = np.array(df["Volume"], dtype=float) if "Volume" in df else np.ones(len(c))
    v = np.nan_to_num(v, nan=0.0)
    out = pd.DataFrame(index=df.index) if x is None else x
    tp = (h + l + c) / 3

    a_hi = _rolling_arg(h, YEAR, np.nanargmax)
    a_lo = _rolling_arg(l, YEAR, np.nanargmin)
    a_sl = _last_pivot(l, "low")
    a_sh = _last_pivot(h, "high")
    out["avwap_hi"] = _avwap(tp, v, a_hi)
    out["avwap_lo"] = _avwap(tp, v, a_lo)
    out["avwap_sl"] = _avwap(tp, v, a_sl)
    out["avwap_sh"] = _avwap(tp, v, a_sh)
    idx = np.arange(len(c))
    out["avwap_hi_age"] = np.where(a_hi >= 0, idx - a_hi, np.nan)
    out["avwap_lo_age"] = np.where(a_lo >= 0, idx - a_lo, np.nan)
    out["avwap_sl_age"] = np.where(a_sl >= 0, idx - a_sl, np.nan)
    out["avwap_sh_age"] = np.where(a_sh >= 0, idx - a_sh, np.nan)
    out["swing_low"] = np.where(a_sl >= 0, l[np.maximum(a_sl, 0)], np.nan)

    cs = pd.Series(c, index=df.index)
    # MACD 12/26/9
    macd = cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    out["macd"], out["macd_sig"] = macd, sig
    out["macd_hist"] = macd - sig

    # ADX 14 (Wilder)
    hs, ls = pd.Series(h, index=df.index), pd.Series(l, index=df.index)
    upm, dnm = hs.diff(), -ls.diff()
    pdm = np.where((upm > dnm) & (upm > 0), upm, 0.0)
    ndm = np.where((dnm > upm) & (dnm > 0), dnm, 0.0)
    pc = cs.shift(1)
    tr = pd.concat([hs - ls, (hs - pc).abs(), (ls - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    ndi = 100 * pd.Series(ndm, index=df.index).ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    out["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    out["pdi"], out["ndi"] = pdi, ndi

    # Supertrend 10,3
    atr10 = np.array(tr.ewm(alpha=1 / 10, adjust=False).mean(), dtype=float)
    atr10[:10] = np.nan
    st_dir, st_line = _supertrend(h, l, c, atr10)
    out["st_dir"], out["st_line"] = st_dir, st_line

    # Bollinger 20,2 width and its percentile-ish rank vs the last 120 bars
    m20, sd20 = cs.rolling(20).mean(), cs.rolling(20).std(ddof=0)
    out["bb_up"], out["bb_lo"] = m20 + 2 * sd20, m20 - 2 * sd20
    bw = (4 * sd20) / m20
    out["bb_width"] = bw
    out["bb_squeeze"] = bw <= bw.rolling(120).min() * 1.05  # within 5% of a 6-month low

    # Stochastic 14,3 (slow %K, %D)
    ll, hh = ls.rolling(14).min(), hs.rolling(14).max()
    fk = 100 * (cs - ll) / (hh - ll).replace(0, np.nan)
    out["stoch_k"] = fk.rolling(3).mean()
    out["stoch_d"] = out["stoch_k"].rolling(3).mean()
    return out

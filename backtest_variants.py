"""
backtest_variants.py
Searches for a swing setup that actually beats random entry, without fooling
ourselves. Tests 8 entries (incl. candle patterns) x 5 filters x 4 exits = 160 variants on ~5 years
of daily data for every stock in stocks.json.

Guard against overfitting:
  - In-sample  (IS):  signals before 1 Jan 2025
  - Out-of-sample (OOS): signals from 1 Jan 2025 (the tough recent period)
  - Every variant is compared with RANDOM entries that pass the SAME filter
    and use the SAME exit, in the SAME period. "Edge" = variant avg R minus
    that baseline, so a filter only gets credit if the setup adds to it.
  - A variant is "robust" only if it has edge in BOTH periods with enough trades.

Writes variants.json and prints a ranked table to the Action log.
"""

import json
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

import candles
import indicators

YEARS = 5
COST = 0.0025                 # round-trip cost as a fraction of entry
SPLIT = pd.Timestamp("2025-01-01")
MIN_RISK_ATR = 0.5          # skip trades whose open leaves < 0.5 ATR of risk
BASE_EVERY = 7                # baseline: a random-ish entry every 7th bar
IST = timezone(timedelta(hours=5, minutes=30))

ENTRIES = {
    "Oversold": "above 200 DMA, RSI < 35",
    "Pullback": "uptrend, near 20/50 DMA, RSI 38–55",
    "Hammer": "hammer after a 5-day fall",
    "Hammer✓": "hammer confirmed: next close above the hammer's high",
    "Hammer@200": "hammer above the 200 DMA (dip in a long-term uptrend)",
    "BullEngulf": "bullish engulfing after a 5-day fall",
    "BullEngulf@200": "bullish engulfing above the 200 DMA",
    "Oversold+candle": "oversold (above 200 DMA, RSI < 35) AND a hammer or bullish engulfing in the last 2 days",
    # anchored VWAP
    "AVWAP reclaim 52wHi": "close crosses above the VWAP anchored at the 52-week high (high at least 20 days old)",
    "AVWAP reclaim SwingHi": "close crosses above the VWAP anchored at the last swing high",
    "AVWAP bounce 52wLo": "above 50 DMA, low tags the VWAP anchored at the 52-week low (within 0.25 ATR), closes above; held above it the prior 5 days",
    "AVWAP bounce SwingLo": "above 200 DMA, low tags the VWAP anchored at the last swing low (within 0.25 ATR), closes above; held above it the prior 5 days",
    "AVWAP all above": "first close above all three AVWAPs (52w high, 52w low, swing high)",
    # other indicators
    "MACD cross<0 @200": "MACD crosses above its signal line below zero, price above 200 DMA",
    "ADX pullback": "ADX ≥ 25 with +DI > −DI, above 50 DMA, RSI 40–50",
    "Supertrend flip": "Supertrend(10,3) turns up",
    "Supertrend flip@200": "Supertrend(10,3) turns up, price above 200 DMA",
    "BB squeeze breakout": "Bollinger width near a 6-month low in the last 5 days, close breaks above the upper band",
    "Stoch<20 @200": "Stochastic %K crosses above %D from below 20, price above 200 DMA",
}
FILTERS = {
    "none": "no filter",
    "rs": "stock beating Nifty over 3 months",
    "mkt": "market not risk-off (Nifty above its 50 or 200 DMA)",
    "sector": "stock's sector beating Nifty over the last month",
    "all3": "rs + mkt + sector together",
}
EXITS = {
    "2R/20d": "stop 2×ATR, target 2R, exit after 20 days (current rule)",
    "3R/40d": "stop 2×ATR, target 3R, exit after 40 days",
    "trail20": "stop 2×ATR, then exit on a close below the 20 DMA (max 60 days)",
    "chand3": "trailing stop 3×ATR below the highest close (max 60 days)",
}


def load_universe():
    with open("stocks.json") as f:
        stocks = json.load(f)
    return {s["ticker"].strip().upper(): s.get("sector", "Other") for s in stocks if s.get("ticker")}


def download(symbols):
    for attempt in (1, 2, 3):
        try:
            return yf.download(symbols, period=f"{YEARS}y", interval="1d", group_by="ticker",
                               auto_adjust=True, progress=False, threads=True)
        except Exception as e:  # noqa: BLE001
            print(f"  download attempt {attempt} failed: {e}")
            time.sleep(10 * attempt)
    return None


def prep(df):
    """Indicator frame for one stock (same definitions as the dashboard)."""
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    x = pd.DataFrame(index=df.index)
    x["o"], x["h"], x["l"], x["c"] = df["Open"], h, l, c
    x["dma20"], x["dma50"], x["dma200"] = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    x["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    x["hi20"] = h.shift(1).rolling(20).max()
    x["hi55"] = h.shift(1).rolling(55).max()
    x["vr"] = v / v.shift(1).rolling(20).mean().replace(0, np.nan)
    x["ret21"] = c / c.shift(21) - 1
    x["ret63"] = c / c.shift(63) - 1
    indicators.add(df, x)
    return x


def entries(x, p):
    c = x["c"]
    d20 = (c / x["dma20"] - 1) * 100
    d50 = (c / x["dma50"] - 1) * 100
    up = (c > x["dma50"]) & (x["dma50"] > x["dma200"])
    pull = up & x["rsi"].between(38, 55) & ((d20.abs() <= 2.5) | (d50.abs() <= 2.5))
    oversold = (c > x["dma200"]) & (x["rsi"] < 35)
    above200 = c > x["dma200"]
    bull = p["hammer"] | p["bull_engulf"]
    bull2 = bull | bull.shift(1, fill_value=False)
    out = {
        "Oversold": oversold,
        "Pullback": pull,
        "Hammer": p["hammer"],
        "Hammer✓": p["hammer_conf"],
        "Hammer@200": p["hammer"] & above200,
        "BullEngulf": p["bull_engulf"],
        "BullEngulf@200": p["bull_engulf"] & above200,
        "Oversold+candle": oversold & bull2,
    }
    out.update(indicator_entries(x))
    valid = x["dma200"].notna() & x["atr"].notna()
    return {k: (v & valid).to_numpy(dtype=bool) for k, v in out.items()}


def _cross_up(a, b):
    return (a > b) & (a.shift(1) <= b.shift(1))


def _held_above(c, line, k=5):
    ok = c > line
    return ok.shift(1, fill_value=False).rolling(k).sum() == k


def indicator_entries(x):
    c, l, atr = x["c"], x["l"], x["atr"]
    a200, a50 = c > x["dma200"], c > x["dma50"]

    def bounce(line):
        return (l - line <= 0.25 * atr) & (c > line) & _held_above(c, line)

    above3 = (c > x["avwap_hi"]) & (c > x["avwap_lo"]) & (c > x["avwap_sh"])
    sq5 = x["bb_squeeze"].fillna(False).astype(bool).rolling(5).max().fillna(0).astype(bool)
    k, d = x["stoch_k"], x["stoch_d"]
    out = {
        "AVWAP reclaim 52wHi": _cross_up(c, x["avwap_hi"]) & (x["avwap_hi_age"] >= 20),
        "AVWAP reclaim SwingHi": _cross_up(c, x["avwap_sh"]) & (x["avwap_sh_age"] >= SWING_MIN),
        "AVWAP bounce 52wLo": a50 & bounce(x["avwap_lo"]) & (x["avwap_lo_age"] >= 40),
        "AVWAP bounce SwingLo": a200 & bounce(x["avwap_sl"]) & (x["avwap_sl_age"] >= SWING_MIN),
        "AVWAP all above": above3 & ~above3.shift(1, fill_value=True),
        "MACD cross<0 @200": _cross_up(x["macd"], x["macd_sig"]) & (x["macd"] < 0) & a200,
        "ADX pullback": (x["adx"] >= 25) & (x["pdi"] > x["ndi"]) & a50 & x["rsi"].between(40, 50),
        "Supertrend flip": (x["st_dir"] == 1) & (x["st_dir"].shift(1) == -1),
        "Supertrend flip@200": (x["st_dir"] == 1) & (x["st_dir"].shift(1) == -1) & a200,
        "BB squeeze breakout": sq5 & _cross_up(c, x["bb_up"]),
        "Stoch<20 @200": _cross_up(k, d) & (k.shift(1) < 20) & a200,
    }
    return {n: v.fillna(False).astype(bool) for n, v in out.items()}


SWING_MIN = 15  # swing anchor at least 15 bars old (10 of them are confirmation)


def simulate(a, i, exit_name):
    """a: dict of numpy arrays. Signal at bar i, enter at i+1 open. Returns (R, days) or None."""
    n = len(a["c"])
    if i + 1 >= n:
        return None
    entry = a["o"][i + 1]
    atr = a["atr"][i]
    stop = a["c"][i] - 2 * atr
    if not (atr > 0) or not (entry > stop):
        return None
    risk = entry - stop
    if risk < MIN_RISK_ATR * atr:  # opened almost on the stop: R would be meaningless
        return None
    cost_r = entry * COST / risk
    if exit_name in ("2R/20d", "3R/40d"):
        mult, hold = (2, 20) if exit_name == "2R/20d" else (3, 40)
        target = entry + mult * risk
        for j in range(i + 1, min(i + 1 + hold, n)):
            o, h, l = a["o"][j], a["h"][j], a["l"][j]
            if j > i + 1 and o <= stop:
                return (o - entry) / risk - cost_r, j - i
            if j > i + 1 and o >= target:
                return (o - entry) / risk - cost_r, j - i
            if l <= stop:
                return -1 - cost_r, j - i
            if h >= target:
                return mult - cost_r, j - i
        j = min(i + hold, n - 1)
        return (a["c"][j] - entry) / risk - cost_r, j - i
    if exit_name == "trail20":
        for j in range(i + 1, min(i + 61, n)):
            o, l, c = a["o"][j], a["l"][j], a["c"][j]
            if j > i + 1 and o <= stop:
                return (o - entry) / risk - cost_r, j - i
            if l <= stop:
                return -1 - cost_r, j - i
            if j > i + 1 and c < a["dma20"][j]:
                return (c - entry) / risk - cost_r, j - i
        j = min(i + 60, n - 1)
        return (a["c"][j] - entry) / risk - cost_r, j - i
    # chandelier: 3×ATR (at entry) below the highest close since entry, never below the initial stop
    trail, hi = stop, entry
    for j in range(i + 1, min(i + 61, n)):
        o, l, c = a["o"][j], a["l"][j], a["c"][j]
        if j > i + 1 and o <= trail:
            return (o - entry) / risk - cost_r, j - i
        if l <= trail:
            return (trail - entry) / risk - cost_r, j - i
        hi = max(hi, c)
        trail = max(trail, hi - 3 * atr)
    j = min(i + 60, n - 1)
    return (a["c"][j] - entry) / risk - cost_r, j - i


def stats(rs):
    if not rs:
        return {"n": 0}
    r = np.array([x[0] for x in rs])
    wins, losses = r[r > 0].sum(), -r[r <= 0].sum()
    # longest losing streak in signal order
    streak = best = 0
    for v in r:
        streak = streak + 1 if v <= 0 else 0
        best = max(best, streak)
    return {"n": int(len(r)), "avg_r": round(float(r.mean()), 3), "win": round(float((r > 0).mean() * 100), 1),
            "pf": round(float(wins / losses), 2) if losses > 0 else None,
            "days": round(float(np.mean([x[1] for x in rs])), 1), "max_loss_streak": int(best),
            "big_win_pct": round(float((r >= 3).mean() * 100), 1),
            "med_r": round(float(np.median(r)), 3), "max_r": round(float(r.max()), 2)}


def main():
    now = datetime.now(IST)
    universe = load_universe()
    tickers = sorted(universe)
    print(f"Variant backtest — {now:%d %b %Y %H:%M IST} — {len(tickers)} stocks")

    nifty = yf.download("^NSEI", period=f"{YEARS}y", interval="1d", auto_adjust=True, progress=False)
    if hasattr(nifty.columns, "levels"):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty = nifty.dropna(subset=["Close"])
    nc = nifty["Close"]
    n50, n200 = nc.rolling(50).mean(), nc.rolling(200).mean()
    risk_off = (nc < n50) & (nc < n200)
    n_ret21, n_ret63 = nc / nc.shift(21) - 1, nc / nc.shift(63) - 1

    # pass 1: download + indicators
    frames, failed = {}, []
    for k in range(0, len(tickers), 40):
        batch = tickers[k:k + 40]
        raw = download([t + ".NS" for t in batch])
        for t in batch:
            try:
                df = raw[t + ".NS"].dropna(subset=["Open", "High", "Low", "Close"])
                if len(df) < 300:
                    raise ValueError("short history")
                fx = prep(df)
                fx.attrs["pat"] = candles.patterns(df, fx["atr"])
                frames[t] = fx
            except Exception as e:  # noqa: BLE001
                failed.append(t)
                print(f"  ✗ {t}: {e}")
        print(f"  downloaded {min(k + 40, len(tickers))}/{len(tickers)}")

    # sector 1-month relative strength (median stock vs Nifty), per date
    r21 = pd.DataFrame({t: x["ret21"] for t, x in frames.items()})
    sec_rs1 = {}
    for sec in set(universe[t] for t in frames):
        cols = [t for t in frames if universe[t] == sec]
        sec_rs1[sec] = r21[cols].median(axis=1) - n_ret21.reindex(r21.index)

    # pass 2: simulate
    res = {(e, f, x): {"IS": [], "OOS": []} for e in ENTRIES for f in FILTERS for x in EXITS}
    base = {(f, x): {"IS": [], "OOS": []} for f in FILTERS for x in EXITS}
    for t, x in frames.items():
        idx = x.index
        a = {k: x[k].to_numpy(dtype=float) for k in ("o", "h", "l", "c", "atr", "dma20")}
        ent = entries(x, x.attrs["pat"])
        rs_ok = ((x["ret63"] - n_ret63.reindex(idx)) > 0).to_numpy()
        mkt_ok = (~risk_off.reindex(idx).fillna(True).astype(bool)).to_numpy()
        sec_ok = (sec_rs1[universe[t]].reindex(idx) >= 0).to_numpy()
        filt = {"none": np.ones(len(idx), bool), "rs": rs_ok, "mkt": mkt_ok, "sector": sec_ok,
                "all3": rs_ok & mkt_ok & sec_ok}
        valid = (x["dma200"].notna() & x["atr"].notna()).to_numpy()
        period = np.where(idx < SPLIT, "IS", "OOS")
        for xn in EXITS:
            cache = {}
            def sim(i):
                if i not in cache:
                    cache[i] = simulate(a, i, xn)
                return cache[i]
            for fn, fmask in filt.items():
                # random-entry baseline with the same filter and exit
                for i in range(200, len(idx) - 1, BASE_EVERY):
                    if valid[i] and fmask[i]:
                        r = sim(i)
                        if r:
                            base[(fn, xn)][period[i]].append(r)
                for en, emask in ent.items():
                    busy = -1
                    for i in np.flatnonzero(emask & fmask):
                        if i <= busy or i < 200:
                            continue
                        r = sim(i)
                        if r:
                            res[(en, fn, xn)][period[i]].append(r)
                            busy = i + r[1]

    rows = []
    for (en, fn, xn), d in res.items():
        IS, OOS = stats(d["IS"]), stats(d["OOS"])
        bIS, bOOS = stats(base[(fn, xn)]["IS"]), stats(base[(fn, xn)]["OOS"])
        allr = stats(d["IS"] + d["OOS"])
        e_is = round(IS["avg_r"] - bIS["avg_r"], 3) if IS["n"] and bIS["n"] else None
        e_oos = round(OOS["avg_r"] - bOOS["avg_r"], 3) if OOS["n"] and bOOS["n"] else None
        enough = IS["n"] >= 100 and OOS["n"] >= 40
        robust = bool(enough and e_is is not None and e_oos is not None and e_is >= 0.05 and e_oos >= 0.05
                      and IS["avg_r"] > 0.05 and OOS["avg_r"] > 0.05)
        rows.append({"entry": en, "filter": fn, "exit": xn, "all": allr, "is": IS, "oos": OOS,
                     "base_is": bIS.get("avg_r"), "base_oos": bOOS.get("avg_r"),
                     "edge_is": e_is, "edge_oos": e_oos, "enough": enough, "robust": robust,
                     "score": round(min(e_is, e_oos), 3) if enough and e_is is not None and e_oos is not None else None})
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))

    out = {"updated_at_readable": now.strftime("%d %b %Y %H:%M IST"),
           "split": "in-sample before 2025, out-of-sample 2025–2026",
           "cost_round_trip_pct": COST * 100, "entries": ENTRIES, "filters": FILTERS, "exits": EXITS,
           "baseline": {f"{f}|{x}": {"is": stats(v["IS"]), "oos": stats(v["OOS"])} for (f, x), v in base.items()},
           "variants": rows, "failed": failed}
    with open("variants.json", "w") as f:
        json.dump(out, f, separators=(",", ":"))

    print("\nTop 20 by worst-period edge (avg R minus random entry with same filter+exit):")
    print(f"{'entry':14} {'filter':7} {'exit':8} {'IS n':>6} {'IS R':>7} {'OOS n':>6} {'OOS R':>7} {'edgeIS':>7} {'edgeOOS':>8} robust")
    for r in rows[:20]:
        print(f"{r['entry']:14} {r['filter']:7} {r['exit']:8} {r['is']['n']:>6} {r['is'].get('avg_r', 0):>7} "
              f"{r['oos']['n']:>6} {r['oos'].get('avg_r', 0):>7} {str(r['edge_is']):>7} {str(r['edge_oos']):>8} {r['robust']}")
    print(f"\n✓ variants.json — {sum(r['robust'] for r in rows)} robust variants, {len(failed)} failed tickers")


if __name__ == "__main__":
    main()

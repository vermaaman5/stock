"""
backtest_ha.py — anchored VWAP from large Heikin Ashi candles.

Method (Aman's TradingView approach, made mechanical):
  1. Convert daily candles to Heikin Ashi:
       HA close = (O+H+L+C)/4, HA open = (prev HA open + prev HA close)/2
  2. A "large" HA candle = HA body at least K × the average HA body of the
     previous 20 days (K = 1.5, 2, 2.5 tested). Green = bullish anchor,
     red = bearish anchor.
  3. AVWAP of the typical price (H+L+C)/3, starting at the most recent large
     candle (bull and bear tracked separately). Only past bars are used.

Entries (signal on the close, buy next day's open):
  Bounce        latest large GREEN candle ≥ 3 days old; today's low tags its
                AVWAP (within 0.25 ATR) and closes above it; closed above it the
                3 days before (a pullback into support, not a cross)
  Bounce+HA     Bounce, and today's HA candle is green
  Reclaim       close crosses above the AVWAP of the latest large RED candle
                (≥ 3 days old): sellers from that day back to breakeven
  Above both    first close above both the bull and the bear AVWAP

Stops:
  atr     2 × ATR below the signal close (same as the dashboard)
  avwap   0.25 × ATR below the AVWAP line the entry uses — the way an AVWAP
          trader would place it — but never closer than 0.5 ATR below entry
Exits: 3R target / 40 days, 2R / 20 days, or a 3×ATR chandelier trail (60 days).

Every variant is compared with RANDOM entries (every 7th bar) that use the
same stop type, exit and filter in the same period. For the avwap stop the
random entries must also be above the bull AVWAP, so the stop is comparable.
"Robust" = beats that baseline by ≥ 0.05R both before 2025 and in 2025–26,
with enough trades, and is profitable in both. Writes ha.json.
"""

import json
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

import backtest_variants as bv
import indicators

KS = (1.5, 2.0, 2.5)
ENTRIES = ("Bounce", "Bounce+HA", "Reclaim", "Above both",
           "Oversold", "Oversold+AV", "MACD turn", "MACD turn+AV")
FILTERS = ("none", "mkt", "a200")
STOPS = ("atr", "avwap")
EXITS = ("3R/40d", "2R/20d", "chand3")
MIN_AGE = 3
BASE_EVERY = 7
IST = timezone(timedelta(hours=5, minutes=30))


def heikin_ashi(o, h, l, c):
    hc = (o + h + l + c) / 4
    ho = np.empty_like(hc)
    ho[0] = (o[0] + c[0]) / 2
    for i in range(1, len(hc)):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    return ho, hc


def last_index(mask):
    out = np.full(len(mask), -1)
    last = -1
    for i, m in enumerate(mask):
        if m:
            last = i
        out[i] = last
    return out


def ha_frame(df, x, k):
    o, h, l, c = (np.array(df[s], dtype=float) for s in ("Open", "High", "Low", "Close"))
    v = np.nan_to_num(np.array(df["Volume"], dtype=float), nan=0.0)
    ho, hc = heikin_ashi(o, h, l, c)
    body = hc - ho
    avg = pd.Series(np.abs(body)).rolling(20).mean().shift(1).to_numpy()
    large = np.abs(body) >= k * avg
    tp = (h + l + c) / 3
    a_bull, a_bear = last_index(large & (body > 0)), last_index(large & (body < 0))
    idx = np.arange(len(c))
    return {
        "bull": indicators._avwap(tp, v, a_bull), "bear": indicators._avwap(tp, v, a_bear),
        "bull_age": np.where(a_bull >= 0, idx - a_bull, -1), "bear_age": np.where(a_bear >= 0, idx - a_bear, -1),
        "ha_green": body > 0,
    }


def entries(x, f, rs_ok):
    c, l, atr = x["c"].to_numpy(), x["l"].to_numpy(), x["atr"].to_numpy()
    bull, bear = f["bull"], f["bear"]
    n = len(c)
    above = c > bull
    held = np.zeros(n, bool)
    for i in range(MIN_AGE, n):
        held[i] = above[i - MIN_AGE:i].all()
    with np.errstate(invalid="ignore"):
        bounce = (f["bull_age"] >= MIN_AGE) & (l - bull <= 0.25 * atr) & above & held
        prev_below = np.concatenate([[False], c[:-1] <= bear[:-1]])
        reclaim = (f["bear_age"] >= MIN_AGE) & (c > bear) & prev_below
        both = (c > bull) & (c > bear)
    both_new = both & ~np.concatenate([[True], both[:-1]])
    # the dashboard's two buy setups, alone and with "above both HA AVWAPs" as a filter
    a200 = c > x["dma200"].to_numpy()
    oversold = a200 & (x["rsi"].to_numpy() < 35)
    m, ms = x["macd"].to_numpy(), x["macd_sig"].to_numpy()
    turn = np.concatenate([[False], (m[1:] > ms[1:]) & (m[:-1] <= ms[:-1])]) & (m < 0) & a200 & rs_ok
    return {
        "Bounce": (bounce, bull),
        "Bounce+HA": (bounce & f["ha_green"], bull),
        "Reclaim": (reclaim, bear),
        "Above both": (both_new, bull),
        "Oversold": (oversold, bull),
        "Oversold+AV": (oversold & both, bull),
        "MACD turn": (turn, bull),
        "MACD turn+AV": (turn & both, bull),
    }


def simulate(a, i, stop_kind, line, exit_name):
    n = len(a["c"])
    if i + 1 >= n:
        return None
    atr, entry = a["atr"][i], a["o"][i + 1]
    if not (atr > 0):
        return None
    if stop_kind == "atr":
        stop = a["c"][i] - 2 * atr
    else:
        if not (line[i] > 0):
            return None
        stop = min(line[i] - 0.25 * atr, entry - 0.5 * atr)
    if not (entry > stop) or entry - stop < 0.5 * atr:
        return None
    risk = entry - stop
    cost_r = entry * bv.COST / risk
    if exit_name in ("3R/40d", "2R/20d"):
        mult, hold = (3, 40) if exit_name == "3R/40d" else (2, 20)
        target = entry + mult * risk
        for j in range(i + 1, min(i + 1 + hold, n)):
            o, h, l = a["o"][j], a["h"][j], a["l"][j]
            if j > i + 1 and (o <= stop or o >= target):
                return (o - entry) / risk - cost_r, j - i
            if l <= stop:
                return -1 - cost_r, j - i
            if h >= target:
                return mult - cost_r, j - i
        j = min(i + hold, n - 1)
        return (a["c"][j] - entry) / risk - cost_r, j - i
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


def main():
    now = datetime.now(IST)
    universe = bv.load_universe()
    tickers = sorted(universe)
    print(f"Heikin Ashi AVWAP backtest — {now:%d %b %Y %H:%M IST} — {len(tickers)} stocks")
    nifty = yf.download("^NSEI", period=f"{bv.YEARS}y", interval="1d", auto_adjust=True, progress=False)
    if hasattr(nifty.columns, "levels"):
        nifty.columns = nifty.columns.get_level_values(0)
    nc = nifty.dropna(subset=["Close"])["Close"]
    risk_off = (nc < nc.rolling(50).mean()) & (nc < nc.rolling(200).mean())
    n_ret63 = nc / nc.shift(63) - 1

    keys = [(k, e, fl, s, ex) for k in KS for e in ENTRIES for fl in FILTERS for s in STOPS for ex in EXITS]
    res = {key: {"IS": [], "OOS": []} for key in keys}
    base = {(k, fl, s, ex): {"IS": [], "OOS": []} for k in KS for fl in FILTERS for s in STOPS for ex in EXITS}
    failed = []
    for b in range(0, len(tickers), 40):
        batch = tickers[b:b + 40]
        raw = bv.download([t + ".NS" for t in batch])
        for t in batch:
            try:
                df = raw[t + ".NS"].dropna(subset=["Open", "High", "Low", "Close"])
                if len(df) < 300:
                    raise ValueError("short history")
                x = bv.prep(df)
                a = {c: x[c].to_numpy(dtype=float) for c in ("o", "h", "l", "c", "atr")}
                valid = (x["dma200"].notna() & x["atr"].notna()).to_numpy()
                period = np.where(x.index < bv.SPLIT, "IS", "OOS")
                filt = {"none": np.ones(len(x), bool),
                        "mkt": (~risk_off.reindex(x.index).fillna(True).astype(bool)).to_numpy(),
                        "a200": (x["c"] > x["dma200"]).to_numpy()}
                for k in KS:
                    f = ha_frame(df, x, k)
                    ent = entries(x, f, ((x["ret63"] - n_ret63.reindex(x.index)) > 0).to_numpy())
                    for fl, fm in filt.items():
                        for s in STOPS:
                            for ex in EXITS:
                                # random baseline with the same filter, stop and exit
                                for i in range(200, len(x) - 1, BASE_EVERY):
                                    if valid[i] and fm[i] and (s == "atr" or a["c"][i] > f["bull"][i]):
                                        r = simulate(a, i, s, f["bull"], ex)
                                        if r:
                                            base[(k, fl, s, ex)][period[i]].append(r)
                                for e, (mask, line) in ent.items():
                                    busy = -1
                                    for i in np.flatnonzero(mask & fm & valid):
                                        if i <= busy or i < 200:
                                            continue
                                        r = simulate(a, i, s, line, ex)
                                        if r:
                                            res[(k, e, fl, s, ex)][period[i]].append(r)
                                            busy = i + r[1]
            except Exception as err:  # noqa: BLE001
                failed.append(t)
                print(f"  ✗ {t}: {err}")
        print(f"  … {min(b + 40, len(tickers))}/{len(tickers)}")

    rows = []
    for (k, e, fl, s, ex), d in res.items():
        IS, OOS = bv.stats(d["IS"]), bv.stats(d["OOS"])
        bb = base[(k, fl, s, ex)]
        bIS, bOOS = bv.stats(bb["IS"]), bv.stats(bb["OOS"])
        e_is = round(IS["avg_r"] - bIS["avg_r"], 3) if IS["n"] and bIS["n"] else None
        e_oos = round(OOS["avg_r"] - bOOS["avg_r"], 3) if OOS["n"] and bOOS["n"] else None
        enough = IS["n"] >= 100 and OOS["n"] >= 40
        robust = bool(enough and e_is is not None and e_oos is not None and e_is >= 0.05 and e_oos >= 0.05
                      and IS["avg_r"] > 0.05 and OOS["avg_r"] > 0.05)
        rows.append({"k": k, "entry": e, "filter": fl, "stop": s, "exit": ex, "is": IS, "oos": OOS,
                     "base_is": bIS.get("avg_r"), "base_oos": bOOS.get("avg_r"), "edge_is": e_is, "edge_oos": e_oos,
                     "enough": enough, "robust": robust,
                     "score": round(min(e_is, e_oos), 3) if enough and e_is is not None and e_oos is not None else None})
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))
    with open("ha.json", "w") as fh:
        json.dump({"updated_at_readable": now.strftime("%d %b %Y %H:%M IST"), "variants": rows,
                   "baseline": {f"{k}|{fl}|{s}|{ex}": {"is": bv.stats(v["IS"]), "oos": bv.stats(v["OOS"])}
                                for (k, fl, s, ex), v in base.items()},
                   "failed": failed}, fh, separators=(",", ":"))
    print(f"\n{'K':>4} {'entry':11} {'filt':5} {'stop':6} {'exit':7} {'IS n':>5} {'IS R':>6} {'OOS n':>5} {'OOS R':>6} {'eIS':>6} {'eOOS':>6}")
    for r in rows[:25]:
        print(f"{r['k']:>4} {r['entry']:13} {r['filter']:5} {r['stop']:6} {r['exit']:7} {r['is']['n']:>5} {r['is'].get('avg_r', 0):>6} "
              f"{r['oos']['n']:>5} {r['oos'].get('avg_r', 0):>6} {str(r['edge_is']):>6} {str(r['edge_oos']):>6} {r['robust']}")
    print(f"✓ ha.json — {sum(r['robust'] for r in rows)} robust of {len(rows)}, {len(failed)} failed")


if __name__ == "__main__":
    main()

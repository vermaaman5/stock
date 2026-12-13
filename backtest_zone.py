"""
backtest_zone.py — AVWAP support REGIONS from several Heikin Ashi anchors.

Aman's method, made mechanical:
  - Daily candles → Heikin Ashi. Over the past 3 years (756 bars), pick up to
    5 anchors: the most prominent HA candles = largest body relative to the
    average HA body of the 20 days before (≥ 1.5×), at least 20 bars apart,
    green or red. (Stands in for "picked by eye".) Anchors must be ≥ 3 bars old.
  - Each anchor gives an AVWAP line of the typical price (H+L+C)/3. Together
    the 4–5 lines form support/resistance regions; price "takes support" from a
    region, not a single line.

Entries (signal on the close, buy next day's open):
  Region bounce      today's low reaches into the lines (a line between
                     low − 0.25 ATR and low + 0.75 ATR) and the close is above
                     every touched line; the 3 prior closes were above them too
  Region bounce x2   same, but at least 2 lines within 1 ATR of each other there
  Above all          first close above all the lines (needs ≥ 3 lines)
  MACD turn          dashboard rule (cross up below zero, > 200 DMA, beating Nifty 3M)
  MACD+region        MACD turn with ≥ 2 lines within 2 ATR below the close
  MACD+above all     MACD turn with the close above all lines
  MACD+majority      MACD turn with the close above most lines

Stops:
  atr     2 × ATR below the signal close
  region  0.5 ATR below the lowest line within 2 ATR under the close (the
          bottom of the support region); trade skipped if that risks more
          than 4 ATR; never closer than 0.5 ATR
Exits: 3R / 40 days, or 3×ATR chandelier trail (60 days).
Random entries (every 7th bar) with the same filter/stop/exit are the baseline;
for the region stop they must also have a line within 2 ATR below the close.
Writes zone.json.
"""

import json
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

import backtest_variants as bv
from backtest_ha import heikin_ashi

LOOKBACK, N_ANCH, SPACING, MIN_RATIO, MIN_AGE = 756, 5, 20, 1.5, 3
ENTRIES = ("Region bounce", "Region bounce x2", "Above all", "MACD turn",
           "MACD+region", "MACD+above all", "MACD+majority")
FILTERS = ("none", "mkt")
STOPS = ("atr", "region")
EXITS = ("3R/40d", "chand3")
BASE_EVERY = 7
IST = timezone(timedelta(hours=5, minutes=30))


def lines_matrix(df):
    """L[i, j] = value at bar i of the j-th AVWAP (NaN if fewer anchors). No lookahead."""
    o, h, l, c = (np.array(df[s], dtype=float) for s in ("Open", "High", "Low", "Close"))
    v = np.nan_to_num(np.array(df["Volume"], dtype=float), nan=0.0)
    ho, hc = heikin_ashi(o, h, l, c)
    body = np.abs(hc - ho)
    avg = pd.Series(body).rolling(20).mean().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(avg > 0, body / avg, np.nan)
    cand = np.flatnonzero(ratio >= MIN_RATIO)
    tp = (h + l + c) / 3
    pv = np.concatenate([[0.0], np.cumsum(tp * v)])
    cv = np.concatenate([[0.0], np.cumsum(v)])
    n = len(c)
    L = np.full((n, N_ANCH), np.nan)
    prev_key = None
    chosen = []
    for i in range(n):
        lo, hi = i - LOOKBACK, i - MIN_AGE
        win = cand[(cand > lo) & (cand <= hi)]
        key = (win[0], win[-1], len(win)) if len(win) else None
        if key != prev_key:  # re-pick only when the candidate set changes
            prev_key = key
            chosen = []
            for k in win[np.argsort(-ratio[win], kind="stable")]:
                if all(abs(k - q) >= SPACING for q in chosen):
                    chosen.append(k)
                    if len(chosen) == N_ANCH:
                        break
        for j, a in enumerate(chosen):
            den = cv[i + 1] - cv[a]
            if den > 0:
                L[i, j] = (pv[i + 1] - pv[a]) / den
    return L


def signals(x, L, rs_ok):
    c, l, atr = x["c"].to_numpy(), x["l"].to_numpy(), x["atr"].to_numpy()
    n = len(c)
    cnt = (~np.isnan(L)).sum(axis=1)
    with np.errstate(invalid="ignore"):
        lo_b, hi_b = (l - 0.25 * atr)[:, None], (l + 0.75 * atr)[:, None]
        touched = (L >= lo_b) & (L <= hi_b) & (L < c[:, None])
        ntouch = touched.sum(axis=1)
        top = np.where(touched, L, -np.inf).max(axis=1)
        held = np.zeros(n, bool)
        for i in range(3, n):
            held[i] = ntouch[i] > 0 and (c[i - 3:i] > top[i]).all()
        # confluence: another line within 1 ATR of a touched line
        x2 = np.zeros(n, bool)
        for i in np.flatnonzero(ntouch > 0):
            vals = L[i][~np.isnan(L[i])]
            for t in L[i][touched[i]]:
                if (np.abs(vals - t) <= atr[i]).sum() >= 2:
                    x2[i] = True
                    break
        below = (L < c[:, None]).sum(axis=1)
        above_all = (cnt >= 3) & (below == cnt)
        near2 = ((L < c[:, None]) & (L >= (c - 2 * atr)[:, None])).sum(axis=1)
        region_low = np.where((L < c[:, None]) & (L >= (c - 2 * atr)[:, None]), L, np.inf).min(axis=1)
    region_low[np.isinf(region_low)] = np.nan
    bounce = (ntouch > 0) & held
    a200 = c > x["dma200"].to_numpy()
    m, ms = x["macd"].to_numpy(), x["macd_sig"].to_numpy()
    turn = np.concatenate([[False], (m[1:] > ms[1:]) & (m[:-1] <= ms[:-1])]) & (m < 0) & a200 & rs_ok
    ent = {
        "Region bounce": bounce,
        "Region bounce x2": bounce & x2,
        "Above all": above_all & ~np.concatenate([[True], above_all[:-1]]),
        "MACD turn": turn,
        "MACD+region": turn & (near2 >= 2),
        "MACD+above all": turn & above_all,
        "MACD+majority": turn & (cnt >= 3) & (below * 2 > cnt),
    }
    return ent, region_low


def simulate(a, i, stop, exit_name):
    n = len(a["c"])
    if i + 1 >= n:
        return None
    atr, entry = a["atr"][i], a["o"][i + 1]
    if not (atr > 0) or not (stop == stop):
        return None
    stop = min(stop, entry - 0.5 * atr)
    risk = entry - stop
    if risk > 4 * atr:
        return None
    cost_r = entry * bv.COST / risk
    if exit_name == "3R/40d":
        target = entry + 3 * risk
        for j in range(i + 1, min(i + 41, n)):
            o, h, l = a["o"][j], a["h"][j], a["l"][j]
            if j > i + 1 and (o <= stop or o >= target):
                return (o - entry) / risk - cost_r, j - i
            if l <= stop:
                return -1 - cost_r, j - i
            if h >= target:
                return 3 - cost_r, j - i
        j = min(i + 40, n - 1)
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
    print(f"AVWAP region backtest — {now:%d %b %Y %H:%M IST} — {len(tickers)} stocks")
    nifty = yf.download("^NSEI", period=f"{bv.YEARS}y", interval="1d", auto_adjust=True, progress=False)
    if hasattr(nifty.columns, "levels"):
        nifty.columns = nifty.columns.get_level_values(0)
    nc = nifty.dropna(subset=["Close"])["Close"]
    risk_off = (nc < nc.rolling(50).mean()) & (nc < nc.rolling(200).mean())
    n_ret63 = nc / nc.shift(63) - 1

    res = {(e, f, s, x): {"IS": [], "OOS": []} for e in ENTRIES for f in FILTERS for s in STOPS for x in EXITS}
    base = {(f, s, x): {"IS": [], "OOS": []} for f in FILTERS for s in STOPS for x in EXITS}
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
                L = lines_matrix(df)
                rs_ok = ((x["ret63"] - n_ret63.reindex(x.index)) > 0).to_numpy()
                ent, region_low = signals(x, L, rs_ok)
                a = {k: x[k].to_numpy(dtype=float) for k in ("o", "h", "l", "c", "atr")}
                valid = (x["dma200"].notna() & x["atr"].notna()).to_numpy()
                period = np.where(x.index < bv.SPLIT, "IS", "OOS")
                filt = {"none": np.ones(len(x), bool),
                        "mkt": (~risk_off.reindex(x.index).fillna(True).astype(bool)).to_numpy()}
                stops = {"atr": a["c"] - 2 * a["atr"], "region": region_low - 0.5 * a["atr"]}
                for f, fm in filt.items():
                    for s, sv in stops.items():
                        for ex in EXITS:
                            for i in range(260, len(x) - 1, BASE_EVERY):
                                if valid[i] and fm[i]:
                                    r = simulate(a, i, sv[i], ex)
                                    if r:
                                        base[(f, s, ex)][period[i]].append(r)
                            for e, mask in ent.items():
                                busy = -1
                                for i in np.flatnonzero(mask & fm & valid):
                                    if i <= busy or i < 260:
                                        continue
                                    r = simulate(a, i, sv[i], ex)
                                    if r:
                                        res[(e, f, s, ex)][period[i]].append(r)
                                        busy = i + r[1]
            except Exception as err:  # noqa: BLE001
                failed.append(t)
                print(f"  ✗ {t}: {err}")
        print(f"  … {min(b + 40, len(tickers))}/{len(tickers)}")

    rows = []
    for (e, f, s, ex), d in res.items():
        IS, OOS = bv.stats(d["IS"]), bv.stats(d["OOS"])
        bb = base[(f, s, ex)]
        bIS, bOOS = bv.stats(bb["IS"]), bv.stats(bb["OOS"])
        e_is = round(IS["avg_r"] - bIS["avg_r"], 3) if IS["n"] and bIS["n"] else None
        e_oos = round(OOS["avg_r"] - bOOS["avg_r"], 3) if OOS["n"] and bOOS["n"] else None
        enough = IS["n"] >= 100 and OOS["n"] >= 40
        robust = bool(enough and e_is is not None and e_oos is not None and e_is >= 0.05 and e_oos >= 0.05
                      and IS["avg_r"] > 0.05 and OOS["avg_r"] > 0.05)
        rows.append({"entry": e, "filter": f, "stop": s, "exit": ex, "is": IS, "oos": OOS,
                     "base_is": bIS.get("avg_r"), "base_oos": bOOS.get("avg_r"), "edge_is": e_is, "edge_oos": e_oos,
                     "enough": enough, "robust": robust,
                     "score": round(min(e_is, e_oos), 3) if enough and e_is is not None and e_oos is not None else None})
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))
    with open("zone.json", "w") as fh:
        json.dump({"updated_at_readable": now.strftime("%d %b %Y %H:%M IST"), "variants": rows, "failed": failed}, fh,
                  separators=(",", ":"))
    for r in rows:
        print(f"{r['entry']:17} {r['filter']:5} {r['stop']:6} {r['exit']:7} IS {r['is']['n']:>5} {r['is'].get('avg_r', 0):>6} "
              f"OOS {r['oos']['n']:>5} {r['oos'].get('avg_r', 0):>6} edge {r['edge_is']} / {r['edge_oos']} {r['robust']}")
    print(f"✓ zone.json — {sum(r['robust'] for r in rows)} robust of {len(rows)}, {len(failed)} failed")


if __name__ == "__main__":
    main()

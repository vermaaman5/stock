"""
backtest.py — weekly track record for the dashboard (backtest.json).

Buy setups (same rules as the Technicals page):
  Oversold        above 200 DMA, RSI < 35                       ← the one that passed the variant test
  Pullback        uptrend, near 20/50 DMA, RSI 38–55             (watch)
  Breakout        close > 20-day high on 1.5× volume             (info)
  MACD turn       MACD crosses above signal below zero, above 200 DMA, stock beating Nifty over 3M
                  ← passed the variant test in both periods (Dec 2026)
  Hammer, Hammer ✓ (confirmed next day), Bullish engulfing       (candles, see candles.py)

Exit for every setup (the variant test's winner):
  next day's open → stop 2×ATR below the signal close → target 3R → exit after 40 days.
  0.25% round-trip cost. Results in R (multiples of the amount risked).
"Tradable" = trades taken when the market was NOT red (Nifty below both its 50 and 200 DMA),
which is how the dashboard tells you to trade.

Bearish candles are tested as EXIT WARNINGS: after a Hanging man / Shooting star /
Bearish engulfing, does the stock do worse over the next 10 days than on a normal day?
"""

import json
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

import candles
import indicators as ind

YEARS = 5
TARGET_R, MAX_HOLD = 3, 40
COST = 0.0025
BASELINE_EVERY = 10
SPLIT = pd.Timestamp("2025-01-01")
SETUPS = ["Oversold", "MACD turn", "Pullback", "Breakout", "Hammer", "Hammer ✓", "Bullish engulfing"]
BEARS = {"hanging_man": "Hanging man", "shooting_star": "Shooting star", "bear_engulf": "Bearish engulfing"}
IST = timezone(timedelta(hours=5, minutes=30))


def load_tickers():
    with open("stocks.json") as f:
        stocks = json.load(f)
    return {s["ticker"].strip().upper(): s.get("sector", "Other") for s in stocks if s.get("ticker")}


def indicators(df):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    out = pd.DataFrame(index=df.index)
    out["c"], out["o"], out["h"], out["l"] = c, df["Open"], h, l
    out["dma20"], out["dma50"], out["dma200"] = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    out["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["hi20"] = h.shift(1).rolling(20).max()
    out["vr"] = v / v.shift(1).rolling(20).mean().replace(0, np.nan)
    out["ret63"] = c / c.shift(63) - 1
    ind.add(df, out)
    return out


def signals(x, p, n_ret63):
    c = x["c"]
    m, ms = x["macd"], x["macd_sig"]
    rs_ok = (x["ret63"] - n_ret63.reindex(x.index)) > 0
    d20, d50 = (c / x["dma20"] - 1) * 100, (c / x["dma50"] - 1) * 100
    up = (c > x["dma50"]) & (x["dma50"] > x["dma200"])
    s = {
        "Oversold": (c > x["dma200"]) & (x["rsi"] < 35),
        "MACD turn": (m > ms) & (m.shift(1) <= ms.shift(1)) & (m < 0) & (c > x["dma200"]) & rs_ok,
        "Pullback": up & x["rsi"].between(38, 55) & ((d20.abs() <= 2.5) | (d50.abs() <= 2.5)),
        "Breakout": (c > x["hi20"]) & (x["vr"] >= 1.5) & (c > x["dma50"]),
        "Hammer": p["hammer"],
        "Hammer ✓": p["hammer_conf"],
        "Bullish engulfing": p["bull_engulf"],
    }
    valid = x["dma200"].notna() & x["atr"].notna()
    return {k: (v & valid).to_numpy(dtype=bool) for k, v in s.items()}


def simulate(x, i):
    n = len(x)
    if i + 1 >= n:
        return None
    sig_c, atr = x["c"].iat[i], x["atr"].iat[i]
    if not (atr > 0):
        return None
    entry = x["o"].iat[i + 1]
    stop = sig_c - 2 * atr
    if not (entry > stop):
        return None
    risk = entry - stop
    if risk < 0.5 * atr:  # opened almost on the stop: R would be meaningless
        return None
    target = entry + TARGET_R * risk
    cost_r = entry * COST / risk
    for j in range(i + 1, min(i + 1 + MAX_HOLD, n)):
        o, h, l = x["o"].iat[j], x["h"].iat[j], x["l"].iat[j]
        if j > i + 1 and o <= stop:
            return ((o - entry) / risk - cost_r, j - i, "stop")
        if j > i + 1 and o >= target:
            return ((o - entry) / risk - cost_r, j - i, "target")
        if l <= stop:
            return (-1 - cost_r, j - i, "stop")
        if h >= target:
            return (TARGET_R - cost_r, j - i, "target")
    j = min(i + MAX_HOLD, n - 1)
    if j <= i:
        return None
    return ((x["c"].iat[j] - entry) / risk - cost_r, j - i, "time")


def regime_series(nifty):
    c = nifty["Close"]
    d50, d200 = c.rolling(50).mean(), c.rolling(200).mean()
    r = pd.Series("mixed", index=nifty.index)
    r[(c > d50) & (c > d200)] = "risk_on"
    r[(c < d50) & (c < d200)] = "risk_off"
    r[d200.isna()] = None
    return r


def summarise(trades):
    if not trades:
        return {"trades": 0}
    R = np.array([t["r"] for t in trades])
    wins, losses = R[R > 0], R[R <= 0]
    streak = best = 0
    for v in R:
        streak = streak + 1 if v <= 0 else 0
        best = max(best, streak)
    return {
        "trades": int(len(R)),
        "win_rate": round(float((R > 0).mean() * 100), 1),
        "avg_r": round(float(R.mean()), 3),
        "avg_win_r": round(float(wins.mean()), 2) if len(wins) else None,
        "avg_loss_r": round(float(losses.mean()), 2) if len(losses) else None,
        "profit_factor": round(float(wins.sum() / -losses.sum()), 2) if losses.sum() < 0 else None,
        "target_pct": round(sum(t["out"] == "target" for t in trades) / len(R) * 100, 1),
        "stop_pct": round(sum(t["out"] == "stop" for t in trades) / len(R) * 100, 1),
        "avg_days": round(float(np.mean([t["days"] for t in trades])), 1),
        "max_loss_streak": int(best),
    }


def fwd_stats(rows):
    if not rows:
        return {"n": 0}
    f = np.array([r[0] for r in rows])
    dd = np.array([r[1] for r in rows])
    return {"n": int(len(f)), "avg_fwd10": round(float(f.mean()), 2),
            "pct_up": round(float((f > 0).mean() * 100), 1),
            "pct_drop5": round(float((dd <= -5).mean() * 100), 1)}


def download(symbols):
    for attempt in (1, 2, 3):
        try:
            return yf.download(symbols, period=f"{YEARS}y", interval="1d", group_by="ticker",
                               auto_adjust=True, progress=False, threads=True)
        except Exception as e:  # noqa: BLE001
            print(f"  download attempt {attempt} failed: {e}")
            time.sleep(10 * attempt)
    return None


def main():
    now = datetime.now(IST)
    sectors = load_tickers()
    tickers = sorted(sectors)
    print(f"Backtest — {now:%d %b %Y %H:%M IST} — {len(tickers)} stocks, {YEARS}y")

    nifty = yf.download("^NSEI", period=f"{YEARS}y", interval="1d", auto_adjust=True, progress=False)
    if hasattr(nifty.columns, "levels"):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty = nifty.dropna(subset=["Close"])
    regime = regime_series(nifty)
    n_ret63 = nifty["Close"] / nifty["Close"].shift(63) - 1

    trades = {s: [] for s in SETUPS}
    baseline = []
    bear = {k: {"all": [], "conf": []} for k in BEARS}
    bear_base = []
    failed, first_date = [], None
    for k in range(0, len(tickers), 40):
        batch = tickers[k:k + 40]
        raw = download([t + ".NS" for t in batch])
        if raw is None:
            failed += batch
            continue
        for t in batch:
            try:
                df = raw[t + ".NS"].dropna(subset=["Close", "Open", "High", "Low"])
                if len(df) < 260:
                    raise ValueError("not enough history")
                x = indicators(df)
                p = candles.patterns(df, x["atr"])
                sig = signals(x, p, n_ret63)
                first_date = min(first_date or x.index[230], x.index[230])
                reg = regime.reindex(x.index, method="ffill")
                c, l = x["c"].to_numpy(), x["l"].to_numpy()
                busy = {s: -1 for s in SETUPS}
                for i in range(200, len(x) - 1):
                    for s in SETUPS:
                        if sig[s][i] and i > busy[s]:
                            res = simulate(x, i)
                            if res:
                                r, days, out = res
                                trades[s].append({"t": t, "d": x.index[i].strftime("%Y-%m-%d"), "r": r, "days": days,
                                                  "out": out, "reg": reg.iat[i], "sec": sectors[t],
                                                  "y": x.index[i].year, "oos": x.index[i] >= SPLIT})
                                busy[s] = i + days
                    if i % BASELINE_EVERY == 0:
                        res = simulate(x, i)
                        if res:
                            baseline.append({"r": res[0], "days": res[1], "out": res[2], "reg": reg.iat[i],
                                             "oos": x.index[i] >= SPLIT})
                    # bearish candles: next-10-day return and worst drop from the signal close
                    if i + 10 < len(x):
                        fwd = (c[i + 10] / c[i] - 1) * 100
                        worst = (l[i + 1:i + 11].min() / c[i] - 1) * 100
                        if i % 5 == 0:
                            bear_base.append((fwd, worst))
                        for b in BEARS:
                            if p[b].iat[i]:
                                bear[b]["all"].append((fwd, worst))
                            if p[b + "_conf"].iat[i]:
                                bear[b]["conf"].append((fwd, worst))
            except Exception as e:  # noqa: BLE001
                failed.append(t)
                print(f"  ✗ {t}: {e}")
        print(f"  … {min(k + 40, len(tickers))}/{len(tickers)}")

    tradable = lambda T: [x for x in T if x["reg"] != "risk_off"]
    out = {
        "updated_at_readable": now.strftime("%d %b %Y %H:%M IST"),
        "period": f"{first_date:%b %Y} – {now:%b %Y}" if first_date is not None else None,
        "rules": {"entry": "next day open", "stop": "2×ATR(14) below signal close",
                  "target": f"{TARGET_R}R", "max_hold_days": MAX_HOLD, "cost_round_trip_pct": COST * 100},
        "baseline": summarise(baseline),
        "baseline_tradable": summarise(tradable(baseline)),
        "baseline_recent": summarise([b for b in tradable(baseline) if b["oos"]]),
        "baseline_by_regime": {g: summarise([b for b in baseline if b["reg"] == g])
                               for g in ("risk_on", "mixed", "risk_off")},
        "setups": {},
        "bearish": {"baseline": fwd_stats(bear_base),
                    **{BEARS[b]: {"all": fwd_stats(v["all"]), "confirmed": fwd_stats(v["conf"])} for b, v in bear.items()}},
        "failed": failed,
    }
    for s in SETUPS:
        T = trades[s]
        out["setups"][s] = {
            "all": summarise(T),
            "tradable": summarise(tradable(T)),
            "recent": summarise([x for x in tradable(T) if x["oos"]]),
            "by_regime": {g: summarise([x for x in T if x["reg"] == g]) for g in ("risk_on", "mixed", "risk_off")},
            "by_year": {str(y): summarise([x for x in T if x["y"] == y]) for y in sorted({x["y"] for x in T})},
            "by_sector": {sec: summarise([x for x in T if x["sec"] == sec]) for sec in sorted({x["sec"] for x in T})},
            "last": [{"t": x["t"], "d": x["d"], "r": round(x["r"], 2), "out": x["out"]}
                     for x in sorted(T, key=lambda x: x["d"])[-15:]],
        }
    with open("backtest.json", "w") as f:
        json.dump(out, f, separators=(",", ":"))
    for s in SETUPS:
        a, r = out["setups"][s]["tradable"], out["setups"][s]["recent"]
        print(f"  {s:18} tradable {a.get('trades', 0):5} avg {a.get('avg_r')}R | 2025–26 {r.get('trades', 0):4} avg {r.get('avg_r')}R")
    b, br = out["baseline_tradable"], out["baseline_recent"]
    print(f"  {'Random entry':18} tradable {b.get('trades', 0):5} avg {b.get('avg_r')}R | 2025–26 {br.get('trades', 0):4} avg {br.get('avg_r')}R")
    print("  Bearish candles, next 10 days:", json.dumps(out["bearish"]))
    print(f"✓ backtest.json written — {len(failed)} failed")


if __name__ == "__main__":
    main()

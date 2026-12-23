"""
update_prices.py
Dynamically reads tickers from stocks.json and watchlist.json,
fetches prices via yfinance, writes prices.json.
Runs daily via GitHub Actions at 9:00 AM IST (3:30 UTC).
"""

import json
import os
import math
import numpy as np
import yfinance as yf
import candles
import indicators
from datetime import datetime, timezone, timedelta

def load_tickers_from_json():
    """Read tickers dynamically from stocks.json and watchlist.json"""
    tickers = set()
    
    # Load from stocks.json
    try:
        with open("stocks.json", "r") as f:
            stocks = json.load(f)
            for s in stocks:
                if s.get("ticker"):
                    tickers.add(s["ticker"].strip().upper())
        print(f"  Loaded {len(tickers)} tickers from stocks.json")
    except FileNotFoundError:
        print("  stocks.json not found — using fallback list")
    except Exception as e:
        print(f"  Error reading stocks.json: {e}")

    # Load from watchlist.json
    try:
        with open("watchlist.json", "r") as f:
            watchlist = json.load(f)
            before = len(tickers)
            for w in watchlist:
                if w.get("ticker"):
                    tickers.add(w["ticker"].strip().upper())
            print(f"  Added {len(tickers)-before} tickers from watchlist.json")
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"  Error reading watchlist.json: {e}")

    # Fallback if no files found
    if not tickers:
        print("  Using fallback ticker list")
        tickers = {
            "NTPC","POWERGRID","COALINDIA","TATAPOWER","RELIANCE","HDFCBANK",
            "ICICIBANK","SBIN","INFY","TCS","WIPRO","KECINTER","LT","SUNPHARMA",
            "MARUTI","TATAMOTORS","TATASTEEL","JSWSTEEL","HAL","BEL",
        }

    return sorted(list(tickers))


def _r(v, d=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else round(v, d)


def _ret(close, n):
    if len(close) <= n:
        return None
    return _r((close.iloc[-1] / close.iloc[-1 - n] - 1) * 100, 1)


def technicals(df):
    """Swing-trading indicators from daily OHLCV (oldest -> newest)."""
    c, h, l = df["Close"], df["High"], df["Low"]
    v = df["Volume"] if "Volume" in df else None
    n = len(c)
    sma = lambda k: _r(c.tail(k).mean()) if n >= k else None
    # RSI 14 and ATR 14, Wilder smoothing
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up.iloc[-1] / dn.iloc[-1]) if dn.iloc[-1] > 0 else 100.0
    prev_c = c.shift(1)
    tr = (h - l).combine((h - prev_c).abs(), max).combine((l - prev_c).abs(), max)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    prior = df.iloc[:-1]  # levels exclude today, so a close above them is a breakout
    vol_ratio = None
    if v is not None and n > 21:
        avg = v.iloc[-21:-1].mean()
        vol_ratio = _r(v.iloc[-1] / avg, 2) if avg > 0 else None
    return {
        "dma20": sma(20), "dma50": sma(50), "dma200": sma(200),
        "rsi14": _r(rsi, 1) if n > 15 else None,
        "atr14": _r(atr) if n > 15 else None,
        "vol_ratio": vol_ratio,
        "hi20": _r(prior["High"].tail(20).max()) if n > 21 else None,
        "lo20": _r(prior["Low"].tail(20).min()) if n > 21 else None,
        "hi55": _r(prior["High"].tail(55).max()) if n > 56 else None,
        "ret_1m": _ret(c, 21), "ret_3m": _ret(c, 63), "ret_6m": _ret(c, 126),
        "spark": [_r(x) for x in c.tail(60)],
        **_candles(df),
        **_extra(df),
    }


def _extra(df):
    """MACD turn signal and anchored-VWAP levels (see indicators.py)."""
    try:
        x = indicators.add(df)
        last, prev = x.iloc[-1], x.iloc[-2]
        turn = bool(last["macd"] > last["macd_sig"] and prev["macd"] <= prev["macd_sig"] and last["macd"] < 0)
        return {
            "macd": _r(last["macd"]), "macd_sig": _r(last["macd_sig"]), "macd_turn": turn,
            "avwap_hi": _r(last["avwap_hi"]), "avwap_lo": _r(last["avwap_lo"]),
            "avwap_sh": _r(last["avwap_sh"]), "avwap_sl": _r(last["avwap_sl"]),
            "avwap_hi_d": str(df.index[-1 - int(last["avwap_hi_age"])].date()) if last["avwap_hi_age"] == last["avwap_hi_age"] else None,
            "avwap_lo_d": str(df.index[-1 - int(last["avwap_lo_age"])].date()) if last["avwap_lo_age"] == last["avwap_lo_age"] else None,
            "avwap_sh_d": str(df.index[-1 - int(last["avwap_sh_age"])].date()) if last["avwap_sh_age"] == last["avwap_sh_age"] else None,
            "avwap_sl_d": str(df.index[-1 - int(last["avwap_sl_age"])].date()) if last["avwap_sl_age"] == last["avwap_sl_age"] else None,
        }
    except Exception:  # noqa: BLE001
        return {}


def _candles(df):
    """Candle patterns on the last bar, and patterns from the bar before that
    were confirmed by the last bar's close. See candles.py for the rules."""
    try:
        now, conf = candles.today(df)
        return {"candles": now, "candles_conf": conf}
    except Exception:  # noqa: BLE001
        return {"candles": [], "candles_conf": []}


AVWAP_N = 100          # stocks covered by AVWAP lines/alerts, largest first
AVWAP_BAND = 3.0       # % — alert when the close comes within this of a line


def avwap_universe(prices):
    """Top AVWAP_N stocks from stocks.json by market cap (fundamentals.json);
    falls back to 60-day average traded value until market caps exist."""
    try:
        with open("stocks.json") as f:
            mine = [s["ticker"].strip().upper() for s in json.load(f) if s.get("ticker")]
    except Exception:  # noqa: BLE001
        mine = list(prices)
    mine = [t for t in dict.fromkeys(mine) if t in prices]
    try:
        with open("fundamentals.json") as f:
            mcap = json.load(f).get("mcap", {})
    except Exception:  # noqa: BLE001
        mcap = {}
    if sum(t in mcap for t in mine) >= len(mine) * 0.6:
        basis, key = "market cap", lambda t: mcap.get(t, 0)
    else:
        basis, key = "traded value (market caps not fetched yet)", lambda t: prices[t].get("tv60") or 0
    return sorted(mine, key=key, reverse=True)[:AVWAP_N], basis


CHART_BARS = 756       # 3 years of candles per chart file (avwap/<TICKER>.json)


def _chart(df, A, ho, hc):
    """Last CHART_BARS daily candles + each current AVWAP line drawn from its anchor
    (like TradingView's anchored VWAP tool), for the dashboard's chart pop-up."""
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    v = np.nan_to_num(df["Volume"].to_numpy(dtype=float), nan=0.0)
    tp = (h + l + c) / 3
    n, s = len(c), max(0, len(c) - CHART_BARS)
    lines = []
    for a in sorted({int(x) for x in A[-1] if x >= 0}):
        cv = np.cumsum(v[a:])
        with np.errstate(invalid="ignore", divide="ignore"):
            line = np.cumsum(tp[a:] * v[a:]) / cv
        full = [None] * a + [_r(x) for x in line]
        lines.append({"d": str(df.index[a].date()), "g": bool(hc[a] > ho[a]), "v": full[s:]})
    return {"t": [str(x.date()) for x in df.index[s:]],
            "o": [_r(x) for x in o[s:]], "h": [_r(x) for x in h[s:]],
            "l": [_r(x) for x in l[s:]], "c": [_r(x) for x in c[s:]], "lines": lines}


def add_ha_avwaps(prices, universe):
    """Adds tech.ha_av (5 Heikin Ashi AVWAP lines, 3 years) and the MACD + AVWAP
    region signal (same rules as backtest_zone.py). Returns chart data per ticker."""
    charts = {}
    syms = [t + ".NS" for t in universe]
    raw = yf.download(syms, period="3y", interval="1d", group_by="ticker",
                      threads=False, progress=False, auto_adjust=False)
    for t in universe:
        try:
            df = completed_bars(raw[t + ".NS"].dropna(subset=["Open", "High", "Low", "Close"]))
            p, x = prices[t], prices[t].get("tech") or {}
            if len(df) < 60 or str(df.index[-1].date()) != p["date"]:
                continue
            L, A = indicators.ha_lines(df)
            o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
            ho, hc = indicators.heikin_ashi(o, h, l, c)
            charts[t] = _chart(df, A, ho, hc)
            lines = []
            for j in range(L.shape[1]):
                a = int(A[-1, j])
                if a < 0 or L[-1, j] != L[-1, j]:
                    continue
                prev_v = L[-2, j] if A[-2, j] == a else None
                lines.append({"v": _r(L[-1, j]), "pv": _r(prev_v), "d": str(df.index[a].date()),
                              "g": bool(hc[a] > ho[a])})
            lines.sort(key=lambda z: z["v"])
            cmp, atr = p["cmp"], x.get("atr14")
            x["ha_av"] = lines
            if atr:
                near = [z["v"] for z in lines if cmp - 2 * atr <= z["v"] < cmp]
                x["ha_region_n"] = len(near)
                x["ha_region_low"] = min(near) if near else None
                x["macd_avwap"] = bool(x.get("macd_turn") and x.get("dma200") and cmp > x["dma200"]
                                       and (x.get("rs_3m") or 0) > 0 and len(near) >= 2)
            p["tech"] = x
        except Exception as e:  # noqa: BLE001
            print(f"  AVWAP failed for {t}: {e}")
    return charts


def fetch_index():
    """Nifty 50 levels and returns, for relative strength and market regime."""
    try:
        df = yf.download("^NSEI", period="1y", interval="1d", progress=False, auto_adjust=False)
        if hasattr(df.columns, "levels"):
            df.columns = df.columns.get_level_values(0)
        df = completed_bars(df.dropna(subset=["Close"]))
        t = technicals(df)
        t.pop("spark", None)
        t["cmp"] = _r(df["Close"].iloc[-1])
        t["change_pct"] = _r((df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1) * 100)
        t["date"] = str(df.index[-1].date())
        return {"NIFTY": t}
    except Exception as e:  # noqa: BLE001
        print(f"  Nifty fetch failed: {e}")
        return {}


IST = timezone(timedelta(hours=5, minutes=30))


def completed_bars(df):
    """Drop today's bar if NSE hasn't closed yet (before 3:40 PM IST).
    Yahoo creates a partial 'today' row for some stocks before and during the
    session; mixing those with finished bars gave stale/odd prices."""
    if df.empty:
        return df
    now = datetime.now(IST)
    last = df.index[-1]
    last_date = last.date() if hasattr(last, "date") else last
    market_closed = now.hour > 15 or (now.hour == 15 and now.minute >= 40)
    if last_date == now.date() and not market_closed:
        return df.iloc[:-1]
    return df


def fetch_prices(tickers, index=None):
    syms = [t + ".NS" for t in tickers if t and len(t) >= 2]
    raw = yf.download(syms, period="1y", interval="1d", group_by="ticker",
                      threads=False, progress=False, auto_adjust=False)
    prices, failed = {}, []
    for t in tickers:
        try:
            df = completed_bars(raw[t + ".NS"].dropna(subset=["Close"]))
            if df.empty:
                raise ValueError("no data")
            last = float(df["Close"].iloc[-1])
            prev = float(df["Close"].iloc[-2])
            prices[t] = {
                "cmp": round(last, 2),
                "prev_close": round(prev, 2),
                "day_open": round(float(df["Open"].iloc[-1]), 2),
                "day_high": round(float(df["High"].iloc[-1]), 2),
                "day_low": round(float(df["Low"].iloc[-1]), 2),
                "week_52_high": round(float(df["High"].tail(250).max()), 2),
                "week_52_low": round(float(df["Low"].tail(250).min()), 2),
                "change_pct": round((last - prev) / prev * 100, 2),
                "date": str(df.index[-1].date()),
                "tv60": _r((df["Close"] * df["Volume"]).tail(60).mean() / 1e7),
            }
            try:
                tech = technicals(df)
                nifty = (index or {}).get("NIFTY", {})
                for k in ("ret_3m", "ret_6m"):
                    if tech.get(k) is not None and nifty.get(k) is not None:
                        tech["rs_" + k[4:]] = round(tech[k] - nifty[k], 1)
                prices[t]["tech"] = tech
            except Exception as e:  # noqa: BLE001
                print(f"  tech failed for {t}: {e}")
        except Exception:
            failed.append(t)
    if len(failed) > len(tickers) * 0.5:
        raise SystemExit(f"Aborting: {len(failed)}/{len(tickers)} failed — likely rate-limited by Yahoo")
    return prices, failed

def keep_newer(prices, index, old):
    """Late-night Yahoo runs can come back without the latest close. Keep the saved
    entry for any stock (and Nifty) whose saved close date is newer than the fetched one.
    Returns how many stocks were kept."""
    kept = 0
    for t, p in prices.items():
        o = (old.get("prices") or {}).get(t) or {}
        if (o.get("date") or "") > (p.get("date") or ""):
            prices[t] = o
            kept += 1
    for k, o in (old.get("index") or {}).items():
        if (o.get("date") or "") > ((index.get(k) or {}).get("date") or ""):
            index[k] = o
    return kept


def main():
    IST = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(IST)
    print(f"\n{'─'*50}")
    print(f"  Price update — {now_ist.strftime('%d %b %Y %H:%M IST')}")
    print(f"{'─'*50}")

    tickers = load_tickers_from_json()
    print(f"\n  Fetching prices for {len(tickers)} tickers...\n")

    index = fetch_index()
    prices, failed = fetch_prices(tickers, index)

    try:
        with open("prices.json") as f:
            old = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        old = {}
    kept = keep_newer(prices, index, old)
    if kept:
        print(f"  Yahoo returned an older close for {kept}/{len(prices)} stocks — kept the saved prices")
    if prices and kept == len(prices):
        print("  Nothing newer than the saved file — prices.json left unchanged")
        return

    avwap = {}
    try:
        universe, basis = avwap_universe(prices)
        print(f"  Heikin Ashi AVWAPs for {len(universe)} stocks (by {basis})...")
        charts = add_ha_avwaps(prices, universe)
        avwap = {"universe": universe, "basis": basis, "band_pct": AVWAP_BAND}
        os.makedirs("avwap", exist_ok=True)
        for t, ch in charts.items():
            with open(f"avwap/{t}.json", "w") as f:
                json.dump(ch, f, separators=(",", ":"))
    except Exception as e:  # noqa: BLE001
        print(f"  AVWAP step failed: {e}")

    output = {
        "updated_at": now_ist.isoformat(),
        "updated_at_readable": now_ist.strftime("%d %b %Y %H:%M IST"),
        "index": index,
        "prices": prices,
        "failed": failed,
        "total": len(prices),
        "avwap": avwap,
    }

    with open("prices.json", "w") as f:
        json.dump(output, f, separators=(",", ":"))

    print(f"\n  ✓ prices.json written — {len(prices)} tickers, {len(failed)} failed")
    if failed:
        print(f"  ✗ Failed: {', '.join(failed)}")
    print(f"{'─'*50}\n")


if __name__ == "__main__":
    main()

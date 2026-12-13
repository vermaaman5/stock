"""
track_signals.py — live paper record of the dashboard's buy signals.

Runs after update_prices.py. Every buy signal the dashboard shows is logged and
followed with the same rules as the backtests, so the live record can be compared
with the tested one:

  signal   on the close: ⭐ MACD + AVWAP (any market), or Oversold / MACD turn
           (only when the market isn't red — the dashboard holds those back)
  entry    next trading day's open
  stop     MACD + AVWAP: 0.5 ATR below the AVWAP support region (0.5–4 ATR from the close)
           Oversold / MACD turn: 2 × ATR below the signal close
  target   entry + 3 × risk;  time limit 40 trading days (exit at that close)
  skipped  if the entry opens below the stop or less than 0.5 ATR above it
  R        (exit − entry) / risk, before costs

One open signal per stock at a time. Each run handles only a new close, so a
run skipped by GitHub means that day is not followed (rare). Writes signals.json.
"""

import json

MAX_DAYS = 40
FILE = "signals.json"


def load(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def market_red(prices):
    n = (prices.get("index") or {}).get("NIFTY") or {}
    return bool(n.get("dma50") and n.get("dma200") and n["cmp"] < n["dma50"] and n["cmp"] < n["dma200"])


def signal_of(p, red):
    """Setup name and stop for today's close, or None. Same rules as techOf() in index.html."""
    x, c = p.get("tech") or {}, p["cmp"]
    atr, d200 = x.get("atr14"), x.get("dma200")
    if not atr:
        return None
    if x.get("macd_avwap"):
        low = x.get("ha_region_low")
        stop = min(max(low - 0.5 * atr, c - 4 * atr), c - 0.5 * atr) if low else c - 2 * atr
        return "MACD + AVWAP", stop
    if red:
        return None
    if d200 and c > d200 and x.get("rsi14") is not None and x["rsi14"] < 35:
        return "Oversold", c - 2 * atr
    if x.get("macd_turn") and d200 and c > d200 and (x.get("rs_3m") or 0) > 0:
        return "MACD turn", c - 2 * atr
    return None


def r2(v):
    return round(v, 2)


def main():
    prices = load("prices.json", {})
    P = prices.get("prices", {})
    dates = sorted({p.get("date") for p in P.values() if p.get("date")})
    if not dates:
        print("No prices — nothing to track.")
        return
    today = dates[-1]
    log = load(FILE, {"last_date": None, "signals": []})
    if log.get("last_date") and today <= log["last_date"]:
        print(f"Already tracked {today}.")
        return
    S = log["signals"]

    for s in S:
        if s["status"] not in ("pending", "open"):
            continue
        p = P.get(s["ticker"])
        if not p or p.get("date") != today or "day_open" not in p:
            continue  # no bar for this stock today
        o, h, l, c = p["day_open"], p["day_high"], p["day_low"], p["cmp"]
        first = False
        if s["status"] == "pending":
            risk = o - s["stop"]
            if risk < 0.5 * s["atr"]:
                s.update(status="skipped", note="opened below or too close to the stop", entry_date=today, entry=r2(o))
                continue
            s.update(status="open", entry_date=today, entry=r2(o), risk=r2(risk), target=r2(o + 3 * risk), days=0)
            first = True
        s["days"] += 1
        exit_px = why = None
        if not first and o <= s["stop"]:
            exit_px, why = o, "gapped below stop"
        elif l <= s["stop"]:
            exit_px, why = s["stop"], "stop"
        elif not first and o >= s["target"]:
            exit_px, why = o, "gapped above target"
        elif h >= s["target"]:
            exit_px, why = s["target"], "target"
        elif s["days"] >= MAX_DAYS:
            exit_px, why = c, "40 days"
        s["last"] = r2(c)
        s["r_now"] = r2((c - s["entry"]) / s["risk"])
        if exit_px is not None:
            s.update(status="closed", exit_date=today, exit=r2(exit_px), exit_why=why,
                     r=r2((exit_px - s["entry"]) / s["risk"]))

    red = market_red(prices)
    busy = {s["ticker"] for s in S if s["status"] in ("pending", "open")}
    new = 0
    for t, p in sorted(P.items()):
        if p.get("date") != today or t in busy:
            continue
        sig = signal_of(p, red)
        if not sig:
            continue
        setup, stop = sig
        S.append({"id": f"{today}-{t}", "ticker": t, "setup": setup, "signal_date": today,
                  "signal_close": p["cmp"], "atr": r2(p["tech"]["atr14"]), "stop": r2(stop),
                  "status": "pending"})
        new += 1

    log.update(last_date=today, signals=S, started=log.get("started") or today)
    with open(FILE, "w") as f:
        json.dump(log, f, separators=(",", ":"))
    st = {k: sum(s["status"] == k for s in S) for k in ("pending", "open", "closed", "skipped")}
    print(f"✓ {FILE} — {today}: {new} new signals; {st}")


if __name__ == "__main__":
    main()

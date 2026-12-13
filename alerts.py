"""
alerts.py — Telegram alerts for the stock dashboard.

  python alerts.py prices    # after the price update: setups, breakdowns, SL/target hits
  python alerts.py results   # after the fundamentals update: new quarterly results

Needs GitHub secrets (Settings → Secrets and variables → Actions):
  TELEGRAM_BOT_TOKEN   token from @BotFather
  TELEGRAM_CHAT_ID     your chat id
  PORTFOLIO_PASSPHRASE the passphrase set in the dashboard's Settings; used to decrypt
                       portfolio.enc.json so alerts know your holdings, quantities and costs
  TELEGRAM_HOLDINGS    optional fallback if you don't use the encrypted portfolio:
                       comma-separated tickers, e.g. "BEML,COALINDIA,DBL"

Only alerts on NEW data: if the price file's close date hasn't changed since
the previous run, nothing is sent. Set ALERT_FORCE=1 to send anyway.
"""

import html
import json
import os
import sys
import urllib.parse
import urllib.request
from collections import Counter

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
CHAT = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
PASSPHRASE = os.environ.get("PORTFOLIO_PASSPHRASE", "")


def load_portfolio():
    """Decrypt portfolio.enc.json (written by the dashboard's Sync) with the
    PORTFOLIO_PASSPHRASE secret. PBKDF2-SHA256 -> AES-256-GCM, same as the browser."""
    if not PASSPHRASE:
        return []
    try:
        import base64
        import hashlib
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        with open("portfolio.enc.json") as f:
            enc = json.load(f)
        key = hashlib.pbkdf2_hmac("sha256", PASSPHRASE.encode(), base64.b64decode(enc["salt"]), int(enc["iter"]), 32)
        plain = AESGCM(key).decrypt(base64.b64decode(enc["iv"]), base64.b64decode(enc["ct"]), None)
        return json.loads(plain).get("holdings", [])
    except FileNotFoundError:
        print("No portfolio.enc.json yet — click Sync on the dashboard after setting a passphrase.")
    except Exception as e:  # noqa: BLE001
        print(f"Could not decrypt portfolio.enc.json ({type(e).__name__}) — check the PORTFOLIO_PASSPHRASE secret.")
    return []


PORTFOLIO = load_portfolio()
HELD = {h["ticker"].upper() for h in PORTFOLIO if h.get("ticker")} or \
    {t.strip().upper() for t in os.environ.get("TELEGRAM_HOLDINGS", "").split(",") if t.strip()}
FORCE = os.environ.get("ALERT_FORCE", "") == "1"
DASH = "https://vermaaman5.github.io/stock/"


def load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def esc(s):
    return html.escape(str(s), quote=False)


def send(text):
    if not TOKEN or not CHAT:
        print("Telegram secrets not set — message not sent:\n")
        print(text)
        return
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > 3900:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    chunks.append(cur)
    for c in chunks:
        data = urllib.parse.urlencode({"chat_id": CHAT, "text": c, "parse_mode": "HTML",
                                       "disable_web_page_preview": "true"}).encode()
        req = urllib.request.Request(f"https://api.telegram.org/bot{TOKEN}/sendMessage", data=data)
        with urllib.request.urlopen(req, timeout=20) as r:
            print("Telegram:", r.status)


# ── technical setups: same rules as techOf() in index.html ──────────────────
def pct(a, b):
    return (a / b - 1) * 100 if a and b else None


CANDLE = {"hammer": ("Hammer", True), "bull_engulf": ("Bullish engulfing", True),
          "hanging_man": ("Hanging man", False), "shooting_star": ("Shooting star", False),
          "bear_engulf": ("Bearish engulfing", False)}


def tech(p):
    """Same rules as techOf() in index.html: Oversold and MACD turn are the buy setups."""
    x = (p or {}).get("tech")
    if not x:
        return None
    c = p["cmp"]
    d20, d50, d200 = pct(c, x.get("dma20")), pct(c, x.get("dma50")), pct(c, x.get("dma200"))
    dma50, dma200 = x.get("dma50"), x.get("dma200")
    trend = None
    if dma50 and dma200:
        trend = "up" if c > dma50 > dma200 else "down" if c < dma50 < dma200 else "side"
    v, rsi = x.get("vol_ratio") or 0, x.get("rsi14")
    setup = None
    if x.get("lo20") and c < x["lo20"] and v >= 1.5:
        setup = "Breakdown"
    elif dma200 and c > dma200 and rsi is not None and rsi < 35:
        setup = "Oversold"
    elif x.get("macd_turn") and dma200 and c > dma200 and (x.get("rs_3m") or 0) > 0:
        setup = "MACD turn"
    elif trend == "up" and rsi is not None and 38 <= rsi <= 55 and (
            (d20 is not None and abs(d20) <= 2.5) or (d50 is not None and abs(d50) <= 2.5)):
        setup = "Pullback"
    elif x.get("hi20") and c > x["hi20"] and v >= 1.5 and (not dma50 or c > dma50):
        setup = "Breakout"
    elif (rsi is not None and rsi > 75) or (d20 is not None and d20 > 12):
        setup = "Extended"
    atr = x.get("atr14")
    plan = None
    if setup in ("Oversold", "MACD turn") and atr:
        stop = c - 2 * atr
        plan = (stop, c + 3 * (c - stop))
    cdl = [(n, False) for n in x.get("candles", [])] + [(n, True) for n in x.get("candles_conf", [])]
    bull = [CANDLE[n][0] + (" ✓" if cf else "") for n, cf in cdl if n in CANDLE and CANDLE[n][1]]
    bear = [CANDLE[n][0] + (" ✓" if cf else "") for n, cf in cdl if n in CANDLE and not CANDLE[n][1]]
    return {"c": c, "trend": trend, "setup": setup, "rsi": rsi, "rs": x.get("rs_3m"), "vr": v,
            "d200": d200, "plan": plan, "bull": bull, "bear": bear}


def close_date(prices):
    dates = [p.get("date") for p in (prices or {}).get("prices", {}).values() if p.get("date")]
    return Counter(dates).most_common(1)[0][0] if dates else None


def inr(v):
    """Indian digit grouping: ₹1,48,153"""
    if v < 100:
        return f"₹{v:,.2f}"
    s = f"{v:.0f}"
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return "₹" + ",".join(parts + [tail]) if parts else "₹" + tail


def avwap_lines(new):
    """Stocks whose close came within the band of a Heikin Ashi AVWAP line today
    (and weren't within it yesterday), plus ⭐ MACD turn + AVWAP region setups."""
    av = new.get("avwap") or {}
    U, band = av.get("universe") or [], av.get("band_pct", 3.0)
    if not U:
        return []
    P = new.get("prices", {})
    items = []
    for t in U:
        p = P.get(t) or {}
        x = p.get("tech") or {}
        L = x.get("ha_av") or []
        if not p or not L:
            continue
        c, pc = p["cmp"], p.get("prev_close")
        hits = []
        for z in L:
            d = (c / z["v"] - 1) * 100
            if abs(d) <= band:
                was = bool(z.get("pv") and pc and abs((pc / z["pv"] - 1) * 100) <= band)
                hits.append((z, d, not was))
        star = bool(x.get("macd_avwap"))
        if not star and not any(fresh for _, _, fresh in hits):
            continue
        sup = sorted([(z, d) for z, d, _ in hits if d >= 0], key=lambda h: h[1])
        res = sorted([(z, d) for z, d, _ in hits if d < 0], key=lambda h: -h[1])

        def span(L):
            vs = [z["v"] for z, _ in L]
            if len(vs) == 1:
                return inr(vs[0])
            lo, hi = inr(min(vs)), inr(max(vs))
            return (lo if lo == hi else f"{lo}–{hi}") + f" ({len(vs)} lines)"
        parts = []
        if sup:
            parts.append(f"on support {span(sup)}, {sup[0][1]:.1f}% below")
        if res:
            parts.append(f"resistance {span(res)}, {abs(res[0][1]):.1f}% above")
        txt = f"• <b>{esc(t)}</b>{' (held)' if t in HELD else ''} {inr(c)} — " + "; ".join(parts)
        if star:
            atr = x.get("atr14") or 0
            low = x.get("ha_region_low")
            stop = min(max(low - 0.5 * atr, c - 4 * atr), c - 0.5 * atr) if low and atr else c - 2 * atr
            txt = txt.replace("• ", "• ⭐ ", 1) + f"\n   MACD turn + AVWAP region · stop {inr(stop)} (below region) · target {inr(c + 3 * (c - stop))} (3R, max 40d)"
        items.append(((0 if star else 1), -len(hits), min([abs(d) for _, d, _ in hits] or [9]), txt))
    items.sort()
    out = [f"\n<b>📐 AVWAP — within {band:g}% of a line · top {len(U)} by {esc(av.get('basis', 'market cap'))} ({len(items)})</b>"]
    out += [i[3] for i in items[:15]] or [f"• No stock came within {band:g}% of a line today."]
    if len(items) > 15:
        out.append(f"• …and {len(items) - 15} more on the dashboard")
    out.append("⭐ = MACD + AVWAP, the backtested setup (also valid in a red market). Lines and anchors: click the stock on the dashboard.")
    return out


def prices_alert():
    new, old = load("prices.json", {}), load("prices_prev.json", None)
    if old is None:
        print("No previous prices to compare — first run, no alert.")
        return
    stocks = {s["ticker"]: s for s in load("stocks.json", [])}
    nd, od = close_date(new), close_date(old)
    if nd and nd == od and not FORCE:
        print(f"No new close since last run ({nd}) — no alert.")
        return
    P, O = new.get("prices", {}), old.get("prices", {})
    lines = [f"<b>📊 Market close {esc(nd or new.get('updated_at_readable', ''))}</b>"]

    n = (new.get("index") or {}).get("NIFTY")
    red = False
    if n and n.get("dma50") and n.get("dma200"):
        a50, a200 = n["cmp"] > n["dma50"], n["cmp"] > n["dma200"]
        red = not a50 and not a200
        mood = "🟢 Risk-on" if a50 and a200 else "🔴 Risk-off — no buy signals" if red else "🟡 Mixed — be selective"
        lines.append(f"Nifty {n['cmp']:,.0f} ({n.get('change_pct', 0):+.2f}%) · {mood}")

    # Holdings (shown after buy setups and AVWAP)
    hold_out = []
    if HELD:
        hl = []
        for t in sorted(HELD):
            p, k = P.get(t), tech(P.get(t))
            if not p:
                continue
            k0 = tech(O.get(t))
            s = stocks.get(t, {})
            why = []
            if k and k["setup"] == "Breakdown":
                why.append(f"broke 20-day low on {k['vr']}× volume")
            if k and k["d200"] is not None and k["d200"] < 0 and (not k0 or (k0["d200"] or 0) >= 0):
                why.append("fell below 200 DMA")
            if s.get("sl") and p["cmp"] <= s["sl"] < (O.get(t, {}).get("cmp") or 1e12):
                why.append(f"hit your SL {inr(s['sl'])}")
            if s.get("target") and p["cmp"] >= s["target"] > (O.get(t, {}).get("cmp") or 0):
                why.append(f"hit target {inr(s['target'])}")
            if p.get("change_pct", 0) <= -5:
                why.append(f"down {p['change_pct']:.1f}% today")
            if k and k["bear"]:
                why.append(", ".join(k["bear"]) + " — tighten stop / book part")
            if why:
                hl.append(f"• <b>{esc(t)}</b> {inr(p['cmp'])}: " + "; ".join(why))
        hold_out = ["\n<b>💼 Your holdings</b>"]
        if PORTFOLIO:
            inv = val = day = 0.0
            for h in PORTFOLIO:
                p = P.get(h["ticker"])
                if not p:
                    continue
                inv += h["qty"] * h["avg"]
                val += h["qty"] * p["cmp"]
                day += h["qty"] * (p["cmp"] - (p.get("prev_close") or p["cmp"]))
            if inv:
                hold_out.append(f"Value {inr(val)} · today {'+' if day >= 0 else '−'}{inr(abs(day))} "
                             f"({day / (val - day) * 100:+.2f}%) · total P&L {'+' if val >= inv else '−'}{inr(abs(val - inv))} "
                             f"({(val / inv - 1) * 100:+.1f}%)")
        hold_out += hl or ["• Nothing new. No breakdowns, SL hits or 200 DMA breaks."]

    # Buy setups: Oversold only (the one rule that passed the out-of-sample test), market not red
    buys, watch, bullc = [], [], []
    for t, p in P.items():
        k = tech(p)
        if not k:
            continue
        k0 = tech(O.get(t))
        if k["setup"] in ("Oversold", "MACD turn") and not (k0 and k0["setup"] == k["setup"]):
            buys.append((k["rs"] if k["rs"] is not None else -99, t, k))
        elif k["setup"] == "Pullback" and not (k0 and k0["setup"] == "Pullback") and (k["rs"] or -1) > 0:
            watch.append((k["rs"], t))
        if k["bull"] and (k["d200"] or -1) > 0:
            bullc.append((k["rs"] if k["rs"] is not None else -99, t, k))
    buys.sort(reverse=True)
    watch.sort(reverse=True)
    bullc.sort(reverse=True)
    lines.append(f"\n<b>🎯 Buy setups — Oversold / MACD turn ({len(buys)})</b>")
    if red:
        lines.append("• Market is red — skip new buys (every setup lost money in red markets in the backtest).")
    elif not buys:
        lines.append("• None today.")
    for _, t, k in ([] if red else buys[:10]):
        st, tg = k["plan"]
        held = " (held)" if t in HELD else ""
        candle = f" · {', '.join(k['bull'])}" if k["bull"] else ""
        lines.append(f"• <b>{esc(t)}</b>{held} {k['setup']} · {inr(k['c'])} · RSI {k['rsi']:.0f} · stop {inr(st)} · "
                     f"target {inr(tg)} (3R, max 40d){candle}")
    # (pullback and bullish-candle lists dropped: no edge in the backtest; they stay on the dashboard)
    lines += avwap_lines(new)
    lines += hold_out

    # New breakdowns in coverage (excluding holdings, already above)
    bd = [t for t, p in P.items() if t not in HELD and (tech(p) or {}).get("setup") == "Breakdown"
          and (tech(O.get(t)) or {}).get("setup") != "Breakdown"]
    if bd:
        lines.append(f"\n<b>⚠️ Breakdowns</b>: " + ", ".join(esc(t) for t in sorted(bd)[:15]))

    # Coverage SL / target crossings today
    hits = []
    for t, s in stocks.items():
        p, o = P.get(t), O.get(t)
        if not p or not o or t in HELD:
            continue
        if s.get("sl") and p["cmp"] <= s["sl"] < o["cmp"]:
            hits.append(f"{esc(t)} hit SL {inr(s['sl'])}")
        if s.get("target") and p["cmp"] >= s["target"] > o["cmp"]:
            hits.append(f"{esc(t)} hit target {inr(s['target'])}")
    if hits:
        lines.append("\n<b>🎯 Coverage levels</b>\n• " + "\n• ".join(hits))

    lines.append(f"\n<a href=\"{DASH}\">Open dashboard</a>")
    send("\n".join(lines))


# ── results: simplified port of eqAnalyse() in index.html ───────────────────
def margin(q):
    return q["ebitda"] / q["rev"] * 100 if q.get("rev") and q.get("ebitda") is not None else None


def growth(a, b):
    return (a - b) / abs(b) * 100 if a is not None and b not in (None, 0) else None


def results_flags(Q, sector):
    L = Q[-1]
    Y = None
    from datetime import date
    lq = date.fromisoformat(L["q"])
    for q in reversed(Q[:-1]):
        gap = (lq - date.fromisoformat(q["q"])).days
        if 330 < gap < 400:
            Y = q
            break
    flags = []
    rev_y = growth(L.get("rev"), Y.get("rev")) if Y else None
    pat_y = growth(L.get("pat"), Y.get("pat")) if Y else None
    if L.get("pat") is not None and L["pat"] < 0:
        flags.append((3, "loss quarter"))
    if rev_y is not None and pat_y is not None and rev_y >= 5 and pat_y <= -15:
        flags.append((3, f"sales {rev_y:+.0f}% but PAT {pat_y:+.0f}%"))
    m, my = margin(L), margin(Y) if Y else None
    if m is not None and my is not None and (m - my) * 100 <= -300:
        flags.append((3 if (m - my) * 100 <= -600 else 2, f"margin {m:.1f}% ({(m - my) * 100:+.0f} bps)"))
    if (L.get("pbt") or 0) > 0 and L.get("tax") is not None and (L["tax"] < 0 or L["tax"] / L["pbt"] < 0.10):
        flags.append((2, "tax-boosted profit"))
    if sector != "BFSI" and (L.get("other_inc") or 0) > 0 and (L.get("pbt") or 0) > 0 and L["other_inc"] / L["pbt"] >= 0.25:
        flags.append((2, f"other income {L['other_inc'] / L['pbt'] * 100:.0f}% of PBT"))
    if rev_y is not None and rev_y <= -10:
        flags.append((2, f"sales {rev_y:+.0f}%"))
    s3 = sum(1 for f in flags if f[0] >= 3)
    s2 = sum(1 for f in flags if f[0] == 2)
    grade = "weak" if s3 or s2 >= 2 else "watch" if s2 else "good"
    return grade, rev_y, pat_y, [f[1] for f in flags]


def results_alert():
    new, old = load("fundamentals.json", {}), load("fundamentals_prev.json", None)
    if old is None:
        print("No previous results file to compare — first run, no alert.")
        return
    stocks = {s["ticker"]: s for s in load("stocks.json", [])}
    N, O = new.get("data", {}), old.get("data", {})
    fresh = []
    for t, Q in N.items():
        if not Q:
            continue
        prev_last = (O.get(t) or [{}])[-1].get("q")
        if prev_last == Q[-1]["q"] and not FORCE:
            continue
        s = stocks.get(t, {})
        active = t in HELD or s.get("action") in ("buy", "accumulate", "sell") or s.get("view", "neutral") != "neutral"
        grade, rv, pt, flags = results_flags(Q, s.get("sector"))
        fresh.append((t in HELD, active, grade, t, rv, pt, flags))
    if not fresh:
        print("No new quarterly results — no alert.")
        return
    order = {"weak": 0, "watch": 1, "good": 2}
    fresh.sort(key=lambda x: (not x[0], not x[1], order[x[2]], x[3]))
    icon = {"weak": "🔴", "watch": "🟡", "good": "🟢"}
    lines = [f"<b>🧾 New quarterly results ({len(fresh)})</b>"]
    shown = [f for f in fresh if f[0] or f[1] or f[2] == "weak"][:25]
    for held, _, grade, t, rv, pt, flags in shown:
        g = f"sales {rv:+.0f}% · PAT {pt:+.0f}%" if rv is not None and pt is not None else "no YoY yet"
        lines.append(f"{icon[grade]} <b>{esc(t)}</b>{' (held)' if held else ''}: {g}" + (f" — {esc('; '.join(flags))}" if flags else ""))
    rest = len(fresh) - len(shown)
    if rest > 0:
        lines.append(f"+{rest} more on the Earnings page")
    lines.append(f"\n<a href=\"{DASH}\">Open dashboard</a>")
    send("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "prices"
    if mode == "results":
        results_alert()
    else:
        prices_alert()

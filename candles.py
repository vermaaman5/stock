"""
candles.py — single-candle and two-candle patterns, shared by the price job
and the backtests so the dashboard, alerts and tests use identical rules.

All patterns need context, because the same shape means different things:
  prior_down = close fell over the 5 days before the candle
  prior_up   = close rose over the 5 days before the candle
and a "meaningful" candle (range at least 0.6 × ATR), so tiny doji-like bars
on quiet days don't count.

  Hammer          small body near the top, lower shadow ≥ 2× body, after a fall   (bullish)
  Hanging man     same shape as a hammer, after a rise                           (bearish warning)
  Shooting star   small body near the bottom, upper shadow ≥ 2× body, after a rise (bearish)
  Bearish engulf  red body fully covers the previous green body, after a rise    (bearish)
  Bullish engulf  green body fully covers the previous red body, after a fall    (bullish)

Confirmation (next day):
  bullish confirmed when the next close is above the pattern candle's high
  bearish confirmed when the next close is below the pattern candle's low
"""

import pandas as pd

BULLISH = ["hammer", "bull_engulf"]
BEARISH = ["hanging_man", "shooting_star", "bear_engulf"]
NAMES = {
    "hammer": "Hammer", "hanging_man": "Hanging man", "shooting_star": "Shooting star",
    "bear_engulf": "Bearish engulfing", "bull_engulf": "Bullish engulfing",
}


def _atr(df, n=14):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def patterns(df, atr=None):
    """df with Open/High/Low/Close (oldest → newest). Returns a DataFrame of booleans,
    one column per pattern plus '<name>_conf' for next-day confirmation."""
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    atr = _atr(df) if atr is None else atr
    body = (c - o).abs()
    rng = (h - l).where(h > l)
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    meaningful = rng >= 0.6 * atr
    small_body = body <= rng / 3
    prior_up = c.shift(1) > c.shift(6)
    prior_down = c.shift(1) < c.shift(6)

    hammer_shape = meaningful & small_body & (lower >= 2 * body) & (upper <= 0.25 * rng)
    star_shape = meaningful & small_body & (upper >= 2 * body) & (lower <= 0.25 * rng)
    o1, c1 = o.shift(1), c.shift(1)
    body1 = (c1 - o1).abs()

    p = pd.DataFrame(index=df.index)
    p["hammer"] = hammer_shape & prior_down
    p["hanging_man"] = hammer_shape & prior_up
    p["shooting_star"] = star_shape & prior_up
    p["bear_engulf"] = (c1 > o1) & (c < o) & (o >= c1) & (c <= o1) & (body > body1) & (body >= 0.4 * atr) & prior_up
    p["bull_engulf"] = (c1 < o1) & (c > o) & (o <= c1) & (c >= o1) & (body > body1) & (body >= 0.4 * atr) & prior_down
    p = p.fillna(False).astype(bool)

    for k in BULLISH:
        p[k + "_conf"] = p[k].shift(1, fill_value=False) & (c > h.shift(1))
    for k in BEARISH:
        p[k + "_conf"] = p[k].shift(1, fill_value=False) & (c < l.shift(1))
    return p


def today(df, atr=None):
    """Patterns on the last bar, patterns confirmed on the last bar (formed the bar before)."""
    if len(df) < 8:
        return [], []
    p = patterns(df.tail(40), None if atr is None else atr.tail(40)).iloc[-1]
    now = [k for k in BULLISH + BEARISH if p[k]]
    conf = [k for k in BULLISH + BEARISH if p[k + "_conf"]]
    return now, conf

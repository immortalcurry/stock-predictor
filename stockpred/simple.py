"""
The beginner-friendly "Simple view".

It answers three plain questions per stock, using only price history:

  1. Which way is it heading?   The TREND over months (not a prediction of
                                 next week, which nobody can reliably call).
  2. How long might that last?  How long past trends like this one lasted,
                                 measured across ~100 chip/tech stocks over 15 years.
  3. Is today's move normal?    Compares the latest week with this stock's usual
                                 week, so a -10% week in a wild stock doesn't cause panic.

Definitions (kept simple on purpose):
  * Uptrend   = the 50-day average price is ABOVE the 200-day average price.
  * Downtrend = the 50-day average price is BELOW the 200-day average price.
  * "Dipping" / "bouncing" = today's price is on the other side of the
    50-day average, i.e. a short-term move against the bigger trend.
These averages smooth out daily noise, so the trend only flips every few months.
"""
from datetime import datetime, timezone

from .checkup import SELL_RULES, big_money, checkup

import numpy as np
import pandas as pd

QUARTER = 63   # trading days in ~3 months
MONTH = 21     # trading days in ~1 month


# ----------------------------------------------------------------------------
# Trend + trend history
# ----------------------------------------------------------------------------
def trend_series(close):
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()
    state = pd.Series(np.where(ma50 > ma200, 1.0, -1.0), index=close.index).where(ma200.notna())
    return state, ma50, ma200


def trend_runs(state):
    """Each unbroken stretch of the same trend: its direction, length (trading days)
    and whether it's still going. The first stretch is dropped because its true
    start happened before we had enough data to see it."""
    s = state.dropna()
    if s.empty:
        return pd.DataFrame(columns=["state", "length", "ongoing"])
    run_id = s.ne(s.shift()).cumsum()
    g = s.groupby(run_id)
    df = pd.DataFrame({"state": g.first(), "length": g.size()}).reset_index(drop=True)
    df["ongoing"] = False
    df.loc[df.index[-1], "ongoing"] = True
    return df.iloc[1:]


def history_stats(prices, tickers):
    """What happened after uptrends and downtrends, pooled over many stocks."""
    rows, runs = [], []
    for t in tickers:
        c = prices[t]["Close"].astype(float)
        if len(c) < 260:
            continue
        state, ma50, _ = trend_series(c)
        rows.append(pd.DataFrame({
            "state": state,
            "dip": (c < ma50).astype(float),
            "week": c.shift(-5) / c - 1,
            "quarter": c.shift(-QUARTER) / c - 1,
        }).dropna(subset=["state"]))
        runs.append(trend_runs(state))
    allr = pd.concat(rows)
    out = {"runs": pd.concat(runs, ignore_index=True), "by_state": {}}
    for s in (1.0, -1.0):
        d = allr[allr["state"] == s]
        q, w = d["quarter"].dropna(), d["week"].dropna()
        out["by_state"][s] = {
            "p_up_quarter": float((q > 0).mean()), "median_quarter": float(q.median()),
            "p_up_week": float((w > 0).mean()), "n": len(q),
        }
    return out


def remaining_trend(runs, state, age):
    """Among past trends of the same direction that had already lasted `age` days:
    how many more days did they typically last, and how many were still going
    a month later? Returns (median_more_days, p_still_in_1_month) or Nones."""
    same = runs[(runs["state"] == state) & (runs["length"] > age)]
    done = same[~same["ongoing"]]
    if len(done) < 15:
        return None, None
    more = float((done["length"] - age).median())
    # Ongoing trends that are younger than age+1 month can't tell us yet; skip them.
    decided = same[~same["ongoing"] | (same["length"] > age + MONTH)]
    p_month = float((decided["length"] > age + MONTH).mean())
    return more, p_month


# ----------------------------------------------------------------------------
# Plain-English helpers
# ----------------------------------------------------------------------------
def human_days(d):
    """Trading days -> 'about 3 weeks'."""
    if d is None or np.isnan(d):
        return "unknown"
    if d < 7:
        n = max(1, round(d))
        return f"about {n} day{'s' if n != 1 else ''}"
    if d < 40:
        n = max(1, round(d / 5))
        return f"about {n} week{'s' if n != 1 else ''}"
    n = max(1, round(d / 21))
    return f"about {n} month{'s' if n != 1 else ''}"


def short_days(d):
    """Trading days -> '3 mo' / '2 wk' / '4 d' for tight spaces."""
    if d is None or np.isnan(d):
        return ""
    return f"{round(d)} d" if d < 7 else f"{round(d / 5)} wk" if d < 40 else f"{round(d / 21)} mo"


def money(x):
    return f"${x:,.0f}" if x >= 1000 else f"${x:,.2f}"


def wildness(typical_week):
    if typical_week < 0.04:
        return "Calm"
    if typical_week < 0.07:
        return "Normal"
    if typical_week < 0.11:
        return "Wild"
    return "Very wild"


def move_size_word(ret, typical):
    z = abs(ret) / typical if typical > 0 else 0
    if z < 1:
        return "a normal-sized move"
    if z < 2:
        return "bigger than usual"
    return "an unusually big move"


# ----------------------------------------------------------------------------
# One card per stock
# ----------------------------------------------------------------------------
def _price_card(ticker, close, row, hist, holding, short_history, cal_days_to_date):
    """Everything the Simple view says about one stock, as a dict."""
    c = close.astype(float)
    price = float(c.iloc[-1])
    state, ma50, _ = trend_series(c)
    # "Normal" is measured over the past year, so one crazy week doesn't
    # redefine what normal looks like.
    daily = c.pct_change().dropna().tail(250)
    vol = float(daily.std()) if len(daily) >= 60 else float(row["vol_20"])
    typical_week = vol * np.sqrt(5)
    ret_5 = float(c.iloc[-1] / c.iloc[-6] - 1) if len(c) > 6 else np.nan
    card = {
        "ticker": ticker, "holding": holding, "price": price, "short_history": short_history,
        "ret_5": ret_5, "typical_week": typical_week, "wild": wildness(typical_week),
        "move_word": move_size_word(ret_5, typical_week) if not np.isnan(ret_5) else "",
        "low_week": price * (1 + row["q10"]), "high_week": price * (1 + row["q90"]),
        # A random-walk rule of thumb: a move of size m usually needs about (m / daily vol)^2 days
        "days_for_10pct": (0.10 / vol) ** 2 if vol > 0 else np.nan,
        "earn_days": row["days_to_earnings"], "earn_date": None,
    }
    if not np.isnan(card["earn_days"]):
        card["earn_date"] = cal_days_to_date(int(card["earn_days"]))

    s = state.iloc[-1]
    if np.isnan(s):
        card.update(trend=0, arrow="⚪", label="Not enough history yet",
                    trend_text="It needs about 10 months of prices before a trend can be measured.")
        return card

    run_id = state.ne(state.shift()).cumsum()
    age = int((run_id == run_id.iloc[-1]).sum())
    first_run = run_id.iloc[-1] == run_id.dropna().iloc[0]   # trend started before our data
    dip = price < float(ma50.iloc[-1])
    up = s > 0
    card["trend"] = 1 if up else -1
    card["arrow"] = "🟢 ⬆" if up else "🔴 ⬇"
    card["label"] = ("Uptrend" if up else "Downtrend") + (
        (", but dipping right now" if dip else ", still going") if up else
        (", but bouncing right now" if not dip else ", still going"))
    since = c.index[-age].strftime("%b %Y")
    card["age_text"] = (f"{'at least ' if first_run else ''}{human_days(age)} "
                        f"(since {since})")
    card["age_short"] = ("≥" if first_run else "") + short_days(age)
    more, p_month = remaining_trend(hist["runs"], s, age)
    card["more_days"], card["p_month"] = more, p_month
    word = "uptrends" if up else "downtrends"
    if more is not None:
        card["how_long"] = (f"Past {word} in these stocks that had already lasted this long went on for "
                            f"{human_days(more)} more (middle case). Chance it's still "
                            f"{'an uptrend' if up else 'a downtrend'} in 1 month: {p_month:.0%}.")
    else:
        card["how_long"] = f"Not enough past {word} this old to say how long it usually lasts."
    return card


def market_weather(prices):
    spy = prices["SPY"]["Close"].astype(float)
    state, _, _ = trend_series(spy)
    vix = float(prices["^VIX"]["Close"].iloc[-1]) if "^VIX" in prices else np.nan
    if np.isnan(vix):
        mood = "unknown"
    elif vix < 15:
        mood = "Calm"
    elif vix < 20:
        mood = "Normal"
    elif vix < 30:
        mood = "Nervous"
    else:
        mood = "Fearful"
    smh = prices["SMH"]["Close"].astype(float) if "SMH" in prices else spy
    return {"spy_trend": "Uptrend" if state.iloc[-1] > 0 else "Downtrend",
            "spy_week": float(spy.iloc[-1] / spy.iloc[-6] - 1),
            "chips_week": float(smh.iloc[-1] / smh.iloc[-6] - 1),
            "vix": vix, "mood": mood}


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def stock_card(ticker, close, row, hist, holding, short_history, cal_days_to_date, fund, peers):
    """Price/trend facts plus the long-term checkup."""
    card = _price_card(ticker, close, row, hist, holding, short_history, cal_days_to_date)
    c = close.astype(float)
    card["price_1y"] = float(c.iloc[-1] / c.iloc[-253] - 1) if len(c) > 253 else None
    card["name"] = (fund or {}).get("longName") or ticker
    card["check"] = checkup(fund or {}, peers, card["price_1y"], card.get("trend", 0))
    hi = (fund or {}).get("fiftyTwoWeekHigh")
    card["off_high"] = card["price"] / hi - 1 if hi else None
    return card


ICON = {1: "✅", 0: "➖", -1: "⚠️", -2: "❌", None: "❔"}


def history_sentence(hist):
    u, d = hist["by_state"][1.0], hist["by_state"][-1.0]
    return (f"Across ~100 chip and tech stocks since 2011, stocks in an uptrend were higher 3 months later "
            f"{u['p_up_quarter']:.0%} of the time, and stocks in a downtrend {d['p_up_quarter']:.0%}. "
            f"So the price trend says where a stock has been, not where it's going. That's why the "
            f"verdicts here are based mainly on the business itself.")


def render_markdown(cards, market, hist, asof, synthetic, refresh_url):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    L = [f"# Your long-term stock checkup: {asof} close", "",
         f"_Updated {now}. Not investment advice. [🔄 Refresh now]({refresh_url}) "
         f"(tap **Run workflow**, wait ~5 minutes)._", ""]
    if synthetic:
        L += ["> **SYNTHETIC TEST DATA.** Not real companies.", ""]
    L += [f"**Market:** {market['spy_trend'].lower()}, {market['spy_week']:+.1%} this week · chips "
          f"{market['chips_week']:+.1%} · mood: {market['mood']} (VIX {market['vix']:.0f})", ""]
    for cd in [c for c in cards if c["holding"]]:
        ck = cd["check"]
        L += [f"## ★ {cd['ticker']}: **{ck['label']}**", "",
              f"{money(cd['price'])} · {cd['arrow']} {cd['label'].lower()} · last 5 days {cd['ret_5']:+.1%}", "",
              f"**Why:** {ck['reason']}", ""]
        for a in ck["areas"].values():
            L.append(f"- {ICON[a['score']]} **{a['title']}** " + " ".join(a["why"]))
        if ck["watch"]:
            L.append(f"- 👀 **Watch for:** " + "; ".join(ck["watch"]) + ".")
        L.append("")
    L += ["## Everything else", "", "| Stock | Checkup | Trend | Last 5 days |", "|---|---|---|---|"]
    for cd in [c for c in cards if not c["holding"]]:
        L.append(f"| **{cd['ticker']}** | {cd['check']['label']} | {cd['arrow']} | {cd['ret_5']:+.1%} |")
    L += ["", "## Rules of thumb", ""] + [f"- **{q}** {a}" for q, a in SELL_RULES] + [""]
    return L

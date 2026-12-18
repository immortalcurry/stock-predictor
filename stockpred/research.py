"""
Two honest tests on ~100 chip/tech stocks over ~15 years of daily prices.

1. TURNING-POINT RISK
   When a stock has climbed well off a recent low, do common "warning signs"
   tell you it's about to give a big part of that climb back?
     * Climbing  = the price is at least 1.5 "typical months" above its lowest close
                   of the past 3 months (a typical month = this stock's normal
                   1-month move, so wild and calm stocks are treated fairly).
     * Sharp drop = within the next month (21 trading days) the price closed at
                   least 1 typical month BELOW today's price. (A fixed-size drop,
                   so bigger climbs don't automatically look "safer".)
     * Warning signs (each one is yes/no):
         - Overheated: RSI(14) of 70 or more (lots of up days in a row)
         - Stretched:  price more than 1.5 typical months above its 50-day average
         - Losing steam: price has slipped below its 10-day average
   We compare how often a sharp drop followed with 0, 1, 2 or 3 signs.
   The rule for "the meter is useful" is fixed BEFORE looking at results: with
   2-3 signs the give-back rate must be at least 5 percentage points higher
   than with 0-1 signs, in BOTH the older period (to 2021) and the newer one
   (2022 on), and the next-month return must be lower too.

2. SAFETY LINE (a trailing stop) and TAKING PROFITS IN STAGES
   Buy on many dates, hold up to a year, and compare:
     * Just hold for a year
     * Safety line: sell if the price closes below (highest close since you
       bought) minus m typical months, for several m
     * Fixed trailing stops of 15% and 25%
     * Profit plan: sell 1/3 at +2 typical months, 1/3 at +4, and keep the
       rest with the safety line
   The default line shown in the app is picked on the older period only (of the
   lines that at least halved the chance of a 30%+ loss, the one that sold least
   often), and the newer period is reported as the honest check.

Caveat that applies to every number here: these are stocks that exist and are
popular TODAY. Stocks that collapsed and disappeared are missing, which makes
"just hold" look better than it really was.
"""
import numpy as np
import pandas as pd

LOOKBACK_LOW = 63      # 3 months
FWD = 21               # 1 month
MIN_CLIMB = 1.5        # typical months above the 3-month low
DROP = 1.0             # a "sharp drop" = 1 typical month below today
SPLIT = pd.Timestamp("2022-01-01")
COST = 0.001
TRAIL_MS = [1.5, 2.0, 2.5, 3.0]
HOLD_DAYS = 252
ENTRY_EVERY = 10


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def signals(close):
    """Per-day climb/warning-sign frame for one stock (no future data used)."""
    c = close.astype(float).dropna()
    r = np.log(c).diff()
    vol = r.rolling(250, min_periods=120).std()
    month = vol * np.sqrt(21)
    low = c.rolling(LOOKBACK_LOW, min_periods=LOOKBACK_LOW).min()
    ma50, ma10 = c.rolling(50).mean(), c.rolling(10).mean()
    climb_m = np.log(c / low) / month
    df = pd.DataFrame({
        "close": c, "low": low, "month": month, "climb": c / low - 1, "climb_m": climb_m,
        "rsi": rsi(c),
        "overheated": (rsi(c) >= 70).astype(float),
        "stretched": (np.log(c / ma50) > 1.5 * month).astype(float),
        "losing_steam": (c < ma10).astype(float),
    })
    df["n_signs"] = df[["overheated", "stretched", "losing_steam"]].sum(axis=1)
    df["climbing"] = (climb_m >= MIN_CLIMB) & ma50.notna() & month.notna()
    return df


def _outcomes(df):
    c = df["close"]
    # Lowest close over the NEXT 21 days (not including today)
    fut_min = c[::-1].rolling(FWD, min_periods=FWD).min()[::-1].shift(-1)
    drop_line = c * np.exp(-DROP * df["month"])
    df = df.copy()
    df["gave_back"] = np.where(fut_min.notna(), (fut_min <= drop_line).astype(float), np.nan)
    df["fwd_1m"] = c.shift(-FWD) / c - 1
    return df


def turning_point_study(prices, tickers):
    rows = []
    for t in tickers:
        if t not in prices or len(prices[t]) < 400:
            continue
        d = _outcomes(signals(prices[t]["Close"]))
        d = d[d["climbing"] & d["gave_back"].notna()]
        d["ticker"] = t
        rows.append(d[["ticker", "n_signs", "overheated", "stretched", "losing_steam",
                       "gave_back", "fwd_1m", "climb_m"]])
    if not rows:
        return None
    a = pd.concat(rows)
    a["period"] = np.where(a.index < SPLIT, "older", "newer")

    def table(x):
        out = []
        for k in range(4):
            s = x[x["n_signs"] == k]
            out.append({"signs": k, "n": int(len(s)),
                        "gave_back": float(s["gave_back"].mean()) if len(s) else None,
                        "fwd_1m": float(s["fwd_1m"].median()) if len(s) else None})
        return out

    def lift(x):
        lo, hi = x[x["n_signs"] <= 1], x[x["n_signs"] >= 2]
        return {"low_signs_gave_back": float(lo["gave_back"].mean()),
                "high_signs_gave_back": float(hi["gave_back"].mean()),
                "low_signs_fwd": float(lo["fwd_1m"].mean()),
                "high_signs_fwd": float(hi["fwd_1m"].mean()),
                "n_low": int(len(lo)), "n_high": int(len(hi))}

    per_sign = {}
    for s in ["overheated", "stretched", "losing_steam"]:
        y, n = a[a[s] == 1], a[a[s] == 0]
        per_sign[s] = {"with": float(y["gave_back"].mean()), "without": float(n["gave_back"].mean()),
                       "n": int(len(y))}
    periods = {p: lift(a[a["period"] == p]) for p in ("older", "newer")}
    useful = all(v["high_signs_gave_back"] - v["low_signs_gave_back"] >= 0.05 and
                 v["high_signs_fwd"] < v["low_signs_fwd"] for v in periods.values())
    return {
        "base_rate": float(a["gave_back"].mean()), "n": int(len(a)),
        "n_stocks": int(a["ticker"].nunique()),
        "since": str(a.index.min().date()),
        "by_signs": table(a), "by_signs_older": table(a[a["period"] == "older"]),
        "by_signs_newer": table(a[a["period"] == "newer"]),
        "periods": periods, "per_sign": per_sign, "useful": bool(useful),
    }


# ----------------------------------------------------------------------------
# Safety line / profit-taking simulation
# ----------------------------------------------------------------------------
def _simulate(path, month, rule):
    """path = closes from the buy day (index 0) through up to HOLD_DAYS later.
    Returns (return, exit_index or None). Cash after selling earns nothing."""
    p0 = path[0]
    if rule == "hold":
        return path[-1] / p0 - 1, None
    peak = np.maximum.accumulate(path)
    if rule.startswith("trail_m"):
        line = peak * np.exp(-float(rule[7:]) * month)
    elif rule.startswith("trail_pct"):
        line = peak * (1 - float(rule[9:]) / 100)
    elif rule == "staged":
        return _staged(path, month)
    else:
        raise ValueError(rule)
    hit = np.nonzero(path[1:] < line[1:])[0]
    if len(hit):
        k = hit[0] + 1
        return path[k] / p0 * (1 - COST) - 1, k
    return path[-1] / p0 - 1, None


def _staged(path, month, m=2.5):
    p0 = path[0]
    t1, t2 = p0 * np.exp(2 * month), p0 * np.exp(4 * month)
    peak = np.maximum.accumulate(path)
    line = peak * np.exp(-m * month)
    left, cash, stage = 1.0, 0.0, 0
    for k in range(1, len(path)):
        px = path[k]
        if stage == 0 and px >= t1:
            cash += (1 / 3) * px / p0 * (1 - COST); left -= 1 / 3; stage = 1
        if stage == 1 and px >= t2:
            cash += (1 / 3) * px / p0 * (1 - COST); left -= 1 / 3; stage = 2
        if px < line[k]:
            return cash + left * px / p0 * (1 - COST) - 1, k
    return cash + left * path[-1] / p0 - 1, None


RULES = ["hold"] + [f"trail_m{m}" for m in TRAIL_MS] + ["trail_pct15", "trail_pct25", "staged"]


def safety_line_study(prices, tickers):
    recs = []
    for t in tickers:
        if t not in prices:
            continue
        c = prices[t]["Close"].astype(float).dropna()
        if len(c) < 250 + HOLD_DAYS + 63:
            continue
        v = np.log(c).diff().rolling(250, min_periods=120).std().values * np.sqrt(21)
        arr, idx = c.values, c.index
        for i in range(250, len(arr) - HOLD_DAYS - 63, ENTRY_EVERY):
            if np.isnan(v[i]):
                continue
            path = arr[i:i + HOLD_DAYS + 1]
            for rule in RULES:
                ret, k = _simulate(path, v[i], rule)
                regret = None
                if k is not None:
                    # Did the stock end up higher 3 months after we sold?
                    regret = bool(arr[i + k + 63] > arr[i + k])
                recs.append((t, idx[i], rule, ret, k is not None, regret))
    if not recs:
        return None
    df = pd.DataFrame(recs, columns=["ticker", "date", "rule", "ret", "sold", "regret"])
    df["period"] = np.where(df["date"] < SPLIT, "older", "newer")

    def summ(x):
        out = {}
        for rule, g in x.groupby("rule"):
            sold = g[g["sold"]]
            out[rule] = {"mean": float(g["ret"].mean()), "median": float(g["ret"].median()),
                         "p10": float(g["ret"].quantile(0.10)),
                         "big_loss": float((g["ret"] <= -0.30).mean()),
                         "sold": float(g["sold"].mean()),
                         "regret": float(sold["regret"].mean()) if len(sold) else None,
                         "n": int(len(g))}
        return out

    older, newer = summ(df[df["period"] == "older"]), summ(df[df["period"] == "newer"])
    # Pick the default line on the OLDER period only, for the goal "protect my money
    # without being shaken out by normal swings": among all line rules that cut the
    # chance of losing 30%+ at least in HALF compared with just holding, the one that
    # sold least often (fewest false alarms). History of this choice: v4.0 used "best
    # median + 10th percentile", which picked a line so tight it sold ~90% of the time,
    # and "widest volatility line" left wild stocks like CRWV with a line 50% below
    # the price. Both were replaced for those reasons; the 2022+ period stays the check.
    lines = [f"trail_m{m}" for m in TRAIL_MS] + ["trail_pct15", "trail_pct25"]
    halved = [k for k in lines if older[k]["big_loss"] <= 0.5 * older["hold"]["big_loss"]]
    pick = min(halved, key=lambda k: older[k]["sold"]) if halved else "trail_pct15"
    return {"older": older, "newer": newer, "all": summ(df), "pick": pick,
            "n_entries": int((df["rule"] == "hold").sum()), "n_stocks": int(df["ticker"].nunique()),
            "since": str(df["date"].min().date())}


def run_all(prices, tickers):
    return {"turning": turning_point_study(prices, tickers),
            "safety": safety_line_study(prices, tickers)}


def current_state(close, study):
    """Today's climb and warning signs for one stock, plus the historical rate
    of a sharp drop for stocks in the same situation."""
    df = signals(close)
    last = df.iloc[-1]
    if np.isnan(last["month"]) or np.isnan(last["low"]):
        return None
    c = close.astype(float).dropna()
    window = c.iloc[-LOOKBACK_LOW:]
    out = {
        "climbing": bool(last["climbing"]), "climb": float(last["climb"]),
        "climb_m": float(last["climb_m"]),
        "low_price": float(last["low"]), "low_date": window.idxmin().strftime("%Y-%m-%d"),
        "rsi": float(last["rsi"]) if not np.isnan(last["rsi"]) else None,
        "signs": {k: bool(last[k]) for k in ("overheated", "stretched", "losing_steam")},
        "n_signs": int(last["n_signs"]),
        "drop_size": float(1 - np.exp(-DROP * last["month"])),
        "month": float(last["month"]),
    }
    if study:
        row = study["by_signs"][out["n_signs"]]
        out["rate"] = row["gave_back"] if row["n"] >= 200 else None
        out["base"] = study["base_rate"]
    return out

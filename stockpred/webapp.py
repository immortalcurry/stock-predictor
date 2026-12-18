"""
Writes docs/data.json: everything the phone app (docs/index.html + app.js)
shows. The page itself is static; only this file changes on each refresh.

Your own positions (buy price, shares, date) are NOT in here. They are typed into
the app and stay in your phone's browser storage, because this repo and site are public.
"""
import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .checkup import SELL_RULES
from . import research
from .simple import history_sentence

N_DAYS = 504     # ~2 years of daily closes per stock (chart + safety line)


def _clean(x):
    """Make numpy/pandas values JSON-safe (NaN -> null)."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if (math.isnan(x) or math.isinf(x)) else round(float(x), 6)
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d")
    return x


def _round_px(v):
    if v is None or np.isnan(v):
        return None
    return round(float(v), 2 if v >= 10 else 4)


CARD_KEYS = ["ticker", "name", "holding", "price", "ret_5", "typical_week", "wild", "move_word",
             "low_week", "high_week", "earn_days", "earn_date", "trend", "label", "age_text",
             "how_long", "more_days", "p_month", "price_1y", "off_high", "short_history"]


def build(cards, rows, prices, market, hist, study, asof, synthetic, model_line, repo, groups):
    cal = prices["SPY"].index[-N_DAYS:]
    stocks = []
    by_ticker = {r["ticker"]: r for r in rows}
    for cd in cards:
        t = cd["ticker"]
        c = prices[t]["Close"].astype(float)
        r = by_ticker.get(t, {})
        s = {k: cd.get(k) for k in CARD_KEYS}
        s["group"] = groups.get(t, "")
        s["chg_1d"] = float(c.iloc[-1] / c.iloc[-2] - 1) if len(c) > 2 else None
        s["low_1d"] = cd["price"] * (1 + r["q10_1d"]) if "q10_1d" in r else None
        s["high_1d"] = cd["price"] * (1 + r["q90_1d"]) if "q90_1d" in r else None
        ck = cd["check"]
        s["check"] = {"verdict": ck["verdict"], "label": ck["label"], "color": ck["color"],
                      "reason": ck["reason"], "watch": ck["watch"],
                      "areas": [{"title": a["title"], "score": a["score"], "why": " ".join(a["why"])}
                                for a in ck["areas"].values()]}
        s["turning"] = research.current_state(c, (study or {}).get("turning"))
        s["closes"] = [_round_px(v) for v in c.reindex(cal).values]
        stocks.append(s)

    safety = (study or {}).get("safety")
    turning = (study or {}).get("turning")
    data = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asof": str(asof), "synthetic": bool(synthetic), "model_line": model_line,
        "repo": repo, "workflow_url": f"https://github.com/{repo}/actions/workflows/daily-predict.yml",
        "market": market,
        "history_sentence": history_sentence(hist),
        "rules": [list(x) for x in SELL_RULES],
        "research": {"turning": turning, "safety": safety},
        "dates": [d.strftime("%Y-%m-%d") for d in cal],
        "stocks": stocks,
    }
    return _clean(data)


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path.stat().st_size

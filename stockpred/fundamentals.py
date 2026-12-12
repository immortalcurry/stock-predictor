"""
Company fundamentals, insider trades and big-fund holdings, all free via Yahoo
Finance (whose insider and fund data comes from SEC filings: Form 4 and 13F).

Everything is cached for ~20 hours under data/cache/fundamentals/ so repeated
runs don't hammer Yahoo. Any piece that can't be downloaded is left as None,
and the checkup simply says "unknown" for it.
"""
import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

INFO_KEYS = [
    "marketCap", "enterpriseValue", "totalDebt", "totalCash", "totalRevenue", "revenueGrowth",
    "grossMargins", "operatingMargins", "profitMargins", "ebitda", "freeCashflow", "operatingCashflow",
    "trailingPE", "forwardPE", "enterpriseToRevenue", "enterpriseToEbitda", "fiftyTwoWeekHigh",
    "fiftyTwoWeekLow", "targetMeanPrice", "recommendationKey", "numberOfAnalystOpinions",
    "heldPercentInsiders", "heldPercentInstitutions", "longName", "sector", "industry",
    "sharesOutstanding", "currentPrice",
]


def _num(x):
    try:
        x = float(x)
        return None if math.isnan(x) or math.isinf(x) else x
    except (TypeError, ValueError):
        return None


def _row(df, *names):
    """First matching row of a Yahoo financial statement, newest quarter first."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    for n in names:
        if n in df.index:
            s = pd.to_numeric(df.loc[n], errors="coerce")
            s.index = pd.to_datetime(s.index)
            return s.sort_index(ascending=False)
    return None


def _ttm(s):
    """Sum of the latest 4 quarters (trailing twelve months)."""
    if s is None or s.dropna().shape[0] < 4:
        return None
    return _num(s.dropna().iloc[:4].sum())


def _yoy(s):
    """Latest quarter vs the same quarter a year earlier (ratio - 1)."""
    if s is None:
        return None
    s = s.dropna()
    if len(s) < 5 or not s.iloc[4]:
        return None
    return _num(s.iloc[0] / abs(s.iloc[4]) - 1) if s.iloc[4] > 0 else None


def fetch_one(ticker):
    import yfinance as yf
    t = yf.Ticker(ticker)
    out = {"ticker": ticker, "fetched": datetime.utcnow().isoformat(timespec="minutes")}

    # ---- headline numbers ----
    try:
        info = t.get_info() or {}
    except Exception as e:
        print(f"  {ticker}: info unavailable ({e})")
        info = {}
    for k in INFO_KEYS:
        v = info.get(k)
        out[k] = v if isinstance(v, str) else _num(v)

    # ---- quarterly statements (for trends) ----
    try:
        inc, bal = t.quarterly_income_stmt, t.quarterly_balance_sheet
        rev = _row(inc, "Total Revenue", "Operating Revenue")
        opi = _row(inc, "Operating Income", "EBIT")
        intr = _row(inc, "Interest Expense", "Interest Expense Non Operating")
        debt = _row(bal, "Total Debt")
        cash = _row(bal, "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents")
        out["rev_ttm"] = _ttm(rev)
        out["rev_yoy_q"] = _yoy(rev)
        out["ebit_ttm"] = _ttm(opi)
        out["interest_ttm"] = abs(_ttm(intr)) if _ttm(intr) is not None else None
        out["debt_yoy"] = _yoy(debt)
        out["debt_latest"] = _num(debt.dropna().iloc[0]) if debt is not None and len(debt.dropna()) else None
        out["cash_latest"] = _num(cash.dropna().iloc[0]) if cash is not None and len(cash.dropna()) else None
        # Operating margin now vs a year ago
        if rev is not None and opi is not None:
            m = (opi / rev).dropna()
            out["op_margin_q"] = _num(m.iloc[0]) if len(m) else None
            out["op_margin_q_year_ago"] = _num(m.iloc[4]) if len(m) >= 5 else None
    except Exception as e:
        print(f"  {ticker}: statements unavailable ({e})")

    # ---- insiders (SEC Form 4) ----
    try:
        it = t.insider_transactions
        if it is not None and not it.empty:
            it = it.copy()
            it["Start Date"] = pd.to_datetime(it["Start Date"])
            recent = it[it["Start Date"] >= pd.Timestamp(datetime.utcnow() - timedelta(days=182))]
            text = recent["Text"].astype(str).str.lower()
            val = pd.to_numeric(recent["Value"], errors="coerce").fillna(0)
            buys, sells = text.str.contains("purchase"), text.str.contains("sale")
            out["insider_buy_value"] = _num(val[buys].sum())
            out["insider_sell_value"] = _num(val[sells].sum())
            out["insider_buyers"] = int(recent.loc[buys, "Insider"].nunique())
            out["insider_sellers"] = int(recent.loc[sells, "Insider"].nunique())
        else:
            out["insider_buy_value"] = out["insider_sell_value"] = None
    except Exception as e:
        print(f"  {ticker}: insider data unavailable ({e})")

    # ---- big funds (SEC 13F) ----
    try:
        ih = t.institutional_holders
        if ih is not None and not ih.empty and "pctChange" in ih:
            ch = pd.to_numeric(ih["pctChange"], errors="coerce")
            out["funds_top"] = int(len(ih))
            out["funds_added"] = int((ch > 0.02).sum())
            out["funds_cut"] = int((ch < -0.02).sum())
            out["funds_names_added"] = ih.loc[ch > 0.02, "Holder"].astype(str).head(3).tolist()
            out["funds_names_cut"] = ih.loc[ch < -0.02, "Holder"].astype(str).head(3).tolist()
            out["funds_report_date"] = str(pd.to_datetime(ih["Date Reported"]).max().date())
    except Exception as e:
        print(f"  {ticker}: fund holdings unavailable ({e})")
    return out


def load_fundamentals(tickers, cache_dir, max_age_hours=20):
    cache = Path(cache_dir) / "fundamentals"
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for tk in tickers:
        p = cache / f"{tk.replace('^', '')}.json"
        if p.exists() and time.time() - p.stat().st_mtime < max_age_hours * 3600:
            out[tk] = json.loads(p.read_text())
            continue
        print(f"  fundamentals: {tk}")
        try:
            d = fetch_one(tk)
            p.write_text(json.dumps(d))
        except Exception as e:
            print(f"  {tk}: fundamentals failed ({e})")
            d = json.loads(p.read_text()) if p.exists() else {"ticker": tk}
        out[tk] = d
        time.sleep(0.5)   # be polite to Yahoo
    return out


def synthetic_fundamentals(tickers, seed=3):
    """Fake numbers for the offline test (`--synthetic`)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = {}
    for tk in tickers:
        rev = float(rng.uniform(1e9, 1e11))
        debt = float(rev * rng.uniform(0, 3))
        out[tk] = {
            "ticker": tk, "marketCap": rev * rng.uniform(2, 20), "totalRevenue": rev, "totalDebt": debt,
            "totalCash": float(rev * rng.uniform(0.05, 0.8)), "ebitda": float(rev * rng.uniform(-0.1, 0.5)),
            "freeCashflow": float(rev * rng.uniform(-0.6, 0.3)), "revenueGrowth": float(rng.uniform(-0.2, 1.5)),
            "operatingMargins": float(rng.uniform(-0.3, 0.45)), "enterpriseToRevenue": float(rng.uniform(1, 25)),
            "forwardPE": float(rng.uniform(10, 80)), "ebit_ttm": float(rev * rng.uniform(-0.2, 0.4)),
            "interest_ttm": float(debt * 0.07), "debt_yoy": float(rng.uniform(-0.2, 2.0)),
            "rev_yoy_q": float(rng.uniform(-0.2, 1.5)), "op_margin_q": float(rng.uniform(-0.3, 0.45)),
            "op_margin_q_year_ago": float(rng.uniform(-0.3, 0.45)),
            "insider_buy_value": float(rng.choice([0, 0, 0, 2e6])), "insider_sell_value": float(rng.uniform(0, 3e8)),
            "insider_buyers": int(rng.integers(0, 2)), "insider_sellers": int(rng.integers(0, 6)),
            "funds_top": 10, "funds_added": int(rng.integers(0, 8)), "funds_cut": int(rng.integers(0, 6)),
            "funds_names_added": ["Big Fund A"], "funds_names_cut": ["Big Fund B"], "funds_report_date": "2026-09-30",
            "fiftyTwoWeekHigh": None, "targetMeanPrice": None, "longName": f"{tk} Corp",
        }
    return out

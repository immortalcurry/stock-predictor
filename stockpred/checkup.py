"""
The long-term checkup: Hold / Consider trimming / Watch closely / Avoid adding more.

This is a transparent CHECKLIST, not a trained prediction. Free history of
company financials only goes back ~4-5 years, which is far too little to
test a model properly, so each rule below is a common-sense rule of thumb used
by long-term investors, written so you can see exactly why a stock got its label.

Four areas, each scored from about -2 (bad) to +1 (good):
  1. Money safety  : debt vs earnings, interest burden, cash burn, debt growth
  2. Growth        : is revenue growing? are profit margins improving?
  3. Price vs value: how expensive vs similar companies (price per $1 of sales)
  4. Big money     : insider buying/selling (SEC Form 4), big-fund changes (SEC 13F)
"""
import numpy as np


def big_money(x):
    if x is None:
        return "unknown"
    a = abs(x)
    s = "-" if x < 0 else ""
    if a >= 1e12:
        return f"{s}${a / 1e12:.1f}T"
    if a >= 1e9:
        return f"{s}${a / 1e9:.1f}B"
    if a >= 1e6:
        return f"{s}${a / 1e6:.0f}M"
    return f"{s}${a:,.0f}"


def _g(f, *keys):
    for k in keys:
        v = f.get(k)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return v
    return None


def peer_stats(funds):
    ev = [f.get("enterpriseToRevenue") for f in funds.values()]
    gr = [_g(f, "rev_yoy_q", "revenueGrowth") for f in funds.values()]
    ev = [x for x in ev if x is not None and x > 0]
    gr = [x for x in gr if x is not None]
    return {"ev_rev": float(np.median(ev)) if ev else None, "growth": float(np.median(gr)) if gr else None}


def money_safety(f):
    debt = _g(f, "totalDebt", "debt_latest")
    cash = _g(f, "totalCash", "cash_latest")
    ebitda, fcf = _g(f, "ebitda"), _g(f, "freeCashflow")
    ebit, interest = _g(f, "ebit_ttm"), _g(f, "interest_ttm")
    growth = _g(f, "rev_yoy_q", "revenueGrowth")
    if debt is None or cash is None:
        return None, ["Debt and cash figures unavailable."], []
    score, why, watch = 0, [], []
    net = debt - cash
    if net <= 0:
        score += 1
        why.append(f"Has more cash ({big_money(cash)}) than debt ({big_money(debt)}).")
    elif ebitda is None or ebitda <= 0:
        score -= 2
        why.append(f"Owes {big_money(debt)} (only {big_money(cash)} in cash) but isn't making operating "
                   f"earnings yet to pay it back.")
        watch.append("whether it starts earning enough to cover its debt")
    else:
        lev = net / ebitda
        txt = f"Debt minus cash is {big_money(net)}, about {lev:.1f} years of its yearly earnings"
        if lev < 1.5:
            score += 1
            why.append(txt + " (low).")
        elif lev < 3:
            why.append(txt + " (moderate).")
        elif lev < 5:
            score -= 1
            why.append(txt + " (high).")
            watch.append("debt coming down relative to earnings")
        else:
            score -= 2
            why.append(txt + " (very high).")
            watch.append("debt coming down relative to earnings")
    if ebit is not None and interest and interest > 0 and net > 0:
        cover = ebit / interest
        if cover <= 0:
            score -= 1
            why.append(f"It doesn't make an operating profit yet, so it can't pay its {big_money(interest)} "
                       f"yearly interest bill from profits.")
        elif cover < 1.5:
            score -= 1
            why.append(f"Operating profit covers its interest bill only {cover:.1f}× "
                       f"(under 1.5× is risky; interest is {big_money(interest)} a year).")
    if fcf is not None and fcf < 0 and cash:
        months = cash / (-fcf) * 12
        if months < 12:
            score -= 2
            why.append(f"Burning cash: at this pace its cash lasts about {months:.0f} months, so it will likely "
                       f"need to borrow more or sell new shares (which dilutes owners).")
            watch.append("new borrowing or share sales")
        elif months < 24:
            score -= 1
            why.append(f"Burning cash: about {months / 12:.1f} years of cash at this pace.")
    debt_g = _g(f, "debt_yoy")
    if debt_g is not None and debt_g > 0.3 and (growth is None or debt_g > growth + 0.2):
        score -= 1
        why.append(f"Debt grew {debt_g:+.0%} in a year, faster than revenue"
                   + (f" ({growth:+.0%})." if growth is not None else "."))
        watch.append("debt growing faster than revenue")
    return max(-2, min(1, score)), why, watch


def growth_check(f, peers):
    g = _g(f, "rev_yoy_q", "revenueGrowth")
    if g is None:
        return None, ["Revenue growth unavailable."], []
    score, why, watch = 0, [], []
    if g > 0.30:
        score += 1
        why.append(f"Revenue is growing fast: {g:+.0%} vs a year ago.")
        watch.append("revenue growth slowing sharply in the next reports")
    elif g > 0.05:
        why.append(f"Revenue is growing steadily: {g:+.0%} vs a year ago.")
    elif g > -0.05:
        why.append(f"Revenue is flat ({g:+.0%} vs a year ago).")
    else:
        score -= 1
        why.append(f"Revenue is shrinking: {g:+.0%} vs a year ago.")
        watch.append("revenue returning to growth")
    m, m0 = _g(f, "op_margin_q", "operatingMargins"), _g(f, "op_margin_q_year_ago")
    if m is not None and m < 0:
        why.append(f"Still loses money on its operations (operating margin {m:.0%}).")
    if m is not None and m0 is not None:
        if m - m0 > 0.03:
            score += 0.5
            why.append(f"Profit margin improving ({m0:.0%} → {m:.0%}).")
        elif m - m0 < -0.05:
            score -= 0.5
            why.append(f"Profit margin getting worse ({m0:.0%} → {m:.0%}).")
    return max(-1, min(1, round(score))), why, watch


def value_check(f, peers, price_1y):
    ev_rev, g = _g(f, "enterpriseToRevenue"), _g(f, "rev_yoy_q", "revenueGrowth")
    if ev_rev is None or ev_rev <= 0 or not peers["ev_rev"]:
        return None, ["Valuation unavailable."], [], False
    ratio = ev_rev / peers["ev_rev"]
    faster = g is not None and peers["growth"] is not None and g > peers["growth"] + 0.10
    base = (f"You pay about ${ev_rev:.0f} for each $1 of yearly sales, vs ${peers['ev_rev']:.0f} for a typical "
            f"stock on your list")
    if ratio > 2 and not faster:
        score, why = -1, [base + ", without faster growth to justify it. Expensive."]
    elif ratio > 2:
        score, why = 0, [base + ". Pricey, but it is growing faster than most."]
    elif ratio < 0.6:
        score, why = 1, [base + ". Cheap compared with similar companies."]
    else:
        score, why = 0, [base + ". About normal for this group."]
    run_ahead = (price_1y is not None and g is not None and price_1y > 1.0
                 and price_1y > 2 * max(g, 0) + 0.5 and ratio > 1.5)
    if run_ahead:
        why.append(f"The stock is up {price_1y:+.0%} in a year while revenue grew {g:+.0%}: the price has "
                   f"run far ahead of the business.")
    return score, why, [], run_ahead


def big_money_check(f):
    buy, sell = _g(f, "insider_buy_value"), _g(f, "insider_sell_value")
    mcap = _g(f, "marketCap")
    score, why = 0, []
    if buy is None and sell is None:
        why.append("Insider trading data unavailable.")
    else:
        nb = f.get("insider_buyers") or 0
        if buy and nb:
            score += 1
            why.append(f"{nb} insider{'s' if nb > 1 else ''} bought {big_money(buy)} of shares with their own "
                       f"money in the last 6 months (usually a good sign).")
        if sell:
            pct = sell / mcap if mcap else None
            if pct is not None and pct > 0.01:
                score -= 1
                why.append(f"Insiders sold {big_money(sell)} in 6 months ({pct:.1%} of the company). That's a lot.")
            else:
                why.append(f"Insiders sold {big_money(sell)} in 6 months"
                           + (f" ({pct:.2%} of the company)" if pct is not None else "")
                           + ". Routine for tech companies, which pay staff in stock.")
        if not buy and not sell:
            why.append("No insider buying or selling reported in the last 6 months.")
    add, cut = f.get("funds_added"), f.get("funds_cut")
    if add is not None and cut is not None:
        when = f.get("funds_report_date", "")
        line = f"Of its {f.get('funds_top', 10)} biggest fund holders, {add} added shares and {cut} cut back"
        line += f" (filings as of {when}, reported about 6 weeks late)." if when else "."
        if add - cut >= 3:
            score += 0.5
        elif cut - add >= 3:
            score -= 0.5
        why.append(line)
    return max(-1, min(1, round(score))), why, []


VERDICTS = {
    "hold": ("Hold", "up"),
    "watch": ("Watch closely", "mid"),
    "trim": ("Consider trimming", "blue"),
    "avoid": ("Avoid adding more", "down"),
    "unknown": ("Not enough data", "none"),
}


def checkup(f, peers, price_1y, trend):
    """Return a dict with the verdict, reasons per area and what to watch."""
    areas = {}
    for key, title, fn in [("money", "Money safety (debt & cash)", lambda: money_safety(f)),
                           ("growth", "Is the business growing?", lambda: growth_check(f, peers)),
                           ("big", "What insiders & big funds are doing", lambda: big_money_check(f))]:
        s, why, watch = fn()
        areas[key] = {"title": title, "score": s, "why": why, "watch": watch}
    s, why, watch, run_ahead = value_check(f, peers, price_1y)
    areas["value"] = {"title": "Is the price expensive?", "score": s, "why": why, "watch": watch}

    known = [a["score"] for a in areas.values() if a["score"] is not None]
    if len(known) < 2:
        v, reason = "unknown", "Yahoo didn't have enough financial data for this company."
    else:
        total = sum(known)
        if areas["money"]["score"] is not None and areas["money"]["score"] <= -2:
            v = "avoid"
            reason = ("The debt and cash situation is the main risk. If you own it, keep the position small "
                      "enough that a big drop wouldn't hurt you, and don't add more until this improves.")
        elif run_ahead and (areas["value"]["score"] or 0) <= 0:
            v = "trim"
            reason = ("The price has run far ahead of the business. Selling a part (not all) locks in some "
                      "gains and lowers your risk if it falls back.")
        elif total <= -1:
            v = "watch"
            reason = "More warning signs than good signs. Not an emergency, but check each earnings report."
        else:
            v = "hold"
            reason = ("The business looks healthy on these checks. Big price swings alone aren't a reason to sell."
                      if total >= 2 else "No major red flags. Fine to keep holding and check in after earnings.")
    label, color = VERDICTS[v]
    watch = [w for a in areas.values() for w in a["watch"]][:3]
    if trend == -1 and v in ("hold", "watch"):
        watch.append("the price is in a downtrend: fine for a long-term holder if the business stays healthy")
    return {"verdict": v, "label": label, "color": color, "reason": reason, "areas": areas,
            "watch": watch, "run_ahead": run_ahead}


SELL_RULES = [
    ("It went up a lot. Should I sell?",
     "Not just because it went up. Consider selling a PART if (1) it's now a much bigger share of your money "
     "than you planned, or (2) the price has run far ahead of the business (the checkup flags this as "
     "'Consider trimming')."),
    ("It dropped a lot. Should I sell?",
     "Check the business, not the price. If the checkup still says Hold, a drop in a wild stock is normal. "
     "Sell if the reason you bought it breaks: debt piling up, cash running out, or growth stalling."),
    ("When is a good time to buy more?",
     "When the checkup says Hold, the price is not flagged as expensive, and you'd be fine if it fell another "
     "30%. Adding a little at a time (e.g. monthly) beats trying to pick the bottom."),
    ("How much should one stock be?",
     "A common beginner rule: no single wild stock (like NBIS or CRWV) above ~10% of your investing money."),
]

"""Synthetic data in the SAME layout as your raw exports (raw item-level file, raw accuracy report, Blue
Yonder export), so the whole pipeline, including the combine step, can run before you wire in real files.
Numbers are invented: use them to test plumbing, never to judge accuracy.

Built-in truth model: true demand = level x recent drift x holiday shape x noise.
Blue Yonder's (synthetic) forecast is deliberately imperfect: ~40% of items carry a persistent
bias, and its holiday peaks are only half as pronounced as reality.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CW = date(2026, 11, 15)                       # current week for a 2026-11-19 run date
FIRST = date(2025, 10, 5)
LAST = date(2027, 1, 3)
WEEKS = [FIRST + timedelta(weeks=k) for k in range(((LAST - FIRST).days // 7) + 1)]
NAME_POOL = [
    "CHICKEN, BRST DBL RNDM BLS JMB", "SHORTENING, FRYG SOYBN LIQ CLR", "WATER, PRFID PLST BTL SHLF", "CHEESECAKE, TRTL NY 10  14 FZN",
    "POTATO, FRY SHOESTRING 3/8 FZN", "BEEF, GRND 80/20 CHUB FRSH", "LETTUCE, ROMAINE HEARTS 3CT FRSH", "CHEESE, MOZZ SHRD LM PT 4/5LB",
    "BREAD, TEXAS TOAST GARLIC FZN", "SAUCE, MARINARA TOMATO #10", "EGG, LIQUID WHOLE PSTRZD", "PEPPER, BELL RED DICED FRSH",
    "GLOVE, NTRLE MED UNISX PF BLK", "NAPKIN, DINNER 2PLY WHT 1/8 FOLD", "COOKIE, CHOC CHIP DOUGH 2OZ FZN", "SALMON, ATL FILET 6OZ SKNLS FRSH",
    "BACON, SLICED 14/18 APLWD SMKD", "YOGURT, VANILLA LF 6OZ CUP", "BUN, HAMBURGER 4IN SEEDED", "OIL, CANOLA CLR FRY 35LB",
    "SANDWICH, CHIX SSG CHS WAFL IW", "POTATO, SCLPD DHY", "JUICE, ORANGE 100% 4OZ CUP", "TURKEY, BRST ROAST DELI SLCD",
]
MARKETS = [("D3230", "KANSAS CITY", "6I"), ("D1120", "DALLAS", "2B"), ("D4410", "CHICAGO", "3C"), ("D5675", "ATLANTA", "1A"),
           ("D2045", "DENVER", "4D"), ("D6180", "SEATTLE", "5E"), ("D7302", "PHOENIX", "7F"), ("D8815", "BOSTON", "8G")]
CLASSES = ["POULTRY", "DAIRY", "PRODUCE", "BAKERY", "FROZEN ENTREES", "DRY GROCERY", "BEVERAGE", "DISPOSABLES"]


def _hol(week: date, kind: str) -> float:
    """Holiday multiplier keyed by this-year-aligned week. kind: HOS (restaurants) | K12 | PEAKY."""
    t = {date(2026, 11, 22): ("HOS", 1.15), date(2026, 11, 29): ("HOS", 0.9)}
    xm = {date(2026, 12, 6): 1.5, date(2026, 12, 13): 1.4, date(2026, 12, 20): 1.0,
          date(2026, 12, 27): 0.5, date(2027, 1, 3): 0.6}
    k12 = {date(2026, 11, 22): 0.5, date(2026, 12, 6): 1.1, date(2026, 12, 13): 1.0,
           date(2026, 12, 20): 0.2, date(2026, 12, 27): 0.1, date(2027, 1, 3): 0.3}
    if kind == "K12":
        return k12.get(week, 1.0)
    base = xm.get(week, 1.0) * (t[week][1] if week in t else 1.0)
    return 1 + (base - 1) * (2.2 if kind == "PEAKY" else 1.0)


def _aligned(week: date) -> date:
    """Map any week to its this-year-aligned equivalent (shift whole years of 52 weeks)."""
    while week < date(2026, 10, 4):
        week += timedelta(weeks=52)
    return week


# ====================================================================== multi-week world (for outcome tracking)
class DemoWorld:
    """One consistent synthetic world observed over several weekly cycles.

    Truth is generated once for every week; each cycle's exports show history up to that week and a forecast
    after it. Planner Type 7s and any agent Type 7s that were approved earlier appear in later exports, so
    the outcome tracker can be exercised end to end (shadow mode or pilot mode).
    """

    def __init__(self, n_items: int = 150, seed: int = 7, random_forecast: bool = False, random_ids: bool = False,
                 uncoded_seasonal_share: float = 0.0, n_markets: int = 1, risk_cases: bool = False):
        """n_markets > 1 spreads the items over several markets (D3230-KANSAS CITY/6I, D1120-DALLAS/2B, ...).
        risk_cases=True forces some items out of stock and some overstocked on short shelf life."""
        rng = np.random.default_rng(seed)
        self.markets = MARKETS[:max(1, min(n_markets, len(MARKETS)))]
        self.risk_cases = risk_cases
        self.seed, self.n = seed, n_items
        self.forecast_noise = 0.30 if random_forecast else 0.03          # how random each week's forecast is
        self.items: list[dict] = []
        if random_ids:                                   # random item numbers (6 or 7 digits, like real exports) and product names
            numbers = [int(x) for x in rng.choice(np.arange(100000, 9999999), n_items, replace=False)]
            names = [str(x) for x in rng.choice(NAME_POOL, n_items, replace=n_items > len(NAME_POOL))]
        for i in range(n_items):
            kind = str(rng.choice(["HOS", "K12", "PEAKY"], p=[0.65, 0.15, 0.20]))
            p = {
                "i": i, "item": f"{numbers[i]:07d}" if random_ids else f"{1000000 + i * 37:07d}", "kind": kind,
                "name": names[i] if random_ids else f"DEMO ITEM {i:03d}",
                "mu": float(np.clip(rng.lognormal(2.2, 0.8), 1.0, 250)),
                "drift": float(rng.normal(1.0, 0.18)),
                "shelf": int(rng.choice([7, 15, 30, 90, 365, 999])),
                "lead": int(rng.choice([3, 5, 7, 10, 14, 21])),
                "cal": str(rng.choice(["ORD_FIXED_1_7", "ORD_FIXED_4_14", "ORD_FLOAT_14"])),
                "events": bool(rng.random() < 0.75),     # True = demand has holiday seasonality
                "abc": str(rng.choice(["A", "B", "C"])),
            }
            mk = self.markets[i % len(self.markets)]
            p["market"], p["market_name"], p["loc"] = mk[0], mk[1], f"{mk[0]}-{mk[1]}/{mk[2]}"
            p["risk"] = ("stockout" if i % 10 == 0 else "spoil" if i % 10 == 1 else "") if risk_cases else ""
            if p["risk"] == "spoil":
                p["shelf"] = 7
            # items whose demand IS seasonal but that planners never tagged with event codes in the item file
            p["coded"] = p["events"] if uncoded_seasonal_share == 0 else bool(p["events"] and rng.random() >= uncoded_seasonal_share)
            if random_forecast:                                            # every item's forecast is off by a random amount
                p["bias"] = float(np.exp(rng.normal(0, 0.40)))
            else:
                p["bias"] = float(np.exp(rng.normal(0, 0.22))) if rng.random() < 0.4 else float(np.exp(rng.normal(0, 0.04)))
            p["truth"] = {}
            for w in WEEKS:
                shape = _hol(_aligned(w), kind) if p["events"] else 1.0
                level = p["mu"] * (p["drift"] if w >= date(2026, 9, 6) else 1.0)
                p["truth"][w] = max(0.0, float(rng.poisson(max(level * shape, 0.1) * rng.uniform(0.9, 1.1))))
            # planner Type 7s, decided once per item-week: half informed by hindsight, half noise
            p["planner"] = {}
            for w in WEEKS:
                if w >= date(2026, 10, 25) and rng.random() < 0.05:
                    informed = rng.random() < 0.5
                    base = self._fc(p, w)
                    p["planner"][w] = round(0.5 * (p["truth"][w] - base) if informed else float(rng.normal(0, 0.3 * p["mu"])), 2)
            self.items.append(p)

    @staticmethod
    def _fc(p: dict, w: date) -> float:
        shape = _hol(w, p["kind"]) if p["events"] else 1.0
        return p["mu"] * p["bias"] * (1 + 0.5 * (shape - 1))

    def cycle_files(self, out_dir: str | Path, cw: date, agent_t7: dict | None = None) -> dict[str, Path]:
        """Write the RAW exports for one cycle (raw item-level file with many unused columns, raw accuracy
        report, Blue Yonder export), then build the combined clean item file from them.

        Returns {"raw_item", "raw_accuracy", "item" (clean combined file), "by"}.
        """
        from .adapters.prepare import prepare_item_file, write_clean_file
        from .config import load_columns
        agent_t7 = agent_t7 or {}
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        wk_hdr = lambda d: f"{d.month}/{d.day}/{d.year % 100:02d}"
        item_rows, by_rows, fa_rows = [], [], []
        horizon = [w for w in WEEKS if w >= cw]
        spread = self.forecast_noise
        for p in self.items:
            rng = np.random.default_rng([self.seed, p["i"], cw.toordinal()])
            fc = {w: self._fc(p, w) * rng.uniform(1 - spread, 1 + spread) for w in horizon}
            t4 = {w: float(rng.normal(0, 0.05 * p["mu"])) for w in horizon}
            t7 = {w: p["planner"].get(w, 0.0) if (w - cw).days // 7 <= 5 else 0.0 for w in horizon}
            for w in horizon:
                if (p["item"], w) in agent_t7:
                    t7[w] = float(agent_t7[(p["item"], w)])
            total_f = {w: max(0.0, fc[w] + t4[w] + t7[w]) for w in horizon}
            hist = lambda k: p["truth"][cw - timedelta(weeks=k)]
            lag = lambda k: self._fc(p, cw - timedelta(weeks=k)) * rng.uniform(1 - spread, 1 + spread)
            wk_demand = float(np.mean([hist(1), hist(2), hist(3)]))
            on_hand = round(max(0.0, wk_demand * rng.uniform(0.0, 6.0)), 0)
            if p.get("risk") == "stockout":
                on_hand = 0.0
            elif p.get("risk") == "spoil":
                on_hand = round(max(10.0, wk_demand * 6.0), 0)

            # RAW item-level row: real header names, including plenty of columns the engine never uses
            row = {"Market Number": p["market"], "Market Name": p["market_name"], "Product Number": int(p["item"]),
                   "Product Description": p["name"], "Subrole": "A", "Buyer": "102", "Dp": "D01",
                   "PIM Class Description": p.get("category") or CLASSES[p["i"] % len(CLASSES)], "PIM Category Description": "DEMO CATEGORY",
                   "PIM Group Description": "DEMO GROUP", "PFV": "042051", "Vendor Description": f"VENDOR {p['i'] % 12}",
                   "Lead Tm Dys": p["lead"], "Order Cal": p["cal"], "Udc Last Reviewed Date": "2026-01-01",
                   "Shelf Life": p["shelf"], "Status": 0, "Abc": p["abc"], "Lic": 99.5, "Temp Code": "F",
                   "Event": "XMAS26" if p["coded"] else "", "Event 2": "THNKS26" if p["coded"] else "",
                   "Event 3": "NYE27" if p["coded"] else "", "Event 4": "",
                   "School Code": "S2627" if p["kind"] == "K12" else "", "K12/COL >50%": "K12" if p["kind"] == "K12" else "",
                   "HOS%": 0.6, "HC%": 0.2, "IND%": 0.2, "Slow Mover": "", "Low Volume": "", "Pmu": "",
                   "Replacement Item": "0000000", "Birthdate": "2022-03-01", "REVIEW DAY": "WEDNESDAY",
                   "Bi Insert Date": (cw + timedelta(days=4)).isoformat(), "On Hand": on_hand}
            for k in range(5, 0, -1):
                row[f"{k} Wk Ago Base Hist"] = hist(k)
                row[f"Lag Fcst {k} Wk Ago"] = round(lag(k), 2)
                row[f"{k} Wk Ago Net Error"] = round(row[f"Lag Fcst {k} Wk Ago"] - hist(k), 2)
                row[f"{k} Wk Ago Bias"] = round((row[f"Lag Fcst {k} Wk Ago"] - hist(k)) / max(hist(k), 1), 4)
            for k, name in enumerate(["Fcst Cw", "Fcst 1 Wk", "Fcst 2 Wk", "Fcst 3 Wk", "Fcst 4 Wk", "Fcst 5 Wk"]):
                row[name] = round(total_f.get(cw + timedelta(weeks=k), 0.0), 2)
            item_rows.append(row)

            loc, unit = p["loc"], f"{p['item']}-{p['name']}"
            totals = {w: (p["truth"][w] if w < cw else total_f[w]) for w in WEEKS}
            measures = {
                "Total History and Forecast": {wk_hdr(w): round(totals[w], 2) for w in WEEKS},
                "Base History and Base Forecast": {wk_hdr(w): round(p["truth"][w] if w < cw else fc[w], 2) for w in WEEKS},
                "Worksheet Adjustments (7)": {wk_hdr(w): t7[w] for w in horizon if t7[w] != 0},
                "Forecast Overrides (6)": {}, "Promotions (5)": {},
                "Total Reconciliation (4)": {wk_hdr(w): round(t4[w], 2) for w in horizon},
                "Last Year Total History": {wk_hdr(w): p["truth"].get(w - timedelta(weeks=52), np.nan)
                                            for w in WEEKS if w >= date(2026, 10, 4)},
            }
            for name, vals in measures.items():
                by_rows.append({"Loc": loc, "DmdUnit": unit, "DmdGroup": "Total", "Time": name,
                                **{wk_hdr(w): vals.get(wk_hdr(w), "") for w in WEEKS}})
            ra = [row[f"{k} Wk Ago Base Hist"] for k in range(1, 6)]
            rf = [row[f"Lag Fcst {k} Wk Ago"] for k in range(1, 6)]
            f_r, s_r = round(sum(rf)), round(sum(ra))
            net_r, abs_r, denom = f_r - s_r, round(sum(abs(f - a) for f, a in zip(rf, ra))), max(s_r, 1)
            fa_rows.append({"Market Number": p["market"], "Market Name": p["market_name"], "ITEM": int(p["item"]),
                            "ITEM DESC": p["name"], "STATUS": 0, "Legacy/SCPO Owned": "S",
                            "DIV SHELF LIFE DAYS": p["shelf"], "PIM CLASS": p.get("category") or CLASSES[p["i"] % len(CLASSES)],
                            "VENDOR": f"VENDOR {p['i'] % 12}", "FORECAST": f"{f_r:,}", "SALES": f"{s_r:,}",
                            "NET ERROR": f"{net_r:,}", "ABS ERROR": f"{abs_r:,}",
                            "FA": f"{1 - abs_r / denom:.2%}", "BIAS": f"{net_r / denom:.2%}"})
        tag = f"{cw:%Y%m%d}"
        paths = {"raw_item": out / f"raw_item_level_{tag}.xlsx", "raw_accuracy": out / f"raw_accuracy_{tag}.xlsx",
                 "by": out / f"by_export_{tag}.xlsx", "item": out / f"item_level_clean_{tag}.xlsx"}
        pd.DataFrame(item_rows).to_excel(paths["raw_item"], index=False)
        pd.DataFrame(fa_rows).to_excel(paths["raw_accuracy"], index=False)
        pd.DataFrame(by_rows).to_excel(paths["by"], index=False)
        clean, issues, _ = prepare_item_file(paths["raw_item"], paths["raw_accuracy"], load_columns())
        write_clean_file(clean, paths["item"])
        return paths


def make_demo_files(out_dir: str | Path, n_items: int = 6, seed: int = 7, cw: date = CW,
                    random_forecast: bool = True, random_ids: bool = False) -> dict[str, Path]:
    """One cycle of synthetic inputs. Default: 6 items with random demand and a random forecast.
    random_ids=True gives random item numbers and realistic product names instead of DEMO ITEM 000."""
    return DemoWorld(n_items, seed, random_forecast=random_forecast, random_ids=random_ids).cycle_files(out_dir, cw)


# ====================================================================== 5 consecutive weeks of uploads
FIVE_WEEKS = [date(2026, 11, 1) + timedelta(weeks=k) for k in range(5)]


def make_five_week_dataset(out_dir: str | Path, n_markets: int = 4, items_per_market: int = 30, seed: int = 21,
                           weeks: list[date] | None = None, simulate_planners: bool = True,
                           market: tuple[str, str, str] | None = None, item_numbers: list[str] | None = None,
                           item_names: list[str] | None = None, item_attrs: list[dict] | None = None) -> list[dict]:
    """Five weekly sets of the two upload files (item level data + Blue Yonder export), as a planner would upload
    them on five consecutive Mondays. Each later export carries the previous weeks' actual sales (rolling actuals)
    and, with simulate_planners=True, the Type 7 values a stand-in planner approved the week before, so the Track
    record, the weekly learning loop and the pie charts all have something to show.

    Covers several markets (market D3230 <-> Loc D3230-KANSAS CITY/6I), the 'onhand' column, eight categories,
    items forced out of stock or overstocked on a 7-day shelf life, and the Thanksgiving / Christmas event weeks.
    Returns one dict per week: {"week", "item", "by", "folder"}.
    """
    import shutil
    import tempfile
    from .adapters.item_file import read_table

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weeks = weeks or FIVE_WEEKS
    n_items = len(item_numbers) if item_numbers else n_markets * items_per_market
    world = DemoWorld(n_items, seed, random_ids=True, n_markets=1 if market else n_markets, risk_cases=True)
    if market:                                   # one market of your choosing, e.g. ("D9999", "SAMPLE CITY", "9Z")
        world.markets = [market]
        for it in world.items:
            it["market"], it["market_name"], it["loc"] = market[0], market[1], f"{market[0]}-{market[1]}/{market[2]}"
    for i, it in enumerate(world.items):         # your own item numbers / names
        if item_numbers:
            it["item"] = str(item_numbers[i]).zfill(7)
        if item_names:
            it["name"] = item_names[i % len(item_names)]
        if item_attrs:                           # per item: category, shelf (days), risk ("stockout" | "spoil" | "")
            it.update(item_attrs[i % len(item_attrs)])
    agent_t7: dict = {}
    sets = []
    tmp = Path(tempfile.mkdtemp(prefix="five_weeks_"))
    ws = None
    if simulate_planners:
        from . import app_core as core
        ws = core.open_workspace(tmp / "ws")
    try:
        for n, cw in enumerate(weeks, 1):
            folder = out / f"week_{n}_{cw:%Y-%m-%d}"
            folder.mkdir(parents=True, exist_ok=True)
            paths = world.cycle_files(tmp / f"raw_{n}", cw, agent_t7)
            item_p, by_p = folder / f"item_level_data_week{n}.xlsx", folder / f"forecast_export_week{n}.xlsx"
            clean = read_table(paths["item"])
            clean.to_excel(item_p, index=False)
            shutil.copy(paths["by"], by_p)
            sets.append({"week": cw, "item": item_p, "by": by_p, "folder": folder})
            if ws is not None:                     # a stand-in planner: approve HIGH, keep 60% of MED, reject LOW
                res = core.run_weekly(item_p, by_p, ws)
                if not res.stopped:
                    v = core.load_run(res.run_dir)
                    for r in v.proposals.itertuples():
                        if r.confidence == "HIGH":
                            v.store.set(r.row_id, "approve")
                        elif r.confidence == "MED":
                            v.store.set(r.row_id, "edit", round(r.existing_t7 + 0.6 * (r.proposed_t7 - r.existing_t7), 2))
                        else:
                            v.store.set(r.row_id, "reject")
                    v.store.save()
                    for r in core.upload_rows(v).itertuples():
                        agent_t7[(r.key.split("|")[1], r.week)] = float(r.t7_value)
        (out / "README.md").write_text(_five_week_readme(sets, world))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return sets


def _five_week_readme(sets: list[dict], world: "DemoWorld") -> str:
    mk = ", ".join(f"{m[0]} ({m[0]}-{m[1]}/{m[2]})" for m in world.markets)
    lines = ["# 5 weeks of dummy uploads (invented data)", "",
             "Upload each week's two files in order on page 1 of the app, decide on page 3, then move to the next week.",
             "From week 2 on, the Track record and the weekly learning loop fill in; the Error & volume mix pies work from week 1.",
             "", f"Markets: {mk}.", f"Items: {len(world.items)} ({len(world.items) // len(world.markets)} per market), "
             f"{len({p.get('category') or CLASSES[p['i'] % len(CLASSES)] for p in world.items})} categories.",
             "Stock-out cases: " + (", ".join(p["item"] for p in world.items if p.get("risk") == "stockout") or "none") +
             " (onhand = 0). Spoilage cases: " + (", ".join(p["item"] for p in world.items if p.get("risk") == "spoil") or "none") +
             " (about 6 weeks of cover on a short shelf life).",
             "Thanksgiving (THNKS26) and Christmas (XMAS26) fall inside the forecast window.",
             "Later exports already contain the Type 7 values a stand-in planner approved the week before, and last week's actual sales.",
             "", "| Week | Item level data | Forecast export |", "|---|---|---|"]
    for i, x in enumerate(sets, 1):
        lines.append(f"| {i}: {x['week']:%b %d, %Y} | {x['folder'].name}/{x['item'].name} | {x['folder'].name}/{x['by'].name} |")
    return "\n".join(lines) + "\n"

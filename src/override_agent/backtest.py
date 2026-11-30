"""Mini backtest of the LEVEL correction using only the item file's 5 weeks of sales + lag forecasts.

    train weeks : 5, 4, 3 weeks ago  -> compute the correction
    test weeks  : 2, 1 weeks ago     -> apply it to the lag forecast, compare error with and without

What this CAN tell you: whether the direction and size of the correction beat the raw forecast
across thousands of items, and which settings (credibility K, deadband, gains) to start from.
What it CANNOT tell you:
  * holiday shaping (needs last-year shape + weekly snapshots)
  * spoilage / service effects (on-hand is not point-in-time here, so risk shaping is off)
  * anything over more than 2 test weeks.  Keep archiving weekly snapshots: that is the real backtest.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from .config import load_policy
from .engine import check_eligibility
from .level import apply_gain, level_ratio


def backtest_level(items: pd.DataFrame, policy, current_week) -> tuple[dict, pd.DataFrame]:
    rows = []
    for _, r in items.iterrows():
        if check_eligibility(r, current_week, policy):
            continue
        A_tr = [r.get("hist_5"), r.get("hist_4"), r.get("hist_3")]
        F_tr = [r.get("lag_5"), r.get("lag_4"), r.get("lag_3")]
        A_te = np.array([r.get("hist_2"), r.get("hist_1")], dtype=float)
        F_te = np.array([r.get("lag_2"), r.get("lag_1")], dtype=float)
        if np.isnan(A_te).any() or np.isnan(F_te).any():
            continue
        lvl = level_ratio(A_tr, F_tr, policy.level)
        if lvl.n < 2 or max(lvl.mean_actual, 0) < policy.eligibility.min_weekly_volume:
            continue
        r_eff = apply_gain(lvl, policy.risk.up_gain_base, policy.risk.down_gain_base)
        adj = F_te * r_eff
        shelf = r.get("shelf_life")
        rows.append({
            "key": r["key"], "tier": lvl.tier, "acted": lvl.acted, "r_eff": r_eff,
            "shelf_band": "<=30d" if shelf <= 30 else "31-120d" if shelf <= 120 else ">120d",
            "actual": A_te.sum(), "fc_base": F_te.sum(), "fc_adj": adj.sum(),
            "abs_base": np.abs(F_te - A_te).sum(), "abs_adj": np.abs(adj - A_te).sum(),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return {"items": 0}, df
    return _summarise(df), df


def _summarise(df: pd.DataFrame) -> dict:
    def m(d):
        a = d["actual"].sum()
        if a <= 0:
            return {}
        return {
            "items": len(d),
            "wape_base": d["abs_base"].sum() / a, "wape_adj": d["abs_adj"].sum() / a,
            "bias_base": (d["fc_base"].sum() - a) / a, "bias_adj": (d["fc_adj"].sum() - a) / a,
        }
    out = {"all": m(df)}
    t = df[df["acted"]]
    out["touched"] = m(t)
    out["touched_share"] = len(t) / len(df)
    out["touched_improved_share"] = float((t["abs_adj"] < t["abs_base"]).mean()) if len(t) else math.nan
    for col in ("tier", "shelf_band"):
        for k, g in t.groupby(col):
            out[f"touched[{col}={k}]"] = m(g)
    return out


def sweep(items: pd.DataFrame, current_week, config_dir=None) -> pd.DataFrame:
    """Small grid over the three knobs that matter most. Sorted by WAPE improvement on ALL eligible items."""
    grid = itertools.product([0.5, 1.0, 2.0], [0.05, 0.10, 0.15], [0.4, 0.6, 0.8])
    rows = []
    for kscale, deadband, gain in grid:
        base = load_policy(config_dir)
        K = {k: v * kscale for k, v in vars(base.level.K_by_volume_tier).items()}
        pol = load_policy(config_dir, {"level": {"K_by_volume_tier": K, "deadband_pct": deadband},
                                       "risk": {"up_gain_base": gain, "down_gain_base": gain}})
        summ, _ = backtest_level(items, pol, current_week)
        a = summ.get("all", {})
        if not a:
            continue
        rows.append({"K_scale": kscale, "deadband": deadband, "gain": gain,
                     "touched_share": summ["touched_share"],
                     "wape_base": a["wape_base"], "wape_adj": a["wape_adj"],
                     "wape_gain_pts": (a["wape_base"] - a["wape_adj"]) * 100,
                     "bias_base": a["bias_base"], "bias_adj": a["bias_adj"],
                     "touched_improved_share": summ["touched_improved_share"]})
    return pd.DataFrame(rows).sort_values("wape_gain_pts", ascending=False).reset_index(drop=True)

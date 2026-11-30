"""Level correction: how much to scale the forecast, given the last N weeks of sales vs forecast.

    r_raw = sum(actual) / sum(lag forecast)           (over the lookback weeks)
    Z     = N / (N + K[volume tier])                  credibility: trust 3 noisy weeks only partly
    r     = 1 + Z * (r_raw - 1)

The correction is only used if (a) the error has the same sign in at least `min_same_direction_share` of the lookback weeks (3 of 5)
of the weeks (60% by default: 3 of 5), and (b) it clears both a % and an absolute-cases deadband.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


@dataclass
class LevelResult:
    n: int = 0
    mean_actual: float = math.nan
    mean_forecast: float = math.nan
    r_raw: float = 1.0
    z: float = 0.0
    r: float = 1.0                 # shrunk ratio (before risk gains)
    same_dir: int = 0
    tier: str = ""
    acted: bool = False
    why: str = "no_data"           # ok | no_data | not_persistent | deadband


def volume_tier(volume: float, cfg: SimpleNamespace) -> str:
    if volume < cfg.low_tier_max:
        return "low"
    if volume >= cfg.high_tier_min:
        return "high"
    return "mid"


def level_ratio(actual, forecast, cfg: SimpleNamespace) -> LevelResult:
    """`actual` / `forecast` are aligned arrays for the lookback weeks (oldest first). NaN pairs are dropped."""
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(f))
    a, f = a[ok], f[ok]
    res = LevelResult(n=len(a))
    if len(a) < 2 or f.sum() <= 0:
        return res

    res.mean_actual, res.mean_forecast = float(a.mean()), float(f.mean())
    res.tier = volume_tier((res.mean_actual + res.mean_forecast) / 2, cfg)
    K = float(vars(cfg.K_by_volume_tier)[res.tier])
    res.r_raw = float(a.sum() / f.sum())
    res.z = res.n / (res.n + K)
    res.r = 1 + res.z * (res.r_raw - 1)

    direction = np.sign(res.r_raw - 1)
    res.same_dir = int((np.sign(a - f) == direction).sum()) if direction != 0 else 0
    if res.same_dir < math.ceil(cfg.min_same_direction_share * res.n - 1e-9):
        res.why = "not_persistent"
        return res
    if abs(res.r - 1) < cfg.deadband_pct or abs(res.r - 1) * res.mean_forecast < cfg.min_abs_cases:
        res.why = "deadband"
        return res
    res.acted, res.why = True, "ok"
    return res


def apply_gain(level: LevelResult, up_gain: float, down_gain: float) -> float:
    """Scale the ratio's distance from 1 by the risk-shaped gain."""
    if not level.acted:
        return 1.0
    gain = up_gain if level.r > 1 else down_gain
    return 1 + gain * (level.r - 1)

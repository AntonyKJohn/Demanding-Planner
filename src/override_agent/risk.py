"""Spoilage risk and stock-out (service) risk from on-hand stock.

Both are scored 0..1 from days of cover:

    cover_days  = (on_hand + on_order) / (weekly demand / 7)

  spoilage risk: how much of the item's *usable* shelf life the current cover would consume.
      ratio = cover_days / (shelf_life * usable_life_fraction)
      risk  = clip((ratio - spoil_lo) / (spoil_hi - spoil_lo), 0, 1)

  service risk:  how far cover falls short of the days we must bridge before the next receipt.
      need  = lead_time + cycle/2
      risk  = clip((need - cover_days) / need, 0, 1) * abc_weight

Limits to be aware of: without open-PO / in-transit data (`on_order`), service risk is overstated
for long-lead-time items, because stock already on the way is invisible. Export it if you can.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

NO_SHELF_LIFE = 999.0


def parse_cycle_days(order_cal: str, default: float) -> float:
    """ORD_FIXED_4_14 -> 14, ORD_FLOAT_14 -> 14, ORD_FIXED_1_7 -> 7. Last integer wins."""
    nums = re.findall(r"\d+", order_cal or "")
    return float(nums[-1]) if nums else float(default)


@dataclass
class RiskResult:
    available: bool            # on-hand known
    weekly_demand: float
    cover_days: float          # may be inf
    spoil: float               # 0..1
    service: float             # 0..1
    need_days: float
    usable_life_days: float

    def describe(self) -> str:
        if not self.available:
            return "on-hand unknown"
        cd = "no demand" if math.isinf(self.cover_days) else f"{self.cover_days:.1f}d cover"
        return f"{cd}, spoilage {self.spoil:.2f}, stock-out {self.service:.2f}"


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def compute_risk(on_hand: float, on_order: float, weekly_demand: float, shelf_life: float,
                 lead_time_days: float, cycle_days: float, abc: str, risk_cfg: SimpleNamespace) -> RiskResult:
    shelf = shelf_life if (shelf_life and not math.isnan(shelf_life) and shelf_life > 0) else NO_SHELF_LIFE
    usable = shelf * risk_cfg.usable_life_fraction
    lead = 0.0 if (lead_time_days is None or math.isnan(lead_time_days)) else lead_time_days
    need = lead + (cycle_days / 2.0 if risk_cfg.service_horizon_half_cycle else cycle_days)

    if on_hand is None or math.isnan(on_hand):
        return RiskResult(False, weekly_demand, math.nan, 0.0, 0.0, need, usable)

    stock = max(0.0, on_hand) + max(0.0, on_order if on_order == on_order else 0.0)
    daily = weekly_demand / 7.0 if weekly_demand and weekly_demand > 0 else 0.0
    cover = stock / daily if daily > 0 else (math.inf if stock > 0 else 0.0)

    if math.isinf(cover):
        spoil = 1.0 if shelf < NO_SHELF_LIFE else 0.0
        service = 0.0
    else:
        ratio = cover / usable if usable > 0 else 0.0
        spoil = _clip01((ratio - risk_cfg.spoil_lo) / max(1e-9, (risk_cfg.spoil_hi - risk_cfg.spoil_lo)))
        w = _abc_weight(abc, risk_cfg.abc_service_weight)
        service = _clip01((need - cover) / need) * w if need > 0 else 0.0
    return RiskResult(True, weekly_demand, cover, float(spoil), float(service), need, usable)


def _abc_weight(abc: str, table: SimpleNamespace) -> float:
    t = vars(table)
    return float(t.get((abc or "").strip().upper(), t["default"]))


def effective_gains(spoil: float, service: float, risk_cfg: SimpleNamespace) -> tuple[float, float]:
    """(up_gain, down_gain) after risk shaping.

    Under-forecast (raise): push harder when stock-out risk is high, hold back when spoilage risk is high.
    Over-forecast (cut):    push harder when spoilage risk is high, hold back when stock-out risk is high.
    """
    c = risk_cfg
    up = c.up_gain_base * (1 + c.service_boost_up * service) * (1 - c.spoil_damp_up * spoil)
    down = c.down_gain_base * (1 + c.spoil_boost_down * spoil) * (1 - c.service_damp_down * service)
    return float(np.clip(up, 0, c.gain_max)), float(np.clip(down, 0, c.gain_max))

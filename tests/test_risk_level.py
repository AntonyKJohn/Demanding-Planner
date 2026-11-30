import math

import pytest

from override_agent.config import load_policy
from override_agent.level import apply_gain, level_ratio
from override_agent.risk import compute_risk, effective_gains, parse_cycle_days

P = load_policy()


def test_parse_cycle_days():
    assert parse_cycle_days("ORD_FIXED_4_14", 7) == 14
    assert parse_cycle_days("ORD_FLOAT_14", 7) == 14
    assert parse_cycle_days("ORD_FIXED_1_7", 14) == 7
    assert parse_cycle_days("", 7) == 7


def test_spoilage_risk_rises_with_cover_and_short_life():
    # 10 cases/wk demand -> ~1.43/day. 15-day shelf life, usable 9 days.
    low = compute_risk(10, 0, 10, 15, 7, 7, "A", P.risk)      # 7 days cover -> ratio .78 -> partial
    high = compute_risk(40, 0, 10, 15, 7, 7, "A", P.risk)     # 28 days cover -> maxed
    long_life = compute_risk(40, 0, 10, 365, 7, 7, "A", P.risk)
    assert 0 < low.spoil < 1 and high.spoil == 1.0
    assert long_life.spoil == 0.0                              # 28d cover on a 365d item: no spoilage worry


def test_service_risk_when_cover_below_lead_time():
    short = compute_risk(5, 0, 14, 365, 14, 7, "A", P.risk)    # 2.5 days cover vs need 17.5d
    ok = compute_risk(60, 0, 14, 365, 14, 7, "A", P.risk)      # 30 days cover
    assert short.service > 0.8 and ok.service == 0.0
    # on-order stock counts as cover
    inbound = compute_risk(5, 55, 14, 365, 14, 7, "A", P.risk)
    assert inbound.service == 0.0


def test_unknown_on_hand_is_neutral():
    r = compute_risk(math.nan, 0, 10, 15, 7, 7, "A", P.risk)
    assert not r.available and r.spoil == 0 and r.service == 0


def test_gains_are_asymmetric_with_risk():
    up_s, down_s = effective_gains(spoil=1.0, service=0.0, risk_cfg=P.risk)      # perishable & overstocked
    up_v, down_v = effective_gains(spoil=0.0, service=1.0, risk_cfg=P.risk)      # about to run out
    assert down_s > up_s          # cut quickly, raise cautiously when spoilage is the danger
    assert up_v > down_v          # raise quickly, cut cautiously when stock-out is the danger


def test_level_shrinks_toward_one_and_respects_deadband():
    # sales 30% below forecast for 3 straight weeks, mid-volume item
    lvl = level_ratio([14, 14, 14], [20, 20, 20], P.level)
    assert lvl.acted and lvl.r_raw == pytest.approx(0.7)
    assert 0.7 < lvl.r < 1.0                                    # shrunk, not the raw 0.7
    # tiny error: deadband
    small = level_ratio([19.5, 19.5, 19.5], [20, 20, 20], P.level)
    assert not small.acted and small.why == "deadband"


def test_level_requires_persistence():
    # one big week drives the average down, the other two weeks are on/above forecast
    lvl = level_ratio([2, 21, 22], [20, 20, 20], P.level)
    assert lvl.r_raw < 1 and not lvl.acted and lvl.why == "not_persistent"


def test_low_volume_is_trusted_less_than_high_volume():
    low = level_ratio([2, 2, 2], [4, 4, 4], P.level)
    high = level_ratio([50, 50, 50], [100, 100, 100], P.level)
    assert low.tier == "low" and high.tier == "high"
    assert low.z < high.z


def test_apply_gain_uses_the_right_direction():
    lvl = level_ratio([14, 14, 14], [20, 20, 20], P.level)
    assert apply_gain(lvl, up_gain=0.2, down_gain=1.0) == pytest.approx(lvl.r)          # full cut
    assert apply_gain(lvl, up_gain=1.0, down_gain=0.0) == pytest.approx(1.0)            # no cut allowed

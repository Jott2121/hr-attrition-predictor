"""Tests for the intervention cost model."""
from __future__ import annotations

import pandas as pd
import pytest

from src import economics


def test_leader_replacement_cost_exceeds_ic_at_equal_salary():
    income = pd.Series([10_000.0, 10_000.0])
    roles = pd.Series(["Manager", "Sales Executive"])
    cost = economics.replacement_cost(income, roles)
    assert cost.iloc[0] > cost.iloc[1]


def test_breakeven_falls_as_replacement_cost_rises():
    """A more expensive employee is worth acting on at lower risk."""
    cost = pd.Series([50_000.0, 500_000.0])
    be = economics.breakeven_probability(cost)
    assert be.iloc[0] > be.iloc[1]


def test_breakeven_is_clipped_at_certainty():
    """When the intervention costs more than any possible saving, no probability
    justifies it -- and the threshold must not exceed 1.0."""
    trivial = pd.Series([1.0])  # $1 employee
    assert economics.breakeven_probability(trivial).iloc[0] == 1.0


def test_ev_is_zero_at_the_breakeven_probability():
    cost = pd.Series([200_000.0])
    be = economics.breakeven_probability(cost)
    ev = economics.intervention_ev(be, cost)
    assert ev.iloc[0] == pytest.approx(0.0, abs=1e-6)


def test_ev_sign_flips_around_breakeven():
    cost = pd.Series([200_000.0, 200_000.0])
    be = economics.breakeven_probability(cost)
    above = economics.intervention_ev(be * 1.5, cost)
    below = economics.intervention_ev(be * 0.5, cost)
    assert above.iloc[0] > 0
    assert below.iloc[0] < 0


def test_all_three_action_bands_are_reachable():
    """Regression test.

    The first version of `action_band` thresholded expected value at
    -INTERVENTION_COST. Because expected saving is never negative, EV never
    falls below that floor, so 'Monitor' collected zero employees on the real
    dataset -- a dead band that looked like a working filter.
    """
    breakeven = pd.Series([0.40, 0.40, 0.40])
    probability = pd.Series([0.05, 0.25, 0.60])  # well below / near / above
    bands = economics.action_band(probability, breakeven)
    assert list(bands) == ["Monitor", "Watch", "Act"]


def test_action_band_is_relative_not_absolute():
    """Identical risk, different value: the expensive employee gets acted on."""
    probability = pd.Series([0.20, 0.20])
    breakeven = pd.Series([0.10, 0.80])  # cheap-to-replace vs costly-to-replace
    bands = economics.action_band(probability, breakeven)
    assert bands[0] == "Act"
    assert bands[1] == "Monitor"


def test_action_band_boundary_is_inclusive_at_breakeven():
    """Exactly at break-even, acting is worth precisely what it costs. Call it Act."""
    bands = economics.action_band(pd.Series([0.40]), pd.Series([0.40]))
    assert bands[0] == "Act"

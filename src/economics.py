"""The economics of acting on an attrition prediction.

A risk score is not a decision. This module turns a calibrated probability into
the only question a business actually asks: *is intervening on this person worth
more than it costs?*

The answer is a break-even probability. Intervene when the expected saving from
a successful retention exceeds the cost of trying:

    p * effectiveness * replacement_cost  >  intervention_cost

Solving for p gives the threshold below which action destroys value:

    p_breakeven = intervention_cost / (effectiveness * replacement_cost)

Because `replacement_cost` scales with salary, the threshold is *per employee*.
A cheap-to-replace employee must look far riskier before action pays; a director
is worth acting on at a much lower probability. That is the whole point, and it
is invisible on a dashboard that bands everyone at a flat 0.30 / 0.60.

Every constant below is an assumption, not a fact. They are named, sourced, and
in one place precisely so a finance partner can argue with them.
"""
from __future__ import annotations

import pandas as pd

# --- Assumptions -----------------------------------------------------------
# Gallup and SHRM independently put replacement cost at 50%-200% of annual
# salary, scaling with role seniority; Gallup places leaders and managers at the
# top of that range.
#   https://www.gallup.com/workplace/646538/employee-turnover-preventable-often-ignored.aspx
#   https://www.shrm.org/executive-network/insights/myth-replaceability-preparing-loss-key-employees
# We sit deliberately at the conservative end: understating the saving makes the
# business case harder to clear, not easier.
REPLACEMENT_COST_MULTIPLE_IC = 0.75
REPLACEMENT_COST_MULTIPLE_LEADER = 1.50

# Roles we treat as leadership for replacement-cost purposes.
LEADER_ROLES: frozenset[str] = frozenset(
    {"Manager", "Research Director", "Manufacturing Director"}
)

# What a retention intervention costs: manager time, HRBP time, and the
# comp/development adjustment that usually accompanies it. Unsourced house
# number -- the single most arguable input here, and the one to tune first.
INTERVENTION_COST_USD = 5_000.0

# How often an intervention actually retains someone who would otherwise leave.
# There is no credible published point estimate; treat as a policy dial. Setting
# this to 1.0 would assume every intervention works, which no one believes.
INTERVENTION_EFFECTIVENESS = 0.30


def annual_salary(monthly_income: pd.Series) -> pd.Series:
    """Annualize the dataset's MonthlyIncome column."""
    return monthly_income * 12.0


def replacement_cost(monthly_income: pd.Series, job_role: pd.Series) -> pd.Series:
    """Cost to replace each employee, scaled by salary and role seniority."""
    multiple = job_role.isin(LEADER_ROLES).map(
        {True: REPLACEMENT_COST_MULTIPLE_LEADER, False: REPLACEMENT_COST_MULTIPLE_IC}
    )
    return annual_salary(monthly_income) * multiple


def breakeven_probability(
    replacement_cost_usd: pd.Series,
    intervention_cost_usd: float = INTERVENTION_COST_USD,
    effectiveness: float = INTERVENTION_EFFECTIVENESS,
) -> pd.Series:
    """Attrition probability above which intervening is worth the money.

    Clipped at 1.0: when the intervention costs more than the expected saving
    even at certainty, no probability justifies it.
    """
    raw = intervention_cost_usd / (effectiveness * replacement_cost_usd)
    return raw.clip(upper=1.0)


def intervention_ev(
    probability: pd.Series,
    replacement_cost_usd: pd.Series,
    intervention_cost_usd: float = INTERVENTION_COST_USD,
    effectiveness: float = INTERVENTION_EFFECTIVENESS,
) -> pd.Series:
    """Expected dollar value of intervening on each employee. Negative = don't."""
    expected_saving = probability * effectiveness * replacement_cost_usd
    return expected_saving - intervention_cost_usd


# How close to break-even an employee must be to earn a "Watch". 0.5 means their
# attrition probability is at least half of what would justify spending money.
WATCH_FRACTION_OF_BREAKEVEN = 0.5


def action_band(probability: pd.Series, breakeven: pd.Series) -> pd.Series:
    """Turn risk-versus-break-even into the three words an HRBP can act on.

    Act     -- probability clears break-even; intervening pays for itself.
    Watch   -- at least half of break-even; worth a conversation, not money.
    Monitor -- acting here destroys value at current assumptions.

    Banded on the *ratio* of probability to break-even rather than on expected
    value in dollars. An earlier version thresholded EV at -INTERVENTION_COST,
    which is unreachable: expected saving is never negative, so EV never falls
    below -INTERVENTION_COST and "Monitor" collected nobody. Ratios have no such
    floor, and "this person is at 60% of the bar" is a sentence an HRBP can use.
    """
    ratio = probability / breakeven
    bands = pd.Series("Monitor", index=probability.index, dtype="object")
    bands[ratio >= WATCH_FRACTION_OF_BREAKEVEN] = "Watch"
    bands[ratio >= 1.0] = "Act"
    return pd.Categorical(bands, categories=["Monitor", "Watch", "Act"], ordered=True)

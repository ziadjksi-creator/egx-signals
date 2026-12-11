"""What one EGX order really costs on Thndr (support.thndr.app "Thndr order fees", Aug 2026).

Per order (buy or sell, T+1/T+2):
  brokerage      2 EGP fixed + 0.10% of the order value
  EGX            0.01%
  MCDR           0.01%
  FRA            0.005%, minimum 1 EGP (charged per transaction; a split fill can pay it twice)
  risk insurance 0.005%
  stamp duty     0.05% (since 29 Jul 2026; replaced the capital-gains tax)

So a round trip costs about 6 EGP + 0.35% of the position: 1.55% on 500 EGP, 0.95% on 1,000,
0.47% on 5,000 and 0.41% on 10,000. The fixed part is what makes small positions expensive.
"""

FIXED_EGP = 2.0
VAR_PCT = 0.10 + 0.01 + 0.01 + 0.005 + 0.05      # brokerage + EGX + MCDR + risk insurance + stamp duty
FRA_PCT, FRA_MIN_EGP, FRA_MAX_EGP = 0.005, 1.0, 250.0
# Our assumption for filling a liquid EGX stock with a limit order at the open (spread + small slippage),
# per side. Stress tests use 2-3x this.
SLIPPAGE_PCT = 0.10


def order_cost(value):
    """EGP paid on one executed order of `value` EGP."""
    if not value or value <= 0:
        return 0.0
    fra = min(max(value * FRA_PCT / 100, FRA_MIN_EGP), FRA_MAX_EGP)
    return FIXED_EGP + value * VAR_PCT / 100 + fra


def round_trip_pct(value, exit_value=None):
    """Buy + sell costs as % of the money put in (fees only; add 2 x slippage for the full cost)."""
    if not value or value <= 0:
        return None
    ev = value if exit_value is None else exit_value
    return (order_cost(value) + order_cost(ev)) / value * 100


def side_pct(value):
    """One order's cost as % of its value (fees only)."""
    return order_cost(value) / value * 100 if value and value > 0 else None


# The model and the pattern tests learn on a fixed reference cost (strategy.FEE_PCT_PER_SIDE, 0.10% a side) so
# their choices don't move with the account size. Every number a user reads "after commission" (card confidence,
# expected trade, a stock's own record, the research yardsticks) is shown at Thndr's real cost on this order size.
REF_POSITION_EGP = 5000.0


def real_side_pct(value=REF_POSITION_EGP):
    """Thndr's real cost of one order on `value` EGP, in % (0.235% on 5,000 EGP)."""
    return round(side_pct(value), 3)


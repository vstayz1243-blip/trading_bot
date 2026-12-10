import math
from datetime import datetime, timedelta

import pytest

from backtesting.models import BacktestConfig, OHLCVBar, TrendStrategyConfig
from backtesting.portfolio import PortfolioConfig, run_portfolio_backtest
from backtesting.taxes import GERMAN_TAX_RATE, TaxAccount, TaxConfig

DAY = datetime(2024, 3, 1)
NO_ALLOWANCE = TaxConfig(allowance=0.0)


def test_german_defaults():
    config = TaxConfig()
    assert config.rate == pytest.approx(0.26375)
    assert config.allowance == 1000.0
    assert config.exemption("ANY") == 0.0


def test_fifo_takes_the_oldest_lots_first():
    account = TaxAccount(NO_ALLOWANCE)
    account.buy("A", 10, 100.0)  # 10 per unit
    account.buy("A", 10, 200.0)  # 20 per unit

    tax = account.sell("A", 15, 450.0, DAY)  # cost 100 + 5 * 20 = 200

    assert tax == pytest.approx(250.0 * GERMAN_TAX_RATE)
    assert account.lots["A"] == [[5, 20.0]]
    with pytest.raises(ValueError):
        account.sell("A", 6, 100.0, DAY)


def test_partial_exemption_scales_gains_and_losses():
    config = TaxConfig(allowance=0.0, default_exemption=0.3, exemptions={"BOND": 0.0})
    account = TaxAccount(config)
    account.buy("EQ", 1, 100.0)
    account.buy("BOND", 1, 100.0)

    assert account.sell("EQ", 1, 200.0, DAY) == pytest.approx(70.0 * GERMAN_TAX_RATE)
    assert account.sell("BOND", 1, 200.0, DAY) == pytest.approx(100.0 * GERMAN_TAX_RATE)


def test_allowance_is_per_calendar_year():
    account = TaxAccount(TaxConfig(allowance=100.0))
    for _ in range(3):
        account.buy("A", 1, 100.0)

    assert account.sell("A", 1, 180.0, DAY) == 0.0  # 80 of 100 used
    assert account.sell("A", 1, 180.0, DAY) == pytest.approx(60.0 * GERMAN_TAX_RATE)
    assert account.sell("A", 1, 180.0, DAY.replace(year=2025)) == 0.0


def test_a_loss_refunds_this_years_tax_then_frees_allowance_then_carries_forward():
    account = TaxAccount(TaxConfig(allowance=50.0))
    for _ in range(3):
        account.buy("A", 1, 100.0)

    paid = account.sell("A", 1, 250.0, DAY)  # gain 150: 50 free, 100 taxed
    refund = account.sell("A", 1, 0.0, DAY)  # loss 100: refunds all tax
    assert paid == pytest.approx(100.0 * GERMAN_TAX_RATE)
    assert refund == pytest.approx(-paid)
    assert account.taxes_paid == pytest.approx(0.0)

    # Next year: a loss of 80 with nothing taxed goes to the pot ...
    later = DAY.replace(year=2025)
    account.buy("A", 1, 100.0)
    assert account.sell("A", 1, 20.0, later) == 0.0
    assert account.loss_pot == pytest.approx(80.0)
    # ... and offsets the next gain before the allowance.
    assert account.sell("A", 1, 250.0, later) == pytest.approx(
        (150.0 - 80.0 - 50.0) * GERMAN_TAX_RATE
    )


def test_interest_is_taxed_and_liquidation_tax_changes_nothing():
    account = TaxAccount(NO_ALLOWANCE)
    account.buy("A", 2, 200.0)

    assert account.interest(10.0, DAY) == pytest.approx(10.0 * GERMAN_TAX_RATE)
    before = ({"A": [[2, 100.0]]}, account.taxes_paid)
    assert account.liquidation_tax({"A": 300.0}, DAY) == pytest.approx(
        100.0 * GERMAN_TAX_RATE
    )
    assert (account.lots, account.taxes_paid) == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rate": 1.0},
        {"rate": -0.1},
        {"allowance": -1.0},
        {"default_exemption": 1.5},
        {"exemptions": {"A": 2.0}},
        {"exemptions": {"": 0.3}},
    ],
)
def test_invalid_tax_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        TaxConfig(**kwargs)


# --- in the portfolio backtest -------------------------------------------


def bars(closes):
    start = datetime(2020, 1, 1)
    return tuple(
        OHLCVBar(start + timedelta(days=i), c, c * 1.01, c * 0.99, c, 1.0)
        for i, c in enumerate(closes)
    )


def wave(count=900, drift=0.1, phase=0.0):
    return bars(
        [100 + i * drift + 25 * math.sin(i / 40 + phase) for i in range(count)]
    )


ASSETS = {"A": wave(), "B": wave(drift=0.2, phase=1.5)}
TREND = TrendStrategyConfig(10, 40)
CONFIG = PortfolioConfig(warmup_bars=40)


def test_zero_rate_changes_nothing():
    plain = run_portfolio_backtest(ASSETS, TREND, CONFIG)
    zero = run_portfolio_backtest(ASSETS, TREND, CONFIG, tax_config=TaxConfig(rate=0.0))

    assert zero.strategy.equity_curve == pytest.approx(plain.strategy.equity_curve)
    assert zero.strategy.liquidation_tax == 0.0
    assert plain.strategy.after_tax_annual_return_pct is None


def test_taxes_reduce_the_trading_strategy_and_defer_for_buy_and_hold():
    taxed = run_portfolio_backtest(
        ASSETS,
        TREND,
        PortfolioConfig(warmup_bars=40, rebalance_bars=None),
        BacktestConfig(),
        tax_config=NO_ALLOWANCE,
    )
    plain = run_portfolio_backtest(
        ASSETS,
        TREND,
        PortfolioConfig(warmup_bars=40, rebalance_bars=None),
        BacktestConfig(),
    )

    assert taxed.strategy.taxes_paid > 0
    assert taxed.strategy.final_capital < plain.strategy.final_capital
    # Never rebalanced and never sold: the benchmark pays nothing until the end.
    assert taxed.benchmark.taxes_paid == 0.0
    assert taxed.benchmark.equity_curve == pytest.approx(plain.benchmark.equity_curve)
    gain = plain.benchmark.final_capital - plain.benchmark.initial_capital
    fees = plain.benchmark.fees_paid
    assert taxed.benchmark.liquidation_tax == pytest.approx(
        (gain + fees / 2) * GERMAN_TAX_RATE, rel=0.02
    )
    assert taxed.benchmark.after_tax_final_capital < taxed.benchmark.final_capital
    assert taxed.strategy.after_tax_annual_return_pct < plain.strategy.annual_return_pct


def test_rejects_a_wrong_tax_config_type():
    with pytest.raises(TypeError):
        run_portfolio_backtest(ASSETS, TREND, CONFIG, tax_config={"rate": 0.25})

import math
from datetime import datetime, timedelta

import pytest

from backtesting.models import BacktestConfig, OHLCVBar, TrendStrategyConfig
from backtesting.portfolio import PortfolioConfig, run_portfolio_backtest
from backtesting.taxes import GERMAN_TAX_RATE, TaxAccount, TaxConfig

DAY = datetime(2024, 3, 1)
NO_ALLOWANCE = TaxConfig(allowance=0.0)
NO_VORAB = TaxConfig(allowance=0.0, vorabpauschale=False)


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
    assert account.lots["A"] == [[5, 20.0, None]]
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
    before = ({"A": [[2, 100.0, None]]}, account.taxes_paid)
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
        tax_config=NO_VORAB,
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


# --- Vorabpauschale -------------------------------------------------------


def test_vorabpauschale_on_a_lot_held_all_year():
    account = TaxAccount(TaxConfig(allowance=0.0, default_exemption=0.3))
    account.buy("ETF", 10, 1000.0, datetime(2022, 5, 1))

    tax = account.vorabpauschale("ETF", 2023, 100.0, 120.0, datetime(2024, 1, 2))

    deemed = 10 * 100.0 * 0.0255 * 0.7
    assert account.deemed_income == pytest.approx(deemed)
    assert tax == pytest.approx(deemed * 0.7 * GERMAN_TAX_RATE)
    # The deemed income raises the cost, so the sale does not tax it twice.
    assert account.lots["ETF"][0][1] == pytest.approx(100.0 + deemed / 10)
    sale = account.sell("ETF", 10, 1200.0, datetime(2024, 2, 1))
    assert sale == pytest.approx((200.0 - deemed) * 0.7 * GERMAN_TAX_RATE)


def test_vorabpauschale_is_prorated_capped_and_skipped_where_it_does_not_apply():
    config = TaxConfig(allowance=0.0, non_funds={"GOLD"})
    account = TaxAccount(config)
    account.buy("ETF", 10, 1000.0, datetime(2023, 3, 15))  # 10 of 12 months
    account.buy("LATE", 10, 1000.0, datetime(2024, 1, 5))  # bought after the year
    account.buy("GOLD", 10, 1000.0, datetime(2022, 1, 5))
    january = datetime(2024, 1, 2)

    account.vorabpauschale("ETF", 2023, 100.0, 150.0, january)
    assert account.deemed_income == pytest.approx(10 * 100.0 * 0.0255 * 0.7 * 10 / 12)
    before = account.deemed_income
    assert account.vorabpauschale("LATE", 2023, 100.0, 150.0, january) == 0.0
    assert account.vorabpauschale("GOLD", 2023, 100.0, 150.0, january) == 0.0
    # Capped at the price gain of the year; nothing when the price fell.
    assert account.vorabpauschale("ETF", 2024, 100.0, 100.5, january.replace(year=2025)) > 0
    assert account.deemed_income - before == pytest.approx(10 * 0.5)
    assert account.vorabpauschale("ETF", 2025, 100.0, 90.0, january.replace(year=2026)) == 0.0
    # Negative base rate (2021) and switched off: nothing.
    assert account.vorabpauschale("ETF", 2021, 100.0, 150.0, january) == 0.0
    off = TaxAccount(NO_VORAB)
    off.buy("ETF", 10, 1000.0, datetime(2022, 1, 5))
    assert off.vorabpauschale("ETF", 2023, 100.0, 150.0, january) == 0.0


def test_vorabpauschale_in_the_backtest_is_a_prepayment():
    start = datetime(2022, 6, 1)
    closes = [100 * 1.0006**i for i in range(900)]
    assets = {
        "A": tuple(
            OHLCVBar(start + timedelta(days=i), c, c * 1.01, c * 0.99, c, 1.0)
            for i, c in enumerate(closes)
        )
    }
    config = PortfolioConfig(warmup_bars=40, rebalance_bars=None)

    with_vorab = run_portfolio_backtest(assets, TREND, config, tax_config=NO_ALLOWANCE)
    without = run_portfolio_backtest(assets, TREND, config, tax_config=NO_VORAB)

    held = with_vorab.benchmark
    assert held.taxes_paid > 0  # charged on 2023-01 and 2024-01 although never sold
    assert without.benchmark.taxes_paid == 0
    # Without interest it only moves tax forward: the total stays the same.
    assert held.taxes_paid + held.liquidation_tax == pytest.approx(
        without.benchmark.liquidation_tax, rel=1e-9
    )
    assert held.final_capital < without.benchmark.final_capital

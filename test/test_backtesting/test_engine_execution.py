from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from backtesting.engine import BacktestEngine
from backtesting.models import BacktestConfig, OHLCVBar


def make_bars(prices: list[float]) -> list[OHLCVBar]:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    return [
        OHLCVBar(
            timestamp=start + timedelta(days=index),
            open=price,
            high=price * 1.01,
            low=price * 0.99,
            close=price,
            volume=1000.0,
        )
        for index, price in enumerate(prices)
    ]


def patch_signals(monkeypatch, bars, signals):
    index = pd.DatetimeIndex([bar.timestamp for bar in bars])

    indicators = pd.DataFrame(
        {
            "sma_fast": [101.0] * len(bars),
            "sma_slow": [100.0] * len(bars),
            "rsi": [50.0] * len(bars),
        },
        index=index,
    )

    signal_series = pd.Series(signals, index=index)

    monkeypatch.setattr(
        "backtesting.engine.calculate_indicator_series",
        lambda bars, config: indicators,
    )
    monkeypatch.setattr(
        "backtesting.engine.SMARsiStrategy.generate_signals",
        lambda self, indicators: signal_series,
    )


def test_buy_executes_at_next_candle_open(monkeypatch):
    bars = make_bars([100.0, 100.0, 110.0])
    patch_signals(monkeypatch, bars, ["HOLD", "BUY", "HOLD"])

    config = BacktestConfig(
        initial_capital=10_000.0,
        fee_rate=0.0,
        slippage_rate=0.0,
    )

    result = BacktestEngine(backtest_config=config).run(bars)

    assert result.total_trades == 0
    assert result.open_position is not None
    assert result.open_position.entry_time == bars[2].timestamp
    assert result.open_position.entry_price == pytest.approx(110.0)
    assert result.final_capital == pytest.approx(10_000.0)


def test_open_position_includes_liquidation_costs(monkeypatch):
    bars = make_bars([100.0, 100.0, 110.0])
    patch_signals(monkeypatch, bars, ["HOLD", "BUY", "HOLD"])

    config = BacktestConfig(
        initial_capital=10_000.0,
        fee_rate=0.01,
        slippage_rate=0.01,
    )

    result = BacktestEngine(backtest_config=config).run(bars)

    position = result.open_position
    assert position is not None

    assert position.entry_price == pytest.approx(111.1)
    assert position.market_price == pytest.approx(110.0)
    assert position.liquidation_value < (
        position.quantity * position.market_price
    )
    assert position.unrealized_pnl == pytest.approx(
        position.liquidation_value
        - position.quantity * position.entry_price
        - position.entry_fee
    )


def test_sell_executes_at_next_candle_open(monkeypatch):
    bars = make_bars([100.0, 100.0, 100.0, 110.0, 120.0])
    patch_signals(
        monkeypatch,
        bars,
        ["HOLD", "BUY", "HOLD", "SELL", "HOLD"],
    )

    config = BacktestConfig(
        initial_capital=10_000.0,
        fee_rate=0.0,
        slippage_rate=0.0,
    )

    result = BacktestEngine(backtest_config=config).run(bars)

    assert result.total_trades == 1
    assert result.open_position is None

    trade = result.trades[0]
    assert trade.entry_time == bars[2].timestamp
    assert trade.exit_time == bars[4].timestamp
    assert trade.entry_price == pytest.approx(100.0)
    assert trade.exit_price == pytest.approx(120.0)
    assert trade.pnl == pytest.approx(2_000.0)
    assert result.final_capital == pytest.approx(12_000.0)


def test_fees_and_slippage_reduce_trade_profit(monkeypatch):
    bars = make_bars([100.0, 100.0, 100.0, 110.0, 120.0])
    patch_signals(
        monkeypatch,
        bars,
        ["HOLD", "BUY", "HOLD", "SELL", "HOLD"],
    )

    config = BacktestConfig(
        initial_capital=10_000.0,
        fee_rate=0.01,
        slippage_rate=0.01,
    )

    result = BacktestEngine(backtest_config=config).run(bars)

    assert result.total_trades == 1

    trade = result.trades[0]
    assert trade.entry_price == pytest.approx(101.0)
    assert trade.exit_price == pytest.approx(118.8)
    assert trade.entry_fee > 0
    assert trade.exit_fee > 0
    assert trade.pnl < 2_000.0
    assert result.final_capital < 12_000.0


def test_warmup_bars_are_not_traded_or_counted(monkeypatch):
    bars = make_bars([100.0, 100.0, 100.0, 110.0, 120.0])
    patch_signals(monkeypatch, bars, ["BUY", "SELL", "BUY", "HOLD", "HOLD"])
    config = BacktestConfig(initial_capital=1_000.0, fee_rate=0.0, slippage_rate=0.0)

    result = BacktestEngine(backtest_config=config).run(bars, warmup_bars=3)

    # BUY/SELL on warm-up bars 0-1 are ignored; the BUY of the last warm-up
    # bar executes at the open of the first trading bar.
    assert result.trades == ()
    assert result.open_position.entry_time == bars[3].timestamp
    assert result.open_position.entry_price == pytest.approx(110.0)
    assert len(result.equity_curve) == 2
    assert result.equity_curve[0] == pytest.approx(1_000.0)


def test_zero_warmup_matches_default_run(monkeypatch):
    bars = make_bars([100.0, 100.0, 110.0])
    patch_signals(monkeypatch, bars, ["HOLD", "BUY", "SELL"])

    engine = BacktestEngine(backtest_config=BacktestConfig())

    assert engine.run(bars, warmup_bars=0) == engine.run(bars)


@pytest.mark.parametrize("warmup", [-1, 3, True, 1.0])
def test_warmup_bars_must_leave_a_trading_bar(warmup):
    with pytest.raises(ValueError, match="warmup_bars"):
        BacktestEngine().run(make_bars([100.0, 101.0, 102.0]), warmup_bars=warmup)

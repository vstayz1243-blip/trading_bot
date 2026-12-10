import json
import math
import random
from datetime import datetime, timedelta, timezone

import pytest

from backtesting.bootstrap import BootstrapConfig, bootstrap_comparison
from backtesting.metrics import calculate_max_drawdown, calculate_sharpe_ratio
from backtesting.models import OHLCVBar, TrendStrategyConfig
from backtesting.snapshots import HistoricalDataMetadata, HistoricalDataSnapshot

FAST = BootstrapConfig(samples=300, block_bars=20, seed=1)


def curve(returns, start=100.0):
    values = [start]
    for value in returns:
        values.append(values[-1] * (1 + value))
    return values


def noise(seed, count=1500, mean=0.0003, sd=0.01):
    rng = random.Random(seed)
    return [rng.gauss(mean, sd) for _ in range(count)]


def test_point_estimates_match_the_metrics_module():
    strategy, benchmark = curve(noise(1)), curve(noise(2))

    result = bootstrap_comparison(strategy, benchmark, FAST)

    sharpe = result.comparison("sharpe_ratio")
    drawdown = result.comparison("max_drawdown_pct")
    annual = result.comparison("annual_return_pct")
    assert sharpe.strategy.point == pytest.approx(calculate_sharpe_ratio(strategy))
    assert sharpe.benchmark.point == pytest.approx(calculate_sharpe_ratio(benchmark))
    assert drawdown.strategy.point == pytest.approx(calculate_max_drawdown(strategy))
    years = (len(strategy) - 1) / 252
    assert annual.strategy.point == pytest.approx(
        ((strategy[-1] / strategy[0]) ** (1 / years) - 1) * 100
    )
    for comparison in result.comparisons:
        assert comparison.strategy.low <= comparison.strategy.high
        assert comparison.difference.point == pytest.approx(
            comparison.strategy.point - comparison.benchmark.point
        )


def test_identical_curves_have_no_difference():
    values = curve(noise(3))

    result = bootstrap_comparison(values, values, FAST)

    for comparison in result.comparisons:
        assert comparison.difference.low == comparison.difference.high == 0
        assert comparison.share_strategy_better == 0
        assert not comparison.significant


def test_a_clear_edge_is_significant_and_noise_is_not():
    base = noise(4, mean=0.0)
    edge = [value + 0.001 for value in base]

    clear = bootstrap_comparison(curve(edge), curve(base), FAST)
    unclear = bootstrap_comparison(curve(noise(5)), curve(noise(6)), FAST)

    sharpe = clear.comparison("sharpe_ratio")
    assert sharpe.significant and sharpe.difference.low > 0
    assert sharpe.share_strategy_better == 1.0
    assert not unclear.comparison("sharpe_ratio").significant
    assert 0.05 < unclear.comparison("sharpe_ratio").share_strategy_better < 0.95


def test_lower_drawdown_counts_as_better():
    base = noise(7)
    calm = [value * 0.5 for value in base]

    result = bootstrap_comparison(curve(calm), curve(base), FAST)

    drawdown = result.comparison("max_drawdown_pct")
    assert drawdown.difference.point < 0
    assert drawdown.share_strategy_better > 0.9


def test_a_fixed_seed_is_reproducible():
    strategy, benchmark = curve(noise(8)), curve(noise(9))

    first = bootstrap_comparison(strategy, benchmark, FAST)
    again = bootstrap_comparison(strategy, benchmark, FAST)
    other = bootstrap_comparison(
        strategy, benchmark, BootstrapConfig(samples=300, block_bars=20, seed=2)
    )

    assert first == again
    assert first != other


def test_longer_blocks_keep_trends_and_widen_the_interval():
    # Regime returns: long up and down phases. Short blocks mix them and
    # understate how far the outcome can swing.
    returns = []
    for phase in range(12):
        returns += [0.004 if phase % 2 else -0.003] * 125
    values = curve(returns)
    flat = curve([0.0002] * len(returns))

    short = bootstrap_comparison(values, flat, BootstrapConfig(samples=300, block_bars=2, seed=0))
    long = bootstrap_comparison(values, flat, BootstrapConfig(samples=300, block_bars=250, seed=0))

    def width(result):
        interval = result.comparison("max_drawdown_pct").strategy
        return interval.high - interval.low

    assert width(long) > width(short)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"samples": 50},
        {"block_bars": 0},
        {"confidence": 1.0},
        {"confidence": 0.3},
        {"seed": -1},
        {"periods_per_year": True},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        BootstrapConfig(**kwargs)


def test_invalid_curves_are_rejected():
    with pytest.raises(ValueError):
        bootstrap_comparison([1, 2], [1, 2], FAST)
    with pytest.raises(ValueError):
        bootstrap_comparison(curve(noise(1, 100)), curve(noise(1, 99)), FAST)
    with pytest.raises(ValueError):
        bootstrap_comparison([1.0, 0.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0], FAST)
    with pytest.raises(ValueError):
        # 20 returns cannot hold a 20-bar block.
        bootstrap_comparison(curve(noise(1, 20)), curve(noise(2, 20)), FAST)
    assert bootstrap_comparison(curve(noise(1, 21)), curve(noise(2, 21)), FAST).returns == 21


# --- report and CLI -------------------------------------------------------

TREND = TrendStrategyConfig(10, 40)
START = datetime(2024, 1, 1)


def wave(count=600, drift=0.15, phase=0.0):
    return tuple(
        OHLCVBar(
            timestamp=START + timedelta(days=i),
            open=close * (1.0 - 0.002 * math.cos(i)),
            high=close * 1.01,
            low=close * 0.99,
            close=close,
            volume=1_000.0,
        )
        for i, close in enumerate(
            100.0 + i * drift + 25.0 * math.sin(i / 40.0 + phase) for i in range(count)
        )
    )


def snapshot(ticker, bars):
    return HistoricalDataSnapshot(
        metadata=HistoricalDataMetadata(
            ticker=ticker,
            interval="1d",
            source="local-fixture",
            captured_at=datetime(2025, 6, 1, tzinfo=timezone.utc),
            prices_adjusted=True,
        ),
        bars=bars,
    )


def write_portfolio_report(tmp_path, **portfolio_options):
    from backtesting.models import BacktestConfig
    from backtesting.portfolio import PortfolioConfig, run_portfolio_backtest
    from backtesting.reporting import save_portfolio_report

    snapshots = {
        "A": snapshot("A", wave()),
        "B": snapshot("B", wave(drift=0.3, phase=1.0)),
    }
    config = PortfolioConfig(warmup_bars=40, **portfolio_options)
    result = run_portfolio_backtest(
        {name: s.bars for name, s in snapshots.items()}, TREND, config
    )
    return save_portfolio_report(
        tmp_path / "portfolio.json",
        snapshots=snapshots,
        result=result,
        strategy_config=TREND,
        portfolio_config=config,
        backtest_config=BacktestConfig(),
    ), result


def test_bootstrap_command_writes_a_verified_report(tmp_path, capsys):
    from backtesting.cli import main
    from backtesting.reporting import (
        load_bootstrap_report,
        load_portfolio_report,
        load_report,
        strategy_config_from_report,
    )

    source, result = write_portfolio_report(tmp_path)
    out = tmp_path / "bootstrap.json"

    assert main([
        "bootstrap", "--portfolio-report", str(source), "--report", str(out),
        "--samples", "200", "--block-bars", "20", "--seed", "3",
    ]) == 0

    printed = capsys.readouterr().out
    assert "Sharpe ratio" in printed and "Verified bootstrap report" in printed
    report = load_bootstrap_report(out)
    assert report["bootstrap_config"]["seed"] == 3
    assert report["assets"] == ["A", "B"]
    sharpe = report["metrics"]["sharpe_ratio"]
    assert sharpe["strategy"]["point"] == pytest.approx(
        calculate_sharpe_ratio(result.strategy.equity_curve)
    )
    portfolio = load_portfolio_report(source)
    assert report["portfolio_report_checksum_sha256"] == json.loads(
        source.read_text()
    )["checksum_sha256"]
    assert load_report(out)["report_type"] == "portfolio_bootstrap"
    assert strategy_config_from_report(load_report(out)) == TREND
    assert portfolio["start"] == report["start"]


def test_bootstrap_command_rejects_other_reports(tmp_path):
    from backtesting.cli import main

    bogus = tmp_path / "x.json"
    bogus.write_text("{}")

    with pytest.raises(SystemExit):
        main(["bootstrap", "--portfolio-report", str(bogus)])


def test_bootstrap_command_refuses_reports_with_contributions(tmp_path, capsys):
    from backtesting.cli import main

    source, result = write_portfolio_report(tmp_path, contribution=100.0)
    assert result.strategy.contributed > 0

    with pytest.raises(SystemExit):
        main(["bootstrap", "--portfolio-report", str(source), "--samples", "50"])
    assert "contributions" in capsys.readouterr().err

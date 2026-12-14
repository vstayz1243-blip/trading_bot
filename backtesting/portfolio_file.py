"""One JSON file that describes a real portfolio for the rebalancing plan.

Instead of passing snapshots, weights and tax options on every call, a
portfolio file names everything once::

    {
      "name": "UCITS six asset classes",
      "assets": {
        "IUSA.DE": {"weight": 0.2, "exemption": 0.3},
        "4GLD.DE": {"weight": 0.1, "fund": false}
      },
      "rule": {"band": 0.03, "every_days": 365, "sells": true,
               "invest_cash": true},
      "costs": {"fee_rate": 0.0, "slippage_rate": 0.001},
      "tax": {"allowance": 1000.0},
      "history": "2y",
      "data_dir": "data/backtests/portfolio",
      "holdings_file": "holdings.json",
      "report_dir": "reports/rebalance"
    }

Weights left out are split equally among the assets without one.
``exemption`` is the partial exemption of a fund (0.3 for equity funds);
``"fund": false`` marks a non-fund such as a gold ETC (no exemption, no
Vorabpauschale). Without a ``"tax"`` object no tax is estimated.
``"invest_cash": true`` lets cash in the holdings file (a savings plan
deposit) buy the underweight assets on every run, not only when the
rebalancing is due. ``"hard_band": 0.05`` in ``"rule"`` turns on the
tax-aware mode (``backtesting/rebalance.py``): when due, cash buys first and
only an asset still more than 5 points off its target causes a sale, from
the assets with the lowest taxable gain per euro first. Without it the plain
band rule applies. ``"min_order": 25`` skips smaller orders (their cash
stays) and ``"buys": "most_underweight"`` sends cash to the most underweight
assets first instead of in proportion to every shortfall.

``"deposit": {"amount": 500, "every": "monthly", "day": 1}`` is a savings
plan the daily bot assumes once a month, on its first run on or after
``day``; ``{"amount": 1000, "every": "once", "on": "2026-12-15"}`` a single
deposit on the first run on or after that date. In the dry run the deposit
is only planned: no money moves and the holdings are not changed. Relative
paths are resolved against the current working directory.

``"holdings_source": "trading212"`` reads the positions and cash from
Trading 212 instead (read-only, see ``bot/t212_holdings.py``); every asset
then needs its Trading 212 ticker as ``"trading212": "IUSAd_EQ"``. The
holdings file, if it exists, still supplies the allowance used, the loss
pot and the last rebalance.

The file holds no credentials and nothing in it places an order.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from backtesting.models import BacktestConfig
from backtesting.rebalance import BUY_ALLOCATIONS, MIN_ORDER_NOTIONAL, RebalanceRule
from backtesting.taxes import GERMAN_ALLOWANCE, GERMAN_TAX_RATE, TaxConfig

DEFAULT_DATA_DIR = Path("data/backtests/portfolio")
DEFAULT_REPORT_DIR = Path("reports/rebalance")
DEFAULT_HISTORY = "2y"
DEPOSIT_SCHEDULES = ("monthly", "once")


@dataclass(frozen=True, slots=True)
class Deposit:
    """A savings plan deposit the bot assumes; it never moves money."""

    amount: float
    every: str = "monthly"
    day: int = 1  # monthly: first run on or after this day of the month
    on: date | None = None  # once: first run on or after this date

    def __post_init__(self) -> None:
        if (
            isinstance(self.amount, bool)
            or not isinstance(self.amount, (int, float))
            or not 0 < self.amount < float("inf")
        ):
            raise ValueError("deposit.amount must be a positive number.")
        if self.every not in DEPOSIT_SCHEDULES:
            raise ValueError(f"deposit.every must be one of {', '.join(DEPOSIT_SCHEDULES)}.")
        if isinstance(self.day, bool) or not isinstance(self.day, int) or not 1 <= self.day <= 28:
            raise ValueError("deposit.day must be a day of the month from 1 to 28.")
        if (self.every == "once") != (self.on is not None):
            raise ValueError("deposit.on is required for, and only for, every 'once'.")


@dataclass(frozen=True, slots=True)
class PortfolioAsset:
    ticker: str
    weight: float
    exemption: float = 0.0
    fund: bool = True
    trading212: str | None = None


@dataclass(frozen=True, slots=True)
class PortfolioFile:
    name: str
    assets: tuple[PortfolioAsset, ...]
    rule: RebalanceRule
    invest_cash: bool
    backtest_config: BacktestConfig
    tax_config: TaxConfig | None
    history: str
    data_dir: Path
    holdings_file: Path
    report_dir: Path
    holdings_source: str = "file"
    deposit: Deposit | None = None

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(asset.ticker for asset in self.assets)

    @property
    def weights(self) -> dict[str, float]:
        return {asset.ticker: asset.weight for asset in self.assets}

    @property
    def trading212_tickers(self) -> dict[str, str]:
        """Trading 212 ticker -> portfolio ticker, for mapped assets."""
        return {a.trading212: a.ticker for a in self.assets if a.trading212}

    def snapshot_path(self, ticker: str) -> Path:
        return self.data_dir / f"{ticker.lower()}-1d.json"


def load_portfolio_file(path: str | Path) -> PortfolioFile:
    """Read and validate a portfolio file; raise ValueError when invalid."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read portfolio file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("The portfolio file must contain a JSON object.")
    try:
        return _parse(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid portfolio file {path}: {exc}") from exc


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _parse(data: dict[str, Any]) -> PortfolioFile:
    raw_assets = data.get("assets")
    if not isinstance(raw_assets, dict) or not raw_assets:
        raise ValueError("assets must be a non-empty object.")

    entries = []
    for ticker, options in raw_assets.items():
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("asset tickers must be non-empty strings.")
        options = options or {}
        if not isinstance(options, dict):
            raise ValueError(f"options of {ticker} must be an object.")
        unknown = set(options) - {"weight", "exemption", "fund", "trading212"}
        if unknown:
            raise ValueError(f"unknown options for {ticker}: {sorted(unknown)}.")
        fund = options.get("fund", True)
        if not isinstance(fund, bool):
            raise ValueError(f"fund of {ticker} must be true or false.")
        exemption = _number(options.get("exemption", 0.0), f"exemption of {ticker}")
        if not 0 <= exemption < 1:
            raise ValueError(f"exemption of {ticker} must be in [0, 1).")
        if not fund and exemption:
            raise ValueError(f"{ticker} is not a fund and cannot have an exemption.")
        weight = options.get("weight")
        if weight is not None:
            weight = _number(weight, f"weight of {ticker}")
        t212 = options.get("trading212")
        if t212 is not None and (not isinstance(t212, str) or not t212.strip()):
            raise ValueError(f"trading212 ticker of {ticker} must be a non-empty string.")
        entries.append((ticker.strip().upper(), weight, exemption, fund, t212 and t212.strip()))

    tickers = [entry[0] for entry in entries]
    if len(set(tickers)) != len(tickers):
        raise ValueError("assets name a ticker twice.")
    given = sum(entry[1] for entry in entries if entry[1] is not None)
    missing = [entry for entry in entries if entry[1] is None]
    if any(entry[1] is not None and entry[1] < 0 for entry in entries):
        raise ValueError("weights must not be negative.")
    if given > 1 + 1e-9:
        raise ValueError("weights must sum to at most 1.")
    share = (1 - given) / len(missing) if missing else 0.0
    assets = tuple(
        PortfolioAsset(ticker, share if weight is None else weight, exemption, fund, t212)
        for ticker, weight, exemption, fund, t212 in entries
    )
    t212_tickers = [a.trading212 for a in assets if a.trading212]
    if len(set(t212_tickers)) != len(t212_tickers):
        raise ValueError("two assets name the same Trading 212 ticker.")

    holdings_source = data.get("holdings_source", "file")
    if holdings_source not in ("file", "trading212"):
        raise ValueError("holdings_source must be 'file' or 'trading212'.")
    if holdings_source == "trading212" and len(t212_tickers) != len(assets):
        raise ValueError("holdings_source trading212 needs a trading212 ticker for every asset.")

    rule_data = data.get("rule") or {}
    hard_band = rule_data.get("hard_band")
    rule = RebalanceRule(
        band=_number(rule_data.get("band", 0.03), "rule.band"),
        every_days=rule_data.get("every_days", 365),
        sells=rule_data.get("sells", True),
        hard_band=None if hard_band is None else _number(hard_band, "rule.hard_band"),
        min_order=_number(rule_data.get("min_order", MIN_ORDER_NOTIONAL), "rule.min_order"),
        buys=rule_data.get("buys", "proportional"),
    )

    unknown_rule = set(rule_data) - {
        "band", "every_days", "sells", "invest_cash", "hard_band", "min_order", "buys",
    }
    if unknown_rule:
        raise ValueError(f"unknown rule options: {sorted(unknown_rule)}.")
    invest_cash = rule_data.get("invest_cash", False)
    if not isinstance(invest_cash, bool):
        raise ValueError("rule.invest_cash must be true or false.")

    costs = data.get("costs") or {}
    backtest_config = BacktestConfig(
        fee_rate=_number(costs.get("fee_rate", 0.0), "costs.fee_rate"),
        slippage_rate=_number(costs.get("slippage_rate", 0.001), "costs.slippage_rate"),
    )

    tax_data = data.get("tax")
    tax_config = None
    if tax_data is not None:
        if not isinstance(tax_data, dict):
            raise ValueError("tax must be an object or left out.")
        tax_config = TaxConfig(
            rate=_number(tax_data.get("rate", GERMAN_TAX_RATE), "tax.rate"),
            allowance=_number(tax_data.get("allowance", GERMAN_ALLOWANCE), "tax.allowance"),
            exemptions={a.ticker: a.exemption for a in assets if a.fund},
            non_funds={a.ticker for a in assets if not a.fund},
        )

    history = data.get("history", DEFAULT_HISTORY)
    if not isinstance(history, str) or not history.strip():
        raise ValueError("history must be a period such as '2y'.")

    deposit = _parse_deposit(data.get("deposit"))

    name = data.get("name", "portfolio")
    if not isinstance(name, str):
        raise ValueError("name must be a string.")

    return PortfolioFile(
        name=name,
        assets=assets,
        rule=rule,
        invest_cash=invest_cash,
        backtest_config=backtest_config,
        tax_config=tax_config,
        history=history.strip(),
        data_dir=Path(data.get("data_dir", DEFAULT_DATA_DIR)),
        holdings_file=Path(data.get("holdings_file", "holdings.json")),
        report_dir=Path(data.get("report_dir", DEFAULT_REPORT_DIR)),
        holdings_source=holdings_source,
        deposit=deposit,
    )


def _parse_deposit(data: Any) -> Deposit | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("deposit must be an object or left out.")
    unknown = set(data) - {"amount", "every", "day", "on"}
    if unknown:
        raise ValueError(f"unknown deposit options: {sorted(unknown)}.")
    on = data.get("on")
    if on is not None:
        if not isinstance(on, str):
            raise ValueError("deposit.on must be a date such as '2026-12-15'.")
        on = date.fromisoformat(on)
    return Deposit(
        amount=_number(data.get("amount"), "deposit.amount"),
        every=data.get("every", "monthly"),
        day=data.get("day", 1),
        on=on,
    )

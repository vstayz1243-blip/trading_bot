"""One JSON file that describes a real portfolio for the rebalancing plan.

Instead of passing snapshots, weights and tax options on every call, a
portfolio file names everything once::

    {
      "name": "UCITS six asset classes",
      "assets": {
        "IUSA.DE": {"weight": 0.2, "exemption": 0.3},
        "4GLD.DE": {"weight": 0.1, "fund": false}
      },
      "rule": {"band": 0.03, "every_days": 365, "sells": true},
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
Vorabpauschale). Without a ``"tax"`` object no tax is estimated. Relative
paths are resolved against the current working directory.

The file holds no credentials and nothing in it reaches a broker.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backtesting.models import BacktestConfig
from backtesting.rebalance import RebalanceRule
from backtesting.taxes import GERMAN_ALLOWANCE, GERMAN_TAX_RATE, TaxConfig

DEFAULT_DATA_DIR = Path("data/backtests/portfolio")
DEFAULT_REPORT_DIR = Path("reports/rebalance")
DEFAULT_HISTORY = "2y"


@dataclass(frozen=True, slots=True)
class PortfolioAsset:
    ticker: str
    weight: float
    exemption: float = 0.0
    fund: bool = True


@dataclass(frozen=True, slots=True)
class PortfolioFile:
    name: str
    assets: tuple[PortfolioAsset, ...]
    rule: RebalanceRule
    backtest_config: BacktestConfig
    tax_config: TaxConfig | None
    history: str
    data_dir: Path
    holdings_file: Path
    report_dir: Path

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(asset.ticker for asset in self.assets)

    @property
    def weights(self) -> dict[str, float]:
        return {asset.ticker: asset.weight for asset in self.assets}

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
        unknown = set(options) - {"weight", "exemption", "fund"}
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
        entries.append((ticker.strip().upper(), weight, exemption, fund))

    tickers = [entry[0] for entry in entries]
    if len(set(tickers)) != len(tickers):
        raise ValueError("assets name a ticker twice.")
    given = sum(weight for _, weight, _, _ in entries if weight is not None)
    missing = [entry for entry in entries if entry[1] is None]
    if any(weight is not None and weight < 0 for _, weight, _, _ in entries):
        raise ValueError("weights must not be negative.")
    if given > 1 + 1e-9:
        raise ValueError("weights must sum to at most 1.")
    share = (1 - given) / len(missing) if missing else 0.0
    assets = tuple(
        PortfolioAsset(ticker, share if weight is None else weight, exemption, fund)
        for ticker, weight, exemption, fund in entries
    )

    rule_data = data.get("rule") or {}
    rule = RebalanceRule(
        band=_number(rule_data.get("band", 0.03), "rule.band"),
        every_days=rule_data.get("every_days", 365),
        sells=rule_data.get("sells", True),
    )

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

    name = data.get("name", "portfolio")
    if not isinstance(name, str):
        raise ValueError("name must be a string.")

    return PortfolioFile(
        name=name,
        assets=assets,
        rule=rule,
        backtest_config=backtest_config,
        tax_config=tax_config,
        history=history.strip(),
        data_dir=Path(data.get("data_dir", DEFAULT_DATA_DIR)),
        holdings_file=Path(data.get("holdings_file", "holdings.json")),
        report_dir=Path(data.get("report_dir", DEFAULT_REPORT_DIR)),
    )

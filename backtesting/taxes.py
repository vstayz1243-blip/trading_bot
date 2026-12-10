"""A simplified German capital gains tax for portfolio backtests.

This is a model for comparing strategies, not tax advice. It follows how a
German broker withholds tax on a private account:

- **Withholding at the source:** every sale with a gain, and cash interest,
  is taxed immediately at ``rate`` (default 26.375 %: 25 % plus solidarity
  surcharge, no church tax) and the tax leaves the cash account.
- **FIFO:** a sale consumes the oldest purchases first. Costs include the
  buy fee; proceeds are net of slippage and the sell fee.
- **Partial exemption (Teilfreistellung):** only ``1 - exemption`` of a
  fund's gain or loss counts, e.g. 0.30 for equity ETFs. Per asset, with a
  default for assets not listed.
- **Allowance (Sparerpauschbetrag):** the first ``allowance`` of taxable
  income per calendar year is tax-free.
- **Loss pot:** a loss first refunds tax withheld earlier in the same year,
  then frees used allowance, and the rest carries forward to offset later
  gains.

- **Vorabpauschale:** on the first trading day of each year, every fund
  position held in the previous year is taxed on a deemed income of
  ``start value * base rate * 0.7`` (base rate from ``base_rates``,
  negative rates count as zero), reduced by 1/12 per full month before an
  in-year purchase and capped at the position's price gain in that year.
  The deemed income is added to the lot's cost, so it is not taxed again
  on sale. Assets in ``non_funds`` (e.g. gold ETCs) are exempt.

Not modelled: tax on distributions (adjusted prices reinvest them tax-free
for every strategy alike), church tax, separate pots for single stocks and
special rules such as the one-year tax exemption of some gold ETCs. Fund
costs (TER) are already contained in fund prices and are not deducted
again. The Vorabpauschale is debited from cash even if that leaves the
cash account slightly negative until the next sale or rebalancing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

GERMAN_TAX_RATE = 0.25 * 1.055
GERMAN_ALLOWANCE = 1000.0
# Basiszins (BMF) for the Vorabpauschale, by the year the deemed income
# accrues in (charged on the first trading day of the following year).
# The Vorabpauschale applies from 2018; negative rates count as zero.
GERMAN_BASE_RATES = {
    2018: 0.0087,
    2019: 0.0052,
    2020: 0.0007,
    2021: -0.0045,
    2022: -0.0005,
    2023: 0.0255,
    2024: 0.0229,
    2025: 0.0253,
}
VORABPAUSCHALE_SHARE = 0.7
# Quantities below this are treated as zero when consuming lots.
_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class TaxConfig:
    rate: float = GERMAN_TAX_RATE
    allowance: float = GERMAN_ALLOWANCE
    default_exemption: float = 0.0
    exemptions: Mapping[str, float] = field(default_factory=dict)
    vorabpauschale: bool = True
    base_rates: Mapping[int, float] = field(
        default_factory=lambda: dict(GERMAN_BASE_RATES)
    )
    non_funds: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not _number(self.rate) or not 0 <= self.rate < 1:
            raise ValueError("rate must be in [0, 1).")
        if not _number(self.allowance) or self.allowance < 0:
            raise ValueError("allowance must be non-negative.")
        if not _number(self.default_exemption) or not 0 <= self.default_exemption <= 1:
            raise ValueError("default_exemption must be in [0, 1].")
        if not isinstance(self.exemptions, Mapping):
            raise TypeError("exemptions must map assets to shares.")
        for asset, share in self.exemptions.items():
            if not isinstance(asset, str) or not asset.strip():
                raise ValueError("exemptions must be keyed by asset names.")
            if not _number(share) or not 0 <= share <= 1:
                raise ValueError(f"exemption of {asset} must be in [0, 1].")
        object.__setattr__(self, "exemptions", dict(self.exemptions))
        if not isinstance(self.vorabpauschale, bool):
            raise TypeError("vorabpauschale must be a bool.")
        if not isinstance(self.base_rates, Mapping):
            raise TypeError("base_rates must map years to rates.")
        for year, rate in self.base_rates.items():
            if isinstance(year, bool) or not isinstance(year, int):
                raise ValueError("base_rates must be keyed by years.")
            if not _number(rate) or not -1 < rate < 1:
                raise ValueError(f"base rate of {year} must be in (-1, 1).")
        object.__setattr__(self, "base_rates", dict(self.base_rates))
        if isinstance(self.non_funds, str):
            raise TypeError("non_funds must be a collection of asset names.")
        object.__setattr__(self, "non_funds", frozenset(self.non_funds))

    def exemption(self, asset: str) -> float:
        return float(self.exemptions.get(asset, self.default_exemption))


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class TaxAccount:
    """Lots, loss pot and the current year's allowance of one simulation.

    Every method returns the tax to deduct from cash now; a negative value
    is a refund.
    """

    def __init__(self, config: TaxConfig) -> None:
        if not isinstance(config, TaxConfig):
            raise TypeError("config must be a TaxConfig.")
        self.config = config
        # Per asset: [quantity, unit cost, purchase time or None], oldest first.
        self.lots: dict[str, list[list]] = {}
        self.loss_pot = 0.0
        self.year: int | None = None
        self.allowance_used = 0.0
        # Income above the allowance that was taxed this year.
        self.taxed_income = 0.0
        self.taxes_paid = 0.0
        # Vorabpauschale amounts, before the partial exemption.
        self.deemed_income = 0.0

    def buy(
        self,
        asset: str,
        quantity: float,
        cost: float,
        timestamp: datetime | None = None,
    ) -> None:
        """Record a purchase; ``cost`` includes the fee."""
        if quantity <= 0 or cost < 0:
            raise ValueError("A purchase needs a positive quantity.")
        self.lots.setdefault(asset, []).append([quantity, cost / quantity, timestamp])

    def vorabpauschale(
        self,
        asset: str,
        year: int,
        start_price: float,
        end_price: float,
        timestamp: datetime,
    ) -> float:
        """Tax the deemed income of ``year`` on the lots held in it."""
        config = self.config
        rate = max(config.base_rates.get(year, 0.0), 0.0)
        if not config.vorabpauschale or asset in config.non_funds or rate <= 0:
            return 0.0
        deemed = 0.0
        for lot in self.lots.get(asset, []):
            quantity, _, bought = lot
            if bought is None or bought.year < year:
                share = 1.0
            elif bought.year == year:
                share = (13 - bought.month) / 12
            else:
                continue
            amount = min(
                quantity * start_price * rate * VORABPAUSCHALE_SHARE * share,
                quantity * max(end_price - start_price, 0.0),
            )
            # Already taxed: raise the cost so a sale does not tax it again.
            lot[1] += amount / quantity
            deemed += amount
        if deemed <= 0:
            return 0.0
        self.deemed_income += deemed
        return self._book(deemed * (1.0 - config.exemption(asset)), timestamp)

    def sell(
        self, asset: str, quantity: float, proceeds: float, timestamp: datetime
    ) -> float:
        """Record a sale; ``proceeds`` are net of fees and slippage."""
        cost = self._consume(asset, quantity)
        gain = (proceeds - cost) * (1.0 - self.config.exemption(asset))
        return self._book(gain, timestamp)

    def interest(self, amount: float, timestamp: datetime) -> float:
        return self._book(amount, timestamp)

    def close_asset(self, asset: str) -> None:
        """Drop the lots of a position that was rounded to zero."""
        self.lots.pop(asset, None)

    def liquidation_tax(self, values: Mapping[str, float], timestamp: datetime) -> float:
        """Tax if every position were sold for ``values`` now; no change."""
        snapshot = (
            {asset: [list(lot) for lot in lots] for asset, lots in self.lots.items()},
            self.loss_pot,
            self.year,
            self.allowance_used,
            self.taxed_income,
            self.taxes_paid,
            self.deemed_income,
        )
        try:
            total = 0.0
            for asset, value in values.items():
                held = sum(lot[0] for lot in self.lots.get(asset, []))
                if held > _EPSILON:
                    total += self.sell(asset, held, value, timestamp)
            return total
        finally:
            (
                self.lots,
                self.loss_pot,
                self.year,
                self.allowance_used,
                self.taxed_income,
                self.taxes_paid,
                self.deemed_income,
            ) = snapshot

    def _consume(self, asset: str, quantity: float) -> float:
        lots = self.lots.get(asset, [])
        remaining = quantity
        cost = 0.0
        while remaining > _EPSILON and lots:
            lot_quantity, unit_cost, _ = lots[0]
            used = min(lot_quantity, remaining)
            cost += used * unit_cost
            remaining -= used
            if lot_quantity - used <= _EPSILON * max(1.0, lot_quantity):
                lots.pop(0)
            else:
                lots[0][0] = lot_quantity - used
        if remaining > 1e-9 * max(1.0, quantity):
            raise ValueError(f"Sold more {asset} than was bought.")
        return cost

    def _book(self, income: float, timestamp: datetime) -> float:
        if self.year != timestamp.year:
            self.year = timestamp.year
            self.allowance_used = 0.0
            self.taxed_income = 0.0
        rate = self.config.rate
        tax = 0.0
        if income >= 0:
            income = self._offset(income)
            free = min(income, self.config.allowance - self.allowance_used)
            self.allowance_used += free
            taxable = income - free
            self.taxed_income += taxable
            tax = taxable * rate
        else:
            loss = -income
            refunded = min(loss, self.taxed_income)
            self.taxed_income -= refunded
            tax = -refunded * rate
            loss -= refunded
            freed = min(loss, self.allowance_used)
            self.allowance_used -= freed
            self.loss_pot += loss - freed
        self.taxes_paid += tax
        return tax

    def _offset(self, income: float) -> float:
        used = min(income, self.loss_pot)
        self.loss_pot -= used
        return income - used

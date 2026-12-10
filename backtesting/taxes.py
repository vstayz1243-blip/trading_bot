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

Not modelled: the Vorabpauschale on unrealised fund gains, tax on
distributions (adjusted prices reinvest them tax-free for every strategy
alike), church tax, separate pots for single stocks and special rules such
as the one-year tax exemption of some gold ETCs. Fund costs (TER) are
already contained in fund prices and are not deducted again.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

GERMAN_TAX_RATE = 0.25 * 1.055
GERMAN_ALLOWANCE = 1000.0
# Quantities below this are treated as zero when consuming lots.
_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class TaxConfig:
    rate: float = GERMAN_TAX_RATE
    allowance: float = GERMAN_ALLOWANCE
    default_exemption: float = 0.0
    exemptions: Mapping[str, float] = field(default_factory=dict)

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
        self.lots: dict[str, list[list[float]]] = {}
        self.loss_pot = 0.0
        self.year: int | None = None
        self.allowance_used = 0.0
        # Income above the allowance that was taxed this year.
        self.taxed_income = 0.0
        self.taxes_paid = 0.0

    def buy(self, asset: str, quantity: float, cost: float) -> None:
        """Record a purchase; ``cost`` includes the fee."""
        if quantity <= 0 or cost < 0:
            raise ValueError("A purchase needs a positive quantity.")
        self.lots.setdefault(asset, []).append([quantity, cost / quantity])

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
        )
        try:
            total = 0.0
            for asset, value in values.items():
                held = sum(quantity for quantity, _ in self.lots.get(asset, []))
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
            ) = snapshot

    def _consume(self, asset: str, quantity: float) -> float:
        lots = self.lots.get(asset, [])
        remaining = quantity
        cost = 0.0
        while remaining > _EPSILON and lots:
            lot_quantity, unit_cost = lots[0]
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

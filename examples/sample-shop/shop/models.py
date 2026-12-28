"""Plain data types shared by the whole shop."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Money:
    """An amount in cents, so totals never suffer from float rounding."""

    cents: int
    currency: str = "USD"

    def add(self, other: Money) -> Money:
        if self.currency != other.currency:
            raise ValueError(f"cannot add {other.currency} to {self.currency}")
        return Money(self.cents + other.cents, self.currency)

    def times(self, quantity: int) -> Money:
        return Money(self.cents * quantity, self.currency)


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    price: Money


@dataclass
class Order:
    order_id: str
    lines: dict[str, int]
    total: Money
    status: str = "new"
    history: list[str] = field(default_factory=list)

    def mark(self, status: str) -> None:
        """Change the status and remember the previous one."""
        self.history.append(self.status)
        self.status = status

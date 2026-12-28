"""Stock levels. Items are reserved during checkout and released if the payment fails."""

from .errors import OutOfStock


class Inventory:
    def __init__(self, stock: dict[str, int]) -> None:
        self._stock = dict(stock)

    def available(self, sku: str) -> int:
        return self._stock.get(sku, 0)

    def reserve(self, sku: str, quantity: int) -> None:
        """Take items out of stock, or raise OutOfStock and change nothing."""
        if self.available(sku) < quantity:
            raise OutOfStock(sku)
        self._stock[sku] -= quantity

    def release(self, sku: str, quantity: int) -> None:
        """Put reserved items back."""
        self._stock[sku] = self.available(sku) + quantity

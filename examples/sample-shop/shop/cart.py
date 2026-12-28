"""The shopping cart."""

from .models import Money, Product
from .pricing import apply_discount


class Cart:
    def __init__(self) -> None:
        self._lines: dict[str, tuple[Product, int]] = {}

    def add(self, product: Product, quantity: int = 1) -> None:
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        _, already = self._lines.get(product.sku, (product, 0))
        self._lines[product.sku] = (product, already + quantity)

    def lines(self) -> dict[str, int]:
        return {sku: quantity for sku, (_, quantity) in self._lines.items()}

    def total(self, coupon: str | None = None) -> Money:
        """Sum of all lines, after the coupon."""
        total = Money(0)
        for product, quantity in self._lines.values():
            total = total.add(product.price.times(quantity))
        return apply_discount(total, coupon)

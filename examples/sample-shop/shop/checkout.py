"""Checkout: reserve stock, take the payment, tell the customer."""

import itertools

from .cart import Cart
from .errors import ShopError
from .inventory import Inventory
from .models import Order
from .notifications import Notifier
from .payments import Gateway


class CheckoutService:
    def __init__(self, inventory: Inventory, gateway: Gateway, notifier: Notifier) -> None:
        self.inventory = inventory
        self.gateway = gateway
        self.notifier = notifier
        self._ids = itertools.count(1)

    def checkout(self, cart: Cart, card: str, coupon: str | None = None) -> Order:
        """Turn a cart into a paid order. If anything fails, the reserved stock is released."""
        order = Order(f"order-{next(self._ids)}", cart.lines(), cart.total(coupon))
        reserved: list[tuple[str, int]] = []
        try:
            for sku, quantity in order.lines.items():
                self.inventory.reserve(sku, quantity)
                reserved.append((sku, quantity))
            self.gateway.charge(card, order.total)
        except ShopError as exc:
            self._undo(order, reserved, str(exc))
            raise
        order.mark("paid")
        self.notifier.order_paid(order)
        return order

    def _undo(self, order: Order, reserved: list[tuple[str, int]], reason: str) -> None:
        for sku, quantity in reserved:
            self.inventory.release(sku, quantity)
        order.mark("failed")
        self.notifier.order_failed(order, reason)

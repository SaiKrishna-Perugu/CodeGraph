"""Messages to customers."""

from .models import Order


class Notifier:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def order_paid(self, order: Order) -> None:
        self._send(f"Order {order.order_id} is paid: {order.total.cents / 100:.2f} {order.total.currency}")

    def order_failed(self, order: Order, reason: str) -> None:
        self._send(f"Order {order.order_id} failed: {reason}")

    def _send(self, message: str) -> None:
        self.sent.append(message)

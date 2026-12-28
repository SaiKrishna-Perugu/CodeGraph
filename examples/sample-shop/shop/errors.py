"""Errors the shop raises on purpose."""


class ShopError(Exception):
    """Base class: catch this to handle any expected failure."""


class OutOfStock(ShopError):
    def __init__(self, sku: str) -> None:
        super().__init__(f"{sku} is out of stock")
        self.sku = sku


class PaymentDeclined(ShopError):
    """The bank said no. Retrying will not help."""


class GatewayUnavailable(ShopError):
    """The payment gateway did not answer. Retrying may help."""

"""Payment gateways."""

from .errors import GatewayUnavailable, PaymentDeclined
from .models import Money
from .retry import retry


class Gateway:
    """Base class: subclasses implement `_send`."""

    @retry(attempts=3)
    def charge(self, card: str, amount: Money) -> str:
        """Charge a card and return the payment id. Temporary failures are retried."""
        return self._send(card, amount)

    def _send(self, card: str, amount: Money) -> str:
        raise NotImplementedError


class FakeGateway(Gateway):
    """For tests: cards ending in 0002 are declined, and the first `outages` calls fail."""

    def __init__(self, outages: int = 0) -> None:
        self.outages = outages
        self.charged: list[Money] = []

    def _send(self, card: str, amount: Money) -> str:
        if self.outages:
            self.outages -= 1
            raise GatewayUnavailable("no answer")
        if card.endswith("0002"):
            raise PaymentDeclined("card declined")
        self.charged.append(amount)
        return f"pay-{len(self.charged)}"

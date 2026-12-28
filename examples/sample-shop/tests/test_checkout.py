"""Run with: python -m pytest examples/sample-shop"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shop.cart import Cart
from shop.checkout import CheckoutService
from shop.errors import OutOfStock, PaymentDeclined
from shop.inventory import Inventory
from shop.models import Money, Product
from shop.notifications import Notifier
from shop.payments import FakeGateway

MUG = Product("mug", "Coffee mug", Money(1200))


def service(stock=5, outages=0):
    return CheckoutService(Inventory({"mug": stock}), FakeGateway(outages), Notifier())


def cart(quantity=2):
    c = Cart()
    c.add(MUG, quantity)
    return c


def test_checkout_charges_the_discounted_total():
    s = service()
    order = s.checkout(cart(), "4242", coupon="SUMMER25")
    assert order.status == "paid" and s.gateway.charged == [Money(1800)]
    assert s.inventory.available("mug") == 3


def test_declined_card_releases_the_stock():
    s = service()
    with pytest.raises(PaymentDeclined):
        s.checkout(cart(), "0002")
    assert s.inventory.available("mug") == 5 and "failed" in s.notifier.sent[0]


def test_temporary_outage_is_retried():
    assert service(outages=2).checkout(cart(), "4242").status == "paid"


def test_out_of_stock():
    with pytest.raises(OutOfStock):
        service(stock=1).checkout(cart(), "4242")

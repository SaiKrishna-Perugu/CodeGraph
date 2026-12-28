"""Discount rules."""

from .models import Money

COUPONS = {"WELCOME10": 10, "SUMMER25": 25}


def apply_discount(total: Money, coupon: str | None) -> Money:
    """Take the coupon's percentage off. An unknown coupon changes nothing."""
    percent = COUPONS.get(coupon or "", 0)
    return Money(total.cents * (100 - percent) // 100, total.currency)

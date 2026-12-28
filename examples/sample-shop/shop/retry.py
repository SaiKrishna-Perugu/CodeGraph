"""Retry a call that failed for a temporary reason."""

import functools
import time

from .errors import GatewayUnavailable


def retry(attempts: int = 3, delay_s: float = 0.0):
    """Decorator: try again after GatewayUnavailable, waiting twice as long each time."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except GatewayUnavailable:
                    if attempt == attempts:
                        raise
                    time.sleep(delay_s * 2 ** (attempt - 1))

        return wrapper

    return decorate

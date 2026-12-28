# sample-shop

A tiny online shop used to try CodeGraph and to test deployments. Standard library only.

It is small on purpose, but it has what CodeGraph looks for: inheritance, calls across modules, a retry
decorator, tests, a `.gitignore`, one planted prompt-injection comment and one fake password
(both in `shop/legacy.py`).

Questions to try:

- `Who calls Inventory.reserve?`
- `What breaks if I change apply_discount?`
- `How does checkout charge the customer?`
- `What happens when a payment fails?`

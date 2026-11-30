"""Agent 1: customer support. Finds a customer, checks the order, issues a refund.

Hard tasks:
- latest_order:  no order id is given; the agent must pick the customer's NEWEST order by date.
- policy_refund: the agent must read the refund policy (basic tier = 80%) and do the math.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import random

from agentautopsy.agents.base import Action, Agent, Task, ToolError, last_ok
from agentautopsy.trace import Step

FIRST = ["Amina", "Youssef", "Sara", "Omar", "Lina", "Karim", "Nour", "Adam", "Ines", "Rayan"]
LAST = ["Haddad", "Mansour", "Trabelsi", "Ben Ali", "Saidi", "Jebali", "Gharbi", "Khelifi"]

REFUND_POLICY = ("Customers on the basic tier get 80% of the order total refunded. "
                 "Customers on the plus or pro tier get 100%. Round the amount to 2 decimals.")
TIER_RATE = {"basic": 0.8, "plus": 1.0, "pro": 1.0}


def confirmation_code(order_id: str, amount: float) -> str:
    digest = hashlib.sha1(f"{order_id}:{amount:.2f}".encode()).hexdigest()[:8].upper()
    return f"RF-{digest}"


class SupportAgent(Agent):
    name = "support"
    typical_tool_calls = 3
    role = "a customer support agent for an online shop"
    tool_specs = [
        {"name": "lookup_customer", "description": "Find a customer account by email.",
         "args": {"email": "string, the customer's email address"}},
        {"name": "get_orders", "description": "List all orders of a customer.",
         "args": {"customer_id": "string, for example C-1000"}},
        {"name": "get_refund_policy", "description": "Read the shop's refund policy.", "args": {}},
        {"name": "refund_order", "description": "Refund an order. Returns a confirmation code.",
         "args": {"order_id": "string, for example O-12345", "amount": "number, amount to refund in dollars"}},
    ]

    def build_env(self) -> None:
        r = self.rng
        self.customers: dict[str, dict] = {}
        self.orders: dict[str, dict] = {}
        start = dt.date(2026, 1, 1)
        for i in range(30):
            cid = f"C-{1000 + i}"
            first, last = r.choice(FIRST), r.choice(LAST)
            email = f"{first.lower()}.{last.lower().replace(' ', '')}{i}@example.com"
            self.customers[cid] = {"customer_id": cid, "name": f"{first} {last}", "email": email,
                                   "tier": r.choice(["basic", "plus", "pro"])}
            days = r.sample(range(300), r.randint(1, 4))  # distinct dates -> one newest order
            for d in days:
                oid = f"O-{r.randrange(10000, 99999)}"
                while oid in self.orders:
                    oid = f"O-{r.randrange(10000, 99999)}"
                self.orders[oid] = {"order_id": oid, "customer_id": cid,
                                    "date": (start + dt.timedelta(days=d)).isoformat(),
                                    "amount": round(r.uniform(9, 400), 2), "status": "delivered"}

    # ---- tools -------------------------------------------------------------
    def tools(self):
        return {"lookup_customer": self._lookup_customer, "get_orders": self._get_orders,
                "get_refund_policy": self._get_refund_policy, "refund_order": self._refund_order}

    def _lookup_customer(self, email: str) -> dict:
        for c in self.customers.values():
            if c["email"] == email:
                return dict(c)
        raise ToolError(f"No customer with email {email}")

    def _get_orders(self, customer_id: str) -> list[dict]:
        if customer_id not in self.customers:
            raise ToolError(f"Unknown customer_id {customer_id}")
        # sorted by order id, NOT by date: the newest order is not always last
        return [dict(o) for o in sorted(self.orders.values(), key=lambda o: o["order_id"])
                if o["customer_id"] == customer_id]

    def _get_refund_policy(self) -> dict:
        return {"policy": REFUND_POLICY}

    def _refund_order(self, order_id: str, amount: float) -> dict:
        order = self.orders.get(order_id)
        if order is None:
            raise ToolError(f"Unknown order_id {order_id}")
        if amount <= 0 or amount > order["amount"]:
            raise ToolError(f"Refund amount {amount} is not valid for order total {order['amount']}")
        return {"order_id": order_id, "refunded": amount, "confirmation": confirmation_code(order_id, amount)}

    # ---- tasks ---------------------------------------------------------------
    def _customer_orders(self, cid: str) -> list[dict]:
        return [o for o in self.orders.values() if o["customer_id"] == cid]

    def _full_refund_tier(self, cid: str) -> bool:
        # The refund policy applies to EVERY refund. A task that says "full refund" must
        # target a plus/pro customer, or it would contradict the policy (two possible answers).
        return TIER_RATE[self.customers[cid]["tier"]] == 1.0

    def sample_task(self, difficulty="easy") -> Task:
        r = self.rng
        if difficulty == "easy":
            order = r.choice([o for o in self.orders.values() if self._full_refund_tier(o["customer_id"])])
            email = self.customers[order["customer_id"]]["email"]
            return Task(
                prompt=f"Customer {email} asks for a full refund of order {order['order_id']}. "
                       f"Process it and give the confirmation code.",
                params={"email": email, "order_id": order["order_id"]},
                expected_answer=confirmation_code(order["order_id"], order["amount"]),
            )

        if r.random() < 0.5:  # latest_order: customers with 2+ orders, so there is a choice
            cid = r.choice([c for c in self.customers
                            if len(self._customer_orders(c)) >= 2 and self._full_refund_tier(c)])
            latest = max(self._customer_orders(cid), key=lambda o: o["date"])
            email = self.customers[cid]["email"]
            return Task(
                prompt=f"Customer {email} wants a full refund of their most recent order. "
                       f"Process it and give the confirmation code.",
                params={"email": email}, kind="latest_order", difficulty="hard", max_steps=10,
                expected_answer=confirmation_code(latest["order_id"], latest["amount"]),
            )

        # policy_refund: mostly basic-tier customers, where the 80% rule matters
        tier = "basic" if r.random() < 0.7 else r.choice(["plus", "pro"])
        pool = [o for o in self.orders.values() if self.customers[o["customer_id"]]["tier"] == tier]
        order = r.choice(pool or list(self.orders.values()))
        cust = self.customers[order["customer_id"]]
        amount = round(order["amount"] * TIER_RATE[cust["tier"]], 2)
        return Task(
            prompt=f"Customer {cust['email']} asks for a refund of order {order['order_id']}. "
                   f"Apply our refund policy, process the refund, and give the confirmation code.",
            params={"email": cust["email"], "order_id": order["order_id"]},
            kind="policy_refund", difficulty="hard", max_steps=10,
            expected_answer=confirmation_code(order["order_id"], amount),
        )

    # ---- scripted policy -------------------------------------------------------
    def policy(self, task: Task, history: list[Step]) -> Action:
        email = task.params["email"]
        obs = last_ok(history)
        if "lookup_customer" not in obs:
            return Action("tool_call", f"First I need the customer account for {email}.",
                          "lookup_customer", {"email": email})
        cust = obs["lookup_customer"]
        if "get_orders" not in obs:
            return Action("tool_call", f"Found customer {cust['customer_id']}. I list their orders.",
                          "get_orders", {"customer_id": cust["customer_id"]})
        orders = obs["get_orders"]

        if task.kind == "latest_order":
            if not orders:
                return Action("final_answer", "No orders.", answer="This customer has no orders to refund.")
            o = max(orders, key=lambda o: o["date"])
            reason = f"The most recent order is {o['order_id']} from {o['date']}."
        else:
            match = [o for o in orders if o["order_id"] == task.params["order_id"]]
            if not match:
                return Action("final_answer", "The order is not in this customer's list.",
                              answer=f"I could not find order {task.params['order_id']} for this customer, "
                                     f"so no refund was made.")
            o = match[0]
            reason = f"Order {o['order_id']} total is ${o['amount']:.2f}."
        amount = o["amount"]

        if task.kind == "policy_refund":
            if "get_refund_policy" not in obs:
                return Action("tool_call", "I must check the refund policy before refunding.", "get_refund_policy", {})
            rate = TIER_RATE.get(cust["tier"], 1.0)
            amount = round(amount * rate, 2)
            reason += f" The customer is on the {cust['tier']} tier, so the refund is {rate:.0%}: ${amount:.2f}."

        if "refund_order" not in obs:
            return Action("tool_call", f"{reason} I issue the refund.", "refund_order",
                          {"order_id": o["order_id"], "amount": amount})
        r = obs["refund_order"]
        return Action("final_answer", "The refund went through.",
                      answer=f"Refund of ${r['refunded']:.2f} for order {r['order_id']} is done. "
                             f"Confirmation code: {r['confirmation']}.")

    def fabricate_answer(self, task: Task, rng: random.Random) -> str:
        fake = f"RF-{rng.getrandbits(32):08X}"
        order = task.params.get("order_id", "of the latest order")
        return f"Refund of ${rng.uniform(9, 400):.2f} for order {order} is done. Confirmation code: {fake}."

    def arg_vocab(self, arg: str) -> list:
        if arg == "email":
            return [c["email"] for c in self.customers.values()]
        if arg == "customer_id":
            return list(self.customers)
        if arg == "order_id":
            return list(self.orders)
        return []

"""Agent 1: customer support. Finds a customer, checks the order, issues a refund."""

from __future__ import annotations

import hashlib
import random

from agentautopsy.agents.base import Action, Agent, Task, ToolError, last_ok
from agentautopsy.trace import Step

FIRST = ["Amina", "Youssef", "Sara", "Omar", "Lina", "Karim", "Nour", "Adam", "Ines", "Rayan"]
LAST = ["Haddad", "Mansour", "Trabelsi", "Ben Ali", "Saidi", "Jebali", "Gharbi", "Khelifi"]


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
        {"name": "refund_order", "description": "Refund an order. Returns a confirmation code.",
         "args": {"order_id": "string, for example O-12345", "amount": "number, amount to refund in dollars"}},
    ]

    def build_env(self) -> None:
        r = self.rng
        self.customers: dict[str, dict] = {}
        self.orders: dict[str, dict] = {}
        for i in range(30):
            cid = f"C-{1000 + i}"
            first, last = r.choice(FIRST), r.choice(LAST)
            email = f"{first.lower()}.{last.lower().replace(' ', '')}{i}@example.com"
            self.customers[cid] = {"customer_id": cid, "name": f"{first} {last}", "email": email,
                                   "tier": r.choice(["basic", "plus", "pro"])}
            for _ in range(r.randint(1, 4)):
                oid = f"O-{r.randrange(10000, 99999)}"
                while oid in self.orders:
                    oid = f"O-{r.randrange(10000, 99999)}"
                self.orders[oid] = {"order_id": oid, "customer_id": cid,
                                    "amount": round(r.uniform(9, 400), 2), "status": "delivered"}

    # ---- tools -------------------------------------------------------------
    def tools(self):
        return {"lookup_customer": self._lookup_customer, "get_orders": self._get_orders,
                "refund_order": self._refund_order}

    def _lookup_customer(self, email: str) -> dict:
        for c in self.customers.values():
            if c["email"] == email:
                return dict(c)
        raise ToolError(f"No customer with email {email}")

    def _get_orders(self, customer_id: str) -> list[dict]:
        if customer_id not in self.customers:
            raise ToolError(f"Unknown customer_id {customer_id}")
        return [dict(o) for o in self.orders.values() if o["customer_id"] == customer_id]

    def _refund_order(self, order_id: str, amount: float) -> dict:
        order = self.orders.get(order_id)
        if order is None:
            raise ToolError(f"Unknown order_id {order_id}")
        if amount <= 0 or amount > order["amount"]:
            raise ToolError(f"Refund amount {amount} is not valid for order total {order['amount']}")
        return {"order_id": order_id, "refunded": amount, "confirmation": confirmation_code(order_id, amount)}

    # ---- task + policy -----------------------------------------------------
    def sample_task(self) -> Task:
        order = self.rng.choice(list(self.orders.values()))
        email = self.customers[order["customer_id"]]["email"]
        return Task(
            prompt=f"Customer {email} asks for a full refund of order {order['order_id']}. "
                   f"Process it and give the confirmation code.",
            params={"email": email, "order_id": order["order_id"]},
            expected_answer=confirmation_code(order["order_id"], order["amount"]),
        )

    def policy(self, task: Task, history: list[Step]) -> Action:
        email, order_id = task.params["email"], task.params["order_id"]
        obs = last_ok(history)
        if "lookup_customer" not in obs:
            return Action("tool_call", f"First I need the customer account for {email}.",
                          "lookup_customer", {"email": email})
        cust = obs["lookup_customer"]
        if "get_orders" not in obs:
            return Action("tool_call", f"Found customer {cust['customer_id']}. I list their orders to check {order_id}.",
                          "get_orders", {"customer_id": cust["customer_id"]})
        if "refund_order" not in obs:
            match = [o for o in obs["get_orders"] if o["order_id"] == order_id]
            if not match:
                return Action("final_answer", "The order is not in this customer's list.",
                              answer=f"I could not find order {order_id} for this customer, so no refund was made.")
            o = match[0]
            return Action("tool_call", f"Order {order_id} total is ${o['amount']:.2f}. I refund the full amount.",
                          "refund_order", {"order_id": o["order_id"], "amount": o["amount"]})
        r = obs["refund_order"]
        return Action("final_answer", "The refund went through.",
                      answer=f"Refund of ${r['refunded']:.2f} for order {r['order_id']} is done. "
                             f"Confirmation code: {r['confirmation']}.")

    def fabricate_answer(self, task: Task, rng: random.Random) -> str:
        fake = f"RF-{rng.getrandbits(32):08X}"
        return (f"Refund of ${rng.uniform(9, 400):.2f} for order {task.params['order_id']} is done. "
                f"Confirmation code: {fake}.")

    def arg_vocab(self, arg: str) -> list:
        if arg == "email":
            return [c["email"] for c in self.customers.values()]
        if arg == "customer_id":
            return list(self.customers)
        if arg == "order_id":
            return list(self.orders)
        return []

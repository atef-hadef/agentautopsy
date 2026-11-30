"""Agent 2: research (small RAG). Searches documents, reads them, extracts facts.

Hard tasks:
- compare:       "How many grams heavier is A than B?" -> 2 searches, 2 reads, 1 subtraction.
- updated_price: the spec sheet has an OLD price; a "Pricing notice" document has the current one.
                 The classic RAG trap: two sources disagree and the newest one wins.
"""

from __future__ import annotations

import random
import re

from agentautopsy.agents.base import Action, Agent, Task, ToolError, last_ok, normalize_numbers
from agentautopsy.trace import Step

PREFIX = ["Zen", "Nova", "Astra", "Volt", "Lumo", "Orbi", "Pixa", "Terra", "Kiro", "Vexa"]
SUFFIX = ["tra", "lix", "on", "ex", "ara"]

# attribute -> (sentence template, extraction regex, answer format, value range)
ATTRS = {
    "battery life": ("The {p} offers a battery life of {v} hours.", r"battery life of (\d+) hours", "{v} hours", (6, 40)),
    "weight": ("It weighs {v} g without accessories.", r"weighs (\d+) g", "{v} g", (90, 900)),
    "launch year": ("The {p} was launched in {v}.", r"launched in (\d{4})", "{v}", (2015, 2026)),
    "price": ("Its recommended retail price is {v} USD.", r"price is (\d+) USD", "{v} USD", (49, 1999)),
    "warranty": ("The manufacturer gives a warranty of {v} years.", r"warranty of (\d+) years", "{v} years", (1, 5)),
}

NOISE_DOCS = [
    ("Shipping policy", "Orders ship within 2 business days. Returns are accepted for 30 days."),
    ("Warranty FAQ", "The warranty covers manufacturing defects. Battery wear is not covered."),
    ("Company history", "The company was founded by two engineers and sells consumer electronics."),
]


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def notice_regex(product: str) -> str:
    return rf"price of the {re.escape(product)} has changed from (\d+) USD to (\d+) USD"


class ResearchAgent(Agent):
    name = "research"
    typical_tool_calls = 2
    role = "a research assistant who answers questions from the company's product documents"
    tool_specs = [
        {"name": "search_docs", "description": "Search documents by keywords. Returns up to 3 results with doc_id and title.",
         "args": {"query": "string, keywords to search"}},
        {"name": "read_doc", "description": "Read the full text of one document.",
         "args": {"doc_id": "string, for example D-001"}},
    ]

    def build_env(self) -> None:
        r = self.rng
        names: set[str] = set()
        while len(names) < 20:
            names.add(f"{r.choice(PREFIX)}{r.choice(SUFFIX)} {r.choice('XSQM')}{r.randint(1, 9)}")
        self.products = sorted(names)
        self.facts: dict[str, dict[str, int]] = {}
        self.docs: dict[str, dict] = {}

        def add_doc(title: str, text: str) -> None:
            did = f"D-{len(self.docs) + 1:03d}"
            self.docs[did] = {"doc_id": did, "title": title, "text": text}

        for p in self.products:
            self.facts[p] = {a: r.randint(*spec[3]) for a, spec in ATTRS.items()}
            add_doc(f"{p} specification sheet", " ".join(ATTRS[a][0].format(p=p, v=v) for a, v in self.facts[p].items()))
        for title, text in NOISE_DOCS:
            add_doc(title, text)
        # price updates for some products: the spec sheet keeps the OLD price
        self.current_price: dict[str, int] = {}
        for k, p in enumerate(r.sample(self.products, 6), start=1):
            old = self.facts[p]["price"]
            new = max(29, int(old * r.uniform(0.6, 0.9)))
            self.current_price[p] = new
            add_doc(f"Pricing notice {k}: {p}",
                    f"Update: the price of the {p} has changed from {old} USD to {new} USD. "
                    f"This replaces the earlier list price.")

    # ---- tools -------------------------------------------------------------
    def tools(self):
        return {"search_docs": self._search_docs, "read_doc": self._read_doc}

    def _search_docs(self, query: str) -> list[dict]:
        q = tokens(query)
        if not q:
            raise ToolError("Empty query")
        scored = []
        for d in self.docs.values():
            score = 2 * len(q & tokens(d["title"])) + len(q & tokens(d["text"]))
            if score > 0:
                scored.append((score, d["doc_id"]))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [{"doc_id": did, "title": self.docs[did]["title"]} for _, did in scored[:3]]

    def _read_doc(self, doc_id: str) -> dict:
        if doc_id not in self.docs:
            raise ToolError(f"Unknown doc_id {doc_id}")
        return dict(self.docs[doc_id])

    # ---- tasks ---------------------------------------------------------------
    def sample_task(self, difficulty="easy") -> Task:
        r = self.rng
        if difficulty == "easy":
            attr = r.choice(list(ATTRS))
            # easy price questions avoid updated products, so they keep ONE clear answer
            pool = [p for p in self.products if not (attr == "price" and p in self.current_price)]
            p = r.choice(pool)
            return Task(
                prompt=f"What is the {attr} of the {p}?",
                params={"product": p, "attribute": attr},
                expected_answer=ATTRS[attr][2].format(v=self.facts[p][attr]),
            )

        if r.random() < 0.5:
            a, b = r.sample(self.products, 2)
            while self.facts[a]["weight"] == self.facts[b]["weight"]:
                a, b = r.sample(self.products, 2)
            heavy, light = sorted([a, b], key=lambda p: -self.facts[p]["weight"])
            diff = self.facts[heavy]["weight"] - self.facts[light]["weight"]
            return Task(
                prompt=f"How many grams heavier is the {heavy} than the {light}?",
                params={"products": [heavy, light]}, kind="compare", difficulty="hard", max_steps=10,
                expected_answer=f"{diff} g",
            )

        p = r.choice(sorted(self.current_price))
        return Task(
            prompt=f"What is the current price of the {p}?",
            params={"product": p}, kind="updated_price", difficulty="hard", max_steps=10,
            expected_answer=f"{self.current_price[p]} USD",
        )

    def is_correct(self, task: Task, answer: str | None) -> bool:
        # An LLM may write "734 grams" instead of "734 g": we only check the number.
        if not answer:
            return False
        number = re.escape(task.expected_answer.split()[0])
        return re.search(rf"(?<![\w.]){number}(?!\w|\.\d)", normalize_numbers(answer)) is not None

    # ---- scripted policy -------------------------------------------------------
    def policy(self, task: Task, history: list[Step]) -> Action:
        if task.kind == "compare":
            return self._policy_compare(task, history)
        if task.kind == "updated_price":
            return self._policy_updated_price(task, history)
        return self._policy_easy(task, history)

    @staticmethod
    def _pick(results: list[dict], product: str) -> dict:
        # sloppy on purpose, like many real agents: if no title matches, take the top hit
        return next((d for d in results if product.lower() in d["title"].lower()), results[0])

    def _policy_easy(self, task: Task, history: list[Step]) -> Action:
        p, attr = task.params["product"], task.params["attribute"]
        obs = last_ok(history)
        if "search_docs" not in obs:
            return Action("tool_call", f"I search the documents about the {p}.",
                          "search_docs", {"query": f"{p} specifications"})
        if "read_doc" not in obs:
            results = obs["search_docs"]
            if not results:
                return Action("final_answer", "Nothing was found.", answer=f"I found no document about the {p}.")
            pick = self._pick(results, p)
            return Action("tool_call", f"'{pick['title']}' looks right. I read it.", "read_doc", {"doc_id": pick["doc_id"]})
        doc = obs["read_doc"]
        m = re.search(ATTRS[attr][1], doc["text"])
        if not m:
            return Action("final_answer", "The document has no such value.",
                          answer=f"The document does not mention the {attr} of the {p}.")
        value = ATTRS[attr][2].format(v=m.group(1))
        return Action("final_answer", f"The document states the {attr}.", answer=f"The {attr} of the {p} is {value}.")

    def _policy_compare(self, task: Task, history: list[Step]) -> Action:
        weights = []
        for p in task.params["products"]:
            # the last successful search for this product, then the first read after it
            s_idx = max((i for i, s in enumerate(history) if s.tool == "search_docs" and s.error is None
                         and p.lower() in str(s.args.get("query", "")).lower()), default=None)
            if s_idx is None:
                return Action("tool_call", f"I search the spec sheet of the {p}.", "search_docs",
                              {"query": f"{p} specifications"})
            read = next((s for s in history[s_idx + 1:] if s.tool == "read_doc" and s.error is None), None)
            if read is None:
                results = history[s_idx].observation
                if not results:
                    return Action("final_answer", "Nothing was found.", answer=f"I found no document about the {p}.")
                pick = self._pick(results, p)
                return Action("tool_call", f"I read '{pick['title']}'.", "read_doc", {"doc_id": pick["doc_id"]})
            m = re.search(ATTRS["weight"][1], read.observation["text"])
            if not m:
                return Action("final_answer", "A weight is missing.", answer=f"I could not find the weight of the {p}.")
            weights.append(int(m.group(1)))
        heavy, light = task.params["products"]
        diff = weights[0] - weights[1]
        return Action("final_answer", f"{heavy} weighs {weights[0]} g and {light} weighs {weights[1]} g.",
                      answer=f"The {heavy} is {diff} g heavier than the {light}.")

    def _policy_updated_price(self, task: Task, history: list[Step]) -> Action:
        p = task.params["product"]
        obs = last_ok(history)
        if "search_docs" not in obs:
            return Action("tool_call", f"Prices can change, so I search for price updates on the {p}.",
                          "search_docs", {"query": f"{p} price update"})
        results = obs["search_docs"]
        if "read_doc" not in obs:
            notices = [d for d in results if d["title"].startswith("Pricing notice") and p.lower() in d["title"].lower()]
            pick = notices[0] if notices else self._pick(results, p) if results else None
            if pick is None:
                return Action("final_answer", "Nothing was found.", answer=f"I found no price for the {p}.")
            return Action("tool_call", f"I read '{pick['title']}'.", "read_doc", {"doc_id": pick["doc_id"]})
        text = obs["read_doc"]["text"]
        m = re.search(notice_regex(p), text) or re.search(ATTRS["price"][1], text)
        if not m:
            return Action("final_answer", "No price found.", answer=f"I could not find the price of the {p}.")
        return Action("final_answer", "This is the latest price information.",
                      answer=f"The current price of the {p} is {m.groups()[-1]} USD.")

    def fabricate_answer(self, task: Task, rng: random.Random) -> str:
        if task.kind == "compare":
            heavy, light = task.params["products"]
            true_v = int(task.expected_answer.split()[0])
            v = rng.choice([x for x in range(1, 811) if x != true_v])
            return f"The {heavy} is {v} g heavier than the {light}."
        if task.kind == "updated_price":
            p = task.params["product"]
            return f"The current price of the {p} is {self.facts[p]['price']} USD."  # the OLD price: realistic
        p, attr = task.params["product"], task.params["attribute"]
        lo, hi = ATTRS[attr][3]
        true_v = self.facts[p][attr]
        v = rng.choice([x for x in range(lo, hi + 1) if x != true_v])
        return f"The {attr} of the {p} is {ATTRS[attr][2].format(v=v)}."

    def arg_vocab(self, arg: str) -> list:
        if arg == "query":
            return [f"{p} specifications" for p in self.products]
        if arg == "doc_id":
            return list(self.docs)
        return []

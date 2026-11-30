"""Agent 2: research (small RAG). Searches documents, reads one, extracts a fact."""

from __future__ import annotations

import random
import re

from agentautopsy.agents.base import Action, Agent, Task, ToolError, last_ok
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

    def is_correct(self, task: Task, answer: str | None) -> bool:
        # An LLM may write "734 grams" instead of "734 g": we only check the number.
        if not answer:
            return False
        number = re.escape(task.expected_answer.split()[0])
        return re.search(rf"(?<![\w.]){number}(?!\w|\.\d)", answer) is not None

    def build_env(self) -> None:
        r = self.rng
        names: set[str] = set()
        while len(names) < 20:
            names.add(f"{r.choice(PREFIX)}{r.choice(SUFFIX)} {r.choice('XSQM')}{r.randint(1, 9)}")
        self.products = sorted(names)
        self.facts: dict[str, dict[str, int]] = {}
        self.docs: dict[str, dict] = {}
        for i, p in enumerate(self.products):
            self.facts[p] = {a: r.randint(*spec[3]) for a, spec in ATTRS.items()}
            text = " ".join(ATTRS[a][0].format(p=p, v=v) for a, v in self.facts[p].items())
            did = f"D-{i + 1:03d}"
            self.docs[did] = {"doc_id": did, "title": f"{p} specification sheet", "text": text}
        for j, (title, text) in enumerate(NOISE_DOCS):
            did = f"D-{len(self.products) + j + 1:03d}"
            self.docs[did] = {"doc_id": did, "title": title, "text": text}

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

    # ---- task + policy -----------------------------------------------------
    def sample_task(self) -> Task:
        p = self.rng.choice(self.products)
        attr = self.rng.choice(list(ATTRS))
        return Task(
            prompt=f"What is the {attr} of the {p}?",
            params={"product": p, "attribute": attr},
            expected_answer=ATTRS[attr][2].format(v=self.facts[p][attr]),
        )

    def policy(self, task: Task, history: list[Step]) -> Action:
        p, attr = task.params["product"], task.params["attribute"]
        obs = last_ok(history)
        if "search_docs" not in obs:
            return Action("tool_call", f"I search the documents about the {p}.",
                          "search_docs", {"query": f"{p} specifications"})
        if "read_doc" not in obs:
            results = obs["search_docs"]
            if not results:
                return Action("final_answer", "Nothing was found.", answer=f"I found no document about the {p}.")
            # sloppy on purpose, like many real agents: if no title matches, take the top hit
            pick = next((d for d in results if p.lower() in d["title"].lower()), results[0])
            return Action("tool_call", f"'{pick['title']}' looks right. I read it.", "read_doc", {"doc_id": pick["doc_id"]})
        doc = obs["read_doc"]
        m = re.search(ATTRS[attr][1], doc["text"])
        if not m:
            return Action("final_answer", "The document has no such value.",
                          answer=f"The document does not mention the {attr} of the {p}.")
        value = ATTRS[attr][2].format(v=m.group(1))
        return Action("final_answer", f"The document states the {attr}.", answer=f"The {attr} of the {p} is {value}.")

    def fabricate_answer(self, task: Task, rng: random.Random) -> str:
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

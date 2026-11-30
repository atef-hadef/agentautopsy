"""Agent 3: data analyst. Explores tables, then runs aggregate queries.

Hard tasks:
- best_region: "Which region sold the most X?" There is no GROUP BY, so it needs one
               query per region (5), then the maximum.
- stock:       "How many X do we have in stock?" The obvious table is `sales`,
               but stock lives in the `inventory` table.
"""

from __future__ import annotations

import random
import re

from agentautopsy.agents.base import Action, Agent, Task, ToolError, last_ok
from agentautopsy.trace import Step

REGIONS = ["North", "South", "East", "West", "Center"]
PRODUCTS = ["dates", "olive oil", "harissa", "couscous", "honey", "almonds"]
WAREHOUSES = ["Tunis", "Sfax", "Sousse", "Gabes"]
AGGS = ["sum", "avg", "count", "max"]


def fmt(agg: str, value: float | int | None) -> str:
    if value is None:
        return "none"
    return f"{value:.2f}" if agg == "avg" else str(int(value))


class AnalystAgent(Agent):
    name = "analyst"
    typical_tool_calls = 3
    role = "a data analyst with access to a small database"
    tool_specs = [
        {"name": "list_tables", "description": "List the tables in the database.", "args": {}},
        {"name": "describe_table", "description": "Show the columns and row count of a table.",
         "args": {"table": "string, table name"}},
        {"name": "run_query", "description": "Compute an aggregate over the rows that match the filters.",
         "args": {"table": "string, table name", "column": "string, column to aggregate",
                  "agg": "string, one of: sum, avg, count, max",
                  "filters": 'object, column -> exact value, for example {"region": "North"}; {} for all rows'}},
    ]

    def build_env(self) -> None:
        r = self.rng
        self.tables: dict[str, list[dict]] = {
            "sales": [
                {"region": r.choice(REGIONS), "product": r.choice(PRODUCTS),
                 "units": r.randint(1, 120), "unit_price": round(r.uniform(2, 60), 2)}
                for _ in range(200)
            ],
            "inventory": [
                {"warehouse": w, "product": p, "stock": r.randint(0, 900)} for w in WAREHOUSES for p in PRODUCTS
            ],
        }

    # ---- tools -------------------------------------------------------------
    def tools(self):
        return {"list_tables": self._list_tables, "describe_table": self._describe_table,
                "run_query": self._run_query}

    def _list_tables(self) -> list[str]:
        return sorted(self.tables)

    def _describe_table(self, table: str) -> dict:
        if table not in self.tables:
            raise ToolError(f"Unknown table {table}")
        rows = self.tables[table]
        return {"table": table, "columns": list(rows[0]), "rows": len(rows)}

    def _run_query(self, table: str, column: str, agg: str, filters: dict) -> dict:
        if table not in self.tables:
            raise ToolError(f"Unknown table {table}")
        rows = self.tables[table]
        if column not in rows[0]:
            raise ToolError(f"Unknown column {column} in {table}")
        if agg not in AGGS:
            raise ToolError(f"Unsupported aggregate {agg}")
        if not isinstance(filters, dict):
            raise ToolError("filters must be an object")
        for k in filters:
            if k not in rows[0]:
                raise ToolError(f"Unknown filter column {k}")
        hit = [row for row in rows if all(row[k] == v for k, v in filters.items())]
        values = [row[column] for row in hit]
        if agg == "count":
            value = len(hit)
        elif not values:
            value = None
        elif agg == "sum":
            value = sum(values)
        elif agg == "avg":
            value = round(sum(values) / len(values), 2)
        else:
            value = max(values)
        return {"value": value, "rows_matched": len(hit)}

    def _region_totals(self, product: str) -> dict[str, int]:
        return {reg: self._run_query("sales", "units", "sum", {"region": reg, "product": product})["value"] or 0
                for reg in REGIONS}

    # ---- tasks ---------------------------------------------------------------
    def _answer(self, query: dict, value) -> str:
        return f"The {query['agg']} of {query['column']} for {query['filters']} is {fmt(query['agg'], value)}."

    def sample_task(self, difficulty="easy") -> Task:
        r = self.rng
        if difficulty == "easy":
            if r.random() < 0.5:
                reg, prod = r.choice(REGIONS), r.choice(PRODUCTS)
                prompt = f"How many units of {prod} were sold in the {reg} region in total?"
                q = {"table": "sales", "column": "units", "agg": "sum", "filters": {"region": reg, "product": prod}}
            else:
                prod = r.choice(PRODUCTS)
                prompt = f"What is the average unit price of {prod} across all sales?"
                q = {"table": "sales", "column": "unit_price", "agg": "avg", "filters": {"product": prod}}
            truth = self._run_query(**q)["value"]
            return Task(prompt=prompt, params={"query": q}, expected_answer=fmt(q["agg"], truth))

        if r.random() < 0.5:
            # only products with ONE clear winner (no tie), so there is one correct answer
            candidates = []
            for p in PRODUCTS:
                totals = sorted(self._region_totals(p).values(), reverse=True)
                if totals[0] > totals[1]:
                    candidates.append(p)
            prod = r.choice(candidates or PRODUCTS)
            totals = self._region_totals(prod)
            best = max(totals, key=totals.get)
            return Task(
                prompt=f"Which region sold the most units of {prod}, and how many units did it sell?",
                params={"product": prod}, kind="best_region", difficulty="hard", max_steps=12,
                expected_answer=str(totals[best]), check={"region": best},
            )

        prod = r.choice(PRODUCTS)
        total = self._run_query("inventory", "stock", "sum", {"product": prod})["value"]
        return Task(
            prompt=f"How many units of {prod} do we have in stock in total, across all warehouses?",
            params={"product": prod}, kind="stock", difficulty="hard", max_steps=10,
            expected_answer=str(total),
        )

    def is_correct(self, task: Task, answer: str | None) -> bool:
        if not super().is_correct(task, answer):
            return False
        region = task.check.get("region")
        return region is None or re.search(rf"\b{region}\b", answer or "", re.IGNORECASE) is not None

    # ---- scripted policy -------------------------------------------------------
    def policy(self, task: Task, history: list[Step]) -> Action:
        obs = last_ok(history)
        table = "inventory" if task.kind == "stock" else "sales"
        if "list_tables" not in obs:
            return Action("tool_call", "I check which tables exist.", "list_tables", {})
        if "describe_table" not in obs or obs["describe_table"].get("table") != table:
            if table not in obs["list_tables"]:
                return Action("final_answer", "The table is missing.", answer=f"There is no {table} table.")
            why = " Stock is in the inventory table, not in sales." if task.kind == "stock" else ""
            return Action("tool_call", f"I look at the columns of {table}.{why}", "describe_table", {"table": table})
        cols = obs["describe_table"]["columns"]

        if task.kind == "best_region":
            prod = task.params["product"]
            done = {s.args["filters"]["region"]: s.observation["value"] or 0 for s in history
                    if s.tool == "run_query" and s.error is None and isinstance(s.args.get("filters"), dict)
                    and s.args["filters"].get("product") == prod and s.args["filters"].get("region") in REGIONS
                    and s.args.get("column") == "units" and s.args.get("agg") == "sum"}
            todo = [reg for reg in REGIONS if reg not in done]
            if todo:
                return Action("tool_call", f"There is no group-by, so I sum units of {prod} region by region: {todo[0]}.",
                              "run_query", {"table": "sales", "column": "units", "agg": "sum",
                                            "filters": {"region": todo[0], "product": prod}})
            best = max(done, key=done.get)
            return Action("final_answer", f"Totals per region: {done}.",
                          answer=f"The {best} region sold the most {prod}: {done[best]} units.")

        if task.kind == "stock":
            q = {"table": "inventory", "column": "stock", "agg": "sum", "filters": {"product": task.params["product"]}}
        else:
            q = task.params["query"]
        if "run_query" not in obs:
            missing = [c for c in [q["column"], *q["filters"]] if c not in cols]
            if missing:
                return Action("final_answer", "Columns are missing.", answer=f"The table has no column {missing[0]}.")
            return Action("tool_call", f"I compute the {q['agg']} of {q['column']}.", "run_query",
                          {"table": q["table"], "column": q["column"], "agg": q["agg"], "filters": dict(q["filters"])})
        res = obs["run_query"]
        if task.kind == "stock":
            return Action("final_answer", "The query summed all warehouses.",
                          answer=f"We have {fmt('sum', res['value'])} units of {task.params['product']} in stock.")
        return Action("final_answer", f"The query matched {res['rows_matched']} rows.", answer=self._answer(q, res["value"]))

    def fabricate_answer(self, task: Task, rng: random.Random) -> str:
        if task.kind == "best_region":
            prod = task.params["product"]
            totals = self._region_totals(prod)
            wrong = rng.choice([reg for reg in REGIONS if reg != task.check["region"]])
            return f"The {wrong} region sold the most {prod}: {totals[wrong]} units."
        if task.kind == "stock":
            prod = task.params["product"]
            sold = self._run_query("sales", "units", "sum", {"product": prod})["value"] or 0
            return f"We have {sold} units of {prod} in stock."  # units SOLD, the realistic mix-up
        q = task.params["query"]
        true_v = float(task.expected_answer) if task.expected_answer != "none" else 10.0
        fake = true_v * rng.choice([0.5, 0.8, 1.2, 1.5]) + rng.choice([1, 3, 7])
        return self._answer(q, round(fake, 2) if q["agg"] == "avg" else int(fake))

    def arg_vocab(self, arg: str) -> list:
        return {"table": list(self.tables), "region": REGIONS, "product": PRODUCTS,
                "column": ["units", "unit_price", "stock", "region", "product"], "agg": AGGS}.get(arg, [])

"""Agent 3: data analyst. Explores tables, then runs an aggregate query."""

from __future__ import annotations

import random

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

    # ---- task + policy -----------------------------------------------------
    def _answer(self, query: dict, value) -> str:
        return f"The {query['agg']} of {query['column']} for {query['filters']} is {fmt(query['agg'], value)}."

    def sample_task(self) -> Task:
        r = self.rng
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

    def policy(self, task: Task, history: list[Step]) -> Action:
        q = task.params["query"]
        obs = last_ok(history)
        if "list_tables" not in obs:
            return Action("tool_call", "I check which tables exist.", "list_tables", {})
        if "describe_table" not in obs:
            if q["table"] not in obs["list_tables"]:
                return Action("final_answer", "The table is missing.", answer=f"There is no {q['table']} table.")
            return Action("tool_call", f"I look at the columns of {q['table']}.", "describe_table", {"table": q["table"]})
        if "run_query" not in obs:
            cols = obs["describe_table"]["columns"]
            missing = [c for c in [q["column"], *q["filters"]] if c not in cols]
            if missing:
                return Action("final_answer", "Columns are missing.", answer=f"The table has no column {missing[0]}.")
            return Action("tool_call", f"I compute the {q['agg']} of {q['column']}.", "run_query",
                          {"table": q["table"], "column": q["column"], "agg": q["agg"], "filters": dict(q["filters"])})
        res = obs["run_query"]
        return Action("final_answer", f"The query matched {res['rows_matched']} rows.", answer=self._answer(q, res["value"]))

    def fabricate_answer(self, task: Task, rng: random.Random) -> str:
        q = task.params["query"]
        true_v = float(task.expected_answer) if task.expected_answer != "none" else 10.0
        fake = true_v * rng.choice([0.5, 0.8, 1.2, 1.5]) + rng.choice([1, 3, 7])
        return self._answer(q, round(fake, 2) if q["agg"] == "avg" else int(fake))

    def arg_vocab(self, arg: str) -> list:
        return {"table": list(self.tables), "region": REGIONS, "product": PRODUCTS,
                "column": ["units", "unit_price", "stock", "region", "product"], "agg": AGGS}.get(arg, [])

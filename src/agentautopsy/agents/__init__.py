from agentautopsy.agents.analyst import AnalystAgent
from agentautopsy.agents.base import Action, Agent, Task, ToolError
from agentautopsy.agents.research import ResearchAgent
from agentautopsy.agents.support import SupportAgent

AGENTS: dict[str, type[Agent]] = {
    "support": SupportAgent,
    "research": ResearchAgent,
    "analyst": AnalystAgent,
}

__all__ = ["AGENTS", "Action", "Agent", "AnalystAgent", "ResearchAgent", "SupportAgent", "Task", "ToolError"]

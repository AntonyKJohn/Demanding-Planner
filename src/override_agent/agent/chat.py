"""Planner chat: ask questions about this week's proposals, run what-ifs. Read-only."""
from __future__ import annotations

from types import SimpleNamespace

from . import prompts
from .context import RunContext
from .llm import LLMClient
from .loop import AgentRun, run_agent
from .tools import ToolBox

CHAT_TOOLS = ["get_run_overview", "get_rule_checks", "list_proposals", "get_item", "get_item_series",
              "simulate_override", "get_class_summary", "get_policy", "get_outcomes", "get_learnings", "search_knowledge",
              "get_item_performance", "get_trend_changes", "get_hard_to_forecast", "get_agent_vs_system",
              "get_risk_report", "get_accuracy_report"]
MAX_HISTORY_MESSAGES = 40


def _trim(messages: list[dict]) -> list[dict]:
    """Drop the oldest whole turns (a turn starts at a user TEXT message) so tool_use/tool_result pairs stay intact."""
    if len(messages) <= MAX_HISTORY_MESSAGES:
        return messages
    starts = [i for i, m in enumerate(messages)
              if m["role"] == "user" and m["content"] and m["content"][0].get("type") == "text"]
    for s in starts:
        if len(messages) - s <= MAX_HISTORY_MESSAGES:
            return messages[s:]
    return messages[starts[-1]:] if starts else messages


class ChatSession:
    def __init__(self, client: LLMClient, ctx: RunContext, cfg: SimpleNamespace):
        self.client, self.cfg = client, cfg
        self.toolbox = ToolBox(ctx)
        self.messages: list[dict] = []
        self.runs: list[AgentRun] = []

    def ask(self, question: str) -> str:
        run = run_agent(self.client, "chat", prompts.CHAT, question, self.toolbox, CHAT_TOOLS, self.cfg,
                        messages=_trim(self.messages))
        self.messages = run.messages
        self.runs.append(run)
        if run.stopped == "error":
            return f"(The assistant could not answer: {run.error})"
        if run.stopped != "end_turn" or not run.final_text:
            return f"(Stopped early: {run.stopped}. Try a narrower question.)"
        return ("[UNVERIFIED: some figures could not be traced to tool output] " if run.unverified else "") + run.final_text

"""The tool-use loop shared by every agent.

Guardrails enforced here (not left to the prompt):
  * only the tools the agent was given can run
  * hard caps on model turns, tool calls and tokens
  * grounding check on the final text, with at most ONE repair round, then it is flagged unverified
  * full transcript kept for audit
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

from .grounding import GroundingResult, check_grounding
from .llm import LLMClient
from .tools import ToolBox, specs_for


@dataclass
class AgentRun:
    name: str
    final_text: str = ""
    messages: list[dict] = field(default_factory=list)
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    stopped: str = ""                  # end_turn | max_steps | max_tool_calls | token_budget | error
    grounding: GroundingResult | None = None
    revised: bool = False
    unverified: bool = False
    error: str = ""

    def transcript(self) -> dict:
        return {"agent": self.name, "stopped": self.stopped, "steps": self.steps, "tool_calls": self.tool_calls,
                "tokens": {"input": self.input_tokens, "output": self.output_tokens},
                "revised": self.revised, "unverified": self.unverified, "error": self.error,
                "ungrounded_numbers": self.grounding.ungrounded if self.grounding else [],
                "messages": self.messages}


def run_agent(client: LLMClient, name: str, system: str, user_text: str, toolbox: ToolBox,
              allowed_tools: list[str], agent_cfg: SimpleNamespace, ground: bool = True,
              messages: list[dict] | None = None) -> AgentRun:
    """Run one agent to completion. Pass `messages` to continue a conversation (chat)."""
    run = AgentRun(name)
    msgs = list(messages or [])
    msgs.append({"role": "user", "content": [{"type": "text", "text": user_text}]})
    specs = specs_for(allowed_tools)
    lc = agent_cfg.loop
    gc = agent_cfg.grounding
    first_output_idx = 0 if messages else len(toolbox.outputs)   # continued chats may cite earlier tool results

    def drive() -> bool:
        """Run model turns until a final answer or a budget stops us. Returns True if a final answer arrived."""
        while True:
            if run.steps >= lc.max_steps:
                run.stopped = "max_steps"
                return False
            run.steps += 1
            resp = client.create(system, msgs, specs)
            run.input_tokens += resp.input_tokens
            run.output_tokens += resp.output_tokens
            msgs.append({"role": "assistant", "content": resp.blocks})
            if not resp.tool_uses:
                run.final_text, run.stopped = resp.text, "end_turn"
                return True
            results = []
            for tu in resp.tool_uses:
                if run.tool_calls >= lc.max_tool_calls:
                    out = {"error": "tool-call budget exhausted: give your best answer from what you have"}
                elif tu["name"] not in allowed_tools:
                    out = {"error": f"tool '{tu['name']}' is not available to this agent"}
                else:
                    run.tool_calls += 1
                    out = toolbox.call(tu["name"], tu["input"])
                results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": json.dumps(out, default=str)})
            msgs.append({"role": "user", "content": results})
            if run.input_tokens + run.output_tokens > lc.max_total_tokens:
                run.stopped = "token_budget"
                return False

    try:
        done = drive()
        if done and ground and gc.enabled:
            run.grounding = _check(run, toolbox, first_output_idx, user_text, gc)
            rounds = 0
            while not run.grounding.ok and rounds < gc.max_revision_rounds:
                rounds += 1
                run.revised = True
                msgs.append({"role": "user", "content": [{"type": "text", "text": (
                    "Grounding check failed: these numbers do not appear in any tool result or in the input I gave you: "
                    f"{', '.join(run.grounding.ungrounded[:12])}. Call tools to verify them, then rewrite your answer "
                    "using only verified numbers (remove any you cannot verify). Keep the same output format.")}]})
                if not drive():
                    break
                run.grounding = _check(run, toolbox, first_output_idx, user_text, gc)
            run.unverified = not run.grounding.ok
    except Exception as e:                                         # network / API errors must not crash a cycle
        run.stopped, run.error = "error", f"{type(e).__name__}: {e}"
    run.messages = msgs
    return run


def _check(run: AgentRun, toolbox: ToolBox, first_idx: int, user_text: str, gc) -> GroundingResult:
    pool = toolbox.outputs[first_idx:] + [json.dumps({"input": user_text})]
    return check_grounding(run.final_text, pool, gc.abs_tol, gc.rel_tol, gc.ignore_numbers_below)

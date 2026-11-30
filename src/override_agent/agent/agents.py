"""The agents. Each returns (result, AgentRun|None); `result["source"]` says whether the LLM or the offline
fallback produced it. An LLM failure never breaks a cycle: the fallback takes over and the run is logged.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

from ..util import IssueLog
from . import offline, prompts
from .context import RunContext
from .llm import LLMClient
from .loop import AgentRun, run_agent
from .tools import ToolBox

VERDICT_RANK = {"pass": 0, "revise": 1, "fail": 2}


# ------------------------------------------------------------------ json helpers
def parse_json(text: str) -> dict | None:
    """First JSON object in the text (tolerates ```json fences and chatter around it)."""
    t = re.sub(r"```(?:json)?", "", text or "").strip()
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            depth += (t[i] == "{") - (t[i] == "}")
            if depth == 0:
                try:
                    obj = json.loads(t[start:i + 1])
                    return obj if isinstance(obj, dict) else None
                except ValueError:
                    break
        start = t.find("{", start + 1)
    return None


def _json_agent(client: LLMClient, name: str, system: str, user: str, toolbox: ToolBox, allowed: list[str],
                cfg: SimpleNamespace) -> tuple[AgentRun, dict | None]:
    run = run_agent(client, name, system, user, toolbox, allowed, cfg)
    obj = parse_json(run.final_text)
    if obj is None and run.stopped == "end_turn":                  # one repair attempt for malformed JSON
        run = run_agent(client, name, system,
                        "Your last reply was not a valid JSON object. Reply again with ONLY the JSON object, "
                        "same content, no other text.", toolbox, allowed, cfg, ground=False, messages=run.messages)
        obj = parse_json(run.final_text)
    return run, obj


# ------------------------------------------------------------------ 1. data-quality triage
def dq_triage(client: LLMClient | None, issues: IssueLog, counts: dict, blocked: bool,
              cfg: SimpleNamespace) -> tuple[dict, AgentRun | None]:
    base = offline.dq_offline(issues, blocked)
    if client is None:
        return {**base, "source": "offline"}, None
    user = ("Data-check messages from this week's input files:\n" + "\n".join(issues.as_lines()) +
            f"\n\nProposal counts so far: {json.dumps(counts)}")
    run, obj = _json_agent(client, "dq_triage", prompts.DQ, user, ToolBox_none(), [], cfg)
    if not obj or obj.get("verdict") not in ("proceed", "proceed_with_caution", "stop") or run.stopped == "error":
        return {**base, "source": "offline", "llm_error": run.error or "invalid output"}, run
    res = {"verdict": obj["verdict"], "reasons": [str(r) for r in obj.get("reasons", [])][:8],
           "planner_message": str(obj.get("planner_message", ""))[:400], "source": "llm", "unverified": run.unverified}
    if base["verdict"] == "stop" and res["verdict"] != "stop":      # the model may escalate, never excuse an ERROR
        res["verdict"], res["overridden_by_rules"] = "stop", True
    return res, run


class ToolBox_none:
    """Placeholder toolbox for tool-less agents."""
    outputs: list[str] = []

    def call(self, *_a, **_k):
        return {"error": "no tools for this agent"}


# ------------------------------------------------------------------ 2. reviewer
REVIEW_TOOLS = ["get_run_overview", "get_rule_checks", "list_proposals", "get_item", "get_item_series",
                "get_class_summary", "get_policy", "get_outcomes", "get_learnings", "search_knowledge", "record_note"]


def review_run(client: LLMClient | None, toolbox: ToolBox, cfg: SimpleNamespace) -> tuple[dict, AgentRun | None]:
    ctx = toolbox.ctx
    base = offline.review_offline(ctx)
    if client is None:
        return {**base, "source": "offline"}, None
    user = f"Review this week's run (week of {ctx.current_week}). Start with get_run_overview and get_rule_checks."
    run, obj = _json_agent(client, "reviewer", prompts.REVIEWER, user, toolbox, REVIEW_TOOLS, cfg)
    if not obj or obj.get("verdict") not in VERDICT_RANK or run.stopped == "error":
        return {**base, "source": "offline", "llm_error": run.error or "invalid output"}, run

    findings, dropped = [], 0
    for f in obj.get("findings", [])[:15]:
        k = ctx.resolve_key(str(f.get("key", ""))) if f.get("key") else None
        if f.get("key") and k is None:
            dropped += 1                                          # cited an item that does not exist
            continue
        sev = f.get("severity") if f.get("severity") in ("info", "warn", "critical") else "warn"
        findings.append({"severity": sev, "key": k or "", "week": f.get("week") or None,
                         "issue": str(f.get("issue", ""))[:300], "evidence": str(f.get("evidence", ""))[:300]})
    firsts = [k for k in (ctx.resolve_key(str(x)) for x in obj.get("items_to_check_first", [])[:10]) if k]
    verdict = obj["verdict"]
    if base["verdict"] == "fail" and verdict != "fail":            # may escalate, never excuse a hard failure
        verdict = "fail"
    summary = str(obj.get("summary", ""))[:600]
    if run.unverified:
        summary = "[UNVERIFIED: some figures could not be traced to tool output] " + summary
    return {"verdict": verdict, "summary": summary, "findings": findings, "items_to_check_first": firsts,
            "source": "llm", "unverified": run.unverified, "dropped_findings": dropped}, run


# ------------------------------------------------------------------ 3. explainer
def explain_top(client: LLMClient | None, toolbox: ToolBox, cfg: SimpleNamespace,
                top_n: int | None = None) -> tuple[dict[str, str], list[AgentRun]]:
    ctx = toolbox.ctx
    n = top_n or cfg.explain.top_n
    items = ctx.items[ctx.items["status"] == "PROPOSED"].copy()
    items["abs"] = items["net_delta"].abs()
    keys = list(items.sort_values("abs", ascending=False)["key"].head(n))
    fallback = {x["key"]: x["note"] for x in offline.explain_offline(ctx, keys)["notes"]}
    if client is None or not keys:
        return fallback, []
    notes: dict[str, str] = {}
    runs: list[AgentRun] = []
    for i in range(0, len(keys), 10):
        batch = keys[i:i + 10]
        run, obj = _json_agent(client, "explainer", prompts.EXPLAINER,
                               "Write notes for these item keys:\n" + "\n".join(batch), toolbox,
                               ["get_item", "get_item_series"], cfg)
        runs.append(run)
        if not obj:
            continue
        for x in obj.get("notes", []):
            k = x.get("key")
            if k in batch and isinstance(x.get("note"), str):
                note = x["note"].strip()[:300]
                notes[k] = ("[UNVERIFIED] " + note) if run.unverified else note
    for k in keys:                                                  # anything the LLM missed falls back
        notes.setdefault(k, fallback.get(k, ""))
    return notes, runs


# ------------------------------------------------------------------ 4. briefing
def briefing(client: LLMClient | None, toolbox: ToolBox, cfg: SimpleNamespace, dq: dict,
             review: dict) -> tuple[str, AgentRun | None]:
    ctx = toolbox.ctx
    base = offline.briefing_offline(ctx, dq, review)
    if client is None:
        return base, None
    user = ("Write the planner briefing.\nData-quality verdict: " + json.dumps(
        {k: dq.get(k) for k in ("verdict", "reasons", "planner_message")}) +
        "\nReviewer verdict: " + json.dumps({k: review.get(k) for k in ("verdict", "summary", "items_to_check_first")}))
    run = run_agent(client, "briefing", prompts.BRIEFING, user, toolbox,
                    ["get_run_overview", "get_class_summary", "list_proposals", "get_outcomes", "get_learnings"], cfg)
    if run.stopped != "end_turn" or not run.final_text:
        return base, run
    return (("[UNVERIFIED] " if run.unverified else "") + run.final_text), run

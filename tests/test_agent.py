import json
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from openpyxl import load_workbook

from override_agent.agent import agents, offline
from override_agent.agent.agents import dq_triage, explain_top, parse_json, review_run
from override_agent.agent.chat import ChatSession, _trim
from override_agent.agent.context import RunContext
from override_agent.agent.grounding import check_grounding, numbers_in
from override_agent.agent.llm import AnthropicClient, ScriptedClient, reply, text, tool_use
from override_agent.agent.loop import run_agent
from override_agent.agent.orchestrator import run_agent_cycle
from override_agent.agent.tools import ToolBox
from override_agent.config import load_agent_config
from override_agent.outputs import read_decisions
from override_agent.pipeline import run_cycle
from override_agent.synthetic import make_demo_files
from override_agent.util import IssueLog

CFG = load_agent_config()


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("agent")
    paths = make_demo_files(d / "in", n_items=120, seed=5, random_forecast=False)
    ro = run_cycle(paths["item"], paths["by"], d / "out", snapshot_dir=d / "snap")
    return d, paths, ro


@pytest.fixture()
def ctx(demo):
    return RunContext.from_run_dir(demo[2].out_dir)


@pytest.fixture()
def tb(ctx):
    return ToolBox(ctx)


def _changed_row(ctx):
    w = ctx.weeks[ctx.weeks["changed"]].iloc[0]
    return w["key"], w["week"].isoformat(), w


# ================================================================== tools
def test_overview_matches_report(tb, ctx):
    o = tb.call("get_run_overview", {})
    assert o["counts"] == ctx.report["counts"]
    assert o["proposed_item_weeks"] == int(ctx.weeks["changed"].sum())
    assert "error" not in o


def test_list_proposals_filters_and_caps(tb):
    all_ = tb.call("list_proposals", {"limit": 500})
    assert all_["returned"] <= 25                                   # hard cap
    down = tb.call("list_proposals", {"direction": "down", "limit": 25})
    assert all(i["net_delta"] < 0 for i in down["items"])
    top = tb.call("list_proposals", {"sort_by": "abs_delta", "limit": 5})["items"]
    assert [abs(i["net_delta"]) for i in top] == sorted((abs(i["net_delta"]) for i in top), reverse=True)


def test_get_item_matches_engine_output_and_resolves_bare_item_number(tb, ctx):
    key, _, _ = _changed_row(ctx)
    d = tb.call("get_item", {"key": key})
    row = ctx.items[ctx.items["key"] == key].iloc[0]
    assert d["engine_rationale"] == row["rationale"]
    assert len(d["weeks"]) == int((ctx.weeks["key"] == key).sum())
    bare = tb.call("get_item", {"key": key.split("|")[1]})
    assert bare["key"] == key
    assert "error" in tb.call("get_item", {"key": "nope"})


def test_get_item_series_has_history_and_forecast(tb, ctx):
    key, _, _ = _changed_row(ctx)
    s = tb.call("get_item_series", {"key": key, "history_weeks": 4})
    kinds = [w["kind"] for w in s["weeks"]]
    assert kinds.count("history") == 4 and kinds.count("forecast") >= 6
    assert all("total" in w and "ly" in w for w in s["weeks"])


def test_simulate_override_math_and_caps(tb, ctx):
    key, wk, w = _changed_row(ctx)
    base = w["current_total"] - w["existing_t7"]
    sim = tb.call("simulate_override", {"key": key, "week": wk, "t7_value": 2.0})
    assert sim["new_total"] == pytest.approx(base + 2.0, abs=0.011)
    assert sim["total_without_t7"] == pytest.approx(base, abs=0.011)
    assert sim["below_zero"] is False
    huge = tb.call("simulate_override", {"key": key, "week": wk, "t7_value": 10000})
    assert huge["within_cap"] is False
    neg = tb.call("simulate_override", {"key": key, "week": wk, "t7_value": -(base + 5)})
    assert neg["below_zero"] is True
    assert "error" in tb.call("simulate_override", {"key": key, "week": "1999-01-03", "t7_value": 1})


def test_record_note_is_the_only_write_and_changes_no_numbers(tb, ctx):
    before = ctx.weeks.copy(deep=True)
    key, wk, _ = _changed_row(ctx)
    assert tb.call("record_note", {"key": key, "severity": "warn", "text": "check this", "week": wk})["ok"]
    assert "error" in tb.call("record_note", {"key": key, "severity": "bogus", "text": "x"})
    assert "error" in tb.call("record_note", {"key": "nope", "severity": "info", "text": "x"})
    assert len(ctx.notes) == 1 and ctx.notes[0]["week"] == wk
    assert ctx.weeks.equals(before)


def test_there_is_no_tool_that_can_change_overrides():
    from override_agent.agent.tools import TOOL_SPECS
    banned = ("approve", "upload", "apply", "set_", "write", "publish", "delete")
    assert not [n for n in TOOL_SPECS if any(b in n for b in banned)]


def test_rule_checks_tool(tb):
    r = tb.call("get_rule_checks", {})
    assert r["total_findings"] == sum(r["counts_by_code"].values())
    assert len(r["findings"]) <= 30


def test_search_knowledge(tmp_path, demo):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "desserts.md").write_text("# Desserts\n\nCheesecake peaks two weeks before Christmas week.\n\nOther text.")
    ctx = RunContext.from_run_dir(demo[2].out_dir, kb)
    out = ToolBox(ctx).call("search_knowledge", {"query": "cheesecake christmas"})
    assert out["results"] and "two weeks before" in out["results"][0]["text"]


# ================================================================== grounding
def test_numbers_in_skips_dates_keys_and_list_markers():
    t = "1. Item D3230|1000054 on 12/06 and 2026-11-15 is +10.63 cases (35%), up 1,234 overall."
    vals = [v for _, v, _ in numbers_in(t)]
    assert vals == [10.63, 35.0, 1234.0]


def test_grounding_accepts_traced_numbers_and_flags_invented_ones():
    outs = [json.dumps({"net": 235.61, "share": 0.053, "ratio": 0.7, "n": 103})]
    ok = check_grounding("Net +235.61 cases, 5.3% of weeks, 103 items, ratio 0.7, a 30% cut.", outs)
    assert ok.ok, ok.ungrounded
    bad = check_grounding("Net +300 cases and 17% overall.", outs)
    assert bad.ungrounded == ["+300", "17%"]


# ================================================================== loop
def test_loop_runs_tools_and_returns_final_text(tb):
    client = ScriptedClient([reply(tool_use("get_run_overview", id="t1")), reply(text("Done."))])
    run = run_agent(client, "t", "sys", "go", tb, ["get_run_overview"], CFG)
    assert run.stopped == "end_turn" and run.final_text == "Done." and run.tool_calls == 1
    results = [m for m in run.messages if m["role"] == "user" and m["content"][0]["type"] == "tool_result"]
    assert results[0]["content"][0]["tool_use_id"] == "t1"
    assert client.calls[0]["tools"] == ["get_run_overview"]            # only allowed tools are offered


def test_loop_refuses_tools_not_allowed(tb):
    client = ScriptedClient([reply(tool_use("record_note", {"key": "x", "severity": "info", "text": "t"}, id="t1")),
                             reply(text("ok"))])
    run = run_agent(client, "t", "sys", "go", tb, ["get_run_overview"], CFG)
    assert tb.calls == []                                               # the toolbox was never called
    res = json.loads(run.messages[2]["content"][0]["content"])
    assert "not available" in res["error"]


def test_loop_stops_at_max_steps(tb):
    forever = [reply(tool_use("get_run_overview")) for _ in range(40)]
    run = run_agent(ScriptedClient(forever), "t", "s", "go", tb, ["get_run_overview"], CFG)
    assert run.stopped == "max_steps" and run.steps == CFG.loop.max_steps


def test_loop_survives_client_errors(tb):
    def boom(*_):
        raise ConnectionError("network down")
    run = run_agent(ScriptedClient([boom]), "t", "s", "go", tb, [], CFG)
    assert run.stopped == "error" and "network down" in run.error


def test_grounding_revision_round_fixes_an_invented_number(tb):
    script = [reply(tool_use("get_run_overview", id="a")),
              reply(text("Net change is +999 cases.")),                  # invented
              reply(tool_use("get_run_overview", id="b")),
              reply(text("Net change is no number I can cite."))]
    run = run_agent(ScriptedClient(script), "t", "s", "go", tb, ["get_run_overview"], CFG)
    assert run.revised and not run.unverified and "999" not in run.final_text
    assert any("Grounding check failed" in m["content"][0].get("text", "")
               for m in run.messages if m["role"] == "user")


def test_unfixed_ungrounded_numbers_are_marked_unverified_after_one_revision(tb):
    script = [reply(text("Net +999 cases.")), reply(text("Still +999 cases."))]
    run = run_agent(ScriptedClient(script), "t", "s", "go", tb, [], CFG)
    assert run.revised and run.unverified and run.grounding.ungrounded == ["+999"]
    assert run.steps == 2                                               # exactly one repair round, no loop


# ================================================================== agents
def test_parse_json_handles_fences_and_chatter():
    assert parse_json('Sure!\n```json\n{"a": {"b": 1}}\n``` bye') == {"a": {"b": 1}}
    assert parse_json("no json here") is None


def _reviewer_script(keys, verdict="revise", extra_findings=()):
    final = {"verdict": verdict, "summary": "Some rows need a look.",
             "findings": [{"severity": "warn", "key": keys[0], "week": None, "issue": "check direction", "evidence": "see item"},
                          *extra_findings],
             "items_to_check_first": [keys[0]]}
    return [reply(tool_use("get_rule_checks")), reply(text("```json\n" + json.dumps(final) + "\n```"))]


def test_reviewer_drops_findings_about_nonexistent_items(tb, ctx):
    keys = list(ctx.items[ctx.items["status"] == "PROPOSED"]["key"])
    ghost = {"severity": "critical", "key": "D3230|9999999", "week": None, "issue": "ghost", "evidence": ""}
    res, run = review_run(ScriptedClient(_reviewer_script(keys, extra_findings=[ghost])), tb, CFG)
    assert res["source"] == "llm" and res["dropped_findings"] == 1
    assert [f["key"] for f in res["findings"]] == [keys[0]]
    assert res["items_to_check_first"] == [keys[0]]


def test_reviewer_cannot_excuse_a_hard_failure(tb, ctx):
    ctx.report["findings"].append({"level": "FAIL", "code": "NEGATIVE_TOTAL", "message": "x", "keys": []})
    keys = list(ctx.items[ctx.items["status"] == "PROPOSED"]["key"])
    res, _ = review_run(ScriptedClient(_reviewer_script(keys, verdict="pass")), tb, CFG)
    assert res["verdict"] == "fail"


def test_reviewer_repairs_malformed_json_once(tb, ctx):
    keys = list(ctx.items[ctx.items["status"] == "PROPOSED"]["key"])
    good = json.dumps({"verdict": "pass", "summary": "Fine.", "findings": [], "items_to_check_first": []})
    res, run = review_run(ScriptedClient([reply(text("I think it is fine")), reply(text(good))]), tb, CFG)
    assert res["source"] == "llm" and res["verdict"] == "pass"


def test_reviewer_falls_back_to_rules_when_the_llm_fails(tb):
    def boom(*_):
        raise TimeoutError("slow")
    res, run = review_run(ScriptedClient([boom]), tb, CFG)
    assert res["source"] == "offline" and "llm_error" in res and res["verdict"] in ("pass", "revise", "fail")
    res2, run2 = review_run(None, tb, CFG)
    assert res2["source"] == "offline" and run2 is None


def test_dq_agent_cannot_excuse_an_error():
    issues = IssueLog()
    issues.add("ERROR", "item_file", "required column missing for 'lead_time_days'")
    out = json.dumps({"verdict": "proceed", "reasons": [], "planner_message": "All good"})
    res, _ = dq_triage(ScriptedClient([reply(text(out))]), issues, {}, False, CFG)
    assert res["verdict"] == "stop" and res.get("overridden_by_rules")


def test_dq_agent_can_escalate_a_warning_to_stop():
    issues = IssueLog()
    issues.add("WARN", "join", "most items missing from the Blue Yonder export")
    out = json.dumps({"verdict": "stop", "reasons": ["most items unmatched"], "planner_message": "Re-export."})
    res, _ = dq_triage(ScriptedClient([reply(text(out))]), issues, {}, False, CFG)
    assert res["verdict"] == "stop" and res["source"] == "llm"


def test_explainer_batches_by_ten_and_fills_gaps_from_fallback(tb, ctx):
    def explainer(system, messages, tools):
        keys = messages[0]["content"][0]["text"].split("\n")[1:]
        notes = [{"key": k, "note": "Raised for the holiday week."} for k in keys[:-1]]   # omit the last one
        return reply(text(json.dumps({"notes": notes})))
    notes, runs = explain_top(ScriptedClient([explainer] * 3), tb, CFG, top_n=25)
    assert len(runs) == 3 and len(notes) == 25
    llm_notes = [n for n in notes.values() if n == "Raised for the holiday week."]
    assert len(llm_notes) == 22                                         # 3 gaps came from the offline fallback
    assert all(len(n) <= 300 for n in notes.values())


# ================================================================== orchestrator (scripted LLM end to end)
def _find_tool_result(messages, name_hint=None):
    for m in reversed(messages):
        if m["role"] == "user" and m["content"] and m["content"][0].get("type") == "tool_result":
            return json.loads(m["content"][0]["content"])
    return None


def test_full_agent_cycle_with_scripted_llm(tmp_path):
    paths = make_demo_files(tmp_path / "in", n_items=120, seed=9, random_forecast=False)

    dq = reply(text(json.dumps({"verdict": "proceed_with_caution", "reasons": ["warnings only"], "planner_message": "Read the warnings."})))

    def review_final(system, messages, tools):
        listing = _find_tool_result(messages)
        key = listing["items"][0]["key"]
        return reply(text(json.dumps({"verdict": "revise", "summary": "Check the first item.",
                                      "findings": [{"severity": "warn", "key": key, "week": None, "issue": "large move", "evidence": "see list"}],
                                      "items_to_check_first": [key]})))

    def explain(system, messages, tools):
        keys = messages[0]["content"][0]["text"].split("\n")[1:]
        return reply(text(json.dumps({"notes": [{"key": k, "note": f"Note for {k.split('|')[1]}."} for k in keys]})))

    def brief_final(system, messages, tools):
        ov = _find_tool_result(messages)
        return reply(text(f"**This week at a glance**\n- {ov['counts']['PROPOSED']} items proposed."))

    script = [dq,
              reply(tool_use("list_proposals", {"limit": 3})), review_final,
              explain, explain, explain,
              reply(tool_use("get_run_overview")), brief_final]
    client = ScriptedClient(script)
    cyc = run_agent_cycle(paths["item"], paths["by"], tmp_path / "out", client=client,
                          ledger_path=tmp_path / "led.csv", snapshot_dir=tmp_path / "snap")

    assert not cyc.stopped and cyc.review["source"] == "llm" and cyc.review["verdict"] == "revise"
    agent_dir = cyc.agent_dir
    assert (agent_dir / "briefing.md").read_text().startswith("**This week at a glance**")
    assert "UNVERIFIED" not in cyc.briefing_md                           # its count came from a tool result
    rev = json.loads((agent_dir / "agent_review.json").read_text())
    assert rev["review"]["verdict"] == "revise" and rev["token_usage"]["calls"] == 6
    assert len(list((agent_dir / "transcripts").glob("*.json"))) == 6

    # the workbook is annotated but still fully usable
    wb = load_workbook(cyc.run.workbook)
    assert "Agent review" in wb.sheetnames
    ws = wb["Proposals"]
    headers = [c.value for c in ws[1]]
    assert headers[-2:] == ["Explanation", "Agent flag"]
    assert ws["H2"].value == "=E2-F2+G2"                                 # formulas untouched
    assert any(ws.cell(row=r, column=len(headers) - 1).value for r in range(2, 30))
    assert any(ws.cell(row=r, column=len(headers)).value for r in range(2, ws.max_row + 1))
    ws.cell(row=2, column=14, value="Approve")
    wb.save(cyc.run.workbook)
    assert len(read_decisions(cyc.run.workbook)) == 1                    # approval flow still works


def test_agent_cycle_stops_cleanly_on_bad_input(tmp_path):
    paths = make_demo_files(tmp_path / "in", n_items=20, seed=2, random_forecast=False)
    import pandas as pd
    bad = pd.read_excel(paths["item"]).drop(columns=["leadtimedays"])
    bad.to_excel(paths["item"], index=False)
    cyc = run_agent_cycle(paths["item"], paths["by"], tmp_path / "out", offline=True, client=None)
    assert cyc.stopped and cyc.dq["verdict"] == "stop"
    assert "STOPPED" in cyc.briefing_md and cyc.run.workbook is None


def test_offline_cycle_needs_no_llm(tmp_path):
    paths = make_demo_files(tmp_path / "in", n_items=60, seed=3, random_forecast=False)
    cyc = run_agent_cycle(paths["item"], paths["by"], tmp_path / "out", offline=True,
                          snapshot_dir=tmp_path / "snap")
    assert cyc.review["source"] == "offline" and cyc.token_usage["calls"] == 0
    assert cyc.run.workbook.exists() and cyc.briefing_md


# ================================================================== chat
def test_chat_keeps_history_and_answers_from_tools(ctx):
    key = ctx.items[ctx.items["status"] == "PROPOSED"].iloc[0]["key"]
    script = [reply(tool_use("get_item", {"key": key})), reply(text("It was proposed with no figures to quote.")),
              reply(text("Same item, follow-up answered."))]
    chat = ChatSession(ScriptedClient(script), ctx, CFG)
    assert "proposed" in chat.ask("why was it proposed?")
    n_before = len(chat.messages)
    assert chat.ask("and the second question?") == "Same item, follow-up answered."
    assert len(chat.messages) == n_before + 2
    assert chat.messages[0]["role"] == "user"


def test_history_trim_keeps_tool_pairs_intact():
    msgs = []
    for i in range(30):
        msgs += [{"role": "user", "content": [{"type": "text", "text": f"q{i}"}]},
                 {"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "x", "input": {}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "{}"}]},
                 {"role": "assistant", "content": [{"type": "text", "text": "a"}]}]
    out = _trim(msgs)
    assert len(out) <= 40 and out[0]["content"][0]["type"] == "text"
    ids_use = {b["id"] for m in out if m["role"] == "assistant" for b in m["content"] if b["type"] == "tool_use"}
    ids_res = {b["tool_use_id"] for m in out if m["role"] == "user" for b in m["content"] if b["type"] == "tool_result"}
    assert ids_use == ids_res


# ================================================================== real Anthropic SDK against a local fake server
class _Fake(BaseHTTPRequestHandler):
    requests: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.requests.append({"path": self.path, "body": body})
        n = len(_Fake.requests)
        content = ([{"type": "tool_use", "id": "toolu_01", "name": "get_run_overview", "input": {}}] if n == 1
                   else [{"type": "text", "text": "All set."}])
        payload = {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": body["model"],
                   "content": content, "stop_reason": "tool_use" if n == 1 else "end_turn", "stop_sequence": None,
                   "usage": {"input_tokens": 11, "output_tokens": 7}}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_anthropic_client_against_local_fake_server(tb, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    _Fake.requests = []
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = AnthropicClient("claude-sonnet-5-5", 512, api_key="test-key", base_url=f"http://127.0.0.1:{srv.server_port}")
        run = run_agent(client, "sdk", "system prompt", "hello", tb, ["get_run_overview"], CFG)
    finally:
        srv.shutdown()
    assert run.stopped == "end_turn" and run.final_text == "All set." and run.tool_calls == 1
    assert run.input_tokens == 22 and run.output_tokens == 14
    first, second = _Fake.requests
    assert first["path"].endswith("/v1/messages")
    assert first["body"]["model"] == "claude-sonnet-5-5" and first["body"]["system"] == "system prompt"
    assert first["body"]["tools"][0]["name"] == "get_run_overview" and "input_schema" in first["body"]["tools"][0]
    last = second["body"]["messages"][-1]
    assert last["role"] == "user" and last["content"][0]["type"] == "tool_result" and last["content"][0]["tool_use_id"] == "toolu_01"

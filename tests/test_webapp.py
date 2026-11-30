"""Drives the real Streamlit script headlessly: uploads, Run agent, decisions, files."""
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from override_agent import app_core as core
from override_agent import ledger as L
from override_agent.synthetic import make_demo_files

from fixtures import real_raw_item_rows

APP = str(Path(core.__file__).parent / "webapp" / "streamlit_app.py")
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
P_REVIEW, P_ITEM, P_OVER = "3 · Review & decide", "4 · Item detail", "2 · Overview"


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("webfiles")
    return make_demo_files(d / "in", n_items=40, seed=5, random_forecast=False)


def new_app(tmp_path, monkeypatch, user: str = "tester") -> tuple[AppTest, Path]:
    """The app, signed in as `user`. Returns the user's private workspace folder."""
    import time
    from override_agent.auth import UserStore
    root = tmp_path / "ws"
    monkeypatch.setenv("OVERRIDE_AGENT_WORKSPACE", str(root))
    store = UserStore(root)
    if not store.exists(user):
        store.create(user, "Passw0rd123")
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["auth_user"], at.session_state["auth_at"] = user, time.time()
    return at.run(), store.workspace(user)


def upload(at, files):
    at.file_uploader(key="up_item").set_value((files["item"].name, files["item"].read_bytes(), XLSX))
    at.file_uploader(key="up_export").set_value((files["by"].name, files["by"].read_bytes(), XLSX))
    return at.run()


def run_agent(at, files):
    upload(at, files)
    at.button(key="run_agent").click()
    return at.run()


@pytest.fixture()
def done(tmp_path, monkeypatch, files):
    at, ws = new_app(tmp_path, monkeypatch)
    at = run_agent(at, files)
    return at, ws


def metrics(at):
    return {m.label: m.value for m in at.metric}


def num(v) -> int:
    return int(str(v).replace(",", ""))


def long_layout(at):
    at.radio(key="rv_layout").set_value("One row per item-week")
    return at.run()


def goto(at, page):
    at.radio(key="page").set_value(page)
    return at.run()


def editor_key(at):
    return at.get("data_editor")[0].key


# ====================================================================== page 1
def test_first_page_asks_for_the_two_files_and_the_run_button_waits(tmp_path, monkeypatch):
    at, _ = new_app(tmp_path, monkeypatch)
    assert not at.exception
    assert [u.key for u in at.file_uploader] == ["up_item", "up_export"]
    assert at.button(key="run_agent").disabled


def test_uploading_both_files_shows_what_was_found_and_enables_run(tmp_path, monkeypatch, files):
    at, _ = new_app(tmp_path, monkeypatch)
    upload(at, files)
    assert not at.exception and not at.button(key="run_agent").disabled
    text = " ".join(s.value for s in at.success)
    assert "40 items read" in text and "used as is" in text and "weeks" in text


def test_a_master_file_missing_columns_is_explained_and_blocks_the_run(tmp_path, monkeypatch, files):
    at, _ = new_app(tmp_path, monkeypatch)
    bad = tmp_path / "bad.csv"
    real_raw_item_rows().drop(columns=["Lead Tm Dys"]).to_csv(bad, index=False)
    at.file_uploader(key="up_item").set_value(("bad.csv", bad.read_bytes(), "text/csv"))
    at.file_uploader(key="up_export").set_value((files["by"].name, files["by"].read_bytes(), XLSX)).run()
    assert any("missing columns" in e.value for e in at.error)
    assert at.button(key="run_agent").disabled


def test_run_agent_creates_the_week_and_opens_the_overview(done):
    at, ws = done
    assert not at.exception
    assert at.radio(key="page").value == P_OVER
    m = metrics(at)
    assert int(m["Items with a proposal"]) > 5 and int(m["Rows to review"]) > 10
    run = core.list_runs(core.open_workspace(ws))[0][1]
    assert run.name == "2026-11-15" and (run / "final").exists()
    assert any("Briefing" in s.value for s in at.subheader) and "Checks" in [s.value for s in at.subheader]


# ====================================================================== review & decide
def test_bulk_approve_updates_counts_and_writes_the_final_files_straight_away(done):
    at, ws = done
    goto(at, P_REVIEW)
    assert not at.exception and metrics(at)["Approved"] == "0"
    rows = num(metrics(at)["Item-weeks"])
    at.button(key="bulk_all").click().run()
    m = metrics(at)
    assert not at.exception and num(m["Approved"]) == rows and m["Undecided"] == "0"
    run = core.list_runs(core.open_workspace(ws))[0][1]
    assert len(json.loads((run / "decisions.json").read_text())) == rows
    up = pd.read_csv(next((run / "final").glob("type7_upload_*.csv")))
    assert len(up) > 0
    ledger = L.read(core.open_workspace(ws).ledger)
    assert sum(r["status"] == "approved" for r in ledger) == rows


def test_clearing_decisions_takes_them_out_of_the_final_file_and_withdraws_them(done):
    at, ws = done
    goto(at, P_REVIEW)
    at.button(key="bulk_high").click().run()
    assert int(metrics(at)["Approved"]) >= 0
    at.button(key="bulk_all").click().run()
    at.button(key="bulk_clear").click().run()
    m = metrics(at)
    assert m["Approved"] == "0" and m["Undecided"] == m["Item-weeks"]
    wsp = core.open_workspace(ws)
    run = core.list_runs(wsp)[0][1]
    up = pd.read_csv(next((run / "final").glob("type7_upload_*.csv")))
    assert len(up) == 0
    assert core.summarize_decisions(core.decisions_frame(core.load_run(run).proposals, core.load_run(run).store))["to_load"] == 0
    assert L.load_agent_weeks(wsp.ledger) == set()
    assert any(r["status"] == "withdrawn" for r in L.read(wsp.ledger))


def test_editing_the_table_saves_decisions_and_updates_the_final_files(done):
    at, ws = done
    goto(at, P_REVIEW)
    long_layout(at)
    key = editor_key(at)
    at.session_state[key] = {"edited_rows": {0: {"decision": "Approve"}, 1: {"decision": "Approve", "type7": 2.5},
                                             2: {"decision": "Reject"}, 3: {"type7": 4.0}},
                             "added_rows": [], "deleted_rows": []}
    at.run()
    assert not at.exception
    m = metrics(at)
    assert (m["Approved"], m["Edited"], m["Rejected"]) == ("1", "2", "1")             # typing a number = approve at that number
    wsp = core.open_workspace(ws)
    run = core.list_runs(wsp)[0][1]
    store = json.loads((run / "decisions.json").read_text())
    assert sorted(v["decision"] for v in store.values()) == ["approve", "edit", "edit", "reject"]
    assert sorted(v["value"] for v in store.values() if v["decision"] == "edit") == [2.5, 4.0]
    final = pd.read_excel(next((run / "final").glob("type7_final_*.xlsx")), sheet_name="Decisions")
    assert len(final) == 4 and set(final["Decision"]) == {"Approve", "Edit", "Reject"}
    assert len(pd.read_excel(next((run / "final").glob("type7_final_*.xlsx")), sheet_name="Upload")) >= 1
    dec = wsp.db().query("SELECT decision, final_t7 FROM decisions")                 # the SQL track record has them too
    assert sorted(dec["decision"]) == ["approved", "edited", "edited", "rejected"]
    at.button(key="bulk_clear").click().run()
    assert metrics(at)["Approved"] == "0" and not at.exception


def test_the_week_grid_gives_every_week_its_own_type_7_and_dropdown(done):
    at, ws = done
    goto(at, P_REVIEW)
    assert at.radio(key="rv_layout").value.startswith("By item")
    v = core.load_run(core.list_runs(core.open_workspace(ws))[0][1])
    keys = list(dict.fromkeys(core.decisions_frame(v.proposals, v.store)["key"]))
    grid, offs = core.week_grid(v, keys[:500])
    assert {"wk1_t7", "wk1_dec", f"wk{offs[-1]}_t7", f"wk{offs[-1]}_dec"} <= set(grid.columns)
    row0 = grid.iloc[0]
    ag = lambda k: row0.get(f"wk{k}_agent")
    k_agent = next(k for k in offs if ag(k) == ag(k) and ag(k) is not None and bool(ag(k)))
    k_other = next((k for k in offs if ag(k) == ag(k) and ag(k) is not None and not bool(ag(k))), None)
    edits = {f"wk{k_agent}_dec": "Reject"}
    if k_other is not None:
        edits[f"wk{k_other}_t7"] = float(row0[f"wk{k_other}_exist"]) + 3.0                # a week the agent left alone
    at.session_state[editor_key(at)] = {"edited_rows": {0: edits}, "added_rows": [], "deleted_rows": []}
    at.run()
    assert not at.exception
    store = json.loads((v.run_dir / "decisions.json").read_text())
    assert store[core.row_id(row0["key"], row0[f"wk{k_agent}_date"])]["decision"] == "reject"
    if k_other is not None:
        rid2 = core.row_id(row0["key"], row0[f"wk{k_other}_date"])
        assert store[rid2] == {"decision": "edit", "value": round(float(row0[f"wk{k_other}_exist"]) + 3.0, 2)}
        assert rid2 in set(core.load_run(v.run_dir).proposals["row_id"])                  # now a MANUAL row to load


def test_filters_narrow_the_table(done):
    at, _ = done
    goto(at, P_REVIEW)
    long_layout(at)
    total = num(metrics(at)["Item-weeks"])
    import re

    def tab_total():
        return sum(int(re.search(r"\(([\d,]+)\)", t.label).group(1).replace(",", "")) for t in at.tabs
                   if re.search(r"(To review|Approved|Rejected) \(", t.label))
    assert tab_total() == total                                     # every row sits in exactly one status tab
    at.multiselect(key="f_conf").set_value(["HIGH"]).run()
    assert tab_total() <= total
    at.multiselect(key="f_conf").set_value(["LOW"]).run()
    assert not at.exception


# ====================================================================== the other pages
@pytest.mark.parametrize("page", ["2 · Overview", "4 · Item detail", "5 · Error & volume mix", "6 · Risks & data checks",
                                  "7 · Track record", "8 · Ask the agent", "9 · Downloads"])
def test_every_page_renders(done, page):
    at, _ = done
    goto(at, page)
    assert not at.exception, [e.value for e in at.exception]


def test_chat_page_explains_the_api_key_when_there_is_none(done):
    at, _ = done
    goto(at, "8 · Ask the agent")
    assert any("AI model" in i.value for i in at.info)


def test_track_record_page_says_it_needs_a_second_week(done):
    at, _ = done
    goto(at, "7 · Track record")
    assert any("second weekly run" in i.value for i in at.info)


def test_error_and_volume_page_draws_three_pies_and_filters(done):
    at, _ = done
    goto(at, "5 · Error & volume mix")
    assert not at.exception and len(at.get("arrow_vega_lite_chart") or at.get("vega_lite_chart")) == 3
    at.multiselect(key="an_dir").set_value(["Consistently over"]).run()
    assert not at.exception
    at.radio(key="an_vol_by").set_value("Item").run()
    at.radio(key="an_err_by").set_value("Item").run()
    assert not at.exception


def test_item_detail_shows_risk_numbers_a_chart_and_a_what_if(done):
    at, ws = done
    goto(at, P_ITEM)
    assert not at.exception and len(at.get("vega_lite_chart")) == 1
    assert {"On hand", "Days of cover", "Spoilage risk", "Stock-out risk"} <= {m.label for m in at.metric}
    assert "New forecast" in metrics(at) and metrics(at)["Within guardrail cap"] in ("yes", "NO")
    wk = at.selectbox(key="whatif_week")
    val = [n for n in at.number_input if n.key and n.key.startswith("whatif_val_")][0]
    val.set_value(500.0).run()
    assert metrics(at)["Within guardrail cap"] == "NO"                               # a silly number is caught by the guardrail
    at.button(key="item_approve").click().run()
    run = core.list_runs(core.open_workspace(ws))[0][1]
    assert len(json.loads((run / "decisions.json").read_text())) >= 1


def test_overview_buttons_jump_to_the_right_pages(done):
    at, _ = done
    assert at.radio(key="page").value == P_OVER
    at.button(key="go_review").click().run()
    assert at.radio(key="page").value == P_REVIEW and not at.exception


def test_running_a_second_time_keeps_the_decisions_and_says_so(done, files):
    at, ws = done
    goto(at, P_REVIEW)
    at.button(key="bulk_high").click().run()
    n_before = len(json.loads((core.list_runs(core.open_workspace(ws))[0][1] / "decisions.json").read_text()))
    goto(at, "1 · Upload & run")
    at = run_agent(at, files)
    assert not at.exception
    assert any("kept" in i.value and "earlier decisions" in i.value for i in at.info) or n_before == 0
    assert len(core.list_runs(core.open_workspace(ws))) == 1


# ====================================================================== next / back buttons, downloads, AI model settings
import os
import threading
from http.server import HTTPServer

PAGES = ["1 · Upload & run", "2 · Overview", "3 · Review & decide", "4 · Item detail", "5 · Error & volume mix",
         "6 · Risks & data checks", "7 · Track record", "8 · Ask the agent", "9 · Downloads"]
PROVIDER_ENV = ["OVERRIDE_AGENT_PROVIDER", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT",
                "AZURE_OPENAI_API_VERSION", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"]


@pytest.fixture(autouse=True)
def restore_environment():
    """The app writes credentials into os.environ for the session; do not let that leak between tests."""
    before = dict(os.environ)
    yield
    for k in list(os.environ):
        if k not in before:
            del os.environ[k]
    os.environ.update(before)


@pytest.fixture()
def fake_server(monkeypatch):
    from test_providers import Fake
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    Fake.seen, Fake.status = [], 200
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", Fake
    srv.shutdown()


def test_first_page_labels_the_upload_as_item_level_data(tmp_path, monkeypatch):
    at, _ = new_app(tmp_path, monkeypatch)
    assert "Item level data" in [s.value for s in at.subheader]
    assert not any("Master" in s.value for s in at.subheader)


def test_next_and_back_buttons_walk_through_every_step(tmp_path, monkeypatch, files):
    at, ws = new_app(tmp_path, monkeypatch)
    assert at.button(key="next_0").disabled and at.button(key="next_0").label.startswith("Next: Overview")
    at = run_agent(at, files)
    assert at.radio(key="page").value == PAGES[1]
    assert not [b for b in at.button if b.key == "back_0"]                       # nothing before the first step
    for i in range(1, 8):
        assert at.button(key=f"next_{i}").label == f"Next: {PAGES[i + 1][4:]} →"
        at.button(key=f"next_{i}").click().run()
        assert at.radio(key="page").value == PAGES[i + 1] and not at.exception, PAGES[i + 1]
    assert [b for b in at.button if b.key == "next_8"] == []                      # the last step has no Next...
    at.button(key="back_8").click().run()
    assert at.radio(key="page").value == PAGES[7]
    at.button(key="next_7").click().run()
    at.button(key="restart").click().run()                                        # ...it offers a fresh start instead
    assert at.radio(key="page").value == PAGES[0] and not at.button(key="next_0").disabled


def test_review_step_says_how_many_rows_are_still_undecided_before_you_move_on(done):
    at, _ = done
    goto(at, P_REVIEW)
    assert any("still undecided" in c.value for c in at.caption)
    at.button(key="bulk_all").click().run()
    assert not any("still undecided" in c.value for c in at.caption)
    at.button(key="next_2").click().run()
    assert at.radio(key="page").value == PAGES[3]


def test_downloads_page_offers_the_full_export_planner_excel_and_decision_log(done):
    at, ws = done
    goto(at, P_REVIEW)
    at.button(key="bulk_high").click().run()
    goto(at, "9 · Downloads")
    assert not at.exception
    assert len(at.get("download_button")) >= 3
    run = core.list_runs(core.open_workspace(ws))[0][1]
    full = next((run / "final").glob("*_with_type7.xlsx"))
    assert full.name.endswith("_with_type7.xlsx") and (run / "source" / "source.json").exists()
    text = " ".join(m.value for m in at.markdown)
    assert "Updated forecast export" in text and "Decision log" in text and "Total History and Forecast row moved" in text


def test_keys_come_from_config_not_from_the_sidebar(tmp_path, monkeypatch, fake_server):
    url, Fake = fake_server
    from override_agent.agent import llm
    llm.load_secrets(refresh=True)
    at, _ = new_app(tmp_path, monkeypatch)
    assert at.toggle(key="use_llm").disabled and not [t for t in at.text_input if (t.key or "").startswith("cred_")]
    assert any("Not configured" in c.value for c in at.caption)
    secrets = tmp_path / "secrets.yaml"
    secrets.write_text(f"OVERRIDE_AGENT_PROVIDER: azure_openai\nAZURE_OPENAI_API_KEY: my-secret\n"
                       f"AZURE_OPENAI_ENDPOINT: {url}\nAZURE_OPENAI_DEPLOYMENT: copilot-model\n")
    monkeypatch.setenv("OVERRIDE_AGENT_SECRETS", str(secrets))
    llm.load_secrets(refresh=True)
    try:
        at, _ = new_app(tmp_path, monkeypatch)
        assert not at.toggle(key="use_llm").disabled and any(c.value.endswith("Configured]") or "green[Configured" in c.value or "Configured" in c.value for c in at.caption)
        at.button(key="test_conn").click().run()
        assert any("Connected to Azure OpenAI" in s.value for s in at.success)
        first = Fake.seen[0]
        assert first["headers"]["api-key"] == "my-secret" and first["path"].startswith("/openai/deployments/copilot-model/chat/completions")
    finally:
        monkeypatch.delenv("OVERRIDE_AGENT_SECRETS")
        llm.load_secrets(refresh=True)


def test_a_wrong_key_is_reported_in_plain_words(tmp_path, monkeypatch, fake_server):
    url, Fake = fake_server
    Fake.status = 401
    monkeypatch.setenv("OVERRIDE_AGENT_PROVIDER", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "wrong")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", url)
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "d")
    at, _ = new_app(tmp_path, monkeypatch)
    at.button(key="test_conn").click().run()
    assert any("HTTP 401" in e.value and "invalid subscription key" in e.value for e in at.error)


def test_running_with_the_microsoft_provider_uses_it_and_the_cycle_still_completes(tmp_path, monkeypatch, files, fake_server):
    url, Fake = fake_server
    monkeypatch.setenv("OVERRIDE_AGENT_PROVIDER", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", url)
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "dep")
    at, ws = new_app(tmp_path, monkeypatch)
    assert not at.toggle(key="use_llm").disabled
    at.toggle(key="use_llm").set_value(True).run()
    at = run_agent(at, files)
    assert not at.exception and at.radio(key="page").value == P_OVER
    assert len(Fake.seen) > 3 and all(r["headers"]["api-key"] == "k" for r in Fake.seen)      # the agents really called it
    run = core.list_runs(core.open_workspace(ws))[0][1]
    rev = json.loads((run / "agent" / "agent_review.json").read_text())
    assert rev["token_usage"]["calls"] >= 3
    # the fake model answers in plain text, not the JSON the agents ask for: they fall back to rule-based output
    assert rev["data_quality"]["source"] == "offline" and rev["review"]["source"] == "offline"
    assert len(core.load_run(run).proposals) > 0                                               # the planner still gets everything

"""Agent Demanding Planner: local web app (Type 7 overrides for Blue Yonder).

    streamlit run src/override_agent/webapp/streamlit_app.py        (or:  override-agent app)

Weekly: upload the item level data and the Blue Yonder export -> Run agent -> read the results -> approve / edit /
reject on screen -> download the Excel files. Every click is saved and the final files update by themselves.
Everything stays on this computer, in the workspace folder.
"""
from __future__ import annotations

import hashlib
import os
import time
import sys
from datetime import date
from pathlib import Path

try:
    import override_agent  # noqa: F401
except ImportError:                                           # running straight from a source checkout
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from override_agent import app_core as core
from override_agent.agent.chat import ChatSession
from override_agent.agent.context import RunContext
from override_agent import APP_NAME
from override_agent import auth
from override_agent import insights
from override_agent.agent.llm import make_client, missing_settings, model_label
from override_agent.agent.tools import ToolBox
from override_agent.config import load_agent_config

P_UPLOAD, P_OVER, P_REVIEW, P_ITEM, P_ANALYTICS, P_RISK, P_TRACK, P_CHAT, P_FILES = (
    "1 · Upload & run", "2 · Overview", "3 · Review & decide", "4 · Item detail", "5 · Error & volume mix",
    "6 · Risks & data checks", "7 · Track record", "8 · Ask the agent", "9 · Downloads")
PAGES = [P_UPLOAD, P_OVER, P_REVIEW, P_ITEM, P_ANALYTICS, P_RISK, P_TRACK, P_CHAT, P_FILES]
DECISION_OPTIONS = ["Approve", "Reject", "Edit"]

st.set_page_config(page_title=APP_NAME, page_icon="📦", layout="wide", initial_sidebar_state="collapsed")

CSS = """
<style>
/* no left sidebar at all */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
[data-testid="stSidebarNav"] {display: none !important;}
.block-container {padding-top: 3.2rem; max-width: 1700px;}
/* centred header */
.adp-title {text-align: center; font-size: 2.1rem !important; font-weight: 700; margin: 0 0 .2rem 0; line-height: 1.2;}
.adp-sub {text-align: center; color: #5f6368; font-size: .92rem; margin: .1rem 0 .4rem 0;}
.adp-dot {display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 6px; vertical-align: middle;}
/* the right-hand section bar stays in view while the page scrolls */
div[data-testid="stColumn"]:has(.adp-nav-anchor) {position: sticky; top: 3.2rem; align-self: flex-start;
  border-left: 1px solid #e3e3e3; padding-left: .9rem;}
div[data-testid="stColumn"]:has(.adp-nav-anchor) label p {font-size: .95rem;}
/* status chips */
.adp-chip {display: inline-block; padding: 1px 9px; border-radius: 10px; font-size: .80rem; font-weight: 600;}
.adp-row {padding: 6px 10px; border-radius: 6px; margin-bottom: 4px; border-left: 5px solid;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ====================================================================== small helpers
def fmt_week(d) -> str:
    return pd.Timestamp(d).strftime("%a %b %d")


def md_escape(s: str) -> str:
    return str(s).replace("$", "\\$")


@st.cache_data(show_spinner=False)
def inspect_master(data: bytes, name: str, workspace: str) -> dict:
    tmp = Path(workspace) / "inputs" / "_pending"
    tmp.mkdir(parents=True, exist_ok=True)
    path = core.save_upload(core.open_workspace(workspace), name, data, tmp)
    try:
        res = core.load_master(path)
    except Exception as e:                                    # unreadable file
        return {"kind": "invalid", "notes": [f"Could not read this file: {e}"], "rows": 0, "warnings": []}
    warn = [str(i) for i in res.issues.issues if i.level == "WARN"]
    return {"kind": res.kind, "notes": res.notes, "rows": 0 if res.clean is None else len(res.clean), "warnings": warn}


@st.cache_data(show_spinner=False)
def inspect_export(data: bytes, name: str, workspace: str) -> dict:
    tmp = Path(workspace) / "inputs" / "_pending"
    tmp.mkdir(parents=True, exist_ok=True)
    path = core.save_upload(core.open_workspace(workspace), name, data, tmp)
    try:
        info, issues = core.check_export(path)
    except Exception as e:
        return {"ok": False, "errors": [f"Could not read this file: {e}"], "info": {}}
    errs = [str(i).split(": ", 1)[-1] for i in issues.issues if i.level == "ERROR"]
    return {"ok": bool(info) and not errs, "errors": errs, "info": info}


@st.cache_resource(show_spinner=False)
def run_context(run_dir: str, stamp: float) -> RunContext:
    return RunContext.from_run_dir(run_dir)


def stamp_of(view: core.RunView) -> float:
    f = view.run_dir / "run_report.json"
    return f.stat().st_mtime if f.exists() else 0.0


def goto(page: str, **state) -> None:
    st.session_state["_goto"] = page
    st.session_state.update(state)


def current_view(ws: core.Workspace) -> core.RunView | None:
    runs = core.list_runs(ws)
    if not runs:
        return None
    chosen = st.session_state.get("run_dir")
    paths = [str(p) for _, p in runs]
    if chosen not in paths:
        chosen = paths[0]
        st.session_state["run_dir"] = chosen
    return core.load_run(chosen)


def save_changes(ws: core.Workspace, view: core.RunView) -> None:
    core.save_and_sync(ws, view)
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0)


def verdict_badge(v: str) -> str:
    return {"pass": ":green[PASS]", "proceed": ":green[PROCEED]", "revise": ":orange[LOOK AT FLAGGED ROWS]",
            "proceed_with_caution": ":orange[PROCEED WITH CAUTION]", "fail": ":red[FAIL]", "stop": ":red[STOP]"}.get(v, v or "n/a")


# ====================================================================== sign in
def workspace_root() -> Path:
    return Path(os.environ.get("OVERRIDE_AGENT_WORKSPACE") or "app_workspace")


def login_gate() -> str | None:
    """Returns the signed-in username, or draws the sign-in screen and returns None."""
    store = auth.UserStore(workspace_root())
    user, at = st.session_state.get("auth_user"), st.session_state.get("auth_at", 0)
    if user and store.exists(user) and time.time() - at < auth.SESSION_IDLE_SECONDS:
        st.session_state["auth_at"] = time.time()
        return user
    if user:                                                    # expired or deleted: sign out cleanly
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.info("Your session ended. Please sign in again.")
    st.markdown(f"<div class='adp-title'>📦 {APP_NAME}</div><p class='adp-sub'>Sign in to your own workspace. "
                "Each user's uploads, weeks and track record are kept separate.</p>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        tabs = st.tabs(["Sign in", "Create account"] if auth.signup_allowed() else ["Sign in"])
        with tabs[0]:
            with st.form("login_form"):
                u = st.text_input("Username", key="login_user")
                pw = st.text_input("Password", type="password", key="login_pw")
                if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                    ok, msg = store.verify(u, pw)
                    if ok:
                        st.session_state["auth_user"], st.session_state["auth_at"] = auth.normalise(u), time.time()
                        st.rerun()
                    st.error(msg)
        if len(tabs) > 1:
            with tabs[1]:
                with st.form("signup_form"):
                    u = st.text_input("Username (lowercase, 3-32 characters)", key="su_user")
                    name = st.text_input("Your name (optional)", key="su_name")
                    pw = st.text_input("Password (8+ characters, a letter and a number)", type="password", key="su_pw")
                    pw2 = st.text_input("Repeat password", type="password", key="su_pw2")
                    if st.form_submit_button("Create account", type="primary", use_container_width=True):
                        if pw != pw2:
                            st.error("The passwords do not match.")
                        else:
                            ok, msg = store.create(u, pw, name)
                            if ok:
                                st.session_state["auth_user"], st.session_state["auth_at"] = auth.normalise(u), time.time()
                                st.rerun()
                            st.error(msg)
        st.caption("Passwords are stored only as salted hashes. 5 wrong tries lock the account for 15 minutes.")
    return None


def sign_out() -> None:
    for k in list(st.session_state.keys()):
        del st.session_state[k]


# ====================================================================== header (centre top): name, AI dot, week, user
def top_bar(ws: core.Workspace, user: str) -> tuple[bool, date | None]:
    cfg = load_agent_config()
    missing = missing_settings(cfg)
    use_llm = bool(st.session_state.get("use_llm", False)) and not missing
    color, word = ("#1e8e3e", "AI model on") if use_llm else ("#d93025", "AI model off")
    st.markdown(f"<div class='adp-title'>📦 {APP_NAME}</div>"
                f"<p class='adp-sub'><span class='adp-dot' style='background:{color}'></span><b>{word}</b>"
                f" &nbsp;·&nbsp; {md_escape(model_label(cfg))}"
                f" &nbsp;·&nbsp; signed in as <b>{md_escape(auth.UserStore(workspace_root()).display_name(user))}</b></p>",
                unsafe_allow_html=True)
    _, c1, c2, c3, c4, _ = st.columns([1.2, 2.2, 1.6, 0.9, 0.9, 1.2], vertical_alignment="bottom")
    runs = core.list_runs(ws)
    with c1:
        if runs:
            labels = {str(p): f"Week of {d:%b %d, %Y}" for d, p in runs}
            current = st.session_state.get("run_dir")
            idx = list(labels).index(current) if current in labels else 0
            pick = st.selectbox("Week", list(labels), index=idx, format_func=labels.get, key="run_pick")
            if pick != st.session_state.get("run_dir"):
                st.session_state["run_dir"] = pick
        else:
            st.selectbox("Week", ["No weeks yet: upload on page 1"], disabled=True, key="run_pick_empty")
    with c2:
        st.toggle("Use the AI model", value=False, disabled=bool(missing), key="use_llm",
                  help="Explanations, review and chat by the AI model. Without it everything still runs, rule-based.")
        if missing:
            st.caption(":red[Not configured] (" + ", ".join(missing) + ")")
        else:
            st.caption(":green[Configured]")
    with c3:
        with st.popover("AI ⚙"):
            st.caption("The key is set in `config/secrets.yaml`, a `.env` file or environment variables, never here.")
            if not missing and st.button("Test connection", key="test_conn"):
                ok, msg = make_client(cfg).ping()
                (st.success if ok else st.error)(msg)
    with c4:
        st.button("Sign out", key="sign_out", on_click=sign_out)
    st.divider()
    return use_llm, st.session_state.get("run_date_override")


# ====================================================================== page 1: upload and run
def page_upload(ws: core.Workspace, use_llm: bool, run_date: date | None) -> None:
    st.header("1 · Upload this week's two files")
    with st.expander("Settings", expanded=False):
        if st.checkbox("Set the run date by hand", value=False, key="override_date",
                       help="Normally the date comes from the 'datadate' column of the item level data."):
            run_date = st.date_input("Run date", value=date.today(), key="run_date")
        else:
            run_date = None
        st.caption(f"Your private workspace: `{ws.root}`")
    a, b = st.columns(2)
    with a:
        st.subheader("Item level data")
        st.caption("Your item-level file with the forecast-accuracy columns combined into it (Excel or CSV).")
        master = st.file_uploader("Item level data", type=["xlsx", "xls", "csv"], key="up_item", label_visibility="collapsed")
    with b:
        st.subheader("Forecast export")
        st.caption("The Blue Yonder worksheet export, exactly as exported (Excel or CSV).")
        export = st.file_uploader("Forecast export", type=["xlsx", "xls", "csv"], key="up_export", label_visibility="collapsed")

    ok_master = ok_export = False
    if master is not None:
        m = inspect_master(master.getvalue(), master.name, str(ws.root))
        with a:
            if m["kind"] == "invalid":
                st.error("\n".join(m["notes"]))
            else:
                ok_master = True
                st.success(f"{m['rows']:,} items read. " + " ".join(m["notes"]))
                for w in m["warnings"]:
                    st.warning(w)
    if export is not None:
        e = inspect_export(export.getvalue(), export.name, str(ws.root))
        with b:
            if not e["ok"]:
                st.error("\n".join(e["errors"]) or "This file does not look like a Blue Yonder export.")
            else:
                ok_export = True
                i = e["info"]
                st.success(f"{i['items']:,} items, weeks {pd.Timestamp(i['first_week']):%b %d, %Y} to {pd.Timestamp(i['last_week']):%b %d, %Y}.")

    st.divider()
    mode = "Claude agents" if use_llm else "rule-based agent (no API key needed)"
    st.write(f"The agent will adjust **the next 4 weeks of forecast** and run as the **{mode}**.")
    if st.button("▶ Run agent", type="primary", disabled=not (ok_master and ok_export), key="run_agent"):
        folder = ws.inputs / pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
        mpath = core.save_upload(ws, master.name, master.getvalue(), folder)
        epath = core.save_upload(ws, export.name, export.getvalue(), folder)
        try:
            with st.status("Running the agent...", expanded=True) as status:
                res = core.run_weekly(mpath, epath, ws, use_llm=use_llm, run_date=run_date,
                                      progress=lambda msg: st.write(f"✓ {msg}"))
                status.update(label="Done", state="complete", expanded=False)
        except core.InputError as err:
            for msg in err.messages:
                st.error(msg)
            return
        if res.stopped:
            st.error("The agent stopped because of a data problem: " + (res.dq.get("planner_message") or ""))
            for r in res.dq.get("reasons", []):
                st.write(f"- {r}")
            return
        st.session_state["run_dir"] = str(res.run_dir)
        st.session_state["last_notes"] = res.notes
        goto(P_OVER)
        st.rerun()
    if not (ok_master and ok_export):
        st.caption("Upload both files to enable the Run button.")
    for n in st.session_state.get("last_notes", []):
        st.info(n)


# ====================================================================== page 2: overview
def page_overview(ws: core.Workspace, view: core.RunView) -> None:
    st.header(f"2 · Overview: week of {view.cycle:%B %d, %Y}")
    for note in st.session_state.pop("last_notes", []):          # what happened to the files just uploaded
        st.info(note)
    prop = view.proposals
    df = core.decisions_frame(prop, view.store) if len(prop) else prop
    counts = view.report.get("counts", {})
    c = st.columns(5)
    c[0].metric("Items with a proposal", counts.get("PROPOSED", 0))
    c[1].metric("Rows to review", len(prop))
    net = float((prop["proposed_t7"] - prop["existing_t7"]).sum()) if len(prop) else 0.0
    tot = float(prop["current_total"].sum()) if len(prop) else 0.0
    c[2].metric("Net cases proposed", f"{net:+,.0f}", f"{(net / tot if tot else 0):+.1%} of those weeks", delta_color="off")
    c[3].metric("Items skipped", counts.get("SKIPPED", 0))
    c[4].metric("Items unchanged", counts.get("NO_CHANGE", 0))
    wk = sorted(prop["week"].unique()) if len(prop) else []
    if wk:
        st.caption("Forecast weeks adjusted: " + ", ".join(f"{pd.Timestamp(w):%b %d}" for w in wk))

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Briefing")
        st.markdown(md_escape(view.briefing) if view.briefing else "_No briefing was written._")
        if view.dq.get("verdict") in ("proceed_with_caution", "stop") or view.review.get("verdict") in ("revise", "fail"):
            st.warning("Read the Risks & data checks page before approving.")
    with right:
        st.subheader("Checks")
        st.markdown(f"**Data quality:** {verdict_badge(view.dq.get('verdict', ''))}  \n"
                    f"**Reviewer:** {verdict_badge(view.review.get('verdict', ''))}  \n"
                    f"<small>({view.review.get('source', 'n/a')} review)</small>", unsafe_allow_html=True)
        if view.review.get("summary"):
            st.write(view.review["summary"])
        if len(df):
            s = core.summarize_decisions(df)
            st.subheader("Your decisions")
            st.progress((s["rows"] - s["undecided"]) / s["rows"] if s["rows"] else 0.0,
                        text=f"{s['rows'] - s['undecided']} of {s['rows']} rows decided")
            st.write(f"Approved {s['approved']} · Edited {s['edited']} · Rejected {s['rejected']} · Undecided {s['undecided']}")
            st.button("Go to Review & decide →", key="go_review", type="primary", on_click=goto, args=(P_REVIEW,))

    if len(prop):
        status_lists(view, df)
    if len(prop):
        st.subheader("Net change by week")
        by_week = (prop.assign(d=prop["proposed_t7"] - prop["existing_t7"]).groupby("week")["d"].sum())
        by_week = by_week.sort_index()
        by_week.index = [f"{pd.Timestamp(w):%Y-%m-%d}" for w in by_week.index]
        st.bar_chart(by_week, y_label="cases", x_label="forecast week")


# ====================================================================== status colours (green / red / orange)
STATUS_ICON = {"Approved": "🟢", "Rejected": "🔴", "To review": "🟠"}


def chip(status: str) -> str:
    fg, bg = core.STATUS_COLORS.get(status, ("#5f6368", "#f1f3f4"))
    return f"<span class='adp-chip' style='color:{fg};background:{bg}'>{STATUS_ICON.get(status, '')} {status}</span>"


def style_status(df: pd.DataFrame, status_col: str = "status", cols: list[str] | None = None):
    """Colour whole rows (read-only tables) or the given read-only columns by their status."""
    def paint(row):
        fg, bg = core.STATUS_COLORS.get(row.get(status_col, ""), (None, None))
        css = f"background-color: {bg}; color: {fg}" if bg else ""
        return [css if (cols is None or c in cols) else "" for c in row.index]
    return df.style.apply(paint, axis=1).format(na_rep="")


def open_item_table(t: pd.DataFrame, key: str, cols: list[str], config: dict, height: int = 420) -> None:
    """A coloured, read-only table; clicking a row opens that item on the Item detail page."""
    ev = st.dataframe(style_status(t[cols + ["key"]] if "key" not in cols else t[cols]), key=key, hide_index=True,
                      width="stretch", height=min(height, 36 * len(t) + 40), on_select="rerun", selection_mode="single-row",
                      column_config={**config, "key": None})
    rows = getattr(getattr(ev, "selection", None), "rows", None) or []
    if rows:
        goto(P_ITEM, selected_item=t.iloc[rows[0]]["key"])
        st.rerun()


def status_lists(view: core.RunView, df: pd.DataFrame) -> None:
    st.subheader("Look at these first")
    st.caption("Ranked by why they matter: stock risk, size of the change, low confidence, reviewer flags, events, planner "
               "conflicts. Colour = your decision: 🟢 approved · 🔴 rejected · 🟠 still to review. Click a row to open the item.")
    pr = core.priority_items(view, top=30)
    cfg = {"item": st.column_config.TextColumn("Item", width="small"), "desc": st.column_config.TextColumn("Name", width="small"),
           "status": st.column_config.TextColumn("Status", width="small"),
           "change": st.column_config.NumberColumn("Change (cases)", format="%+.1f", width="small"),
           "confidence": st.column_config.TextColumn("Conf.", width="small"),
           "why": st.column_config.TextColumn("Why look first", width="large")}
    if len(pr):
        open_item_table(pr, "first_table", ["status", "item", "desc", "change", "confidence", "why"], cfg)
    allst = core.item_status(df)
    names = df.groupby("key").agg(item=("item", "first"), desc=("desc", "first"), market=("market", "first"),
                                  weeks=("week", "nunique"), change=("proposed_t7", "sum"), exist=("existing_t7", "sum"))
    names["change"] = (names["change"] - names["exist"]).round(2)
    names = names.drop(columns="exist").reset_index()
    names["status"] = names["key"].map(allst)
    tabs = st.tabs([f"{STATUS_ICON[s]} {s} ({int((names['status'] == s).sum())})" for s in ("To review", "Approved", "Rejected")])
    for tab, s in zip(tabs, ("To review", "Approved", "Rejected")):
        with tab:
            t = names[names["status"] == s]
            if t.empty:
                st.caption("None.")
            else:
                open_item_table(t, f"st_{s}", ["status", "item", "desc", "market", "weeks", "change"], cfg, 360)


# ====================================================================== page 3: review and decide
def page_review(ws: core.Workspace, view: core.RunView) -> None:
    st.header("3 · Review & decide")
    prop = view.proposals
    if prop.empty:
        st.info("The agent proposed no changes this week.")
        return
    df = core.decisions_frame(prop, view.store)
    s = core.summarize_decisions(df)

    m = st.columns(6)
    m[0].metric("Item-weeks", f"{s['rows']:,}")
    m[1].metric("Approved", f"{s['approved']:,}")
    m[2].metric("Edited", f"{s['edited']:,}")
    m[3].metric("Rejected", f"{s['rejected']:,}")
    m[4].metric("Undecided", f"{s['undecided']:,}")
    m[5].metric("Net cases to load", f"{s['net_cases']:+,.0f}", f"{s['net_pct']:+.1%} of those weeks", delta_color="off")
    st.caption("Every change is saved the moment you make it; the totals above, the ledger, the SQL track record and the "
               "final files update automatically.")
    d = st.columns(3)
    download_buttons(view, d, "rv")

    with st.expander("Filters", expanded=True):
        f = st.columns(6)
        markets = f[0].multiselect("Market", sorted(df["market"].dropna().unique()), key="f_market")
        weeks = f[1].multiselect("Week", sorted(df["week"].unique()), format_func=fmt_week, key="f_week")
        conf = f[2].multiselect("Confidence", ["HIGH", "MED", "LOW"], key="f_conf")
        classes = f[3].multiselect("Category", sorted(df["pim_class"].dropna().unique()), key="f_class")
        codes = sorted({c.split(":")[0] for r in df["reasons"] for c in r.split(", ") if c})
        reasons = f[4].multiselect("Reason", codes, key="f_reason")
        status = f[5].radio("Show", ["All", "Undecided", "Decided"], horizontal=True, key="f_status")
        search = st.text_input("Search item number or description", key="f_search")
    mask = pd.Series(True, index=df.index)
    if markets:
        mask &= df["market"].isin(markets)
    if weeks:
        mask &= df["week"].isin(weeks)
    if conf:
        mask &= df["confidence"].isin(conf)
    if classes:
        mask &= df["pim_class"].isin(classes)
    if reasons:
        mask &= df["reasons"].apply(lambda r: any(x in r for x in reasons))
    if status == "Undecided":
        mask &= df["decision"] == ""
    elif status == "Decided":
        mask &= df["decision"] != ""
    if search:
        mask &= df["item"].str.contains(search, case=False) | df["desc"].fillna("").str.contains(search, case=False)
    shown = df[mask].set_index("row_id")

    b = st.columns(5)
    ids = list(shown.index)
    if b[0].button(f"Approve all {len(ids):,} shown", key="bulk_all", disabled=not ids):
        bulk(ws, view, ids, "approve")
    if b[1].button("Approve shown with HIGH confidence", key="bulk_high", disabled=not ids):
        bulk(ws, view, [i for i in ids if shown.at[i, "confidence"] == "HIGH"], "approve")
    if b[2].button("Reject all shown", key="bulk_rej", disabled=not ids):
        bulk(ws, view, ids, "reject")
    if b[3].button("Clear decisions on shown", key="bulk_clear", disabled=not ids):
        bulk(ws, view, ids, None)
    b[4].caption("Bulk buttons are shortcuts: every week also has its own Approve / Reject and its own Type 7.")

    if shown.empty:
        st.info("No rows match these filters.")
        return
    lc = st.columns([3, 1])
    layout = lc[0].radio("Layout", ["By item: Week 1 to Week 4 side by side", "One row per item-week"], horizontal=True, key="rv_layout")
    per_page = int(lc[1].selectbox("Rows per page", [100, 250, 500, 1000, 2000], index=2, key="rv_page_size"))
    sig = hashlib.md5(("|".join(map(str, [markets, weeks, conf, classes, reasons, status, search, layout]))).encode()).hexdigest()[:8]
    by_item = layout.startswith("By item")
    shown = shown.assign(status=shown["decision"].map(core.row_status))
    ist = core.item_status(df)
    counts = {s_: (int((ist[ist.index.isin(set(shown["key"]))] == s_).sum()) if by_item else int((shown["status"] == s_).sum()))
              for s_ in ("To review", "Approved", "Rejected")}
    st.caption("🟠 To review: still has an undecided week · 🟢 Approved (or edited) · 🔴 Rejected. A decision moves the item "
               "to its tab. The *why* column next to each agent value says why it was suggested; the Item detail page shows "
               "the full reason when you hover over the ⓘ next to a week's suggested value.")
    tabs = st.tabs([f"{STATUS_ICON[s_]} {s_} ({counts[s_]:,})" for s_ in ("To review", "Approved", "Rejected")])
    for tab, s_ in zip(tabs, ("To review", "Approved", "Rejected")):
        with tab:
            if by_item:
                keys = set(ist[ist == s_].index)
                part = shown[shown["key"].isin(keys)]
            else:
                part = shown[shown["status"] == s_]
            if part.empty:
                st.caption("Nothing here yet." if s_ != "To review" else "Everything shown has a decision. 🎉")
                continue
            tag = {"To review": "todo", "Approved": "ok", "Rejected": "no"}[s_]
            if by_item:
                review_grid(ws, view, part, sig, per_page, tag)
            else:
                review_long(ws, view, part, sig, per_page, tag)


def paged(n: int, per_page: int, key: str) -> tuple[int, int]:
    pages = max(1, -(-n // per_page))
    if pages == 1:
        return 0, per_page
    c = st.columns([1, 4])
    page = c[0].number_input("Page", min_value=1, max_value=pages, value=min(st.session_state.get(key, 1), pages), key=key)
    c[1].caption(f"{n:,} rows · page {page} of {pages}. Narrow the filters to work on a smaller set.")
    lo = (int(page) - 1) * per_page
    return lo, lo + per_page


def review_grid(ws: core.Workspace, view: core.RunView, shown: pd.DataFrame, sig: str, per_page: int, tag: str = "") -> None:
    """One row per item; each forecast week has its own Type 7 cell and its own Approve / Reject dropdown."""
    keys = list(dict.fromkeys(shown["key"]))
    lo, hi = paged(len(keys), per_page, f"rv_page_grid_{tag}")
    grid, offsets = core.week_grid(view, keys[lo:hi])
    if grid.empty:
        st.info("Nothing to show.")
        return
    grid = grid.set_index("key")
    ist = core.item_status(core.decisions_frame(view.proposals, view.store))
    grid["status"] = grid.index.map(ist).fillna("To review")
    cc = st.column_config
    cols = ["status", "item", "desc", "market", "category", "confidence"]
    config = {"status": cc.TextColumn("Status", width="small"), "item": cc.TextColumn("Item", width="small"),
              "desc": cc.TextColumn("Name", width="small"), "market": cc.TextColumn("Market", width="small"),
              "category": cc.TextColumn("Category", width="small"), "confidence": cc.TextColumn("Conf.", width="small")}
    dates = []
    for k in offsets:
        wk = grid[f"wk{k}_date"].dropna()
        label = f"W{k}"
        if len(wk):
            dates.append(f"**W{k}** = week of {fmt_week(wk.iloc[0])[4:]}")
        cols += [f"wk{k}_fcst", f"wk{k}_prop", f"wk{k}_why", f"wk{k}_t7", f"wk{k}_dec", f"wk{k}_new"]
        config.update({
            f"wk{k}_fcst": cc.NumberColumn(f"{label} fcst", format="%.1f", width="small", help="Total in Blue Yonder today"),
            f"wk{k}_prop": cc.NumberColumn(f"{label} agent", format="%.2f", width="small",
                                           help="The agent's suggested Type 7 (blank: no proposal this week). Colour = that week's decision."),
            f"wk{k}_why": cc.TextColumn(f"{label} why", width="small",
                                        help="Why the agent suggested it. Full reason: Item detail page, hover the ⓘ."),
            f"wk{k}_t7": cc.NumberColumn(f"{label} T7 ✎", format="%.2f", step=0.01, width="small",
                                         help="Type your own Type 7 for this item in this week. A different number counts as approved at that value."),
            f"wk{k}_dec": cc.SelectboxColumn(f"{label} dec ✎", options=core.REVIEW_OPTIONS, required=False, width="small"),
            f"wk{k}_new": cc.NumberColumn(f"{label} new fcst", format="%.1f", width="small", help="What the week's Total becomes if loaded"),
        })
    st.caption(" · ".join(dates) + ".  Per week: forecast now, the agent's Type 7 and **why**, **your Type 7 ✎**, "
               "**your decision ✎**, the new forecast.")
    editable = [c for c in cols if c.endswith("_t7") or c.endswith("_dec")]
    show = grid[cols].copy()

    def paint(row):                                   # colours only reach read-only cells (a Streamlit rule)
        out = []
        for c in row.index:
            stt = row["status"] if c in ("status", "item", "desc", "market", "category", "confidence") else (
                grid.at[row.name, c.rsplit("_", 1)[0] + "_status"] if c.endswith(("_prop", "_why", "_fcst", "_new")) else "")
            fg, bg = core.STATUS_COLORS.get(stt, (None, None))
            out.append(f"background-color: {bg}; color: {fg}" if bg else "")
        return out

    key = f"grid_{st.session_state.get('editor_version', 0)}_{sig}_{lo}_{tag}"
    edited = st.data_editor(show.style.apply(paint, axis=1).format(na_rep=""), column_config=config, key=key, hide_index=True, width="stretch",
                            height=min(760, 38 * len(grid) + 42), disabled=[c for c in cols if c not in editable], num_rows="fixed")
    if core.apply_week_grid(view.store, grid, edited.set_axis(grid.index), offsets):
        save_changes(ws, view)
        st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
        st.rerun()


def review_long(ws: core.Workspace, view: core.RunView, shown: pd.DataFrame, sig: str, per_page: int, tag: str = "") -> None:
    lo, hi = paged(len(shown), per_page, f"rv_page_long_{tag}")
    page = shown.iloc[lo:hi].copy()
    states = [core.cell_state(view.store, rid, p) for rid, p in zip(page.index, page["proposed_t7"])]
    page["decision"] = pd.Series([d or None for d, _ in states], index=page.index, dtype="string")
    page["type7"] = [v for _, v in states]
    page["why"] = [core.week_reason(r) for r in page.to_dict("records")]
    cols = ["status", "item", "desc", "market", "week", "current_total", "ly_value", "seasonal_index", "existing_t7", "proposed_t7",
            "type7", "decision", "new_total", "confidence", "why", "agent_flag"]
    cols = [c for c in cols if c in page.columns]
    cc = st.column_config
    config = {
        "status": cc.TextColumn("Status", width="small"),
        "item": cc.TextColumn("Item", width="small"), "desc": cc.TextColumn("Name", width="small"),
        "market": cc.TextColumn("Market", width="small"), "week": cc.DateColumn("Week", format="MMM DD", width="small"),
        "current_total": cc.NumberColumn("Forecast now", format="%.1f", help="Total in Blue Yonder today"),
        "ly_value": cc.NumberColumn("Last year", format="%.1f", help="Last year's total for the same week"),
        "seasonal_index": cc.NumberColumn("Index", format="%.2fx", help="That week vs last year's normal level. Above 1 = a peak week."),
        "existing_t7": cc.NumberColumn("Existing T7", format="%.2f"),
        "proposed_t7": cc.NumberColumn("Agent T7", format="%.2f", help="The agent's number. Positive raises the forecast."),
        "type7": cc.NumberColumn("Type 7 ✎", format="%.2f", step=0.01, help="Type your own number for this item-week."),
        "decision": cc.SelectboxColumn("Decision ✎", options=core.REVIEW_OPTIONS, required=False, width="small"),
        "new_total": cc.NumberColumn("New forecast", format="%.1f", help="What the week's forecast becomes if loaded"),
        "confidence": cc.TextColumn("Confidence", width="small"),
        "why": cc.TextColumn("Why the agent suggested this Type 7", width="large"),
        "agent_flag": cc.TextColumn("Agent flag", width="medium"),
    }
    ro = [c for c in cols if c not in ("decision", "type7")]
    key = f"editor_{st.session_state.get('editor_version', 0)}_{sig}_{lo}_{tag}"
    edited = st.data_editor(style_status(page[cols], cols=ro), column_config=config, key=key, hide_index=True, width="stretch",
                            height=min(720, 38 * len(page) + 42), disabled=ro, num_rows="fixed")
    if core.apply_review_table(view.store, page, edited.set_axis(page.index)):
        save_changes(ws, view)
        st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
        st.rerun()


def bulk(ws: core.Workspace, view: core.RunView, ids: list[str], decision: str | None) -> None:
    core.bulk_set(view.store, ids, decision)
    save_changes(ws, view)
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
    st.rerun()


def download_buttons(view: core.RunView, cols, tag: str) -> None:
    if core.final_files_stale(view):
        cols[0].warning("Large week: the final files are built when you ask, not on every click.")
        if cols[1].button("Build the final files now", key=f"build_{tag}", type="primary"):
            with st.spinner("Building the updated forecast export and the decision log..."):
                core.write_final_files(view)
            st.rerun()
        return
    f = view.run_dir / "final"
    full = next(f.glob("*_with_type7.*"), None) if f.exists() else None
    log = next(f.glob("type7_final_*.xlsx"), None) if f.exists() else None
    xlsx_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    full_mime = "text/csv" if (full and full.suffix.lower() in (".csv", ".tsv", ".txt")) else xlsx_mime
    cols[0].download_button("⬇ Updated forecast export (all items, Type 7 updated)", data=lambda: full.read_bytes() if full else b"",
                            file_name=full.name if full else "forecast_export_with_type7.xlsx", mime=full_mime,
                            key=f"dl_full_{tag}", disabled=full is None, type="primary",
                            help="Your uploaded forecast export with every item and row kept; the Type 7 and Total rows updated for the weeks you approved or edited.")
    cols[1].download_button("⬇ Planner Excel (with your decisions)", data=lambda: core.workbook_with_decisions(view) or b"",
                            file_name=f"planner_review_{view.cycle:%Y%m%d}.xlsx", mime=xlsx_mime, key=f"dl_wb_{tag}",
                            disabled=view.workbook is None)
    cols[2].download_button("⬇ Decision log (Excel)", data=lambda: log.read_bytes() if log else b"",
                            file_name=f"type7_decisions_{view.cycle:%Y%m%d}.xlsx", mime=xlsx_mime, key=f"dl_log_{tag}", disabled=log is None)


# ====================================================================== page 4: item detail
def page_item(ws: core.Workspace, view: core.RunView) -> None:
    st.header("4 · Item detail")
    items = view.items[view.items["status"] != "SKIPPED"]
    if items.empty:
        st.info("No items to show.")
        return
    keys = list(items["key"])
    prop_keys = set(view.proposals["key"]) if len(view.proposals) else set()
    keys.sort(key=lambda k: (k not in prop_keys, k))
    sel = st.session_state.get("selected_item")
    idx = keys.index(sel) if sel in keys else 0
    names = items.set_index("key")["desc"].fillna("").to_dict()
    key = st.selectbox("Item", keys, index=idx, key="item_pick",
                       format_func=lambda k: f"{k.split('|')[-1]}  {names.get(k, '')}" + ("  ●" if k in prop_keys else ""))
    st.session_state["selected_item"] = key
    ctx = run_context(str(view.run_dir), stamp_of(view))
    tb = ToolBox(ctx)
    it = tb.call("get_item", {"key": key})
    if "error" in it:
        st.error(it["error"])
        return
    a = st.columns(6)
    a[0].metric("Confidence", it["confidence"] or "n/a")
    a[1].metric("On hand", f"{it['stock']['on_hand']:,.0f}" if it["stock"]["on_hand"] is not None else "n/a")
    a[2].metric("Days of cover", f"{it['stock']['cover_days']:.1f}" if it["stock"]["cover_days"] is not None else "n/a")
    a[3].metric("Shelf life (days)", it["attributes"].get("shelf_life") or "n/a")
    a[4].metric("Spoilage risk", f"{it['stock']['spoil_risk']:.2f}" if it["stock"]["spoil_risk"] is not None else "n/a")
    a[5].metric("Stock-out risk", f"{it['stock']['service_risk']:.2f}" if it["stock"]["service_risk"] is not None else "n/a")
    if it["engine_rationale"]:
        st.info(it["engine_rationale"])
    expl = view.explanations.get(key)
    if expl:
        st.write("**Explanation:** " + md_escape(expl))
    for n in [n for n in view.notes if n["key"] == key]:
        (st.warning if n["severity"] in ("warn", "critical") else st.info)(f"Agent flag: {n['text']}")
    if it["flags"]:
        st.caption("Flags: " + it["flags"])

    series = core.item_series(view, key)
    if not series.empty:
        st.subheader("History and forecast")
        st.line_chart(series, y_label="cases")
    wk = view.weeks[view.weeks["key"] == key]
    if len(wk):
        item_week_editor(ws, view, key, wk)

    st.subheader("What if?")
    weeks = [w["week"] for w in it["weeks"]] or []
    if weeks:
        w1, w2 = st.columns(2)
        week = w1.selectbox("Week", weeks, key="whatif_week", format_func=lambda w: fmt_week(w))
        default = next((w["proposed_t7"] for w in it["weeks"] if w["week"] == week), 0.0)
        val = w2.number_input("Type 7 value to try", value=float(default or 0.0), step=0.5, key=f"whatif_val_{key}_{week}")
        sim = tb.call("simulate_override", {"key": key, "week": week, "t7_value": val})
        if "error" in sim:
            st.error(sim["error"])
        else:
            r = st.columns(4)
            r[0].metric("New forecast", f"{sim['new_total']:.1f}", f"{sim['new_total'] - sim['current_total']:+.1f} vs now", delta_color="off")
            r[1].metric("Change vs system forecast", f"{sim['pct_change_vs_current']:+.1%}" if sim["pct_change_vs_current"] is not None else "n/a")
            r[2].metric("Within guardrail cap", "yes" if sim["within_cap"] else "NO")
            r[3].metric("Days of cover at new rate", f"{sim['cover_days_at_new_rate']:.1f}" if sim["cover_days_at_new_rate"] is not None else "n/a")
            if sim["planner_t7_present"]:
                st.caption("A Type 7 is already in this week; the simulation replaces it.")


def _item_cell_changed(ws: core.Workspace, run_dir: str, rid: str, proposed: float, existing: float, agent: bool) -> None:
    view = core.load_run(run_dir)
    label = st.session_state.get(f"it_dec_{rid}")
    value = st.session_state.get(f"it_t7_{rid}")
    if core.set_cell(view.store, rid, label, value, proposed, existing, agent):
        view.store.save()
        core.save_and_sync(ws, core.load_run(run_dir))
        st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1


def item_week_editor(ws: core.Workspace, view: core.RunView, key: str, wk: pd.DataFrame) -> None:
    """Each forecast week of one item: the agent's value (hover the ⓘ for why), your Type 7, Approve / Reject."""
    st.subheader("The next 4 weeks: decide here")
    st.caption("Hover the ⓘ next to the agent's value to see why it was suggested. Type your own Type 7 or pick Approve / "
               "Reject; it is saved at once and the item changes colour everywhere.")
    h = st.columns([1.1, 1, 1.25, 1.2, 1.5, 1, 1.1])
    for c, t in zip(h, ["Week", "Forecast now", "Agent T7", "Your Type 7", "Decision", "New forecast", "Status"]):
        c.markdown(f"**{t}**")
    for rec in wk.sort_values("week").to_dict("records"):
        rid = core.row_id(key, rec["week"])
        planner = str(rec.get("skipped") or "") == "PLANNER_T7"
        agent = bool(rec["changed"])
        proposed = float(rec["proposed_t7"]) if agent else float(rec["existing_t7"])
        dec, t7 = core.cell_state(view.store, rid, proposed)
        status = core.row_status({"Approve": "Approve", "Reject": "Reject"}.get(dec, "")) if (agent or dec) else ""
        if dec == "Approve" and abs(t7 - proposed) > 0.004:
            status = "Approved"
        c = st.columns([1.1, 1, 1.25, 1.2, 1.5, 1, 1.1], vertical_alignment="center")
        c[0].write(fmt_week(rec["week"]))
        c[1].write(f"{rec['current_total']:.1f}")
        if agent:
            c[2].markdown(f"**{rec['proposed_t7']:+.2f}**", help=core.week_reason(rec))
        else:
            c[2].caption("planner's own Type 7: untouched" if planner else "no change proposed")
        if planner:
            c[3].write(f"{rec['existing_t7']:.2f}")
            c[4].caption("kept as the planner entered it")
            c[5].write(f"{rec['current_total']:.1f}")
            continue
        args = (ws, str(view.run_dir), rid, proposed, float(rec["existing_t7"]), agent)
        c[3].number_input("Your Type 7", value=float(t7), step=0.01, format="%.2f", key=f"it_t7_{rid}",
                          label_visibility="collapsed", on_change=_item_cell_changed, args=args)
        c[4].segmented_control("Decision", core.REVIEW_OPTIONS, default=dec or None, key=f"it_dec_{rid}",
                               label_visibility="collapsed", on_change=_item_cell_changed, args=args)
        newf = rec["current_total"] - rec["existing_t7"] + t7 if dec != "Reject" and (agent or dec) else rec["current_total"]
        c[5].write(f"{newf:.1f}")
        c[6].markdown(chip(status) if status else "", unsafe_allow_html=True)
    ids = [r for r in (view.proposals["row_id"] if len(view.proposals) else []) if r.rsplit("|", 1)[0] == key]
    b = st.columns(3)
    if ids and b[0].button("Approve all weeks of this item", key="item_approve"):
        core.bulk_set(view.store, ids, "approve")
        save_changes(ws, view)
        _clear_item_widgets(ids)
        st.rerun()
    if ids and b[1].button("Reject all weeks of this item", key="item_reject"):
        core.bulk_set(view.store, ids, "reject")
        save_changes(ws, view)
        _clear_item_widgets(ids)
        st.rerun()


def _clear_item_widgets(ids) -> None:
    for rid in ids:
        for k in (f"it_t7_{rid}", f"it_dec_{rid}"):
            st.session_state.pop(k, None)
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1


# ====================================================================== page 5: error & volume mix (pie charts)
# Fixed categorical order (never cycled): a slice keeps its colour when filters change the others.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER = "#9c9c9c"
DIRECTION_COLORS = {"Consistently under": SERIES[1], "Consistently over": SERIES[0], "Mixed": SERIES[6],
                    "Accurate": SERIES[2]}


def pie(data: pd.DataFrame, title: str, value_label: str, colors: dict | None = None, key: str = "") -> None:
    """A pie with a legend that carries each slice's share, a hover tooltip, and the numbers in a table underneath."""
    import altair as alt
    st.markdown(f"**{title}**")
    if data.empty or data["value"].sum() <= 0:
        st.caption("Nothing to show for these filters.")
        return
    labels = list(data["label"])
    if colors is None:
        colors = {lab: (OTHER if lab == "Other" else SERIES[i % len(SERIES)]) for i, lab in enumerate(labels)}
    d = data.assign(pct=(data["share"] * 100).round(1))
    d["legend"] = [f"{lab} · {pc:.0f}%" for lab, pc in zip(d["label"], d["pct"])]
    leg = list(d["legend"])
    scale = alt.Scale(domain=leg, range=[colors.get(lab, OTHER) for lab in labels])
    chart = alt.Chart(d).mark_arc(outerRadius=115, stroke="white", strokeWidth=2).encode(
        theta=alt.Theta("value:Q", stack=True),
        color=alt.Color("legend:N", scale=scale, sort=leg,
                        legend=alt.Legend(title=None, orient="bottom", columns=2, labelLimit=170, labelColor="#666666")),
        order=alt.Order("value:Q", sort="descending"),
        tooltip=[alt.Tooltip("label:N", title=""), alt.Tooltip("value:Q", title=value_label, format=",.0f"),
                 alt.Tooltip("pct:Q", title="share %", format=".1f")]).properties(height=380)
    st.altair_chart(chart, use_container_width=True)
    with st.expander("See the numbers", expanded=False):
        st.dataframe(d[["label", "value", "pct"]].rename(columns={"label": "", "value": value_label, "pct": "share %"}),
                     hide_index=True, width="stretch")


def stable_colors(values) -> dict:
    """Colour follows the entity, not its rank: a category keeps its colour in every pie and under every filter."""
    vals = sorted({str(v) for v in values if str(v) != "Other"})
    return {v: SERIES[i % len(SERIES)] for i, v in enumerate(vals)} | {"Other": OTHER}


def page_analytics(ws: core.Workspace, view: core.RunView) -> None:
    st.header("5 · Error & volume mix")
    src = st.radio("Data", ["This week's file (last 5 weeks of sales vs forecast)", "Track record database (every week scored)"],
                   horizontal=True, key="an_src")
    if src.startswith("Track") and ws.db() is None:
        st.error("The SQL track record is not available: " + str(getattr(ws, "db_error", "")))
        return
    base = core.analytics_frame(view, "db" if src.startswith("Track") else "run", ws.db())
    if base.empty:
        st.info("No sales vs forecast history to break down yet." +
                (" The database fills in from the second weekly run." if src.startswith("Track") else ""))
        return
    with st.expander("Filters", expanded=True):
        f = st.columns(6)
        mk = f[0].multiselect("Market", sorted(base["market"].unique()), key="an_mk")
        wk = f[1].multiselect("Week", sorted(base["week"].unique()), format_func=fmt_week, key="an_wk")
        cat = f[2].multiselect("Category", sorted(base["category"].unique()), key="an_cat")
        abc = f[3].multiselect("ABC", sorted(x for x in base["abc"].unique() if x), key="an_abc")
        stt = f[4].multiselect("Agent status", sorted(x for x in base["status"].unique() if x), key="an_st")
        dirs = f[5].multiselect("Error direction", core.DIRECTION_ORDER, key="an_dir")
        h = st.columns(3)
        vol_by = h[0].radio("Volume pie: split by", ["Category", "Item"], horizontal=True, key="an_vol_by")
        vol_of = h[1].radio("Volume pie: measure", ["Sales", "Forecast"], horizontal=True, key="an_vol_of")
        err_by = h[2].radio("Error pie: split by", ["Category", "Item"], horizontal=True, key="an_err_by")
        g = st.columns(3)
        share = g[0].slider("'Consistent' = same direction in at least this share of weeks", 0.5, 1.0, 0.8, 0.05, key="an_share")
        acc = g[1].slider("'Accurate' = total error within this % of sales", 0, 30, 10, 1, key="an_acc") / 100
        top = g[2].slider("Slices before 'Other'", 3, 7, 7, key="an_top")
    df = base
    for col, vals in (("market", mk), ("week", wk), ("category", cat), ("abc", abc), ("status", stt)):
        if vals:
            df = df[df[col].isin(vals)]
    cls = core.classify_direction(df, share, acc)
    if dirs:
        keep = set(cls.loc[cls["direction"].isin(dirs), "key"])
        df, cls = df[df["key"].isin(keep)], cls[cls["key"].isin(keep)]
    if df.empty:
        st.info("No item-weeks match these filters.")
        return
    m = st.columns(4)
    m[0].metric("Items", f"{df['key'].nunique():,}")
    m[1].metric("Item-weeks", f"{len(df):,}")
    tot_sales = float(df["sales"].sum())
    m[2].metric("WAPE", f"{df['abs_error'].sum() / tot_sales:.1%}" if tot_sales else "n/a")
    m[3].metric("Bias (forecast vs sales)", f"{df['error'].sum() / tot_sales:+.1%}" if tot_sales else "n/a",
                help="Positive = over-forecast")

    c1, c2, c3 = st.columns(3)
    with c1:
        d = core.pie_frame(cls, "direction")
        d["label"] = pd.Categorical(d["label"], core.DIRECTION_ORDER)
        d = d.sort_values("label").assign(label=lambda x: x["label"].astype(str))
        pie(d, "1 · Under- vs over-forecast items", "items", DIRECTION_COLORS)
        st.caption(f"Consistently under / over: the forecast error had the same sign in at least {share:.0%} of the item's weeks. Pie 3 = share of total absolute error (cases).")
    cat_colors = stable_colors(base["category"].unique())
    label_items = df.assign(item=df["item"] + " " + df["desc"].fillna("").str.slice(0, 22))
    with c2:
        col = "category" if vol_by == "Category" else "item"
        d = core.pie_frame(label_items, col, "sales" if vol_of == "Sales" else "forecast", top)
        pie(d, f"2 · {vol_of} volume mix by {vol_by.lower()}" + (f" ({', '.join(mk)})" if mk else " (all markets)"), "cases",
            cat_colors if col == "category" else None)
    with c3:
        col = "category" if err_by == "Category" else "item"
        d = core.pie_frame(label_items, col, "abs_error", top)
        pie(d, f"3 · Error hotspots by {err_by.lower()}", "cases of error",
            cat_colors if col == "category" else None)

    st.subheader("Items behind the pies")
    det = cls.merge(df.groupby("key").agg(market=("market", "first"), item=("item", "first"), desc=("desc", "first"),
                                          category=("category", "first"), forecast=("forecast", "sum")).reset_index(), on="key")
    det = det.sort_values("abs_error", ascending=False)
    st.dataframe(det[["market", "item", "desc", "category", "direction", "weeks", "over_weeks", "under_weeks", "sales",
                      "forecast", "net_error", "abs_error", "wape"]].head(500), hide_index=True, width="stretch",
                 column_config={"wape": st.column_config.NumberColumn("WAPE", format="%.1f%%"),
                                "net_error": st.column_config.NumberColumn("net error (+ = over)", format="%.1f")})
    st.download_button("⬇ All items (CSV)", data=det.to_csv(index=False).encode(), file_name=f"error_mix_{view.cycle:%Y%m%d}.csv",
                       key="dl_mix")


# ====================================================================== page 5: risks and data checks
def page_risks(view: core.RunView) -> None:
    st.header("6 · Risks & data checks")
    st.subheader("Data checks on your two files")
    for line in view.report.get("data_checks", []):
        (st.warning if "[WARN]" in line else st.error if "[ERROR]" in line else st.write)(line) if not line.startswith("[INFO]") else st.caption(line)
    st.subheader("Reviewer")
    st.markdown(f"Verdict: {verdict_badge(view.review.get('verdict', ''))} ({view.review.get('source', 'n/a')})")
    rf = view.review.get("findings", [])
    if rf:
        names = view.items.set_index("key")["desc"].to_dict()
        st.dataframe(pd.DataFrame([{"severity": f["severity"], "item": f["key"].split("|")[-1], "description": names.get(f["key"], ""),
                                    "week": f.get("week") or "", "issue": f["issue"], "evidence": f["evidence"]} for f in rf]),
                     hide_index=True, width="stretch")
    else:
        st.caption("No findings.")
    for f in view.report.get("findings", []):
        if f["level"] != "INFO":
            st.warning(f"{f['code']}: {f['message']}")
    st.subheader("Risk flags")
    flagged = view.items[view.items["flag_codes"].fillna("").str.contains("RISK_|PLANNER_T7|UNMAPPED|DECOMP")]
    if len(flagged):
        st.dataframe(flagged[["item", "desc", "status", "flag_codes", "on_hand", "cover_days", "shelf_life", "lead_time_days",
                              "spoil_risk", "service_risk"]].sort_values("spoil_risk", ascending=False),
                     hide_index=True, width="stretch")
    else:
        st.caption("None.")
    st.subheader("Skipped items")
    sk = view.items[view.items["status"] == "SKIPPED"]
    if len(sk):
        st.write(sk["skip_reason"].value_counts().rename_axis("reason").reset_index(name="items"))
        with st.expander("See the items"):
            st.dataframe(sk[["item", "desc", "skip_reason"]], hide_index=True, width="stretch")
    else:
        st.caption("None.")


# ====================================================================== page 6: track record
def page_track(ws: core.Workspace, view: core.RunView) -> None:
    st.header("7 · Track record")
    db = ws.db()
    if db is None:
        st.error("The SQL track record is not available: " + str(getattr(ws, "db_error", "")) +
                 "  \nCheck it from a terminal with `agent-demanding-planner db-check`.")
        return
    counts = db.counts()
    st.caption(f"SQL track record: {counts['runs']} weekly runs, {counts['proposals']:,} proposals, {counts['decisions']:,} "
               f"decisions, {counts['actuals']:,} actuals · `{db.url.split('@')[-1]}`")
    tr = db.track_record(["cycle_week"])
    if len(tr):
        st.subheader("Week by week: was the agent better than the plain forecast?")
        import altair as alt
        names = {"wape_system": "Blue Yonder forecast", "wape_agent": "Agent proposals", "wape_final": "What was loaded"}
        tl = tr.melt(id_vars=["cycle_week"], value_vars=list(names), var_name="arm", value_name="wape")
        tl["arm"], tl["wape"] = tl["arm"].map(names), tl["wape"] * 100
        tl["cycle_week"] = pd.to_datetime(tl["cycle_week"])
        order = list(names.values())
        enc = dict(x=alt.X("cycle_week:T", title="cycle week", axis=alt.Axis(format="%b %d", grid=False)),
                   y=alt.Y("wape:Q", title="WAPE %", scale=alt.Scale(zero=False)),
                   color=alt.Color("arm:N", sort=order, title=None, legend=alt.Legend(orient="bottom"),
                                   scale=alt.Scale(domain=order, range=[OTHER, SERIES[0], SERIES[1]])),
                   tooltip=[alt.Tooltip("cycle_week:T", format="%b %d, %Y"), "arm:N", alt.Tooltip("wape:Q", format=".1f")])
        base_c = alt.Chart(tl).encode(**enc)
        st.altair_chart((base_c.mark_line(strokeWidth=2) + base_c.mark_point(size=70, filled=True)).properties(height=300),
                        use_container_width=True)
        st.caption("Lower is better. Each cycle week is scored once its forecast weeks' actual sales have arrived.")
        show = tr[["cycle_week", "item_weeks", "items", "loaded", "wape_system", "wape_agent", "wape_final",
                   "bias_system", "bias_agent", "gain_pts_agent", "gain_pts_final"]]
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in show.columns if c.startswith(("wape", "bias"))})
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**By market**")
            bm = db.track_record(["market"])
            st.dataframe(bm[["market", "item_weeks", "wape_system", "wape_agent", "gain_pts_agent", "bias_system"]].round(3),
                         hide_index=True, width="stretch")
        with t2:
            st.markdown("**By category**")
            bc = db.track_record(["category"])
            st.dataframe(bc[["category", "item_weeks", "wape_system", "wape_agent", "gain_pts_agent", "bias_system"]].round(3),
                         hide_index=True, width="stretch")
    else:
        st.info("No scored weeks yet. A week is scored when a LATER upload of the same items contains that week's actual "
                "sales: upload consecutive weeks of the same file set, in order (week 1, then week 2, ...).")
        if counts["runs"] >= 2:
            cov = db.coverage()
            st.warning("You have several runs but none overlap. Usually the runs come from different file sets "
                       "(different items or markets), or the weeks are not consecutive. What is in the database:")
            st.dataframe(cov, hide_index=True, width="stretch", column_config={
                "with_actuals": st.column_config.NumberColumn("proposals with actuals", help="0 everywhere = nothing to score yet")})
            mk = db.query("SELECT market, COUNT(DISTINCT item) AS items, MIN(week) AS first_actual, MAX(week) AS last_actual "
                          "FROM actuals GROUP BY market ORDER BY market")
            st.caption("Actual sales stored, by market:")
            st.dataframe(mk, hide_index=True, width="stretch")
    with st.expander("Start the track record fresh (clears test data)"):
        st.caption("Empties the SQL track record: runs, proposals, decisions, forecasts, actuals. Your weekly run folders, "
                   "files and the ledger are not touched. Use it after testing with sample files.")
        sure = st.checkbox("Yes, empty the track record", key="tr_reset_sure")
        if st.button("Empty the track record", key="tr_reset", disabled=not sure):
            db.reset()
            st.success("The track record is empty. Upload week 1, then week 2, of one file set.")
            st.rerun()
    item_track_record(view, db)
    pats = db.decision_patterns(["market", "category"])
    if len(pats) and pats["decided"].sum():
        st.subheader("How planners decided")
        st.dataframe(pats[["market", "category", "proposed", "decided", "approved", "edited", "rejected", "approval_rate",
                           "kept_share"]].round(3), hide_index=True, width="stretch",
                     column_config={"kept_share": st.column_config.NumberColumn("kept share", help="How much of the engine's proposed change planners kept")})
    learn = view.run_dir / "learning.csv"
    if learn.exists():
        lr = pd.read_csv(learn, dtype={"market": str})
        st.subheader("Weekly learning applied to this week")
        if lr.empty:
            st.caption("Not enough history yet: each market + category needs a few weeks of decisions first.")
        else:
            st.caption("Each segment's new proposals were multiplied by `scale` (1.00 = unchanged).")
            st.dataframe(lr, hide_index=True, width="stretch")
    st.divider()
    st.subheader("Outcome report (bootstrap intervals, rollout readiness)")
    o = view.outcomes
    if not o or not o.get("arms") or not any((v or {}).get("acted") for v in o["arms"].values()):
        st.info("No track record yet. A forecast week's actual sales only appear in the next week's export, so this fills in "
                "from your second weekly run onward. Four or more weeks make it meaningful.")
        if view.outcome_brief:
            st.markdown(md_escape(view.outcome_brief))
        return
    st.markdown(md_escape(view.outcome_brief))
    rows = []
    for name, m in (("Agent proposals", (o["arms"].get("agent_proposed") or {}).get("acted")),
                    ("Agent overrides loaded", (o["arms"].get("agent_applied") or {}).get("acted")),
                    ("Planner Type 7s", o.get("planner_vs_system"))):
        if m:
            rows.append({"": name, "item-weeks": m["rows"], "items": m["items"], "WAPE before": m["wape_system"],
                         "WAPE after": m["wape_arm"], "gain (pts)": m["wape_gain_pts"], "interval low": m["ci_lo"],
                         "interval high": m["ci_hi"], "bias before": m["bias_system"], "bias after": m["bias_arm"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("Rollout readiness")
    for stage, r in o.get("readiness", {}).items():
        label = {"shadow_to_approve": "Shadow → approve by exception", "approve_to_auto": "Approve → auto-apply low-risk"}.get(stage, stage)
        st.markdown(f"**{label}:** {r['status'].replace('_', ' ')}")
        st.dataframe(pd.DataFrame(r["criteria"])[["criterion", "status", "value", "threshold", "detail"]], hide_index=True, width="stretch")
    if o.get("segments"):
        with st.expander("Where the agent helps or hurts"):
            st.dataframe(pd.DataFrame(o["segments"])[["segment", "rows", "items", "wape_gain_pts", "ci_lo", "ci_hi"]],
                         hide_index=True, width="stretch")
    out_dir = view.run_dir.parent / "outcomes"
    rep = out_dir / "outcome_report.xlsx"
    if rep.exists():
        st.download_button("⬇ Outcome report (Excel)", data=lambda: rep.read_bytes(), file_name="outcome_report.xlsx", key="dl_outcome",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ====================================================================== page 7: chat
QUICK = {
    "Which items have the most forecast error?": "error",
    "Which items are hard to forecast (erratic sales)?": "hard",
    "Which items are consistently over- or under-forecast?": "direction",
    "Which items show a significant sales trend change?": "trend",
    "Where did the agent's Type 7 do worse than the system?": "agent_worse",
    "Where did the agent's Type 7 beat the system?": "agent_better",
    "Which items are at spoilage risk?": "spoil",
    "Which items are at stock-out risk?": "stockout",
}


def quick_answer(ws: core.Workspace, view: core.RunView, kind: str) -> None:
    db = ws.db()
    cc = st.column_config
    pct = {c: cc.NumberColumn(c.replace("_", " ").replace("wape", "WAPE"), format="percent")
           for c in ("wape", "bias", "accuracy", "change", "accuracy_system", "accuracy_agent", "wape_system", "wape_agent",
                     "wape_final", "bias_system", "bias_agent")}
    pct.update({"desc": cc.TextColumn("name"), "abs_error": cc.NumberColumn("abs error", format="%.1f"),
                "net_error": cc.NumberColumn("net error (+ = over)", format="%.1f"),
                "sales_cv": cc.NumberColumn("sales volatility", format="%.2f"),
                "gain_pts_agent": cc.NumberColumn("agent gain (pts)", format="%+.1f"),
                "from_weekly_avg": cc.NumberColumn("from (avg/wk)", format="%.1f"),
                "to_weekly_avg": cc.NumberColumn("to (avg/wk)", format="%.1f")})
    if kind in ("error", "direction"):
        p = insights.item_performance(view, db)
        if p.empty:
            st.info("No weeks with both sales and a forecast yet.")
            return
        wk = f"{p['first_week'].min():%b %d} to {p['last_week'].max():%b %d, %Y}"
        if kind == "error":
            st.write(f"Items ranked by total absolute forecast error, {wk} (up to {int(p['weeks'].max())} weeks per item).")
            st.dataframe(p.head(30).drop(columns=["key"]), hide_index=True, width="stretch", column_config=pct)
        else:
            for d in ("Consistently under", "Consistently over"):
                t = p[p["direction"] == d]
                st.write(f"**{d}-forecast: {len(t)} items** ({wk}; the same direction in at least 70% of their weeks)")
                st.dataframe(t.drop(columns=["key"]).sort_values("abs_error", ascending=False).head(25), hide_index=True,
                             width="stretch", column_config=pct)
    elif kind == "hard":
        t = insights.hard_to_forecast(view, db)
        st.write("Items the forecast cannot follow: big misses AND erratic sales (difficulty = WAPE x (1 + sales volatility)).")
        st.dataframe(t.drop(columns=["key"]), hide_index=True, width="stretch", column_config=pct)
    elif kind == "trend":
        t = insights.trend_changes(view, db)
        st.write(f"**{len(t)} items** whose average weekly sales over the last 4 weeks moved 25% or more vs the 8 weeks before "
                 "(from -> to shown).")
        st.dataframe(t.drop(columns=["key"]), hide_index=True, width="stretch", column_config=pct)
    elif kind in ("agent_worse", "agent_better"):
        a = insights.agent_vs_system(view, db)
        if a.empty:
            st.info("No agent proposal has its actual sales yet: this fills in from the second weekly upload.")
            return
        t = a[a["verdict"].str.startswith("system")] if kind == "agent_worse" else a[a["verdict"] == "agent better"].sort_values(
            "gain_pts_agent", ascending=False)
        st.write(f"**{len(t)} of {len(a)} scored items.** Accuracy of the plain forecast vs the agent's, on the weeks it proposed.")
        st.dataframe(t.drop(columns=["key"]), hide_index=True, width="stretch", column_config=pct)
    elif kind in ("spoil", "stockout"):
        sp, so = insights.risk_tables(view)
        t = sp if kind == "spoil" else so
        st.write(f"**{len(t)} items** this week (risk score 0.5 or more).")
        st.dataframe(t.drop(columns=["key"]), hide_index=True, width="stretch", column_config=pct)


def page_chat(ws: core.Workspace, view: core.RunView, use_llm: bool = False) -> None:
    st.header("8 · Ask the agent")
    st.caption("Everything you have uploaded is searched: this week's files plus every earlier week in your track record.")
    st.subheader("Quick answers")
    q = st.selectbox("Pick a question (no AI model needed)", list(QUICK), key="quick_q")
    quick_answer(ws, view, QUICK[q])

    st.subheader("Reports")
    st.caption("Accuracy, bias, agent vs system, trend changes, spoilage risk, stock-out risk and hard-to-forecast items in one Excel file.")
    if st.button("Generate the accuracy & risk report", key="make_report", type="primary"):
        with st.spinner("Building the report..."):
            data, summary = insights.build_report(view, ws.db())
        st.session_state["report"] = (data, summary, view.cycle)
    rep = st.session_state.get("report")
    if rep and rep[2] == view.cycle:
        st.markdown(insights.report_markdown(rep[1]))
        st.download_button("⬇ Accuracy & risk report (Excel)", data=rep[0], file_name=f"accuracy_risk_report_{view.cycle:%Y%m%d}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_report")

    st.subheader("Chat")
    cfg = load_agent_config()
    client = make_client(cfg) if use_llm else None
    if client is None:
        st.info("Free-text questions need the AI model: switch on **Use the AI model** at the top (the key goes in "
                "config/secrets.yaml or a .env file). The quick answers and the report above work without it.")
        return
    skey = f"chat_{view.run_dir}"
    if skey not in st.session_state:
        ctx = run_context(str(view.run_dir), stamp_of(view))
        ctx.db = ws.db()
        st.session_state[skey] = {"session": ChatSession(client, ctx, cfg), "log": []}
    chat = st.session_state[skey]
    st.caption("e.g. “which items have been over-forecast for 4+ weeks?”, “which dairy items is the agent getting wrong?”, "
               "“why +6 on 1111119?”. The agent can run what-ifs but cannot approve or change anything.")
    for role, text in chat["log"]:
        st.chat_message(role).write(text)
    q = st.chat_input("Ask about your items, weeks, accuracy or risks")
    if q:
        chat["log"].append(("user", q))
        st.chat_message("user").write(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                ans = chat["session"].ask(q)
            st.write(ans)
        chat["log"].append(("assistant", ans))


# ====================================================================== track record per item
VERDICT_COLORS = {"agent better": core.STATUS_COLORS["Approved"], "system better (agent Type 7 hurt)": core.STATUS_COLORS["Rejected"],
                  "about the same": core.STATUS_COLORS["To review"]}


def item_track_record(view: core.RunView, db) -> None:
    st.subheader("Item by item: how did the agent do?")
    avs = insights.agent_vs_system(view, db)
    if avs.empty:
        st.caption("Fills in once an agent proposal's week has its actual sales (from the second weekly upload).")
        return
    n_b, n_w = int((avs["verdict"] == "agent better").sum()), int(avs["verdict"].str.startswith("system").sum())
    m = st.columns(4)
    m[0].metric("Items scored", f"{len(avs):,}")
    m[1].metric("Agent better", f"{n_b:,}")
    m[2].metric("System better (agent Type 7 hurt)", f"{n_w:,}")
    m[3].metric("Median accuracy gain", f"{avs['gain_pts_agent'].median():+.1f} pts")
    f = st.columns([2, 2, 3])
    verdicts = f[0].multiselect("Verdict", list(VERDICT_COLORS), key="tr_verdict")
    cats = f[1].multiselect("Category", sorted(avs["category"].dropna().unique()), key="tr_cat")
    q = f[2].text_input("Search item number or name", key="tr_q")
    t = avs
    if verdicts:
        t = t[t["verdict"].isin(verdicts)]
    if cats:
        t = t[t["category"].isin(cats)]
    if q:
        t = t[t["item"].astype(str).str.contains(q, case=False) | t["desc"].astype(str).str.contains(q, case=False)]

    def paint(row):
        fg, bg = VERDICT_COLORS.get(row["verdict"], (None, None))
        return [f"background-color: {bg}; color: {fg}" if bg else "" for _ in row.index]

    cols = ["item", "desc", "category", "item_weeks", "actual", "accuracy_system", "accuracy_agent", "gain_pts_agent",
            "agent_closer_weeks", "system_closer_weeks", "verdict", "key"]
    cc = st.column_config
    ev = st.dataframe(t[cols].style.apply(paint, axis=1), key="tr_items", hide_index=True, width="stretch",
                      height=min(420, 36 * len(t) + 40), on_select="rerun", selection_mode="single-row",
                      column_config={"key": None, "item": cc.TextColumn("Item"), "desc": cc.TextColumn("Name"),
                                     "item_weeks": cc.NumberColumn("Weeks scored"), "actual": cc.NumberColumn("Sales", format="%.0f"),
                                     "accuracy_system": cc.NumberColumn("System accuracy", format="percent"),
                                     "accuracy_agent": cc.NumberColumn("Agent accuracy", format="percent"),
                                     "gain_pts_agent": cc.NumberColumn("Gain (pts)", format="%+.1f"),
                                     "agent_closer_weeks": cc.NumberColumn("Weeks agent closer"),
                                     "system_closer_weeks": cc.NumberColumn("Weeks system closer")})
    st.caption("Accuracy = 1 - |forecast - actual| / actual over the item's proposed weeks. Click a row for its week-by-week record.")
    rows = getattr(getattr(ev, "selection", None), "rows", None) or []
    key = t.iloc[rows[0]]["key"] if rows else st.session_state.get("tr_item_key")
    if key is None or key not in set(avs["key"]):
        return
    st.session_state["tr_item_key"] = key
    r = avs.set_index("key").loc[key]
    st.markdown(f"#### {r['item']} {r['desc']}: agent {r['accuracy_agent']:.1%} vs system {r['accuracy_system']:.1%} "
                f"({r['gain_pts_agent']:+.1f} pts) over {int(r['item_weeks'])} week(s)")
    d = insights.item_track(view, db, key)
    import altair as alt
    lines = d.groupby("week").agg(actual=("actual", "first"), system=("system_fc", "last"), agent=("agent_fc", "last"),
                                  loaded=("final_fc", "last")).reset_index()
    ll = lines.melt("week", var_name="series", value_name="cases")
    ll["week"] = pd.to_datetime(ll["week"])
    order = ["actual", "system", "agent", "loaded"]
    ch = alt.Chart(ll).encode(x=alt.X("week:T", axis=alt.Axis(format="%b %d", grid=False), title=None),
                              y=alt.Y("cases:Q", title="cases"),
                              color=alt.Color("series:N", sort=order, title=None, legend=alt.Legend(orient="bottom"),
                                              scale=alt.Scale(domain=order, range=["#202124", OTHER, SERIES[0], SERIES[1]])),
                              tooltip=[alt.Tooltip("week:T", format="%b %d"), "series:N", alt.Tooltip("cases:Q", format=".1f")])
    st.altair_chart((ch.mark_line(strokeWidth=2) + ch.mark_point(size=60, filled=True)).properties(height=280),
                    use_container_width=True)
    show = d[["cycle_week", "week", "actual", "system_fc", "agent_fc", "final_fc", "decision", "agent_closer", "reasons"]].copy()
    show["status"] = show["decision"].map({"approved": "Approved", "edited": "Approved", "rejected": "Rejected"}).fillna("To review")
    st.dataframe(style_status(show), hide_index=True, width="stretch", column_config={
        "cycle_week": cc.DateColumn("Proposed in week of", format="MMM DD"), "week": cc.DateColumn("For week", format="MMM DD"),
        "system_fc": cc.NumberColumn("System forecast", format="%.1f"), "agent_fc": cc.NumberColumn("Agent forecast", format="%.1f"),
        "final_fc": cc.NumberColumn("Loaded", format="%.1f"), "actual": cc.NumberColumn("Actual", format="%.1f"),
        "agent_closer": cc.CheckboxColumn("Agent closer?"), "status": None})


# ====================================================================== page 8: downloads
def page_files(ws: core.Workspace, view: core.RunView) -> None:
    st.header("9 · Downloads")
    st.caption("All of these reflect your latest decisions.")
    c = st.columns(3)
    download_buttons(view, c, "fl")
    st.write("**Updated forecast export** is the file to load into Blue Yonder: the same file you uploaded, every item and row kept, "
             "with the Type 7 row set to your approved or edited values and the Total History and Forecast row moved by the same "
             "amount (old Total - old Type 7 + new Type 7).  \n**Planner Excel** is the ready workbook from the run (Proposals, Risk flags, Skipped, "
             "Agent review, Run summary) with your decisions filled in.  \n**Decision log** lists every decision you made.")
    final = view.run_dir / "final"
    if not any(final.glob("*_with_type7.*")) and view.source_export is None:
        st.info("This week was run before the updated-export file existed, so only the decision log is available. "
                "Run the week again to get it.")
    if st.button("Build the accuracy & risk report", key="files_report"):
        data, _ = insights.build_report(view, ws.db())
        st.download_button("⬇ Accuracy & risk report (Excel)", data=data, file_name=f"accuracy_risk_report_{view.cycle:%Y%m%d}.xlsx",
                           key="dl_report_files")
    br = view.run_dir / "agent" / "briefing.md"
    if br.exists():
        st.download_button("⬇ Briefing (text)", data=lambda: br.read_bytes(), file_name=f"briefing_{view.cycle:%Y%m%d}.md", key="dl_brief")
    st.divider()
    st.write(f"Everything for this week is saved in `{view.run_dir}`.")
    st.warning("After you load the file into Blue Yonder, run next week as usual: approved values are assumed to be live, "
               "and the agent will not overwrite them as if a planner had entered them.")


# ====================================================================== next / back
def nav_bar(page: str, has_run: bool, view: core.RunView | None = None) -> None:
    """A Back and a Next button at the bottom of every step."""
    i = PAGES.index(page)
    st.divider()
    if page == P_REVIEW and view is not None and len(view.weeks):
        prop = view.proposals
        if len(prop):
            left = int((core.decisions_frame(prop, view.store)["decision"] == "").sum())
            if left:
                st.caption(f"{left} row(s) are still undecided. You can continue anyway: the final files only include rows you decided.")
    back, mid, nxt = st.columns([2, 3, 2])
    if i > 0:
        back.button(f"← Back: {PAGES[i - 1][4:]}", key=f"back_{i}", on_click=goto, args=(PAGES[i - 1],))
    if i < len(PAGES) - 1:
        blocked = (not has_run)
        nxt.button(f"Next: {PAGES[i + 1][4:]} →", key=f"next_{i}", type="primary", on_click=goto, args=(PAGES[i + 1],),
                   disabled=blocked, help="Run the agent first" if blocked else None)
    else:
        nxt.button("Start next week's upload ↺", key="restart", type="primary", on_click=goto, args=(P_UPLOAD,))


# ====================================================================== main
def main() -> None:
    user = login_gate()
    if not user:
        return
    ws = core.open_workspace(auth.UserStore(workspace_root()).workspace(user))
    use_llm, run_date = top_bar(ws, user)
    if "_goto" in st.session_state:
        st.session_state["page"] = st.session_state.pop("_goto")
    st.session_state.setdefault("page", P_UPLOAD)
    body, nav = st.columns([5.4, 1], gap="medium")
    with nav:
        st.markdown("<div class='adp-nav-anchor'></div>", unsafe_allow_html=True)
        st.markdown("**Sections**")
        page = st.radio("Section", PAGES, key="page", label_visibility="collapsed")
    with body:
        has_run = bool(core.list_runs(ws))
        if page == P_UPLOAD:
            page_upload(ws, use_llm, run_date)
            nav_bar(page, has_run)
            return
        view = current_view(ws)
        if view is None:
            st.info("No run yet. Upload this week's two files on the first page and click Run agent.")
            nav_bar(page, False)
            return
        {P_OVER: lambda: page_overview(ws, view), P_REVIEW: lambda: page_review(ws, view), P_ITEM: lambda: page_item(ws, view),
         P_ANALYTICS: lambda: page_analytics(ws, view),
         P_RISK: lambda: page_risks(view), P_TRACK: lambda: page_track(ws, view), P_CHAT: lambda: page_chat(ws, view, use_llm),
         P_FILES: lambda: page_files(ws, view)}[page]()
        nav_bar(page, True, view)


main()

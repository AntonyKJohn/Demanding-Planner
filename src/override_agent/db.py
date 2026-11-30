"""SQL track record: every weekly run, every planner decision and every actual, in one relational store.

Default: a SQLite file in the workspace (zero setup). For a shared server set OVERRIDE_AGENT_DB_URL, e.g.
    postgresql+psycopg://user:password@host:5432/planner          (pip install "psycopg[binary]")
Same code, same tables: SQLAlchemy Core, no ORM, bulk inserts in chunks, indexes on (week, market, item, category).

Tables
  runs        one row per weekly cycle
  proposals   every item-week the agent proposed (engine value, value after learning, system forecast at the time)
  decisions   the planner's latest decision per proposal (approved / edited / rejected), with the final Type 7
  forecasts   the forecast in force for every item for the next weeks of each cycle (Total, Type 7)
  actuals     actual sales per item-week, filled from the history weeks of every later export (rolling)

Everything downstream (track record, weekly learning) is a GROUP BY over these tables, so it runs inside the
database even with 500,000+ item-weeks across 76 markets.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
from sqlalchemy import (Boolean, Column, Date, DateTime, Float, Index, Integer, MetaData, String, Table, and_,
                        create_engine, delete, func, select, text)

META = MetaData()

runs = Table(
    "runs", META,
    Column("cycle_week", Date, primary_key=True),
    Column("run_id", String(40)),
    Column("created_at", DateTime),
    Column("items", Integer), Column("markets", Integer), Column("item_weeks", Integer), Column("proposals", Integer),
    Column("learning_applied", Integer),
)

proposals = Table(
    "proposals", META,
    Column("cycle_week", Date, primary_key=True),
    Column("key", String(40), primary_key=True),
    Column("week", Date, primary_key=True),
    Column("market", String(10), nullable=False),
    Column("item", String(20), nullable=False),
    Column("category", String(80)),
    Column("abc", String(10)),
    Column("offset", Integer),
    Column("current_total", Float),          # Blue Yonder Total when the agent ran (system forecast incl. any Type 7)
    Column("existing_t7", Float),
    Column("engine_t7", Float),              # what the engine wanted before the learning loop
    Column("proposed_t7", Float),            # what was shown to the planner
    Column("learn_scale", Float),
    Column("confidence", String(6)),
    Column("reasons", String(300)),
    Column("events", String(80)),
)
Index("ix_prop_week_mkt_item_cat", proposals.c.week, proposals.c.market, proposals.c.item, proposals.c.category)
Index("ix_prop_cycle_mkt_cat", proposals.c.cycle_week, proposals.c.market, proposals.c.category)

decisions = Table(
    "decisions", META,
    Column("cycle_week", Date, primary_key=True),
    Column("key", String(40), primary_key=True),
    Column("week", Date, primary_key=True),
    Column("market", String(10), nullable=False),
    Column("item", String(20), nullable=False),
    Column("category", String(80)),
    Column("decision", String(10)),          # approved | edited | rejected
    Column("proposed_t7", Float),
    Column("final_t7", Float),               # NULL for rejected
    Column("existing_t7", Float),
    Column("decided_at", DateTime),
)
Index("ix_dec_week_mkt_item_cat", decisions.c.week, decisions.c.market, decisions.c.item, decisions.c.category)

forecasts = Table(
    "forecasts", META,
    Column("cycle_week", Date, primary_key=True),
    Column("key", String(40), primary_key=True),
    Column("week", Date, primary_key=True),
    Column("market", String(10), nullable=False),
    Column("item", String(20), nullable=False),
    Column("category", String(80)),
    Column("offset", Integer),
    Column("total", Float),
    Column("t7", Float),
)
Index("ix_fc_week_mkt_item_cat", forecasts.c.week, forecasts.c.market, forecasts.c.item, forecasts.c.category)

actuals = Table(
    "actuals", META,
    Column("key", String(40), primary_key=True),
    Column("week", Date, primary_key=True),
    Column("market", String(10), nullable=False),
    Column("item", String(20), nullable=False),
    Column("category", String(80)),
    Column("actual", Float),
    Column("seen_in_cycle", Date),
)
Index("ix_act_week_mkt_item_cat", actuals.c.week, actuals.c.market, actuals.c.item, actuals.c.category)

CHUNK = 20_000
DECISION_MAP = {"approve": "approved", "edit": "edited", "reject": "rejected"}


def default_url(workspace_root: str | Path | None = None) -> str:
    """Each workspace (each signed-in user) gets its own database. OVERRIDE_AGENT_DB_URL may point to a server;
    put {user} in it to give every user a separate database there, e.g.
        postgresql+psycopg://planner:pw@dbhost:5432/planner_{user}
    A server URL without {user} is ignored for per-user workspaces, so users never share data by accident."""
    url = os.environ.get("OVERRIDE_AGENT_DB_URL")
    if not url:
        try:
            from .agent.llm import load_secrets
            url = load_secrets().get("OVERRIDE_AGENT_DB_URL")
        except Exception:
            url = None
    root = Path(workspace_root or ".").resolve()
    per_user = root.parent.name == "users"
    if url and "{user}" in url:
        return url.replace("{user}", root.name if per_user else "default")
    if url and not per_user:
        return url
    root.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(root / 'track_record.sqlite').as_posix()}"


def _f(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


class TrackDB:
    """Thin wrapper: create tables, bulk upserts, and the GROUP BY queries behind the track record and learning."""

    def __init__(self, url: str):
        self.url = url
        kw = {"future": True}
        if url.startswith("sqlite"):
            kw["connect_args"] = {"check_same_thread": False, "timeout": 30}
        self.engine = create_engine(url, **kw)
        if url.startswith("sqlite"):
            with self.engine.begin() as c:
                c.execute(text("PRAGMA journal_mode=WAL"))
        META.create_all(self.engine)

    @classmethod
    def for_workspace(cls, root) -> "TrackDB":
        return cls(default_url(root))

    # ------------------------------------------------------------ writing
    def _insert(self, conn, table: Table, rows: list[dict]) -> None:
        for i in range(0, len(rows), CHUNK):
            conn.execute(table.insert(), rows[i:i + CHUNK])

    def _upsert(self, conn, table: Table, rows: list[dict], keys: list[str]) -> None:
        if not rows:
            return
        dialect = self.engine.dialect.name
        if dialect in ("sqlite", "postgresql"):
            mod = __import__(f"sqlalchemy.dialects.{dialect}", fromlist=["insert"])
            cols = [c for c in rows[0] if c not in keys]
            for i in range(0, len(rows), CHUNK):
                stmt = mod.insert(table)
                stmt = stmt.on_conflict_do_update(index_elements=keys, set_={c: stmt.excluded[c] for c in cols})
                conn.execute(stmt, rows[i:i + CHUNK])
        else:                                                   # any other database: delete + insert
            for r in rows:
                conn.execute(delete(table).where(and_(*[table.c[k] == r[k] for k in keys])))
            self._insert(conn, table, rows)

    def record_run(self, cycle: date, run_id: str, items_df: pd.DataFrame, weeks_df: pd.DataFrame,
                   by_items: dict, categories: dict[str, str], abc: dict[str, str] | None = None,
                   history_weeks: int = 8) -> dict:
        """Store one cycle: its proposals, the forecast in force for its weeks, and every actual the export shows.
        Re-running a week replaces that week's proposals and forecasts (decisions stay; stale ones are pruned)."""
        abc = abc or {}
        cyc = pd.Timestamp(cycle).date()
        wk = weeks_df.copy() if len(weeks_df) else pd.DataFrame(columns=["key", "week", "changed"])
        if len(wk):
            wk["week"] = pd.to_datetime(wk["week"]).dt.date
        ch = wk[wk["changed"].astype(bool)] if len(wk) else wk
        prop_rows = [{
            "cycle_week": cyc, "key": r.key, "week": r.week, "market": r.market, "item": str(r.item),
            "category": categories.get(r.key, ""), "abc": abc.get(r.key, ""), "offset": int(r.offset),
            "current_total": _f(r.current_total), "existing_t7": _f(r.existing_t7),
            "engine_t7": _f(getattr(r, "engine_t7", r.proposed_t7)), "proposed_t7": _f(r.proposed_t7),
            "learn_scale": _f(getattr(r, "learn_scale", 1.0)), "confidence": r.confidence,
            "reasons": str(r.reasons or "")[:300], "events": str(r.events or "")[:80]} for r in ch.itertuples(index=False)]
        fc_rows = [{"cycle_week": cyc, "key": r.key, "week": r.week, "market": r.market, "item": str(r.item),
                    "category": categories.get(r.key, ""), "offset": int(r.offset), "total": _f(r.current_total),
                    "t7": _f(r.existing_t7)} for r in wk.itertuples(index=False)]
        act_rows = []
        lo = (pd.Timestamp(cyc) - pd.Timedelta(weeks=history_weeks)).date()
        for key, b in by_items.items():
            idx = b.data.index
            vals = b.data["total"].to_numpy(dtype=float)
            cat = categories.get(key, "")
            for w, v in zip(idx, vals):
                if lo <= w < cyc and v == v:
                    act_rows.append({"key": key, "week": w, "market": b.market, "item": b.item,
                                     "category": cat, "actual": float(v), "seen_in_cycle": cyc})
        with self.engine.begin() as c:
            c.execute(delete(proposals).where(proposals.c.cycle_week == cyc))
            c.execute(delete(forecasts).where(forecasts.c.cycle_week == cyc))
            self._insert(c, proposals, prop_rows)
            self._insert(c, forecasts, fc_rows)
            self._upsert(c, actuals, act_rows, ["key", "week"])
            # decisions on proposals that no longer exist after a re-run are taken out
            if prop_rows:
                live = {(r["key"], r["week"]) for r in prop_rows}
                old = c.execute(select(decisions.c.key, decisions.c.week).where(decisions.c.cycle_week == cyc)).all()
                gone = [(k, w) for k, w in old if (k, w) not in live]
                for k, w in gone:
                    c.execute(delete(decisions).where(and_(decisions.c.cycle_week == cyc, decisions.c.key == k, decisions.c.week == w)))
            else:
                c.execute(delete(decisions).where(decisions.c.cycle_week == cyc))
            c.execute(delete(runs).where(runs.c.cycle_week == cyc))
            c.execute(runs.insert(), [{
                "cycle_week": cyc, "run_id": run_id, "created_at": datetime.now(), "items": int(len(items_df)),
                "markets": int(items_df["market"].nunique()) if len(items_df) else 0, "item_weeks": len(fc_rows),
                "proposals": len(prop_rows),
                "learning_applied": int((ch["learn_scale"] < 0.999).sum()) if "learn_scale" in ch.columns and len(ch) else 0}])
        return {"proposals": len(prop_rows), "forecasts": len(fc_rows), "actuals": len(act_rows)}

    def sync_decisions(self, cycle: date, decided: pd.DataFrame, state_path) -> int:
        """Incremental version of record_decisions: only rows that changed since the last call are written
        (state kept in `state_path`), so one click on a 500k-row week does not rewrite every decision."""
        import json
        from pathlib import Path
        sp = Path(state_path)
        old = json.loads(sp.read_text()) if sp.exists() else None
        if old is None:                                        # first sync for this run: write everything
            n = self.record_decisions(cycle, decided)
            sp.write_text(json.dumps(self._state(decided)))
            return n
        cyc = pd.Timestamp(cycle).date()
        new = self._state(decided)
        changed = [rid for rid, v in new.items() if old.get(rid) != v]
        gone = [rid for rid in old if rid not in new]
        if changed:
            sub = decided[decided["row_id"].isin(set(changed))] if "row_id" in decided.columns else decided
            rows = self._decision_rows(cyc, sub)
            with self.engine.begin() as c:
                self._upsert(c, decisions, rows, ["cycle_week", "key", "week"])
        if gone:
            with self.engine.begin() as c:
                for rid in gone:
                    k, w = rid.rsplit("|", 1)
                    c.execute(delete(decisions).where(and_(decisions.c.cycle_week == cyc, decisions.c.key == k,
                                                           decisions.c.week == pd.Timestamp(w).date())))
        sp.write_text(json.dumps(new))
        return len(changed) + len(gone)

    @staticmethod
    def _state(decided: pd.DataFrame) -> dict:
        if decided is None or decided.empty:
            return {}
        return {rid: [d, None if f != f else round(float(f), 2)]
                for rid, d, f in zip(decided["row_id"], decided["decision"], decided["final_t7"])}

    def _decision_rows(self, cyc: date, decided: pd.DataFrame) -> list[dict]:
        rows = []
        for r in decided.itertuples(index=False):
            label = {"Approve": "approved", "Edit": "edited", "Reject": "rejected"}.get(r.decision)
            if not label:
                continue
            rows.append({"cycle_week": cyc, "key": r.key, "week": pd.Timestamp(r.week).date(), "market": r.market,
                         "item": str(r.item), "category": str(getattr(r, "pim_class", "") or ""), "decision": label,
                         "proposed_t7": _f(r.proposed_t7), "final_t7": _f(r.final_t7), "existing_t7": _f(r.existing_t7),
                         "decided_at": datetime.now()})
        return rows

    def record_decisions(self, cycle: date, decided: pd.DataFrame) -> int:
        """Replace the cycle's decisions with the current state. `decided`: decisions_frame() rows with a decision."""
        cyc = pd.Timestamp(cycle).date()
        rows = []
        for r in decided.itertuples(index=False):
            label = {"Approve": "approved", "Edit": "edited", "Reject": "rejected"}.get(r.decision)
            if not label:
                continue
            rows.append({"cycle_week": cyc, "key": r.key, "week": pd.Timestamp(r.week).date(), "market": r.market,
                         "item": str(r.item), "category": str(getattr(r, "pim_class", "") or ""), "decision": label,
                         "proposed_t7": _f(r.proposed_t7), "final_t7": _f(r.final_t7), "existing_t7": _f(r.existing_t7),
                         "decided_at": datetime.now()})
        with self.engine.begin() as c:
            c.execute(delete(decisions).where(decisions.c.cycle_week == cyc))
            self._insert(c, decisions, rows)
        return len(rows)

    # ------------------------------------------------------------ reading
    def query(self, sql: str, **params) -> pd.DataFrame:
        if self.engine.dialect.name == "sqlite":               # SQLite keeps dates as ISO text
            params = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in params.items()}
        with self.engine.connect() as c:
            return pd.read_sql(text(sql), c, params=params)

    def coverage(self) -> pd.DataFrame:
        """Per weekly run: items, markets, the forecast weeks it proposed for, and how many of those already have actuals."""
        return self.query("""
            SELECT r.cycle_week, r.items, r.markets, r.proposals,
                   MIN(p.week) AS first_week, MAX(p.week) AS last_week,
                   SUM(CASE WHEN a.actual IS NOT NULL THEN 1 ELSE 0 END) AS with_actuals
            FROM runs r LEFT JOIN proposals p ON p.cycle_week = r.cycle_week
            LEFT JOIN actuals a ON a.key = p.key AND a.week = p.week
            GROUP BY r.cycle_week, r.items, r.markets, r.proposals ORDER BY r.cycle_week""")

    def reset(self) -> None:
        """Empty every table (test data out, real data in). The tables themselves stay."""
        with self.engine.begin() as c:
            for t in (decisions, proposals, forecasts, actuals, runs):
                c.execute(delete(t))

    def cycles(self) -> list[date]:
        with self.engine.connect() as c:
            return [pd.Timestamp(r[0]).date() for r in c.execute(select(runs.c.cycle_week).order_by(runs.c.cycle_week))]

    def counts(self) -> dict:
        with self.engine.connect() as c:
            return {t.name: int(c.execute(select(func.count()).select_from(t)).scalar() or 0)
                    for t in (runs, proposals, decisions, forecasts, actuals)}

    # Scored proposals: each proposal joined to the actual that arrived later and to the planner's decision.
    #   system  = the Blue Yonder Total when the agent ran
    #   agent   = system - existing Type 7 + proposed Type 7
    #   final   = what was loaded: approved/edited value, else the system forecast
    _SCORED = """
        SELECT p.cycle_week, p.key, p.week, p.market, p.item, p.category, p.confidence, p.reasons, p.events,
               p.current_total AS system_fc,
               p.current_total - COALESCE(p.existing_t7, 0) + p.proposed_t7 AS agent_fc,
               CASE WHEN d.decision IN ('approved', 'edited')
                    THEN p.current_total - COALESCE(p.existing_t7, 0) + d.final_t7 ELSE p.current_total END AS final_fc,
               COALESCE(d.decision, 'undecided') AS decision, a.actual
        FROM proposals p
        JOIN actuals a ON a.key = p.key AND a.week = p.week
        LEFT JOIN decisions d ON d.cycle_week = p.cycle_week AND d.key = p.key AND d.week = p.week
        {where}
    """

    def _metrics_sql(self, group: list[str], where: str = "") -> str:
        g = ", ".join(group)
        sel = (g + ", ") if g else ""
        return f"""
        SELECT {sel}COUNT(*) AS item_weeks, COUNT(DISTINCT s.key) AS items,
               SUM(s.actual) AS actual,
               SUM(ABS(s.system_fc - s.actual)) AS abs_err_system,
               SUM(ABS(s.agent_fc - s.actual))  AS abs_err_agent,
               SUM(ABS(s.final_fc - s.actual))  AS abs_err_final,
               SUM(s.system_fc - s.actual) AS net_err_system,
               SUM(s.agent_fc - s.actual)  AS net_err_agent,
               SUM(s.final_fc - s.actual)  AS net_err_final,
               SUM(CASE WHEN s.decision IN ('approved','edited') THEN 1 ELSE 0 END) AS loaded
        FROM ({self._SCORED.format(where=where)}) s
        {"GROUP BY " + g if g else ""}
        {"ORDER BY " + g if g else ""}
        """

    @staticmethod
    def _finish(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        a = df["actual"].where(df["actual"] > 0)
        for arm in ("system", "agent", "final"):
            df[f"wape_{arm}"] = df[f"abs_err_{arm}"] / a
            df[f"bias_{arm}"] = df[f"net_err_{arm}"] / a
        df["gain_pts_agent"] = (df["wape_system"] - df["wape_agent"]) * 100
        df["gain_pts_final"] = (df["wape_system"] - df["wape_final"]) * 100
        return df

    @staticmethod
    def _where(alias: str, since, until) -> tuple[str, dict]:
        conds, params = [], {}
        if since:
            conds.append(f"{alias}.cycle_week >= :since")
            params["since"] = since
        if until:
            conds.append(f"{alias}.cycle_week < :until")
            params["until"] = until
        return ("WHERE " + " AND ".join(conds)) if conds else "", params

    def track_record(self, by: list[str] | None = None, since: date | None = None, until: date | None = None) -> pd.DataFrame:
        """WAPE / bias of the system forecast, the agent's proposals and what was loaded, grouped as asked
        (any of cycle_week, week, market, category, confidence, decision)."""
        where, params = self._where("p", since, until)
        sql = self._metrics_sql([f"s.{c}" for c in (by or [])], where)
        df = self.query(sql, **params)
        df.columns = [c.split(".")[-1] for c in df.columns]
        return self._finish(df)

    def decision_patterns(self, by: list[str] | None = None, since: date | None = None, until: date | None = None) -> pd.DataFrame:
        """Approval / edit / reject counts and how much planners kept of the ENGINE's change (before any learning
        scale), per segment. Measuring against the engine's own value keeps the learning loop from compounding."""
        g = [f"p.{c}" for c in (by or [])]
        gs = ", ".join(g)
        where, params = self._where("p", since, until)
        sql = f"""
        SELECT {gs + ', ' if gs else ''}COUNT(*) AS proposed,
               SUM(CASE WHEN d.decision = 'approved' THEN 1 ELSE 0 END) AS approved,
               SUM(CASE WHEN d.decision = 'edited' THEN 1 ELSE 0 END) AS edited,
               SUM(CASE WHEN d.decision = 'rejected' THEN 1 ELSE 0 END) AS rejected,
               SUM(CASE WHEN d.decision IN ('approved','edited') THEN ABS(COALESCE(p.engine_t7, p.proposed_t7) - COALESCE(p.existing_t7,0)) ELSE 0 END) AS accepted_prop_abs,
               SUM(CASE WHEN d.decision IN ('approved','edited') THEN
                        CASE WHEN (d.final_t7 - COALESCE(p.existing_t7,0)) * (COALESCE(p.engine_t7, p.proposed_t7) - COALESCE(p.existing_t7,0)) > 0
                             THEN ABS(d.final_t7 - COALESCE(p.existing_t7,0)) ELSE 0 END ELSE 0 END) AS accepted_final_abs,
               SUM(CASE WHEN d.decision = 'edited' THEN d.final_t7 - p.proposed_t7 ELSE 0 END) AS edit_delta_sum
        FROM proposals p LEFT JOIN decisions d ON d.cycle_week = p.cycle_week AND d.key = p.key AND d.week = p.week
        {where}
        {"GROUP BY " + gs if gs else ""}
        """
        df = self.query(sql, **params)
        df.columns = [c.split(".")[-1] for c in df.columns]
        if df.empty:
            return df
        dec = df["approved"] + df["edited"] + df["rejected"]
        df["decided"] = dec
        df["approval_rate"] = ((df["approved"] + df["edited"]) / dec.where(dec > 0))
        df["kept_share"] = df["accepted_final_abs"] / df["accepted_prop_abs"].where(df["accepted_prop_abs"] > 0)
        return df

    def system_bias(self, by: list[str] | None = None, since: date | None = None, until: date | None = None) -> pd.DataFrame:
        """Bias and WAPE of the plain Blue Yonder forecast for ALL items (not only proposals), per segment."""
        g = [f"f.{c}" for c in (by or [])]
        gs = ", ".join(g)
        where, params = self._where("f", since, until)
        sql = f"""
        SELECT {gs + ', ' if gs else ''}COUNT(*) AS item_weeks, SUM(a.actual) AS actual,
               SUM(f.total - a.actual) AS net_err, SUM(ABS(f.total - a.actual)) AS abs_err,
               SUM(CASE WHEN f.total > a.actual THEN 1 ELSE 0 END) AS over_weeks,
               SUM(CASE WHEN f.total < a.actual THEN 1 ELSE 0 END) AS under_weeks
        FROM forecasts f JOIN actuals a ON a.key = f.key AND a.week = f.week
        {where}
        {"GROUP BY " + gs if gs else ""}
        """
        df = self.query(sql, **params)
        df.columns = [c.split(".")[-1] for c in df.columns]
        if df.empty:
            return df
        a = df["actual"].where(df["actual"] > 0)
        df["bias"], df["wape"] = df["net_err"] / a, df["abs_err"] / a
        return df


# ====================================================================== the weekly learning loop
@dataclass
class Learning:
    segment: tuple                  # e.g. ("D3230", "DAIRY")
    decided: int
    approval_rate: float | None
    kept_share: float | None
    scored: int
    gain_pts: float | None
    system_bias: float | None
    scale: float
    downgrade: bool
    why: str


def compute_learnings(db: TrackDB, cycle: date, cfg) -> dict[tuple, Learning]:
    """Per segment (market + category by default), from the cycles BEFORE this one:
         approval rate and how much of the proposed change planners kept  -> scale new proposals the same way
         whether the agent beat the plain forecast once actuals came in    -> shrink harder where it hurt
    A segment needs `min_history_rows` decided (or scored) item-weeks before any of this applies."""
    seg = list(getattr(cfg, "segment", ["market", "category"]))
    since = (pd.Timestamp(cycle) - pd.Timedelta(weeks=int(getattr(cfg, "lookback_weeks", 12)))).date()
    until = pd.Timestamp(cycle).date()                          # only cycles BEFORE this one teach anything
    pats = db.decision_patterns(seg, since, until)
    tr = db.track_record(seg, since, until)
    sb = db.system_bias(seg, since, until)
    out: dict[tuple, Learning] = {}
    min_rows = int(getattr(cfg, "min_history_rows", 20))
    lo, hi = float(getattr(cfg, "min_scale", 0.5)), float(getattr(cfg, "max_scale", 1.0))
    hurt_pts, hurt_scale = float(getattr(cfg, "hurt_gain_pts", -1.0)), float(getattr(cfg, "hurt_scale", 0.5))
    dg = float(getattr(cfg, "downgrade_confidence_below_approval", 0.4))
    idx = lambda df: {tuple(r[c] for c in seg): r for _, r in df.iterrows()} if len(df) else {}
    P, T, S = idx(pats), idx(tr), idx(sb)
    for k in set(P) | set(T):
        p, t, s = P.get(k), T.get(k), S.get(k)
        decided = int(p["decided"]) if p is not None else 0
        ar = float(p["approval_rate"]) if p is not None and p["approval_rate"] == p["approval_rate"] else None
        ks = float(p["kept_share"]) if p is not None and p["kept_share"] == p["kept_share"] else None
        scored = int(t["item_weeks"]) if t is not None else 0
        gain = float(t["gain_pts_agent"]) if t is not None and t["gain_pts_agent"] == t["gain_pts_agent"] else None
        bias = float(s["bias"]) if s is not None and s["bias"] == s["bias"] else None
        scale, why, down = 1.0, [], False
        if decided >= min_rows and ar is not None:
            accepted = ar * (ks if ks is not None else 1.0)
            scale = min(hi, max(lo, accepted))
            why.append(f"planners accepted {ar:.0%} of {decided} proposals and kept {ks if ks is not None else 1:.0%} of the change")
            if ar < dg:
                down = True
                why.append("low approval: confidence lowered one step")
        if scored >= min_rows and gain is not None and gain < hurt_pts:
            scale = min(scale, hurt_scale)
            why.append(f"the agent's changes made this segment worse by {abs(gain):.1f} WAPE points over {scored} item-weeks")
        out[k] = Learning(k, decided, ar, ks, scored, gain, bias, round(scale, 3), down, "; ".join(why))
    return out


def apply_learnings(results, learnings: dict[tuple, Learning], cfg, policy, seg_of) -> int:
    """Scale each changed week's move by its segment's learned factor. Returns how many item-weeks changed.
    The engine's own value is kept on the week (engine_t7) so the track record can tell the two apart."""
    min_abs = float(getattr(policy.guardrails, "min_abs_t7", 0.5))
    nd = int(getattr(policy.guardrails, "round_decimals", 2))
    order = ["HIGH", "MED", "LOW"]
    touched = 0
    for r in results:
        lrn = learnings.get(seg_of(r))
        for w in r.weeks:
            w.engine_t7 = w.proposed_t7
            w.learn_scale = 1.0
        if lrn is None:
            continue
        if lrn.downgrade and r.confidence in order[:-1]:
            r.confidence = order[order.index(r.confidence) + 1]
            r.flags.append("LEARN_LOW_APPROVAL")
        if lrn.scale >= 0.999:
            continue
        for w in r.weeks:
            if not w.changed:
                continue
            move = (w.proposed_t7 - w.existing_t7) * lrn.scale
            new_t7 = round(w.existing_t7 + move, nd)
            if abs(new_t7 - w.existing_t7) < min_abs:
                new_t7 = w.existing_t7
            w.proposed_t7 = new_t7
            w.new_total = round(w.base_wo7 + new_t7, nd)
            w.learn_scale = lrn.scale
            w.reasons = list(w.reasons) + [f"LEARNED:x{lrn.scale:.2f}"]
            touched += 1
        if touched and not r.changed_weeks:
            r.status = "NO_CHANGE"
    return touched


def learnings_frame(learnings: dict[tuple, Learning], seg: Iterable[str]) -> pd.DataFrame:
    seg = list(seg)
    rows = [{**dict(zip(seg, l.segment)), "decided": l.decided, "approval_rate": l.approval_rate, "kept_share": l.kept_share,
             "scored_item_weeks": l.scored, "agent_gain_pts": l.gain_pts, "system_bias": l.system_bias,
             "scale": l.scale, "confidence_downgrade": l.downgrade, "why": l.why} for l in learnings.values()]
    cols = seg + ["decided", "approval_rate", "kept_share", "scored_item_weeks", "agent_gain_pts", "system_bias", "scale",
                  "confidence_downgrade", "why"]
    return pd.DataFrame(rows, columns=cols)

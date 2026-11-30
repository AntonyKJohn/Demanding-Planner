"""Multi-week simulation: run several weekly cycles on a synthetic world, optionally with planners
approving proposals (pilot mode), then track outcomes. Used by tests and `override-agent demo-history`."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from openpyxl import load_workbook

from .outcomes import OutcomeResult, track_outcomes
from .outputs import finalize_decisions
from .pipeline import run_cycle
from .synthetic import DemoWorld

DEFAULT_CYCLES = [date(2026, 10, 25) + timedelta(weeks=k) for k in range(8)]      # 10/25 .. 12/13


def auto_decide(workbook: Path, edit_every: int = 7) -> None:
    """A deterministic stand-in for planners: approve HIGH/MED, reject LOW, shade every Nth approved value by 20%."""
    wb = load_workbook(workbook)
    ws = wb["Proposals"]
    n = 0
    for r in range(2, ws.max_row + 1):
        conf, prop = ws.cell(row=r, column=10).value, ws.cell(row=r, column=7).value
        if conf is None or prop is None:
            continue
        if conf == "LOW":
            ws.cell(row=r, column=14, value="Reject")
        elif conf in ("HIGH", "MED"):
            n += 1
            if n % edit_every == 0:
                ws.cell(row=r, column=14, value="Edit")
                ws.cell(row=r, column=15, value=round(float(prop) * 0.8, 2))
            else:
                ws.cell(row=r, column=14, value="Approve")
    wb.save(workbook)


def simulate(out_dir: str | Path, cycles: list[date] | None = None, mode: str = "shadow", n_items: int = 150,
             seed: int = 7, policy_overrides: dict | None = None, world_kwargs: dict | None = None) -> tuple[DemoWorld, OutcomeResult, Path]:
    """mode: 'shadow' (proposals never loaded) or 'pilot' (planners approve, values appear in later exports)."""
    out = Path(out_dir)
    cycles = cycles or DEFAULT_CYCLES
    world = DemoWorld(n_items, seed, **(world_kwargs or {}))
    ledger = out / "ledger" / "overrides_ledger.csv"
    agent_t7: dict = {}
    for cw in cycles:
        paths = world.cycle_files(out / "inputs", cw, agent_t7)
        ro = run_cycle(paths["item"], paths["by"], out / "outputs", policy_overrides=policy_overrides,
                       ledger_path=ledger, snapshot_dir=out / "data" / "raw")
        if mode == "pilot" and ro.workbook:
            auto_decide(ro.workbook)
            decided, _ = finalize_decisions(ro.workbook, ledger, out / "outputs" / f"{cw:%Y-%m-%d}" / "by_upload_type7.csv",
                                            today=cw + timedelta(days=3))
            for r in decided.itertuples():
                if r.decision in ("approve", "edit"):
                    agent_t7[(r.key.split("|")[1], r.week)] = r.t7_value
    res = track_outcomes(out / "outputs", ledger)
    return world, res, ledger

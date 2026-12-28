from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "reports" / "agent_execution_log.json"


class AgentState(TypedDict, total=False):
    run_id: str
    forecast_ok: bool
    alerts_ok: bool
    report_ok: bool
    drift_ok: bool
    drift_status: str
    steps: list[dict[str, Any]]
    error: str


def _run_script(rel_path: str) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(ROOT / rel_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    out = (proc.stdout or proc.stderr or "").strip()
    return proc.returncode == 0, elapsed, out


def forecast_node(state: AgentState) -> AgentState:
    ok, sec, out = _run_script("src/agents/forecast_agent.py")
    steps = list(state.get("steps", []))
    steps.append({"node": "forecast_agent", "ok": ok, "seconds": sec, "output": out})
    return {"forecast_ok": ok, "steps": steps, "error": "" if ok else out}


def alert_node(state: AgentState) -> AgentState:
    ok, sec, out = _run_script("src/agents/alert_agent.py")
    steps = list(state.get("steps", []))
    steps.append({"node": "alert_agent", "ok": ok, "seconds": sec, "output": out})
    return {"alerts_ok": ok, "steps": steps, "error": "" if ok else out}


def report_node(state: AgentState) -> AgentState:
    ok, sec, out = _run_script("src/agents/report_agent.py")
    steps = list(state.get("steps", []))
    steps.append({"node": "report_agent", "ok": ok, "seconds": sec, "output": out})
    return {"report_ok": ok, "steps": steps, "error": "" if ok else out}


def drift_node(state: AgentState) -> AgentState:
    ok, sec, out = _run_script("src/agents/drift_agent.py")
    drift_path = ROOT / "reports" / "drift_report.json"
    status = "UNKNOWN"
    if drift_path.exists():
        status = json.loads(drift_path.read_text(encoding="utf-8")).get("overall_status", "UNKNOWN")
    steps = list(state.get("steps", []))
    steps.append({"node": "drift_agent", "ok": ok, "seconds": sec, "output": out, "drift_status": status})
    return {"drift_ok": ok, "drift_status": status, "steps": steps, "error": "" if ok else out}


def _build_runner():
    try:
        from langgraph.graph import END, StateGraph  # type: ignore

        g = StateGraph(AgentState)
        g.add_node("forecast", forecast_node)
        g.add_node("alert", alert_node)
        g.add_node("report", report_node)
        g.add_node("drift", drift_node)
        g.set_entry_point("forecast")
        g.add_edge("forecast", "alert")
        g.add_edge("alert", "report")
        g.add_edge("report", "drift")
        g.add_edge("drift", END)
        compiled = g.compile()
        return "langgraph", lambda init: compiled.invoke(init)
    except Exception:
        def _seq(init: AgentState) -> AgentState:
            s = dict(init)
            for fn in (forecast_node, alert_node, report_node, drift_node):
                s.update(fn(s))
                if not s.get("error") == "":
                    break
            return s
        return "fallback_sequential", _seq


def main() -> None:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    engine, runner = _build_runner()
    final_state = runner({"run_id": run_id, "steps": [], "error": ""})

    payload = {
        "run_id": run_id,
        "engine": engine,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "success": all(
            bool(final_state.get(k))
            for k in ("forecast_ok", "alerts_ok", "report_ok", "drift_ok")
        ),
        "drift_status": final_state.get("drift_status", "UNKNOWN"),
        "steps": final_state.get("steps", []),
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Workflow done | engine={engine} | success={payload['success']} | drift={payload['drift_status']}")
    print(f"Log -> {LOG_PATH}")


if __name__ == "__main__":
    main()
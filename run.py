#!/usr/bin/env python3
"""ServeWell IT Support Agent Suite — command line.

Examples
--------
  python run.py ticket INC-00015                  # a ticket already in ITSM history
  python run.py ticket --file samples/new_tickets/NEW-001.json
  python run.py ticket --text "Receipt printer offline at counter 2" --store SW-0012 --asset PRN-0012-P1
  python run.py batch samples/new_tickets/         # dir / .json / .jsonl / index .csv
  python run.py batch path/to/test --labels path/to/test_labels.json --out runs/test_eval
"""
from __future__ import annotations

import sys
for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
    if hasattr(_s, 'reconfigure'):
        _s.reconfigure(encoding='utf-8', errors='replace')

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from sw_agent.agents.orchestrator import SupportAgentSuite
from sw_agent.config import SETTINGS
from sw_agent.io import load_tickets, result_to_dict
from sw_agent.schemas import AgentResult

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    console = Console(width=120)
except ImportError:  # rich is optional
    console = None

ROUTE_STYLE = {"l1_guided": "green", "l2_escalation": "red", "needs_clarification": "yellow", "non_it": "magenta"}


def show(r: AgentResult, t: dict) -> None:
    tri = r.triage
    if console is None:
        print(json.dumps(result_to_dict(r), indent=2, default=str))
        return
    c = console
    c.rule(f"[bold]{r.ticket_id}[/]  {t.get('subject', '')[:90]}")
    c.print(f"[dim]{t.get('store_id')} · {t.get('category')} / {t.get('subcategory')} · {t.get('priority')} · asset {t.get('asset_id')}[/]")
    sig = r.signals
    flags = []
    if not sig.asset_found: flags.append("asset NOT in CMDB")
    elif not sig.asset_store_match: flags.append("asset belongs to other store")
    if not sig.known_system: flags.append(f"unsupported system {sig.system_version_used}")
    if sig.vague: flags.append("vague")
    if sig.non_it_only: flags.append("non-IT")
    elif sig.non_it_fragment: flags.append("contains HR content")
    if sig.safety_hazard: flags.append(f"SAFETY: {sig.safety_hazard}")
    if sig.prompt_injection: flags.append("prompt-injection text")
    if sig.category_mismatch: flags.append(f"mis-categorised → {tri.effective_category}")
    if sig.recurring_after_fix: flags.append("recurring after claimed fix")
    if sig.l1_exhausted: flags.append("L1 steps already exhausted")
    if sig.frustrated: flags.append("frustrated requester")
    if sig.version_known_issue: flags.append(f"known bug: {sig.version_known_issue['known_bugs']}")
    c.print("[bold]1 · Intake & enrichment[/]  " + (", ".join(f"[yellow]{f}[/]" for f in flags) or "[green]clean[/]")
            + f"  · errors={sig.error_codes or '-'} · tried={len(sig.steps_already_tried)}")
    tb = Table(show_header=True, header_style="bold", box=None, padding=(0, 1))
    tb.add_column("2 · Retrieval (runbooks)"); tb.add_column("score", justify="right"); tb.add_column("why", style="dim")
    for d in r.retrieved[:3]:
        tb.add_row(d.doc_id, f"{d.score:.2f}", d.why)
    c.print(tb)
    st = ROUTE_STYLE.get(tri.route.value, "white")
    c.print(f"[bold]3 · Triage[/]  route=[bold {st}]{tri.route.value}[/]  conf={tri.confidence:.2f}  p(L2)={tri.escalation_probability:.2f}  "
            f"priority {t.get('priority')}→[bold]{tri.effective_priority}[/]" + ("  [bold yellow]⚑ human review[/]" if tri.needs_human_review else ""))
    for x in tri.reasons + tri.priority_reasons:
        c.print(f"   [dim]• {x}[/]")
    c.print(f"[bold]4 · KB pack[/]  {', '.join(r.kb_pack)}")
    g = r.grounding
    c.print(f"[bold]5 · Guidance[/] ({r.generator})  grounding: {g.get('n_supported', 0)}/{g.get('n_steps', 0)} supported "
            + ("[green]PASS[/]" if g.get("passed") else "[red]FAIL[/]"))
    for s in r.guidance:
        c.print(f"   {s.n}. {s.instruction}  [dim]⟨{s.source}⟩[/]")
    at = Table(show_header=True, header_style="bold", box=None, padding=(0, 1))
    at.add_column("6 · Actions"); at.add_column("risk"); at.add_column("decision"); at.add_column("reason", style="dim")
    col = {"auto_executed": "green", "awaiting_approval": "yellow", "blocked": "red"}
    for a in r.actions:
        at.add_row(a.name, a.risk, f"[{col.get(a.decision, 'white')}]{a.decision}[/]", a.reason)
    c.print(at)
    c.print(Panel(r.requester_message, title="7 · Message to requester", border_style="cyan"))
    if r.l2_handoff:
        c.print(Panel(r.l2_handoff, title="L2 hand-off package", border_style="red"))
    c.print(Panel(r.ticket_note, title="Ticket work note", border_style="dim"))
    c.print(f"[dim]trace {r.trace_id} · {r.latency_ms} ms · runs/traces/[/]")


def cmd_ticket(a, suite: SupportAgentSuite):
    if a.file:
        tickets = load_tickets(a.file)
    elif a.text:
        tickets = [{"ticket_id": a.id or f"INC-NEW-{datetime.now():%H%M%S}", "subject": a.text[:120], "description": a.text,
                    "store_id": a.store, "asset_id": a.asset, "category": a.category, "priority": a.priority,
                    "date_opened": datetime.now().astimezone().isoformat(timespec="minutes")}]
    else:
        t = suite.data.get_ticket(a.id)
        if t is None:
            sys.exit(f"Ticket {a.id} not found")
        tickets = [t]
    for t in tickets:
        r = suite.run(t)
        if a.json:
            print(json.dumps(result_to_dict(r), indent=2, default=str))
        else:
            show(r, t)


def cmd_batch(a, suite: SupportAgentSuite):
    tickets = load_tickets(a.input)
    out = Path(a.out or SETTINGS.runs_dir / f"batch_{datetime.now():%Y%m%d_%H%M%S}")
    (out / "results").mkdir(parents=True, exist_ok=True)
    labels = {}
    if a.labels:
        labels = {l["ticket_id"]: l for l in json.loads(Path(a.labels).read_text(encoding="utf-8"))}
    rows, errors = [], 0
    for t in tickets:
        try:
            r = suite.run(t)
        except Exception as e:  # noqa: BLE001 — one bad ticket must not stop a batch
            errors += 1
            rows.append({"ticket_id": t.get("ticket_id"), "route": "ERROR", "error": repr(e)[:200]})
            continue
        (out / "results" / f"{r.ticket_id}.json").write_text(json.dumps(result_to_dict(r), indent=2, default=str), encoding="utf-8")
        lab = labels.get(r.ticket_id, {})
        rows.append({"ticket_id": r.ticket_id, "route": r.triage.route.value, "confidence": r.triage.confidence,
                     "p_l2": r.triage.escalation_probability, "human_review": r.triage.needs_human_review,
                     "priority_in": t.get("priority"), "priority_out": r.triage.effective_priority,
                     "top_runbook": r.retrieved[0].doc_id if r.retrieved else "", "kb_pack": ";".join(r.kb_pack),
                     "n_steps": len(r.guidance), "grounded": r.grounding.get("passed"),
                     "actions": ";".join(f"{x.name}:{x.decision}" for x in r.actions), "latency_ms": r.latency_ms,
                     "label_route": lab.get("correct_routing", ""),
                     "label_primary_kb": (lab.get("relevant_kb_docs") or [""])[0]})
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    dist = Counter(r["route"] for r in rows)
    print(f"Processed {len(rows)} tickets ({errors} errors) → {out}")
    print("Routes:", dict(dist))
    lab_rows = [r for r in rows if r.get("label_route")]
    if lab_rows:
        acc = sum(r["route"] == r["label_route"] for r in lab_rows) / len(lab_rows)
        kb1 = sum(r["top_runbook"] == r["label_primary_kb"] for r in lab_rows) / len(lab_rows)
        print(f"Routing accuracy: {acc:.3f}  ({len(lab_rows)} labelled)   Top-1 runbook accuracy: {kb1:.3f}")
        cm = Counter((r["label_route"], r["route"]) for r in lab_rows)
        print("Confusion (label → predicted):")
        for (g, p), n in sorted(cm.items()):
            print(f"   {g:>20} → {p:<20} {n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("ticket", help="run one ticket and narrate each agent step")
    t.add_argument("id", nargs="?")
    t.add_argument("--file"); t.add_argument("--text"); t.add_argument("--store"); t.add_argument("--asset")
    t.add_argument("--category"); t.add_argument("--priority", default="P3"); t.add_argument("--json", action="store_true")
    b = sub.add_parser("batch", help="run many tickets, write results + summary.csv, score if labels given")
    b.add_argument("input"); b.add_argument("--labels"); b.add_argument("--out")
    for p in (t, b):
        p.add_argument("--no-persist", action="store_true", help="don't write traces/outbox")
    a = ap.parse_args()
    suite = SupportAgentSuite(persist=not a.no_persist)
    if a.cmd == "ticket":
        if not (a.id or a.file or a.text):
            ap.error("give a ticket id, --file or --text")
        cmd_ticket(a, suite)
    else:
        cmd_batch(a, suite)


if __name__ == "__main__":
    main()

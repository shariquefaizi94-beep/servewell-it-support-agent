"""Simulated ITSM / automation tool endpoints + the action policy that gates them.

The agent *proposes* actions; ``ActionPolicy`` decides whether each one is
auto-executed, held for human approval, or blocked.  Nothing reaches the
(simulated) ServiceNow/automation layer without passing the policy, and every
decision is written to the audit trace.  The autonomy line is drawn here in
code — not in a prompt — so it cannot be talked around by ticket content.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from ..config import SETTINGS
from ..schemas import ProposedAction, Route, Signals, Ticket, TriageDecision

# --------------------------------------------------------------------------
# Action catalogue.  risk: low = reversible & informational,
# medium = changes device state but is pre-approved by ServeWell IT,
# high = can take a store (partly) offline → always needs a human.
# --------------------------------------------------------------------------
CATALOGUE: dict[str, dict] = {
    "post_work_note":          {"risk": "low",    "targets_asset": False},
    "reply_to_requester":      {"risk": "low",    "targets_asset": False},
    "attach_kb_articles":      {"risk": "low",    "targets_asset": False},
    "update_category":         {"risk": "low",    "targets_asset": False},
    "raise_priority":          {"risk": "low",    "targets_asset": False},
    "request_clarification":   {"risk": "low",    "targets_asset": False},
    "escalate_to_l2":          {"risk": "low",    "targets_asset": False},
    "page_oncall":             {"risk": "low",    "targets_asset": False},
    "redirect_non_it":         {"risk": "low",    "targets_asset": False},
    "run_remote_diagnostics":  {"risk": "low",    "targets_asset": True},   # read-only ping/SNMP/log pull
    "restart_print_spooler":   {"risk": "medium", "targets_asset": True},
    "remote_pos_service_restart": {"risk": "medium", "targets_asset": True, "needs_store_ok": True},
    "expand_dhcp_pool":        {"risk": "medium", "targets_asset": True},
    "send_aggregator_reauth_link": {"risk": "low", "targets_asset": False},
    "router_remote_reboot":    {"risk": "high",   "targets_asset": True},
    "close_ticket":            {"risk": "high",   "targets_asset": False},
}


class ActionPolicy:
    """Deterministic, versioned autonomy policy."""

    version = SETTINGS.policy_version

    def decide(self, a: ProposedAction, ticket: Ticket, sig: Signals, tri: TriageDecision) -> ProposedAction:
        spec = CATALOGUE.get(a.name)
        if spec is None:
            a.decision, a.reason = "blocked", "Action not in approved catalogue"
            return a
        a.risk = spec["risk"]
        if a.name == "close_ticket":
            a.decision, a.reason = "blocked", "Agent may never close a ticket; requester must confirm fix"
            return a
        if tri.route == Route.NON_IT and a.name not in {"redirect_non_it", "post_work_note", "reply_to_requester"}:
            a.decision, a.reason = "blocked", "Non-IT request — no IT actions permitted"
            return a
        if spec["targets_asset"]:
            if not a.params.get("asset_id"):
                a.decision, a.reason = "blocked", "No target asset identified — ask the store which device"
                return a
            if not (sig.asset_found and sig.asset_store_match):
                a.decision, a.reason = "blocked", "Target asset not verified in CMDB for this store"
                return a
            if sig.prompt_injection:
                a.decision, a.reason = "blocked", "Ticket text contains instruction-like content; device actions disabled"
                return a
        if spec["risk"] == "high":
            a.decision, a.reason = "awaiting_approval", "High-risk action: requires L1/L2 engineer approval"
            return a
        if spec.get("needs_store_ok"):
            a.decision, a.reason = "awaiting_approval", "Needs store confirmation that no transaction is in progress"
            return a
        if spec["risk"] == "medium" and tri.needs_human_review:
            a.decision, a.reason = "awaiting_approval", "Routing confidence is low; human must confirm before device changes"
            return a
        if spec["risk"] == "medium" and tri.route == Route.L2_ESCALATION:
            a.decision, a.reason = "awaiting_approval", "Ticket is with L2 — offered as one-click fix for the L2 engineer"
            return a
        a.decision, a.reason = "auto_executed", f"{spec['risk']}-risk, pre-approved, preconditions met"
        return a


class ITSMClient:
    """Stand-in for ServiceNow/JSM + automation APIs.  Writes to an outbox file
    so the demo can show exactly what would have been sent."""

    def __init__(self, runs_dir: Path | None = None, persist: bool = True):
        self.persist = persist
        self.outbox = Path(runs_dir or SETTINGS.runs_dir) / "itsm_outbox.jsonl"

    def execute(self, ticket_id: str, action: ProposedAction) -> dict:
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "ticket_id": ticket_id, **asdict(action)}
        if action.decision == "auto_executed":
            rec["result"] = _simulate(action)
        if self.persist:
            self.outbox.parent.mkdir(parents=True, exist_ok=True)
            with open(self.outbox, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return rec


def _simulate(a: ProposedAction) -> dict:
    """Deterministic fake results so demos are reproducible."""
    n = a.name
    if n == "run_remote_diagnostics":
        return {"reachable": True, "last_heartbeat_min": 3, "note": "simulated read-only probe"}
    if n == "restart_print_spooler":
        return {"status": "spooler restarted", "queue_cleared": True}
    if n == "expand_dhcp_pool":
        return {"status": "pool expanded", "new_range": "192.168.1.50-192.168.1.200"}
    if n == "escalate_to_l2":
        return {"status": "Escalated", "queue": "L2 Support", "email": "it-l2@servewell.in"}
    if n == "page_oncall":
        return {"paged": "oncall@servewell.in"}
    return {"status": "ok"}

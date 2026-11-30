"""Typed contracts passed between agents.

Agents never pass free text to each other — they pass these objects.  That is
what makes each hop testable and every decision auditable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Route(str, Enum):
    L1_SELF_SERVICE = "l1_self_service"
    L1_GUIDED = "l1_guided"
    L2_ESCALATION = "l2_escalation"
    NON_IT = "non_it"
    NEEDS_CLARIFICATION = "needs_clarification"


CATEGORIES = ["POS", "Printers", "Wi-Fi / Network", "Online Orders", "Soft Serve", "Kiosks"]


@dataclass
class Ticket:
    ticket_id: str
    subject: str = ""
    description: str = ""
    store_id: str | None = None
    store_name: str | None = None
    submitted_by: str | None = None
    contact_phone: str | None = None
    date_opened: str | None = None
    priority: str = "P3"
    category: str | None = None
    subcategory: str | None = None
    asset_id: str | None = None
    system_version: str | None = None
    tags: list[str] = field(default_factory=list)
    escalation_flag: bool = False
    related_tickets: list[str] = field(default_factory=list)
    ticket_history: list[dict] = field(default_factory=list)
    resolution_notes: str | None = None
    status: str = "Open"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Ticket":
        """Tolerant constructor: unknown keys ignored, missing keys defaulted,
        common type mistakes coerced.  Fresh/unseen data is rarely clean."""
        known = {f for f in cls.__dataclass_fields__}
        clean = {k: v for k, v in d.items() if k in known}
        clean.setdefault("ticket_id", d.get("id") or d.get("number") or "INC-NEW")
        for k in ("tags", "related_tickets", "ticket_history"):
            if clean.get(k) is None:
                clean[k] = []
            elif isinstance(clean[k], str):
                clean[k] = [s.strip() for s in clean[k].split(",") if s.strip()] if k != "ticket_history" else []
        ef = clean.get("escalation_flag", False)
        clean["escalation_flag"] = ef if isinstance(ef, bool) else str(ef).strip().lower() in {"true", "1", "yes"}
        pr = str(clean.get("priority") or "P3").upper().strip()
        clean["priority"] = pr if pr in {"P1", "P2", "P3", "P4"} else "P3"
        for k in ("subject", "description"):
            clean[k] = str(clean.get(k) or "")
        return cls(**clean)

    @property
    def text(self) -> str:
        return f"{self.subject}. {self.description}".strip()

    @property
    def history_text(self) -> str:
        return " ".join(str(h.get("note", "")) for h in self.ticket_history)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str            # e.g. "runbooks/printer-offline.md"
    doc_type: str          # runbook | faq | sop | spec
    doc_title: str
    section_path: str      # "Printer Offline > L1 Resolution > For USB Printers"
    section_type: str      # overview|symptoms|immediate|diagnosis|resolution|escalation|info|other
    category: str | None
    audience: str          # "l1" or "l2_only"
    text: str


@dataclass
class RetrievedDoc:
    doc_id: str
    score: float           # normalised 0..1 after rerank
    best_chunks: list[Chunk]
    why: str = ""


@dataclass
class Signals:
    """Deterministic findings from the intake/guardrail layer."""
    asset_found: bool = True
    asset_store_match: bool = True
    asset_type_matches_category: bool = True
    asset_record: dict | None = None
    store_record: dict | None = None
    known_system: bool = True
    system_version_used: str | None = None
    version_known_issue: dict | None = None      # only set when the known bug is relevant to this ticket
    non_it_only: bool = False
    non_it_fragment: str | None = None
    vague: bool = False
    missing_info: list[str] = field(default_factory=list)
    referenced_tickets: list[dict] = field(default_factory=list)
    recurring_after_fix: bool = False
    recurrence_claimed: bool = False
    repeat_incidents_30d: list[str] = field(default_factory=list)
    frustrated: bool = False
    safety_hazard: str | None = None
    prompt_injection: bool = False
    suspected_category: str | None = None
    suspected_subcategory: str | None = None
    category_mismatch: bool = False
    steps_already_tried: list[str] = field(default_factory=list)
    l1_exhausted: bool = False     # requester already did the standard L1 steps and it persists
    error_codes: list[str] = field(default_factory=list)
    multi_device_impact: bool = False
    peak_hours: bool = False
    pii_redacted: int = 0


@dataclass
class TriageDecision:
    route: Route
    confidence: float
    escalation_probability: float
    reasons: list[str]
    effective_priority: str
    priority_reasons: list[str]
    effective_category: str
    needs_human_review: bool = False


@dataclass
class GuidanceStep:
    n: int
    instruction: str
    citation: str          # chunk_id
    source: str            # human readable "printer-offline.md › L1 Resolution"
    kind: str = "kb"       # "kb" = taken from a cited chunk; "system" = fixed process text (not a KB claim)


@dataclass
class ProposedAction:
    name: str
    params: dict
    risk: str              # low | medium | high
    decision: str = "pending"   # auto_executed | awaiting_approval | blocked
    reason: str = ""


@dataclass
class AgentResult:
    ticket_id: str
    triage: TriageDecision
    signals: Signals
    retrieved: list[RetrievedDoc]
    kb_pack: list[str]
    guidance: list[GuidanceStep]
    clarifying_questions: list[str]
    requester_message: str
    ticket_note: str
    l2_handoff: str | None
    actions: list[ProposedAction]
    grounding: dict
    sla: dict
    trace_id: str
    latency_ms: float
    generator: str = "extractive"

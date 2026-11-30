"""Supervisor / orchestrator — the IT Support Agent Suite as an explicit graph.

    ┌────────┐   ┌───────────┐   ┌────────┐   ┌───────────────────────────┐   ┌─────────────┐   ┌────────┐
    │ Intake │──▶│ Retrieve  │──▶│ Triage │──▶│ Resolve / Clarify /       │──▶│ Communicate │──▶│ Act    │
    │ enrich │   │ (KB, RAG) │   │ route  │   │ Hand-off / Redirect       │   │ 3 audiences │   │ policy │
    └────────┘   └───────────┘   └────────┘   └───────────────────────────┘   └─────────────┘   └────────┘
                                                         │ grounding check                         │ audit
                                                         ▼                                         ▼

A deterministic state machine, not an LLM "planner": for a regulated,
high-volume L1 flow the sequence is known; what varies is each node's
decision.  Fixed control flow makes every run reproducible, testable and
cheap, and keeps autonomy limits in code.  Each node is a separate agent
class with a typed contract so it can be lifted into LangGraph / Cortex
Agents / a queue worker without rewriting logic.
"""
from __future__ import annotations

import time

from ..config import SETTINGS
from ..llm import make_llm
from ..platform.audit import Tracer
from ..platform.data_service import DataService
from ..platform.itsm import ActionPolicy, ITSMClient
from ..retrieval.index import KBIndex, build_query
from ..retrieval.prior import KBUsagePrior
from ..schemas import AgentResult, ProposedAction, Route, Signals, Ticket, TriageDecision
from . import communicator as comms
from .intake import IntakeAgent
from .resolver import Resolver
from .triage import EscalationModel, TriageAgent

AUTOMATION_BY_RUNBOOK = {
    "printer-offline.md": ["restart_print_spooler"],
    "pos-printer-integration.md": ["restart_print_spooler"],
    "printer-driver-reinstall.md": ["restart_print_spooler"],
    "pos-screen-frozen.md": ["remote_pos_service_restart"],
    "pos-slow-performance.md": ["remote_pos_service_restart"],
    "network-router-offline.md": ["router_remote_reboot"],
    "online-orders-aggregator-disconnect.md": ["send_aggregator_reauth_link"],
}


class SupportAgentSuite:
    def __init__(self, data: DataService | None = None, index: KBIndex | None = None,
                 model: EscalationModel | None = None, prior: KBUsagePrior | None = None,
                 persist: bool = True, use_llm: bool = True):
        art = SETTINGS.artifacts_dir
        self.data = data or DataService()
        self.index = index or KBIndex.load_or_build()
        if model is None and (art / "router.pkl").exists():
            model = EscalationModel.load(art / "router.pkl")
        self.prior = prior if prior is not None else KBUsagePrior.load(art / "kb_prior.pkl")
        self.intake = IntakeAgent(self.data)
        self.triage = TriageAgent(model)
        self.resolver = Resolver(self.index, make_llm() if use_llm else None)
        self.policy = ActionPolicy()
        self.itsm = ITSMClient(persist=persist)
        self.persist = persist

    # ------------------------------------------------------------------
    def retrieve(self, t: Ticket, s: Signals):
        q = build_query(t.subject, t.description, t.subcategory, s.system_version_used)
        cat = s.suspected_category if s.category_mismatch else t.category
        prior = None
        if self.prior is not None:
            prior = self.prior(cat, s.suspected_subcategory if s.category_mismatch else t.subcategory)
        return q, self.index.rank_docs(q, cat, k=5, doc_prior=prior)

    def run(self, ticket: Ticket | dict) -> AgentResult:
        t0 = time.perf_counter()
        t = ticket if isinstance(ticket, Ticket) else Ticket.from_dict(ticket)
        tr = Tracer(t.ticket_id, persist=self.persist)
        tr.event("config", settings=SETTINGS.as_dict(), policy=self.policy.version,
                 embedder=self.index.embedder.name, router=getattr(self.triage.model, "meta", None))

        with tr.span("intake", ticket_id=t.ticket_id, category=t.category, asset=t.asset_id) as o:
            s = self.intake.run(t)
            o.update(asset_found=s.asset_found, asset_store_match=s.asset_store_match, known_system=s.known_system,
                     vague=s.vague, non_it_only=s.non_it_only, safety=s.safety_hazard, injection=s.prompt_injection,
                     category_mismatch=s.category_mismatch, refs=s.referenced_tickets, error_codes=s.error_codes)

        with tr.span("retrieve") as o:
            query, runbooks = self.retrieve(t, s)
            o.update(query=query[:300], top=[(r.doc_id, r.score, r.why) for r in runbooks[:3]])

        with tr.span("triage") as o:
            tri = self.triage.decide(t, s, runbooks)
            o.update(route=tri.route.value, p_l2=tri.escalation_probability, reasons=tri.reasons,
                     priority=tri.effective_priority, human_review=tri.needs_human_review)

        with tr.span("resolve") as o:
            steps, skipped, grounding, generator = self.resolver.compose(t, s, tri, runbooks, query)
            kb_pack = self.resolver.kb_pack(t, s, tri, runbooks)
            top_doc = runbooks[0].doc_id if runbooks else None
            questions = []
            if tri.route == Route.NEEDS_CLARIFICATION or (not s.asset_found and tri.route != Route.NON_IT):
                cands = [a for a in self.data.assets_for_store(t.store_id)
                         if not s.asset_found or a["asset_id"] != t.asset_id]
                questions = comms.clarifying_questions(t, s, self.resolver.info_to_collect(top_doc), cands)
            o.update(n_steps=len(steps), skipped=skipped, grounding=grounding, generator=generator, kb_pack=kb_pack)
            if not grounding.get("passed", True):
                # guardrail: never send ungrounded steps — degrade to hand-off
                tr.event("guardrail_block", reason="grounding failed", issues=grounding.get("issues"))
                steps = []
                tri.needs_human_review = True
                tri.reasons.append("Guidance failed grounding check — withheld, human review")

        sla = self.data.get_sla(tri.effective_priority, tri.effective_category if tri.effective_category in
                                {"POS", "Printers", "Wi-Fi / Network", "Online Orders", "Soft Serve", "Kiosks"} else "General")

        with tr.span("act") as o:
            actions = self._propose_actions(t, s, tri, top_doc, kb_pack)
            for a in actions:
                self.policy.decide(a, t, s, tri)
                self.itsm.execute(t.ticket_id, a)
            o.update(actions=[(a.name, a.decision, a.reason) for a in actions])

        with tr.span("communicate") as o:
            msg = comms.requester_message(t, s, tri, steps, questions, sla, skipped)
            handoff = None
            if tri.route == Route.L2_ESCALATION:
                handoff = comms.l2_handoff(t, s, tri, s.store_record, sla,
                                           self.resolver.escalation_criteria(top_doc) if top_doc else [])
            note = comms.ticket_note(t, s, tri, kb_pack, steps, grounding,
                                     [f"{a.name}:{a.decision}" for a in actions])
            o.update(chars=len(msg))

        tr.flush()
        return AgentResult(ticket_id=t.ticket_id, triage=tri, signals=s, retrieved=runbooks, kb_pack=kb_pack,
                           guidance=steps, clarifying_questions=questions, requester_message=msg, ticket_note=note,
                           l2_handoff=handoff, actions=actions, grounding=grounding, sla=sla, trace_id=tr.trace_id,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 1), generator=generator)

    # ------------------------------------------------------------------
    def _propose_actions(self, t: Ticket, s: Signals, tri: TriageDecision, top_doc: str | None,
                         kb_pack: list[str]) -> list[ProposedAction]:
        A = lambda n, **p: ProposedAction(name=n, params=p, risk="?")  # noqa: E731
        acts = [A("post_work_note"), A("reply_to_requester")]
        if tri.route == Route.NON_IT:
            return acts + [A("redirect_non_it", team="People Team / HR helpdesk")]
        acts.append(A("attach_kb_articles", docs=kb_pack))
        if s.category_mismatch:
            acts.append(A("update_category", new=tri.effective_category, old=t.category))
        if tri.effective_priority != t.priority and ["P1", "P2", "P3", "P4"].index(tri.effective_priority) < ["P1", "P2", "P3", "P4"].index(t.priority):
            acts.append(A("raise_priority", new=tri.effective_priority, reasons=tri.priority_reasons))
        if tri.route == Route.NEEDS_CLARIFICATION:
            acts.append(A("request_clarification"))
        if t.asset_id and tri.route in (Route.L1_GUIDED, Route.L2_ESCALATION, Route.NEEDS_CLARIFICATION):
            acts.append(A("run_remote_diagnostics", asset_id=t.asset_id))
        if tri.route == Route.L1_GUIDED and top_doc and t.asset_id:
            for n in AUTOMATION_BY_RUNBOOK.get(top_doc.split("/")[-1], []):
                acts.append(A(n, asset_id=t.asset_id))
        vk = s.version_known_issue or {}
        if tri.route in (Route.L1_GUIDED, Route.L2_ESCALATION) and "dhcp" in vk.get("known_bugs", "").lower():
            # known bug with a documented fix → offer the pre-approved remediation
            acts.append(A("expand_dhcp_pool", asset_id=t.asset_id, why=vk.get("known_bugs")))
        if tri.route == Route.L2_ESCALATION:
            acts.append(A("escalate_to_l2", queue="L2 Support"))
            if tri.effective_priority == "P1":
                acts.append(A("page_oncall"))
        if s.prompt_injection and "close" in t.text.lower():
            acts.append(A("close_ticket"))  # requested by ticket text → shown as blocked by policy
        return acts

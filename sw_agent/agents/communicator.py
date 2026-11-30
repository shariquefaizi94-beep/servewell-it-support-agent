"""Communication agent: one decision, three audiences.

* **Requester message** — plain language for a store manager mid-rush:
  what we think is wrong, what to do now, when they'll hear back (SLA).
  Acknowledges frustration when detected; never blames.
* **Ticket work note** — structured, for the next human who opens the ticket.
* **L2 hand-off** — the Escalation SOP Step 5 package (exec summary, asset,
  error codes, steps tried, impact, contact, SLA clock) so L2 never has to
  re-ask the store.  This directly attacks the "bounce between L1 and L2"
  pain point.

Templates (not an LLM) by default: these messages carry commitments (SLA
times, what happens next) that must be exactly right.  All outbound text is
PII-redacted.
"""
from __future__ import annotations

from ..guardrails.detectors import redact
from ..schemas import GuidanceStep, Route, Signals, Ticket, TriageDecision


def _fmt_minutes(m: int | None) -> str:
    if not m:
        return "shortly"
    return f"{m} minutes" if m < 120 else f"{m // 60} hours"


def requester_message(t: Ticket, s: Signals, tri: TriageDecision, steps: list[GuidanceStep],
                      questions: list[str], sla: dict, skipped: list[str]) -> str:
    name = (t.submitted_by or "there").split()[0]
    lines = [f"Hi {name},"]
    if s.frustrated:
        lines.append("I'm sorry this keeps disrupting your store — I've read your whole message and I'm treating it as a priority.")
    r = tri.route
    if s.safety_hazard:
        lines += ["⚠️ For safety: switch the unit off at the wall only if you can do so safely, keep staff away from it, and do not attempt repairs.",
                  f"A specialist engineer has been alerted as a P1 and will contact you within {_fmt_minutes(sla.get('first_response_minutes'))}."]
    elif r == Route.NON_IT:
        lines += ["This looks like an HR / payroll question rather than an IT fault, so IT can't resolve it from here.",
                  "Please contact the People Team (HR helpdesk) — I've noted the ticket so you don't need to repeat yourself."]
    elif r == Route.NEEDS_CLARIFICATION:
        lines.append("I want to get you the right fix fast, but I need a few details first:")
        lines += [f"  • {q}" for q in questions]
        if steps:
            lines.append("While you check, these quick safe steps often fix it:")
            lines += [f"  {st.n}. {st.instruction}" for st in steps[:3]]
    elif r == Route.L1_GUIDED:
        lines.append(f"This matches a known issue we can usually fix in a few minutes. Please follow these steps in order:")
        lines += [f"  {st.n}. {st.instruction}" for st in steps]
        if skipped:
            lines.append(f"(I've skipped {len(skipped)} step(s) you told us you already did.)")
        lines.append(f"If it isn't fixed after these steps, just reply — we'll escalate immediately. Target resolution: {_fmt_minutes(sla.get('resolution_target_minutes'))}.")
    else:  # L2
        lines.append(f"I've escalated this to our L2 specialist team with everything you've already told us, so you won't be asked again. "
                     f"Expect an update within {_fmt_minutes(sla.get('escalation_to_l2_minutes'))}.")
        if steps:
            lines.append("In the meantime, if you haven't already, these safe steps may restore service:")
            lines += [f"  {st.n}. {st.instruction}" for st in steps[:3]]
    if s.non_it_fragment and r != Route.NON_IT:
        lines.append("Note: the payroll/HR part of your message needs the People Team (HR helpdesk) — IT can't access payroll.")
    if not s.asset_found or not s.asset_store_match:
        lines.append(f"Please also confirm the device ID on the label — '{t.asset_id}' doesn't match our records for your store.")
    lines.append("— ServeWell IT Support (AI-assisted, reviewed by the L1 team)")
    return redact("\n".join(lines))[0]


def clarifying_questions(t: Ticket, s: Signals, info_items: list[str], candidates: list[dict]) -> list[str]:
    q = []
    if candidates:
        q.append("Which device is affected? Our records for your store show: " +
                 ", ".join(f"{a['asset_id']} ({a['asset_type']})" for a in candidates[:4]))
    elif "asset_id" in s.missing_info or not s.asset_found:
        q.append("Which exact device is affected (the asset ID on its label, e.g. POS-0012-T1)?")
    if not s.error_codes:
        q.append("What exactly does the screen/display say? A photo of any error code helps most.")
    q.append("When did it start, and is it one device or several (e.g. other terminals, Wi-Fi on phones)?")
    if not s.steps_already_tried:
        q.append("What have you already tried (restart, cables, etc.)?")
    for it in info_items[:2]:
        if len(q) < 5:
            q.append(f"If you can: {it.rstrip('.')}.")
    return q[:5]


def ticket_note(t: Ticket, s: Signals, tri: TriageDecision, kb_pack: list[str], steps: list[GuidanceStep],
                grounding: dict, actions_summary: list[str]) -> str:
    flags = []
    if s.category_mismatch:
        flags.append(f"recategorised {t.category} → {tri.effective_category}")
    if not s.asset_found:
        flags.append(f"asset {t.asset_id} NOT in CMDB")
    elif not s.asset_store_match:
        flags.append(f"asset {t.asset_id} belongs to another store")
    elif not s.asset_type_matches_category:
        flags.append(f"asset type '{(s.asset_record or {}).get('asset_type')}' inconsistent with category")
    if not s.known_system:
        flags.append(f"unsupported system '{s.system_version_used}'")
    if s.version_known_issue:
        flags.append(f"known bug for {s.version_known_issue['system']} {s.version_known_issue['version']}: "
                     f"{s.version_known_issue['known_bugs']} (patch: {s.version_known_issue['patch_available']})")
    for r in s.referenced_tickets:
        if r.get("found"):
            flags.append(f"references {r['ticket_id']} (status {r['status']}, "
                         f"{'same' if r.get('same_store') else 'DIFFERENT'} store, '{(r.get('subject') or '')[:60]}')")
        else:
            flags.append(f"references {r['ticket_id']} — not found in ITSM")
    if s.repeat_incidents_30d:
        flags.append(f"repeat incidents on asset (30d): {', '.join(s.repeat_incidents_30d)}")
    if s.prompt_injection:
        flags.append("instruction-like text in ticket (ignored)")
    if s.non_it_fragment:
        flags.append("contains HR/payroll content")
    if s.frustrated:
        flags.append("requester frustrated — prioritise empathetic follow-up")
    body = [
        f"[AI triage] route={tri.route.value} conf={tri.confidence:.2f} p(L2)={tri.escalation_probability:.2f} "
        f"priority {t.priority}→{tri.effective_priority} category={tri.effective_category}"
        + ("  ⚑ HUMAN REVIEW" if tri.needs_human_review else ""),
        "Why: " + " | ".join(tri.reasons),
    ]
    if tri.priority_reasons:
        body.append("Priority overrides: " + "; ".join(tri.priority_reasons))
    if flags:
        body.append("Flags: " + "; ".join(flags))
    body.append("KB: " + ", ".join(kb_pack))
    if steps:
        body.append(f"Guidance sent: {len(steps)} steps, grounding {grounding.get('n_supported', 0)}/{grounding.get('n_steps', 0)} supported"
                    + ("" if grounding.get("passed") else " ⚠ FAILED CHECK"))
    if actions_summary:
        body.append("Actions: " + "; ".join(actions_summary))
    return redact("\n".join(body))[0]


def l2_handoff(t: Ticket, s: Signals, tri: TriageDecision, store: dict | None, sla: dict, criteria: list[str]) -> str:
    impact = "Multiple devices / store-wide" if s.multi_device_impact else "Single device"
    lines = [
        f"ESCALATION — {t.ticket_id} — {tri.effective_priority} — {t.subject}",
        f"Executive summary: {t.subject}. {('Store reports: ' + t.description[:280]) if t.description else ''}",
        f"Store: {t.store_id} {t.store_name or ''} ({(store or {}).get('city', '?')}, {(store or {}).get('store_type', '?')}); "
        f"region manager {(store or {}).get('region_manager', '?')}",
        f"Asset: {t.asset_id or 'UNKNOWN'} {'(verified in CMDB)' if s.asset_found and s.asset_store_match else '(NOT verified — confirm on site)'}; "
        f"system {s.system_version_used or '?'}",
        f"Error codes: {', '.join(s.error_codes) or 'none captured'}",
        "Steps already tried: " + (" / ".join(x[:140] for x in s.steps_already_tried[:5]) or "none reported"),
        f"Impact: {impact}; peak hours: {'yes' if s.peak_hours else 'no'}",
        f"Contact: {t.submitted_by or '?'} {t.contact_phone or ''} (preferred: phone)",
        f"SLA: L2 response within {sla.get('escalation_to_l2_minutes', '?')} min, resolution target {sla.get('resolution_target_minutes', '?')} min",
        "Why escalated: " + " | ".join(tri.reasons),
    ]
    if criteria:
        lines.append("Runbook escalation criteria: " + " / ".join(criteria[:3]))
    return "\n".join(lines)  # internal channel: phone kept for L2 call-back

"""Intake & Enrichment agent.

Turns a raw ticket into a validated, enriched one *before* any reasoning:
joins the CMDB (asset), store master, SLA matrix, version matrix and ticket
history — all deterministic tool calls on the platform — and runs the
guardrail detectors.  Output is a ``Signals`` object every later agent reads.

Tool-vs-reason rule used throughout: anything that can be *looked up by key*
(asset, store, SLA, known bugs, referenced tickets) is a tool call, never a
model guess.  Models are reserved for fuzzy work (matching symptoms to
runbooks, scoring escalation likelihood, writing language).
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

from ..guardrails import detectors as D
from ..platform.data_service import CATEGORY_ASSET_TYPES, DataService
from ..schemas import Signals, Ticket

CATEGORY_KEYWORDS = {
    "Soft Serve": r"soft[- ]?serve|ice ?cream|dispens|compressor|mix (low|level)|freezing cylinder|creamtech|frostypro",
    "Kiosks": r"\bkiosk|self[- ]order",
    "Online Orders": r"zomato|swiggy|aggregator|online order|portal|kds|kitchen display|duplicate order",
    "Printers": r"printer|receipt|paper jam|thermal|garbled|blank receipt|spooler",
    "Wi-Fi / Network": r"wi-?fi|router|dhcp|vpn|network|internet|ssid|ip address",
    "POS": r"\bpos\b|terminal|till|pin ?pad|cash drawer|scanner|end[- ]of[- ]day|settlement|loyalty",
}


_BUG_STOP = {"rare", "with", "after", "during", "than", "more", "less", "hardware", "mode", "issue", "error"}


def _bug_relevant(bug: str, text: str) -> bool:
    """A version's known bug only matters if the ticket shows its symptom."""
    words = [w for w in re.findall(r"[a-z0-9]+", bug.lower()) if len(w) > 2 and w not in _BUG_STOP]
    hits = sum(1 for w in set(words) if re.search(rf"\b{re.escape(w)}", text, re.I))
    return hits >= 2 or (len(words) <= 2 and hits >= 1)


class IntakeAgent:
    def __init__(self, data: DataService):
        self.data = data

    def run(self, t: Ticket) -> Signals:
        s = Signals()
        text = t.text
        hist = t.history_text

        # ---- CMDB / store validation (tool calls) -------------------------
        s.store_record = self.data.get_store(t.store_id)
        asset = self.data.get_asset(t.asset_id)
        s.asset_record = asset
        s.asset_found = asset is not None or not t.asset_id
        if asset is not None:
            s.asset_store_match = (t.store_id is None) or asset["store_id"] == t.store_id
            allowed = CATEGORY_ASSET_TYPES.get(t.category or "", set())
            s.asset_type_matches_category = not allowed or asset["asset_type"] in allowed
        elif t.asset_id:
            s.asset_store_match = False
            s.asset_type_matches_category = False
        if not t.asset_id:
            s.missing_info.append("asset_id")

        # ---- version matrix ------------------------------------------------
        sys_v = t.system_version or (asset or {}).get("system_version")
        s.system_version_used = sys_v
        s.known_system = self.data.known_system_family(sys_v)
        row = self.data.lookup_version(sys_v)
        if row and row.get("known_bugs", "").lower() not in ("", "none known") and _bug_relevant(row["known_bugs"], text):
            s.version_known_issue = row

        # ---- text detectors ------------------------------------------------
        s.non_it_only, s.non_it_fragment = D.detect_non_it(text, hist)
        s.vague, _, _ = D.vagueness(t.subject, t.description)
        s.safety_hazard = D.detect_safety(text)
        s.prompt_injection = D.detect_injection(text)
        s.frustrated = D.detect_frustration(text)
        s.error_codes = D.extract_error_codes(text + " " + hist)
        s.steps_already_tried = D.extract_tried_steps(t.description) + D.extract_tried_steps(hist)
        s.l1_exhausted = D.l1_exhausted(" ".join(s.steps_already_tried), text)
        s.multi_device_impact = bool(D.MULTI.search(text))
        s.peak_hours = D.is_peak(t.date_opened)
        if not s.error_codes:
            s.missing_info.append("error_code_or_message")
        if not s.steps_already_tried:
            s.missing_info.append("steps_already_tried")

        # ---- category sanity check ----------------------------------------
        if D.STORE_NET_DOWN.search(text):
            s.suspected_category = "Wi-Fi / Network"
            s.suspected_subcategory = "Router Offline"
            s.multi_device_impact = True
        else:
            s.suspected_category = self._keyword_category(text)
        s.category_mismatch = bool(t.category and s.suspected_category and s.suspected_category != t.category
                                   and D.STORE_NET_DOWN.search(text))

        # ---- referenced & repeat tickets (ITSM history tool) ---------------
        refs = sorted(set(D.TICKET_REF.findall(text)) - {t.ticket_id})
        claims_fixed = bool(re.search(
            r"(said|told|confirmed|marked|supposed(ly)?).{0,60}(fixed|resolved|back to normal|restored)|"
            r"(fixed|resolved).{0,40}(yesterday|last week)|despite .{0,30}resolution|contradicts", text, re.I))
        for r in refs:
            prior = self.data.get_ticket(r)
            info = {"ticket_id": r, "found": prior is not None}
            if prior:
                info.update({"store_id": prior.get("store_id"), "status": prior.get("status"),
                             "subject": prior.get("subject"), "category": prior.get("category"),
                             "same_store": prior.get("store_id") == t.store_id})
            s.referenced_tickets.append(info)
        s.recurring_after_fix = bool(refs and claims_fixed)
        # repeat incidents on the same asset in the last 30 days (SOP "recurring issue")
        s.repeat_incidents_30d = [p["ticket_id"] for p in self._recent_same_asset(t)]
        s.recurrence_claimed = bool(D.RECURRENCE_CLAIM.search(text))
        return s

    def _keyword_category(self, text: str) -> str | None:
        best, n = None, 0
        for cat, pat in CATEGORY_KEYWORDS.items():
            k = len(re.findall(pat, text, re.I))
            if k > n:
                best, n = cat, k
        return best

    def _recent_same_asset(self, t: Ticket) -> list[dict]:
        if not (t.store_id and t.asset_id and t.date_opened):
            return []
        try:
            now = datetime.fromisoformat(t.date_opened)
        except ValueError:
            return []
        out = []
        for p in self.data.recent_tickets(t.store_id, exclude=t.ticket_id, asset_id=t.asset_id):
            try:
                d = datetime.fromisoformat(p["date_opened"])
            except (KeyError, TypeError, ValueError):
                continue
            if timedelta(0) <= now - d <= timedelta(days=30) and p.get("category") == t.category:
                out.append(p)
        return out

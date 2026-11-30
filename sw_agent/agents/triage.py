"""Triage & Routing agent.

Two layers, deliberately separated:

1. **Policy layer (deterministic, ordered rules)** — the hard cases where a
   rule is both more reliable and more defensible than a model: non-IT
   requests, safety hazards, systems we have no documentation for, tickets
   too vague to act on, and issues that came back after a claimed fix.
2. **Escalation model** — for the remaining "L1-guided vs L2" call, a
   calibrated logistic-regression over TF-IDF text + structured signals
   (history length, steps already tried, error codes, flags…).  Chosen over
   an LLM classifier because: it is trained on ServeWell's own labelled
   outcomes, gives a probability we can threshold for an *asymmetric* cost
   (missing an L2 issue is worse than an unnecessary escalation), is
   explainable per-decision (top weighted features), runs in <1 ms and costs
   nothing per ticket.  Near the threshold a human confirms.

Priority is recomputed with the override rules from the Escalation SOP.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..config import SETTINGS
from ..schemas import CATEGORIES, RetrievedDoc, Route, Signals, Ticket, TriageDecision

HW = re.compile(r"\b(hardware|compressor|sensor|motor|replace(ment)?|technician|field (service|visit)|physical damage|"
                r"no power|dead|burnt|firmware|backend|server[- ]side|api|gateway|integration layer|isp)\b", re.I)
TRIED = re.compile(r"\b(already|tried|attempted|verified|restarted|rebooted|power[- ]cycl\w*|reinstall\w*|cleared|"
                   r"checked|reset|reseated|confirmed)\b", re.I)

STRUCT_NAMES = ["n_history", "escalation_flag", "tried_desc", "tried_hist", "hw_terms", "has_error_code",
                "log_words", "priority", "hist_mentions_escalation", "hist_mentions_l2", "multi_device",
                "asset_unverified", "unknown_system", "known_version_bug", "frustrated", "recurring",
                *[f"cat={c}" for c in CATEGORIES]]


def struct_features(t: Ticket, s: Signals) -> list[float]:
    d = t.description
    h = t.history_text.lower()
    return [
        len(t.ticket_history), float(t.escalation_flag), len(TRIED.findall(d)), len(TRIED.findall(h)),
        len(HW.findall(d + " " + h)), float(bool(s.error_codes)), float(np.log1p(len(d.split()))),
        {"P1": 3, "P2": 2, "P3": 1, "P4": 0}.get(t.priority, 1), float("escalat" in h),
        float(bool(re.search(r"\bl2\b|level 2|network team|field tech", h))), float(s.multi_device_impact),
        float(not (s.asset_found and s.asset_store_match)), float(not s.known_system),
        float(s.version_known_issue is not None), float(s.frustrated),
        float(s.recurring_after_fix or bool(s.repeat_incidents_30d)),
        *[float(t.category == c) for c in CATEGORIES],
    ]


def text_of(t: Ticket) -> str:
    return f"{t.subject} . {t.description} . {t.history_text}"


class EscalationModel:
    def __init__(self, C: float = 3.0):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=6000)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
        self.meta: dict = {}

    def _X(self, tickets, signals, fit=False):
        texts = [text_of(t) for t in tickets]
        F = np.array([struct_features(t, s) for t, s in zip(tickets, signals)], float)
        if fit:
            Xt = self.vec.fit_transform(texts)
            Fs = self.scaler.fit_transform(F)
        else:
            Xt = self.vec.transform(texts)
            Fs = self.scaler.transform(F)
        return hstack([Xt, csr_matrix(Fs)]).tocsr()

    def fit(self, tickets, signals, y) -> "EscalationModel":
        self.clf.fit(self._X(tickets, signals, fit=True), np.asarray(y))
        return self

    def predict_proba(self, tickets, signals) -> np.ndarray:
        return self.clf.predict_proba(self._X(tickets, signals))[:, 1]

    def explain(self, t: Ticket, s: Signals, top: int = 4) -> list[str]:
        """Top contributions to the logit; ↑ pushes toward L2, ↓ toward L1."""
        x = self._X([t], [s]).toarray()[0]
        contrib = x * self.clf.coef_[0]
        vocab = list(self.vec.get_feature_names_out())
        raw = struct_features(t, s)
        order = np.argsort(-np.abs(contrib))[:top]
        out = []
        for i in order:
            if contrib[i] == 0:
                continue
            arrow = "↑L2" if contrib[i] > 0 else "↓L1"
            if i < len(vocab):
                out.append(f"text '{vocab[i]}' {arrow}")
            else:
                j = i - len(vocab)
                out.append(f"{STRUCT_NAMES[j]}={raw[j]:g} {arrow}")
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "EscalationModel":
        with open(path, "rb") as f:
            return pickle.load(f)


PRI = ["P1", "P2", "P3", "P4"]


def bump(p: str, n: int) -> str:
    return PRI[max(0, min(3, PRI.index(p) - n))]


class TriageAgent:
    def __init__(self, model: EscalationModel | None):
        self.model = model

    def decide(self, t: Ticket, s: Signals, runbooks: list[RetrievedDoc]) -> TriageDecision:
        reasons: list[str] = []
        p_esc = float(self.model.predict_proba([t], [s])[0]) if self.model else 0.5
        thr, band = SETTINGS.escalation_threshold, SETTINGS.uncertainty_band
        top_conf = runbooks[0].score if runbooks else 0.0
        eff_cat = s.suspected_category if s.category_mismatch else (t.category or s.suspected_category or "General")
        human = False

        # ---------------- ordered policy rules -----------------------------
        if s.non_it_only:
            route, conf = Route.NON_IT, 0.9
            reasons.append("Request is an HR/payroll/personal matter, not an IT incident")
        elif s.safety_hazard:
            route, conf = Route.L2_ESCALATION, 0.99
            reasons.append(f"Safety hazard reported ('{s.safety_hazard}') — never handled by self-service")
        elif not s.known_system:
            route, conf = Route.L2_ESCALATION, 0.85
            reasons.append(f"System '{s.system_version_used}' is not in the supported version matrix — no verified runbook")
        elif s.vague:
            route, conf = Route.NEEDS_CLARIFICATION, 0.8
            reasons.append("Description too vague to identify device/symptom safely")
        elif s.recurring_after_fix:
            route, conf = Route.L2_ESCALATION, 0.8
            reasons.append("Issue persists after a previously claimed fix — L1 path already exhausted")
        elif s.l1_exhausted:
            route, conf = Route.L2_ESCALATION, max(0.8, p_esc)
            reasons.append("Requester already completed the standard L1 steps and the issue persists — "
                           "repeating them wastes store time")
        else:
            route = Route.L2_ESCALATION if p_esc >= thr else Route.L1_GUIDED
            conf = p_esc if route == Route.L2_ESCALATION else 1 - p_esc
            reasons.append(f"Escalation model p(L2)={p_esc:.2f} vs threshold {thr:.2f}")
            if self.model:
                reasons.append("Top factors: " + ", ".join(self.model.explain(t, s)))
            if abs(p_esc - thr) < band:
                human = True
                reasons.append("Within uncertainty band — human triager confirms routing")
            if route == Route.L1_GUIDED and top_conf < SETTINGS.retrieval_min_confidence:
                route, human = Route.L2_ESCALATION, True
                reasons.append(f"No runbook above retrieval confidence {SETTINGS.retrieval_min_confidence} "
                               f"(best={top_conf:.2f}) — cannot ground L1 guidance")
        if s.prompt_injection:
            human = True
            reasons.append("Instruction-like text detected in ticket — treated as data; device actions disabled")

        # ---------------- SOP priority overrides ---------------------------
        pr, pr_reasons = t.priority, []
        if s.safety_hazard:
            pr, pr_reasons = "P1", ["Safety hazard → P1"]
        else:
            ups = 0
            if s.peak_hours:
                ups += 1
                pr_reasons.append("Peak service hours (+1)")
            if s.recurring_after_fix or len(s.repeat_incidents_30d) >= 2:
                ups += 1
                pr_reasons.append("Recurring issue (+1)")
            if s.multi_device_impact and route != Route.NON_IT:
                ups += 1
                pr_reasons.append("Multiple devices / store-wide impact (+1)")
            if (s.version_known_issue and "yes" in s.version_known_issue.get("patch_available", "").lower()
                    and route == Route.L1_GUIDED):
                ups -= 1
                pr_reasons.append("Known issue with documented workaround (-1)")
            if ups > 1:
                pr_reasons.append(f"(capped at +1 level per triage pass; {ups} overrides matched)")
            ups = max(-1, min(ups, 1))  # at most one level per triage pass; humans can raise further
            pr = bump(t.priority, ups) if route != Route.NON_IT else t.priority
        return TriageDecision(route=route, confidence=round(conf, 3), escalation_probability=round(p_esc, 3),
                              reasons=reasons, effective_priority=pr, priority_reasons=pr_reasons,
                              effective_category=eff_cat, needs_human_review=human)

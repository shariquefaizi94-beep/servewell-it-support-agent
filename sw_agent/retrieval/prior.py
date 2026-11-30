"""Behavioural prior: which runbook resolved past tickets like this one?

ServiceNow history records the KB article attached when a ticket was resolved.
That is a strong, cheap signal that pure text similarity cannot see — e.g. at
ServeWell, "Zomato Down" tickets are resolved with the *sync-failure* runbook,
not the *aggregator-disconnect* one, even though the latter is lexically closer.

P(doc | category, subcategory) with additive smoothing, backing off to
P(doc | category) when the subcategory is unseen/missing.  It is only used to
*re-weight* documents that already have retrieval evidence (see
``KBIndex.rank_docs``), so a wrong or missing subcategory cannot inject an
irrelevant runbook on its own.
"""
from __future__ import annotations

import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path


class KBUsagePrior:
    def __init__(self, alpha: float = 0.5, secondary_weight: float = 0.25):
        self.alpha = alpha
        self.secondary_weight = secondary_weight
        self.sub: dict[tuple, Counter] = defaultdict(Counter)
        self.cat: dict[str, Counter] = defaultdict(Counter)

    def fit(self, tickets: list[dict], labels: list[dict]) -> "KBUsagePrior":
        by_id = {t["ticket_id"]: t for t in tickets}
        for lab in labels:
            t = by_id.get(lab["ticket_id"])
            if not t:
                continue
            docs = [d for d in lab.get("relevant_kb_docs", []) if d.startswith("runbooks/")]
            for j, d in enumerate(docs):
                w = 1.0 if j == 0 else self.secondary_weight
                self.sub[(t.get("category"), t.get("subcategory"))][d] += w
                self.cat[t.get("category")][d] += w
        return self

    def __call__(self, category: str | None, subcategory: str | None) -> dict[str, float]:
        c = self.sub.get((category, subcategory))
        if not c or sum(c.values()) < 1.0:
            c = self.cat.get(category)
        if not c:
            return {}
        tot = sum(c.values()) + self.alpha * len(c)
        m = max(c.values())
        # normalise so the most-used doc for this slice gets 1.0
        return {d: (v + self.alpha) / tot / ((m + self.alpha) / tot) for d, v in c.items()}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "KBUsagePrior | None":
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

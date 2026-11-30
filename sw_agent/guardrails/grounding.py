"""Output guardrail: are the guidance steps actually supported by the KB?

For every step:
1. **Citation exists** and points to a chunk that was retrieved for *this*
   ticket (no citing documents the agent never saw).
2. **Lexical support** — share of the step's content words that appear in
   the cited chunk ≥ ``GROUNDING_MIN_OVERLAP``.  Cheap, deterministic and
   good at catching invented steps; an NLI/LLM-judge check is the next layer
   for paraphrase-heavy generators.
3. **No unsupported specifics** — any number, version, error code or IP in
   the step must appear in the cited chunk or the ticket.  Hallucinated
   specifics are the most dangerous kind ("hold for 30 s" vs "10 s").
4. **Audience** — the chunk must not be an L2-only procedure.
"""
from __future__ import annotations

import re

from ..schemas import Chunk, GuidanceStep

STOP = set("""a an and are as at be by for from has have if in into is it its of on or that the then this to
was were will with you your when after before until once again any all can do not no""".split())
SPECIFIC = re.compile(r"\b\d+(?:\.\d+)*\s?(?:s|sec|seconds|min|minutes|%|mm|v)?\b|\b0x[0-9a-f]+\b|\bE-?\d{2,3}\b", re.I)


def _toks(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2}


def validate_steps(steps: list[GuidanceStep], allowed: dict[str, Chunk], ticket_text: str = "",
                   min_overlap: float | None = None) -> dict:
    from ..config import SETTINGS
    thr = SETTINGS.grounding_min_overlap if min_overlap is None else min_overlap
    issues, supported = [], 0
    scores = []
    for st in steps:
        if st.kind == "system":
            supported += 1
            scores.append(1.0)
            continue
        c = allowed.get(st.citation)
        if c is None:
            issues.append({"step": st.n, "issue": "citation not in retrieved context"})
            scores.append(0.0)
            continue
        if c.audience != "l1":
            issues.append({"step": st.n, "issue": "cites an L2-only procedure"})
        stoks = _toks(st.instruction)
        ctoks = _toks(c.text + " " + c.section_path)
        ov = len(stoks & ctoks) / max(1, len(stoks))
        scores.append(round(ov, 3))
        specifics = {m.group(0).strip().lower() for m in SPECIFIC.finditer(st.instruction)}
        unsupported = [x for x in specifics if x not in (c.text + " " + ticket_text).lower()]
        if ov < thr:
            issues.append({"step": st.n, "issue": f"low support {ov:.2f} < {thr}"})
        elif unsupported:
            issues.append({"step": st.n, "issue": f"unsupported specifics {unsupported}"})
        else:
            supported += 1
    return {"passed": not issues, "n_steps": len(steps), "n_supported": supported,
            "support_scores": scores, "issues": issues}

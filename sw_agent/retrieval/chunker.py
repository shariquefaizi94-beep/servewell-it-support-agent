"""Structure-aware chunking of the markdown knowledge base.

Design choices (and why):
* **Split on headings, not fixed windows.**  Runbooks are procedures; a chunk
  that starts mid-procedure is useless for guidance and confuses citations.
  Each ``##``/``###`` section becomes a chunk, oversize sections are split on
  paragraph/list boundaries with a small overlap.
* **Breadcrumb prefix.**  Each chunk's indexed text starts with
  "Doc title > Section > Subsection" so short sections ("Step 2") still carry
  their topic for lexical and dense matching.
* **FAQ = one chunk per Q&A pair** — the natural retrieval unit.
* **Metadata, not just text.**  ``section_type`` lets the resolver pull the
  Immediate/Diagnosis/Resolution/Escalation parts of a runbook; ``audience``
  marks L2-only procedures so they are never shown to store staff;
  ``category`` drives a soft prior in reranking.
* **Noise sections are dropped** (Revision History, Related Runbooks lists).
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

from ..schemas import Chunk

DOC_TYPE = {"runbooks": "runbook", "faq": "faq", "sop": "sop", "system-specs": "spec"}

PREFIX_CATEGORY = [
    ("pos-printer", "Printers"), ("pos-", "POS"), ("printer", "Printers"), ("network", "Wi-Fi / Network"),
    ("online-orders", "Online Orders"), ("kiosk", "Kiosks"), ("soft-serve", "Soft Serve"),
    ("creamtech", "Soft Serve"), ("frostypro", "Soft Serve"), ("foodtech", "POS"), ("orbitpos", "POS"),
    ("epson", "Printers"), ("star-printer", "Printers"), ("netlink", "Wi-Fi / Network"),
]

SKIP_SECTIONS = re.compile(r"^(revision history|related runbooks|related documents)$", re.I)
L2_ONLY = re.compile(r"\(l2[^)]*\)|l2 only|requires l2 approval|l2 procedure|registry paths|default administrator credentials", re.I)


def category_for(doc_id: str) -> str | None:
    name = Path(doc_id).name.lower()
    for prefix, cat in PREFIX_CATEGORY:
        if name.startswith(prefix):
            return cat
    return None


def section_type(path: list[str]) -> str:
    s = " ".join(path).lower()
    if "escalat" in s or "information to collect" in s:
        return "escalation"
    if "immediate" in s:
        return "immediate"
    if "resolution" in s or "resolution path" in s:
        return "resolution"
    if "diagnos" in s or re.search(r"\bstep\b", s):
        return "diagnosis"
    if "symptom" in s:
        return "symptoms"
    if "overview" in s or "affected systems" in s:
        return "overview"
    return "other"


def _split_long(text: str, max_words: int, overlap: int) -> list[str]:
    """Split on list-item / paragraph boundaries, keeping line structure
    (needed later to extract numbered steps) and carrying ``overlap`` words
    of trailing context into the next piece."""
    if len(text.split()) <= max_words:
        return [text]
    blocks = re.split(r"\n(?=\d+\.\s|#{3,}|\*\*Step|\n)", text)
    out: list[str] = []
    cur: list[str] = []
    n = 0
    for b in blocks:
        bw = len(b.split())
        if cur and n + bw > max_words:
            out.append("\n".join(cur).strip())
            tail = " ".join("\n".join(cur).split()[-overlap:]) if overlap else ""
            cur, n = ([f"(…) {tail}"] if tail else []), len(tail.split())
        cur.append(b)
        n += bw
    if cur:
        out.append("\n".join(cur).strip())
    return [o for o in out if len(o.split()) > 3]


def _cid(doc_id: str, path: str, i: int) -> str:
    h = hashlib.sha1(f"{doc_id}|{path}|{i}".encode()).hexdigest()[:8]
    return f"{Path(doc_id).stem}#{h}"


def chunk_markdown(doc_id: str, text: str, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    doc_type = DOC_TYPE.get(doc_id.split("/")[0], "other")
    lines = text.splitlines()
    title = next((l.lstrip("# ").strip() for l in lines if l.startswith("# ")), Path(doc_id).stem)
    cat = category_for(doc_id)

    sections: list[tuple[list[str], list[str]]] = []
    stack: list[str] = []
    buf: list[str] = []
    in_code = False
    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else re.match(r"^(#{2,4})\s+(.*)", line)
        if m:
            if buf:
                sections.append((list(stack), buf))
            level = len(m.group(1)) - 2
            stack = stack[:level] + [m.group(2).strip()]
            buf = []
        elif not line.startswith("# "):
            buf.append(line)
    if buf:
        sections.append((list(stack), buf))

    chunks: list[Chunk] = []
    for path, body in sections:
        if any(SKIP_SECTIONS.match(p) for p in path):
            continue
        body_text = "\n".join(body).strip()
        if len(body_text.split()) < 4:
            continue
        audience = "l2_only" if any(L2_ONLY.search(p) for p in path) else "l1"
        stype = section_type(path)
        units = _faq_units(body_text) if doc_type == "faq" else _split_long(body_text, max_words, overlap)
        for i, u in enumerate(units):
            sp = " > ".join([title, *path])
            chunks.append(Chunk(chunk_id=_cid(doc_id, sp, i), doc_id=doc_id, doc_type=doc_type, doc_title=title,
                                section_path=sp, section_type=stype, category=cat, audience=audience, text=u))
    return chunks


def _faq_units(body: str) -> list[str]:
    parts = re.split(r"\n(?=\*\*Q:)", body)
    return [p.strip() for p in parts if p.strip()]


def chunk_version_matrix(path: Path) -> list[Chunk]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            txt = (f"{r['system']} {r['version']} released {r['release_date']}. Known bugs: {r['known_bugs']}. "
                   f"Patch: {r['patch_available']}. {r['notes']}")
            out.append(Chunk(chunk_id=f"version-matrix#{i:03d}", doc_id="system-specs/version-matrix.csv",
                             doc_type="spec", doc_title="Version Matrix", section_path=f"Version Matrix > {r['system']} {r['version']}",
                             section_type="other", category=category_for(r["system"].lower().replace(" ", "-")),
                             audience="l1", text=txt))
    return out


def load_kb(kb_dir: Path, max_words: int = 220, overlap: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in sorted(kb_dir.rglob("*.md")):
        doc_id = p.relative_to(kb_dir).as_posix()
        chunks.extend(chunk_markdown(doc_id, p.read_text(encoding="utf-8"), max_words, overlap))
    vm = kb_dir / "system-specs" / "version-matrix.csv"
    if vm.exists():
        chunks.extend(chunk_version_matrix(vm))
    return chunks

"""Loading tickets from whatever format the reviewers hand us, and
serialising results.

Accepted inputs: a single ``.json`` ticket, a ``.json`` list, ``.jsonl``,
a directory of ``*.json`` files (recursively), or an index ``.csv`` with a
``filename`` column (paths resolved relative to the CSV, its ``tickets/``
parent, or ``train/``/``raw/``/``test/`` siblings — the provided index points
at ``raw/`` while files live in ``train/``).
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from .schemas import AgentResult


def _read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def load_tickets(path: str | Path) -> list[dict]:
    p = Path(path)
    if p.is_dir():
        out = []
        for f in sorted(p.rglob("*.json")):
            d = _read_json(f)
            out.extend(d if isinstance(d, list) else [d])
        return [t for t in out if isinstance(t, dict) and ("description" in t or "subject" in t)]
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if p.suffix == ".json":
        d = _read_json(p)
        if isinstance(d, dict) and "tickets" in d:
            d = d["tickets"]
        return d if isinstance(d, list) else [d]
    if p.suffix == ".csv":
        rows = list(csv.DictReader(open(p, newline="", encoding="utf-8")))
        out = []
        for r in rows:
            fn = r.get("filename")
            if not fn:  # a CSV that *is* the tickets
                out.append({k: v for k, v in r.items() if v != ""})
                continue
            cands = [p.parent / fn, p.parent / "tickets" / fn]
            name = Path(fn).name
            cands += [p.parent / sub / name for sub in ("train", "raw", "test", "tickets/train", "tickets/raw", "tickets/test")]
            f = next((c for c in cands if c.exists()), None)
            if f is not None:
                out.append(_read_json(f))
        return out
    raise ValueError(f"Unsupported input: {p}")


def result_to_dict(r: AgentResult) -> dict:
    d = asdict(r)
    d["triage"]["route"] = r.triage.route.value
    d["retrieved"] = [{"doc_id": x.doc_id, "score": x.score, "why": x.why,
                       "chunks": [c.chunk_id for c in x.best_chunks]} for x in r.retrieved]
    return d

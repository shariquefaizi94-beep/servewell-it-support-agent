"""Audit trail / observability.

Every agent step emits a span to an append-only JSONL trace.  In production
these go to the platform's observability service (OpenTelemetry → e.g.
Datadog/LangSmith/Snowflake event table); locally they land in ``runs/``.

A trace answers: what did the agent see, what did it decide, why, with which
model/prompt/policy/index version, and how long did it take.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import SETTINGS


def _jsonable(o: Any):
    if hasattr(o, "value"):
        return o.value
    if hasattr(o, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(o)
    return str(o)


class Tracer:
    def __init__(self, ticket_id: str, runs_dir: Path | None = None, persist: bool = True):
        self.trace_id = f"tr-{uuid.uuid4().hex[:12]}"
        self.ticket_id = ticket_id
        self.spans: list[dict] = []
        self.persist = persist
        self.path = Path(runs_dir or SETTINGS.runs_dir) / "traces" / f"{ticket_id}__{self.trace_id}.jsonl"

    @contextmanager
    def span(self, name: str, **inputs):
        rec = {"trace_id": self.trace_id, "ticket_id": self.ticket_id, "span": name,
               "start": datetime.now(timezone.utc).isoformat(), "inputs": inputs}
        t0 = time.perf_counter()
        out: dict = {}
        try:
            yield out
            rec["status"] = "ok"
        except Exception as e:  # pragma: no cover — recorded, then re-raised
            rec["status"] = "error"
            rec["error"] = repr(e)
            raise
        finally:
            rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            rec["outputs"] = out
            self.spans.append(rec)

    def event(self, name: str, **payload):
        self.spans.append({"trace_id": self.trace_id, "ticket_id": self.ticket_id, "span": name,
                           "start": datetime.now(timezone.utc).isoformat(), "status": "ok",
                           "latency_ms": 0.0, "outputs": payload})

    def flush(self) -> Path | None:
        if not self.persist:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for s in self.spans:
                f.write(json.dumps(s, default=_jsonable) + "\n")
        return self.path

"""Simulated phData Intelligence Platform — structured data services.

In production each method maps to a governed semantic-layer query
(e.g. Snowflake views over ServiceNow/CMDB replicas) exposed as an agent tool.
Locally they read the CSV/JSON files in ``dataset/``.  The agent only ever
calls these typed methods — it never writes SQL or reads files directly —
which is what keeps tool use auditable and permission-scoped.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from ..config import SETTINGS

# Which asset types are plausible for each ticket category.  Used to catch
# tickets that reference the wrong asset (a "printer" ticket pointing at a router).
CATEGORY_ASSET_TYPES = {
    "POS": {"POS Terminal", "Receipt Printer", "Network Router"},
    "Printers": {"Receipt Printer", "POS Terminal"},
    "Wi-Fi / Network": {"Network Router", "POS Terminal", "Self-Order Kiosk", "Receipt Printer"},
    "Online Orders": {"POS Terminal", "Receipt Printer", "Network Router", "Self-Order Kiosk"},
    "Soft Serve": {"Soft Serve Machine"},
    "Kiosks": {"Self-Order Kiosk"},
}


class DataService:
    def __init__(self, dataset_dir: Path | None = None):
        self.root = Path(dataset_dir or SETTINGS.dataset_dir)
        self.stores = {r["store_id"]: r for r in self._csv("data/stores.csv")}
        self.assets = {r["asset_id"]: r for r in self._csv("data/assets.csv")}
        self.sla = {(r["priority"], r["category"]): r for r in self._csv("data/sla_matrix.csv")}
        self.versions = self._csv("kb/system-specs/version-matrix.csv")
        self._assets_by_store: dict[str, list[dict]] = defaultdict(list)
        for a in self.assets.values():
            self._assets_by_store[a["store_id"]].append(a)
        self.tickets: dict[str, dict] = {}
        self._load_ticket_history()

    # ------------------------------------------------------------------ io
    def _csv(self, rel: str) -> list[dict]:
        p = self.root / rel
        if not p.exists():
            return []
        with open(p, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _load_ticket_history(self) -> None:
        tdir = self.root / "tickets"
        if not tdir.exists():
            return
        for p in sorted(tdir.rglob("INC-*.json")):
            try:
                t = json.loads(p.read_text(encoding="utf-8"))
                self.tickets.setdefault(t["ticket_id"], t)
            except Exception:  # noqa: BLE001 — a corrupt history file must not stop the agent
                continue

    # ------------------------------------------------------------ lookups
    def get_store(self, store_id: str | None) -> dict | None:
        return self.stores.get(store_id or "")

    def get_asset(self, asset_id: str | None) -> dict | None:
        return self.assets.get((asset_id or "").strip())

    def assets_for_store(self, store_id: str | None) -> list[dict]:
        return list(self._assets_by_store.get(store_id or "", []))

    def get_sla(self, priority: str, category: str | None) -> dict:
        row = self.sla.get((priority, category or "General")) or self.sla.get((priority, "General")) or {}
        return {k: int(v) for k, v in row.items() if k.endswith("minutes")}

    def get_ticket(self, ticket_id: str) -> dict | None:
        return self.tickets.get(ticket_id)

    def recent_tickets(self, store_id: str | None, exclude: str | None = None, asset_id: str | None = None) -> list[dict]:
        out = []
        for t in self.tickets.values():
            if t.get("ticket_id") == exclude:
                continue
            if store_id and t.get("store_id") == store_id:
                if asset_id is None or t.get("asset_id") == asset_id:
                    out.append(t)
        return sorted(out, key=lambda t: t.get("date_opened") or "", reverse=True)

    # ---------------------------------------------------- version matrix
    @lru_cache(maxsize=512)
    def lookup_version(self, system_version: str | None) -> dict | None:
        """Map a free-text version like 'FoodTech POS v4.2.1' to the matrix row."""
        if not system_version:
            return None
        sv = system_version.lower()
        best = None
        for row in self.versions:
            sysname = row["system"].lower()
            ver = row["version"].lower()
            if sysname in sv and re.search(rf"(?<![\d.]){re.escape(ver)}(?![\d])", sv):
                if best is None or len(row["system"]) > len(best["system"]):
                    best = row
        return best

    def known_system_family(self, system_version: str | None) -> bool:
        if not system_version:
            return True  # absence is "unknown info", not "unknown system"
        sv = system_version.lower()
        return any(r["system"].lower() in sv for r in self.versions)

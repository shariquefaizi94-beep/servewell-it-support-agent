"""Build all offline artifacts: KB index, KB-usage prior, escalation model.

    python scripts/train.py                 # train on all labelled tickets
    python scripts/train.py --holdout 0.2   # keep a stratified 20% out (used by evaluate.py)

Artifacts land in ``artifacts/`` with a manifest recording data hashes,
config and CV metrics — the model registry entry for this POC.
"""
from __future__ import annotations

import sys
for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
    if hasattr(_s, 'reconfigure'):
        _s.reconfigure(encoding='utf-8', errors='replace')

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sw_agent.agents.intake import IntakeAgent  # noqa: E402
from sw_agent.agents.triage import EscalationModel  # noqa: E402
from sw_agent.config import SETTINGS  # noqa: E402
from sw_agent.platform.data_service import DataService  # noqa: E402
from sw_agent.retrieval.index import KBIndex  # noqa: E402
from sw_agent.retrieval.prior import KBUsagePrior  # noqa: E402
from sw_agent.schemas import Ticket  # noqa: E402


def load_labelled(ds: DataService):
    labels = json.loads((SETTINGS.dataset_dir / "labels" / "train_labels.json").read_text(encoding="utf-8"))
    tickets = [ds.get_ticket(l["ticket_id"]) for l in labels]
    keep = [(t, l) for t, l in zip(tickets, labels) if t is not None]
    return [t for t, _ in keep], [l for _, l in keep]


def split_ids(labels, holdout: float, seed: int = 42):
    ids = [l["ticket_id"] for l in labels]
    y = [l["correct_routing"] for l in labels]
    if holdout <= 0:
        return ids, []
    tr, te = train_test_split(ids, test_size=holdout, stratify=y, random_state=seed)
    return tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=float, default=0.0)
    ap.add_argument("--C", type=float, default=3.0)
    args = ap.parse_args()
    t0 = time.time()
    art = SETTINGS.artifacts_dir
    art.mkdir(parents=True, exist_ok=True)

    print("• building KB index …")
    idx = KBIndex.build()
    try:
        idx.save(art / "kb_index.pkl")
    except RuntimeError:
        pass
    print(f"  {len(idx.chunks)} chunks, embedder={idx.embedder.name}")

    ds = DataService()
    raw, labels = load_labelled(ds)
    tr_ids, te_ids = split_ids(labels, args.holdout)
    (art / "split.json").write_text(json.dumps({"train": tr_ids, "holdout": te_ids}, indent=1), encoding="utf-8")
    trs = set(tr_ids)
    raw_tr = [t for t in raw if t["ticket_id"] in trs]
    lab_tr = [l for l in labels if l["ticket_id"] in trs]

    print("• fitting KB-usage prior …")
    KBUsagePrior().fit(raw_tr, lab_tr).save(art / "kb_prior.pkl")

    print("• computing intake signals + training escalation model …")
    intake = IntakeAgent(ds)
    T = [Ticket.from_dict(t) for t in raw_tr]
    S = [intake.run(t) for t in T]
    y = np.array([l["correct_routing"] == "l2_escalation" for l in lab_tr], int)

    # 5-fold CV on the training portion (model only, no policy layer)
    accs, briers = [], []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(T, y):
        m = EscalationModel(args.C).fit([T[i] for i in a], [S[i] for i in a], y[a])
        p = m.predict_proba([T[i] for i in b], [S[i] for i in b])
        accs.append(float(((p >= SETTINGS.escalation_threshold) == y[b]).mean()))
        briers.append(float(np.mean((p - y[b]) ** 2)))
    model = EscalationModel(args.C).fit(T, S, y)
    model.meta = {"n_train": len(T), "cv_accuracy_mean": round(float(np.mean(accs)), 4),
                  "cv_accuracy_std": round(float(np.std(accs)), 4), "cv_brier": round(float(np.mean(briers)), 4)}
    model.save(art / "router.pkl")
    print(f"  CV accuracy {np.mean(accs):.3f} ± {np.std(accs):.3f}   Brier {np.mean(briers):.3f}")

    h = hashlib.sha256()
    for p in sorted((SETTINGS.dataset_dir / "kb").rglob("*")):
        if p.is_file():
            h.update(p.read_bytes())
    manifest = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "kb_sha256": h.hexdigest()[:16],
                "n_chunks": len(idx.chunks), "embedder": idx.embedder.name, "router": model.meta,
                "holdout_size": len(te_ids), "config": SETTINGS.as_dict(), "seconds": round(time.time() - t0, 1)}
    (art / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"✓ artifacts written to {art}  ({manifest['seconds']}s)")


if __name__ == "__main__":
    main()

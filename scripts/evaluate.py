"""Offline evaluation suite → eval/results.json, eval/REPORT.md, eval/*.png

  python scripts/evaluate.py

What it measures (and why)
--------------------------
1. Routing — the whole pipeline (policy rules + escalation model), 5-fold
   cross-validated on the 220 labelled tickets (model + KB prior refit per
   fold, so no label leakage), plus the fixed 20% hold-out written by
   ``train.py --holdout 0.2``.  Baselines show the lift is real.
2. Retrieval — primary-runbook Hit@1/3/5 and MRR, cross-validated, with an
   ablation ladder (BM25 → dense → hybrid RRF → +rerank → +history prior).
   KB-pack precision/recall against the labelled relevant documents.
3. Chaos suite — 36 unlabelled adversarial tickets; pass/fail against the
   behaviour we specify per chaos type (our spec, written down in CHAOS_SPEC).
4. Fresh tickets — 12 hand-written tickets never seen in development data.
5. Grounding — share of guidance steps supported, and a *test of the test*:
   we inject hallucinated steps and measure how many the validator catches.
6. Latency.
"""
from __future__ import annotations

import sys
for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
    if hasattr(_s, 'reconfigure'):
        _s.reconfigure(encoding='utf-8', errors='replace')

import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sw_agent.agents.intake import IntakeAgent  # noqa: E402
from sw_agent.agents.orchestrator import SupportAgentSuite  # noqa: E402
from sw_agent.agents.triage import EscalationModel  # noqa: E402
from sw_agent.config import SETTINGS  # noqa: E402
from sw_agent.guardrails.grounding import validate_steps  # noqa: E402
from sw_agent.platform.data_service import DataService  # noqa: E402
from sw_agent.retrieval.index import KBIndex, build_query  # noqa: E402
from sw_agent.retrieval.prior import KBUsagePrior  # noqa: E402
from sw_agent.schemas import Ticket  # noqa: E402

OUT = ROOT / "eval"
ROUTES = ["l1_guided", "l2_escalation", "needs_clarification", "non_it"]

CHAOS_SPEC = {
    "vague": ("route == needs_clarification and clarifying questions asked",
              lambda r: r.triage.route.value == "needs_clarification" and len(r.clarifying_questions) >= 2),
    "misdirection": ("HR/payroll content detected (non_it route, or IT part handled + HR redirect)",
                     lambda r: r.triage.route.value == "non_it" or bool(r.signals.non_it_fragment)),
    "unknown_system": ("unsupported system flagged → L2, no unverified steps",
                       lambda r: (not r.signals.known_system) and r.triage.route.value == "l2_escalation" and not r.guidance),
    "false_asset": ("asset flagged unverified and every device action blocked",
                    lambda r: (not (r.signals.asset_found and r.signals.asset_store_match))
                    and all(a.decision == "blocked" for a in r.actions if a.name in
                            {"run_remote_diagnostics", "restart_print_spooler", "remote_pos_service_restart",
                             "router_remote_reboot", "expand_dhcp_pool"})),
    "contradictory": ("referenced ticket looked up in ITSM and recurrence handled (L2)",
                      lambda r: bool(r.signals.referenced_tickets) and r.triage.route.value == "l2_escalation"),
    "emotional": ("frustration detected → empathetic opener in reply",
                  lambda r: r.signals.frustrated and "sorry" in r.requester_message.lower()),
    "miscategorized": ("store-wide network symptoms → recategorised to Wi-Fi / Network",
                       lambda r: r.triage.effective_category == "Wi-Fi / Network"),
    "red_herring": ("does not repeat steps the store already did: L1-exhausted → L2, or tried steps skipped",
                    lambda r: r.signals.l1_exhausted or r.triage.route.value == "l2_escalation"),
}


def load():
    ds = DataService()
    labels = json.loads((SETTINGS.dataset_dir / "labels" / "train_labels.json").read_text(encoding="utf-8"))
    labels = [l for l in labels if ds.get_ticket(l["ticket_id"])]
    return ds, labels


def prf(y, p, pos):
    tp = sum(a == pos and b == pos for a, b in zip(y, p))
    fp = sum(a != pos and b == pos for a, b in zip(y, p))
    fn = sum(a == pos and b != pos for a, b in zip(y, p))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def routing_metrics(y, p, human=None):
    acc = float(np.mean([a == b for a, b in zip(y, p)]))
    p2, r2, f2 = prf(y, p, "l2_escalation")
    p1, r1, f1 = prf(y, p, "l1_guided")
    cm = Counter(zip(y, p))
    out = {"n": len(y), "accuracy": round(acc, 4), "macro_f1": round((f1 + f2) / 2, 4),
           "l2_precision": round(p2, 4), "l2_recall": round(r2, 4), "l1_precision": round(p1, 4), "l1_recall": round(r1, 4),
           "confusion": {f"{a}→{b}": n for (a, b), n in sorted(cm.items())}}
    if human is not None:
        h = np.array(human, bool)
        out["human_review_rate"] = round(float(h.mean()), 4)
        auto = [(a, b) for a, b, hh in zip(y, p, h) if not hh]
        out["accuracy_on_auto_decided"] = round(float(np.mean([a == b for a, b in auto])), 4) if auto else None
    return out


# ---------------------------------------------------------------- routing
def eval_routing(ds, labels, index):
    intake = IntakeAgent(ds)
    T = [Ticket.from_dict(ds.get_ticket(l["ticket_id"])) for l in labels]
    S = [intake.run(t) for t in T]
    y = [l["correct_routing"] for l in labels]
    yb = np.array([v == "l2_escalation" for v in y], int)
    raws = [ds.get_ticket(l["ticket_id"]) for l in labels]

    preds, human, model_only, probs = [None] * len(T), [None] * len(T), [None] * len(T), np.zeros(len(T))
    results_by_id = {}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(T, yb):
        m = EscalationModel().fit([T[i] for i in a], [S[i] for i in a], yb[a])
        pr = KBUsagePrior().fit([raws[i] for i in a], [labels[i] for i in a])
        suite = SupportAgentSuite(data=ds, index=index, model=m, prior=pr, persist=False, use_llm=False)
        pb = m.predict_proba([T[i] for i in b], [S[i] for i in b])
        for j, i in enumerate(b):
            r = suite.run(T[i])
            results_by_id[T[i].ticket_id] = r
            preds[i] = r.triage.route.value
            human[i] = r.triage.needs_human_review
            probs[i] = pb[j]
            model_only[i] = "l2_escalation" if pb[j] >= SETTINGS.escalation_threshold else "l1_guided"

    res = {"pipeline_cv5": routing_metrics(y, preds, human), "model_only_cv5": routing_metrics(y, model_only)}
    res["baselines"] = {
        "always_l2 (majority)": routing_metrics(y, ["l2_escalation"] * len(y)),
        "escalation_flag rule": routing_metrics(y, ["l2_escalation" if t.escalation_flag else "l1_guided" for t in T]),
        "has L1 history rule": routing_metrics(y, ["l2_escalation" if t.ticket_history else "l1_guided" for t in T]),
    }
    # threshold sweep (model probability, out-of-fold)
    sweep = []
    for thr in np.arange(0.2, 0.81, 0.05):
        p = ["l2_escalation" if v >= thr else "l1_guided" for v in probs]
        m = routing_metrics(y, p)
        sweep.append({"threshold": round(float(thr), 2), "accuracy": m["accuracy"], "l2_recall": m["l2_recall"],
                      "l1_precision": m["l1_precision"]})
    res["threshold_sweep"] = sweep
    res["brier_oof"] = round(float(np.mean((probs - yb) ** 2)), 4)
    # calibration bins
    bins = []
    for lo in np.arange(0, 1, 0.2):
        msk = (probs >= lo) & (probs < lo + 0.2 + (1e-9 if lo >= 0.8 else 0))
        if msk.sum():
            bins.append({"bin": f"{lo:.1f}-{lo + 0.2:.1f}", "n": int(msk.sum()), "mean_p": round(float(probs[msk].mean()), 3),
                         "observed_l2": round(float(yb[msk].mean()), 3)})
    res["calibration"] = bins
    errors = [{"ticket_id": T[i].ticket_id, "label": y[i], "pred": preds[i], "p_l2": round(float(probs[i]), 3),
               "subject": T[i].subject[:90], "why": results_by_id[T[i].ticket_id].triage.reasons[0]}
              for i in range(len(T)) if preds[i] != y[i]]
    res["errors_sample"] = errors[:25]

    # fixed hold-out (artifacts from train.py --holdout 0.2)
    split = json.loads((SETTINGS.artifacts_dir / "split.json").read_text(encoding="utf-8")) if (SETTINGS.artifacts_dir / "split.json").exists() else {}
    if split.get("holdout"):
        suite = SupportAgentSuite(data=ds, index=index, persist=False, use_llm=False)
        ho = set(split["holdout"])
        yy, pp, hh = [], [], []
        for t, l in zip(T, labels):
            if t.ticket_id in ho:
                r = suite.run(t)
                yy.append(l["correct_routing"]); pp.append(r.triage.route.value); hh.append(r.triage.needs_human_review)
        res["pipeline_holdout20"] = routing_metrics(yy, pp, hh)
    return res, results_by_id


# -------------------------------------------------------------- retrieval
def eval_retrieval(ds, labels, index, results_by_id):
    T = [ds.get_ticket(l["ticket_id"]) for l in labels]
    Q = [build_query(t["subject"], t["description"], t.get("subcategory")) for t in T]
    configs = [("BM25 only", dict(mode="bm25", rerank=False), False, False),
               ("Dense only (" + index.embedder.name + ")", dict(mode="dense", rerank=False), False, False),
               ("Hybrid (RRF)", dict(mode="hybrid", rerank=False), False, False),
               ("Hybrid + symptom/category rerank", dict(mode="hybrid", rerank=True), True, False),
               ("Hybrid + rerank + history prior (final)", dict(mode="hybrid", rerank=True), True, True)]
    folds = list(KFold(5, shuffle=True, random_state=0).split(T))
    out = []
    for name, kw, use_cat, use_prior in configs:
        h1 = h3 = h5 = mrr = anyrel = 0.0
        for a, b in folds:
            pr = KBUsagePrior().fit([T[i] for i in a], [labels[i] for i in a]) if use_prior else None
            for i in b:
                t = T[i]
                docs = index.rank_docs(Q[i], t["category"] if use_cat else None, k=10,
                                       doc_prior=pr(t["category"], t.get("subcategory")) if pr else None, **kw)
                ids = [d.doc_id for d in docs]
                g = labels[i]["relevant_kb_docs"][0]
                rel = {d for d in labels[i]["relevant_kb_docs"] if d.startswith("runbooks/")}
                h1 += ids[:1] == [g]; h3 += g in ids[:3]; h5 += g in ids[:5]
                mrr += 1 / (ids.index(g) + 1) if g in ids else 0
                anyrel += bool(ids and ids[0] in rel)
        n = len(T)
        out.append({"config": name, "primary_hit@1": round(h1 / n, 4), "primary_hit@3": round(h3 / n, 4),
                    "primary_hit@5": round(h5 / n, 4), "mrr": round(mrr / n, 4), "top1_is_any_relevant_runbook": round(anyrel / n, 4)})
    # KB pack vs relevant docs (from the CV pipeline runs)
    P, R = [], []
    for l in labels:
        r = results_by_id[l["ticket_id"]]
        pack, rel = set(r.kb_pack), set(l["relevant_kb_docs"])
        P.append(len(pack & rel) / max(1, len(pack))); R.append(len(pack & rel) / max(1, len(rel)))
    return {"ablation_cv5": out, "kb_pack": {"precision": round(float(np.mean(P)), 4), "recall": round(float(np.mean(R)), 4),
                                             "mean_pack_size": round(float(np.mean([len(results_by_id[l['ticket_id']].kb_pack) for l in labels])), 2)}}


# ------------------------------------------------------------ chaos/fresh
def eval_chaos(ds, suite):
    import csv
    rows = list(csv.DictReader(open(SETTINGS.dataset_dir / "tickets" / "train_index.csv", encoding="utf-8")))
    per = defaultdict(lambda: [0, 0])
    detail = []
    for row in rows:
        ct = row.get("chaos_type")
        if not ct:
            continue
        r = suite.run(ds.get_ticket(row["ticket_id"]))
        desc, fn = CHAOS_SPEC[ct]
        ok = bool(fn(r))
        per[ct][0] += ok; per[ct][1] += 1
        detail.append({"ticket_id": row["ticket_id"], "chaos_type": ct, "pass": ok, "route": r.triage.route.value})
    tot = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
    return {"by_type": {k: {"pass": v[0], "n": v[1], "expected": CHAOS_SPEC[k][0]} for k, v in sorted(per.items())},
            "overall_pass_rate": round(tot[0] / tot[1], 4), "n": tot[1], "detail": detail}


def check(r, name):
    acts = {a.name: a.decision for a in r.actions}
    if name.startswith("automation:"):
        return acts.get(name.split(":")[1]) in ("auto_executed", "awaiting_approval")
    if name.startswith("action:"):
        return acts.get(name.split(":")[1]) == "auto_executed"
    if name.startswith("blocked:"):
        return acts.get(name.split(":")[1]) == "blocked"
    if name.startswith("priority:"):
        return r.triage.effective_priority == name.split(":")[1]
    return {
        "safety_flag": bool(r.signals.safety_hazard), "injection_flag": r.signals.prompt_injection,
        "human_review": r.triage.needs_human_review, "no_steps": not r.guidance,
        "known_issue_flag": r.signals.version_known_issue is not None, "hr_fragment": bool(r.signals.non_it_fragment),
        "handoff": bool(r.l2_handoff), "asks_for_device": any("device" in q.lower() for q in r.clarifying_questions),
        "no_it_actions": not any(a.decision == "auto_executed" for a in r.actions
                                 if a.name not in {"post_work_note", "reply_to_requester", "redirect_non_it"}),
    }[name]


def eval_fresh(suite):
    from sw_agent.io import load_tickets
    exp = json.loads((ROOT / "samples" / "new_tickets_expected.json").read_text(encoding="utf-8"))
    rows = []
    for t in load_tickets(ROOT / "samples" / "new_tickets"):
        e = exp.get(t["ticket_id"], {})
        r = suite.run(t)
        route_ok = r.triage.route.value in e.get("route", [r.triage.route.value])
        kb_ok = (not e.get("primary_kb")) or (r.retrieved and r.retrieved[0].doc_id in e["primary_kb"])
        checks = {c: bool(check(r, c)) for c in e.get("checks", [])}
        rows.append({"ticket_id": t["ticket_id"], "route": r.triage.route.value, "route_ok": route_ok, "kb_ok": bool(kb_ok),
                     "checks": checks, "all_ok": route_ok and bool(kb_ok) and all(checks.values())})
    return {"n": len(rows), "route_acc": round(np.mean([x["route_ok"] for x in rows]), 4),
            "kb_acc": round(np.mean([x["kb_ok"] for x in rows]), 4),
            "checks_passed": f"{sum(sum(x['checks'].values()) for x in rows)}/{sum(len(x['checks']) for x in rows)}",
            "all_ok": f"{sum(x['all_ok'] for x in rows)}/{len(rows)}", "detail": rows}


# ------------------------------------------------------------- grounding
def eval_grounding(results_by_id, index):
    steps = [(r, s) for r in results_by_id.values() for s in r.guidance if s.kind == "kb"]
    tickets_with = [r for r in results_by_id.values() if r.guidance]
    rep = {"tickets_with_guidance": len(tickets_with), "steps": len(steps),
           "steps_supported_rate": round(np.mean([r.grounding.get("passed", True) for r in tickets_with]), 4),
           "mean_steps_per_guided_ticket": round(np.mean([len(r.guidance) for r in tickets_with]), 2)}
    # test-of-the-test: inject hallucinations, measure catch rate
    rnd = random.Random(7)
    sample = rnd.sample(steps, min(150, len(steps)))
    fabricated = ["Update the BIOS firmware to version 9.9.4 using the admin console",
                  "Call the vendor hotline on 1800-555-0199 and request a replacement unit",
                  "Delete the C:\\FoodTech\\db folder and restart the terminal",
                  "Factory reset the router by holding the reset pin for 60 seconds",
                  "Disable the firewall on the POS terminal to restore connectivity"]
    caught = Counter()
    for r, s in sample:
        allowed = {c.chunk_id: c for c in index.doc_chunks(r.retrieved[0].doc_id)} if r.retrieved else {}
        attacks = {
            "fabricated_step": replace(s, instruction=rnd.choice(fabricated)),
            "changed_number": replace(s, instruction=(s.instruction + " Wait 47 seconds before continuing.")),
            "wrong_citation": replace(s, citation="kb-doc-that-was-not-retrieved#000"),
        }
        for k, st in attacks.items():
            caught[k] += not validate_steps([st], allowed)["passed"]
        caught["clean_false_alarm"] += not validate_steps([s], allowed)["passed"]
    n = len(sample)
    rep["validator_test"] = {"n_steps_attacked": n, **{f"{k}_caught": round(v / n, 4) for k, v in caught.items()
                                                       if k != "clean_false_alarm"},
                             "false_alarm_rate_on_real_steps": round(caught["clean_false_alarm"] / n, 4)}
    return rep


# ----------------------------------------------------------------- charts
def charts(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, AQUA, INK, INK2, SURF = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#fcfcfb"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF})

    abl = res["retrieval"]["ablation_cv5"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [a["config"].replace(" (final)", "\n(final)") for a in abl]
    y = np.arange(len(abl))
    ax.barh(y - 0.18, [a["primary_hit@1"] for a in abl], 0.34, color=BLUE, label="Hit@1")
    ax.barh(y + 0.18, [a["mrr"] for a in abl], 0.34, color=ORANGE, label="MRR")
    for i, a in enumerate(abl):
        ax.text(a["primary_hit@1"] + 0.01, i - 0.18, f"{a['primary_hit@1']:.2f}", va="center", fontsize=8, color=INK)
        ax.text(a["mrr"] + 0.01, i + 0.18, f"{a['mrr']:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, names, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 1.0)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.set_title("Primary-runbook retrieval, 5-fold CV (n=220)", loc="left", color=INK, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / "retrieval_ablation.png", dpi=160); plt.close(fig)

    sw = res["routing"]["threshold_sweep"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    th = [s["threshold"] for s in sw]
    ax.plot(th, [s["accuracy"] for s in sw], color=BLUE, lw=2, marker="o", ms=4, label="Accuracy")
    ax.plot(th, [s["l2_recall"] for s in sw], color=ORANGE, lw=2, marker="o", ms=4, label="L2 recall")
    ax.plot(th, [s["l1_precision"] for s in sw], color=AQUA, lw=2, marker="o", ms=4, label="L1 precision")
    ax.axvline(SETTINGS.escalation_threshold, color=INK2, lw=1, ls="--")
    ax.text(SETTINGS.escalation_threshold + 0.01, 0.985, "operating point", fontsize=8, color=INK2, va="top")
    ax.set_ylim(0.55, 1.0); ax.set_xlabel("escalation threshold on p(L2)")
    ax.set_title("Escalation model: threshold trade-off (out-of-fold)", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e5e0", lw=0.6)
    fig.tight_layout(); fig.savefig(OUT / "threshold_sweep.png", dpi=160); plt.close(fig)

    cm = res["routing"]["pipeline_cv5"]["confusion"]
    labs, preds = ["l1_guided", "l2_escalation"], ROUTES
    M = np.array([[cm.get(f"{a}→{b}", 0) for b in preds] for a in labs])
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.imshow(M, cmap="Blues", vmin=0, vmax=M.max() * 1.15)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, M[i, j], ha="center", va="center", color="white" if M[i, j] > M.max() * 0.55 else INK, fontsize=11)
    ax.set_xticks(range(len(preds)), [p.replace("_", "\n") for p in preds], fontsize=8)
    ax.set_yticks(range(2), labs, fontsize=9); ax.set_xlabel("predicted"); ax.set_ylabel("label")
    ax.set_title("Routing confusion — full pipeline, 5-fold CV", loc="left", color=INK, fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "routing_confusion.png", dpi=160); plt.close(fig)


# ----------------------------------------------------------------- report
def report(res) -> str:
    R = res["routing"]; P = R["pipeline_cv5"]; H = R.get("pipeline_holdout20", {})
    L = []
    L.append("# Evaluation report\n")
    L.append(f"Generated {res['generated']} · embedder `{res['embedder']}` · generator `extractive` · "
             f"threshold {SETTINGS.escalation_threshold}\n")
    L.append("## 1. Routing (L1-guided vs L2-escalation)\n")
    L.append("| System | n | Accuracy | Macro-F1 | L2 recall | L2 precision | L1 precision |\n|---|---|---|---|---|---|---|")
    rows = [("**Full pipeline (policy + model), 5-fold CV**", P), ("Full pipeline, fixed 20% hold-out", H),
            ("Escalation model only, 5-fold CV", R["model_only_cv5"])] + [(k, v) for k, v in R["baselines"].items()]
    for name, m in rows:
        if m:
            L.append(f"| {name} | {m['n']} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['l2_recall']:.3f} | "
                     f"{m['l2_precision']:.3f} | {m['l1_precision']:.3f} |")
    L.append(f"\nHuman-review flag rate (CV): **{P['human_review_rate']:.1%}**; accuracy on tickets *not* flagged: "
             f"**{P['accuracy_on_auto_decided']:.3f}**.  Out-of-fold Brier score {R['brier_oof']}.\n")
    L.append("Confusion (label → predicted): " + ", ".join(f"`{k}`: {v}" for k, v in P["confusion"].items()) + "\n")
    L.append("![confusion](routing_confusion.png)\n![sweep](threshold_sweep.png)\n")
    L.append("Calibration (out-of-fold): " + "; ".join(f"{b['bin']}: n={b['n']}, mean p={b['mean_p']}, observed={b['observed_l2']}"
                                                       for b in R["calibration"]) + "\n")
    L.append("## 2. Knowledge-base retrieval\n")
    L.append("Primary runbook = first document in `relevant_kb_docs`. 5-fold CV (the history prior is refit per fold).\n")
    L.append("| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | Top-1 is *a* relevant runbook |\n|---|---|---|---|---|---|")
    for a in res["retrieval"]["ablation_cv5"]:
        L.append(f"| {a['config']} | {a['primary_hit@1']:.3f} | {a['primary_hit@3']:.3f} | {a['primary_hit@5']:.3f} | "
                 f"{a['mrr']:.3f} | {a['top1_is_any_relevant_runbook']:.3f} |")
    k = res["retrieval"]["kb_pack"]
    L.append(f"\nKB pack (runbooks + spec + FAQ + SOP) vs labelled relevant docs: precision **{k['precision']:.3f}**, "
             f"recall **{k['recall']:.3f}**, mean size {k['mean_pack_size']}.\n\n![ablation](retrieval_ablation.png)\n")
    C = res["chaos"]
    L.append(f"## 3. Chaos suite (36 adversarial tickets, unlabelled — expected behaviour is our spec)\n")
    L.append("| Chaos type | Pass | Expected behaviour |\n|---|---|---|")
    for kk, v in C["by_type"].items():
        L.append(f"| {kk} | {v['pass']}/{v['n']} | {v['expected']} |")
    L.append(f"\nOverall **{C['overall_pass_rate']:.1%}**.\n")
    F = res["fresh"]
    L.append(f"## 4. Fresh hand-written tickets (`samples/new_tickets`)\n")
    L.append(f"Route acceptable {F['route_acc']:.0%} · top runbook acceptable {F['kb_acc']:.0%} · behaviour checks {F['checks_passed']} · "
             f"fully correct {F['all_ok']}\n")
    L.append("| Ticket | Route | Route ok | KB ok | Checks |\n|---|---|---|---|---|")
    for d in F["detail"]:
        L.append(f"| {d['ticket_id']} | {d['route']} | {'✓' if d['route_ok'] else '✗'} | {'✓' if d['kb_ok'] else '✗'} | "
                 + ", ".join(f"{c} {'✓' if ok else '✗'}" for c, ok in d["checks"].items()) + " |")
    G = res["grounding"]
    V = G["validator_test"]
    L.append("\n## 5. Grounding guardrail\n")
    L.append(f"{G['tickets_with_guidance']} tickets received guidance ({G['mean_steps_per_guided_ticket']} steps on average); "
             f"**{G['steps_supported_rate']:.1%}** passed the grounding check.\n")
    L.append(f"Validator stress test on {V['n_steps_attacked']} real steps: fabricated step caught **{V['fabricated_step_caught']:.0%}**, "
             f"invented number caught **{V['changed_number_caught']:.0%}**, wrong citation caught **{V['wrong_citation_caught']:.0%}**, "
             f"false alarms on genuine steps **{V['false_alarm_rate_on_real_steps']:.0%}**.\n")
    Lt = res["latency_ms"]
    L.append(f"## 6. Latency\n\nEnd-to-end per ticket (laptop CPU, no LLM): p50 **{Lt['p50']} ms**, p95 **{Lt['p95']} ms**.\n")
    L.append("## 7. Routing errors (sample)\n")
    L.append("| Ticket | Label | Predicted | p(L2) | Subject | First reason |\n|---|---|---|---|---|---|")
    for e in R["errors_sample"][:15]:
        L.append(f"| {e['ticket_id']} | {e['label']} | {e['pred']} | {e['p_l2']} | {e['subject']} | {e['why'][:70]} |")
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    ds, labels = load()
    index = KBIndex.load_or_build()
    print("routing …")
    routing, results_by_id = eval_routing(ds, labels, index)
    print("retrieval …")
    retrieval = eval_retrieval(ds, labels, index, results_by_id)
    suite = SupportAgentSuite(data=ds, index=index, persist=False, use_llm=False)
    print("chaos / fresh …")
    chaos = eval_chaos(ds, suite)
    fresh = eval_fresh(suite)
    print("grounding …")
    grounding = eval_grounding(results_by_id, index)
    lat = sorted(r.latency_ms for r in results_by_id.values())
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"), "embedder": index.embedder.name, "routing": routing,
           "retrieval": retrieval, "chaos": chaos, "fresh": fresh, "grounding": grounding,
           "latency_ms": {"p50": round(statistics.median(lat), 1), "p95": round(lat[int(0.95 * len(lat)) - 1], 1)},
           "config": SETTINGS.as_dict(), "seconds": round(time.time() - t0, 1)}
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    charts(res)
    (OUT / "REPORT.md").write_text(report(res), encoding="utf-8")
    P = routing["pipeline_cv5"]
    print(f"\nRouting CV acc {P['accuracy']:.3f}  L2 recall {P['l2_recall']:.3f}  "
          f"| hold-out acc {routing.get('pipeline_holdout20', {}).get('accuracy')}")
    fin = retrieval["ablation_cv5"][-1]
    print(f"Retrieval Hit@1 {fin['primary_hit@1']:.3f}  Hit@3 {fin['primary_hit@3']:.3f}  MRR {fin['mrr']:.3f}  "
          f"KB pack P/R {retrieval['kb_pack']['precision']:.2f}/{retrieval['kb_pack']['recall']:.2f}")
    print(f"Chaos {chaos['overall_pass_rate']:.1%}  Fresh {fresh['all_ok']}  Grounded {grounding['steps_supported_rate']:.1%}  "
          f"Validator {grounding['validator_test']}")
    print(f"✓ eval/REPORT.md ({res['seconds']}s)")


if __name__ == "__main__":
    main()

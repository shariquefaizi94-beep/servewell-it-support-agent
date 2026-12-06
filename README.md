# ServeWell IT Support Agent Suite — POC

[![Stars](https://img.shields.io/github/stars/shariquefaizi94-beep/servewell-it-support-agent?style=social)](https://github.com/shariquefaizi94-beep/servewell-it-support-agent/stargazers)
[![Release](https://img.shields.io/github/v/release/shariquefaizi94-beep/servewell-it-support-agent?logo=github)](https://github.com/shariquefaizi94-beep/servewell-it-support-agent/releases/latest)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Offline](https://img.shields.io/badge/runs-offline%2C_no_API_key-159579)
![Grounding](https://img.shields.io/badge/grounded_steps-100%25-159579)

An agentic L1 IT-support system for **ServeWell Hospitality** (2,500+ QSR/retail stores), built as a proof of concept for the **phData Intelligence Platform**. It takes a raw incident and, in about 70 ms on a laptop CPU:

1. **validates and enriches** it (CMDB asset, store, SLA, version matrix with known bugs, referenced or repeat tickets),
2. **retrieves** the right runbook with hybrid search,
3. **routes** it (L1-guided / L2-escalation / needs-clarification / non-IT) and recomputes priority using the escalation SOP,
4. writes **grounded step-by-step guidance**, where every step cites the runbook section it came from,
5. **proposes actions** (ITSM updates, pre-approved automations) that a deterministic policy auto-runs, holds for approval or blocks,
6. writes **three messages**: one to the store, a ticket work note and an L2 hand-off package,
7. records a **full audit trace** of every step.

It runs fully offline with **no API key**. An LLM can be switched on to make the wording more natural. A grounding check still gates its output, and the system falls back to verbatim runbook steps if that check fails.

> [!TIP]
> Building a support or RAG agent? **[Star this repo](https://github.com/shariquefaizi94-beep/servewell-it-support-agent/stargazers)** to keep it handy, and fork it — the whole pipeline, evaluation and guardrails run locally in seconds.

```
make setup      # pip install -r requirements.txt   (numpy, scipy, scikit-learn, rich, streamlit, pytest, matplotlib)
make train      # build KB index + history prior + escalation model   (~3 s)
make demo       # one narrated ticket in the terminal
make ui         # Streamlit demo UI
make eval       # full evaluation → eval/REPORT.md
make test       # 10 behavioural tests
```

---

## Results (from `eval/REPORT.md`, reproducible with `make eval`)

| What | Metric | Result |
|---|---|---|
| **Routing** (full pipeline, 5-fold CV, n=220) | accuracy · L2 recall · L1 precision | **0.873 · 0.951 · 0.889** |
| Routing, fixed 20% hold-out (n=44) | accuracy | **0.932** |
| Routing baselines | always-L2 / "has L1 history" rule | 0.650 / 0.764 |
| **KB retrieval** (primary runbook, 5-fold CV) | Hit@1 · Hit@3 · MRR | **0.823 · 0.959 · 0.893** |
| KB retrieval without history prior | Hit@1 · MRR | 0.668 · 0.785 |
| Chaos suite (36 adversarial tickets) | pass rate vs. our behaviour spec | **35/36** |
| Fresh hand-written tickets (12) | fully correct (route + runbook + checks) | **12/12** |
| Grounding | steps passing the check | **100%** (874 steps) |
| Grounding validator stress test | fabricated · altered-number · wrong-citation caught · false alarms | **99% · 100% · 100% · 0%** |
| Latency | p50 / p95 per ticket | **67 ms / 104 ms** |

Read these honestly: routing accuracy on 220 synthetic tickets carries roughly ±4–5 pts of uncertainty. The chaos and fresh-ticket expectations are *our* specification, not hidden labels. Section "Limitations" lists what these numbers don't prove.

---

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/architecture-dark.svg">
    <img src="assets/diagrams/architecture-light.svg" alt="ServeWell pipeline: a store ticket goes through intake and enrichment (with CMDB, SLA and version-matrix lookups), hybrid retrieval over the runbook knowledge base, triage and routing, and resolution; an optional LLM rewrite must pass the grounding validator or falls back to verbatim runbook steps; communication writes the store message, work note and L2 hand-off; the action policy auto-runs, holds or blocks proposed actions and records them in the ITSM outbox and per-ticket traces" width="560">
  </picture>
</p>

Six agents run as a fixed state machine. The optional LLM can only reword guidance, and its output must pass the grounding validator; the action policy decides in code what runs automatically, what waits for approval and what is blocked.

<sub>Diagram made with [Archify](https://github.com/tt-a1i/archify); every component is traced to the source lines that implement it in [`assets/diagrams/architecture.archify.json`](assets/diagrams/architecture.archify.json).</sub>

<details>
<summary>Target deployment on the Intelligence Platform (text version)</summary>

```mermaid
flowchart LR
  subgraph Sources["ServeWell systems (via Intelligence Platform)"]
    ITSM[(ServiceNow tickets)]:::d
    CMDB[(CMDB / assets)]:::d
    SLA[(SLA matrix)]:::d
    KB[(Runbooks · FAQs · SOPs · specs)]:::d
  end
  subgraph Platform["phData Intelligence Platform — shared services"]
    SEM[Semantic layer / typed data tools]
    IDX[Hybrid KB index<br/>BM25 + dense + RRF]
    GW[Model gateway]
    OBS[Observability / audit]
    ACT[ITSM + automation endpoints]
  end
  subgraph Suite["IT Support Agent Suite (this repo)"]
    IN[1 Intake &<br/>Enrichment] --> RET[2 Retrieval] --> TRI[3 Triage &<br/>Routing] --> RES[4 Resolution /<br/>Clarify / Hand-off] --> COM[5 Communication] --> ACTN[6 Action<br/>policy]
    RES -. grounding check .-> RES
  end
  ITSM & CMDB & SLA --> SEM --> IN
  KB --> IDX --> RET
  RES -.optional.-> GW
  ACTN --> ACT
  Suite --> OBS
  classDef d fill:#eef4fc,stroke:#2a78d6
```

</details>

| Agent | Responsibility | Tools vs. reasoning |
|---|---|---|
| **Intake & Enrichment** (`agents/intake.py`) | Validate asset/store, look up SLA, version-matrix known bugs, referenced and repeat tickets; detect vague, non-IT, safety, prompt-injection, frustration, mis-categorisation and "already tried everything" | **Tools only** (key lookups) plus deterministic detectors |
| **Retrieval** (`retrieval/`) | Structure-aware chunks → BM25 + dense → RRF → doc-level rerank (symptom similarity, soft category prior, *history prior*) → confidence | Search; no generation |
| **Triage & Routing** (`agents/triage.py`) | Ordered policy rules for hard cases, then a calibrated escalation model with a cost-aware threshold and an uncertainty band that sends close calls to a human; SOP priority overrides | Rules plus a small learned model (explainable per decision) |
| **Resolution** (`agents/resolver.py`) | KB pack (runbooks + spec for the asset's make + category FAQ + SOP); cited steps from Immediate → Diagnosis → Resolution; skips L2-only sections and steps the store already did | Extractive by default; optional LLM rewrite, gated by grounding |
| **Communication** (`agents/communicator.py`) | Store message (plain, empathetic when needed, SLA commitment), ticket work note, L2 hand-off per SOP Step 5; PII redaction | Templates, because commitments must be exact |
| **Action policy** (`platform/itsm.py`) | Catalogue of actions with risk tiers. Auto / awaiting approval / blocked decided **in code** | Deterministic policy |
| **Orchestrator** (`agents/orchestrator.py`) | Fixed state machine; typed state; one trace per ticket | — |

### Where the autonomy line is drawn

| Auto-executed | Needs a human | Never |
|---|---|---|
| Work notes, replies, KB attachments, category correction, priority *raise*, clarification requests, escalation to L2, paging on-call for P1, read-only remote diagnostics, pre-approved device fixes (print-spooler restart, DHCP pool expansion) when the asset is verified | Anything that can take a store offline (router reboot), POS service restart (store must confirm no open transaction), any device change when routing is uncertain or the ticket is with L2 | Closing a ticket (the requester must confirm), actions on unverified assets, any device action on a ticket containing instruction-like text, IT actions on non-IT requests |

### Guardrails (all deterministic, all unit-tested)

* **Input:** CMDB asset validation; unsupported-system check against the version matrix; prompt-injection detection (ticket text is treated as data and device actions are disabled); safety-hazard detection (P1 + L2, no self-service steps); non-IT detection.
* **Retrieval:** L2-only sections are never shown to stores (e.g. *Upgrade Procedure (L2 Only)*, admin-credential sections); a minimum retrieval confidence is required before L1 guidance.
* **Output:** grounding validator (citation must be a retrieved chunk; ≥50% lexical support; no unsupported numbers or codes; no L2-only content). Ungrounded guidance is **withheld** and the ticket goes to human review. PII redaction covers phones, cards, emails and passwords.
* **Action:** risk-tiered policy (table above).

### Observability

Every run writes `runs/traces/<ticket>__<trace>.jsonl`: one span per agent with inputs, outputs, decision reasons, latency and the config, policy, embedder and model versions. Every proposed action and its policy decision goes to `runs/itsm_outbox.jsonl`. `artifacts/manifest.json` records the KB hash, model CV metrics and config, which serves as the model-registry entry.

---

### How a ticket is routed

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/triage-workflow-dark.svg">
    <img src="assets/diagrams/triage-workflow-light.svg" alt="ServeWell triage rules, checked in order: an HR or personal request goes to Non-IT; a safety hazard goes to L2 at priority P1; an unsupported system goes to L2; a vague ticket goes to Clarify; a ticket where L1 steps were already tried, or that recurs after a fix, goes to L2; otherwise the escalation model sends high-probability tickets, or tickets with no confident runbook, to L2 and the rest to L1 guided." width="820">
  </picture>
</p>

The first matching rule wins, and the escalation model is consulted only after every hard rule has passed. Near the threshold, or when a ticket contains instruction-like text, the decision is flagged for a human triager.

<sub>Made with [Archify](https://github.com/tt-a1i/archify); each step links to the code that implements it in [`assets/diagrams/triage-workflow.archify.json`](assets/diagrams/triage-workflow.archify.json).</sub>

## Running it

Fastest, with no Python setup: run the published container.

```bash
docker run --rm ghcr.io/shariquefaizi94-beep/servewell ticket --text "Receipt printer offline at counter 2" --store SW-0012
```

```bash
python run.py ticket INC-00015                                   # any ticket in ITSM history
python run.py ticket --file samples/new_tickets/NEW-003.json     # fresh ticket (safety hazard)
python run.py ticket --text "card machine says Comms Error" --store SW-0012
python run.py batch samples/new_tickets                          # dir / .json / .jsonl / index .csv
python run.py batch <test_dir_or_index.csv> --labels <test_labels.json> --out runs/test   # scores routing + top-1 runbook
```

`batch` writes one JSON result per ticket and a `summary.csv` file. If it gets a labels file in the provided schema, it also prints routing accuracy, top-1 runbook accuracy and a confusion table. The loader accepts the provided index CSV, which points at `raw/` while the files live in `train/`, and it tolerates missing or malformed fields.

**Before the unseen-test session:** run `make train`, which trains on all 220 labelled tickets (`make eval` leaves the full-data artifacts in place when it finishes).

### Optional upgrades
* `pip install sentence-transformers`: the index auto-switches to `BAAI/bge-small-en-v1.5` dense embeddings. The default is TF-IDF→SVD (LSA), so the POC runs air-gapped.
* `export SWA_LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=… SWA_LLM_MODEL=…` (or `openai`): an LLM rewrites the steps. Its output must pass the same grounding check, or the extractive steps are used.
* Every tunable is in `sw_agent/config.py` and can be overridden with an `SWA_*` environment variable (threshold, band, weights, chunk size…).

---

## Repository map

```
run.py                       CLI (ticket / batch)
app/streamlit_app.py         demo UI
sw_agent/
  config.py                  every tunable, versioned
  schemas.py                 typed contracts between agents
  agents/                    intake · triage · resolver · communicator · orchestrator
  retrieval/                 chunker · embeddings · index (BM25+dense+RRF+rerank) · prior
  guardrails/                detectors (input) · grounding (output)
  platform/                  simulated Intelligence Platform: data_service · itsm (+policy) · audit
  llm.py                     optional, dependency-free LLM client
scripts/train.py             build artifacts (+ --holdout)
scripts/evaluate.py          evaluation suite → eval/REPORT.md
scripts/make_samples.py      the 12 fresh tickets + expected behaviour
samples/new_tickets/         fresh tickets for the demo
tests/                       behavioural tests
docs/ARCHITECTURE.md         design, trade-offs, production mapping, scale-up plan
docs/DEMO_SCRIPT.md          30-minute walkthrough + Q&A prep
dataset/                     the provided synthetic data (unchanged)
```

## Limitations (candid)

* **Labels are synthetic and small** (220). The escalation threshold (0.25) was chosen on out-of-fold predictions. The untouched 20% hold-out confirms it, but nested CV or a live shadow pilot is the real test.
* **The history prior is the single biggest retrieval win** (+15 pts Hit@1). It learns ServeWell's conventions (e.g. *Zomato Down → sync-failure runbook*), which also means it inherits their mistakes and needs refreshing as runbooks change.
* **Hybrid < dense-only before reranking** with the LSA embedder, because BM25 and LSA are both lexical and correlated. With neural embeddings the hybrid should help more. This is untested here because there was no model download.
* **Detectors are rules.** They are precise on this data (0 false positives on 220 clean tickets) but their recall on new phrasings is unknown. Hinglish coverage is a small hand-made list. The production plan adds an LLM-classifier second opinion in shadow mode.
* **Extractive guidance is accurate but terse**, and sometimes shows UI-level steps. LLM mode improves readability but was not evaluated here (no key in the build environment).
* **Simulated platform.** ITSM/automation calls write to an outbox; nothing touches real systems.

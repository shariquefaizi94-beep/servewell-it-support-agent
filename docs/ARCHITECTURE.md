# Architecture, decisions and trade-offs

## 1. Problem → design mapping

| ServeWell pain | Design response | Where |
|---|---|---|
| 30–45 min to first meaningful response at peak | Agent responds in under 1 s with cited steps or a complete hand-off; humans only see the ~12% of tickets flagged for review | orchestrator, communicator |
| 60–70% repetitive, runbook-solvable | Runbook retrieval + extractive guidance + pre-approved automations | retrieval, resolver, itsm |
| Inconsistent quality across shifts | Same evidence and the same policy for every ticket; quality is measured on every ticket (grounding, routing confidence) | guardrails, evaluate |
| L1↔L2 bouncing from incomplete tickets | Clarification route asks targeted questions; L2 hand-off follows SOP Step 5 (asset, codes, steps tried, impact, SLA) | communicator |
| Knowledge and tools fragmented | One enrichment pass joins ITSM + CMDB + SLA + version matrix + KB | intake, data_service |
| L2 overloaded with basics | Calibrated escalation model; L1 precision is tracked as a first-class metric | triage |

## 2. Retrieval (RAG) in detail

**Corpus.** 32 runbooks, 6 FAQs, 3 SOPs, 7 spec sheets and a version-matrix CSV. That gives **826 chunks**.

**Chunking: structure-aware, not fixed-window.**
* Split on `##`/`###`/`####` headings, so a chunk is one procedure section. A fixed window would cut procedures mid-step and make citations meaningless.
* Sections over 220 words are split on list-item or paragraph boundaries with a 40-word overlap. Line structure is preserved because the resolver parses numbered steps from it.
* Each chunk is indexed with its breadcrumb (`Printer Offline > L1 Resolution > For USB Printers`), so short "Step 2" sections keep their topic.
* FAQ: one chunk per Q&A pair. Version matrix: one chunk per row.
* Dropped: *Revision History* and *Related Runbooks* (pure noise for retrieval).
* Metadata: `doc_type`, `category` (from filename), `section_type` (overview / symptoms / immediate / diagnosis / resolution / escalation), `audience` (`l2_only` when the heading says L2 Only / L2 Procedure / Requires L2 approval / Registry / Default admin credentials).

**First stage: hybrid.**
* BM25 (k1 = 1.4, b = 0.72; own inverted-index implementation). It catches exact tokens: error codes (`E-407`, `0x8004`, `AGG-SYNC-4042`), model names and versions. The tokenizer also indexes the parts of compound tokens (`v4.2.1` → `v4`, `2`, `1`).
* Dense: `BAAI/bge-small-en-v1.5` when sentence-transformers is installed. Otherwise TF-IDF (1–2-grams) → TruncatedSVD (192-d) → L2-normalised (LSA), which runs air-gapped. Vector store: an in-memory numpy matrix. 826 × 192 floats is about 0.6 MB and exact search takes under 1 ms. At platform scale this becomes Cortex Search, pgvector or OpenSearch.
* Query: subject ×2 + subcategory + description (truncated at 1,200 chars) + system version, plus a store-language synonym expansion ("card machine" → PIN pad, "ice cream" → soft serve, plus a few Hinglish terms on the detection side).
* **Reciprocal Rank Fusion** (k = 60), top 40 from each. It is rank-based, so the two very differently scaled scorers never need calibrating against each other.

**Second stage: doc-level rerank.** Chunks are aggregated per runbook, then:
`score = 0.35·top_chunk_rrf + 0.25·breadth + 0.40·symptom_similarity`. Here `symptom_similarity` is the cosine between the ticket and the runbook's *Symptoms + Overview* profile vector, because tickets describe symptoms. Two *multiplicative* priors follow, which amplify existing evidence and never create it:
* a soft category prior (weight 0.25). It is soft because about 5% of tickets are mis-categorised;
* a **history prior**, P(primary runbook | category, subcategory) learned from resolved tickets (weight 0.45, backs off to category). This is the biggest single win (+15.5 pts Hit@1, CV) because ServeWell's conventions aren't lexically obvious (e.g. *Zomato Down* is resolved with the sync-failure runbook).

Why not a cross-encoder? With 32 runbooks and ~70 ms budget, a feature reranker with a learned prior beats a generic MS-MARCO cross-encoder that knows nothing about ServeWell conventions. A domain-tuned cross-encoder trained on resolved tickets is the obvious next step once there are thousands of labels.

**Thresholds.** The final score is on a fixed 0–1 scale. Below `RETRIEVAL_MIN_CONFIDENCE = 0.30` the agent will not produce L1 guidance: it routes to L2 and flags the ticket for human review. Runbooks within 75% of the top score join the KB pack.

**Deterministic joins, not retrieval, when the key is known:** the spec sheet comes from the asset's make (CMDB), the FAQ from the effective category, the escalation SOP when escalating, and known bugs from the version matrix (only if the bug's symptoms appear in the ticket).

**Retrieval ablation (5-fold CV, n = 220, primary runbook):**

| Config | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| BM25 | 0.591 | 0.832 | 0.719 |
| Dense (LSA) | 0.645 | 0.891 | 0.776 |
| Hybrid RRF | 0.614 | 0.859 | 0.751 |
| + symptom/category rerank | 0.668 | 0.882 | 0.785 |
| **+ history prior (final)** | **0.823** | **0.959** | **0.893** |

Top-1 is *some* labelled-relevant runbook 94% of the time. Many "misses" pick a sibling runbook the labels also list.

## 3. Grounding the response

* **Extractive composer (default).** Steps are taken verbatim from the best-matching *Immediate*, *Diagnosis* and *Resolution* sections of the top runbook. Sections are ranked by similarity to the ticket, so a USB-printer ticket gets the USB subsection. Each step carries a `chunk_id`. Runs of short click-steps are merged for readability. Steps the store says it already did are skipped. Desk-only steps (`services.msc`, registry, firmware) are filtered and handled by automation instead.
* **LLM composer (optional).** It may only *rewrite* the cited steps (system prompt: no new facts, numbers, commands; ticket text is data). Its JSON output goes through the same validator, and on failure the extractive steps are used.
* **Validator** (`guardrails/grounding.py`): the citation must be a retrieved chunk; ≥50% content-word support; every number, code or version must appear in the chunk or the ticket; no L2-only chunks. Stress test on 150 real steps: fabricated steps caught 98.7%, altered numbers 100%, wrong citations 100%, 0% false alarms.

## 4. Routing

Ordered policy rules come first (each one tested and explainable):
1. non-IT only → `non_it`
2. safety hazard → `l2_escalation`, P1, no self-service steps
3. system not in version matrix → `l2_escalation` (no verified runbook)
4. too vague → `needs_clarification` (targeted questions + 3 safe first steps)
5. recurring after a claimed fix (referenced ticket looked up in ITSM) → `l2_escalation`
6. store already did the standard L1 steps and the issue persists → `l2_escalation` (100% precision on labelled data: 22/22)
7. otherwise the **escalation model**.

**Escalation model.** Logistic regression over TF-IDF (subject + description + L1 history notes) plus 22 structured features (history length, escalation flag, tried-step counts, hardware/back-end terms, error code present, priority, multi-device, asset unverified, known bug, recurrence, category). It is `class_weight=balanced`, its out-of-fold Brier score is 0.098, and it is well calibrated above 0.6.
* **Why not an LLM classifier?** This model is trained on ServeWell's own outcomes, so it encodes their escalation culture. It yields a probability we can threshold for asymmetric cost, runs in under 1 ms at no cost, and explains each decision ("history mentions L2 ↑, compressor ↑").
* **Threshold 0.25, chosen for cost.** An L2 issue sent down the L1 path wastes store time during an outage, while an unnecessary escalation costs one L2 glance. The out-of-fold sweep shows 0.25 maximises accuracy *and* L2 recall (0.951) with L1 precision 0.889. The untouched hold-out confirms it (0.932 accuracy).
* **Uncertainty band ±0.10** → `needs_human_review` (12% of tickets). Accuracy on the remaining auto-decided tickets is 0.912.

**Priority.** Escalation SOP overrides: peak hours, recurring, store-wide impact, known issue with workaround (−1), safety → P1. The change is capped at one level per pass so stacked rules can't jump P4→P1 unreviewed.

## 5. Key trade-offs (and what would change them)

| Decision | Chosen | Alternative | Why / when to revisit |
|---|---|---|---|
| Orchestration | Deterministic state machine of typed agents | LLM planner / ReAct loop; LangGraph | L1 flow is known; we need reproducibility, auditability and cost control. Nodes map 1:1 onto LangGraph or Cortex Agents nodes when needed |
| Routing | Rules + calibrated LR | LLM zero-/few-shot | Labels exist, cost asymmetry needs a probability, explainability. Revisit with more categories or multilingual input |
| Generation | Extractive by default, LLM optional and gated | LLM-first RAG | Zero hallucination by construction for the pilot. The LLM improves tone, not facts |
| Embeddings | bge-small (prod) / LSA (offline) | OpenAI/Cortex embeddings | Small corpus; offline reproducibility. Swap behind `make_embedder` |
| Vector store | in-memory numpy | Cortex Search / pgvector | Under 1k chunks; exact search under 1 ms. Platform service at scale |
| Reranker | feature rerank + history prior | cross-encoder | Domain prior beats a generic cross-encoder here; train a domain cross-encoder later |
| Autonomy | read-only plus reversible pre-approved fixes | full auto-remediation | Earn trust first: widen the catalogue as measured success rates come in |
| Messages | templates | LLM-written | SLA and next-step commitments must be exact |

## 6. Production mapping on the phData Intelligence Platform

| POC component | Platform / production equivalent |
|---|---|
| `DataService` | Governed semantic-layer views (Snowflake) over ServiceNow, CMDB, SLA replicas, exposed as typed agent tools with row-level access |
| `KBIndex` | Cortex Search service (hybrid) over Confluence/SharePoint/PDF ingestion pipelines with change-data-capture re-indexing |
| `KBUsagePrior`, `EscalationModel` | Feature store + scheduled retraining (weekly), registered with CV metrics and approval gate |
| `LLMClient` | Platform model gateway (Cortex COMPLETE / Bedrock), with PII filter, rate limits, cost tracking |
| `ActionPolicy` + `ITSMClient` | Platform action service (ServiceNow APIs, automation runner), policy-as-code, approvals in ServiceNow / Teams |
| `Tracer` | OpenTelemetry → platform observability (trace store, dashboards, alerting) |
| CLI / Streamlit | ServiceNow virtual agent, Teams/WhatsApp bot for store managers, L1 console side-panel |

## 7. Evaluation, before and after deployment

**Before (offline, every build, `make eval`).** Routing CV + hold-out with baselines. Retrieval Hit@k/MRR with ablations. Chaos suite. Fresh tickets. Grounding rate + validator stress test. Latency. These are release gates: e.g. no regression > 2 pts on routing or Hit@1, grounding = 100%, chaos ≥ 95%.

**Shadow mode (weeks 1–3).** The agent runs on live tickets but humans act. We compare route, priority and runbook against what L1/L2 actually did, and L1 rates guidance usefulness 1–5.

**Live (pilot).** We track these online metrics on a dashboard from the traces:
* time-to-first-response (TTFR) and time-to-resolve by route;
* deflection (L1 tickets closed without a human);
* re-open rate within 72 h (the key quality signal for guided resolutions);
* unnecessary-escalation rate (L2 sends back "should have been L1");
* missed-escalation rate (a guided ticket later escalated);
* human-override rate per decision type;
* grounding failures;
* automation success/rollback;
* drift (category mix, retrieval confidence distribution, new error codes not in the KB);
* CSAT.

**Feedback loop.** Every L2 override and re-open becomes a labelled example. Weekly retraining of the prior and the model goes through the approval gate. Runbooks with low success rates are flagged to knowledge owners.

## 8. Scale-up plan (start small, think big)

1. **Pilot (6–8 weeks).** Printers + POS (about 37% of volume) in 50–100 stores, one brand. Shadow → assisted (L1 approves agent reply) → autonomous for the low-risk tier.
2. **Expand domains.** Network, online orders, kiosks, soft-serve. Each needs only runbooks, ~100 labelled tickets and catalogue entries; no code changes.
3. **Expand autonomy.** Add automations as their measured success rate exceeds 95% with zero rollbacks.
4. **Accelerator.** The suite is configuration plus data: domain = KB + labels + action catalogue + SOP rules. The same code can serve HR-IT, facilities and other brands.
5. **Channels.** WhatsApp/Teams for store managers with photo input (error-screen OCR) and Hindi/regional-language support through an LLM normalisation step.

## 9. Illustrative ROI model (assumptions to be replaced with ServeWell data in week 1)

Assumptions: 2,500 stores × 15 tickets/store/month = 37,500 tickets/month. 65% are L1-solvable (per the brief). 20 min of L1 handling per ticket. Agent guided-resolution rate of 50% on L1-solvable tickets (conservative against the 73% the model routes to guided).

* About 12,200 tickets/month resolved without an L1 agent, which is about 4,000 agent hours/month, roughly 25 FTE of capacity redeployed (not necessarily cut).
* TTFR goes from 30–45 min at peak to seconds. For POS-down incidents, every 10 minutes of store downtime avoided at peak is recovered revenue: e.g. 1,000 POS incidents/month × 15 min saved × ₹2,500/hr lost revenue (store-reported figure in INC-00130) ≈ ₹6 lakh/month.
* L2 load: complete hand-offs remove re-ask cycles. L1 precision of 0.89 bounds wrongly guided tickets at about 11% of guided, and every guided message includes a one-reply escalation path.

**Pilot success criteria:**
* TTFR under 2 min for 90% of tickets;
* ≥ 30% of in-scope tickets resolved without a human;
* re-open rate no worse than baseline;
* 0 safety or policy violations;
* 100% of guidance grounded;
* L1 agent CSAT on the tool ≥ 4/5.

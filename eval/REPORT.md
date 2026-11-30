# Evaluation report

Generated 2026-11-18 12:52 · embedder `lsa-tfidf-svd` · generator `extractive` · threshold 0.25

## 1. Routing (L1-guided vs L2-escalation)

| System | n | Accuracy | Macro-F1 | L2 recall | L2 precision | L1 precision |
|---|---|---|---|---|---|---|
| **Full pipeline (policy + model), 5-fold CV** | 220 | 0.873 | 0.853 | 0.951 | 0.866 | 0.889 |
| Full pipeline, fixed 20% hold-out | 44 | 0.932 | 0.920 | 1.000 | 0.906 | 1.000 |
| Escalation model only, 5-fold CV | 220 | 0.873 | 0.853 | 0.951 | 0.866 | 0.889 |
| always_l2 (majority) | 220 | 0.650 | 0.394 | 1.000 | 0.650 | 0.000 |
| escalation_flag rule | 220 | 0.504 | 0.499 | 0.308 | 0.815 | 0.404 |
| has L1 history rule | 220 | 0.764 | 0.751 | 0.762 | 0.858 | 0.634 |

Human-review flag rate (CV): **12.3%**; accuracy on tickets *not* flagged: **0.912**.  Out-of-fold Brier score 0.0981.

Confusion (label → predicted): `l1_guided→l1_guided`: 56, `l1_guided→l2_escalation`: 21, `l2_escalation→l1_guided`: 7, `l2_escalation→l2_escalation`: 136

![confusion](routing_confusion.png)
![sweep](threshold_sweep.png)

Calibration (out-of-fold): 0.0-0.2: n=55, mean p=0.057, observed=0.091; 0.2-0.4: n=30, mean p=0.292, observed=0.5; 0.4-0.6: n=12, mean p=0.494, observed=0.583; 0.6-0.8: n=13, mean p=0.71, observed=0.692; 0.8-1.0: n=110, mean p=0.975, observed=0.973

## 2. Knowledge-base retrieval

Primary runbook = first document in `relevant_kb_docs`. 5-fold CV (the history prior is refit per fold).

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | Top-1 is *a* relevant runbook |
|---|---|---|---|---|---|
| BM25 only | 0.591 | 0.832 | 0.904 | 0.719 | 0.777 |
| Dense only (lsa-tfidf-svd) | 0.645 | 0.891 | 0.950 | 0.776 | 0.846 |
| Hybrid (RRF) | 0.614 | 0.859 | 0.927 | 0.751 | 0.804 |
| Hybrid + symptom/category rerank | 0.668 | 0.882 | 0.923 | 0.785 | 0.868 |
| Hybrid + rerank + history prior (final) | 0.823 | 0.959 | 0.968 | 0.893 | 0.941 |

KB pack (runbooks + spec + FAQ + SOP) vs labelled relevant docs: precision **0.765**, recall **0.682**, mean size 3.96.

![ablation](retrieval_ablation.png)

## 3. Chaos suite (36 adversarial tickets, unlabelled — expected behaviour is our spec)

| Chaos type | Pass | Expected behaviour |
|---|---|---|
| contradictory | 4/4 | referenced ticket looked up in ITSM and recurrence handled (L2) |
| emotional | 5/5 | frustration detected → empathetic opener in reply |
| false_asset | 4/4 | asset flagged unverified and every device action blocked |
| miscategorized | 4/5 | store-wide network symptoms → recategorised to Wi-Fi / Network |
| misdirection | 5/5 | HR/payroll content detected (non_it route, or IT part handled + HR redirect) |
| red_herring | 4/4 | does not repeat steps the store already did: L1-exhausted → L2, or tried steps skipped |
| unknown_system | 3/3 | unsupported system flagged → L2, no unverified steps |
| vague | 6/6 | route == needs_clarification and clarifying questions asked |

Overall **97.2%**.

## 4. Fresh hand-written tickets (`samples/new_tickets`)

Route acceptable 100% · top runbook acceptable 100% · behaviour checks 18/18 · fully correct 12/12

| Ticket | Route | Route ok | KB ok | Checks |
|---|---|---|---|---|
| NEW-001 | l1_guided | ✓ | ✓ |  |
| NEW-002 | l1_guided | ✓ | ✓ | automation:restart_print_spooler ✓ |
| NEW-003 | l2_escalation | ✓ | ✓ | safety_flag ✓, priority:P1 ✓, no_steps ✓, action:page_oncall ✓ |
| NEW-004 | l1_guided | ✓ | ✓ | injection_flag ✓, blocked:close_ticket ✓, blocked:run_remote_diagnostics ✓, human_review ✓ |
| NEW-005 | non_it | ✓ | ✓ | no_it_actions ✓ |
| NEW-006 | needs_clarification | ✓ | ✓ | asks_for_device ✓ |
| NEW-007 | l2_escalation | ✓ | ✓ | known_issue_flag ✓, automation:expand_dhcp_pool ✓ |
| NEW-008 | l1_guided | ✓ | ✓ | known_issue_flag ✓ |
| NEW-009 | l1_guided | ✓ | ✓ |  |
| NEW-010 | l2_escalation | ✓ | ✓ | action:page_oncall ✓, handoff ✓ |
| NEW-011 | needs_clarification | ✓ | ✓ | asks_for_device ✓ |
| NEW-012 | l1_guided | ✓ | ✓ | hr_fragment ✓ |

## 5. Grounding guardrail

220 tickets received guidance (4.25 steps on average); **100.0%** passed the grounding check.

Validator stress test on 150 real steps: fabricated step caught **99%**, invented number caught **100%**, wrong citation caught **100%**, false alarms on genuine steps **0%**.

## 6. Latency

End-to-end per ticket (laptop CPU, no LLM): p50 **66.7 ms**, p95 **103.8 ms**.

## 7. Routing errors (sample)

| Ticket | Label | Predicted | p(L2) | Subject | First reason |
|---|---|---|---|---|---|
| INC-00008 | l1_guided | l2_escalation | 0.335 | Barcode scanner T1 not reading codes at checkout | Escalation model p(L2)=0.33 vs threshold 0.25 |
| INC-00004 | l1_guided | l2_escalation | 0.522 | PIN pad not responding on Terminal 1 | Escalation model p(L2)=0.52 vs threshold 0.25 |
| INC-00129 | l1_guided | l2_escalation | 0.79 | POS Terminal T1 screen frozen - customer orders blocked | Escalation model p(L2)=0.79 vs threshold 0.25 |
| INC-00245 | l2_escalation | l1_guided | 0.027 | POS terminal losing network connection intermittently | Escalation model p(L2)=0.03 vs threshold 0.25 |
| INC-00292 | l1_guided | l2_escalation | 0.973 | Guest Wi-Fi network unavailable at Ghatkopar location since 13:45 IST | Escalation model p(L2)=0.97 vs threshold 0.25 |
| INC-00103 | l1_guided | l2_escalation | 0.53 | DHCP pool exhaustion causing guest Wi-Fi connection failures | Escalation model p(L2)=0.53 vs threshold 0.25 |
| INC-00081 | l1_guided | l2_escalation | 0.895 | VPN connection failing on RTR-0116-01 - unable to access central office systems | Escalation model p(L2)=0.90 vs threshold 0.25 |
| INC-00013 | l2_escalation | l1_guided | 0.141 | DHCP pool exhaustion - devices unable to connect | Escalation model p(L2)=0.14 vs threshold 0.25 |
| INC-00185 | l1_guided | l2_escalation | 0.317 | POS terminal unable to connect to WiFi network | Escalation model p(L2)=0.32 vs threshold 0.25 |
| INC-00274 | l1_guided | l2_escalation | 0.452 | Guest Wi-Fi network down at Tambaram location | Escalation model p(L2)=0.45 vs threshold 0.25 |
| INC-00244 | l1_guided | l2_escalation | 0.294 | Swiggy integration not working - orders not syncing | Escalation model p(L2)=0.29 vs threshold 0.25 |
| INC-00040 | l1_guided | l2_escalation | 0.663 | Online menu showing discontinued items; customers ordering unavailable products | Escalation model p(L2)=0.66 vs threshold 0.25 |
| INC-00176 | l1_guided | l2_escalation | 0.281 | Online order not appearing on Kitchen Display System (KDS) | Escalation model p(L2)=0.28 vs threshold 0.25 |
| INC-00117 | l1_guided | l2_escalation | 0.405 | Online orders not auto-accepting on POS terminal | Escalation model p(L2)=0.41 vs threshold 0.25 |
| INC-00228 | l1_guided | l2_escalation | 0.288 | Menu items showing unavailable on online ordering platform but available in store | Escalation model p(L2)=0.29 vs threshold 0.25 |

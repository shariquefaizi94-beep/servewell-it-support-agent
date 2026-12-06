# Contributing

Thanks for your interest! The whole pipeline runs offline in seconds, so it's easy to experiment.

## Set up

```bash
git clone https://github.com/shariquefaizi94-beep/servewell-it-support-agent.git
cd servewell-it-support-agent
make setup     # install dependencies
make train     # build the KB index, history prior and escalation model (~3 s)
make test      # behavioural tests
make demo      # one narrated ticket in the terminal
make ui        # Streamlit demo UI
make eval      # full evaluation report in eval/REPORT.md
```

## Where things live

| Path | What it does |
|---|---|
| `sw_agent/agents/` | Intake, triage, resolver, communicator and the orchestrator state machine |
| `sw_agent/retrieval/` | Chunking, BM25 + dense index, rank fusion and the history prior |
| `sw_agent/guardrails/` | Deterministic detectors and the grounding validator |
| `sw_agent/platform/` | Data service, ITSM action policy and audit traces |
| `eval/`, `tests/` | Evaluation harness and behavioural tests |

## Good first contributions

- **New adversarial tickets** for the chaos suite, with the expected route and runbook
- **Detector improvements** (prompt injection, safety hazards, non-IT requests) with tests for both hits and false alarms
- **Retrieval experiments**: a different embedder or reranker, measured with `make eval`
- **Docs and UI** improvements in the Streamlit app

## Ground rules

- Guardrails stay deterministic; an LLM may reword guidance but never decide routing or actions.
- Every guidance step must cite a retrieved runbook chunk and pass the grounding validator.
- Report evaluation changes honestly, including regressions, and keep `make test` passing.

## Pull requests

Fork the repository, create a branch, make the change with tests, and open a pull request describing the problem, the change and how you measured it. For larger changes, open an [issue](https://github.com/shariquefaizi94-beep/servewell-it-support-agent/issues) first.

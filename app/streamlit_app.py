"""Demo UI:  streamlit run app/streamlit_app.py

Left: pick a ticket from ITSM history, a fresh sample, upload JSON, or type
one.  Right: what each agent did and why — the same objects the CLI prints.
"""
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sw_agent.agents.orchestrator import SupportAgentSuite  # noqa: E402
from sw_agent.io import load_tickets  # noqa: E402

st.set_page_config(page_title="ServeWell IT Support Agent", layout="wide")


@st.cache_resource
def suite():
    return SupportAgentSuite(persist=True)


S = suite()
st.title("ServeWell IT Support Agent Suite")
st.caption("POC on a simulated phData Intelligence Platform · every decision is grounded, policy-gated and traced")

with st.sidebar:
    src = st.radio("Ticket source", ["Fresh samples", "ITSM history", "Upload JSON", "Type a ticket"])
    ticket = None
    if src == "Fresh samples":
        samples = {t["ticket_id"]: t for t in load_tickets(ROOT / "samples" / "new_tickets")}
        k = st.selectbox("Ticket", list(samples), format_func=lambda x: f"{x} · {samples[x]['subject'][:45]}")
        ticket = samples[k]
    elif src == "ITSM history":
        ids = sorted(S.data.tickets)
        k = st.selectbox("Ticket", ids, index=ids.index("INC-00015") if "INC-00015" in ids else 0,
                         format_func=lambda x: f"{x} · {S.data.tickets[x]['subject'][:45]}")
        ticket = S.data.get_ticket(k)
    elif src == "Upload JSON":
        f = st.file_uploader("Ticket JSON", type=["json"])
        if f:
            d = json.loads(f.read())
            ticket = d[0] if isinstance(d, list) else d
    else:
        store = st.text_input("Store ID", "SW-0002")
        asset = st.text_input("Asset ID", "PRN-0002-P1")
        cat = st.selectbox("Category", ["Printers", "POS", "Wi-Fi / Network", "Online Orders", "Soft Serve", "Kiosks", ""])
        pri = st.selectbox("Priority", ["P3", "P2", "P1", "P4"])
        subj = st.text_input("Subject", "Receipt printer not printing")
        desc = st.text_area("Description", "Receipt printer at counter 1 shows offline. Orders go through but nothing prints.")
        ticket = {"ticket_id": "INC-DEMO", "store_id": store or None, "asset_id": asset or None, "category": cat or None,
                  "priority": pri, "subject": subj, "description": desc}
    go = st.button("Run agent", type="primary", use_container_width=True)

if ticket:
    with st.expander("Incoming ticket", expanded=not go):
        st.json(ticket)
if ticket and go:
    r = S.run(ticket)
    tri, sig = r.triage, r.signals
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Route", tri.route.value.replace("_", " "))
    c2.metric("Priority", tri.effective_priority, delta=None if tri.effective_priority == ticket.get("priority") else f"from {ticket.get('priority')}")
    c3.metric("p(needs L2)", f"{tri.escalation_probability:.2f}")
    c4.metric("Latency", f"{r.latency_ms:.0f} ms")
    if tri.needs_human_review:
        st.warning("Flagged for human review: " + " | ".join(x for x in tri.reasons if "human" in x.lower() or "band" in x.lower() or "instruction" in x.lower()))
    tabs = st.tabs(["Message to store", "Why (triage)", "Knowledge used", "Actions", "L2 hand-off", "Ticket note", "Raw"])
    with tabs[0]:
        st.text(r.requester_message)
    with tabs[1]:
        for x in tri.reasons + tri.priority_reasons:
            st.write("•", x)
        flags = {k: v for k, v in {
            "Asset verified in CMDB": sig.asset_found and sig.asset_store_match, "Supported system": sig.known_system,
            "Vague": sig.vague, "Non-IT only": sig.non_it_only, "HR content": bool(sig.non_it_fragment),
            "Safety hazard": sig.safety_hazard, "Prompt-injection text": sig.prompt_injection,
            "Recategorised": sig.category_mismatch, "Recurring after fix": sig.recurring_after_fix,
            "L1 steps exhausted": sig.l1_exhausted, "Frustrated": sig.frustrated,
            "Known version bug": (sig.version_known_issue or {}).get("known_bugs")}.items()}
        st.table({"signal": list(flags), "value": [str(v) for v in flags.values()]})
    with tabs[2]:
        st.write("**Runbook ranking**")
        st.table([{"doc": d.doc_id, "score": d.score, "why": d.why} for d in r.retrieved])
        st.write("**KB pack:**", ", ".join(r.kb_pack))
        g = r.grounding
        st.write(f"**Guidance** ({r.generator}) — grounding {g.get('n_supported', 0)}/{g.get('n_steps', 0)} "
                 + ("✅" if g.get("passed") else "❌"))
        for s in r.guidance:
            st.markdown(f"{s.n}. {s.instruction}  \n<small>⟨{s.source} · `{s.citation}`⟩</small>", unsafe_allow_html=True)
    with tabs[3]:
        st.table([{"action": a.name, "risk": a.risk, "decision": a.decision, "reason": a.reason} for a in r.actions])
    with tabs[4]:
        st.text(r.l2_handoff or "— not escalated —")
    with tabs[5]:
        st.text(r.ticket_note)
    with tabs[6]:
        from sw_agent.io import result_to_dict
        st.json(result_to_dict(r))
    st.caption(f"trace {r.trace_id} → runs/traces/")

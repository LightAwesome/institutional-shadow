# app.py — Streamlit entry point
# Run from project root: streamlit run app.py
"""
Institutional Shadow — Chat Interface
Two modes: Factual Q&A and "Ask Sarah" persona
"""
import streamlit as st
from src.query import build_chain, run_query


# ===== Page Config =====
st.set_page_config(
    page_title="Institutional Shadow",
    page_icon="🏛️",
    layout="centered",
)


# ===== Helper: render citation cards =====
def render_citations(citations: list, stale_warning: bool):
    """Display source citations with stale-knowledge badges."""
    if stale_warning:
        st.warning(
            "⚠️ Some sources are over 18 months old. "
            "Verify this information is still current.",
            icon="⏳",
        )

    if not citations:
        return

    with st.expander(f"📎 Sources ({len(citations)} documents)"):
        for c in citations:
            badge = "🟠 Aging" if c["is_stale"] else "🟢 Current"
            doc_icon = {
                "emails": "📧",
                "meeting_notes": "📝",
                "grants": "💰",
                "handover_memos": "📋",
            }.get(c["doc_type"], "📄")

            st.markdown(
                f"{doc_icon} **{c['source']}** · {c['date']} · {badge}"
            )
            st.caption(c["excerpt"])
            st.divider()


# ===== Sidebar =====
with st.sidebar:
    st.title("🏛️ Institutional Shadow")
    st.caption("AI-Powered Institutional Memory for BC Nonprofits")
    st.divider()

    # Persona toggle — the competitive moat
    persona = st.radio(
        "Response Mode",
        options=["factual", "mentor"],
        format_func=lambda x: "📋 Factual Answer" if x == "factual" else "👤 Ask Sarah",
        index=0,
        help=(
            "**Factual** returns a grounded Q&A answer. "
            "**Ask Sarah** channels the former coordinator's voice and experience."
        ),
    )

    st.divider()
    st.markdown("**Hastings Community Kitchen**")
    st.markdown("Est. 2018 · East Vancouver")
    st.markdown("Serves ~400 families/week")
    st.divider()
    st.caption("Built for SAP Hackathon 2026")
    st.caption("Powered by SAP HANA Cloud Vector Engine")


# ===== Session State Initialisation =====
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chains_loaded" not in st.session_state:
    with st.spinner("Loading knowledge base..."):
        st.session_state.chain_factual = build_chain("factual")
        st.session_state.chain_mentor = build_chain("mentor")
        st.session_state.chains_loaded = True


# ===== Pick active chain based on sidebar toggle =====
active_chain = (
    st.session_state.chain_mentor
    if persona == "mentor"
    else st.session_state.chain_factual
)


# ===== Suggested Questions (shown when chat is empty) =====
if not st.session_state.messages:
    st.markdown("### What would you like to know?")
    st.markdown(
        "*Ask anything about Hastings Community Kitchen's "
        "history, operations, or contacts.*"
    )

    suggested = [
        "How did we handle the 2023 heatwave food shortage?",
        "Who should I contact at Surrey Food Bank?",
        "What lessons did we learn from COVID contactless distribution?",
    ]

    cols = st.columns(len(suggested))
    for i, q in enumerate(suggested):
        if cols[i].button(q, key=f"suggest_{i}", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": q})
            st.rerun()


# ===== Render Chat History =====
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            render_citations(msg["citations"], msg.get("stale_warning", False))


# ===== Chat Input =====
if user_input := st.chat_input("Ask about the organization's history..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching institutional memory..."):
            result = run_query(
                question=user_input,
                chain=active_chain,
                persona=persona,
                use_cache=True,
            )

        st.markdown(result["answer"])
        render_citations(result["citations"], result["stale_warning"])

    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "citations": result["citations"],
        "stale_warning": result.get("stale_warning", False),
    })

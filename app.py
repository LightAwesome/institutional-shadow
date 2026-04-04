# app.py — Institutional Shadow: Enhanced Demo UIapp
# Run: streamlit run app.py
"""
Features:
  - Chat with two persona modes (Factual + Ask Sarah)
  - Live document upload → instant ingestion
  - 30-Day Onboarding Guide generator
  - Knowledge Health Dashboard
"""
import streamlit as st

from src.query import (build_chain, generate_onboarding_guide,
                       get_knowledge_stats, ingest_uploaded_file,
                       reset_vectorstore, run_query)
from src.scrubber import has_pii, redact_text

# ===================================================================
# Page Config
# ===================================================================
st.set_page_config(
    page_title="Institutional Shadow",
    page_icon="🏛️",
    layout="centered",
)


# ===================================================================
# Helpers
# ===================================================================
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
                "uploaded": "📤",
            }.get(c["doc_type"], "📄")

            st.markdown(f"{doc_icon} **{c['source']}** · {c['date']} · {badge}")

            excerpt = c["excerpt"]
            pii_detected = has_pii(excerpt)
            if privacy_mode and pii_detected:
                excerpt = redact_text(excerpt)
            if pii_detected:
                st.caption(f"🔒 PII detected | {excerpt}")
            else:
                st.caption(excerpt)

            st.divider()


# ===================================================================
# Sidebar (always visible)
# ===================================================================
with st.sidebar:
    st.title("🏛️ Institutional Shadow")
    st.caption("AI-Powered Institutional Memory for BC Nonprofits")
    st.divider()

    # --- Persona toggle ---
    persona = st.radio(
        "Response Mode",
        options=["factual", "mentor"],
        format_func=lambda x: "📋 Factual Answer" if x == "factual" else "👤 Ask Sarah",
        index=0,
        help=(
            "**Factual** returns a grounded Q&A answer.\n\n"
            "**Ask Sarah** channels the former coordinator's voice."
        ),
    )
    privacy_mode = st.toggle("🔒 Privacy Mode", value=False, help="Redact personal names in source citations")

    st.divider()

    # --- Live Document Upload ---
    st.markdown("**📤 Add New Document**")
    uploaded = st.file_uploader(
        "Upload a .txt file to the knowledge base",
        type=["txt", "pdf"],
        key="doc_upload",
        label_visibility="collapsed",
    )
    if uploaded is not None:
        upload_key = f"uploaded_{uploaded.name}"
        if upload_key not in st.session_state:
            with st.spinner(f"Ingesting {uploaded.name}..."):
                result = ingest_uploaded_file(uploaded)
            if result["status"] == "ingested":
                st.success(f"✓ {result['filename']} → {result['chunks']} chunks")
                st.session_state[upload_key] = True
                # Reset vectorstore + rebuild chains so new doc is searchable
                reset_vectorstore()
                st.session_state.chain_factual = build_chain("factual")
                st.session_state.chain_mentor = build_chain("mentor")
            else:
                st.error(f"Failed: {result['status']}")

    st.divider()
    st.markdown("**Hastings Community Kitchen**")
    st.markdown("Est. 2018 · East Vancouver")
    st.markdown("Serves ~400 families/week")
    st.markdown("🌐 *Responds in any language*")
    st.divider()
    st.caption("Built for SAP Hackathon 2026")
    st.caption("Powered by SAP HANA Cloud Vector Engine")


# ===================================================================
# Session State
# ===================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chains_loaded" not in st.session_state:
    with st.spinner("Loading knowledge base..."):
        st.session_state.chain_factual = build_chain("factual")
        st.session_state.chain_mentor = build_chain("mentor")
        st.session_state.chains_loaded = True

active_chain = (
    st.session_state.chain_mentor
    if persona == "mentor"
    else st.session_state.chain_factual
)


# ===================================================================
# Main Content — Tabs
# ===================================================================
tab_chat, tab_onboarding, tab_dashboard = st.tabs(
    ["💬 Chat", "📋 Onboarding Guide", "📊 Knowledge Health"]
)


# -------------------------------------------------------------------
# TAB 1: Chat
# -------------------------------------------------------------------
with tab_chat:
    # Suggested questions (only when chat is empty)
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

    # Chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                render_citations(msg["citations"], msg.get("stale_warning", False))

    # Chat input
    if user_input := st.chat_input("Ask about the organization's history..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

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

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "citations": result["citations"],
                "stale_warning": result.get("stale_warning", False),
            }
        )


# -------------------------------------------------------------------
# TAB 2: Onboarding Guide Generator
# -------------------------------------------------------------------
with tab_onboarding:
    st.markdown("### 📋 30-Day Onboarding Guide Generator")
    st.markdown(
        "Generate a structured onboarding plan for a new coordinator, "
        "drawn entirely from the organization's institutional memory."
    )
    st.markdown("*This replaces the handover meeting that never happened.*")

    if st.button(
        "🚀 Generate Onboarding Guide", type="primary", use_container_width=True
    ):
        with st.spinner("Synthesizing institutional knowledge into onboarding plan..."):
            guide_result = generate_onboarding_guide()

        st.markdown("---")
        st.markdown(guide_result["guide"])
        st.markdown("---")
        render_citations(guide_result["citations"], guide_result["stale_warning"])

        st.download_button(
            label="📥 Download as Markdown",
            data=guide_result["guide"],
            file_name="onboarding_guide_hastings_kitchen.md",
            mime="text/markdown",
        )


# -------------------------------------------------------------------
# TAB 3: Knowledge Health Dashboard
# -------------------------------------------------------------------
with tab_dashboard:
    st.markdown("### 📊 Knowledge Health Dashboard")
    st.markdown("Overview of the institutional memory currently captured.")

    if st.button("🔄 Refresh Stats", use_container_width=True):
        st.session_state.pop("kb_stats", None)

    if "kb_stats" not in st.session_state:
        with st.spinner("Analyzing knowledge base..."):
            st.session_state.kb_stats = get_knowledge_stats()

    stats = st.session_state.kb_stats

    if stats.get("error"):
        st.error(f"Could not read knowledge base: {stats['error']}")
    else:
        # Metric cards
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📄 Documents", stats["total_documents"])
        c2.metric("🧩 Chunks", stats["total_chunks"])
        c3.metric("🟢 Current", stats["current_documents"])
        c4.metric("🟠 Aging", stats["stale_documents"])

        # Date range
        dr = stats["date_range"]
        if dr[0] != "N/A":
            st.markdown(f"**Coverage period:** {dr[0]} to {dr[1]}")

        # Document type breakdown
        st.markdown("#### Document Types")
        doc_types = stats.get("doc_types", {})
        if doc_types:
            type_labels = {
                "emails": "📧 Emails",
                "meeting_notes": "📝 Meeting Notes",
                "grants": "💰 Grants",
                "handover_memos": "📋 Handover Memos",
                "uploaded": "📤 Uploaded",
            }
            for dt, count in sorted(doc_types.items(), key=lambda x: -x[1]):
                label = type_labels.get(dt, f"📄 {dt.replace('_', ' ').title()}")
                st.markdown(f"{label}: **{count}** chunks")

        # Document inventory
        st.markdown("#### All Documents")
        docs = stats.get("documents", [])
        if docs:
            for d in docs:
                badge = "🟠" if d["is_stale"] else "🟢"
                dt_icon = {
                    "emails": "📧",
                    "meeting_notes": "📝",
                    "grants": "💰",
                    "handover_memos": "📋",
                    "uploaded": "📤",
                }.get(d["doc_type"], "📄")
                st.markdown(
                    f"{badge} {dt_icon} **{d['source']}** · {d['doc_date'][:10]}"
                )
        else:
            st.info("No documents found. Run ingestion first.")

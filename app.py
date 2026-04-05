# app.py — Institutional Shadow: Enhanced Demo UIapp
# Run: streamlit run app.py

"""
Features:
  - Chat with two persona modes (Factual + Ask Sarah)
  - Live document upload → instant ingestion
  - 30-Day Onboarding Guide generator
  - Knowledge Health Dashboard
"""

import os

import streamlit as st

from src.query import (build_chain, generate_onboarding_guide,
                       get_knowledge_stats, ingest_uploaded_file,
                       reset_vectorstore, run_query)
from src.scrubber import has_pii, redact_text

# ===================================================================
# Page Config
# ===================================================================
# st.set_page_config(
#     page_title="Institutional Shadow",
#     page_icon="🏛️",
#     layout="wide",
# )

st.set_page_config(
    page_title="Rootstock",
    page_icon="🌿",
    layout="wide",
)

with open("assets/style.css") as css:
    st.markdown(f"<style>{css.read()}</style>", unsafe_allow_html=True)

# ===================================================================
# Helpers
# ===================================================================
def rebuild_chains() -> None:
    """Rebuild both persona chains after ingestion/reset."""
    reset_vectorstore()
    st.session_state.chain_factual = build_chain("factual")
    st.session_state.chain_mentor = build_chain("mentor")


def render_citations(citations: list, stale_warning: bool, privacy_mode: bool) -> None:
    """Display source citations with stale-knowledge badges."""
    if stale_warning:
        st.warning(
            "⚠️ Some sources are over 18 months old. Verify this information is still current.",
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
                "drive": "☁️",
                "slack": "💬",
                "email": "📧",
            }.get(c.get("doc_type", ""), "📄")

            st.markdown(f"{doc_icon} **{c['source']}** · {c['date']} · {badge}")

            excerpt = c.get("excerpt", "")
            pii_detected = has_pii(excerpt)

            if privacy_mode and pii_detected:
                excerpt = redact_text(excerpt)

            if pii_detected:
                st.caption(f"🔒 PII detected | {excerpt}")
            else:
                st.caption(excerpt)

            st.divider()


def run_and_render_query(question: str, chain, persona: str, privacy_mode: bool) -> None:
    """Run a query, render it, and store assistant output."""
    with st.chat_message("assistant"):
        with st.spinner("Searching institutional memory..."):
            result = run_query(
                question=question,
                chain=chain,
                persona=persona,
                use_cache=True,
            )

        st.markdown(result["answer"])
        render_citations(result["citations"], result["stale_warning"], privacy_mode)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "citations": result["citations"],
            "stale_warning": result.get("stale_warning", False),
        }
    )


# ===================================================================
# Session State
# ===================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "chains_loaded" not in st.session_state:
    with st.spinner("Loading knowledge base..."):
        st.session_state.chain_factual = build_chain("factual")
        st.session_state.chain_mentor = build_chain("mentor")
        st.session_state.chains_loaded = True


# ===================================================================
# Sidebar
# ===================================================================
with st.sidebar:
    st.title("🌿 Rootstock")
    st.caption("The knowledge that stays when people leave.")
    st.divider()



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

    privacy_mode = st.toggle(
        "🔒 Privacy Mode",
        value=False,
        help="Redact personal names in source citations",
    )

    st.divider()
    st.markdown("**📥 Knowledge Sources**")

    # ---------------- Email ----------------
    email_configured = bool(
        os.getenv("GMAIL_CREDENTIALS_PATH") or os.path.exists("credentials.json")
    )
    if email_configured:
        if st.button("📧 Sync Email", use_container_width=True):
            try:
                from src.connectors.email_connector import fetch_labeled_emails

                with st.spinner("Fetching emails..."):
                    docs = fetch_labeled_emails()

                if docs:
                    from src.query import ingest_connector_docs

                    chunks = ingest_connector_docs(docs)
                    rebuild_chains()
                    st.success(f"📧 {len(docs)} emails → {chunks} chunks")
                else:
                    st.info("No new labeled emails found")
            except Exception as e:
                st.error(f"Email sync failed: {e}")
    else:
        st.caption("📧 Email · ○ Not configured")

    # ---------------- Slack ----------------
    slack_configured = bool(os.getenv("SLACK_BOT_TOKEN") and os.getenv("SLACK_CHANNEL_IDS"))
    if slack_configured:
        if st.button("💬 Sync Slack", use_container_width=True):
            try:
                from src.connectors.slack_connector import fetch_slack_docs

                with st.spinner("Fetching 🧠 messages..."):
                    docs = fetch_slack_docs()

                if docs:
                    from src.query import ingest_connector_docs

                    chunks = ingest_connector_docs(docs)
                    rebuild_chains()
                    st.success(f"💬 {len(docs)} messages → {chunks} chunks")
                else:
                    st.info("No 🧠-reacted messages found")
            except Exception as e:
                st.error(f"Slack sync failed: {e}")
    else:
        st.caption("💬 Slack · ○ Not configured")

    # ---------------- Google Drive ----------------
    drive_configured = bool(os.getenv("GDRIVE_FOLDER_ID"))
    if drive_configured:
        if st.button("☁️ Sync Drive", use_container_width=True):
            try:
                from src.connectors.drive_connector import fetch_drive_files

                with st.spinner("Fetching Drive files..."):
                    docs = fetch_drive_files()

                if docs:
                    from src.query import ingest_connector_docs

                    chunks = ingest_connector_docs(docs)
                    rebuild_chains()
                    st.success(f"☁️ {len(docs)} files → {chunks} chunks")
                else:
                    st.info("No files found in Drive folder")
            except Exception as e:
                st.error(f"Drive sync failed: {e}")
    else:
        st.caption("☁️ Google Drive · ○ Not configured")

    # ---------------- Manual Upload ----------------
    st.divider()
    st.markdown("**📤 Add New Document**")

    uploaded = st.file_uploader(
        "Upload a file to the knowledge base",
        type=["txt", "pdf", "docx", "csv", "xlsx"],
        key="manual_doc_upload",
        label_visibility="collapsed",
    )

    if uploaded is not None:
        upload_key = f"uploaded_{uploaded.name}"
        if upload_key not in st.session_state:
            with st.spinner(f"Ingesting {uploaded.name}..."):
                result = ingest_uploaded_file(uploaded)

            if result["status"] == "ingested":
                st.success(f"📎 {result['filename']} → {result['chunks']} chunks")
                st.session_state[upload_key] = True
                rebuild_chains()
            else:
                st.error(f"Failed: {result['status']}")

    st.divider()
    st.markdown("**Hastings Community Kitchen**")
    st.markdown("Est. 2018 · East Vancouver")
    st.markdown("Serves ~400 families/week")
    st.markdown("🌐 *Responds in any language*")
    st.divider()
    st.caption("Rootstock · SAP Hackathon 2026")
    st.caption("Powered by SAP HANA Cloud Vector Engine")

# ===================================================================
# Active Chain
# ===================================================================
active_chain = (
    st.session_state.chain_mentor
    if persona == "mentor"
    else st.session_state.chain_factual
)


# ===================================================================
# Tabs
# ===================================================================
tab_chat, tab_onboarding, tab_graph, tab_dashboard = st.tabs(
    ["💬 Chat", "📋 Onboarding Guide", "🕸️ Knowledge Graph", "📊 Knowledge Health"]
)

# -------------------------------------------------------------------
# TAB 1: Chat
# -------------------------------------------------------------------
with tab_chat:
    # Suggested questions — only when chat is empty
    if not st.session_state.messages:
        st.markdown("### What would you like to know?")
        st.markdown(
            "*Ask anything about Hastings Community Kitchen's history, operations, or contacts.*"
        )
        suggested = [
            "How did we handle the 2023 heatwave food shortage?",
            "Who should I contact at Surrey Food Bank?",
            "What lessons did we learn from COVID contactless distribution?",
        ]
        cols = st.columns(len(suggested))
        for i, q in enumerate(suggested):
            if cols[i].button(q, key=f"suggest_{i}", use_container_width=True):
                st.session_state.pending_question = q
                st.rerun()

    # Render chat history — THIS is the single source of truth for rendering
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                render_citations(
                    msg["citations"],
                    msg.get("stale_warning", False),
                    privacy_mode,
                )

    # Chat input
    if typed_input := st.chat_input("Ask about the organization's history..."):
        st.session_state.pending_question = typed_input
        st.rerun()

    # Process pending question — append to history, then rerun
    # The history loop above handles ALL rendering
    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

        # Add user message
        st.session_state.messages.append({"role": "user", "content": question})

        # Generate response (no inline rendering — just compute)
        with st.spinner("Searching institutional memory..."):
            result = run_query(
                question=question,
                chain=active_chain,
                persona=persona,
                use_cache=True,
            )

        # Add assistant message
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "citations": result["citations"],
            "stale_warning": result.get("stale_warning", False),
        })

        # Rerun so the history loop renders everything cleanly
        st.rerun()
# -------------------------------------------------------------------
# TAB 2: Onboarding Guide Generator
# -------------------------------------------------------------------
with tab_onboarding:
    st.markdown("### 📋 30-Day Onboarding Guide Generator")
    st.markdown(
        "Generate a structured onboarding plan for a new coordinator, drawn entirely from the organization's institutional memory."
    )
    st.markdown("*This replaces the handover meeting that never happened.*")

    if st.button(
        "🚀 Generate Onboarding Guide",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner("Synthesizing institutional knowledge into onboarding plan..."):
            guide_result = generate_onboarding_guide()

        st.markdown("---")
        st.markdown(guide_result["guide"])
        st.markdown("---")
        render_citations(
            guide_result["citations"],
            guide_result["stale_warning"],
            privacy_mode,
        )

        st.download_button(
            label="📥 Download as Markdown",
            data=guide_result["guide"],
            file_name="onboarding_guide_hastings_kitchen.md",
            mime="text/markdown",
        )
# -------------------------------------------------------------------
# TAB 3: Knowledge Graph
# -------------------------------------------------------------------
with tab_graph:
    st.markdown("### 🕸️ Institutional Knowledge Graph")
    st.markdown(
        "Interactive map of how your organization's knowledge connects. "
        "**Diamonds** are people. **Circles** are documents. "
        "Red glow = relationship at risk."
    )

    import streamlit.components.v1 as components

    from src.graph import build_graph_data, render_knowledge_graph_html

    if st.button("🔄 Rebuild Graph", use_container_width=True):
        st.session_state.pop("graph_data", None)

    if "graph_data" not in st.session_state:
        with st.spinner("Mapping knowledge connections..."):
            st.session_state.graph_data = build_graph_data()

    gd = st.session_state.graph_data

    if gd["nodes"]:
        stats = gd.get("stats", {})

        # Graph and stats side by side
        graph_col, stats_col = st.columns([3, 1])

        with graph_col:
            html = render_knowledge_graph_html(gd, height=550)
            components.html(html, height=570, scrolling=False)

        with stats_col:
            st.markdown("#### Graph Insights")
            st.metric("📄 Documents", stats.get("total_documents", 0))
            st.metric("👤 People", stats.get("total_people", 0))
            st.metric("🔗 Connections", stats.get("total_edges", 0))

            if stats.get("most_connected_person"):
                st.markdown(f"**Key Person**")
                st.markdown(f"🌟 {stats['most_connected_person']} ({stats['most_connected_count']} docs)")

            if stats.get("at_risk_people"):
                st.markdown("**⚠️ At Risk**")
                for person in stats["at_risk_people"]:
                    st.markdown(f"🔴 {person}")

            if stats.get("most_isolated_doc"):
                st.markdown("**Most Isolated**")
                st.caption(stats["most_isolated_doc"][:30] + "...")

        if stats.get("at_risk_people"):
            st.warning(
                f"**Relationship risk detected:** {', '.join(stats['at_risk_people'])} — "
                f"documented by too few sources.",
                icon="⚠️",
            )
    else:
        st.info("No documents in the knowledge base yet.")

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
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📄 Documents", stats["total_documents"])
        c2.metric("🧩 Chunks", stats["total_chunks"])
        c3.metric("🟢 Current", stats["current_documents"])
        c4.metric("🟠 Aging", stats["stale_documents"])

        dr = stats["date_range"]
        if dr[0] != "N/A":
            st.markdown(f"**Coverage period:** {dr[0]} to {dr[1]}")

        st.markdown("#### Document Types")
        doc_types = stats.get("doc_types", {})
        if doc_types:
            type_labels = {
                "emails": "📧 Emails",
                "meeting_notes": "📝 Meeting Notes",
                "grants": "💰 Grants",
                "handover_memos": "📋 Handover Memos",
                "uploaded": "📤 Uploaded",
                "drive": "☁️ Drive",
                "slack": "💬 Slack",
                "email": "📧 Email",
            }
            for dt, count in sorted(doc_types.items(), key=lambda x: -x[1]):
                label = type_labels.get(dt, f"📄 {dt.replace('_', ' ').title()}")
                st.markdown(f"{label}: **{count}** chunks")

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
                    "drive": "☁️",
                    "slack": "💬",
                    "email": "📧",
                }.get(d["doc_type"], "📄")

                st.markdown(f"{badge} {dt_icon} **{d['source']}** · {d['doc_date'][:10]}")
        else:
            st.info("No documents found. Run ingestion first.")

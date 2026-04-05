# src/query.py
"""
RAG query engine — LangChain v1.0+ compatible (pure LCEL, no langchain.chains).
- Two persona modes: factual and mentor (Sarah)
- Citation extraction with knowledge-decay detection
- Response caching for demo reliability
- Live document upload ingestion
- Onboarding guide generation
- Knowledge base stats for dashboard
"""
import json
import os
from datetime import datetime, timedelta

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langdetect import detect as detect_language

from src.config import (CHUNK_OVERLAP, CHUNK_SIZE, DECAY_MONTHS, EMBED_MODEL,
                        FACTUAL_PROMPT, LLM_MODEL, LLM_TEMPERATURE,
                        MENTOR_PROMPT, OPENAI_API_KEY, TOP_K_CHUNKS)
from src.vectorstore import get_vectorstore

# ---------------------------------------------------------------------------
# Response cache
# ---------------------------------------------------------------------------
CACHE_PATH = "demo_cache.json"


def _load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r") as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict) -> None:
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def _cache_key(question: str, persona: str) -> str:
    return f"{persona}::{question.strip().lower()}"


# ---------------------------------------------------------------------------
# Shared resources (lazy singletons — avoids duplicate connections)
# ---------------------------------------------------------------------------
_embeddings = None
_vectorstore = None


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)
    return _embeddings


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = get_vectorstore(_get_embeddings())
    return _vectorstore


def reset_vectorstore():
    """Force re-creation of the vectorstore singleton (after live upload)."""
    global _vectorstore
    _vectorstore = None


# ---------------------------------------------------------------------------
# Document formatting
# ---------------------------------------------------------------------------
def _format_docs(docs: list) -> str:
    """Join retrieved chunks with a clear separator for the LLM context."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# ---------------------------------------------------------------------------
# Chain construction — pure LCEL
# ---------------------------------------------------------------------------
def build_chain(persona: str = "factual") -> Runnable:
    """
    Build the RAG chain using pure LCEL (LangChain v1.0+ compatible).

    Returns a Runnable that accepts {"input": question_string} and returns:
        {"answer": str, "context": list[Document]}
    """
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        api_key=OPENAI_API_KEY,
    )
    retriever = _get_vectorstore().as_retriever(search_kwargs={"k": TOP_K_CHUNKS})

    system_template = MENTOR_PROMPT if persona == "mentor" else FACTUAL_PROMPT
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            ("human", "{input}"),
        ]
    )

    answer_chain = prompt | llm | StrOutputParser()

    def _run(inputs: dict) -> dict:
        question = inputs["input"]
        docs = retriever.invoke(question)
        answer = answer_chain.invoke(
            {
                "context": _format_docs(docs),
                "input": question,
            }
        )
        return {"answer": answer, "context": docs}

    return RunnableLambda(_run)


# ---------------------------------------------------------------------------
# Citation & staleness helpers
# ---------------------------------------------------------------------------
def _is_stale(doc_date_str: str) -> bool:
    try:
        doc_date = datetime.fromisoformat(doc_date_str)
        return (datetime.now() - doc_date) > timedelta(days=DECAY_MONTHS * 30)
    except Exception:
        return False


def _extract_citations(source_docs: list) -> tuple[list, bool]:
    citations: list[dict] = []
    any_stale = False
    seen: set[str] = set()

    for doc in source_docs:
        meta = doc.metadata
        src = meta.get("source", "Unknown")
        if src in seen:
            continue
        seen.add(src)

        stale = _is_stale(meta.get("doc_date", ""))
        if stale:
            any_stale = True

        citations.append(
            {
                "source": src,
                "date": meta.get("doc_date", "Unknown")[:10],
                "doc_type": meta.get("doc_type", "document"),
                "excerpt": doc.page_content[:200].strip() + "...",
                "is_stale": stale,
            }
        )

    return citations, any_stale


# ---------------------------------------------------------------------------
# Main query function
# ---------------------------------------------------------------------------
def run_query(
    question: str,
    chain: Runnable,
    persona: str = "factual",
    use_cache: bool = True,
) -> dict:
    key = _cache_key(question, persona)
    if use_cache:
        cache = _load_cache()
        if key in cache:
            return cache[key]

    try:
        detected_lang = detect_language(question)
    except Exception:
        detected_lang = "en"


    result = chain.invoke({"input": question})
    answer = result.get("answer", "")
    source_docs = result.get("context", [])
    citations, any_stale = _extract_citations(source_docs)

    response = {
        "answer": answer,
        "citations": citations,
        "stale_warning": any_stale,
        "source_count": len(citations),
        "language": detected_lang
    }

    if use_cache:
        cache = _load_cache()
        cache[key] = response
        _save_cache(cache)

    return response


# ---------------------------------------------------------------------------
# Live document upload
# ---------------------------------------------------------------------------
def ingest_uploaded_file(uploaded_file) -> dict:
    """Ingest a Streamlit UploadedFile into the active vector store.

    Returns: {"filename": str, "chunks": int, "status": str}
    """
    fname = uploaded_file.name
    content = uploaded_file.getvalue().decode("utf-8", errors="replace")

    if not content.strip():
        return {"filename": fname, "chunks": 0, "status": "empty file"}

    try:
        doc_date = datetime.strptime(fname[:10], "%Y-%m-%d").isoformat()
    except (ValueError, IndexError):
        doc_date = datetime.now().isoformat()

    metadata = {
        "source": fname,
        "path": f"uploaded/{fname}",
        "doc_date": doc_date,
        "ingested_at": datetime.now().isoformat(),
        "doc_type": "uploaded",
    }

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.create_documents([content], metadatas=[metadata])
    _get_vectorstore().add_documents(chunks)

    return {"filename": fname, "chunks": len(chunks), "status": "ingested"}


# ---------------------------------------------------------------------------
# Onboarding guide generator
# ---------------------------------------------------------------------------
ONBOARDING_SYSTEM = """You are creating a 30-Day Onboarding Guide for a new coordinator joining Hastings Community Kitchen, a BC nonprofit food bank.

Using ONLY the context documents below, create a structured onboarding plan:

## Week 1: Critical First Steps
- Key people to contact and relationships to establish (specific names, phone numbers, preferences)
- Operational basics to learn immediately (schedules, high-demand periods)

## Week 2: Systems & Processes
- Key procedures to review (emergency protocols, distribution systems)
- Regular schedules and recurring commitments

## Week 3: History & Context
- Major past events the new coordinator must understand
- Lessons learned that shape current operations

## Week 4: Long-Term Priorities
- Relationships to maintain and how to maintain them
- Upcoming deadlines or renewals
- Knowledge gaps to investigate

Be specific — use names, dates, dollar amounts, and details from the documents. If a section has gaps, note what the new coordinator should ask about.

Context:
{context}"""


def generate_onboarding_guide() -> dict:
    """Generate a structured 30-day onboarding guide from the knowledge base."""
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0.2,
        api_key=OPENAI_API_KEY,
    )
    # Broad retrieval — we want coverage across the full history
    retriever = _get_vectorstore().as_retriever(search_kwargs={"k": 15})

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", ONBOARDING_SYSTEM),
            ("human", "{input}"),
        ]
    )
    answer_chain = prompt | llm | StrOutputParser()

    def _run(inputs: dict) -> dict:
        question = inputs["input"]
        docs = retriever.invoke(question)
        answer = answer_chain.invoke({"context": _format_docs(docs), "input": question})
        return {"answer": answer, "context": docs}

    chain = RunnableLambda(_run)
    result = chain.invoke(
        {"input": "Generate a 30-day onboarding guide for the new coordinator"}
    )
    citations, any_stale = _extract_citations(result.get("context", []))

    return {
        "guide": result.get("answer", ""),
        "citations": citations,
        "stale_warning": any_stale,
    }


# ---------------------------------------------------------------------------
# Knowledge base stats (for dashboard)
# ---------------------------------------------------------------------------
def get_knowledge_stats() -> dict:
    """Return stats about the current knowledge base for the dashboard."""
    vs = _get_vectorstore()

    try:
        if hasattr(vs, "_collection"):
            # ChromaDB: direct collection access
            collection = vs._collection
            count = collection.count()
            all_data = collection.get(include=["metadatas"])
            metadatas = all_data.get("metadatas", [])
        else:
            # HANA / other: broad similarity search
            docs = vs.similarity_search("organizational history operations", k=200)
            count = len(docs)
            metadatas = [d.metadata for d in docs]
    except Exception as e:
        return {"total_chunks": 0, "documents": [], "error": str(e)}

    sources: dict = {}
    doc_types: dict = {}
    dates: list = []

    for meta in metadatas:
        src = meta.get("source", "Unknown")
        if src not in sources:
            sources[src] = {
                "source": src,
                "doc_type": meta.get("doc_type", "unknown"),
                "doc_date": meta.get("doc_date", ""),
                "is_stale": _is_stale(meta.get("doc_date", "")),
            }
        dt = meta.get("doc_type", "unknown")
        doc_types[dt] = doc_types.get(dt, 0) + 1
        doc_date = meta.get("doc_date", "")
        if doc_date:
            dates.append(doc_date[:10])

    stale_count = sum(1 for s in sources.values() if s["is_stale"])

    return {
        "total_chunks": count,
        "total_documents": len(sources),
        "stale_documents": stale_count,
        "current_documents": len(sources) - stale_count,
        "doc_types": doc_types,
        "documents": sorted(
            sources.values(), key=lambda x: x.get("doc_date", ""), reverse=True
        ),
        "date_range": (
            min(dates) if dates else "N/A",
            max(dates) if dates else "N/A",
        ),
    }


def ingest_connector_docs(docs: list[dict]) -> int:
    """Ingest documents from any connector into the unified knowledge base.
    
    Args:
        docs: List of {"text": str, "metadata": dict} from any connector
    Returns:
        Number of chunks stored
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    all_chunks = []
    for doc in docs:
        if not doc.get("text", "").strip():
            continue
        chunks = splitter.create_documents([doc["text"]], metadatas=[doc["metadata"]])
        all_chunks.extend(chunks)

    if all_chunks:
        _get_vectorstore().add_documents(all_chunks)

    return len(all_chunks)

# src/query.py
"""
RAG query engine.
- Two persona modes: factual and mentor (Sarah)
- Citation extraction with knowledge-decay detection
- Optional response caching for demo reliability
"""
import json
import os
from datetime import datetime, timedelta

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from src.config import (
    OPENAI_API_KEY, EMBED_MODEL, LLM_MODEL, LLM_TEMPERATURE,
    TOP_K_CHUNKS, DECAY_MONTHS,
    FACTUAL_PROMPT, MENTOR_PROMPT,
)
from src.vectorstore import get_vectorstore


# ---------------------------------------------------------------------------
# Response cache — stores golden demo responses so live demo is instant
# ---------------------------------------------------------------------------
CACHE_PATH = "demo_cache.json"


def _load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r") as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict):
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def _cache_key(question: str, persona: str) -> str:
    """Deterministic key: normalised question + persona name."""
    return f"{persona}::{question.strip().lower()}"


# ---------------------------------------------------------------------------
# Chain construction
# ---------------------------------------------------------------------------
def build_chain(persona: str = "factual"):
    """Build a RetrievalQA chain for the given persona.

    Args:
        persona: "factual" or "mentor"
    """
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        api_key=OPENAI_API_KEY,
    )
    vectorstore = get_vectorstore(embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_CHUNKS})

    template = MENTOR_PROMPT if persona == "mentor" else FACTUAL_PROMPT
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=template,
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )


# ---------------------------------------------------------------------------
# Citation & staleness helpers
# ---------------------------------------------------------------------------
def _is_stale(doc_date_str: str) -> bool:
    """Return True if document is older than DECAY_MONTHS."""
    try:
        doc_date = datetime.fromisoformat(doc_date_str)
        cutoff = timedelta(days=DECAY_MONTHS * 30)
        return (datetime.now() - doc_date) > cutoff
    except Exception:
        return False


def _extract_citations(source_docs: list) -> tuple:
    """Extract deduplicated citations and stale flag from source documents."""
    citations = []
    any_stale = False
    seen = set()

    for doc in source_docs:
        meta = doc.metadata
        src = meta.get("source", "Unknown")
        if src in seen:
            continue
        seen.add(src)

        stale = _is_stale(meta.get("doc_date", ""))
        if stale:
            any_stale = True

        citations.append({
            "source": src,
            "date": meta.get("doc_date", "Unknown")[:10],
            "doc_type": meta.get("doc_type", "document"),
            "excerpt": doc.page_content[:200].strip() + "...",
            "is_stale": stale,
        })

    return citations, any_stale


# ---------------------------------------------------------------------------
# Main query function
# ---------------------------------------------------------------------------
def run_query(
    question: str,
    chain,
    persona: str = "factual",
    use_cache: bool = True,
) -> dict:
    """Execute a RAG query and return structured response.

    Returns:
        {
            "answer": str,
            "citations": [{"source", "date", "doc_type", "excerpt", "is_stale"}],
            "stale_warning": bool,
        }
    """
    # --- Check cache ---
    key = _cache_key(question, persona)
    if use_cache:
        cache = _load_cache()
        if key in cache:
            return cache[key]

    # --- Run RAG chain ---
    result = chain.invoke({"query": question})

    answer = result.get("result", "")
    source_docs = result.get("source_documents", [])
    citations, any_stale = _extract_citations(source_docs)

    response = {
        "answer": answer,
        "citations": citations,
        "stale_warning": any_stale,
    }

    # --- Save to cache ---
    if use_cache:
        cache = _load_cache()
        cache[key] = response
        _save_cache(cache)

    return response

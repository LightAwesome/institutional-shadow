# src/query.py
"""
RAG query engine — LangChain v1.0+ compatible (pure LCEL, no langchain.chains).
- Two persona modes: factual and mentor (Sarah)
- Citation extraction with knowledge-decay detection
- Optional response caching for demo reliability
"""
import json
import os
from datetime import datetime, timedelta

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.config import (
    DECAY_MONTHS,
    EMBED_MODEL,
    FACTUAL_PROMPT,
    LLM_MODEL,
    LLM_TEMPERATURE,
    MENTOR_PROMPT,
    OPENAI_API_KEY,
    TOP_K_CHUNKS,
)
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
# Document formatting
# ---------------------------------------------------------------------------
def _format_docs(docs: list) -> str:
    """Join retrieved chunks with a clear separator for the LLM context."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# ---------------------------------------------------------------------------
# Chain construction — pure LCEL, no langchain.chains import needed
# ---------------------------------------------------------------------------
def build_chain(persona: str = "factual") -> Runnable:
    """
    Build the RAG chain using pure LCEL (LangChain v1.0+ compatible).

    Returns a Runnable that accepts {"input": question_string} and returns:
        {"answer": str, "context": list[Document]}

    No dependency on langchain.chains, langchain_classic, or RetrievalQA.
    """
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        api_key=OPENAI_API_KEY,
    )
    vectorstore = get_vectorstore(embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_CHUNKS})

    # FACTUAL_PROMPT / MENTOR_PROMPT must contain {context} placeholder.
    # The human turn provides {input} — these are the only two variables.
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
    """
    Execute a RAG query and return a structured response.

    Returns:
        {
            "answer":        str,
            "citations":     [{"source", "date", "doc_type", "excerpt", "is_stale"}],
            "stale_warning": bool,
        }
    """
    key = _cache_key(question, persona)
    if use_cache:
        cache = _load_cache()
        if key in cache:
            return cache[key]

    # Chain expects {"input": str}, returns {"answer": str, "context": [Document]}
    result = chain.invoke({"input": question})
    answer = result.get("answer", "")
    source_docs = result.get("context", [])
    citations, any_stale = _extract_citations(source_docs)

    response = {
        "answer": answer,
        "citations": citations,
        "stale_warning": any_stale,
    }

    if use_cache:
        cache = _load_cache()
        cache[key] = response
        _save_cache(cache)

    return response

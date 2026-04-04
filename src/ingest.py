# src/ingest.py
"""
Document ingestion pipeline.
Run from project root: python -m src.ingest
"""
import glob
import os
import sys
from datetime import datetime

# Ensure project root is on path when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import docx as Docx
import fitz  # PyMuPDF
import pandas as pd

# langchain.schema.Document is deprecated — use langchain_core.documents
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

# langchain.text_splitter is deprecated — use langchain_text_splitters package
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    OPENAI_API_KEY,
    VECTOR_BACKEND,
)
from src.vectorstore import get_vectorstore


def extract_date_from_filename(filename: str) -> str:
    """Extract YYYY-MM-DD from filename prefix. Falls back to today."""
    try:
        return datetime.strptime(filename[:10], "%Y-%m-%d").isoformat()
    except (ValueError, IndexError):
        return datetime.now().isoformat()


def load_file(path: str) -> tuple[str | None, dict | None]:
    """
    Load text + metadata from PDF, DOCX, or TXT.
    Returns (text, metadata) or (None, None) if unsupported or empty.
    """
    ext = os.path.splitext(path)[1].lower()
    fname = os.path.basename(path)
    text = None

    if ext == ".txt":
        # Use context manager — avoids unclosed file handle
        with open(path, encoding="utf-8") as f:
            text = f.read()

    elif ext == ".pdf":
        with fitz.open(path) as pdf:
            text = " ".join(page.get_text() for page in pdf)

    elif ext == ".docx":
        d = Docx.Document(path)
        text = " ".join(p.text for p in d.paragraphs if p.text.strip())
    elif ext in (".csv", ".xlsx"):
        df = pd.read_csv(path) if ext == ".csv" else pd.read_excel(path)
        rows = []
        columns = list(df.columns)
        for _, row in df.iterrows():
            parts = [f"{col}: {val}" for col, val in zip(columns, row) if pd.notna(val)]
            rows.append(" | ".join(parts))
        text = "\n".join(rows)

    else:
        print(f"  Skipping unsupported file type: {fname}")
        return None, None

    if not text or not text.strip():
        print(f"  Skipping empty file: {fname}")
        return None, None

    metadata = {
        "source": fname,
        "path": path,
        "doc_date": extract_date_from_filename(fname),
        "ingested_at": datetime.now().isoformat(),
        "doc_type": os.path.basename(os.path.dirname(path)),
    }
    return text, metadata


def main() -> None:
    print(f"Backend:    {VECTOR_BACKEND}")
    print(f"Embed model:{EMBED_MODEL}")
    print(f"Chunk size: {CHUNK_SIZE} / overlap: {CHUNK_OVERLAP}")
    print()

    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    vectorstore = get_vectorstore(embeddings)

    seed_dir = os.path.join("data", "seed")
    if not os.path.exists(seed_dir):
        print(f"ERROR: Seed directory '{seed_dir}' not found.")
        print("  Create data/seed/ and add your .txt files first.")
        sys.exit(1)

    all_paths = glob.glob(os.path.join(seed_dir, "**", "*.*"), recursive=True)
    if not all_paths:
        print(f"ERROR: No files found in '{seed_dir}'.")
        sys.exit(1)

    print(f"Found {len(all_paths)} files to ingest...\n")

    docs_to_add: list[Document] = []
    for path in sorted(all_paths):
        text, meta = load_file(path)
        if not text:
            continue
        chunks = splitter.create_documents([text], metadatas=[meta])
        docs_to_add.extend(chunks)
        print(f"  ✓ {meta['source']} → {len(chunks)} chunks")

    if not docs_to_add:
        print("\nERROR: No documents were successfully loaded.")
        sys.exit(1)

    print(f"\nEmbedding {len(docs_to_add)} chunks into {VECTOR_BACKEND}...")
    vectorstore.add_documents(docs_to_add)
    print(f"✓ Done. {len(docs_to_add)} chunks stored.")


if __name__ == "__main__":
    main()

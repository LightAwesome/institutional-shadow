#!/usr/bin/env python3
# verify_setup.py — Run this to confirm everything works before the hackathon
"""
Pre-flight checklist:
  1. Python imports all work
  2. OpenAI API key is valid
  3. ChromaDB can create/query a test collection
  4. (Optional) HANA Cloud connection works
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PASS = "✅"
FAIL = "❌"
WARN = "⚠️"


def check(label: str, fn):
    try:
        result = fn()
        print(f"  {PASS} {label}: {result}")
        return True
    except Exception as e:
        print(f"  {FAIL} {label}: {e}")
        return False


def main():
    all_ok = True

    # --- 1. Core imports ---
    print("\n1. Checking imports...")

    all_ok &= check("langchain", lambda: __import__("langchain") and "ok")
    all_ok &= check("langchain-openai", lambda: __import__("langchain_openai") and "ok")
    all_ok &= check("langchain-chroma", lambda: __import__("langchain_chroma") and "ok")
    all_ok &= check("chromadb", lambda: __import__("chromadb") and "ok")
    all_ok &= check("streamlit", lambda: __import__("streamlit") and "ok")
    all_ok &= check("pymupdf (fitz)", lambda: __import__("fitz") and "ok")
    all_ok &= check("python-docx", lambda: __import__("docx") and "ok")
    all_ok &= check("python-dotenv", lambda: __import__("dotenv") and "ok")

    # Optional: HANA driver
    try:
        __import__("hdbcli")
        print(f"  {PASS} hdbcli: ok")
    except ImportError:
        print(f"  {WARN} hdbcli: not installed (ok if using ChromaDB only)")

    try:
        __import__("langchain_hana")
        print(f"  {PASS} langchain-hana: ok")
    except ImportError:
        print(f"  {WARN} langchain-hana: not installed (ok if using ChromaDB only)")

    # --- 2. Config loads ---
    print("\n2. Checking config...")
    from src.config import OPENAI_API_KEY, VECTOR_BACKEND

    if not OPENAI_API_KEY:
        print(
            f"  {FAIL} OPENAI_API_KEY: not set. Copy .env.example to .env and fill it in."
        )
        all_ok = False
    else:
        print(f"  {PASS} OPENAI_API_KEY: {OPENAI_API_KEY[:8]}...")

    print(f"  {PASS} VECTOR_BACKEND: {VECTOR_BACKEND}")

    # --- 3. OpenAI API key works ---
    print("\n3. Testing OpenAI API...")
    if OPENAI_API_KEY:
        all_ok &= check("embedding test", lambda: _test_openai())
    else:
        print(f"  {FAIL} Skipped — no API key")
        all_ok = False

    # --- 4. ChromaDB works ---
    print("\n4. Testing ChromaDB...")
    all_ok &= check("create + query", lambda: _test_chroma())

    # --- 5. HANA (optional) ---
    if VECTOR_BACKEND == "hana":
        print("\n5. Testing HANA Cloud...")
        all_ok &= check("connection + REAL_VECTOR", lambda: _test_hana())
    else:
        print("\n5. HANA Cloud: skipped (VECTOR_BACKEND=chroma)")

    # --- 6. Seed data exists ---
    print("\n6. Checking seed data...")
    seed_dir = os.path.join("data", "seed")
    if os.path.exists(seed_dir):
        import glob

        files = glob.glob(os.path.join(seed_dir, "**", "*.txt"), recursive=True)
        if files:
            print(f"  {PASS} Found {len(files)} seed documents")
            for f in sorted(files)[:5]:
                print(f"      - {os.path.basename(f)}")
            if len(files) > 5:
                print(f"      ... and {len(files) - 5} more")
        else:
            print(f"  {WARN} Seed directory exists but no .txt files found")
    else:
        print(f"  {WARN} data/seed/ not found — create seed documents before ingesting")

    # --- Summary ---
    print("\n" + "=" * 50)
    if all_ok:
        print(f"{PASS} ALL CHECKS PASSED — ready to build")
    else:
        print(f"{FAIL} SOME CHECKS FAILED — fix issues above before proceeding")
    print("=" * 50)


def _test_openai():
    from langchain_openai import OpenAIEmbeddings

    from src.config import EMBED_MODEL, OPENAI_API_KEY

    emb = OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)
    vec = emb.embed_query("test")
    return f"{len(vec)} dimensions"


def _test_chroma():
    import chromadb

    client = chromadb.Client()  # in-memory for test
    col = client.get_or_create_collection("_verify_test")
    col.add(documents=["hello world"], ids=["test1"])
    results = col.query(query_texts=["hello"], n_results=1)
    client.delete_collection("_verify_test")
    return f"query returned {len(results['documents'][0])} result(s)"


def _test_hana():
    from hdbcli import dbapi

    from src.config import HANA_HOST, HANA_PASS, HANA_PORT, HANA_USER

    conn = dbapi.connect(
        address=HANA_HOST,
        port=HANA_PORT,
        user=HANA_USER,
        password=HANA_PASS,
        encrypt=True,
        sslValidateCertificate=False,
    )
    cursor = conn.cursor()

    # Test basic connection
    cursor.execute("SELECT 'HANA_OK' FROM DUMMY")
    row = cursor.fetchone()
    assert row[0] == "HANA_OK", f"Unexpected result: {row}"

    # Test REAL_VECTOR support
    cursor.execute(
        """
        SELECT COSINE_SIMILARITY(
            TO_REAL_VECTOR('[1.0, 0.0, 0.0]'),
            TO_REAL_VECTOR('[1.0, 0.0, 0.0]')
        ) FROM DUMMY
    """
    )
    sim = cursor.fetchone()[0]
    cursor.close()
    conn.close()

    return f"connected, COSINE_SIMILARITY={sim}"


if __name__ == "__main__":
    main()

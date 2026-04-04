# src/vectorstore.py
"""
Vector store factory — the ONLY file that knows ChromaDB vs HANA.
Swap backend by setting VECTOR_BACKEND env var to "chroma" or "hana".
"""
from src.config import (
    CHROMA_PATH,
    COLLECTION_NAME,
    HANA_HOST,
    HANA_PASS,
    HANA_PORT,
    HANA_TABLE,
    HANA_USER,
    VECTOR_BACKEND,
)


def get_vectorstore(embeddings):
    """Return configured vector store instance.

    Both ChromaDB and HanaDB implement the LangChain VectorStore interface,
    so callers use .add_documents() and .as_retriever() identically.
    """
    if VECTOR_BACKEND == "hana":
        from hdbcli import dbapi
        from langchain_hana import HanaDB

        conn = dbapi.connect(
            address=HANA_HOST,
            port=HANA_PORT,
            user=HANA_USER,
            password=HANA_PASS,
            encrypt=True,
            sslValidateCertificate=False,
        )
        return HanaDB(
            embedding=embeddings,
            connection=conn,
            table_name=HANA_TABLE,
        )
    else:
        from langchain_chroma import Chroma

        return Chroma(
            persist_directory=CHROMA_PATH,
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
        )

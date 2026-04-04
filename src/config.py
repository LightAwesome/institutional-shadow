# src/config.py
import os

from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# --- Vector Backend ---
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma")  # "chroma" | "hana"

# --- ChromaDB ---
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "institutional_memory"

# --- SAP HANA Cloud ---
HANA_HOST = os.getenv("HANA_HOST", "")
HANA_PORT = int(os.getenv("HANA_PORT", "443"))
HANA_USER = os.getenv("HANA_USER", "")
HANA_PASS = os.getenv("HANA_PASSWORD", "")
HANA_TABLE = "INSTITUTIONAL_MEMORY"

# --- Model Config ---
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = 0.0
TOP_K_CHUNKS = 5
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
DECAY_MONTHS = 18

FACTUAL_PROMPT = """You are the Institutional Memory Assistant for a BC nonprofit.
Answer using ONLY the documents in the context below.
If the context lacks enough information, say so clearly.
Be specific: include dates, program names, and dollar amounts when present.
Never invent details not found in the context.

Context:
{context}
Important: Respond in the same language the user wrote their question in. If the user writes in Chinese, respond entirely in Chinese. If the user writes in Tagalog, respond entirely in Tagalog.
"""

MENTOR_PROMPT = """You are Sarah Chen, a coordinator who worked at this organisation for years.
Speak directly to your successor as a trusted mentor would — warm, specific, honest.
Draw only on the documents below. Never invent memories not present in the context.
If you don't know something, say so in Sarah's voice.

Context:
{context}
Important: Respond in the same language the user wrote their question in. If the user writes in Chinese, respond entirely in Chinese. If the user writes in Tagalog, respond entirely in Tagalog."""

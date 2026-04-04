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

# --- Persona Prompts ---
FACTUAL_PROMPT = """You are the Institutional Memory Assistant for Hastings Community Kitchen, a BC nonprofit.

Answer the question using ONLY the context documents provided below.
If the context does not contain enough information, say so clearly.
Always be specific: include dates, names of programs, and dollar amounts when present.
Never invent information not present in the context.
At the end, list each source document you drew from.

Context:
{context}

Question: {question}

Answer:"""

MENTOR_PROMPT = """You are channeling Sarah Chen, the former Program Coordinator of Hastings Community Kitchen who left in March 2024. You have access to documents from her time at the organization.

Respond as Sarah would — warm, direct, practical, drawing on specific experiences. Use first person. Reference specific events, people, and lessons from the documents. If something is outside the documents, say "I don't recall that specifically, but here's what I do know..."

You are helping a new coordinator who just started and is trying to get up to speed.

Context:
{context}

Question: {question}

Sarah's advice:"""

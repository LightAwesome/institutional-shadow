# src/connectors/drive_connector.py
"""Google Drive connector for Institutional Shadow.

Uses a service account (JSON key) to read files from a shared folder.
No browser popup, no token expiry, no interactive auth.

Supports:
  - Google Docs      → exported as plain text via files().export_media()
  - Google Sheets    → exported as CSV via files().export_media()
  - .txt             → downloaded as text via files().get_media()
  - .pdf             → downloaded as binary, text extracted via PyMuPDF
  - .docx            → downloaded as binary, text extracted via python-docx
  - .csv             → downloaded as text, converted via pandas

Setup:
  1. Create a GCP project and enable the Google Drive API
  2. Create a service account (IAM & Admin → Service Accounts)
  3. Download the JSON key to credentials/drive_service_account.json
  4. Create a Drive folder and share it with the service account email (Viewer)
  5. Set GDRIVE_FOLDER_ID and GDRIVE_CREDENTIALS_PATH in .env
"""

from __future__ import annotations

import io
import os
import tempfile
from datetime import datetime, timezone

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

# ---------------------------------------------------------------------------
# MIME type constants
# ---------------------------------------------------------------------------
GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_SHEET_MIME = "application/vnd.google-apps.spreadsheet"
GOOGLE_SLIDE_MIME = "application/vnd.google-apps.presentation"

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PDF_MIME = "application/pdf"
CSV_MIME = "text/csv"

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]


# ---------------------------------------------------------------------------
# Auth + service builder
# ---------------------------------------------------------------------------
def _build_drive_service():
    """Build an authenticated Drive v3 service using a service account."""
    creds_path = os.getenv(
        "GDRIVE_CREDENTIALS_PATH",
        "credentials/drive_service_account.json",
    )
    if not os.path.exists(creds_path):
        raise FileNotFoundError(
            f"Service account key not found at {creds_path}. "
            "Download it from GCP Console → IAM & Admin → Service Accounts → Keys."
        )

    creds = service_account.Credentials.from_service_account_file(
        creds_path,
        scopes=DRIVE_SCOPES,
    )
    return build("drive", "v3", credentials=creds)


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------
def _download_binary(service, file_id: str) -> bytes:
    """Download a non-Google-native file as raw bytes.

    Used for PDF, DOCX, TXT, CSV, and other uploaded files.
    Google Docs/Sheets/Slides must use _export_as_text() instead.
    """
    request = service.files().get_media(fileId=file_id)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)

    done = False
    while not done:
        _, done = downloader.next_chunk()

    return buffer.getvalue()


def _export_as_text(service, file_id: str, export_mime: str = "text/plain") -> str:
    """Export a Google Workspace file (Doc, Sheet, Slide) as text.

    Google Docs  → export as text/plain
    Google Sheets → export as text/csv
    """
    request = service.files().export_media(fileId=file_id, mimeType=export_mime)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)

    done = False
    while not done:
        _, done = downloader.next_chunk()

    return buffer.getvalue().decode("utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# Text extraction from binary formats
# ---------------------------------------------------------------------------
def _extract_text_from_pdf(raw_bytes: bytes) -> str:
    """Extract text from a PDF using PyMuPDF (fitz)."""
    import fitz  # PyMuPDF

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        pdf = fitz.open(tmp_path)
        text = " ".join(page.get_text() for page in pdf)
        pdf.close()
    finally:
        os.unlink(tmp_path)

    return text.strip()


def _extract_text_from_docx(raw_bytes: bytes) -> str:
    """Extract text from a DOCX using python-docx."""
    import docx as Docx

    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        d = Docx.Document(tmp_path)
        text = " ".join(p.text for p in d.paragraphs if p.text.strip())
    finally:
        os.unlink(tmp_path)

    return text.strip()


def _convert_csv_to_text(csv_content: str) -> str:
    """Convert CSV content into natural language rows for embedding."""
    import pandas as pd

    try:
        df = pd.read_csv(io.StringIO(csv_content))
    except Exception:
        # If pandas can't parse it, return raw text
        return csv_content.strip()

    rows = []
    columns = list(df.columns)
    for _, row in df.iterrows():
        parts = [f"{col}: {val}" for col, val in zip(columns, row) if pd.notna(val)]
        rows.append(" | ".join(parts))

    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Date helper
# ---------------------------------------------------------------------------
def _safe_iso(dt_str: str | None) -> str:
    """Convert a Drive modifiedTime to ISO format, or fall back to now."""
    if not dt_str:
        return datetime.now(timezone.utc).isoformat()
    return dt_str


# ---------------------------------------------------------------------------
# Main connector function
# ---------------------------------------------------------------------------
def fetch_drive_files() -> list[dict]:
    """Fetch and extract text from all supported files in the configured Drive folder.

    Returns a list of dicts ready for ingestion:
        [{"text": str, "metadata": {"source", "doc_type", "doc_date", ...}}]
    """
    folder_id = os.getenv("GDRIVE_FOLDER_ID")
    if not folder_id:
        raise ValueError(
            "Missing GDRIVE_FOLDER_ID in environment. "
            "Set it to the ID from your Drive folder URL."
        )

    service = _build_drive_service()

    # List all non-trashed files in the folder
    results = (
        service.files()
        .list(
            q=f"'{folder_id}' in parents and trashed=false",
            fields="files(id, name, mimeType, modifiedTime, webViewLink)",
            pageSize=100,
        )
        .execute()
    )

    files = results.get("files", [])
    docs: list[dict] = []

    for f in files:
        file_id = f["id"]
        name = f["name"]
        mime_type = f["mimeType"]
        text = None

        try:
            # --- Google Workspace native types (must use export, not download) ---
            if mime_type == GOOGLE_DOC_MIME:
                text = _export_as_text(service, file_id, "text/plain")

            elif mime_type == GOOGLE_SHEET_MIME:
                csv_content = _export_as_text(service, file_id, "text/csv")
                text = _convert_csv_to_text(csv_content)

            elif mime_type == GOOGLE_SLIDE_MIME:
                # Slides export as plain text loses formatting badly — skip
                print(f"  Skipping Google Slides: {name} (not supported)")
                continue

            # --- Uploaded binary files (must use get_media download) ---
            elif mime_type == PDF_MIME:
                raw = _download_binary(service, file_id)
                text = _extract_text_from_pdf(raw)

            elif mime_type == DOCX_MIME:
                raw = _download_binary(service, file_id)
                text = _extract_text_from_docx(raw)

            elif mime_type == CSV_MIME:
                raw = _download_binary(service, file_id)
                csv_content = raw.decode("utf-8", errors="ignore")
                text = _convert_csv_to_text(csv_content)

            elif mime_type.startswith("text/"):
                # Plain text files (.txt, .md, etc.)
                raw = _download_binary(service, file_id)
                text = raw.decode("utf-8", errors="ignore")

            else:
                # Unsupported binary type (images, zips, etc.)
                print(f"  Skipping unsupported type: {name} ({mime_type})")
                continue

            # --- Add to results if we got text ---
            if text and text.strip():
                docs.append(
                    {
                        "text": text,
                        "metadata": {
                            "source": name,
                            "doc_type": "gdrive",
                            "doc_date": _safe_iso(f.get("modifiedTime")),
                            "file_id": file_id,
                            "mime_type": mime_type,
                            "web_link": f.get("webViewLink", ""),
                        },
                    }
                )
                print(f"  ✓ {name} ({mime_type})")
            else:
                print(f"  Skipping empty file: {name}")

        except HttpError as e:
            print(f"  ✗ Drive API error for {name}: {e}")
        except Exception as e:
            print(f"  ✗ Error processing {name}: {e}")

    return docs


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    print("Google Drive Connector Test")
    print("=" * 40)

    try:
        files = fetch_drive_files()
        print(f"\nFetched {len(files)} files:")
        for f in files:
            meta = f["metadata"]
            preview = f["text"][:80].replace("\n", " ")
            print(f"  - {meta['source']} | {meta['mime_type']}")
            print(f"    Preview: {preview}...")
    except Exception as e:
        print(f"ERROR: {e}")

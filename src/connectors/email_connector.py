"""Gmail API connector for Institutional Shadow.

Reads Gmail messages using desktop OAuth credentials (credentials.json + token.json)
and converts them into normalized documents ready for vector ingestion.
"""

from __future__ import annotations

import base64
import html
import os
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
DEFAULT_LABEL_NAME = "demo-ingest"
DEFAULT_MAX_RESULTS = 20


class GmailConnectorError(RuntimeError):
    """Raised when the Gmail connector cannot complete its work."""


def _urlsafe_b64decode(data: str) -> str:
    """Decode Gmail URL-safe base64 data to UTF-8 text."""
    if not data:
        return ""
    padding = '=' * (-len(data) % 4)
    raw = base64.urlsafe_b64decode(data + padding)
    return raw.decode("utf-8", errors="replace")


def _strip_html(html_text: str) -> str:
    """Very small HTML-to-text fallback suitable for email bodies."""
    text = re.sub(r"<br\s*/?>", "\n", html_text, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", "\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _extract_headers(payload: dict[str, Any]) -> dict[str, str]:
    headers = payload.get("headers", []) or []
    wanted = {"Subject": "", "From": "", "Date": "", "To": ""}
    for header in headers:
        name = header.get("name", "")
        if name in wanted:
            wanted[name] = header.get("value", "")
    return wanted


def _walk_parts(parts: list[dict[str, Any]]) -> tuple[str, str]:
    """Return (plain_text, html_text) from nested MIME parts."""
    plain_chunks: list[str] = []
    html_chunks: list[str] = []

    for part in parts or []:
        mime_type = part.get("mimeType", "")
        body_data = (part.get("body") or {}).get("data", "")

        if mime_type == "text/plain" and body_data:
            plain_chunks.append(_urlsafe_b64decode(body_data))
        elif mime_type == "text/html" and body_data:
            html_chunks.append(_urlsafe_b64decode(body_data))

        nested_parts = part.get("parts", []) or []
        if nested_parts:
            nested_plain, nested_html = _walk_parts(nested_parts)
            if nested_plain:
                plain_chunks.append(nested_plain)
            if nested_html:
                html_chunks.append(nested_html)

    return "\n".join(filter(None, plain_chunks)).strip(), "\n".join(filter(None, html_chunks)).strip()


def _extract_body(message: dict[str, Any]) -> str:
    payload = message.get("payload", {}) or {}
    body_data = (payload.get("body") or {}).get("data", "")
    mime_type = payload.get("mimeType", "")

    if mime_type == "text/plain" and body_data:
        text = _urlsafe_b64decode(body_data).strip()
        if text:
            return text

    plain_text, html_text = _walk_parts(payload.get("parts", []) or [])
    if plain_text:
        return plain_text.strip()
    if html_text:
        return _strip_html(html_text)

    if body_data:
        decoded = _urlsafe_b64decode(body_data)
        if mime_type == "text/html":
            return _strip_html(decoded)
        return decoded.strip()

    return (message.get("snippet") or "").strip()


def _parse_date(date_header: str) -> str:
    if not date_header:
        return datetime.now(timezone.utc).isoformat()
    try:
        dt = parsedate_to_datetime(date_header)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()


def _load_credentials(
    credentials_path: str = "credentials.json",
    token_path: str = "token.json",
) -> Credentials:
    creds = None
    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(credentials_path):
                raise GmailConnectorError(
                    f"Missing OAuth client file: {credentials_path}"
                )
            flow = InstalledAppFlow.from_client_secrets_file(credentials_path, SCOPES)
            creds = flow.run_local_server(port=0)

        Path(token_path).write_text(creds.to_json(), encoding="utf-8")

    return creds


def build_gmail_service(
    credentials_path: str = "credentials.json",
    token_path: str = "token.json",
):
    creds = _load_credentials(credentials_path, token_path)
    return build("gmail", "v1", credentials=creds)


def get_label_id(service, label_name: str) -> str | None:
    """Resolve a Gmail label name to its label ID."""
    results = service.users().labels().list(userId="me").execute()
    for label in results.get("labels", []):
        if label.get("name") == label_name:
            return label.get("id")
    return None


def fetch_labeled_emails(
    label_name: str = DEFAULT_LABEL_NAME,
    max_results: int = DEFAULT_MAX_RESULTS,
    credentials_path: str = "credentials.json",
    token_path: str = "token.json",
) -> list[dict[str, Any]]:
    """Fetch Gmail messages for a given label and normalize them for ingestion."""
    try:
        service = build_gmail_service(credentials_path, token_path)
        label_id = get_label_id(service, label_name)
        if not label_id:
            raise GmailConnectorError(
                f"Gmail label '{label_name}' was not found. Create it in Gmail and apply it to your seed emails."
            )

        response = service.users().messages().list(
            userId="me",
            labelIds=[label_id],
            maxResults=max_results,
        ).execute()
        messages = response.get("messages", [])

        docs: list[dict[str, Any]] = []
        for msg in messages:
            msg_id = msg["id"]
            full = service.users().messages().get(
                userId="me",
                id=msg_id,
                format="full",
            ).execute()

            payload = full.get("payload", {}) or {}
            headers = _extract_headers(payload)
            body = _extract_body(full)
            internal_date = full.get("internalDate")
            internal_iso = None
            if internal_date:
                try:
                    internal_iso = datetime.fromtimestamp(
                        int(internal_date) / 1000, tz=timezone.utc
                    ).isoformat()
                except Exception:
                    internal_iso = None

            docs.append(
                {
                    "text": body,
                    "metadata": {
                        "source": headers.get("Subject") or f"gmail-{msg_id}",
                        "doc_type": "email",
                        "doc_date": _parse_date(headers.get("Date", "")),
                        "sender": headers.get("From", ""),
                        "recipient": headers.get("To", ""),
                        "gmail_message_id": msg_id,
                        "gmail_thread_id": full.get("threadId", ""),
                        "gmail_label": label_name,
                        "gmail_internal_date": internal_iso or "",
                    },
                }
            )

        return docs
    except HttpError as exc:
        raise GmailConnectorError(f"Gmail API error: {exc}") from exc


if __name__ == "__main__":
    docs = fetch_labeled_emails()
    print(f"Fetched {len(docs)} labeled emails")
    for doc in docs:
        print(f"- {doc['metadata']['source']}")


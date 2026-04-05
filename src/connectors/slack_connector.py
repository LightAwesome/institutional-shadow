"""
Slack connector for high-signal message ingestion.

Design goals:
- Defensive configuration and validation
- Explicit Slack client construction with retry handlers
- Safe incremental state management
- Best-effort enrichment (user/channel names) without hard dependency
- Thread-aware ingestion for root messages
- Clean normalization for downstream RAG ingestion

Environment variables:
    SLACK_BOT_TOKEN=xoxb-...
    SLACK_CHANNEL_IDS=C0123456789,C0987654321
    SLACK_MAX_HISTORY=50                # optional, default 50
    SLACK_THREAD_REPLY_LIMIT=50         # optional, default 50
    SLACK_REQUEST_TIMEOUT=30            # optional, default 30

Requires scopes appropriate to your app design, typically including:
    channels:history / groups:history or equivalent conversation history scopes
    channels:read / groups:read or conversation listing access
    users:read
    conversations.replies access via the Conversations API

Notes:
- Keep channel IDs in env, not names.
- Ensure the bot/app is actually a member of the target channels.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from dotenv import load_dotenv
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from slack_sdk.http_retry.builtin_handlers import (ConnectionErrorRetryHandler,
                                                   RateLimitErrorRetryHandler)

load_dotenv()

LOGGER = logging.getLogger(__name__)

STATE_DIR = Path("data/state")
STATE_FILE = STATE_DIR / "slack_sync_state.json"


# ----------------------------
# Configuration
# ----------------------------

@dataclass(frozen=True)
class SlackConfig:
    bot_token: str
    channel_ids: Tuple[str, ...]
    max_history: int = 50
    thread_reply_limit: int = 50
    request_timeout: int = 30

    @classmethod
    def from_env(cls) -> "SlackConfig":
        bot_token = os.getenv("SLACK_BOT_TOKEN", "").strip()
        raw_channel_ids = os.getenv("SLACK_CHANNEL_IDS", "")
        channel_ids = tuple(
            channel_id.strip()
            for channel_id in raw_channel_ids.split(",")
            if channel_id.strip()
        )

        max_history = _safe_positive_int(
            os.getenv("SLACK_MAX_HISTORY", "50"),
            default=50,
            field_name="SLACK_MAX_HISTORY",
        )
        thread_reply_limit = _safe_positive_int(
            os.getenv("SLACK_THREAD_REPLY_LIMIT", "50"),
            default=50,
            field_name="SLACK_THREAD_REPLY_LIMIT",
        )
        request_timeout = _safe_positive_int(
            os.getenv("SLACK_REQUEST_TIMEOUT", "30"),
            default=30,
            field_name="SLACK_REQUEST_TIMEOUT",
        )

        if not bot_token:
            raise ValueError("Missing required environment variable: SLACK_BOT_TOKEN")
        if not channel_ids:
            raise ValueError("Missing required environment variable: SLACK_CHANNEL_IDS")

        return cls(
            bot_token=bot_token,
            channel_ids=channel_ids,
            max_history=max_history,
            thread_reply_limit=thread_reply_limit,
            request_timeout=request_timeout,
        )


def _safe_positive_int(raw: str, *, default: int, field_name: str) -> int:
    try:
        value = int(raw)
        if value <= 0:
            raise ValueError
        return value
    except (TypeError, ValueError):
        LOGGER.warning(
            "Invalid %s=%r. Falling back to default=%d",
            field_name,
            raw,
            default,
        )
        return default


# ----------------------------
# Client creation
# ----------------------------

def build_slack_client(config: SlackConfig) -> WebClient:
    return WebClient(
        token=config.bot_token,
        timeout=config.request_timeout,
        retry_handlers=[
            ConnectionErrorRetryHandler(max_retry_count=2),
            RateLimitErrorRetryHandler(max_retry_count=2),
        ],
    )


# ----------------------------
# State management
# ----------------------------

def load_state() -> Dict[str, str]:
    if not STATE_FILE.exists():
        return {}

    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except Exception as exc:
        LOGGER.warning("Failed to load state file %s: %s", STATE_FILE, exc)

    return {}


def save_state(state: Dict[str, str]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = STATE_FILE.with_suffix(".tmp")
    temp_file.write_text(
        json.dumps(state, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temp_file.replace(STATE_FILE)


# ----------------------------
# Slack API helpers
# ----------------------------

def call_slack_api(
    client: WebClient,
    method_name: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    try:
        method = getattr(client, method_name)
        response = method(**kwargs)
        return response.data
    except AttributeError as exc:
        raise RuntimeError(f"Unknown Slack client method: {method_name}") from exc
    except SlackApiError as exc:
        error_code = "unknown_error"
        if exc.response is not None:
            error_code = exc.response.get("error", "unknown_error")
        raise RuntimeError(
            f"Slack API error in {method_name}: {error_code}"
        ) from exc


def paginate_api_method(
    client: WebClient,
    method_name: str,
    *,
    result_key: str,
    cursor_arg_name: str = "cursor",
    **kwargs: Any,
) -> Iterable[Dict[str, Any]]:
    cursor: Optional[str] = None

    while True:
        page_kwargs = dict(kwargs)
        if cursor:
            page_kwargs[cursor_arg_name] = cursor

        payload = call_slack_api(client, method_name, **page_kwargs)

        items = payload.get(result_key, [])
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    yield item

        cursor = (
            payload.get("response_metadata", {}) or {}
        ).get("next_cursor")

        if not cursor:
            break


def get_user_map(client: WebClient) -> Dict[str, str]:
    user_map: Dict[str, str] = {}

    for member in paginate_api_method(
        client,
        "users_list",
        result_key="members",
        limit=200,
    ):
        user_id = member.get("id")
        profile = member.get("profile") or {}

        display_name = (
            profile.get("display_name")
            or profile.get("real_name")
            or member.get("real_name")
            or member.get("name")
            or "unknown"
        )

        if user_id:
            user_map[user_id] = str(display_name)

    return user_map


def get_channel_map(client: WebClient) -> Dict[str, str]:
    """
    Best-effort map for channels visible to the app token.
    """
    channel_map: Dict[str, str] = {}

    for channel in paginate_api_method(
        client,
        "users_conversations",
        result_key="channels",
        types="public_channel,private_channel",
        exclude_archived=True,
        limit=200,
    ):
        channel_id = channel.get("id")
        channel_name = channel.get("name") or channel_id or "unknown"
        if channel_id:
            channel_map[channel_id] = str(channel_name)

    return channel_map


def fetch_channel_messages(
    client: WebClient,
    *,
    channel_id: str,
    limit: int,
) -> List[Dict[str, Any]]:
    payload = call_slack_api(
        client,
        "conversations_history",
        channel=channel_id,
        limit=limit,
    )
    messages = payload.get("messages", [])
    return messages if isinstance(messages, list) else []


def fetch_thread_messages(
    client: WebClient,
    *,
    channel_id: str,
    thread_ts: str,
    limit: int,
) -> List[Dict[str, Any]]:
    payload = call_slack_api(
        client,
        "conversations_replies",
        channel=channel_id,
        ts=thread_ts,
        limit=limit,
    )
    messages = payload.get("messages", [])
    return messages if isinstance(messages, list) else []


# ----------------------------
# Message normalization
# ----------------------------

def ts_to_iso(ts: str) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
    except (TypeError, ValueError):
        return datetime.now(tz=timezone.utc).isoformat()


def parse_ts_float(ts: Any) -> Optional[float]:
    try:
        return float(ts)
    except (TypeError, ValueError):
        return None


def has_reaction(message: Dict[str, Any], reaction_name: str) -> bool:
    reactions = message.get("reactions") or []
    if not isinstance(reactions, list):
        return False

    for reaction in reactions:
        if isinstance(reaction, dict) and reaction.get("name") == reaction_name:
            return True
    return False


def message_is_pinned(message: Dict[str, Any]) -> bool:
    return bool(message.get("pinned_to"))


def is_root_thread_message(message: Dict[str, Any]) -> bool:
    thread_ts = message.get("thread_ts")
    ts = message.get("ts")
    reply_count = message.get("reply_count", 0)

    try:
        reply_count_int = int(reply_count)
    except (TypeError, ValueError):
        reply_count_int = 0

    return bool(thread_ts and ts and thread_ts == ts and reply_count_int > 0)


def should_ingest_message(message: Dict[str, Any]) -> bool:
    """
    High-signal filter:
    - reaction named "brain"
    - pinned message
    - root thread message with replies

    We skip most subtype/system messages because they are usually poor memory docs.
    """
    subtype = message.get("subtype")
    if subtype:
        return False

    return (
        has_reaction(message, "brain")
        or message_is_pinned(message)
        or is_root_thread_message(message)
    )


def resolve_author(message: Dict[str, Any], user_map: Dict[str, str]) -> str:
    user_id = message.get("user")
    if user_id and user_id in user_map:
        return user_map[user_id]

    username = message.get("username")
    if username:
        return str(username)

    bot_id = message.get("bot_id")
    if bot_id:
        return f"bot:{bot_id}"

    return "unknown"


def clean_text(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    return text.strip()


def build_signal_list(message: Dict[str, Any]) -> List[str]:
    signals: List[str] = []
    if has_reaction(message, "brain"):
        signals.append("brain")
    if message_is_pinned(message):
        signals.append("pin")
    if is_root_thread_message(message):
        signals.append("thread")
    return signals


def format_single_message_line(
    message: Dict[str, Any],
    *,
    user_map: Dict[str, str],
    fallback_ts: Optional[str] = None,
) -> Optional[str]:
    text = clean_text(message.get("text"))
    if not text:
        return None

    author = resolve_author(message, user_map)
    ts = str(message.get("ts") or fallback_ts or "")
    return f"[{ts_to_iso(ts)}] {author}: {text}"


def build_thread_context(
    client: WebClient,
    *,
    channel_id: str,
    thread_ts: str,
    user_map: Dict[str, str],
    limit: int,
) -> str:
    replies = fetch_thread_messages(
        client,
        channel_id=channel_id,
        thread_ts=thread_ts,
        limit=limit,
    )

    lines: List[str] = []
    for reply in replies:
        line = format_single_message_line(reply, user_map=user_map, fallback_ts=thread_ts)
        if line:
            lines.append(line)

    return "\n".join(lines)


# ----------------------------
# Public ingestion API
# ----------------------------

def fetch_slack_docs() -> List[Dict[str, Any]]:
    config = SlackConfig.from_env()
    client = build_slack_client(config)

    state = load_state()
    user_map = get_user_map(client)
    channel_map = get_channel_map(client)

    docs: List[Dict[str, Any]] = []
    updated_state = dict(state)

    for channel_id in config.channel_ids:
        channel_name = channel_map.get(channel_id, channel_id)
        last_seen_ts = parse_ts_float(state.get(channel_id, "0")) or 0.0
        max_processed_ts = last_seen_ts

        try:
            messages = fetch_channel_messages(
                client,
                channel_id=channel_id,
                limit=config.max_history,
            )
        except Exception as exc:
            LOGGER.exception(
                "Failed to fetch history for channel %s (%s): %s",
                channel_name,
                channel_id,
                exc,
            )
            continue

        # Slack commonly returns most recent first. Sort ascending so state moves forward cleanly.
        messages_sorted = sorted(
            messages,
            key=lambda m: parse_ts_float(m.get("ts")) or 0.0,
        )

        for message in messages_sorted:
            ts = message.get("ts")
            ts_float = parse_ts_float(ts)
            if ts_float is None:
                LOGGER.debug("Skipping message with invalid ts in channel %s", channel_id)
                continue

            if ts_float <= last_seen_ts:
                continue

            # If the message is not a target for ingestion, we can safely advance state.
            if not should_ingest_message(message):
                max_processed_ts = max(max_processed_ts, ts_float)
                continue

            base_text = clean_text(message.get("text"))
            if not base_text:
                max_processed_ts = max(max_processed_ts, ts_float)
                continue

            author = resolve_author(message, user_map)
            signals = build_signal_list(message)

            full_text = (
                f"[Slack channel: {channel_name}]\n"
                f"[{ts_to_iso(str(ts))}] {author}: {base_text}"
            )

            try:
                if is_root_thread_message(message):
                    thread_text = build_thread_context(
                        client,
                        channel_id=channel_id,
                        thread_ts=str(message["thread_ts"]),
                        user_map=user_map,
                        limit=config.thread_reply_limit,
                    )
                    if thread_text:
                        full_text += f"\n\n[Thread Context]\n{thread_text}"
            except Exception as exc:
                LOGGER.exception(
                    "Failed to fetch thread for channel %s (%s) ts=%s: %s",
                    channel_name,
                    channel_id,
                    ts,
                    exc,
                )
                # Do not advance state for this message; retry next run.
                continue

            docs.append(
                {
                    "text": full_text,
                    "metadata": {
                        "source": f"slack-{channel_id}-{ts}",
                        "doc_type": "slack",
                        "doc_date": ts_to_iso(str(ts)),
                        "author": author,
                        "channel": channel_name,
                        "channel_id": channel_id,
                        "signal": "+".join(signals) if signals else "unknown",
                        "slack_ts": str(ts),
                    },
                }
            )

            max_processed_ts = max(max_processed_ts, ts_float)

        updated_state[channel_id] = str(max_processed_ts)

    save_state(updated_state)
    return docs


if __name__ == "__main__":
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        docs = fetch_slack_docs()
        print(f"Fetched {len(docs)} Slack docs")
        for doc in docs[:10]:
            meta = doc["metadata"]
            print(
                f"- {meta['channel']} | {meta['author']} | "
                f"{meta['signal']} | {meta['source']}"
            )
    except Exception as exc:
        LOGGER.exception("Slack ingestion failed: %s", exc)
        raise

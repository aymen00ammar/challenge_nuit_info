"""
chatbot_service.py
------------------
Manages per-user chat history in memory.
Designed to be easily upgraded to a database (SQLite/PostgreSQL)
by swapping the storage layer only.

Storage structure:
    chat_history: Dict[username -> List[{role, content, message_type, created_at}]]
"""

from datetime import datetime, timezone
from typing import List, Dict, Optional

# ── In-memory store (keyed by username extracted from JWT) ────────────────────
# Structure: { "admin": [ {role, content, message_type, created_at}, ... ] }
chat_history: Dict[str, List[Dict]] = {}

MAX_STORED_MESSAGES = 100   # cap per user to avoid unbounded memory growth


def get_history(username: str) -> List[Dict]:
    """Return full stored history for a user (display format)."""
    return chat_history.get(username, [])


def get_ollama_history(username: str) -> List[Dict]:
    """
    Return history in Ollama chat format: [{role, content}].
    Only 'user' and 'assistant' roles from valid on-topic turns are included
    (rejected out-of-scope/gibberish turns are excluded so they never bias the LLM).
    """
    raw = chat_history.get(username, [])
    return [
        {"role": msg["role"], "content": msg["content"]}
        for msg in raw
        if msg["role"] in ("user", "assistant")
        and msg.get("message_type") not in ("out_of_scope", "out_of_scope_user")
    ]


def add_message(
    username: str,
    role: str,
    content: str,
    message_type: str = "normal",
    timeline: Optional[Dict[str, str]] = None,
    data_sources_used: Optional[List[str]] = None,
    offline_fallback: bool = False,
) -> Dict:
    """
    Store a new message for the user.

    Parameters
    ----------
    username    : str  — the authenticated user
    role        : str  — 'user' | 'assistant' | 'system'
    content     : str  — the message text
    message_type: str  — 'normal' | 'technical' | 'alert' | 'medical_redirect'
    """
    if username not in chat_history:
        chat_history[username] = []

    message = {
        "id": len(chat_history[username]) + 1,
        "role": role,
        "content": content,
        "message_type": message_type,
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    if timeline is not None:
        message["timeline"] = timeline
    if data_sources_used is not None:
        message["data_sources_used"] = data_sources_used
    if offline_fallback:
        message["offline_fallback"] = True

    chat_history[username].append(message)

    # Cap history to avoid unbounded memory growth
    if len(chat_history[username]) > MAX_STORED_MESSAGES:
        chat_history[username] = chat_history[username][-MAX_STORED_MESSAGES:]

    return message


def clear_history(username: str) -> None:
    """Delete all stored messages for the given user."""
    if username in chat_history:
        del chat_history[username]

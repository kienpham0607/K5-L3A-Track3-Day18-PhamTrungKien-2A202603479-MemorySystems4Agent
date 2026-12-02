from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent User.md."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        del user_id  # Baseline scopes memory by thread only.
        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live baseline path is optional bonus.")
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return 0 if session is None else session.token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return 0 if session is None else session.prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())

        prompt_tokens = 0
        for item in session.messages:
            prompt_tokens += estimate_tokens(item["content"])
        prompt_tokens += estimate_tokens(message)

        response_text = self._offline_response(session.messages, message)

        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _offline_response(self, history: list[dict[str, str]], message: str) -> str:
        facts: dict[str, str] = {}
        for item in history:
            if item.get("role") == "user":
                facts.update(extract_profile_updates(item["content"]))

        folded = normalize_text(message).casefold()
        is_question = message.strip().endswith("?") or any(
            marker in folded
            for marker in (
                "tên gì",
                "ở đâu",
                "làm nghề",
                "nhắc lại",
                "là gì",
                "là ai",
                "như thế nào",
            )
        )
        if not is_question:
            return "Đã ghi nhận thông tin trong phiên hiện tại."

        parts: list[str] = []
        if any(key in folded for key in ("tên", "là ai")) and facts.get("name"):
            parts.append(f"Bạn tên là {facts['name']}.")
        if any(key in folded for key in ("ở đâu", "đang ở", "sống", "nơi ở", "còn ở")) and facts.get("location"):
            parts.append(f"Bạn đang ở {facts['location']}.")
        if any(key in folded for key in ("nghề", "làm gì", "công việc")) and facts.get("profession"):
            parts.append(f"Bạn làm {facts['profession']}.")
        if "style" in folded or "trả lời" in folded:
            if facts.get("response_style"):
                parts.append(f"Style trả lời: {facts['response_style']}.")
        if any(key in folded for key in ("đồ uống", "thích uống", "uống gì")) and facts.get("favorite_drink"):
            parts.append(f"Đồ uống yêu thích: {facts['favorite_drink']}.")
        if "món" in folded and facts.get("favorite_food"):
            parts.append(f"Món ăn yêu thích: {facts['favorite_food']}.")
        if any(key in folded for key in ("nuôi", "pet", "thú cưng", "con gì")) and facts.get("pet"):
            parts.append(f"Thú cưng: {facts['pet']}.")
        if any(key in folded for key in ("quan tâm", "sở thích", "thích gì", "đam mê")) and facts.get("interests"):
            parts.append(f"Mối quan tâm: {facts['interests']}.")

        if not parts and facts:
            for key, value in facts.items():
                parts.append(f"{key}: {value}")
        return " ".join(parts) if parts else "Mình chưa nhớ thông tin này trong thread hiện tại."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError

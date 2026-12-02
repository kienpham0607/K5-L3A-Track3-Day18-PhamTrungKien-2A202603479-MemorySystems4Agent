from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import find_known_locations, normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: session memory + persistent User.md + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("Live advanced path is optional bonus.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        if updates:
            current = self.profile_store.facts(user_id)
            merged = dict(updates)
            for key in ("response_style", "interests"):
                if key in updates:
                    merged[key] = self._merge_fact(current.get(key), updates[key])
            self.profile_store.upsert_facts(user_id, merged)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response_text)

        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(
            response_text
        )
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
            "memory_path": str(self.profile_store.path_for(user_id)),
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        total = estimate_tokens(profile) + estimate_tokens(str(ctx.get("summary") or ""))
        for message in ctx.get("messages") or []:
            if isinstance(message, dict):
                total += estimate_tokens(str(message.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.facts(user_id)
        ctx = self.compact_memory.context(thread_id)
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
                "tóm tắt",
                "hiện tại",
                "đang ở",
                "còn ở",
                "nếu ai đó",
                "bạn biết",
                "quan tâm",
                "sở thích",
            )
        )
        if not is_question:
            return "Đã cập nhật hồ sơ bền vững và ghi nhận trong phiên."

        wanted: list[str] = []
        ask_name = any(key in folded for key in ("tên", "là ai", "tóm tắt", "biết"))
        ask_location = any(key in folded for key in ("ở đâu", "đang ở", "còn ở", "sống", "nơi ở")) or bool(
            find_known_locations(message)
        )
        ask_profession = any(key in folded for key in ("nghề", "làm gì", "công việc"))
        ask_style = any(key in folded for key in ("style", "trả lời", "bullet"))
        ask_drink = any(key in folded for key in ("đồ uống", "thích uống", "uống gì"))
        ask_food = "món" in folded or "ăn gì" in folded
        ask_pet = any(key in folded for key in ("nuôi", "pet", "thú cưng", "con gì"))
        ask_interests = any(key in folded for key in ("quan tâm", "sở thích", "thích gì", "đam mê", "tóm tắt"))

        # Broad recall prompts include the core stable profile slots.
        broad = any(key in folded for key in ("nhắc lại", "tóm tắt", "là ai", "hiện tại mình"))

        if ask_name or broad:
            wanted.append("name")
        if ask_location or broad:
            wanted.append("location")
        if ask_profession or broad:
            wanted.append("profession")
        if ask_style or broad:
            wanted.append("response_style")
        if ask_drink:
            wanted.append("favorite_drink")
        if ask_food:
            wanted.append("favorite_food")
        if ask_pet:
            wanted.append("pet")
        if ask_interests:
            wanted.append("interests")

        if not wanted:
            wanted = list(facts.keys())

        parts: list[str] = []
        for key in wanted:
            value = facts.get(key)
            if not value:
                continue
            label = PROFILE_FIELDS.get(key, key)
            parts.append(f"{label}: {value}.")

        if not parts:
            summary = str(ctx.get("summary") or "").strip()
            if summary:
                return f"Theo ngữ cảnh phiên: {summary}"

        # Keep answers focused on current facts only — never restate superseded values.
        return " ".join(parts) if parts else "Mình chưa có đủ thông tin bền vững trong hồ sơ."

    @staticmethod
    def _merge_fact(old: str | None, new: str) -> str:
        parts: list[str] = []
        seen: set[str] = set()
        for raw in f"{old or ''}, {new}".split(","):
            item = normalize_text(raw)
            key = item.casefold()
            if not item or key in seen:
                continue
            seen.add(key)
            parts.append(item)
        return ", ".join(parts)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError

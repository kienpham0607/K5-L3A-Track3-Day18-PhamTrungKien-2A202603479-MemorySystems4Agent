from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """Simple shared token estimator: ~4 characters per token."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        safe = self._safe_user_id(user_id)
        path = (self.root_dir / safe / "User.md").resolve()
        root = self.root_dir.resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"unsafe user id: {user_id}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        content = self.read_text(user_id)
        result: dict[str, str] = {}
        for match in re.finditer(r"^-\s*([a-z_]+):\s*(.+)$", content, flags=re.MULTILINE):
            result[match.group(1).strip()] = match.group(2).strip()
        return result

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        current = self.facts(user_id)
        for key, value in updates.items():
            if value:
                current[key] = value
        lines = ["# User Profile", ""]
        for key in PROFILE_FIELDS:
            if key in current:
                lines.append(f"- {key}: {current[key]}")
        for key, value in current.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- {key}: {value}")
        lines.append("")
        return self.write_text(user_id, "\n".join(lines))

    @staticmethod
    def _safe_user_id(user_id: str) -> str:
        raw = unicodedata.normalize("NFC", (user_id or "").strip())
        if not raw:
            raise ValueError("empty user id")
        if re.search(r"[\\/:]|\.\.", raw) or raw in {".", ".."}:
            raise ValueError(f"unsafe user id: {user_id}")
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", raw) and "--" not in raw:
            return raw
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_-") or "user"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
        return f"{slug}--{digest}"


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        text = normalize_text(sentence)
        if not text or _is_question_like(text):
            continue
        folded = text.casefold()

        if _is_noise_sentence(folded):
            # Joke / meeting noise must not become new facts, but an explicit
            # "nghề vẫn là ..." affirmation in the same sentence is kept.
            profession = _extract_profession(text, folded)
            if profession:
                updates["profession"] = profession
            continue

        name = _extract_name(text)
        if name:
            updates["name"] = name

        location = _extract_location(text, folded)
        if location:
            updates["location"] = location

        profession = _extract_profession(text, folded)
        if profession:
            updates["profession"] = profession

        style = _extract_style(text, folded)
        if style:
            updates["response_style"] = _merge_csv(updates.get("response_style"), style)

        drink = _match_group(
            text,
            r"(?:đồ uống yêu thích|thích uống)\s+là\s+([^,.?!]+)",
        )
        if drink and not _looks_like_slot_noise(drink):
            updates["favorite_drink"] = drink

        food = _match_group(
            text,
            r"(?:món ăn yêu thích|món ruột)\s+là\s+([^,.?!]+)",
        )
        if food and not _looks_like_slot_noise(food):
            updates["favorite_food"] = food

        pet = _extract_pet(text, folded)
        if pet and not _looks_like_slot_noise(pet):
            updates["pet"] = pet

        interests = _extract_interests(text, folded)
        if interests:
            updates["interests"] = _merge_csv(updates.get("interests"), interests)

    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving early facts."""

    chunks: list[str] = []
    seen: set[str] = set()
    for message in messages:
        content = normalize_text(message.get("content", ""))
        if not content:
            continue
        # Prefer stable facts; otherwise keep a short prefix so summary stays small.
        updates = extract_profile_updates(content)
        pieces = [f"{key}: {value}" for key, value in updates.items()] if updates else []
        if not pieces:
            pieces = [content if len(content) <= 160 else content[:157] + "..."]
        for piece in pieces:
            key = piece.casefold()
            if key in seen:
                continue
            seen.add(key)
            chunks.append(piece)
    if not chunks:
        return ""
    if len(chunks) <= max_items:
        selected = chunks
    else:
        head = max(2, max_items // 2)
        tail = max(1, max_items - head)
        selected = chunks[:head] + chunks[-tail:]
    summary = " | ".join(selected)
    # Hard cap prevents recursive summary blow-ups across many compactions.
    return summary if len(summary) <= 800 else summary[:797] + "..."


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads: keep recent messages, summarize the rest."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages = thread["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})
        self._maybe_compact(thread_id)

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self._thread(thread_id)
        return {
            "messages": list(thread["messages"]),  # type: ignore[arg-type]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self._thread(thread_id)["compactions"])  # type: ignore[arg-type]

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, thread: dict[str, object]) -> int:
        total = estimate_tokens(str(thread.get("summary") or ""))
        for message in thread["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(str(message.get("content", "")))
        return total

    def _maybe_compact(self, thread_id: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        keep = max(0, self.keep_messages)

        while self._context_tokens(thread) > self.threshold_tokens and len(messages) > keep:
            if keep == 0:
                older, recent = messages, []
            else:
                older, recent = messages[:-keep], messages[-keep:]
            if not older:
                break

            summary_items: list[dict[str, str]] = []
            previous = str(thread.get("summary") or "").strip()
            if previous:
                summary_items.append({"role": "system", "content": previous})
            summary_items.extend(older)
            thread["summary"] = summarize_messages(summary_items)
            thread["messages"] = recent
            thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]
            messages = recent


def _is_question_like(text: str) -> bool:
    folded = text.casefold().strip()
    if folded.endswith("?"):
        return True
    question_markers = (
        "là gì",
        "gì vậy",
        "thử nhớ",
        "nhắc lại",
        "bạn có biết",
        "bạn biết",
        "như thế nào",
        "ở đâu",
        "tên gì",
        "làm nghề gì",
        "nuôi con gì",
        "là ai",
        "có sống ở",
        "giúp mình:",
        "nhắc ngắn",
        "thử mô tả",
        "đâu mới là",
    )
    return any(marker in folded for marker in question_markers)


def _looks_like_slot_noise(value: str) -> bool:
    folded = value.casefold().strip()
    if not folded or folded in {"gì", "đó", "này", "của mình"}:
        return True
    return any(token in folded for token in ("là gì", "của mình", "nhắc lại", " và ", "style"))


def _merge_csv(old: str | None, new: str) -> str:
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


def _is_noise_sentence(folded: str) -> bool:
    noise_markers = (
        "chỉ là nơi đi họp",
        "chỉ là câu đùa",
        "chỉ là đùa",
        "bay ra họp",
        "đi họp",
    )
    if any(marker in folded for marker in noise_markers):
        # Meeting-only sentences must not become location/profession facts.
        if "sống ở" not in folded and "làm việc ở" not in folded and "nghề" not in folded:
            return True
        if "chỉ là nơi đi họp" in folded or "chỉ là câu đùa" in folded or "chỉ là đùa" in folded:
            return True
    return False


def _match_group(text: str, pattern: str, flags: int = re.IGNORECASE) -> str | None:
    match = re.search(pattern, text, flags=flags)
    if not match:
        return None
    value = normalize_text(match.group(1))
    return value or None


def _extract_name(text: str) -> str | None:
    return _match_group(
        text,
        r"(?:mình\s+)?tên(?:\s+mình)?\s+là\s+([^,.]+?)(?=(?:\s+hiện|\s+và|\s+đang|[.,]|$))",
    )


def _extract_location(text: str, folded: str) -> str | None:
    if "không sống ở đó" in folded and "chuyển" not in folded and "sang" not in folded:
        return None

    # Handle corrections before generic "ở ..." matching so "không còn ở X"
    # does not get stored as the current location.
    if "không còn ở" in folded or "chuyển sang sống ở" in folded or "cập nhật từ" in folded:
        for pattern in (
            r"chuyển sang sống ở\s+([^,.]+)",
            r"nơi ở đã cập nhật từ\s+[^,]+\s+sang\s+([^,.]+)",
            r"giờ mình chuyển sang sống ở\s+([^,.]+)",
            r"đang làm việc ở\s+([^,.]+)",
            r"đang ở\s+([^,.]+)",
        ):
            value = _match_group(text, pattern)
            if value:
                locations = find_known_locations(value) or find_known_locations(text)
                denied = _match_group(text, r"không còn ở\s+([^,.]+)")
                if locations:
                    for loc, _ in locations:
                        if denied and loc.casefold() == denied.casefold():
                            continue
                        return loc
                if denied and value.casefold() == denied.casefold():
                    continue
                return value
        locations = find_known_locations(text)
        denied = _match_group(text, r"không còn ở\s+([^,.]+)")
        for loc, _ in locations:
            if denied and loc.casefold() == denied.casefold():
                continue
            return loc
        return None

    patterns = (
        r"đang sống ở\s+([^,.]+)",
        r"sống ở\s+([^,.]+)",
        r"làm việc ở\s+([^,.]+)",
        r"đang ở\s+([^,.]+)",
        r"hiện ở\s+([^,.]+)",
        r"nơi ở(?:\s+hiện tại)?\s+là\s+([^,.]+)",
        r"(?:^|[\s.])mình(?:\s+vẫn)?\s+ở\s+([^,.]+)",
    )
    for pattern in patterns:
        value = _match_group(text, pattern)
        if value:
            locations = find_known_locations(value)
            if locations:
                return locations[0][0]
            return value
    return None


def _clean_profession(value: str) -> str | None:
    cleaned = normalize_text(value)
    cleaned = re.split(
        r"\s+(?:chứ|cho|với|tại|ở|trong|nhưng|để|vì)\s+",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = re.sub(r"\s+(?:nữa|nhé|ạ|luôn)$", "", cleaned, flags=re.IGNORECASE).strip(" .,!")
    folded = cleaned.casefold()
    if not cleaned or _looks_like_slot_noise(cleaned):
        return None
    non_profession_prefixes = (
        "việc",
        "sạch",
        "bài",
        "lab",
        "thử",
        "lại",
        "xong",
        "thêm",
        "quen",
        "rõ",
        "sống",
        "ở ",
        "học ",
        "dùng ",
        "uống ",
        "ăn ",
        "nuôi ",
    )
    if folded.startswith(non_profession_prefixes) or any(
        bad in folded for bad in ("đúng việc", "từ xa", "benchmark", "dataset", "quán cà phê")
    ):
        return None
    if len(cleaned.split()) <= 6 and "làm" not in folded:
        return cleaned
    return None


def _extract_profession(text: str, folded: str) -> str | None:
    if "chỉ là câu đùa" in folded or "chỉ là đùa" in folded:
        kept = _match_group(text, r"(?:nghề(?:\s+của mình)?\s+vẫn là|vẫn là)\s+([^,.?!]+)")
        return _clean_profession(kept) if kept else None

    match = re.search(
        r"không còn làm\s+([^,.?!]+?)\s+nữa.*?(?:chuyển sang(?:\s+làm)?|làm)\s+([^,.?!]+)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return _clean_profession(match.group(2))

    patterns = (
        r"(?:chuyển sang làm|đổi nghề sang|làm nghề)\s+([^,.?!]+)",
        r"(?:nghề(?:\s+của mình)?|nghề nghiệp(?:\s+thì|\s+hiện tại)?|công việc hiện tại)\s+(?:vẫn\s+)?là\s+([^,.?!]+)",
        r"(?:đang làm|mình làm)\s+(?!việc\b|sạch\b|bài\b|lab\b|thử\b|lại\b|xong\b|thêm\b|quen\b|rõ\b|gì\b|sao\b)([^,.?!]+)",
        r"mình là\s+((?:kỹ sư|lập trình viên|giáo viên|bác sĩ|sinh viên|nhà nghiên cứu|chuyên viên|quản lý|kiến trúc sư|nhân viên|thực tập sinh)[^,.?!]*|[A-Za-z0-9_/-]+(?:\s+[A-Za-z0-9_/-]+){0,2}\s+(?:engineer|developer|scientist|analyst|designer|manager|researcher|architect|lead|intern)[^,.?!]*)",
    )
    for pattern in patterns:
        value = _match_group(text, pattern)
        if value:
            cleaned = _clean_profession(value)
            if cleaned:
                return cleaned
    return None


def _extract_style(text: str, folded: str) -> str | None:
    # Only learn style from instructional preference sentences.
    if not any(marker in folded for marker in ("muốn", "thích", "hãy", "ưu tiên", "style", "trả lời")):
        return None
    parts: list[str] = []
    if "3 bullet" in folded or "ba bullet" in folded:
        parts.append("3 bullet")
    if "ngắn gọn" in folded:
        parts.append("ngắn gọn")
    if "ví dụ thực" in folded:
        parts.append("có ví dụ thực tế")
    if "trade-off" in folded or "trade off" in folded:
        parts.append("nhấn trade-off")
    if "bullet" in folded and "3 bullet" not in parts:
        parts.append("bullet ngắn")
    if not parts:
        return None
    return ", ".join(dict.fromkeys(parts))


def _extract_pet(text: str, folded: str) -> str | None:
    if "corgi" in folded:
        return "corgi"
    match = _match_group(text, r"nuôi\s+(?:một\s+bé\s+|con\s+)?([^,.]+)")
    if match:
        return match
    return None


def _extract_interests(text: str, folded: str) -> str | None:
    if "không thích" in folded:
        return None

    spans: list[str] = []
    for pattern in (
        r"(?:quan tâm(?:\s+nhiều)?\s+(?:đến|tới)|sở thích(?:\s+kỹ thuật)?(?:\s+của mình)?\s+là|đam mê|tìm hiểu\s+về|đang đọc về|học thêm về)\s+([^.?!]+)",
        r"(?:^|[,;\s])mình\s+(?:vẫn\s+|còn\s+)?thích\s+([^.?!]+)",
    ):
        matched = _match_group(text, pattern)
        if matched:
            spans.append(matched)

    if not spans:
        return None

    ignore_fragments = (
        "cà phê",
        "trà ",
        "mì ",
        "phở",
        "style",
        "kiểu trả lời",
        "trả lời",
        "cách trình bày",
        "cách giải thích",
        "so sánh",
        "ví dụ",
        "vì dễ",
        "khi ",
        "hơn là",
    )
    items: list[str] = []
    seen: set[str] = set()
    for span in spans:
        cleaned_span = re.split(r"\s+(?:vì|nên|nhưng|khi|để)\s+", span, maxsplit=1, flags=re.IGNORECASE)[0]
        for raw_part in re.split(r",|\s+(?:và|cùng|lẫn)\s+", cleaned_span, flags=re.IGNORECASE):
            item = normalize_text(raw_part).strip(" .,!")
            low = item.casefold()
            if not item or len(item.split()) > 5 or _looks_like_slot_noise(item):
                continue
            if any(bad in low for bad in ignore_fragments):
                continue
            if low not in seen:
                seen.add(low)
                items.append(item)

    return ", ".join(items) if items else None

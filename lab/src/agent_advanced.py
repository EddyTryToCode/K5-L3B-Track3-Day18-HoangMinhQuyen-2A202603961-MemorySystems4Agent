from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_candidates,
    merge_candidates,
    messages_tokens,
    thread_key,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text

ADVANCED_SYSTEM_PROMPT = (
    "Bạn là trợ lý tiếng Việt có bộ nhớ dài hạn. Dùng hồ sơ User.md và phần tóm tắt bên dưới để trả lời; "
    "giá trị trong hồ sơ là thông tin hiện hành (đã tính đính chính), không nhắc lại giá trị cũ. "
    "Trả lời theo style người dùng mong muốn."
)
_LIVE_ROLES = {"user": "human", "assistant": "ai"}


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. within-session: recent messages của từng (user, thread) trong CompactMemoryManager
    2. persistent: User.md của từng user (đọc lại từ đĩa mỗi lượt, sống qua instance mới)
    3. compact: summary của phần lịch sử cũ khi thread vượt ngưỡng
    """

    DECAY_PROTECTED_FIELDS = frozenset({"name"})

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
        self._keys_by_thread: dict[str, list[str]] = {}
        # Bonus B2 (memory decay): tắt mặc định; bật bằng cách gán số lượt bán rã.
        self.decay_half_life_turns: int | None = None
        self.decay_min_score: float = 0.5
        # Bonus B3 (live mode)
        self.provider_input_tokens = 0
        self.live_errors = 0
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    # ------------------------------------------------------------------ public API

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        meta = self._meta_path(user_id)
        return self.profile_store.file_size(user_id) + (meta.stat().st_size if meta.is_file() else 0)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._keys_by_thread.get(thread_id, []))

    def thread_context(self, user_id: str, thread_id: str) -> dict[str, object]:
        """Context (messages/summary/compactions) của một thread của một user."""

        return self.compact_memory.context(thread_key(user_id, thread_id))

    # ------------------------------------------------------------------ offline path

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key, updates, skipped = self._remember(user_id, thread_id, message)   # 1-3
        prompt = self._estimate_prompt_context_tokens(user_id, thread_id)     # 4
        response = self._offline_response(user_id, thread_id, message)        # 5
        self._finish(key, thread_id, message, response, prompt)               # 6-7
        return {
            "response": response,
            "mode": "offline",
            "prompt_tokens": prompt,
            "profile_updates": updates,
            "skipped_low_confidence": skipped,
        }

    def _remember(self, user_id: str, thread_id: str, message: str) -> tuple[str, dict[str, str], list[str]]:
        """Trích fact → lọc theo confidence → ghi User.md → (decay) → append user message vào compact memory."""

        key = thread_key(user_id, thread_id)
        if key not in self._keys_by_thread.setdefault(thread_id, []):
            self._keys_by_thread[thread_id].append(key)
        candidates = extract_profile_candidates(message)
        threshold = self.config.confidence_threshold
        updates = merge_candidates(candidates, threshold)
        skipped = [f"{c.field}={c.value} ({c.confidence:.2f})" for c in candidates if c.confidence < threshold]
        changed = self.profile_store.upsert_facts(user_id, updates)
        if self.decay_half_life_turns:
            self._apply_decay(user_id, message, changed)
        self.compact_memory.append(key, "user", message)
        return key, updates, skipped

    def _finish(self, key: str, thread_id: str, message: str, response: str, prompt: int) -> None:
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """User.md (nguyên văn trên đĩa) + summary + recent messages (gồm message hiện tại đúng một lần)."""

        context = self.thread_context(user_id, thread_id)
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(str(context["summary"]))
            + messages_tokens(context["messages"])  # type: ignore[arg-type]
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời xác định từ hồ sơ đọc lại trên đĩa (không giữ dict fact trên RAM)."""

        return answer_from_facts(message, self.profile_store.facts(user_id))

    # ------------------------------------------------------------------ bonus B2: decay

    def _meta_path(self, user_id: str):
        return self.profile_store.path_for(user_id).with_name("memory_meta.json")

    def _apply_decay(self, user_id: str, message: str, changed: list[str]) -> None:
        """Decay theo đồng hồ logic (mỗi user message = 1 tick) và tần suất nhắc lại.

        score = hits * 0.5 ** ((clock - last_seen) / half_life); field không được bảo vệ có
        score < decay_min_score bị chuyển khỏi User.md sang mục archived của sidecar.
        """

        path = self._meta_path(user_id)
        meta = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"clock": 0, "fields": {}, "archived": {}}
        meta["clock"] += 1
        clock = meta["clock"]
        lowered = unicodedata.normalize("NFC", message).casefold()
        for key, value in self.profile_store.facts(user_id).items():
            entry = meta["fields"].setdefault(key, {"last_seen": clock, "hits": 0})
            if key in changed or unicodedata.normalize("NFC", value).casefold() in lowered:
                entry["last_seen"], entry["hits"] = clock, entry["hits"] + 1
            entry["hits"] = max(entry["hits"], 1)
            meta["archived"].pop(key, None)
        for key, entry in list(meta["fields"].items()):
            if key in self.DECAY_PROTECTED_FIELDS:
                continue
            score = entry["hits"] * 0.5 ** ((clock - entry["last_seen"]) / self.decay_half_life_turns)
            if score < self.decay_min_score:
                removed = self.profile_store.remove_fact(user_id, key)
                if removed is not None:
                    meta["archived"][key] = removed
                del meta["fields"][key]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    # ------------------------------------------------------------------ bonus B3: live

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key, updates, skipped = self._remember(user_id, thread_id, message)
        context = self.thread_context(user_id, thread_id)
        system = (
            ADVANCED_SYSTEM_PROMPT
            + "\n\n## User.md\n" + (self.profile_store.read_text(user_id) or "(trống)")
            + "\n\n## Tóm tắt hội thoại cũ\n" + (str(context["summary"]) or "(chưa có)")
        )
        recent = context["messages"]  # type: ignore[assignment]
        prompt = estimate_tokens(system) + messages_tokens(recent)  # type: ignore[arg-type]
        payload = [("system", system)] + [(_LIVE_ROLES[m["role"]], m["content"]) for m in recent]  # type: ignore[index]
        try:
            ai_message = self.langchain_agent.invoke(payload)
            response = message_text(ai_message).strip() or "(trống)"
            provider_tokens = input_tokens_from_usage([ai_message])
            mode = "live"
        except Exception as error:  # lỗi mạng/quota: ghi nhận rồi dùng câu trả lời offline
            self.live_errors += 1
            response = self._offline_response(user_id, thread_id, message)
            provider_tokens, mode = None, f"offline-fallback ({type(error).__name__})"
        self.provider_input_tokens += provider_tokens or 0
        self._finish(key, thread_id, message, response, prompt)
        return {
            "response": response,
            "mode": mode,
            "prompt_tokens": prompt,
            "provider_input_tokens": provider_tokens,
            "profile_updates": updates,
            "skipped_low_confidence": skipped,
        }

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: chat model của provider đã cấu hình; memory vẫn do code của lab quản lý
        (User.md được tiêm vào system prompt, compact summary thay cho lịch sử cũ)."""

        return build_chat_model(self.config.model)

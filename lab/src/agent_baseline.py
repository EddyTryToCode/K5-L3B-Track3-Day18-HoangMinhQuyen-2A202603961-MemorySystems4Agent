from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, fold_facts, messages_tokens, thread_key
from model_provider import build_chat_model, input_tokens_from_usage, message_text

# System prompt chỉ dùng ở live mode (offline không có system prompt nên không cộng vào prompt).
BASELINE_SYSTEM_PROMPT = (
    "Bạn là trợ lý tiếng Việt. Chỉ dùng thông tin có trong cuộc trò chuyện hiện tại, "
    "không bịa thông tin về người dùng. Trả lời ngắn gọn."
)
_LIVE_ROLES = {"user": "human", "assistant": "ai"}


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Lịch sử tách theo (user, thread); thread mới không thấy gì của thread cũ, kể cả cùng user.
    - Không có User.md, không compact: mỗi lượt xử lý lại toàn bộ lịch sử thread.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._keys_by_thread: dict[str, list[str]] = {}
        self.provider_input_tokens = 0
        self.live_errors = 0

        # Bonus live mode: chỉ bật khi không ép offline và config có provider + credentials.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = thread_key(user_id, thread_id)
        self._register(thread_id, key)
        if self.langchain_agent is not None:
            return self._reply_live(key, message)
        return self._reply_offline(key, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].token_usage for key in self._keys_by_thread.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].prompt_tokens_processed for key in self._keys_by_thread.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _register(self, thread_id: str, key: str) -> SessionState:
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._keys_by_thread.setdefault(thread_id, []).append(key)
        return self.sessions[key]

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Offline xác định. thread_id ở đây là khóa nội bộ do reply() truyền vào."""

        session = self._register(thread_id, thread_id) if thread_id not in self.sessions else self.sessions[thread_id]
        session.messages.append({"role": "user", "content": message})
        prompt = messages_tokens(session.messages)  # toàn bộ lịch sử, message hiện tại đúng một lần
        response = answer_from_facts(message, fold_facts(session.messages))
        self._finish(session, message, response, prompt)
        return {"response": response, "mode": "offline", "prompt_tokens": prompt}

    def _reply_live(self, key: str, message: str) -> dict[str, Any]:
        session = self.sessions[key]
        session.messages.append({"role": "user", "content": message})
        prompt = estimate_tokens(BASELINE_SYSTEM_PROMPT) + messages_tokens(session.messages)
        payload = [("system", BASELINE_SYSTEM_PROMPT)] + [(_LIVE_ROLES[m["role"]], m["content"]) for m in session.messages]
        try:
            ai_message = self.langchain_agent.invoke(payload)
            response = message_text(ai_message).strip() or "(trống)"
            provider_tokens = input_tokens_from_usage([ai_message])
            mode = "live"
        except Exception as error:  # lỗi mạng/quota: ghi nhận rồi dùng câu trả lời offline để run không dừng
            self.live_errors += 1
            response = answer_from_facts(message, fold_facts(session.messages))
            provider_tokens, mode = None, f"offline-fallback ({type(error).__name__})"
        self.provider_input_tokens += provider_tokens or 0
        self._finish(session, message, response, prompt)
        return {"response": response, "mode": mode, "prompt_tokens": prompt, "provider_input_tokens": provider_tokens}

    @staticmethod
    def _finish(session: SessionState, message: str, response: str, prompt: int) -> None:
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: chat model của provider đã cấu hình (import lazy trong build_chat_model)."""

        return build_chat_model(self.config.model)

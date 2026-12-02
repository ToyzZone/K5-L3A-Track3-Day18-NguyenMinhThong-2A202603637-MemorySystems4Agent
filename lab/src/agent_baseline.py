from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import answer_from_profile, estimate_tokens, extract_profile_updates, merge_fact
from model_provider import build_chat_model, input_tokens_from_usage, message_text

LIVE_SYSTEM_PROMPT = "Bạn là trợ lý hữu ích. Trả lời bằng tiếng Việt, ngắn gọn, chỉ dựa trên cuộc trò chuyện hiện tại."


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: remembers only the current thread's full history. No `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.provider_input_tokens = 0  # live mode only: what the provider actually billed as input
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # user_id is deliberately unused: the baseline has no per-user memory.
        if self.langchain_agent is not None:
            return self._run_turn(thread_id, message, self._live_response, "live")
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        return self._run_turn(thread_id, message, self._offline_response, "offline")

    def _run_turn(
        self, thread_id: str, message: str, respond: Callable[[SessionState, str], str], mode: str
    ) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        # The whole thread is re-sent every turn, current message included once.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        response = respond(session, message)
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": mode}

    def _offline_response(self, session: SessionState, message: str) -> str:
        # Same extractor as Advanced, but folded over this thread only, so a new thread knows nothing.
        # ponytail: re-folds the thread each turn (O(n^2) per thread); cache facts on SessionState if threads get long.
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                for key, value in extract_profile_updates(item["content"]).items():
                    facts[key] = merge_fact(key, facts.get(key, ""), value)
        return answer_from_profile(message, facts)

    def _live_response(self, session: SessionState, message: str) -> str:
        history = [("human" if m["role"] == "user" else "ai", m["content"]) for m in session.messages]
        result = self.langchain_agent.invoke([("system", LIVE_SYSTEM_PROMPT), *history])
        self.provider_input_tokens += input_tokens_from_usage([result]) or 0
        return message_text(result).strip()

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: a plain chat model fed the full thread history every turn."""

        return build_chat_model(self.config.model)

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_profile,
    estimate_tokens,
    extract_profile_facts,
    merge_fact,
    render_profile,
    visible_facts,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text

LIVE_SYSTEM_PROMPT = (
    "Bạn là trợ lý có bộ nhớ dài hạn. Trả lời bằng tiếng Việt, ngắn gọn. "
    "Hồ sơ User.md bên dưới là nguồn đúng nhất về người dùng: khi được hỏi về họ, dùng đúng giá trị "
    "trong hồ sơ và không nhắc lại giá trị cũ đã bị đính chính."
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


def _memory_key(user_id: str, thread_id: str) -> str:
    # Two users reusing the same thread name must never see each other's messages.
    return repr((user_id, thread_id))


class AdvancedAgent:
    """Agent B: recent messages + persistent `User.md` + compacted summary for long threads."""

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
        self.thread_compactions: dict[str, int] = {}
        self.provider_input_tokens = 0  # live mode only: what the provider actually billed as input
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._run_turn(user_id, thread_id, message, self._live_response, "live")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.thread_compactions.get(thread_id, 0)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._run_turn(user_id, thread_id, message, self._offline_response, "offline")

    def _run_turn(
        self, user_id: str, thread_id: str, message: str, respond: Callable[[str, str, str], str], mode: str
    ) -> dict[str, Any]:
        key = _memory_key(user_id, thread_id)
        before = self.compact_memory.compaction_count(key)
        self._update_profile(user_id, message)  # 1-2. extract facts, persist to User.md
        self.compact_memory.append(key, "user", message)  # 3. short-term memory
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)  # 4. what this turn carries
        response = respond(user_id, thread_id, message)  # 5.
        self.compact_memory.append(key, "assistant", response)  # 6.
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        self.thread_compactions[thread_id] = (
            self.compaction_count(thread_id) + self.compact_memory.compaction_count(key) - before
        )
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": mode}

    def _update_profile(self, user_id: str, message: str) -> None:
        """Every user turn advances the decay clock; facts below the confidence threshold are dropped (B1)."""

        turn, facts, other = self.profile_store.load_profile(user_id)
        turn += 1
        for field_name, (value, confidence) in extract_profile_facts(message).items():
            if confidence < self.config.confidence_threshold:
                continue
            old_value, old_confidence, _ = facts.get(field_name, ("", 0.0, 0))
            merged = merge_fact(field_name, old_value, value)
            if merged == old_value:  # restating a known fact reinforces it, never weakens it
                confidence = max(confidence, old_confidence)
            facts[field_name] = (merged, confidence, turn)
        self.profile_store.save_profile(user_id, turn, facts, other)

    def _profile_view(self, user_id: str) -> tuple[str, dict[str, str]]:
        """(prompt text, trusted facts) after decay (B2). Stale facts stay on disk, out of the prompt."""

        turn, facts, other = self.profile_store.load_profile(user_id)
        trusted = visible_facts(facts, turn, self.config.confidence_threshold)
        return render_profile(other, trusted), trusted

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Profile + summary + recent messages (current user message is already in recent)."""

        profile_text, _ = self._profile_view(user_id)
        context = self.compact_memory.context(_memory_key(user_id, thread_id))
        return (
            estimate_tokens(profile_text)
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(m["content"]) for m in context["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        _, facts = self._profile_view(user_id)
        return answer_from_profile(message, facts)

    def _live_response(self, user_id: str, thread_id: str, message: str) -> str:
        profile_text, _ = self._profile_view(user_id)
        context = self.compact_memory.context(_memory_key(user_id, thread_id))
        system = (
            f"{LIVE_SYSTEM_PROMPT}\n\n## User.md\n{profile_text or '(trống)'}"
            f"\n\n## Tóm tắt phần hội thoại cũ\n{context['summary'] or '(trống)'}"
        )
        history = [("human" if m["role"] == "user" else "ai", m["content"]) for m in context["messages"]]
        result = self.langchain_agent.invoke([("system", system), *history])
        self.provider_input_tokens += input_tokens_from_usage([result]) or 0
        return message_text(result).strip()

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: the same three memory layers, only the reply comes from a real chat model.

        Memory stays in our code (User.md + compact summary injected into the system prompt) instead
        of LangGraph tools/middleware, so offline and live differ only in the generator.
        """

        return build_chat_model(self.config.model)

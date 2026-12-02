"""Bonus evidence: B1 confidence threshold, B2 memory decay, B3 live path (with a fake model, no network)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import memory_store
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from memory_store import HEDGED_CONFIDENCE, STATED_CONFIDENCE, extract_profile_facts
from test_agents import ask, make_config


def test_b1_confidence_threshold_gates_hedged_facts(tmp_path: Path) -> None:
    assert extract_profile_facts("Mình đang sống ở Cần Thơ.")["location"] == ("Cần Thơ", STATED_CONFIDENCE)
    assert extract_profile_facts("Hình như tháng sau mình sẽ chuyển ra Hà Nội.")["location"] == ("Hà Nội", HEDGED_CONFIDENCE)

    def run(threshold: float, folder: str) -> str:
        config = replace(make_config(tmp_path), state_dir=tmp_path / folder, confidence_threshold=threshold)
        agent = AdvancedAgent(config, force_offline=True)
        agent.reply("u", "t", "Mình đang sống ở Cần Thơ.")
        agent.reply("u", "t", "Hình như tháng sau mình sẽ chuyển ra Hà Nội.")
        return ask(agent, "u", "fresh", "Mình đang ở đâu?")

    # Before/after on the same input: only the threshold changes the stored fact.
    strict, loose = run(0.7, "strict"), run(0.3, "loose")
    assert "cần thơ" in strict and "hà nội" not in strict
    assert "hà nội" in loose and "cần thơ" not in loose


def test_b2_decay_hides_unrepeated_facts_but_never_the_name(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(memory_store, "DECAY_HALF_LIFE_TURNS", 4)  # deterministic: the clock is user turns
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("u", "t", "Mình tên là Bảo An. Mình nuôi một con mèo tên Mướp.")  # turn 1
    assert "mèo" in ask(agent, "u", "q1", "Mình nuôi con gì?")  # turn 2: 0.9 * 0.5**(1/4) = 0.76 >= 0.7

    for _ in range(4):
        agent.reply("u", "t", "Hôm nay mình review pipeline.")  # turns 3-6, pet never restated
    answer = ask(agent, "u", "q2", "Mình tên gì và nuôi con gì?")  # turn 7: 0.9 * 0.5**(6/4) = 0.32
    assert "bảo an" in answer and "mèo" not in answer  # name is exempt, pet faded
    assert "mèo tên Mướp" in agent.profile_store.read_text("u")  # hidden from the prompt, not deleted

    agent.reply("u", "t", "Mình vẫn nuôi con mèo tên Mướp.")  # restating refreshes it
    assert "mèo" in ask(agent, "u", "q3", "Mình nuôi con gì?")

    # The default half-life (500 turns) leaves the same short scenario untouched.
    monkeypatch.setattr(memory_store, "DECAY_HALF_LIFE_TURNS", 500)
    assert "mèo" in ask(agent, "u", "q4", "Mình nuôi con gì?")


class FakeChatModel:
    """Stands in for a LangChain chat model: records the messages it is sent."""

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content="Bạn là Bảo An, đang ở Cần Thơ.", usage_metadata={"input_tokens": 50})


def test_b3_live_path_injects_memory_into_the_model_prompt(tmp_path: Path) -> None:
    advanced = AdvancedAgent(make_config(tmp_path), force_offline=True)
    advanced.langchain_agent = FakeChatModel()
    advanced.reply("u", "learn", "Mình tên là Bảo An. Mình đang sống ở Cần Thơ.")
    result = advanced.reply("u", "fresh", "Mình là ai?")

    system_role, system = advanced.langchain_agent.calls[-1][0]
    assert system_role == "system" and "Bảo An" in system and "Cần Thơ" in system  # profile reached the model
    assert advanced.langchain_agent.calls[-1][1:] == [("human", "Mình là ai?")]  # fresh thread: no old messages
    assert result == {"response": "Bạn là Bảo An, đang ở Cần Thơ.", "prompt_tokens": result["prompt_tokens"], "mode": "live"}
    assert advanced.provider_input_tokens == 100 and "Bảo An" in advanced.profile_store.read_text("u")

    baseline = BaselineAgent(make_config(tmp_path), force_offline=True)
    baseline.langchain_agent = FakeChatModel()
    baseline.reply("u", "t", "Mình tên là Bảo An.")
    baseline.reply("u", "t", "Mình là ai?")
    assert [role for role, _ in baseline.langchain_agent.calls[-1]] == ["system", "human", "ai", "human"]

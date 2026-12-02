from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def make_config(tmp_path: Path):
    """Isolated state under tmp_path and a tiny compact threshold so compaction happens fast."""

    return replace(load_config(), state_dir=tmp_path / "state", compact_threshold_tokens=80, compact_keep_messages=2)


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def ask(agent, user: str, thread: str, message: str) -> str:
    return norm(agent.reply(user, thread, message)["response"])


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    store = UserProfileStore(config.state_dir / "profiles")

    # Raw CRUD: missing file, write, edit once, edit miss, re-read from a new instance.
    assert store.read_text("an") == "" and store.file_size("an") == 0
    path = store.write_text("an", "# User.md\n- location: Cần Thơ\n- note: Cần Thơ mùa nước nổi\n")
    assert path.name == "User.md" and path.resolve().is_relative_to(store.root_dir.resolve())
    assert store.edit_text("an", "Cần Thơ", "Đà Lạt") is True
    assert store.read_text("an") == "# User.md\n- location: Đà Lạt\n- note: Cần Thơ mùa nước nổi\n"
    assert store.edit_text("an", "Hải Phòng", "Huế") is False
    assert UserProfileStore(store.root_dir).read_text("an").count("Đà Lạt") == 1
    assert store.file_size("an") == len(store.read_text("an").encode("utf-8"))

    # Users never share or escape a file, including ids differing only by case.
    assert store.read_text("binh") == ""
    assert store.path_for("An") != store.path_for("an")
    assert store.path_for("../../etc/passwd").resolve().is_relative_to(store.root_dir.resolve())

    # Through the agent: created on first fact, updated in place on correction.
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("chi", "t", "Mình tên là Thu Hà. Mình đang sống ở Hải Phòng.")
    first = agent.profile_store.read_text("chi")
    assert "Thu Hà" in first and "Hải Phòng" in first
    agent.reply("chi", "t", "Mình không còn ở Hải Phòng nữa, giờ mình sống ở Nha Trang.")
    updated = agent.profile_store.read_text("chi")
    assert "Nha Trang" in updated and "Hải Phòng" not in updated and "Thu Hà" in updated


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("short", "user", "Xin chào.")
    assert manager.compaction_count("short") == 0  # under threshold: nothing to compact

    first = "Mình tên là Bảo An."
    filler = [("Ghi chú dài về pipeline dữ liệu và lịch triển khai. " * 8) + str(i) for i in range(8)]
    for text in [first, *filler]:
        manager.append("long", "user", text)
    context = manager.context("long")

    assert manager.compaction_count("long") >= 2 and context["compactions"] == manager.compaction_count("long")
    assert context["messages"] == [{"role": "user", "content": text} for text in filler[-2:]]
    assert "bảo an" in norm(context["summary"])  # survives repeated compaction
    replaced = sum(estimate_tokens(text) for text in [first, *filler[:-2]])
    assert 0 < estimate_tokens(context["summary"]) < replaced / 2
    assert manager.compaction_count("short") == 0  # other thread untouched

    zero = CompactMemoryManager(threshold_tokens=1, keep_messages=0)
    zero.append("z", "user", "Mình tên là Bảo An.")
    assert zero.context("z")["messages"] == [] and "bảo an" in norm(zero.context("z")["summary"])


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply("tram", "learn", "Tôi tên là Bảo Trâm. Tôi đang sống ở Cần Thơ và làm data analyst.")
        agent.reply("tram", "learn", "Tôi không còn ở Cần Thơ nữa mà đã chuyển về Đà Lạt.")
        agent.reply("tram", "learn", "Vinh chỉ là nơi tôi đi công tác tuần trước.")

    # Baseline: remembers inside the thread, forgets in a new one.
    assert "đà lạt" in ask(baseline, "tram", "learn", "Tôi đang ở đâu?")
    assert "bảo trâm" not in ask(baseline, "tram", "fresh", "Tôi tên gì?")

    # Advanced: a brand-new instance on the same state still knows, with the corrected value only.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = ask(restarted, "tram", "fresh", "Tên tôi, nơi tôi sống và nghề của tôi là gì?")
    assert "bảo trâm" in answer and "đà lạt" in answer and "data analyst" in answer
    assert "cần thơ" not in answer and "vinh" not in answer
    assert "bảo trâm" not in ask(restarted, "someone_else", "fresh", "Tôi tên gì?")


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    messages = ["Mình tên là Minh Thư."]
    messages += [("Bối cảnh vận hành dài về hệ thống gợi ý sản phẩm. " * 8) + str(i) for i in range(30)]
    for text in messages:
        baseline.reply("thu", "long", text)
        advanced.reply("thu", "long", text)

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    assert "minh thư" in ask(advanced, "thu", "long", "Mình tên gì?")  # compaction kept the fact

    # Trade-off: on a 2-turn thread the profile overhead makes Advanced cost more, not less.
    for text in ("Mình tên là Minh Thư.", "Hôm nay trời đẹp."):
        baseline.reply("thu", "short", text)
        advanced.reply("thu", "short", text)
    assert advanced.prompt_token_usage("short") > baseline.prompt_token_usage("short")


@pytest.mark.parametrize(
    "message,expected,forbidden",
    [
        ("Trước đây mình là giáo viên, giờ mình là kỹ sư phần mềm.", {"profession": "kỹ sư phần mềm"}, ["giáo viên"]),
        ("Mình vừa chuyển từ Huế sang Đà Nẵng.", {"location": "Đà Nẵng"}, ["Huế"]),
        ("Giờ mình sống ở Cần Thơ chứ không còn ở Vũng Tàu nữa.", {"location": "Cần Thơ"}, ["Vũng Tàu"]),  # new value first
        ("Quê mình ở Nghệ An nhưng mình đang sống ở Hà Nội.", {"location": "Hà Nội"}, ["Nghệ An"]),
        ("Mình đang ở Pleiku.", {"location": "Pleiku"}, []),  # outside KNOWN_LOCATIONS
        ("Mình ở Vinh hai ngày, chỉ là đi công tác thôi.", {}, ["Vinh"]),
        ("Mình chuyển sang làm data scientist, nhưng đó chỉ là câu đùa.", {}, ["data scientist"]),
        ("Mình nuôi một con mèo tên Mướp.", {"pet": "mèo tên Mướp"}, []),  # pet name is not the user's name
        ("Bạn còn nhớ mình làm nghề gì không?", {}, []),
        ("Nhắc lại giúp mình: tên, nơi ở hiện tại.", {}, []),
        ("Mình nghĩ đây là phần sinh viên học được nhiều nhất.", {}, ["sinh viên"]),
        ("Nếu sau này mình nhắc Đà Nẵng thì đừng coi đó là nơi ở.", {}, ["Đà Nẵng"]),
    ],
)
def test_extraction_outside_dataset(message: str, expected: dict[str, str], forbidden: list[str]) -> None:
    facts = extract_profile_updates(message)
    for key, value in expected.items():
        assert facts.get(key) == value
    stored = " ".join(facts.values())
    assert not any(word in stored for word in forbidden)
    assert "name" not in facts

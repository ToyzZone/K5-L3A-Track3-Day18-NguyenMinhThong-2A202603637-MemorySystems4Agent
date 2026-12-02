from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)
SUITES = (
    ("Standard", "conversations.json"),
    ("Long-Context Stress", "advanced_long_context.json"),
)
_UNKNOWN_MARKERS = ("chưa có thông tin", "không biết", "không nhớ", "không rõ")


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of conversations")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _coverage(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    answer = _norm(answer)
    return sum(_norm(item) in answer for item in expected) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 if every expected string appears, 0.5 if some do, 0 if none (or nothing expected)."""

    coverage = _coverage(answer, expected)
    return 1.0 if coverage == 1 else 0.5 if coverage > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """0-5 = 3 x fraction of expected facts present + 1 if concise (<= 60 tokens) + 1 if it does not dodge.

    String matching only: it cannot tell a correct sentence from one that also repeats a stale fact.
    """

    if not (answer or "").strip():
        return 0.0
    score = 3 * _coverage(answer, expected)
    score += 1 if estimate_tokens(answer) <= 60 else 0
    score += 0 if any(marker in _norm(answer) for marker in _UNKNOWN_MARKERS) else 1
    return round(min(5.0, score), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Train on each conversation, then ask each of its recall questions in its own fresh thread."""

    users = list(dict.fromkeys(c["user_id"] for c in conversations))  # ordered, no set iteration
    size_before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall: list[float] = []
    quality: list[float] = []
    for index, conversation in enumerate(conversations):
        user, prefix = conversation["user_id"], f"{index:02d}-{conversation['id']}"
        threads.append(f"{prefix}-train")
        for turn in conversation["turns"]:
            agent.reply(user, threads[-1], turn)
        for q_index, question in enumerate(conversation["recall_questions"]):
            threads.append(f"{prefix}-recall-{q_index}")
            # Only the question goes to the agent; expected_contains stays in the scorer.
            answer = agent.reply(user, threads[-1], question["question"])["response"]
            recall.append(recall_points(answer, question["expected_contains"]))
            quality.append(heuristic_quality(answer, question["expected_contains"]))
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall) / len(recall), 3) if recall else 0.0,
        response_quality=round(sum(quality) / len(quality), 2) if quality else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(u) - size_before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        (
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        )
        for row in rows
    ]
    return tabulate(table, headers=COLUMNS, tablefmt="github", disable_numparse=True)


def main() -> None:
    """Run both suites for Baseline and Advanced, each agent in its own fresh temporary state.

    `--live` (bonus) uses the provider from `.env`/environment instead of the offline path.
    """

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    live = "--live" in sys.argv[1:]
    if live and not config.live_mode:
        raise SystemExit("--live needs LLM_PROVIDER (+ credentials) and LAB_FORCE_OFFLINE unset.")
    mode = f"live {config.model.provider}/{config.model.model_name}" if live else "offline deterministic"
    print(f"Day18 memory benchmark - mode: {mode}")
    print(f"compact_threshold_tokens={config.compact_threshold_tokens} keep_messages={config.compact_keep_messages}")
    for title, filename in SUITES:
        conversations = load_conversations(config.data_dir / filename)
        turns = sum(len(c["turns"]) for c in conversations)
        questions = sum(len(c["recall_questions"]) for c in conversations)
        rows, extra = [], []
        for name, agent_class in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
                suite_config = replace(config, state_dir=Path(tmp))
                agent = agent_class(suite_config, force_offline=not live)
                rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
                if live:
                    extra.append(f"{name} provider-reported input tokens: {agent.provider_input_tokens}")
        print(f"\n## {title} ({len(conversations)} conversations, {turns} turns, {questions} recall questions)\n")
        print(format_rows(rows))
        for line in extra:
            print(line)
    print("\nQuality = 3 x expected-fact coverage + 1 if <= 60 tokens + 1 if no 'unknown' dodge (0-5).")


if __name__ == "__main__":
    main()

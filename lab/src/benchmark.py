from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import estimate_tokens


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
    """Read JSON conversations from disk."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    haystack = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in haystack)
    if hits == 0:
        return 0.0
    if hits == len(expected):
        return 1.0
    return 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline quality score in [0, 5].

    Formula:
    - 0 if empty answer
    - base 1.0 for any non-empty answer
    - + up to 3.0 from recall coverage (recall_points * 3)
    - + up to 1.0 for brevity (shorter answers preferred, capped)
    """

    text = (answer or "").strip()
    if not text:
        return 0.0
    score = 1.0
    score += 3.0 * recall_points(text, expected)
    length = estimate_tokens(text)
    if length <= 40:
        score += 1.0
    elif length <= 80:
        score += 0.5
    return round(min(5.0, score), 3)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config,
) -> BenchmarkRow:
    """Evaluate one agent over many conversations with fresh recall threads."""

    del config
    users = {str(item["user_id"]) for item in conversations}
    before = {user: agent.memory_file_size(user) for user in users}

    recall_scores: list[float] = []
    quality_scores: list[float] = []
    touched_threads: set[str] = set()

    for conversation in conversations:
        user_id = str(conversation["user_id"])
        train_thread = f"train-{conversation['id']}"
        touched_threads.add(train_thread)

        for turn in conversation.get("turns") or []:
            agent.reply(user_id, train_thread, str(turn))

        for index, item in enumerate(conversation.get("recall_questions") or []):
            question = str(item["question"])
            expected = list(item.get("expected_contains") or [])
            recall_thread = f"recall-{conversation['id']}-{index}"
            touched_threads.add(recall_thread)
            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    after = {user: agent.memory_file_size(user) for user in users}
    memory_growth = sum(after[user] - before[user] for user in users)

    agent_tokens = sum(agent.token_usage(thread) for thread in touched_threads)
    prompt_tokens = sum(agent.prompt_token_usage(thread) for thread in touched_threads)
    compactions = sum(agent.compaction_count(thread) for thread in touched_threads)

    recall_avg = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    quality_avg = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=round(recall_avg, 4),
        response_quality=round(quality_avg, 4),
        memory_growth_bytes=memory_growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Print a markdown table with the required columns."""

    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            row.recall_score,
            row.response_quality,
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def _run_suite(title: str, dataset: Path, base_config: LabConfig) -> str:
    conversations = load_conversations(dataset)
    rows: list[BenchmarkRow] = []

    with tempfile.TemporaryDirectory(prefix="day18-baseline-") as baseline_tmp:
        baseline_config = replace(base_config, state_dir=Path(baseline_tmp))
        baseline = BaselineAgent(baseline_config, force_offline=True)
        rows.append(run_agent_benchmark("Baseline", baseline, conversations, baseline_config))

    with tempfile.TemporaryDirectory(prefix="day18-advanced-") as advanced_tmp:
        advanced_config = replace(base_config, state_dir=Path(advanced_tmp))
        advanced = AdvancedAgent(advanced_config, force_offline=True)
        rows.append(run_agent_benchmark("Advanced", advanced, conversations, advanced_config))

    return f"## {title}\n\n{format_rows(rows)}\n"


def main() -> None:
    """Run Standard and Long-context stress suites offline."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    data_dir = root / "lab" / "raw-data"

    sections = [
        _run_suite("Standard benchmark", data_dir / "conversations.json", config),
        _run_suite("Long-context stress benchmark", data_dir / "advanced_long_context.json", config),
    ]
    print("\n".join(sections))


if __name__ == "__main__":
    main()

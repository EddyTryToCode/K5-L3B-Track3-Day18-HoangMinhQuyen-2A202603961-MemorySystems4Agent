from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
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


SUITES = (("Standard", "conversations.json"), ("Long-Context Stress", "advanced_long_context.json"))
AGENTS = (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent))
HEADERS = [
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
]
CONCISE_TOKENS = 80
UNKNOWN_MARKER = "chưa có thông tin"


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (UTF-8) và kiểm tra đó là danh sách conversation."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations")
    return data


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có hoặc expected rỗng (NFC + casefold)."""

    if not expected:
        return 0.0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality 0–5 = 3·coverage + 1·concise + 1·grounded.

    - coverage: tỉ lệ chuỗi kỳ vọng xuất hiện (0 nếu expected rỗng)
    - concise: 1 nếu câu trả lời có 1..80 token ước lượng
    - grounded: 1 nếu câu trả lời không rỗng và không thừa nhận thiếu thông tin
    Chỉ là heuristic chuỗi, không đánh giá ngữ nghĩa như model thật.
    """

    if not (answer or "").strip():
        return 0.0
    coverage = _hits(answer, expected) / len(expected) if expected else 0.0
    concise = 1.0 if 0 < estimate_tokens(answer) <= CONCISE_TOKENS else 0.0
    grounded = 0.0 if UNKNOWN_MARKER in _norm(answer) else 1.0
    return round(min(5.0, max(0.0, 3 * coverage + concise + grounded)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Giao thức thống nhất: nạp từng conversation vào training thread riêng, ngay sau đó hỏi từng câu
    recall trong một thread mới; cộng token/prompt/compact của mọi thread; growth = sau - trước."""

    users = list(dict.fromkeys(conversation["user_id"] for conversation in conversations))
    before = {user: agent.memory_file_size(user) for user in users}
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    for index, conversation in enumerate(conversations):
        user = conversation["user_id"]
        train_thread = f"{index:02d}-{conversation['id']}-train"
        threads.append(train_thread)
        for turn in conversation["turns"]:
            agent.reply(user, train_thread, turn)
        for q_index, question in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{index:02d}-{conversation['id']}-recall-{q_index}"
            threads.append(recall_thread)
            # Chỉ chuỗi câu hỏi đi vào agent; expected_contains chỉ dùng để chấm.
            answer = agent.reply(user, recall_thread, question["question"])["response"]
            expected = question.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))
    after = {user: agent.memory_file_size(user) for user in users}
    count = len(recall_scores)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=round(sum(recall_scores) / count, 4) if count else 0.0,
        response_quality=round(sum(quality_scores) / count, 4) if count else 0.0,
        memory_growth_bytes=sum(after[user] - before[user] for user in users),
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown (github) với đủ 6 chỉ số."""

    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=HEADERS, tablefmt="github", disable_numparse=True)


def suite_header(name: str, conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(conversation["turns"]) for conversation in conversations)
    questions = sum(len(conversation.get("recall_questions", [])) for conversation in conversations)
    return f"## {name} — {len(conversations)} conversations / {turns} turns / {questions} recall questions"


def run_suite(
    config,
    conversations: list[dict[str, Any]],
    agents=AGENTS,
    force_offline: bool = True,
    configure: Callable[[Any], None] | None = None,
) -> tuple[list[BenchmarkRow], list[Any]]:
    """Mỗi agent chạy trên một agent mới + thư mục state tạm mới (tự dọn khi xong)."""

    rows, instances = [], []
    for name, factory in agents:
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            agent = factory(dataclasses.replace(config, state_dir=Path(tmp)), force_offline=force_offline)
            if configure is not None:
                configure(agent)
            rows.append(run_agent_benchmark(name, agent, conversations, config))
            instances.append(agent)
    return rows, instances


# ---------------------------------------------------------------------------
# Bonus (python lab/src/benchmark.py --bonus): dữ liệu giả lập ngoài dataset
# ---------------------------------------------------------------------------

BONUS_CONFIDENCE_SCRIPTS = {
    "hedged": ["Mình tên là Thu Hà. Mình đang sống ở Đà Lạt.", "Hình như tháng sau mình sẽ chuyển ra Hà Nội."],
    "confirmed": ["Mình tên là Thu Hà. Mình đang sống ở Đà Lạt.", "Mình đã chuyển ra Hà Nội sống rồi."],
}
BONUS_TRUE_LOCATION = {"hedged": "Đà Lạt", "confirmed": "Hà Nội"}


def run_bonus_confidence(config) -> str:
    """B1: so sánh hồ sơ/recall khi tắt (0.0) và bật (0.7) ngưỡng confidence."""

    table = []
    for scenario, script in BONUS_CONFIDENCE_SCRIPTS.items():
        for threshold in (0.0, 0.7):
            with tempfile.TemporaryDirectory(prefix="day18-b1-") as tmp:
                cfg = dataclasses.replace(config, state_dir=Path(tmp), confidence_threshold=threshold)
                writer = AdvancedAgent(cfg, force_offline=True)
                skipped = []
                for index, message in enumerate(script):
                    skipped += writer.reply("bonus_user", f"teach-{index}", message)["skipped_low_confidence"]
                answer = AdvancedAgent(cfg, force_offline=True).reply("bonus_user", "ask", "Hiện tại mình đang sống ở đâu?")["response"]
                truth = BONUS_TRUE_LOCATION[scenario]
                table.append([scenario, threshold, answer, "; ".join(skipped) or "-", "đúng" if _norm(truth) in _norm(answer) else "SAI"])
    return tabulate(table, headers=["Kịch bản", "Ngưỡng", "Trả lời ở thread mới", "Fact bị chặn", "Đúng thực tế?"], tablefmt="github")


def run_bonus_decay(config, conversations: list[dict[str, Any]]) -> str:
    """B2: Advanced trên Standard với decay tắt và bật (bán rã 30 / 10 lượt user)."""

    rows = []
    for half_life in (None, 30, 10):
        def configure(agent, half_life=half_life):
            agent.decay_half_life_turns = half_life
        label = "Advanced (decay off)" if half_life is None else f"Advanced (decay half-life={half_life})"
        suite_rows, _ = run_suite(config, conversations, agents=((label, AdvancedAgent),), configure=configure)
        rows += suite_rows
    return format_rows(rows)


# ---------------------------------------------------------------------------
# Bonus B3 (python lab/src/benchmark.py --live)
# ---------------------------------------------------------------------------


def run_live(config, root: Path, only: str | None = None) -> None:
    if not config.live_mode:
        print("Live mode chưa bật. Cần .env ở root với LLM_PROVIDER, LLM_MODEL, API key tương ứng và LAB_FORCE_OFFLINE=0;")
        print("cài lab/config/requirements-live.txt trong môi trường riêng. Core luôn chạy offline.")
        return
    print(f"# Live benchmark — provider={config.model.provider}, model={config.model.model_name}")
    print("Token trong bảng dùng cùng estimator với offline; provider input tokens là số provider báo về.")
    for name, filename in SUITES:
        if only and only.casefold() not in name.casefold():
            continue
        conversations = load_conversations(root / "lab/raw-data" / filename)
        print()
        print(suite_header(name, conversations))
        rows, agents = run_suite(config, conversations, force_offline=False)
        print(format_rows(rows))
        for row, agent in zip(rows, agents):
            print(f"- {row.agent_name}: provider input tokens = {agent.provider_input_tokens}, live errors = {agent.live_errors}")


def main() -> None:
    """Chạy hai suite Standard và Long-Context Stress cho Baseline và Advanced (offline).

    Cờ tùy chọn: --bonus (B1/B2), --live (B3, cần .env và dependency live).
    """

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    args = set(sys.argv[1:])
    if "--live" in args:
        only = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")), None)
        run_live(config, root, only)
        return

    datasets = {name: load_conversations(root / "lab/raw-data" / filename) for name, filename in SUITES}
    for index, (name, conversations) in enumerate(datasets.items()):
        if index:
            print()
        print(suite_header(name, conversations))
        rows, _ = run_suite(config, conversations)
        print(format_rows(rows))
    print()
    print(
        f"Config: compact_threshold_tokens={config.compact_threshold_tokens}, "
        f"compact_keep_messages={config.compact_keep_messages}, "
        f"confidence_threshold={config.confidence_threshold}, estimator=ceil(chars/4), mode=offline"
    )
    print("Quality = 3*coverage + 1*concise(<=80 token) + 1*grounded; recall = 1/0.5/0 (NFC+casefold).")

    if "--bonus" in args:
        print()
        print("## Bonus B1 — confidence threshold (dữ liệu giả lập ngoài dataset)")
        print(run_bonus_confidence(config))
        print()
        print("## Bonus B2 — memory decay trên Standard (đồng hồ logic = số user message của user)")
        print(run_bonus_decay(config, datasets["Standard"]))


if __name__ == "__main__":
    main()

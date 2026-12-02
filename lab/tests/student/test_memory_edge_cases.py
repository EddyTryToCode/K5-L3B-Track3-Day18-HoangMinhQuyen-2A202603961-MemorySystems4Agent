"""Ca kiểm tra ngoài dataset và các input mà autograder không kiểm (Review Focus trong plan)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

import benchmark
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_candidates,
    extract_profile_updates,
    messages_tokens,
)

ROOT = Path(__file__).resolve().parents[3]


def _cfg(tmp_path):
    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    return replace(load_config(tmp_path), state_dir=state, compact_threshold_tokens=80, compact_keep_messages=2)


# ---------- CP1a: estimator + store ----------

def test_user_id_collisions_and_unsafe_ids(tmp_path):
    store = UserProfileStore(tmp_path / "p")
    paths = {store.path_for(u) for u in ("a.b", "a_b", "A", "a", "Quyền", "quyen")}
    assert len(paths) == 6
    for p in paths:
        assert p.resolve().is_relative_to((tmp_path / "p").resolve())
    for bad in ("", "   ", "../x", "a/b", "a\\b", "C:x"):
        with pytest.raises(ValueError):
            store.path_for(bad)


def test_estimator_shared_and_monotonic():
    assert estimate_tokens("") == 0 and estimate_tokens("a") == 1
    assert estimate_tokens("x" * 400) == 100
    assert messages_tokens([{"role": "user", "content": "x" * 8}, {"role": "assistant", "content": ""}]) == 2


def test_upsert_replaces_and_merges(tmp_path):
    store = UserProfileStore(tmp_path / "p")
    store.upsert_facts("u", {"location": "Huế", "interests": "Python"})
    assert store.upsert_facts("u", {"location": "Đà Lạt", "interests": "RAG, python"}) == ["location", "interests"]
    # item nhắc lại ("python") giữ cách viết đầu tiên nhưng chuyển về cuối (mới nhất)
    assert store.facts("u") == {"location": "Đà Lạt", "interests": "RAG, Python"}
    assert "Huế" not in store.read_text("u")


# ---------- CP1b: extraction ----------

@pytest.mark.parametrize("text,field,value", [
    ("Mình tên là Trần Bảo Ngọc.", "name", "Trần Bảo Ngọc"),
    ("Mình vừa dọn về Đà Lạt sống.", "location", "Đà Lạt"),
    ("Tôi là data analyst ở một công ty bán lẻ.", "profession", "data analyst"),
    ("Đồ uống yêu thích của mình là trà đào.", "favorite_drink", "trà đào"),
    ("Mình nuôi một con mèo tên Mướp.", "pet", "mèo tên Mướp"),
])
def test_extraction_out_of_dataset_paraphrases(text, field, value):
    assert extract_profile_updates(text).get(field) == value


@pytest.mark.parametrize("text,location", [
    ("Mình không còn ở Cần Thơ nữa, giờ mình chuyển ra Hải Phòng.", "Hải Phòng"),
    ("Lúc đầu mình nói ở Vinh, nhưng thực ra mình đang sống ở Quy Nhơn.", "Quy Nhơn"),
    ("Nơi ở của mình đã đổi từ Huế sang Đà Lạt.", "Đà Lạt"),
    ("Mình sống ở Huế, tuần này đi công tác Hà Nội.", "Huế"),
])
def test_location_correction_variants(text, location):
    assert extract_profile_updates(text)["location"] == location


@pytest.mark.parametrize("text", [
    "Mình chỉ ghé Vũng Tàu công tác vài hôm.",
    "Mình đùa là sẽ chuyển sang làm designer thôi.",
    "Nhắc lại giúp mình: tên, nơi ở hiện tại và mình nuôi con gì.",
    "Bạn thử nhớ lại xem đồ uống yêu thích của mình là gì.",
    "Nếu sau này mình nhắc Hà Nội thì đừng coi đó là nơi ở.",
])
def test_noise_and_recall_requests_extract_no_identity(text):
    facts = extract_profile_updates(text)
    assert not {"location", "profession", "name", "pet", "favorite_drink"} & facts.keys()


@pytest.mark.parametrize("text", [
    "Mình nghĩ đây là phần sinh viên học được nhiều nhất.",   # lỗi thật tìm được khi quét dataset
    "Bạn của mình là designer rất giỏi.",
])
def test_profession_requires_first_person_subject(text):
    assert "profession" not in extract_profile_updates(text)


def test_profession_subject_variants():
    assert extract_profile_updates("Nghề nghiệp thì vẫn là MLOps engineer.")["profession"] == "MLOps engineer"
    assert extract_profile_updates("Nghề của mình vẫn là backend engineer.")["profession"] == "backend engineer"


def test_recall_verb_after_leading_clause_is_a_question():
    out = answer_from_facts("Ok rồi, nhắc lại giúp mình nơi ở hiện tại.", {"location": "Huế"})
    assert "Huế" in out


# ---------- Review fixes: input ngoài dataset do reviewer độc lập tìm ra ----------

@pytest.mark.parametrize("text", [
    "Mình ở Huế hay Hà Nội nhỉ",
    "Cho mình hỏi mình đang ở Huế hay Đà Nẵng",
    "Có phải mình là designer không",
    "Mình sống ở Huế phải không",
    "Bạn có nhớ mình là kỹ sư AI không",
    "Hãy nói lại mình là data engineer hay designer",
])
def test_questions_without_question_mark_store_nothing(text):
    assert extract_profile_updates(text) == {}


@pytest.mark.parametrize("text", [
    "Bạn mình là kỹ sư AI ở Seoul.",
    "Vợ mình sống ở Đà Nẵng.",
    "Ba mẹ mình ở Thái Nguyên.",
    "Công ty mình ở Hà Nội.",
    "Em gái mình là sinh viên.",
    "Chồng mình làm bác sĩ.",
    "Đồng nghiệp mình là product manager.",
])
def test_third_party_facts_are_not_the_users(text):
    assert not {"location", "profession"} & extract_profile_updates(text).keys()


@pytest.mark.parametrize("text,role", [
    ("Mình là AI engineer ở Huế.", "AI engineer"),
    ("Mình là kỹ sư phần mềm.", "kỹ sư phần mềm"),
    ("Mình đổi nghề sang data engineer.", "data engineer"),
    ("Mình vừa nhảy việc sang làm DevOps engineer.", "DevOps engineer"),
    ("Công việc của mình là kế toán.", "kế toán"),
    ("Mình làm nghề luật sư.", "luật sư"),
    ("Mình đã nghỉ làm giáo viên, giờ là kỹ sư phần mềm.", "kỹ sư phần mềm"),
])
def test_profession_variants(text, role):
    assert extract_profile_updates(text).get("profession") == role


@pytest.mark.parametrize("text,location", [
    ("Mình mới chuyển vào Sài Gòn.", "Sài Gòn"),
    ("Mình chuyển từ Huế vào Sài Gòn.", "Sài Gòn"),
    ("Mình chuyển từ Hà Nội về lại Huế.", "Huế"),
])
def test_move_variants(text, location):
    assert extract_profile_updates(text)["location"] == location


@pytest.mark.parametrize("text", [
    "Trước đây mình là data analyst.",
    "Hồi xưa mình làm giáo viên.",
    "Mình đã từng sống ở Huế.",
    "Năm ngoái mình sống ở Vinh.",
    "Mình sinh ra ở Vinh.",
    "Quê mình ở Nam Định.",
    "Mình đang ở Tokyo dự hội thảo.",
    "Mình đang ở Singapore để phỏng vấn.",
])
def test_past_hometown_and_short_stays_do_not_overwrite(text):
    assert not {"location", "profession"} & extract_profile_updates(text).keys()


def test_style_tags():
    facts = extract_profile_updates("Mình muốn bạn trả lời ngắn gọn thành 3 bullet, có ví dụ thực chiến.")
    assert facts["response_style"] == "ngắn gọn, 3 bullet, có ví dụ thực chiến"


def test_hedged_fact_has_low_confidence():
    cands = extract_profile_candidates("Hình như tháng sau mình sẽ chuyển ra Hà Nội.")
    assert [c.field for c in cands] == ["location"] and cands[0].confidence < 0.7
    assert extract_profile_updates("Hình như tháng sau mình sẽ chuyển ra Hà Nội.") == {}


# ---------- CP1c: summary + compact ----------

def test_oversized_message_single_compaction():
    manager = CompactMemoryManager(threshold_tokens=10, keep_messages=1)
    manager.append("t", "user", "x" * 4000)
    assert manager.compaction_count("t") == 0
    manager.append("t", "user", "y" * 4000)
    assert manager.compaction_count("t") == 1
    assert manager.context("t")["messages"] == [{"role": "user", "content": "y" * 4000}]


def test_summary_keeps_newest_fact_after_correction():
    manager = CompactMemoryManager(threshold_tokens=40, keep_messages=1)
    for msg in ["Mình đang sống ở Huế.", "a " * 100, "Giờ mình chuyển sang sống ở Đà Lạt.", "b " * 100, "c"]:
        manager.append("t", "user", msg)
    summary = manager.context("t")["summary"]
    assert "location=Đà Lạt" in summary and "location=Huế" not in summary


# ---------- CP2: baseline + bộ trả lời ----------

def test_same_thread_id_two_users_isolated(tmp_path):
    agent = BaselineAgent(_cfg(tmp_path), force_offline=True)
    agent.reply("a", "shared", "Mình tên là Lan Anh.")
    assert "lan anh" not in agent.reply("b", "shared", "Mình tên gì?")["response"].casefold()
    assert "lan anh" in agent.reply("a", "shared", "Mình tên gì?")["response"].casefold()


def test_baseline_prompt_counts_full_history_once(tmp_path):
    agent = BaselineAgent(_cfg(tmp_path), force_offline=True)
    first = agent.reply("u", "t", "Xin chào")["response"]
    agent.reply("u", "t", "Mình thích Python.")
    history = [estimate_tokens(x) for x in ("Xin chào", first, "Mình thích Python.")]
    assert agent.prompt_token_usage("t") == history[0] + sum(history)


def test_answer_never_echoes_stale_location():
    out = answer_from_facts("Mình còn ở Đà Nẵng không?", {"location": "Huế"})
    assert "Huế" in out and "Đà Nẵng" not in out


# ---------- CP3: advanced ----------

def test_recall_request_without_question_mark_does_not_write(tmp_path):
    agent = AdvancedAgent(_cfg(tmp_path), force_offline=True)
    agent.reply("u", "t", "Mình đang sống ở Huế.")
    before = agent.profile_store.read_text("u")
    agent.reply("u", "t", "Nhắc lại giúp mình: nơi ở hiện tại, nghề nghiệp và mình nuôi con gì.")
    agent.reply("u", "t", "Mình có còn ở Đà Nẵng không?")
    assert agent.profile_store.read_text("u") == before


def test_advanced_same_thread_id_two_users(tmp_path):
    agent = AdvancedAgent(_cfg(tmp_path), force_offline=True)
    agent.reply("a", "x", "Mình tên là Lan Anh.")
    agent.reply("b", "x", "Mình tên là Minh Khoa.")
    assert "minh khoa" not in agent.reply("a", "y", "Mình tên gì?")["response"].casefold()
    assert agent.thread_context("a", "x")["messages"][0]["content"] == "Mình tên là Lan Anh."
    assert agent.profile_store.path_for("a") != agent.profile_store.path_for("b")


def test_profile_file_is_readable_markdown(tmp_path):
    agent = AdvancedAgent(_cfg(tmp_path), force_offline=True)
    agent.reply("u", "t", "Mình tên là Trần Bảo Ngọc. Món ăn yêu thích của mình là bún bò.")
    assert agent.profile_store.read_text("u") == "# User.md\n- name: Trần Bảo Ngọc\n- favorite_food: bún bò\n"


# ---------- CP4: benchmark ----------

def test_benchmark_main_is_repeatable(capsys):
    benchmark.main()
    first = capsys.readouterr().out
    benchmark.main()
    second = capsys.readouterr().out
    assert first == second and first.count("| Baseline") == 2 and first.count("| Advanced") == 2
    assert "10 conversations / 101 turns / 14 recall questions" in first
    assert "1 conversations / 16 turns / 3 recall questions" in first


def test_benchmark_does_not_touch_repo_state():
    def snapshot():
        state = ROOT / "state"
        return sorted(map(str, state.rglob("*"))) if state.exists() else []

    before = snapshot()
    benchmark.main()
    assert snapshot() == before


def test_benchmark_recall_questions_use_fresh_threads(tmp_path):
    """Mỗi câu recall phải vào một thread chưa từng có message; câu hỏi là chuỗi, không kèm đáp án."""

    class Spy:
        def __init__(self):
            self.seen, self.fresh = set(), {}

        def reply(self, user_id, thread_id, message):
            assert isinstance(message, str)
            self.fresh[message] = thread_id not in self.seen
            self.seen.add(thread_id)
            return {"response": "Hà Nội"}

        def token_usage(self, thread_id): return 1
        def prompt_token_usage(self, thread_id): return 1
        def memory_file_size(self, user_id): return 0
        def compaction_count(self, thread_id): return 0

    conversations = [{"id": "c", "user_id": "u", "turns": ["học 1", "học 2"],
                      "recall_questions": [{"question": "hỏi 1", "expected_contains": ["Hà Nội"]},
                                           {"question": "hỏi 2", "expected_contains": ["Huế"]}]}]
    spy = Spy()
    row = benchmark.run_agent_benchmark("Spy", spy, conversations, _cfg(tmp_path))
    assert spy.fresh["hỏi 1"] and spy.fresh["hỏi 2"]
    assert row.recall_score == 0.5 and row.agent_tokens_only == 3


def test_quality_formula_examples():
    assert benchmark.heuristic_quality("Huế và Python", ["Huế", "Python"]) == 5
    assert benchmark.heuristic_quality("chưa có thông tin về nơi ở", ["Huế"]) == 1
    assert benchmark.heuristic_quality("", ["Huế"]) == 0

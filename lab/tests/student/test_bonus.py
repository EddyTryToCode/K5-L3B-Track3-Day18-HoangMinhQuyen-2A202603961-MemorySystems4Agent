"""Bonus B1 (confidence), B2 (decay), B3 (live wiring với model giả, không cần mạng/API key)."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


def make_config(tmp_path, **overrides):
    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    return replace(load_config(tmp_path), state_dir=state, compact_threshold_tokens=80, compact_keep_messages=2, **overrides)


# ---------- B1: confidence threshold ----------

HEDGED = ["Mình tên là Thu Hà. Mình đang sống ở Đà Lạt.", "Hình như tháng sau mình sẽ chuyển ra Hà Nội."]
CONFIRMED = HEDGED[:1] + ["Mình đã chuyển ra Hà Nội sống rồi."]


@pytest.mark.parametrize("threshold,script,expected,absent", [
    (0.7, HEDGED, "đà lạt", "hà nội"),      # tin cậy thấp bị chặn → giữ fact đúng
    (0.0, HEDGED, "hà nội", "đà lạt"),      # tắt ngưỡng → ghi nhận suy đoán (sai)
    (0.7, CONFIRMED, "hà nội", "đà lạt"),   # tin cậy cao vẫn cập nhật
])
def test_confidence_threshold_changes_profile(tmp_path, threshold, script, expected, absent):
    cfg = make_config(tmp_path, confidence_threshold=threshold)
    agent = AdvancedAgent(cfg, force_offline=True)
    for index, message in enumerate(script):
        agent.reply("ha", f"t{index}", message)
    answer = AdvancedAgent(cfg, force_offline=True).reply("ha", "q", "Hiện tại mình đang sống ở đâu?")["response"].casefold()
    assert expected in answer and absent not in answer


def test_low_confidence_fact_is_reported_not_stored(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    result = agent.reply("ha", "t", HEDGED[1])
    assert result["skipped_low_confidence"] == ["location=Hà Nội (0.40)"]
    assert "Hà Nội" not in agent.profile_store.read_text("ha")


# ---------- B2: memory decay ----------

def _decay_agent(tmp_path, half_life):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.decay_half_life_turns, agent.decay_min_score = half_life, 0.5
    return agent


def test_decay_by_time_and_frequency(tmp_path):
    agent = _decay_agent(tmp_path, 5)
    agent.reply("u", "t", "Mình tên là Thu Hà. Mình nuôi một con mèo tên Mướp.")
    for _ in range(3):
        agent.reply("u", "t", "Món ăn yêu thích của mình là bún bò.")
    for index in range(10):
        agent.reply("u", "t", f"Ghi chú trung tính số {index}.")
    facts = agent.profile_store.facts("u")
    assert "pet" not in facts                       # nhắc 1 lần, đã lâu → score < 0.5
    assert facts["favorite_food"] == "bún bò"       # nhắc 3 lần → 3 * 0.5 ** (10 / 5) = 0.75
    assert facts["name"] == "Thu Hà"                # field được bảo vệ
    assert "chưa có thông tin về thú cưng" in agent.reply("u", "q", "Mình nuôi con gì?")["response"]


def test_decay_off_keeps_everything(tmp_path):
    agent = _decay_agent(tmp_path, None)
    agent.reply("u", "t", "Mình nuôi một con mèo tên Mướp.")
    for index in range(30):
        agent.reply("u", "t", f"Ghi chú {index}.")
    assert agent.profile_store.facts("u")["pet"] == "mèo tên Mướp"
    assert not agent._meta_path("u").exists()


def test_archived_fact_comes_back_when_mentioned_again(tmp_path):
    agent = _decay_agent(tmp_path, 2)
    agent.reply("u", "t", "Mình nuôi một con mèo tên Mướp.")
    for index in range(6):
        agent.reply("u", "t", f"Ghi chú {index}.")
    assert "pet" not in agent.profile_store.facts("u")
    agent.reply("u", "t", "Mình nuôi một con mèo tên Mướp.")
    assert agent.profile_store.facts("u")["pet"] == "mèo tên Mướp"


# ---------- B3: live wiring (model giả, không gọi mạng) ----------

class FakeChatModel:
    def __init__(self):
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return SimpleNamespace(content="Bạn đang ở Huế.", usage_metadata={"input_tokens": 123})


class BrokenChatModel:
    def invoke(self, payload):
        raise TimeoutError("network down")


def test_live_advanced_injects_profile_and_summary(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = FakeChatModel()
    agent.reply("u", "t1", "Mình đang sống ở Huế.")
    result = agent.reply("u", "t2", "Mình đang ở đâu?")
    system_role, system_text = agent.langchain_agent.calls[-1][0]
    assert system_role == "system" and "- location: Huế" in system_text
    assert agent.langchain_agent.calls[-1][-1] == ("human", "Mình đang ở đâu?")
    assert result["mode"] == "live" and result["response"] == "Bạn đang ở Huế."
    assert result["provider_input_tokens"] == 123 and agent.provider_input_tokens == 246
    assert agent.prompt_token_usage("t2") == result["prompt_tokens"] > 0


def test_live_baseline_sends_only_thread_history(tmp_path):
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = FakeChatModel()
    agent.reply("u", "t1", "Mình đang sống ở Huế.")
    agent.reply("u", "t2", "Mình đang ở đâu?")
    payload = agent.langchain_agent.calls[-1]
    assert [role for role, _ in payload] == ["system", "human"]
    assert "Huế" not in " ".join(text for _, text in payload)


def test_live_error_falls_back_offline_and_is_counted(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = BrokenChatModel()
    result = agent.reply("u", "t", "Mình đang sống ở Huế. Mình đang ở đâu?")
    assert result["mode"].startswith("offline-fallback") and "Huế" in result["response"]
    assert agent.live_errors == 1


def test_force_offline_never_builds_live_model(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("LAB_FORCE_OFFLINE", "0")
    cfg = make_config(tmp_path)
    assert cfg.live_mode is True
    assert AdvancedAgent(cfg, force_offline=True).langchain_agent is None
    assert BaselineAgent(cfg, force_offline=True).langchain_agent is None

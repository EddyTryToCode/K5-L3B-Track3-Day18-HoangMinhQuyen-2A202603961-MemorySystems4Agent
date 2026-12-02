from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Config cô lập cho test: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    return replace(load_config(tmp_path), state_dir=state, compact_threshold_tokens=80, compact_keep_messages=2)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md tạo, đọc lại, sửa đúng một lần, không đổi khi chuỗi tìm không có; agent ghi fact xuống đĩa."""

    store = UserProfileStore(make_config(tmp_path).state_dir / "profiles")
    assert store.read_text("minh_thu") == ""
    path = store.write_text("minh_thu", "- location: Cần Thơ\n- location_note: Cần Thơ\n")
    assert path == store.path_for("minh_thu") and path.name == "User.md" and path.is_file()
    assert store.edit_text("minh_thu", "Cần Thơ", "Hải Phòng") is True
    assert store.read_text("minh_thu") == "- location: Hải Phòng\n- location_note: Cần Thơ\n"
    before = store.read_text("minh_thu")
    assert store.edit_text("minh_thu", "Đà Lạt", "x") is False and store.read_text("minh_thu") == before
    assert store.file_size("minh_thu") == len(before.encode("utf-8"))
    assert UserProfileStore(store.root_dir).read_text("minh_thu") == before

    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("bao_ngoc", "t1", "Mình tên là Trần Bảo Ngọc. Mình đang sống ở Cần Thơ.")
    text = agent.profile_store.read_text("bao_ngoc")
    assert "Trần Bảo Ngọc" in text and "Cần Thơ" in text


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài phải compact: giữ đúng recent, summary ngắn hơn phần bị thay và còn fact cũ."""

    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(cfg.compact_threshold_tokens, cfg.compact_keep_messages)
    manager.append("long", "user", "Mình tên là Hoàng Yến.")
    texts = [f"Bối cảnh vận hành pipeline số {i}. " * 15 for i in range(6)]
    for text in texts:
        manager.append("long", "user", text)
    ctx = manager.context("long")
    assert manager.compaction_count("long") >= 1 and ctx["compactions"] == manager.compaction_count("long")
    assert ctx["messages"] == [{"role": "user", "content": text} for text in texts[-2:]]
    assert "hoàng yến" in ctx["summary"].casefold()
    replaced = estimate_tokens("Mình tên là Hoàng Yến.") + sum(estimate_tokens(t) for t in texts[:-2])
    assert 0 < estimate_tokens(ctx["summary"]) < replaced
    assert manager.compaction_count("other") == 0 and manager.context("other")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance mới + thread mới (kể cả correction); Baseline chỉ nhớ trong thread cũ."""

    cfg = make_config(tmp_path)
    teach = "Mình tên là Hoàng Yến. Mình đang sống ở Cần Thơ. Mình làm data analyst."
    advanced = AdvancedAgent(cfg, force_offline=True)
    advanced.reply("yen", "s1", teach)
    advanced.reply("yen", "s1", "Mình không còn ở Cần Thơ, giờ mình chuyển ra Hải Phòng.")
    assert advanced.memory_file_size("yen") > 0
    question = "Tên mình, nơi ở hiện tại và nghề của mình là gì?"
    answer = AdvancedAgent(cfg, force_offline=True).reply("yen", "s2", question)["response"].casefold()
    assert "hoàng yến" in answer and "hải phòng" in answer and "data analyst" in answer
    assert "cần thơ" not in answer

    baseline = BaselineAgent(cfg, force_offline=True)
    baseline.reply("yen", "s1", teach)
    assert "hoàng yến" in baseline.reply("yen", "s1", question)["response"].casefold()
    assert "hoàng yến" not in baseline.reply("yen", "s2", question)["response"].casefold()


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced compact nên tổng prompt và prompt của lượt cuối nhỏ hơn Baseline, summary vẫn giữ tên."""

    cfg = make_config(tmp_path)
    baseline, advanced = BaselineAgent(cfg, force_offline=True), AdvancedAgent(cfg, force_offline=True)
    first = "Mình tên là Hoàng Yến."
    baseline.reply("r", "long", first)
    advanced.reply("r", "long", first)
    deltas = []
    for index in range(30):
        text = f"Ghi chú sự cố hệ thống số {index}: " + "log dài lặp lại. " * 20
        base_before, adv_before = baseline.prompt_token_usage("long"), advanced.prompt_token_usage("long")
        baseline.reply("r", "long", text)
        advanced.reply("r", "long", text)
        deltas.append((baseline.prompt_token_usage("long") - base_before, advanced.prompt_token_usage("long") - adv_before))
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
    assert deltas[-1][1] < deltas[-1][0]
    assert "hoàng yến" in str(advanced.thread_context("r", "long")["summary"]).casefold()

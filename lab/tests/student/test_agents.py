from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def make_config(tmp_path: Path):
    """Build an isolated config with a low compact threshold for student tests."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "runtime_state",
        compact_threshold_tokens=72,
        compact_keep_messages=3,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify User.md supports CRUD, single-occurrence edits, and per-user isolation."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("khanh_linh") == ""
    assert store.file_size("khanh_linh") == 0

    initial = "Nơi ở: Cần Thơ; dự phòng: Cần Thơ"
    written_path = store.write_text("khanh_linh", initial)
    assert written_path.exists()
    assert store.read_text("khanh_linh") == initial

    assert store.edit_text("khanh_linh", "Cần Thơ", "Quy Nhơn") is True
    updated = "Nơi ở: Quy Nhơn; dự phòng: Cần Thơ"
    assert store.read_text("khanh_linh") == updated
    assert store.edit_text("khanh_linh", "Vũng Tàu", "Đà Lạt") is False
    assert store.file_size("khanh_linh") == len(updated.encode("utf-8"))

    store.write_text("quoc_bao", "Nơi ở: Hải Phòng")
    assert store.read_text("quoc_bao") == "Nơi ở: Hải Phòng"
    assert store.read_text("khanh_linh") == updated


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify compaction preserves recent messages, keeps early facts, and isolates threads."""

    del tmp_path
    manager = CompactMemoryManager(threshold_tokens=70, keep_messages=2)
    turns = [
        "Mình tên là Thảo Vy và đang sống ở Quy Nhơn.",
        "Bản ghi thiết kế kiến trúc phân tán cho hệ thống thanh toán thời gian thực. " * 14,
        "Phân tích độ trễ truy vấn và chiến lược phân vùng dữ liệu theo khu vực. " * 14,
        "Tin nhắn gần đây số 1",
        "Tin nhắn gần đây số 2",
    ]
    for turn in turns:
        manager.append("session-main", "user", turn)

    ctx = manager.context("session-main")
    assert ctx["summary"].strip() != ""
    assert "thảo vy" in ctx["summary"].casefold()
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần đây số 1"},
        {"role": "user", "content": "Tin nhắn gần đây số 2"},
    ]
    assert manager.compaction_count("session-main") >= 1
    assert ctx["compactions"] == manager.compaction_count("session-main")

    manager.append("session-side", "user", "Phiên phụ ngắn gọn")
    assert manager.compaction_count("session-side") == 0
    assert manager.context("session-side")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across fresh instances/threads while Baseline forgets."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    intro = "Mình tên là Hoàng Nam. Hiện mình sống ở Đà Lạt và đang làm data scientist."
    baseline.reply("nam_user", "t1", intro)
    advanced.reply("nam_user", "t1", intro)

    same_thread = baseline.reply("nam_user", "t1", "Mình tên gì và làm nghề gì?")
    assert "hoàng nam" in same_thread["response"].casefold()

    fresh_baseline = baseline.reply("nam_user", "t2", "Mình tên gì và đang sống ở đâu?")
    assert "hoàng nam" not in fresh_baseline["response"].casefold()
    assert baseline.memory_file_size("nam_user") == 0

    reloaded_advanced = AdvancedAgent(config, force_offline=True)
    fresh_advanced = reloaded_advanced.reply(
        "nam_user",
        "t2",
        "Mình tên gì, đang sống ở đâu và làm nghề gì?",
    )
    answer = fresh_advanced["response"].casefold()
    assert "hoàng nam" in answer
    assert "đà lạt" in answer
    assert "data scientist" in answer
    assert reloaded_advanced.memory_file_size("nam_user") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt tokens between Baseline and Advanced on a multi-turn log."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    last_turn = ""
    for step in range(28):
        last_turn = (
            f"Nhật ký vận hành cụm dịch vụ vi mô đợt {step}: "
            + ("theo dõi thông lượng hàng đợi, tỉ lệ lỗi và chi phí bộ nhớ đệm. " * 9)
        )
        baseline.reply("ops_engineer", "incident-thread", last_turn)
        advanced.reply("ops_engineer", "incident-thread", last_turn)

    assert advanced.compaction_count("incident-thread") >= 2
    assert advanced.prompt_token_usage("incident-thread") > estimate_tokens(last_turn)
    assert advanced.prompt_token_usage("incident-thread") < baseline.prompt_token_usage("incident-thread")


def test_user_id_collision_and_path_safety(tmp_path: Path) -> None:
    """Ensure distinct non-ASCII or spaced user IDs never share User.md and unsafe IDs fail."""

    store = UserProfileStore(tmp_path / "profiles")
    store.write_text("ngọc", "Hồ sơ của Ngọc")
    store.write_text("ngạc", "Hồ sơ của Ngạc")
    store.write_text("user a", "Có khoảng trắng")
    store.write_text("user_a", "Có gạch dưới")

    assert store.path_for("ngọc") != store.path_for("ngạc")
    assert store.path_for("user a") != store.path_for("user_a")
    assert store.read_text("ngọc") == "Hồ sơ của Ngọc"
    assert store.read_text("ngạc") == "Hồ sơ của Ngạc"
    assert store.read_text("user a") == "Có khoảng trắng"
    assert store.read_text("user_a") == "Có gạch dưới"

    for bad_id in ("", "   ", "../escape", "..\\escape", "C:/escape"):
        with pytest.raises(ValueError):
            store.path_for(bad_id)


def test_correction_noise_and_unseen_entities(tmp_path: Path) -> None:
    """Verify unseen professions/interests, corrections, and noise filtering work out-of-dataset."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    agent.reply("minh_chau", "s1", "Mình tên là Minh Châu, đang sống ở Cần Thơ và đang làm data engineer.")
    agent.reply("minh_chau", "s1", "Mình quan tâm đến Rust và Kubernetes.")
    agent.reply("minh_chau", "s1", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Vũng Tàu.")
    agent.reply("minh_chau", "s1", "Mình không còn làm data engineer nữa, giờ chuyển sang security engineer.")
    agent.reply("minh_chau", "s1", "Hải Phòng chỉ là nơi đi họp với khách hàng, mình không sống ở đó.")
    agent.reply("minh_chau", "s1", " Mình có sống ở Cần Thơ không?")

    restarted = AdvancedAgent(config, force_offline=True)
    res = restarted.reply(
        "minh_chau",
        "recall-fresh",
        "Hiện tại mình đang ở đâu, làm nghề gì và quan tâm đến mảng nào?",
    )
    answer = res["response"].casefold()
    assert "vũng tàu" in answer
    assert "security engineer" in answer
    assert "rust" in answer and "kubernetes" in answer
    assert "cần thơ" not in answer
    assert "hải phòng" not in answer
    assert "data engineer" not in answer

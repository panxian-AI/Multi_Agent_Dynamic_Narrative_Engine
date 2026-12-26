import json
import sqlite3
from pathlib import Path

from madne.config import Settings
from madne.engine.context_store import ContextStore
from madne.engine.orchestrator import Orchestrator
from madne.llm import MockLLMClient
from madne.models import ChoiceCache, GameOutput, PlayerInput, StoryFramework
from madne.storage import SessionDatabase, SessionSaveStore


CYBERPUNK_INPUT = "我想要一个赛博朋克世界里，关于记忆买卖的侦探故事"


def make_settings(tmp_path: Path, compress_every: int = 2) -> Settings:
    return Settings(
        use_mock=True,
        data_dir=tmp_path,
        memory_compress_every=compress_every,
        review_max_rewrites=2,
        img_backend="mock",
    )


def database_for(tmp_path: Path) -> SessionSaveStore:
    """一会话一存档：引擎写在 <data_dir>/saves/<session>.db。"""
    return SessionSaveStore(tmp_path / "saves")


def read_runlog(tmp_path: Path, session: str) -> list[dict]:
    return database_for(tmp_path).load_run_log(session)


def test_mock_pipeline_single_cycle(tmp_path: Path):
    llm = MockLLMClient()
    orchestrator = Orchestrator(llm=llm, settings=make_settings(tmp_path))

    output = orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="demo")
    )

    assert isinstance(output, GameOutput)
    assert len(output.choices) == 3
    assert len(output.world_hash) == 64
    assert output.scene.scene_id == "scene_001"
    assert output.script.scene_id == "scene_001"
    assert output.script.lines

    output_path = orchestrator.output_path_for("demo")
    assert output_path is not None and output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(payload["choices"]) == 3

    for agent in (
        "intent",
        "planner",
        "world",
        "framework",
        "filler",
        "script",
        "guardian_world",
        "guardian_framework",
        "guardian_scene",
    ):
        assert llm.call_count(agent) > 0, f"{agent} 未被调用"

    entries = read_runlog(tmp_path, "demo")
    assert any(entry["status"] == "success" for entry in entries)
    assert {entry["agent"] for entry in entries} >= {
        "world",
        "framework",
        "npc",
        "filler",
        "script",
    }
    assert llm.call_count("npc") == 1
    assert llm.call_count("choice_cache") == 1
    assert orchestrator.choice_cache_for("demo") is not None


def test_multi_turn_continuation_and_memory_injection(tmp_path: Path):
    llm = MockLLMClient()
    orchestrator = Orchestrator(
        llm=llm,
        settings=make_settings(tmp_path, compress_every=2),
    )

    first = orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="multi")
    )
    assert first.choices

    first_choice = next(
        branch for branch in first.choices if branch.branch_id == "B"
    )
    first_text = f"{first_choice.branch_id}. {first_choice.description}"
    second = orchestrator.run_cycle(
        PlayerInput(text=f"我选择：{first_text}", session_id="multi"),
        player_choice=first_text,
        player_branch_id=first_choice.branch_id,
    )
    assert [branch.branch_id for branch in second.choices] == [
        "B1",
        "B2",
        "B3",
    ]

    second_choice = second.choices[0]
    second_text = f"{second_choice.branch_id}. {second_choice.description}"
    third = orchestrator.run_cycle(
        PlayerInput(text=f"我选择：{second_text}", session_id="multi"),
        player_choice=second_text,
        player_branch_id=second_choice.branch_id,
    )
    assert [branch.branch_id for branch in third.choices] == [
        "B1a",
        "B1b",
        "B1c",
    ]

    compressed_payload = database_for(tmp_path).load_compressed_memory("multi")
    assert compressed_payload is not None
    assert any(
        "盟友" in item for item in compressed_payload["player_preferences"]
    )

    planner_calls = llm.calls_for("planner")
    assert len(planner_calls) == 3
    assert "偏好通过寻求盟友推进调查" in planner_calls[-1].prompt

    entries = read_runlog(tmp_path, "multi")
    assert any(entry["agent"] == "npc_update" for entry in entries)

    npc_payload = database_for(tmp_path).load_npcs("multi")
    kai = next(item for item in npc_payload if item["npc_id"] == "npc_kai")
    assert kai["traits"]["loyalty"] > 85

    assert third.script.lines


def test_third_turn_framework_reflects_compressed_memory(tmp_path: Path):
    llm = MockLLMClient()
    orchestrator = Orchestrator(
        llm=llm,
        settings=make_settings(tmp_path, compress_every=2),
    )
    first = orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="memory-loop")
    )
    first_choice = next(
        branch for branch in first.choices if branch.branch_id == "B"
    )
    first_text = f"{first_choice.branch_id}. {first_choice.description}"
    second = orchestrator.run_cycle(
        PlayerInput(text=f"我选择：{first_text}", session_id="memory-loop"),
        player_choice=first_text,
        player_branch_id="B",
    )
    second_choice = second.choices[0]
    second_text = f"{second_choice.branch_id}. {second_choice.description}"
    third = orchestrator.run_cycle(
        PlayerInput(text=f"我选择：{second_text}", session_id="memory-loop"),
        player_choice=second_text,
        player_branch_id=second_choice.branch_id,
    )

    assert third.scene.scene_id == "scene_002"
    assert [branch.branch_id for branch in third.choices] == [
        "B1a",
        "B1b",
        "B1c",
    ]
    context = ContextStore.from_snapshot(
        database_for(tmp_path).load_latest_context("memory-loop")
    )
    framework = context.get("framework")
    assert isinstance(framework, StoryFramework)
    assert "盟友" in framework.main_plot or "同盟" in framework.main_plot
    assert any("盟友" in beat.summary for beat in framework.key_beats)
    assert "偏好通过寻求盟友推进调查" in llm.calls_for("planner")[-1].prompt


def test_choice_cache_prefetches_two_layers_and_consumes_them(
    tmp_path: Path,
):
    llm = MockLLMClient()
    orchestrator = Orchestrator(
        llm=llm,
        settings=make_settings(tmp_path, compress_every=50),
    )
    first = orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="cache")
    )

    cache = orchestrator.choice_cache_for("cache")
    assert isinstance(cache, ChoiceCache)
    for branch in first.choices:
        nexts = cache.next_choices(branch.branch_id)
        assert len(nexts) >= 3
        for next_choice in nexts:
            assert len(
                cache.grandchildren(branch.branch_id, next_choice.path[-1])
            ) >= 3
    assert llm.call_count("choice_cache") == 1

    first_choice = next(
        branch for branch in first.choices if branch.branch_id == "B"
    )
    first_text = f"{first_choice.branch_id}. {first_choice.description}"
    second = orchestrator.run_cycle(
        PlayerInput(text=f"我选择：{first_text}", session_id="cache"),
        player_choice=first_text,
        player_branch_id="B",
    )
    assert [branch.branch_id for branch in second.choices] == [
        "B1",
        "B2",
        "B3",
    ]
    # 第二轮直接使用上一层缓存，不应再次调用预取 AI。
    assert llm.call_count("choice_cache") == 1

    derived = orchestrator.choice_cache_for("cache")
    assert derived is not None
    assert all(option.depth == 1 for option in derived.options)
    assert [branch.branch_id for branch in derived.as_branches("B1")] == [
        "B1a",
        "B1b",
        "B1c",
    ]

    second_choice = second.choices[0]
    second_text = f"{second_choice.branch_id}. {second_choice.description}"
    third = orchestrator.run_cycle(
        PlayerInput(text=f"我选择：{second_text}", session_id="cache"),
        player_choice=second_text,
        player_branch_id=second_choice.branch_id,
    )
    assert [branch.branch_id for branch in third.choices] == [
        "B1a",
        "B1b",
        "B1c",
    ]
    # 第二层用完后，新一轮两层预取才会触发。
    assert llm.call_count("choice_cache") == 2


def test_prefetch_can_be_disabled(tmp_path: Path):
    llm = MockLLMClient()
    settings = Settings(
        use_mock=True,
        data_dir=tmp_path,
        memory_compress_every=50,
        review_max_rewrites=2,
        prefetch_choices=False,
        img_backend="mock",
    )
    orchestrator = Orchestrator(llm=llm, settings=settings)
    orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="no-prefetch")
    )

    assert llm.call_count("choice_cache") == 0
    assert orchestrator.choice_cache_for("no-prefetch") is None


def test_guardian_rejection_triggers_rewrite(tmp_path: Path):
    llm = MockLLMClient()
    bad_script = json.dumps(
        {
            "scene_id": "scene_001",
            "lines": [
                {
                    "speaker": "苏离",
                    "text": "我会无条件把一切都告诉你。",
                    "emotion": "坦诚",
                }
            ],
        },
        ensure_ascii=False,
    )
    # 第一次台本生成使用违规内容，重写时回退到默认合格台本。
    llm.push_responses("script", bad_script, front=True)

    passed = json.dumps(
        {"passed": True, "issues": [], "suggested_fix": None},
        ensure_ascii=False,
    )
    failed = json.dumps(
        {
            "passed": False,
            "issues": [
                {
                    "category": "character",
                    "detail": "苏离的台词违背其高 selfishness 权重",
                    "severity": "high",
                }
            ],
            "suggested_fix": "重写苏离台词，体现其自私与算计",
        },
        ensure_ascii=False,
    )
    # 第一轮四维审查：前三维通过，角色维度驳回；第二轮全部通过。
    llm.push_responses(
        "guardian_scene",
        passed,
        passed,
        passed,
        failed,
        passed,
        passed,
        passed,
        passed,
        front=True,
    )

    orchestrator = Orchestrator(
        llm=llm,
        settings=make_settings(tmp_path, compress_every=50),
    )
    output = orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="guardian")
    )

    assert llm.call_count("script") == 2
    entries = read_runlog(tmp_path, "guardian")
    assert any(entry["status"] == "review_rejected" for entry in entries)
    assert len(output.script.lines) == 4

    rewrite_prompt = llm.calls_for("script")[1].prompt
    assert "重写苏离台词" in rewrite_prompt


def test_medium_severity_issue_does_not_block_delivery(tmp_path: Path):
    llm = MockLLMClient()
    passed = json.dumps(
        {"passed": True, "issues": [], "suggested_fix": None},
        ensure_ascii=False,
    )
    medium_failure = json.dumps(
        {
            "passed": False,
            "issues": [
                {
                    "category": "literary",
                    "detail": "可优化环境描写",
                    "severity": "medium",
                }
            ],
            "suggested_fix": "补充一段环境细节",
        },
        ensure_ascii=False,
    )
    # 四维审查中只有文学维度给出 medium 建议，不应阻断交付。
    llm.push_responses(
        "guardian_scene",
        passed,
        passed,
        passed,
        medium_failure,
        front=True,
    )

    orchestrator = Orchestrator(
        llm=llm,
        settings=make_settings(tmp_path, compress_every=50),
    )
    orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="medium-issue")
    )

    assert llm.call_count("script") == 1
    entries = read_runlog(tmp_path, "medium-issue")
    assert not any(entry["status"] == "review_rejected" for entry in entries)
    script_entry = next(
        entry
        for entry in entries
        if entry["step_id"] == "05_script" and entry["status"] == "success"
    )
    assert "可优化环境描写" in (script_entry["detail"] or "")


def test_filler_retries_when_unknown_npc_id_used(tmp_path: Path):
    llm = MockLLMClient()
    bad_scene = json.dumps(
        {
            "scene_id": "scene_001",
            "summary": "林默在旧城咖啡馆等待委托人。",
            "setting": "雨夜的旧城咖啡馆。",
            "actions": ["林默检查桌上的记忆芯片。"],
            "events": ["街对面的全息广告突然熄灭。"],
            "involved_npcs": ["npc_not_registered"],
        },
        ensure_ascii=False,
    )
    llm.push_responses("filler", bad_scene, front=True)

    orchestrator = Orchestrator(
        llm=llm,
        settings=make_settings(tmp_path, compress_every=50),
    )
    output = orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="filler-retry")
    )

    assert llm.call_count("filler") == 2
    assert set(output.scene.involved_npcs) <= {"npc_suli", "npc_kai"}


def test_script_retries_when_unknown_speaker_used(tmp_path: Path):
    llm = MockLLMClient()
    bad_script = json.dumps(
        {
            "scene_id": "scene_001",
            "lines": [
                {
                    "speaker": "旁白",
                    "text": "雨声盖住了旧城的霓虹。",
                    "emotion": "冷静",
                }
            ],
        },
        ensure_ascii=False,
    )
    llm.push_responses("script", bad_script, front=True)

    orchestrator = Orchestrator(
        llm=llm,
        settings=make_settings(tmp_path, compress_every=50),
    )
    output = orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="script-retry")
    )

    assert llm.call_count("script") == 2
    assert all(
        line.speaker in {"林默", "苏离", "阿凯", "维拉"}
        for line in output.script.lines
    )


def test_resume_from_partial_context(tmp_path: Path):
    session = "resume"
    first_orchestrator = Orchestrator(
        llm=MockLLMClient(),
        settings=make_settings(tmp_path, compress_every=50),
    )
    first_orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id=session)
    )

    cycle_dir = tmp_path / "sessions" / session / "cycles" / "cycle_001"
    database = database_for(tmp_path)
    snapshot = database.load_latest_context(session)
    # 模拟在 World / Framework 完成后、NPC 初始化之前中断。
    snapshot["completed_steps"] = ["01_world", "02_framework"]
    for key in ("npcs", "scene", "script", "game_output"):
        snapshot["data"].pop(key, None)
    database.save_context(snapshot)
    output_path = cycle_dir / "output.json"
    output_path.unlink(missing_ok=True)

    resumed_orchestrator = Orchestrator(
        llm=MockLLMClient(),
        settings=make_settings(tmp_path, compress_every=50),
    )
    output = resumed_orchestrator.resume(session)

    assert isinstance(output, GameOutput)
    assert output_path.exists()

    entries = read_runlog(tmp_path, session)
    filler_success = [
        entry
        for entry in entries
        if entry["step_id"] == "04_filler" and entry["status"] == "success"
    ]
    framework_success = [
        entry
        for entry in entries
        if entry["step_id"] == "02_framework" and entry["status"] == "success"
    ]
    assert len(filler_success) == 2, "恢复后应重新执行未完成的 Filler"
    assert len(framework_success) == 1, "已完成的 Framework 不应重复执行"


def test_one_save_file_per_session(tmp_path: Path):
    """一会话一存档：不同会话各自落盘，互不干扰。"""
    llm = MockLLMClient()
    orchestrator = Orchestrator(llm=llm, settings=make_settings(tmp_path))

    orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="save-a")
    )
    orchestrator.run_cycle(
        PlayerInput(text=CYBERPUNK_INPUT, session_id="save-b")
    )

    saves_dir = tmp_path / "saves"
    files = sorted(path.name for path in saves_dir.glob("*.db"))
    assert files == ["save-a.db", "save-b.db"]

    # 两个存档各自只有自己的会话，不会串数据
    store = database_for(tmp_path)
    assert store.session_exists("save-a")
    assert store.session_exists("save-b")
    assert store.archive_for("save-a").load_run_log("save-b") == []
    assert store.archive_for("save-a").list_sessions()[0]["session_id"] == "save-a"

    # 删除一个存档不影响另一个
    assert store.delete_session("save-a") is True
    assert not store.session_exists("save-a")
    assert store.session_exists("save-b")
    assert store.archive_for("save-b").load_latest_context("save-b") is not None


def test_legacy_single_database_splits_per_session(tmp_path: Path):
    """旧的单库 madne.db 会按会话拆成独立存档，且只迁一次。"""
    legacy = tmp_path / "madne.db"
    database = SessionDatabase(legacy)
    for session_id in ("old-a", "old-b"):
        database.save_context(
            {
                "format_version": 1,
                "session_id": session_id,
                "cycle": 1,
                "completed_steps": [],
                "warnings": [],
                "data": {},
            }
        )
        database.save_run_log(
            session_id,
            {
                "cycle": 1,
                "step_id": "01_world",
                "agent": "world",
                "status": "success",
                "timestamp": "2026-01-01T00:00:00+00:00",
            },
        )

    store = SessionSaveStore(tmp_path / "saves")
    migrated = store.split_legacy_database(legacy)
    assert sorted(migrated) == ["old-a", "old-b"]
    assert sorted(path.name for path in (tmp_path / "saves").glob("*.db")) == [
        "old-a.db",
        "old-b.db",
    ]
    assert store.load_run_log("old-a")[0]["agent"] == "world"
    assert store.load_latest_context("old-b")["cycle"] == 1

    # 迁移标记生效后不再重复拆（即使某个存档被删掉）
    store.delete_session("old-a")
    assert store.split_legacy_database(legacy) == []
    assert not store.session_exists("old-a")


def _write_legacy_sessions(legacy: Path, session_ids: tuple[str, ...]) -> Path:
    """构造一个含指定会话的旧版单库。"""
    database = SessionDatabase(legacy)
    for session_id in session_ids:
        database.save_context(
            {
                "format_version": 1,
                "session_id": session_id,
                "cycle": 1,
                "completed_steps": [],
                "warnings": [],
                "data": {},
            }
        )
        database.save_run_log(
            session_id,
            {
                "cycle": 1,
                "step_id": "01_world",
                "agent": "world",
                "status": "success",
                "timestamp": "2026-01-01T00:00:00+00:00",
            },
        )
    return legacy


def test_legacy_split_does_not_skip_blocked_targets(tmp_path: Path):
    """目标路径被目录占位时，不能当成“已迁移”而丢掉该会话。"""
    legacy = _write_legacy_sessions(tmp_path / "madne.db", ("ok-a", "blocked-b"))
    saves = tmp_path / "saves"
    saves.mkdir()
    (saves / "blocked-b.db").mkdir()  # 非法占位

    store = SessionSaveStore(saves)
    migrated = store.split_legacy_database(legacy)

    assert sorted(migrated) == ["blocked-b", "ok-a"]
    assert store.session_exists("blocked-b")
    assert store.load_run_log("blocked-b")[0]["agent"] == "world"
    # 占位目录被挪走备份，不再挡住真正存档
    assert (saves / "blocked-b.db.broken").is_dir()


def test_legacy_split_repairs_corrupt_existing_save(tmp_path: Path):
    """已存在的 0 字节/非 SQLite 残骸应被重建，而不是被判为已迁移。"""
    legacy = _write_legacy_sessions(tmp_path / "madne.db", ("alpha", "beta"))
    saves = tmp_path / "saves"
    saves.mkdir()
    (saves / "beta.db").write_bytes(b"not a database" * 8)

    store = SessionSaveStore(saves)
    migrated = store.split_legacy_database(legacy)

    assert "beta" in migrated
    assert store.session_exists("beta")
    assert len(store.load_run_log("beta")) == 1


def test_legacy_split_keeps_retrying_until_all_sessions_migrate(
    tmp_path: Path, monkeypatch
):
    """只要有会话没迁成功就不写标记，下次启动能继续补迁。"""
    legacy = _write_legacy_sessions(tmp_path / "madne.db", ("one", "two"))
    store = SessionSaveStore(tmp_path / "saves")

    real_copy = SessionSaveStore._copy_session

    def flaky_copy(source, session_id, target):
        if session_id == "two":
            return False
        return real_copy(source, session_id, target)

    monkeypatch.setattr(
        SessionSaveStore, "_copy_session", staticmethod(flaky_copy)
    )
    assert store.split_legacy_database(legacy) == ["one"]
    assert not (tmp_path / "saves" / ".legacy-split").exists(), (
        "有失败会话时不能写迁移标记，否则会永久丢失该会话"
    )

    # 恢复真实复制后重试，能补齐剩下的会话
    monkeypatch.setattr(
        SessionSaveStore, "_copy_session", staticmethod(real_copy)
    )
    assert store.split_legacy_database(legacy) == ["two"]
    assert store.session_exists("two")
    assert (tmp_path / "saves" / ".legacy-split").exists()


def test_legacy_split_ignores_broken_legacy_database(tmp_path: Path):
    """旧库本身损坏时不迁移、不写标记，也不抛异常。"""
    broken = tmp_path / "madne.db"
    broken.write_bytes(b"garbage" * 32)
    store = SessionSaveStore.open(tmp_path / "saves", broken)

    assert store.split_legacy_database(broken) == []
    assert not (tmp_path / "saves" / ".legacy-split").exists()
    assert list((tmp_path / "saves").glob("*.db")) == []


def test_case_only_session_ids_do_not_collide(tmp_path: Path):
    """仅大小写不同的会话不能落到同一个文件（Windows 盘大小写不敏感）。"""
    legacy = _write_legacy_sessions(tmp_path / "madne.db", ("CaseA", "casea"))
    store = SessionSaveStore(tmp_path / "saves")
    migrated = store.split_legacy_database(legacy)

    assert sorted(migrated) == ["CaseA", "casea"]
    # 两个会话各自一份存档，内容都在
    assert len(list((tmp_path / "saves").glob("*.db"))) == 2
    assert store.session_exists("CaseA")
    assert store.session_exists("casea")
    assert store.load_latest_context("CaseA") is not None
    assert store.load_latest_context("casea") is not None
    assert store.path_for("CaseA").resolve() != store.path_for("casea").resolve()


def test_save_name_keeps_plain_ids_stable():
    """普通纯小写/中文会话的存档名保持不变，不影响既有存档。"""
    for session_id in ("demo", "pfs-multi", "desktop-20261106-224112", "中文会话"):
        assert SessionSaveStore.save_name(session_id) == f"{session_id}.db"


def test_shallow_sqlite_is_not_treated_as_migrated(tmp_path: Path):
    """只有 sessions 表、缺应用表的浅层库不能算“已迁移”，必须重迁。"""
    legacy = _write_legacy_sessions(tmp_path / "madne.db", ("alpha",))
    saves = tmp_path / "saves"
    saves.mkdir()
    shallow = saves / "alpha.db"
    connection = sqlite3.connect(shallow)
    connection.execute("CREATE TABLE sessions (session_id TEXT PRIMARY KEY)")
    connection.execute("INSERT INTO sessions VALUES ('alpha')")
    connection.commit()
    connection.close()

    assert SessionSaveStore._archive_looks_valid(shallow, "alpha") is False
    store = SessionSaveStore(saves)
    assert store.split_legacy_database(legacy) == ["alpha"]
    assert len(store.load_run_log("alpha")) == 1


def test_existing_uppercase_archive_is_renamed_not_lost(tmp_path: Path):
    """升级前按原样大写落盘的存档，升级后不能被判为“会话不存在”。"""
    saves = tmp_path / "saves"
    saves.mkdir()
    old = saves / "OldSession.db"
    database = SessionDatabase(old)
    database.ensure_session("OldSession")
    database.save_context(
        {
            "format_version": 1,
            "session_id": "OldSession",
            "cycle": 3,
            "completed_steps": [],
            "warnings": [],
            "data": {"keep": "yes"},
        }
    )

    store = SessionSaveStore(saves)
    assert store.session_exists("OldSession")
    context = store.load_latest_context("OldSession")
    assert context is not None and context["data"]["keep"] == "yes"
    assert not old.exists(), "旧名文件应已改名为新规则"
    assert store.path_for("OldSession").exists()


def test_escaped_names_use_reserved_prefix(tmp_path: Path):
    """改写名必须带保留前缀 `~`，与无需改写的安全名分属不同命名空间。"""
    # 未改写的名字不含 ~
    for session_id in ("demo", "pfs-multi", "中文会话", "user_01"):
        assert not SessionSaveStore.save_name(session_id).startswith("~")
    # 需要改写的（大小写折叠变化、Windows 保留名）一律带 ~
    for session_id in ("CaseA", "Demo", "CON", "a:b"):
        assert SessionSaveStore.save_name(session_id).startswith("~")


def test_hash_namespace_cannot_be_impersonated(tmp_path: Path):
    """另一会话的 ID 恰好等于某改写名的去前缀小写形式时，不能撞到同一文件。"""
    escaped = SessionSaveStore.save_name("CaseA")
    mimic = escaped.removeprefix("~").removesuffix(".db").lower()
    # 伪造的纯小写 ID 走原样命名，落在另一命名空间
    assert not SessionSaveStore.save_name(mimic).startswith("~")

    store = SessionSaveStore(tmp_path / "saves")
    assert store.path_for("CaseA").resolve() != store.path_for(mimic).resolve()

    legacy = _write_legacy_sessions(tmp_path / "madne.db", ("CaseA", mimic))
    migrated = store.split_legacy_database(legacy)

    assert sorted(migrated) == sorted(["CaseA", mimic])
    assert store.session_exists("CaseA"), "CaseA 不能被伪造 ID 覆盖"
    assert store.session_exists(mimic)
    assert len(store.load_run_log("CaseA")) == 1
    assert len(store.load_run_log(mimic)) == 1


def test_previous_era_uppercase_archive_upgrades(tmp_path: Path):
    """0ae03b4 时代落盘的改写名（无 ~ 前缀）也能升级为当前命名。"""
    saves = tmp_path / "saves"
    saves.mkdir()
    old_name = SessionSaveStore._prefixed_save_name("BigCase")
    database = SessionDatabase(saves / old_name)
    database.ensure_session("BigCase")
    database.save_context(
        {
            "format_version": 1,
            "session_id": "BigCase",
            "cycle": 2,
            "completed_steps": [],
            "warnings": [],
            "data": {"era": "0ae03b4"},
        }
    )

    store = SessionSaveStore(saves)
    assert store.session_exists("BigCase")
    context = store.load_latest_context("BigCase")
    assert context is not None and context["data"]["era"] == "0ae03b4"
    assert not (saves / old_name).exists()
    assert store.path_for("BigCase").name == SessionSaveStore.save_name("BigCase")



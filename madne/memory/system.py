"""M10 记忆系统：完整事件流 + 压缩记忆（SQLite 优先，文件模式兼容）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from pydantic import ValidationError

from ..agents.prompts import MEMORY_COMPRESSION_SYSTEM
from ..llm.base import LLMClient, extract_json
from ..models import CompressedMemory, MemoryEvent

if TYPE_CHECKING:
    from ..storage import SessionDatabase


class MemorySystem:
    """读路径走压缩记忆，完整事件仅用于回溯与新压缩。"""

    def __init__(
        self,
        session_dir: str | Path,
        llm: LLMClient,
        compress_every: int = 10,
        session_id: str = "",
        *,
        database: "SessionDatabase | None" = None,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.llm = llm
        self.compress_every = max(1, compress_every)
        self.session_id = session_id
        self.database = database
        self.memory_dir = self.session_dir / "memory"
        if database is None:
            self.memory_dir.mkdir(parents=True, exist_ok=True)

        self.full_path = self.memory_dir / "full.jsonl"
        self.compressed_path = self.memory_dir / "compressed.json"
        self.meta_path = self.memory_dir / "meta.json"
        self.last_error: str | None = None

    def record(self, event: MemoryEvent) -> None:
        if self.database is not None and self.session_id:
            self.database.append_memory_event(event.model_dump(mode="json"))
            return
        with self.full_path.open("a", encoding="utf-8") as handle:
            handle.write(event.model_dump_json() + "\n")

    def read_events(self, limit: int | None = None) -> list[MemoryEvent]:
        if self.database is not None and self.session_id:
            payloads = self.database.load_memory_events(
                self.session_id, limit=limit
            )
            events: list[MemoryEvent] = []
            for payload in payloads:
                try:
                    events.append(MemoryEvent.model_validate(payload))
                except ValidationError:
                    continue
            return events
        if not self.full_path.exists():
            return []
        events = []
        for line in self.full_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                events.append(MemoryEvent.model_validate_json(line))
            except ValidationError:
                continue
        if limit is not None:
            return events[-limit:]
        return events

    def event_count(self) -> int:
        if self.database is not None and self.session_id:
            return self.database.memory_event_count(self.session_id)
        return len(self.read_events())

    def load_compressed(self) -> CompressedMemory | None:
        if self.database is not None and self.session_id:
            payload = self.database.load_compressed_memory(self.session_id)
            if payload is None:
                return None
            try:
                return CompressedMemory.model_validate(payload)
            except ValidationError:
                return None
        if not self.compressed_path.exists():
            return None
        try:
            return CompressedMemory.model_validate_json(
                self.compressed_path.read_text(encoding="utf-8")
            )
        except (ValidationError, OSError, json.JSONDecodeError):
            return None

    def save_compressed(self, memory: CompressedMemory) -> None:
        if self.database is not None and self.session_id:
            self.database.save_compressed_memory(
                self.session_id, memory.model_dump(mode="json")
            )
            return
        self.compressed_path.write_text(
            memory.model_dump_json(indent=2),
            encoding="utf-8",
        )

    # 真实模型偶尔变更字段名或加一层包装，这里做常见别名归一化。
    _ALIASES = {
        "player_preferences": (
            "player_preferences",
            "preferences",
            "player_preference",
            "preference",
        ),
        "unresolved_hooks": (
            "unresolved_hooks",
            "unresolved_plot_threads",
            "unresolved_plot_hooks",
            "unresolved_hook",
            "open_threads",
            "plot_threads",
        ),
        "relationship_changes": (
            "relationship_changes",
            "character_relationship_changes",
            "relationships_change",
            "relationship_change",
            "relationships",
        ),
        "long_term_goals": (
            "long_term_goals",
            "player_long_term_goals",
            "long_term_goal",
            "goals",
        ),
    }

    @classmethod
    def _normalize_compressed(cls, payload: object) -> dict:
        """把模型返回的常见变体归一化为 CompressedMemory 的顶层字段。"""
        if not isinstance(payload, dict):
            return {}

        # 模型可能把结果套一层：{"type":"json_object","compressed_memory":{...}}
        for wrapper in ("compressed_memory", "memory", "data", "result"):
            nested = payload.get(wrapper)
            if isinstance(nested, dict):
                payload = nested
                break

        normalized: dict[str, object] = {}
        for canonical, aliases in cls._ALIASES.items():
            for alias in aliases:
                value = payload.get(alias)
                if isinstance(value, list):
                    normalized[canonical] = [
                        str(item).strip()
                        for item in value
                        if str(item).strip()
                    ]
                    break
        if payload.get("session_id"):
            normalized["session_id"] = str(payload["session_id"])
        return normalized

    @staticmethod
    def _is_empty(memory: CompressedMemory) -> bool:
        return not (
            memory.player_preferences
            or memory.unresolved_hooks
            or memory.relationship_changes
            or memory.long_term_goals
        )

    def _report(self, status: str, detail: str, cycle: int = 0) -> None:
        """压缩事件写入 run_log，便于在 SQLite 中核查。"""
        if self.database is None or not self.session_id:
            return
        from ..engine.run_log import RunLog  # 延迟导入，避免循环依赖

        try:
            RunLog(database=self.database, session_id=self.session_id).record(
                cycle=cycle,
                step_id="memory_compress",
                agent="memory_compress",
                status=status,
                attempt=1,
                tokens_used=0,
                duration_ms=0,
                error=detail if status != "success" else None,
                detail=detail,
            )
        except Exception:  # 记录失败不影响主流程
            pass

    def maybe_compress(
        self, force: bool = False, cycle: int | None = None
    ) -> CompressedMemory | None:
        """每 N 个事件（或 force）触发一次压缩，并合并历史压缩记忆。

        校验失败时自动纠错重试；全部尝试仍失败或结果四类全空时，
        不推进水位、不覆盖历史压缩记忆，并把原因写入 run_log 与 last_error。
        """
        self.last_error = None
        report_cycle = cycle if cycle is not None else 0
        count = self.event_count()
        if count == 0:
            return self.load_compressed()

        last_count = self._load_meta().get("last_compressed_event_count", 0)
        if not force and count - last_count < self.compress_every:
            return self.load_compressed()

        events = self.read_events(limit=max(self.compress_every, 20))
        event_text = "\n".join(
            event.model_dump_json() for event in events
        )
        schema_json = json.dumps(
            CompressedMemory.model_json_schema(), ensure_ascii=False
        )
        base_prompt = (
            "【近期事件流】\n"
            f"{event_text}\n\n"
            "请提炼 CompressedMemory；session_id 可留空。\n\n"
            "【输出 JSON Schema】\n"
            f"{schema_json}\n\n"
            "只输出一个 JSON 对象，顶层字段必须是 session_id、"
            "player_preferences、unresolved_hooks、relationship_changes、"
            "long_term_goals；不要改名、不要加包装层。"
        )

        prompt = base_prompt
        fresh: CompressedMemory | None = None
        last_exc: Exception | None = None
        for _ in range(3):
            try:
                raw = self.llm.complete(
                    prompt,
                    system=MEMORY_COMPRESSION_SYSTEM,
                    json_schema=CompressedMemory.model_json_schema(),
                )
                payload = json.loads(extract_json(raw))
                normalized = self._normalize_compressed(payload)
                fresh = CompressedMemory.model_validate(normalized)
                last_exc = None
                break
            except (ValueError, ValidationError, KeyError, TypeError) as exc:
                last_exc = exc
                prompt = (
                    base_prompt
                    + f"\n\n【解析失败】\n上一次输出未通过校验：{exc}\n"
                    "请按上面的字段名修正后重新输出完整 JSON。"
                )

        if fresh is None:
            self.last_error = f"记忆压缩失败: {last_exc}"
            self._report("failed", self.last_error, report_cycle)
            return self.load_compressed()

        if self._is_empty(fresh):
            self.last_error = "记忆压缩结果为空（四类列表均无内容），已拒绝推进水位"
            self._report("empty", self.last_error, report_cycle)
            return self.load_compressed()

        previous = self.load_compressed() or CompressedMemory(
            session_id=self.session_id
        )
        merged = self.merge(previous, fresh)
        self.save_compressed(merged)
        self._save_meta({"last_compressed_event_count": count})
        self._report(
            "success",
            f"记忆压缩成功：偏好 {len(fresh.player_preferences)} 条、"
            f"伏笔 {len(fresh.unresolved_hooks)} 条、"
            f"关系 {len(fresh.relationship_changes)} 条、"
            f"目标 {len(fresh.long_term_goals)} 条",
            report_cycle,
        )
        return merged

    def merge(
        self,
        previous: CompressedMemory,
        fresh: CompressedMemory,
    ) -> CompressedMemory:
        return CompressedMemory(
            session_id=self.session_id or fresh.session_id or previous.session_id,
            player_preferences=self._merge_lists(
                fresh.player_preferences, previous.player_preferences
            ),
            unresolved_hooks=self._merge_lists(
                fresh.unresolved_hooks, previous.unresolved_hooks
            ),
            relationship_changes=self._merge_lists(
                fresh.relationship_changes, previous.relationship_changes
            ),
            long_term_goals=self._merge_lists(
                fresh.long_term_goals, previous.long_term_goals
            ),
        )

    @staticmethod
    def _merge_lists(primary: Iterable[str], secondary: Iterable[str]) -> list[str]:
        """合并新旧列表：精确去重，并抑制「同一句话换种说法」的近似重复。"""
        merged: list[str] = []
        seen_exact: set[str] = set()
        seen_compressed: set[str] = set()
        for item in [*primary, *secondary]:
            if not item:
                continue
            key = item.strip()
            if key in seen_exact:
                continue
            compact = MemorySystem._compact(key)
            if compact in seen_compressed:
                continue
            seen_exact.add(key)
            seen_compressed.add(compact)
            merged.append(key)
        return merged

    @staticmethod
    def _compact(text: str) -> str:
        """去掉标点与空格，用于近似重复判断。"""
        return "".join(
            ch
            for ch in text
            if ch.isalnum() or "\u4e00" <= ch <= "\u9fff"
        )

    def _load_meta(self) -> dict:
        if self.database is not None and self.session_id:
            return self.database.get_memory_meta(self.session_id)
        if not self.meta_path.exists():
            return {}
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_meta(self, meta: dict) -> None:
        if self.database is not None and self.session_id:
            self.database.set_memory_meta(self.session_id, meta)
            return
        self.meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

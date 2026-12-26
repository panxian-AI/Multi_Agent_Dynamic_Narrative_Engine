"""按会话分档的存档库：一个会话一个独立 SQLite 存档文件。

设计取舍：
- 原先所有会话共用一个 ``runtime/madne.db``，按 ``session_id`` 做逻辑分区；
  某个会话写入异常数据只能整体丢弃，也无法单独备份 / 拷贝 / 删除。
- 现在每个会话落到 ``<root>/<session_id>.db``，互不影响；
  对外接口与 :class:`SessionDatabase` 保持一致，调用方仍按 session_id 取数据。
- 首次启用时可用 :meth:`split_legacy_database` 把旧的单库拆成多个存档（幂等）。
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any

from .database import SessionDatabase

_SAFE_NAME = re.compile(r"[^\w.-]+", re.UNICODE)
# 改写名专用前缀：`~` 不在 [\w.-] 内，_sanitize() 会把它换成 `_`，
# 所以未改写的安全名不可能以 `~` 开头，改写名与原始名两个命名空间不相交。
_ESCAPED_PREFIX = "~"
_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

# 需要按会话搬迁的表（schema_meta 属数据库自身元数据，不搬）
_SESSION_TABLES = (
    "sessions",
    "contexts",
    "plans",
    "run_log",
    "memory_events",
    "compressed_memory",
    "memory_meta",
    "npcs",
    "choice_cache",
    "outputs",
)


class SessionSaveStore:
    """把 :class:`SessionDatabase` 按 session_id 分派到独立存档文件。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._opened: dict[str, SessionDatabase] = {}

    @classmethod
    def open(
        cls,
        root: str | Path,
        legacy_path: str | Path | None = None,
    ) -> "SessionSaveStore":
        """打开存档目录；给出旧单库路径时顺带做一次性拆分迁移。"""
        store = cls(root)
        if legacy_path is not None:
            store.split_legacy_database(legacy_path)
        return store

    # ------------------------------------------------------------------ 路径
    @staticmethod
    def _sanitize(session_id: str) -> str:
        return _SAFE_NAME.sub("_", session_id).strip("._-") or "session"

    @staticmethod
    def _hash_suffix(session_id: str) -> str:
        return hashlib.sha1(session_id.encode("utf-8")).hexdigest()[:8]

    @classmethod
    def legacy_save_name(cls, session_id: str) -> str:
        """8b76a25 之前的命名规则（不折叠大小写），仅用于识别既有存档。"""
        cleaned = cls._sanitize(session_id)
        stem = cleaned.split(".", 1)[0].upper()
        unsafe = (
            cleaned != session_id
            or stem in _RESERVED_NAMES
            or len(cleaned) > 120
        )
        if unsafe:
            cleaned = f"{cleaned[:110]}-{cls._hash_suffix(session_id)}"
        return f"{cleaned}.db"

    @classmethod
    def _prefixed_save_name(cls, session_id: str) -> str:
        """0ae03b4 的命名规则（折叠大小写、无保留前缀），仅用于识别既有存档。"""
        cleaned = cls._sanitize(session_id)
        stem = cleaned.split(".", 1)[0].upper()
        unsafe = (
            cleaned != session_id
            or stem in _RESERVED_NAMES
            or len(cleaned) > 120
            or cleaned != cleaned.casefold()
        )
        if unsafe:
            cleaned = f"{cleaned[:110]}-{cls._hash_suffix(session_id)}"
        return f"{cleaned}.db"

    @classmethod
    def legacy_names(cls, session_id: str) -> list[str]:
        """历史命名规则算出的文件名（按新到旧），用于升级兼容识别。"""
        names = [cls._prefixed_save_name(session_id), cls.legacy_save_name(session_id)]
        out: list[str] = []
        for name in names:
            if name not in out:
                out.append(name)
        return out

    @classmethod
    def save_name(cls, session_id: str) -> str:
        """会话 ID -> 安全文件名（保留中文等 Unicode 字母）。

        含路径分隔符、Windows 保留名、首尾空白/点、或**含有会被文件系统
        忽略大小写后与其它 ID 相撞的字符**时改写并追加短哈希，同时加上
        保留前缀 ``~``。

        两点必须一起做：

        1. **大小写**：NTFS / APFS 默认大小写不敏感，``CaseA.db`` 与
           ``casea.db`` 是同一个文件。若不处理，两个仅大小写不同的会话会
           互相覆盖，而迁移仍报告两者都成功。
        2. **命名空间隔离**：改写后的名字（如 ``CaseA-d4144f65``）本身
           可能正好是一个纯小写会话 ID 的合法安全名（``casea-d4144f65``），
           在大小写不敏感的盘上又会撞回同一个文件。因此改写名统一加前缀
           ``~``——``_sanitize()`` 会剥掉首部的 ``._-``、并把 ``~`` 这类
           非 ``\\w`` 字符替换成 ``_``，所以**未改写的安全名不可能以 ``~``
           开头**，两个命名空间永不相交。

        纯小写、纯中文的 ID（绝大多数实际会话）命名保持不变，
        不影响已存在的存档。
        """
        cleaned = cls._sanitize(session_id)
        stem = cleaned.split(".", 1)[0].upper()
        unsafe = (
            cleaned != session_id
            or stem in _RESERVED_NAMES
            or len(cleaned) > 120
            # 大小写折叠后与原串不同 = 该名称在大小写不敏感的盘上有撞名风险
            or cleaned != cleaned.casefold()
        )
        if unsafe:
            return f"{_ESCAPED_PREFIX}{cleaned[:110]}-{cls._hash_suffix(session_id)}.db"
        return f"{cleaned}.db"

    def path_for(self, session_id: str) -> Path:
        """会话 ID -> 存档文件路径。

        若新命名规则算出的文件不存在，但某个历史规则命名的文件存在、且
        确实是该会话的合法存档，就把旧文件改名成新名字（一次性、幂等）。
        这样含大写字母的既有会话在升级后不会“消失”。
        仅当旧文件内确实含该 session_id 时才改名——避免在撞名的情况下
        把别人的存档抢过来。
        """
        path = self.root / self.save_name(session_id)
        if path.exists():
            return path
        for name in self.legacy_names(session_id):
            legacy = self.root / name
            if name == path.name or not legacy.exists():
                continue
            if not self._archive_looks_valid(legacy, session_id):
                continue
            try:
                legacy.rename(path)
            except OSError:
                return path
            return path
        return path

    def archive_for(self, session_id: str) -> SessionDatabase:
        """取得（必要时创建）某个会话的存档库。"""
        database = self._opened.get(session_id)
        if database is None:
            database = SessionDatabase(self.path_for(session_id))
            self._opened[session_id] = database
        return database

    # ------------------------------------------------------------------ 会话
    def ensure_session(self, session_id: str, plan_mode: str = "") -> None:
        self.archive_for(session_id).ensure_session(session_id, plan_mode)

    def session_exists(self, session_id: str) -> bool:
        if not self.path_for(session_id).exists():
            return False
        return self.archive_for(session_id).session_exists(session_id)

    def session_cycle(self, session_id: str) -> int:
        if not self.session_exists(session_id):
            return 0
        return self.archive_for(session_id).session_cycle(session_id)

    def touch_session(
        self,
        session_id: str,
        cycle: int,
        plan_mode: str | None = None,
    ) -> None:
        self.archive_for(session_id).touch_session(session_id, cycle, plan_mode)

    def list_sessions(self) -> list[dict[str, Any]]:
        """汇总所有存档里的会话元数据，按最近更新排序。"""
        sessions: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.db")):
            if path.name.endswith("-wal") or path.name.endswith("-shm"):
                continue
            database = self._archive_of_file(path)
            if database is None:
                continue
            try:
                sessions.extend(database.list_sessions())
            except sqlite3.DatabaseError:
                continue
        sessions.sort(
            key=lambda item: str(item.get("updated_at", "")), reverse=True
        )
        return sessions

    def delete_session(self, session_id: str) -> bool:
        """删除某个会话的存档（连同 WAL 附属文件）。"""
        path = self.path_for(session_id)
        self._opened.pop(session_id, None)
        removed = False
        for candidate in (
            path,
            path.with_name(path.name + "-wal"),
            path.with_name(path.name + "-shm"),
        ):
            if candidate.exists():
                candidate.unlink()
                removed = True
        return removed

    def _archive_of_file(self, path: Path) -> SessionDatabase | None:
        """按文件反查存档实例（遍历用，损坏的存档跳过不影响其它会话）。"""
        for database in self._opened.values():
            if database.path == path:
                return database
        try:
            return SessionDatabase(path)
        except (OSError, sqlite3.DatabaseError):
            return None

    # ------------------------------------------------------------------ 上下文
    def save_context(
        self, snapshot: dict[str, Any], *, plan_mode: str = ""
    ) -> None:
        session_id = str(snapshot.get("session_id", ""))
        if not session_id:
            raise ValueError("ContextStore 快照缺少 session_id")
        self.archive_for(session_id).save_context(snapshot, plan_mode=plan_mode)

    def load_latest_context(self, session_id: str) -> dict[str, Any] | None:
        if not self.session_exists(session_id):
            return None
        return self.archive_for(session_id).load_latest_context(session_id)

    def load_context(self, session_id: str, cycle: int) -> dict[str, Any] | None:
        if not self.session_exists(session_id):
            return None
        return self.archive_for(session_id).load_context(session_id, cycle)

    def context_cycles(self, session_id: str) -> list[int]:
        if not self.session_exists(session_id):
            return []
        return self.archive_for(session_id).context_cycles(session_id)

    # ------------------------------------------------------------------ 计划
    def save_plan(
        self, session_id: str, cycle: int, payload: dict[str, Any]
    ) -> None:
        self.archive_for(session_id).save_plan(session_id, cycle, payload)

    def load_plan(self, session_id: str, cycle: int) -> dict[str, Any] | None:
        if not self.session_exists(session_id):
            return None
        return self.archive_for(session_id).load_plan(session_id, cycle)

    def load_latest_plan(self, session_id: str) -> dict[str, Any] | None:
        if not self.session_exists(session_id):
            return None
        return self.archive_for(session_id).load_latest_plan(session_id)

    # ------------------------------------------------------------------ 运行日志
    def save_run_log(self, session_id: str, entry: dict[str, Any]) -> None:
        self.archive_for(session_id).save_run_log(session_id, entry)

    def load_run_log(
        self,
        session_id: str,
        cycle: int | None = None,
    ) -> list[dict[str, Any]]:
        if not self.session_exists(session_id):
            return []
        return self.archive_for(session_id).load_run_log(session_id, cycle)

    # ------------------------------------------------------------------ 记忆
    def append_memory_event(self, payload: dict[str, Any]) -> None:
        session_id = str(payload.get("session_id", ""))
        if not session_id:
            raise ValueError("MemoryEvent 缺少 session_id")
        self.archive_for(session_id).append_memory_event(payload)

    def load_memory_events(
        self,
        session_id: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        if not self.session_exists(session_id):
            return []
        return self.archive_for(session_id).load_memory_events(session_id, limit)

    def memory_event_count(self, session_id: str) -> int:
        if not self.session_exists(session_id):
            return 0
        return self.archive_for(session_id).memory_event_count(session_id)

    def save_compressed_memory(
        self,
        session_id: str,
        payload: dict[str, Any],
    ) -> None:
        self.archive_for(session_id).save_compressed_memory(session_id, payload)

    def load_compressed_memory(self, session_id: str) -> dict[str, Any] | None:
        if not self.session_exists(session_id):
            return None
        return self.archive_for(session_id).load_compressed_memory(session_id)

    def get_memory_meta(self, session_id: str) -> dict[str, Any]:
        if not self.session_exists(session_id):
            return {}
        return self.archive_for(session_id).get_memory_meta(session_id)

    def set_memory_meta(self, session_id: str, meta: dict[str, Any]) -> None:
        self.archive_for(session_id).set_memory_meta(session_id, meta)

    # ------------------------------------------------------------------ NPC
    def save_npcs(self, session_id: str, profiles: list[dict[str, Any]]) -> None:
        self.archive_for(session_id).save_npcs(session_id, profiles)

    def load_npcs(self, session_id: str) -> list[dict[str, Any]]:
        if not self.session_exists(session_id):
            return []
        return self.archive_for(session_id).load_npcs(session_id)

    # ------------------------------------------------------------------ 选项缓存
    def save_choice_cache(
        self, session_id: str, payload: dict[str, Any]
    ) -> None:
        self.archive_for(session_id).save_choice_cache(session_id, payload)

    def load_choice_cache(self, session_id: str) -> dict[str, Any] | None:
        if not self.session_exists(session_id):
            return None
        return self.archive_for(session_id).load_choice_cache(session_id)

    def clear_choice_cache(self, session_id: str) -> None:
        if not self.session_exists(session_id):
            return
        self.archive_for(session_id).clear_choice_cache(session_id)

    # ------------------------------------------------------------------ 输出
    def save_output(
        self, session_id: str, cycle: int, payload: dict[str, Any]
    ) -> None:
        self.archive_for(session_id).save_output(session_id, cycle, payload)

    def load_output(self, session_id: str, cycle: int) -> dict[str, Any] | None:
        if not self.session_exists(session_id):
            return None
        return self.archive_for(session_id).load_output(session_id, cycle)

    # ------------------------------------------------------------------ 旧数据
    def import_legacy_session(
        self, session_id: str, session_dir: str | Path
    ) -> bool:
        """把旧版 ``sessions/<id>/*.json`` 导入该会话的独立存档。"""
        return self.archive_for(session_id).import_legacy_session(
            session_id, session_dir
        )

    def split_legacy_database(self, legacy_path: str | Path) -> list[str]:
        """把旧的单文件数据库按会话拆成独立存档。

        幂等语义：只有在**所有**会话都确认已迁移（或无会话可迁）时才写
        ``.legacy-split`` 标记；只要有一个会话复制失败，就不写标记，
        下次启动继续补迁——避免把失败当成成功、永久丢掉某个会话。
        已存在且可读的存档视为已迁移，不会重复写入或覆盖用户数据。
        """
        source = Path(legacy_path)
        if not source.exists():
            return []
        if (self.root / ".legacy-split").exists():
            return []
        if source.parent.resolve() == self.root.resolve() and any(
            path.resolve() == source.resolve() for path in self.root.glob("*.db")
        ):
            return []

        try:
            connection = sqlite3.connect(source)
            connection.row_factory = sqlite3.Row
            session_ids = [
                str(row["session_id"])
                for row in connection.execute(
                    "SELECT session_id FROM sessions ORDER BY created_at"
                ).fetchall()
            ]
            connection.close()
        except sqlite3.DatabaseError:
            return []

        migrated: list[str] = []
        failed: list[str] = []
        for session_id in session_ids:
            target = self.path_for(session_id)
            if self._archive_looks_valid(target, session_id):
                continue
            if target.exists() and not target.is_file():
                # 被目录等非文件占位（或损坏文件）：先挪开，再重新复制，
                # 否则会被误判为“已有存档”而丢掉该会话。
                backup = target.with_name(target.name + ".broken")
                try:
                    if target.is_dir():
                        target.rename(backup)
                    else:
                        target.unlink()
                except OSError:
                    failed.append(session_id)
                    continue
            if self._copy_session(source, session_id, target):
                migrated.append(session_id)
            else:
                failed.append(session_id)

        # 有失败会话时不写标记，下次启动继续补迁。
        if not failed:
            (self.root / ".legacy-split").write_text(
                f"split from {source.name}: {len(migrated)} sessions\n",
                encoding="utf-8",
            )
        return migrated

    @staticmethod
    def _archive_looks_valid(target: Path, session_id: str) -> bool:
        """目标存档是否已经是一份**完整可读**的该会话存档。

        判据（全部满足才算已迁移，否则重迁，宁可重写也不误跳过）：
        1. 是普通文件（目录/占位不算）
        2. 可被 SQLite 打开，``integrity_check`` 为 ok
        3. 有该 ``session_id`` 的 sessions 记录
        4. 十张应用表齐全且存在该会话数据（防止"只有 sessions 表"的
           浅层 SQLite 被当成合法存档而跳过迁移、永久不补）
        """
        if not target.exists() or not target.is_file():
            return False
        try:
            connection = sqlite3.connect(target)
            try:
                integrity = connection.execute(
                    "PRAGMA integrity_check"
                ).fetchone()
                if not (integrity and integrity[0] == "ok"):
                    return False
                row = connection.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ? LIMIT 1",
                    (session_id,),
                ).fetchone()
                if row is None:
                    return False
                # 应用表必须齐全：缺表说明是残次存档，不能算已迁移。
                present = {
                    str(item[0])
                    for item in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                missing = set(_SESSION_TABLES) - present
                if missing:
                    return False
                # contexts 是该会话的核心数据；缺它说明会话内容根本没落进来。
                context = connection.execute(
                    "SELECT 1 FROM contexts WHERE session_id = ? LIMIT 1",
                    (session_id,),
                ).fetchone()
                return context is not None
            finally:
                connection.close()
        except sqlite3.DatabaseError:
            return False

    @staticmethod
    def _copy_session(source: Path, session_id: str, target: Path) -> bool:
        """把单库中某个会话的所有行复制到独立存档。"""
        try:
            if target.exists() and not target.is_dir():
                target.unlink()  # 空/损坏的旧文件必须先清掉，否则 ATTACH 后表已存在
            SessionDatabase(target)  # 先建好表结构
        except (OSError, sqlite3.DatabaseError):
            return False
        connection = sqlite3.connect(target)
        try:
            connection.execute(
                "ATTACH DATABASE ? AS legacy", (str(source),)
            )
            for table in _SESSION_TABLES:
                connection.execute(
                    f"INSERT OR IGNORE INTO main.{table} "
                    f"SELECT * FROM legacy.{table} WHERE session_id = ?",
                    (session_id,),
                )
            connection.commit()
            return True
        except sqlite3.DatabaseError:
            connection.rollback()
            return False
        finally:
            connection.close()


__all__ = ["SessionSaveStore"]

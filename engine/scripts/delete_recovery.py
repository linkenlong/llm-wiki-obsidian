"""Write-ahead undo records for a single cascade deletion per runtime directory."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from vault_ops import (
    ConflictError, is_content_wiki_page, manifest_path, resolve_runtime_dir,
    sha256_file, write_text_atomic,
)


def digest(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() else None


@contextmanager
def deletion_lock(vault: Path):
    # SQLite releases this process lock even after a hard exit.
    runtime = resolve_runtime_dir(vault)
    with closing(sqlite3.connect(runtime / "delete-lock.db", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise ConflictError("无法获取删除锁，请确认其他删除或恢复任务已结束") from exc
        yield runtime / "delete-pending"


class DeleteJournal:
    def __init__(self, vault: Path, folder: Path):
        self.vault = vault.resolve()
        self.folder = folder
        self.entries = []
        self.transaction = uuid4().hex
        self.source = ""
        self.search_started = False

    def _target(self, key: str) -> Path:
        if key == "@manifest":
            path = manifest_path(self.vault)
        else:
            prefixes = ("raw/sources/", "raw/extracted/", "wiki/media/")
            path = self.vault / key
            if key != "wiki/index.md" and not key.startswith(prefixes) and not is_content_wiki_page(path, self.vault):
                raise ConflictError(f"非法恢复目标：{key}")
            if path.relative_to(self.vault).as_posix() != key or ".." in path.parts:
                raise ConflictError(f"非法恢复路径：{key}")
        if path.resolve() != path.absolute():
            raise ConflictError(f"拒绝重定向的删除或恢复路径：{key}")
        return path

    def _save(self):
        data = dict(vault=str(self.vault), transaction=self.transaction, source=self.source, entries=self.entries,
                    search_started=self.search_started)
        write_text_atomic(self.folder / "journal.json", json.dumps(data))

    def begin(self, source: str):
        if self.folder.exists():
            raise ConflictError("存在未完成的删除，请先执行 delete --recover")
        self.source = source
        pending = self.folder
        self.folder = Path(tempfile.mkdtemp(prefix="delete-start-", dir=pending.parent))
        try:
            self._save()
            self.folder.rename(pending)
        except BaseException:
            shutil.rmtree(self.folder, ignore_errors=True)
            raise
        self.folder = pending
        # Vault-wide marker prevents a second runtime directory bypassing recovery.
        marker_path = self.vault / ".delete-pending"
        try:
            marker = marker_path.open("x", encoding="ascii")
        except OSError as exc:
            shutil.rmtree(pending)
            raise ConflictError("无法保留知识库删除标记，请检查运行目录及未完成的删除") from exc
        try:
            with marker:
                marker.write(self.transaction)
                marker.flush()
                os.fsync(marker.fileno())
        except OSError:
            marker_path.unlink(missing_ok=True)
            shutil.rmtree(pending)
            raise

    def prepare(self, key: str, before: str | None, after: str | None):
        """Publish the durable record before the corresponding mutation."""
        path = self._target(key)
        if before is not None:
            backup = self.folder / f"{len(self.entries)}.bak"
            with path.open("rb") as src, backup.open("xb") as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                os.fsync(dst.fileno())
            if digest(backup) != before:
                raise ConflictError(f"预览后内容已变更：{key}")
        if digest(path) != before:
            raise ConflictError(f"操作前内容已变更：{key}")
        self.entries.append((key, before, after))
        self._save()
        if digest(path) != before:
            raise ConflictError(f"保存快照期间内容已变更：{key}")

    def mark_search(self):
        self.search_started = True
        self._save()

    def finish(self):
        # A crash during cleanup must never turn a committed delete into an undo.
        done = self.folder.with_name("delete-finished")
        self.folder.rename(done)
        self.cleanup_finished()

    def cleanup_finished(self):
        done = self.folder.with_name("delete-finished")
        if not any(done.iterdir()):
            done.rmdir()
            return {"recovered": False, "cleanup_only": True}
        data = json.loads((done / "journal.json").read_text(encoding="utf-8"))
        if Path(data["vault"]) != self.vault or done.resolve() != done.absolute():
            raise ConflictError("请检查已完成删除的运行目录")
        marker = self.vault / ".delete-pending"
        if marker.is_file() and marker.read_text(encoding="ascii") == data["transaction"]:
            marker.unlink()
        # Remove only transaction files, never arbitrary contents of the runtime.
        for backup in done.glob("*.bak"):
            if backup.stem.isdecimal():
                backup.unlink()
        for staging in done.glob(".tmp_*.md"):
            staging.unlink()
        if any(p.name != "journal.json" for p in done.iterdir()):
            raise ConflictError(f"请核对快照目录中的其他文件：{done}")
        (done / "journal.json").unlink()
        done.rmdir()
        return {"recovered": False, "cleanup_only": True, "target_source": data["source"]}

    def _restore(self, index, key, before, after):
        path = self._target(key)
        current = digest(path)
        if current == before:
            return
        if current != after:
            raise ConflictError(f"恢复时检测到其他修改，保留现场：{key}")
        if before is None:
            path.unlink()
            return
        backup = self.folder / f"{index}.bak"
        if digest(backup) != before:
            raise ConflictError(f"恢复快照损坏：{key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            shutil.copyfile(backup, staged)
            if digest(path) != after:
                raise ConflictError(f"恢复期间内容已变更：{key}")
            if after is None and os.name == "nt":
                staged.rename(path)  # Windows rejects existing destinations.
            elif after is None:
                # Publish without overwriting a file recreated by another editor.
                os.link(staged, path)
            else:
                os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)

    def rollback(self):
        record = self.folder / "journal.json"
        if not record.is_file():
            raise ConflictError(f"未找到恢复记录：{record}")
        data = json.loads(record.read_text(encoding="utf-8"))
        if Path(data["vault"]) != self.vault:
            raise ConflictError("恢复记录属于其他知识库")
        failures = []
        for i, entry in reversed(list(enumerate(data["entries"]))):
            try:
                self._restore(i, *entry)
            except (ConflictError, OSError) as exc:
                failures.append(str(exc))
        if failures:
            raise ConflictError(f"请核对 {self.folder} 后重试恢复：" + "、".join(failures))
        return data

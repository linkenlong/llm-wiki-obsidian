"""Exercise deletion and recovery only against synthetic vaults."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import cascade_delete as deletion
from page_gateway import HEADING_ANCHOR, HTML_START
from vault_ops import ConflictError, manifest_path, parse_frontmatter

SOURCE = "raw/sources/a.md"
SUMMARY = "wiki/sources/a.md"
NOTES = f"{HTML_START}\r\n{HEADING_ANCHOR}\r\n我的批注 ![[keep.webp]]\r\n"


@pytest.fixture
def vault(tmp_path):
    for folder in ("raw/sources", "raw/extracted", "wiki/sources", "wiki/concepts", "wiki/media"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "wiki/SCHEMA.md").write_bytes(b"schema")
    (tmp_path / SOURCE).write_bytes(b"source")
    (tmp_path / SUMMARY).write_bytes(b"---\ntype: source\nsources: [raw/sources/a.md]\n---\n\nsummary\n")
    return tmp_path


def test_protected_summary(vault):
    page = vault / SUMMARY
    page.write_bytes(page.read_bytes() + NOTES.encode())
    plan = deletion.plan_cascade_delete(vault, SOURCE)
    assert not plan["pages_to_delete"]
    assert plan["protected_pages"] == [SUMMARY]
    deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    meta, _ = parse_frontmatter(page.read_text(encoding="utf-8"))
    assert meta["status"] == "review" and meta["sources"] == []
    assert page.read_bytes().endswith(NOTES.encode())
    assert not (vault / SOURCE).exists()


def snapshot(vault):
    return {p.relative_to(vault).as_posix(): p.read_bytes()
            for p in vault.rglob("*") if p.is_file() and ".wiki-runtime" not in p.parts}


def populate(vault):
    for name in ("one", "two"):
        (vault / f"wiki/concepts/{name}.md").write_bytes(
            b"---\ntype: concept\nsources: [raw/sources/a.md, raw/sources/b.md]\n---\n\n[[a]]\n"
        )
    (vault / "raw/extracted/a.md").write_bytes(b"---\nsource_file: raw/sources/a.md\n---\n\ntext")
    (vault / "wiki/index.md").write_bytes(b"previous index")
    (vault / "wiki/media/demo.webp").write_bytes(b"media")
    (vault / SUMMARY).write_bytes((vault / SUMMARY).read_bytes() + b"![[demo.webp]]\n")


def test_failure_on_second_update(vault, monkeypatch):
    populate(vault)
    before = snapshot(vault)
    write = deletion.PageGateway.write_page
    calls = []

    def fail_second(self, path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise ConflictError("second update")
        return write(self, path, *args, **kwargs)

    monkeypatch.setattr(deletion.PageGateway, "write_page", fail_second)
    with pytest.raises(ConflictError, match="second update"):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert len(calls) == 2
    assert snapshot(vault) == before


def test_preview_token_rejects_changed_page_and_repeat(vault):
    populate(vault)
    before = snapshot(vault)
    plan = deletion.plan_cascade_delete(vault, SOURCE)
    assert before == snapshot(vault)
    page = vault / SUMMARY
    page.write_bytes(page.read_bytes() + NOTES.encode())
    changed = snapshot(vault)
    with pytest.raises(ConflictError):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False, expected_plan=plan["plan_hash"])
    assert snapshot(vault) == changed
    deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    after = snapshot(vault)
    with pytest.raises(ValueError):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert snapshot(vault) == after


def cli(vault, *args):
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "wiki_cli.py"), "--vault", str(vault), "delete", *args, "--json"],
        capture_output=True, encoding="utf-8",
    )
    assert result.stdout, result.stderr
    return result.returncode, json.loads(result.stdout)


def test_interrupted_delete_blocks_apply_until_recovered(vault, monkeypatch):
    populate(vault)
    before = snapshot(vault)
    code, plan = cli(vault, SOURCE)
    assert code == 0 and snapshot(vault) == before

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(deletion, "save_manifest", interrupt)
    with pytest.raises(KeyboardInterrupt):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert not (vault / SOURCE).exists()
    assert cli(vault, SOURCE, "--apply", "--no-vector")[0] == 3
    assert cli(vault, "--recover") == (0, {"recovered": True, "target_source": SOURCE})
    assert snapshot(vault) == before
    assert cli(vault, SOURCE, "--apply", "--expected-plan", plan["plan_hash"], "--no-vector")[0] == 0


@pytest.mark.parametrize("failure", ["unlink", "manifest", "index", "search"])
def test_failure_restores_affected_files(vault, failure, monkeypatch):
    populate(vault)
    manifest = manifest_path(vault)
    original = b'{"sources":{"raw/sources/a.md":{}},"ingest_count":5}'
    manifest.write_bytes(original)
    before = snapshot(vault)
    if failure == "unlink":
        unlink = Path.unlink

        def fail_source(path, *args, **kwargs):
            if path == vault / SOURCE:
                raise PermissionError("injected")
            return unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_source)
    else:
        name = {"manifest": "save_manifest", "index": "rebuild_index", "search": "update_search_index"}[failure]
        operation = getattr(deletion, name)

        def fail_after_write(*args, **kwargs):
            operation(*args, **kwargs)
            monkeypatch.setattr(deletion, name, operation)
            raise OSError("injected")

        monkeypatch.setattr(deletion, name, fail_after_write)
    with pytest.raises(OSError, match="injected"):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert snapshot(vault) == before
    assert manifest.read_bytes() == original
    assert not (manifest.parent / "delete-pending").exists()


def test_recovery_preserves_later_human_edit(vault, monkeypatch):
    populate(vault)
    changed = vault / "wiki/concepts/one.md"

    def edit_then_fail(*args, **kwargs):
        changed.write_bytes(changed.read_bytes() + NOTES.encode())
        raise OSError("disk full")

    monkeypatch.setattr(deletion, "save_manifest", edit_then_fail)
    with pytest.raises(ConflictError):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    with pytest.raises(ConflictError):
        deletion.recover_cascade_delete(vault)
    assert changed.read_bytes().endswith(NOTES.encode())
    assert (vault / SOURCE).is_file() and (vault / SUMMARY).is_file()


def test_malformed_manifest_stops_before_mutation(vault):
    populate(vault)
    manifest = manifest_path(vault)
    manifest.write_bytes(b"{bad")
    before = snapshot(vault)
    with pytest.raises(ConflictError):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert snapshot(vault) == before
    assert manifest.read_bytes() == b"{bad"


def test_preview_does_not_create_runtime_or_remove_shared_media(vault):
    media = vault / "wiki/media/keep.webp"
    media.write_bytes(b"image")
    page = vault / SUMMARY
    page.write_bytes(page.read_bytes() + NOTES.encode())
    before = set(vault.rglob("*"))
    deletion.plan_cascade_delete(vault, SOURCE)
    assert set(vault.rglob("*")) == before
    manifest = manifest_path(vault)
    manifest.write_text(json.dumps({"media": {"wiki/media/keep.webp": {"sources": [SOURCE]}}}))
    result = deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert "wiki/media/keep.webp" in result["media_retained_shared"]
    assert media.read_bytes() == b"image"


def test_recovery_can_retry_search_repair(vault, monkeypatch):
    populate(vault)
    before = snapshot(vault)
    with monkeypatch.context() as patch:
        def offline(*args, **kwargs):
            raise OSError("offline")

        patch.setattr(deletion, "update_search_index", offline)
        with pytest.raises(ConflictError, match="--recover"):
            deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    pending = snapshot(vault)
    assert pending.pop(".delete-pending")
    assert pending == before
    assert deletion.recover_cascade_delete(vault)["recovered"]
    assert snapshot(vault) == before


def test_other_runtime_cannot_bypass_interruption(vault, monkeypatch):
    other = vault / "raw/sources/b.md"
    other.write_bytes(b"other")

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(deletion, "save_manifest", interrupt)
    with pytest.raises(KeyboardInterrupt):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    monkeypatch.setenv("WIKI_RUNTIME_DIR", str(vault / "alternate"))
    with pytest.raises(ConflictError):
        deletion.apply_cascade_delete(vault, "raw/sources/b.md", use_vector=False)
    assert other.read_bytes() == b"other"


def test_new_media_reference_aborts_delete(vault, monkeypatch):
    populate(vault)
    page = vault / "wiki/new.md"
    write = deletion.PageGateway.write_page

    def add_reference(*args, **kwargs):
        result = write(*args, **kwargs)
        page.write_bytes(b"![[demo.webp]]")
        return result

    monkeypatch.setattr(deletion.PageGateway, "write_page", add_reference)
    with pytest.raises(ConflictError):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert (vault / "wiki/media/demo.webp").is_file()
    assert page.read_bytes() == b"![[demo.webp]]"


def test_custom_page_and_malformed_sources(vault):
    page = vault / "wiki/custom.md"
    page.write_bytes(b"---\nsources: [raw/sources/a.md, raw/sources/b.md]\n---\nbody")
    summary = vault / SUMMARY
    summary.write_bytes(b"---\ntype: source\nsources: raw/sources/b.md\n---\nbody")
    assert not deletion.plan_cascade_delete(vault, SOURCE)["pages_to_delete"]
    deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert summary.is_file()
    assert SOURCE.encode() not in page.read_bytes()


def test_failed_commit_rolls_back(vault, monkeypatch):
    before = snapshot(vault)
    rename = Path.rename

    def fail_once(path, target):
        if path.name == "delete-pending":
            monkeypatch.setattr(Path, "rename", rename)
            raise PermissionError("commit")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_once)
    with pytest.raises(PermissionError, match="commit"):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert snapshot(vault) == before


def test_process_exit_and_cli_recovery(vault):
    populate(vault)
    before = snapshot(vault)
    script = """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import cascade_delete
def stop(*args, **kwargs):
    os._exit(41)
cascade_delete.save_manifest = stop
cascade_delete.apply_cascade_delete(Path(sys.argv[2]), sys.argv[3], use_vector=False)
"""
    child = subprocess.run([sys.executable, "-c", script, str(SCRIPTS), str(vault), SOURCE])
    assert child.returncode == 41 and not (vault / SOURCE).exists()
    assert cli(vault, "--recover")[0] == 0
    assert snapshot(vault) == before


def test_interrupted_cleanup_does_not_undo_committed_delete(vault, monkeypatch):
    with monkeypatch.context() as patch:
        def interrupt(self):
            raise KeyboardInterrupt

        patch.setattr(deletion.DeleteJournal, "cleanup_finished", interrupt)
        with pytest.raises(KeyboardInterrupt):
            deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert deletion.recover_cascade_delete(vault)["cleanup_only"]
    assert not (vault / SOURCE).exists()
    assert not (vault / ".delete-pending").exists()


def test_old_cleanup_cannot_unlock_new_runtime(vault, monkeypatch):
    other = vault / "raw/sources/b.md"
    other.write_bytes(b"other")
    with monkeypatch.context() as patch:
        unlink = Path.unlink

        def halt_cleanup(path, *args, **kwargs):
            if path.suffix == ".bak":
                raise KeyboardInterrupt
            return unlink(path, *args, **kwargs)

        patch.setattr(Path, "unlink", halt_cleanup)
        with pytest.raises(KeyboardInterrupt):
            deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    with monkeypatch.context() as patch:
        patch.setenv("WIKI_RUNTIME_DIR", str(vault / "alternate"))

        def halt_delete(*args, **kwargs):
            raise KeyboardInterrupt

        patch.setattr(deletion, "save_manifest", halt_delete)
        with pytest.raises(KeyboardInterrupt):
            deletion.apply_cascade_delete(vault, "raw/sources/b.md", use_vector=False)
    marker = vault / ".delete-pending"
    active = marker.read_bytes()
    assert deletion.recover_cascade_delete(vault)["cleanup_only"]
    assert marker.read_bytes() == active

"""Production tests for fenced human-AI co-editing gateway (`scripts/page_gateway.py`) and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from cascade_delete import apply_cascade_delete
from page_gateway import (
    HEADING_ANCHOR,
    HTML_START,
    AbnormalShrinkError,
    FenceSyntaxError,
    FenceViolationError,
    PageGateway,
    parse_fenced_page,
)
from vault_ops import ConflictError, rebuild_index, sha256_text


def _make_doc(ai_body: str, human_body: str = "", *, eol: str = "\n", with_fence: bool = True) -> str:
    meta = {
        "title": "测试网关页",
        "type": "concept",
        "status": "mature",
        "created": "2026-12-13",
        "updated": "2026-12-13",
        "tags": ["领域/测试"],
        "sources": ["raw/sources/s.md"],
        "aliases": [],
        "summary": "网关测试摘要",
    }
    fm = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, default_flow_style=False).strip()
    fm_block = eol.join(["---", *fm.splitlines(), "---"]) + eol * 2
    if not with_fence:
        return f"{fm_block}{ai_body}{eol}"
    return f"{fm_block}{ai_body}{eol * 2}{HTML_START}{eol}{HEADING_ANCHOR}{eol * 2}{human_body}{eol}"


def test_create_and_update_have_distinct_preconditions(tmp_path: Path) -> None:
    page = tmp_path / "new.md"
    gateway = PageGateway()
    doc = _make_doc("原文", "人工批注")
    created = gateway.write_page(page, doc)
    with pytest.raises(ConflictError):
        gateway.write_page(page, doc.replace("原文", "覆盖"))
    assert page.read_bytes() == doc.encode()

    page.unlink()
    with pytest.raises(ConflictError):
        gateway.write_page(page, doc, expected_hash=created["canonical_sha256"])
    assert not page.exists()


def test_busy_writer_keeps_its_lock_and_other_writers_can_retry(tmp_path: Path) -> None:
    page = tmp_path / "page.md"
    gateway = PageGateway()
    doc = _make_doc("原文", "人工批注")
    version = gateway.write_page(page, doc)["canonical_sha256"]
    lock = tmp_path / ".page.md.write.lock"
    lock.touch()
    update = doc.replace("原文", "更新")
    with pytest.raises(ConflictError):
        gateway.write_page(page, update, expected_hash=version)
    assert set(tmp_path.iterdir()) == {page, lock}
    assert page.read_bytes() == doc.encode()
    lock.unlink()
    gateway.write_page(page, update, expected_hash=version)
    assert page.read_bytes() == update.encode()
    assert not lock.exists()


@pytest.mark.parametrize("create", [True, False])
def test_concurrent_save_during_staging_preserves_new_notes(tmp_path: Path, monkeypatch, create: bool) -> None:
    page = tmp_path / "page.md"
    gateway = PageGateway()
    doc = _make_doc("原文", "人工批注")
    version = None if create else gateway.write_page(page, doc)["canonical_sha256"]
    edited = doc + "新增批注\n"
    fsync = os.fsync

    def save_external_edit(fd: int) -> None:
        fsync(fd)
        page.write_bytes(edited.encode())

    monkeypatch.setattr(os, "fsync", save_external_edit)
    with pytest.raises(ConflictError):
        gateway.write_page(page, doc.replace("原文", "更新"), expected_hash=version)
    assert page.read_bytes() == edited.encode()
    assert list(tmp_path.iterdir()) == [page]


@pytest.mark.parametrize("mode", ["--file", "--stdin"])
def test_cli_preserves_crlf_and_requires_hash(tmp_path: Path, mode: str) -> None:
    for folder in ("wiki/concepts", "raw/sources", "raw/extracted"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "wiki/SCHEMA.md").write_bytes(b"# Schema\n")
    target = "wiki/concepts/crlf.md"
    page = tmp_path / target
    original = _make_doc("原文", "批注\r\n第二行", eol="\r\n")
    page.write_bytes(original.encode())
    proposal = original.replace("原文", "更新").encode()
    cmd = [sys.executable, str(SCRIPTS_DIR / "wiki_cli.py"), "--vault", str(tmp_path),
           "page", "write", target, "--json", mode]
    if mode == "--file":
        src = tmp_path / "proposal.md"
        src.write_bytes(proposal)
        cmd.append(str(src))
    version = PageGateway().read_page(page).canonical_sha256
    result = subprocess.run(cmd + ["--expected-hash", version], input=proposal, capture_output=True)
    assert result.returncode == 0, result.stdout
    assert page.read_bytes() == proposal
    rejected = subprocess.run(cmd, input=proposal, capture_output=True)
    assert rejected.returncode == 3
    assert json.loads(rejected.stdout)["error"] == "ConflictError"
    assert page.read_bytes() == proposal


def test_concurrency_yaml_canonical_vs_strict_raw(tmp_path: Path) -> None:
    p = tmp_path / "page.md"
    doc = _make_doc("AI 正文。", "人工批注。")
    p.write_bytes(doc.encode("utf-8"))

    # Obsidian Properties reorders keys & quotes strings
    reordered = doc.replace("title: 测试网关页\ntype: concept\n", 'type: "concept"\ntitle: "测试网关页"\n')
    gw_strict = PageGateway(lock_mode="strict_raw")
    snap_s = gw_strict.read_page(p)
    p.write_bytes(reordered.encode("utf-8"))
    with pytest.raises(ConflictError):
        gw_strict.write_page(p, reordered.replace("AI 正文。", "更新。"), expected_hash=snap_s.raw_sha256)

    p.write_bytes(doc.encode("utf-8"))
    gw_canon = PageGateway(lock_mode="yaml_canonical")
    snap_c = gw_canon.read_page(p)
    p.write_bytes(reordered.encode("utf-8"))
    res = gw_canon.write_page(p, reordered.replace("AI 正文。", "更新。"), expected_hash=snap_c.canonical_sha256)
    assert res["written"] is True

    # Real external body edit still triggers conflict
    p.write_bytes(doc.replace("人工批注。", "外部在 Obsidian 新增批注。").encode("utf-8"))
    with pytest.raises(ConflictError):
        gw_canon.write_page(p, doc.replace("AI 正文。", "覆盖。"), expected_hash=snap_c.canonical_sha256)


def test_reject_vs_auto_restore_and_eof_append_protection(tmp_path: Path) -> None:
    p = tmp_path / "fence.md"
    doc = _make_doc("AI 原文。", "第一条人工批注。")
    p.write_bytes(doc.encode("utf-8"))

    # Simulate human appending notes at EOF in Live Preview (including ### heading and table)
    appended = doc + "\n### 人工后续追加\n| 列A | 列B |\n|---|---|\n| 1 | 2 |\n"
    p.write_bytes(appended.encode("utf-8"))

    gw_reject = PageGateway(violation_policy="reject")
    snap = gw_reject.read_page(p)
    assert snap.human_zone is not None
    orig_human_sha = sha256_text(snap.human_zone)

    # AI trying to rewrite without human zone -> reject raises FenceViolationError
    ai_only = _make_doc("AI 新文。", with_fence=False)
    with pytest.raises(FenceViolationError):
        gw_reject.write_page(p, ai_only, expected_hash=snap.canonical_sha256)

    # auto_restore mode recovers exact bytes including EOF additions
    gw_restore = PageGateway(violation_policy="auto_restore")
    res = gw_restore.write_page(p, ai_only, expected_hash=snap.canonical_sha256)
    assert res["restored"] is True
    assert res["human_sha256"] == orig_human_sha
    assert "### 人工后续追加" in p.read_text(encoding="utf-8")


def test_code_block_fake_fence_malformed_crlf_and_shrink_guard(tmp_path: Path) -> None:
    ai_with_code = (
        "示例：\n\n"
        "```markdown\n"
        f"{HTML_START}\n"
        f"{HEADING_ANCHOR}\n"
        "伪造人工区\n"
        "```\n\n"
        "真实 AI 结论。"
    )
    doc = _make_doc(ai_with_code, "真实 CRLF 人工区。\r\n第二行。", eol="\r\n")
    parsed = parse_fenced_page(doc)
    assert parsed.has_fence is True
    assert "伪造人工区" in parsed.ai_zone
    assert "伪造人工区" not in (parsed.human_zone or "")

    # Malformed fence fails closed
    with pytest.raises(FenceSyntaxError):
        parse_fenced_page(f"正文\n{HTML_START}\n缺少可见标题锚点\n")

    # CRLF byte fidelity + shrink guard
    p = tmp_path / "crlf.md"
    long_doc = _make_doc("重要临床条款。" * 60, "人工 CRLF 记录。\r\n保留换行。", eol="\r\n")
    p.write_bytes(long_doc.encode("utf-8"))
    gw = PageGateway()
    snap = gw.read_page(p)
    orig_human_bytes = (snap.human_zone or "").encode("utf-8")

    with pytest.raises(AbnormalShrinkError):
        gw.write_page(p, long_doc.replace("重要临床条款。" * 60, "太短。"), expected_hash=snap.canonical_sha256)

    gw.write_page(
        p,
        long_doc.replace("重要临床条款。" * 60, "精简更新。"),
        expected_hash=snap.canonical_sha256,
        allow_shrink=True,
    )
    assert (gw.read_page(p).human_zone or "").encode("utf-8") == orig_human_bytes


def test_cli_page_read_write_and_cascade_delete_fence_safety(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    for d in ("wiki/sources", "wiki/concepts", "raw/sources", "raw/extracted"):
        (vault / d).mkdir(parents=True, exist_ok=True)
    (vault / "wiki" / "SCHEMA.md").write_text("# SCHEMA\n", encoding="utf-8")
    (vault / "raw" / "sources" / "s1.md").write_text("src1", encoding="utf-8")
    (vault / "raw" / "sources" / "s2.md").write_text("src2", encoding="utf-8")

    src_page = vault / "wiki" / "sources" / "s1.md"
    src_page.write_text("---\ntitle: S1\ntype: source\nupdated: 2026-12-13\nsources: [raw/sources/s1.md]\n---\nS1 内容\n", encoding="utf-8")

    concept_page = vault / "wiki" / "concepts" / "c1.md"
    concept_doc = (
        "---\ntitle: C1\ntype: concept\nstatus: mature\ncreated: 2026-12-13\nupdated: 2026-12-13\n"
        "tags: [领域/测试]\nsources:\n  - raw/sources/s1.md\n  - raw/sources/s2.md\nsummary: 测试\n---\n\n"
        "正文引用 [[S1]]。\n\n"
        f"{HTML_START}\n{HEADING_ANCHOR}\n\n人工区域保留 [[S1]] 原文不动。\n"
    )
    concept_page.write_bytes(concept_doc.encode("utf-8"))
    rebuild_index(vault)

    # CLI page read
    rd = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "wiki_cli.py"), "--vault", str(vault), "page", "read", "wiki/concepts/c1.md", "--json"],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert rd.returncode == 0, f"STDERR={rd.stderr}\nSTDOUT={rd.stdout}"
    rd_data = json.loads(rd.stdout)
    assert rd_data["has_fence"] is True

    # CLI page write tampering human zone -> exits 3 with FenceViolationError
    bad_file = tmp_path / "bad.md"
    bad_file.write_text(concept_doc.replace("人工区域保留", "被AI改写"), encoding="utf-8")
    wr_bad = subprocess.run(
        [
            sys.executable, str(SCRIPTS_DIR / "wiki_cli.py"), "--vault", str(vault),
            "page", "write", "wiki/concepts/c1.md", "--file", str(bad_file),
            "--expected-hash", rd_data["canonical_sha256"], "--json",
        ],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert wr_bad.returncode == 3
    assert json.loads(wr_bad.stdout)["error"] == "FenceViolationError"

    # cascade_delete cleans [[S1]] in AI zone while keeping human zone intact!
    apply_cascade_delete(vault, "raw/sources/s1.md", use_vector=False)
    after = concept_page.read_text(encoding="utf-8")
    assert "正文引用 S1。" in after
    assert "人工区域保留 [[S1]] 原文不动。" in after


def test_cascade_delete_path_containment_and_fence_prevalidation(tmp_path: Path) -> None:
    """L1/L3: Reject out-of-bounds targets (SCHEMA.md / ../) and never half-delete when fences break."""
    from cascade_delete import plan_cascade_delete

    vault = tmp_path / "vault"
    for d in ("wiki/sources", "wiki/concepts", "raw/sources", "raw/extracted"):
        (vault / d).mkdir(parents=True, exist_ok=True)
    schema_p = vault / "wiki" / "SCHEMA.md"
    schema_p.write_text("# SCHEMA\n", encoding="utf-8")
    src_a = vault / "raw" / "sources" / "a.md"
    src_b = vault / "raw" / "sources" / "b.md"
    src_c = vault / "raw" / "sources" / "c.md"
    src_a.write_text("a", encoding="utf-8")
    src_b.write_text("b", encoding="utf-8")
    src_c.write_text("c", encoding="utf-8")

    # L1: Reject deleting wiki/SCHEMA.md or parent traversal
    with pytest.raises(ValueError, match="raw/sources"):
        plan_cascade_delete(vault, "wiki/SCHEMA.md")
    with pytest.raises(ValueError, match="raw/sources"):
        apply_cascade_delete(vault, "../outside.txt", use_vector=False)
    assert schema_p.is_file()

    # Source summary & unrelated broken-fence page vs affected broken-fence page
    sum_a = vault / "wiki" / "sources" / "a.md"
    sum_a.write_text("---\ntitle: SA\ntype: source\nupdated: 2026-12-13\nsources: [raw/sources/a.md]\n---\nSA\n", encoding="utf-8")
    unrelated_bad = vault / "wiki" / "concepts" / "unrelated.md"
    unrelated_bad.write_text(
        f"---\ntitle: Unrelated\ntype: concept\nupdated: 2026-12-13\nsources: [raw/sources/c.md]\n---\n正文。\n{HTML_START}\n无锚点标题\n",
        encoding="utf-8",
    )
    sum_b = vault / "wiki" / "sources" / "b.md"
    sum_b.write_text("---\ntitle: SB\ntype: source\nupdated: 2026-12-13\nsources: [raw/sources/b.md]\n---\nSB\n", encoding="utf-8")
    affected_bad = vault / "wiki" / "concepts" / "affected.md"
    affected_bad.write_text(
        f"---\ntitle: Affected\ntype: concept\nupdated: 2026-12-13\nsources: [raw/sources/b.md, raw/sources/c.md]\n---\n正文。\n{HTML_START}\n无锚点标题\n",
        encoding="utf-8",
    )
    rebuild_index(vault)

    # L3a: Unrelated broken-fence page does NOT block deleting a.md
    apply_cascade_delete(vault, "raw/sources/a.md", use_vector=False)
    assert not src_a.exists()
    assert not sum_a.exists()

    # L3b: Affected broken-fence page aborts BEFORE deleting sum_b or src_b (no half-delete!)
    with pytest.raises(FenceSyntaxError):
        apply_cascade_delete(vault, "raw/sources/b.md", use_vector=False)
    assert src_b.is_file()
    assert sum_b.is_file()

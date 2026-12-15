"""Exercise the on-disk page schema with a temporary Vault."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from lint_engine import run_lint


def inspect_page(
    vault, *, folder="synthesis", kind="synthesis", source="raw/sources/手册.md",
    tags="[领域/AI]", extra="aliases: []", body="", updated="2026-01-01",
):
    page = vault / "wiki" / folder / "页面.md"
    page.parent.mkdir(parents=True, exist_ok=True)
    original = vault / "raw/sources/手册.md"
    original.parent.mkdir(parents=True, exist_ok=True)
    original.write_text("## 范围\n", encoding="utf-8")
    page.write_text(
        f"---\ntitle: 页面\ntype: {kind}\nstatus: draft\ncreated: 2026-01-01\n"
        f"updated: {updated}\ntags: {tags}\nsummary: 摘要\nsources: [{source}]\n"
        f"{extra}\n---\n{body}\n", encoding="utf-8",
    )
    return run_lint(vault)


@pytest.mark.parametrize("source", [
    "wiki/synthesis/页面.md", "raw/sources/../../wiki/synthesis/页面.md",
    "raw/sources/./手册.md", "absolute",
])
def test_only_archived_relative_paths_count_as_primary(tmp_path, source):
    if source == "absolute":
        source = (tmp_path / "raw/sources/手册.md").as_posix()
    result = inspect_page(tmp_path, source=source)
    assert result["missing_source_files"][0]["missing_source"] == source
    assert result["synthesis_provenance_warnings"][0]["has_primary_source"] is False
    assert "raw/sources/" in str(result["schema_warnings"])


@pytest.mark.parametrize(("changes", "hint"), [
    ({"folder": "entities"}, "wiki/synthesis/"),
    ({"tags": "领域"}, "tags"),
    ({"tags": "[专题/书/工具]"}, "专题/书/工具"),
    ({"tags": "['#主题', '书 目']"}, "#主题"),
    ({"extra": "notes: [[a, b]]"}, "notes"),
    ({"extra": "aliases: 123"}, "aliases"),
    ({"extra": "aliases: [a, {name: b}]"}, "aliases"),
    ({"body": "[参考](../sources/手册.md)"}, "[["),
])
def test_invalid_page_has_actionable_warning(tmp_path, changes, hint):
    assert hint in str(inspect_page(tmp_path, **changes)["schema_warnings"])


@pytest.mark.parametrize("changes", [
    {"folder": "queries", "kind": "query", "source": ""},
    {"tags": "[AI, 主题/续借]", "body": "`[参考](手册.md)` [站外](https://example.org/a.md)"},
    {"folder": "synthesis/细分", "extra": "aliases: [书目]"},
])
def test_valid_pages(tmp_path, changes):
    result = inspect_page(tmp_path, **changes)
    assert not result["schema_warnings"]
    assert not result["missing_source_files"]
    assert not result["missing_frontmatter"]
    assert not result["synthesis_provenance_warnings"]


@pytest.mark.parametrize("target", ["手册", "手册.md"])
def test_raw_wikilinks_resolve_against_archive_not_wiki_stems(tmp_path, target):
    body = f"[[raw/sources/{target}#范围|原件]] [[raw/sources/页面]]"
    result = inspect_page(tmp_path, body=body)
    assert result["broken_wikilinks"] == [
        {"source": "wiki/synthesis/页面.md", "target": "raw/sources/页面"},
    ]


@pytest.mark.parametrize("state", ["draft", "mature", "review"])
def test_unresolved_conflict_suggests_review_without_rewriting(tmp_path, state):
    inspect_page(tmp_path)
    path = tmp_path / "wiki/synthesis/页面.md"
    (tmp_path / "raw/sources/细则.md").write_text("## 规则", encoding="utf-8")
    text = path.read_text(encoding="utf-8").replace("status: draft", f"status: {state}")
    text = text.replace("[raw/sources/手册.md]", "[raw/sources/手册.md, raw/sources/细则.md]")
    text += "两份文件对时长的规定不同，适用期限待核实。"
    path.write_text(text, encoding="utf-8")
    result = run_lint(tmp_path)
    assert ("status: review" in str(result["schema_warnings"])) == (state != "review")
    assert path.read_text(encoding="utf-8") == text


def test_original_section_locator_not_replaced_by_wikilink(tmp_path):
    result = inspect_page(tmp_path, body="[[raw/sources/手册#范围|范围]]")
    assert "[文件名#章节名]" in str(result["schema_warnings"])


def test_only_ai_prose_is_checked_for_links_and_source_locators(tmp_path):
    body = (
        "原文 [手册.md#范围] [[raw/sources/手册]]\n"
        "<!-- WIKI:HUMAN-START -->\n## 人工批注（AI 禁改区）\n[个人笔记](notes.md)"
    )
    assert not inspect_page(tmp_path, body=body)["schema_warnings"]


def test_incomplete_synthesis_still_gets_status_and_locator_hints(tmp_path):
    (tmp_path / "raw/sources").mkdir(parents=True)
    (tmp_path / "raw/sources/细则.md").write_text("## 规则", encoding="utf-8")
    result = inspect_page(
        tmp_path, kind="", source="raw/sources/手册.md, raw/sources/细则.md",
        body="两份规定不同，待核实。[第一份](raw/sources/手册.md#范围)",
    )
    issues = result["schema_warnings"][0]["issues"]
    assert "missing:type" in issues
    assert "status: review" in str(issues)
    assert "[文件名#章节名]" in str(issues)


@pytest.mark.parametrize("value", ["2026-02-30", "yesterday", "2026-1-1"])
def test_invalid_schema_date(tmp_path, value):
    result = inspect_page(tmp_path, updated=value)
    assert "YYYY-MM-DD" in str(result["schema_warnings"])


def test_raw_markdown_suffix_is_not_doubled(tmp_path):
    (tmp_path / "raw/sources").mkdir(parents=True)
    (tmp_path / "raw/sources/旧稿.md.md").write_text("原件", encoding="utf-8")
    result = inspect_page(tmp_path, body="[[raw/sources/旧稿.md]]")
    assert result["broken_wikilinks"][0]["target"] == "raw/sources/旧稿.md"


@pytest.mark.parametrize("link", ["[站外](<https://example.org/a.md>)", "[站外]( https://example.org/a.md )"])
def test_external_markdown_url_is_not_a_local_page(tmp_path, link):
    assert not inspect_page(tmp_path, body=link)["schema_warnings"]


def test_bad_date_with_human_annotation_does_not_abort_lint(tmp_path):
    body = "<!-- WIKI:HUMAN-START -->\n## 人工批注（AI 禁改区）\n[私人](note.md)"
    result = inspect_page(tmp_path, updated="2026-02-30", body=body)
    warnings = str(result["schema_warnings"])
    assert "YYYY-MM-DD" in warnings
    assert "relative_page_link" not in warnings

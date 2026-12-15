"""Production tests for two-stage strict source verification (`scripts/verify_engine.py`) & CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from search_engine import update_search_index
from vault_ops import rebuild_index, render_frontmatter, write_text_atomic
from verify_engine import (
    append_review_conflict,
    classify_query_verification,
    two_stage_verify_search,
    verify_wiki_against_extracted,
)


def test_query_classifier_covers_implicit_thresholds_and_clauses() -> None:
    implicit_qs = [
        "什么情况下必须填“/”而不能填“0”？",
        "《管理建议》不适用于哪几类住院患者？",
        "G11 ECMO 定义中明确排除了哪类情形？",
        "低危急性 PTE 患者早期出院的条件是什么？",
        "危重急性肺动脉栓塞无禁忌症患者的转诊或溶栓底线要求？",
        "关键技术准入目录共包含哪几项？",
    ]
    for q in implicit_qs:
        assert classify_query_verification(q)["needs_strict_verify"] is True, f"Missed implicit query: {q}"


def test_deterministic_drift_detection_10_patterns_and_zero_fp() -> None:
    pairs = [
        ("急会诊10分钟内到达现场。", "急会诊请求发出后，10分钟内到达现场。", "10分钟", "15分钟"),
        ("自发性皮肤出血面积>25 cm2。", "自发性皮肤出血面积 > 25 cm2", "25 cm2", "20 cm2"),
        ("应当在死亡后7日内完成讨论。", "应当在死亡后7日内由医务管理部门组织完成多学科讨论。", "7日内", "5日内"),
        ("术后3-31天再次手术。", "术后 3-31 天内发生非计划重返手术室", "3-31", "4-30"),
        ("分母为中、高风险出院患者。", "VTE 风险评估结果为中、高风险的出院患者", "中、高风险", "全部住院"),
        ("不适用于年龄<13岁儿科患者。", "不适用于年龄<13 岁的儿科患者", "13", "18"),
        ("不包括为维护捐献器官功能采用的ECMO。", "不包括为维护捐献器官功能而对人体器官捐献人采用的ECMO 技术。", "不包括为维护捐献器官功能采用的", "涵盖全部临床及器官捐献支持场景的"),
        ("采用2005年版Caprini量表。", "建议采用 2005 年版的 Caprini 评分量表", "2005", "2010"),
        ("心率>110次/min、收缩压<100 mmHg。", "心率>110 次/min 收缩压<100 mmHg", "110", "100"),
        ("转诊或静脉溶栓率大于80%。", "转诊或静脉溶栓率大于80%。", "80%", "75%"),
    ]
    for clean_w, src_t, old_s, new_s in pairs:
        assert verify_wiki_against_extracted(clean_w, [src_t])["drift_detected"] is False
        drifted_w = clean_w.replace(old_s, new_s)
        assert verify_wiki_against_extracted(drifted_w, [src_t])["drift_detected"] is True


def test_two_stage_verify_and_dedup_review_recording_via_cli(tmp_path: Path) -> None:
    v = tmp_path / "vault"
    for d in ("wiki/concepts", "wiki/sources", "raw/sources", "raw/extracted"):
        (v / d).mkdir(parents=True, exist_ok=True)
    (v / "wiki" / "SCHEMA.md").write_text("# SCHEMA\n", encoding="utf-8")
    (v / "wiki" / "review.md").write_text(
        "# 异步审阅队列（Review）\n\n## 待处理（Pending）\n\n- （暂无记录）\n\n## 已完成（Resolved）\n\n- （暂无记录）\n",
        encoding="utf-8",
    )
    (v / "raw" / "sources" / "policy.pdf").write_text("stub", encoding="utf-8")
    (v / "raw" / "extracted" / "policy-12345678.md").write_text(
        render_frontmatter(
            {"source_file": "raw/sources/policy.pdf", "sha256": "12345678"},
            "<!-- page 1 -->\n\n概述。\n\n---\n\n<!-- page 7 -->\n\n四级手术死亡讨论应当在7日内完成。",
        ),
        encoding="utf-8",
    )
    # Intentionally inject a drifted value (5日内 instead of 7日内) in wiki/
    write_text_atomic(
        v / "wiki" / "concepts" / "四级手术死亡讨论.md",
        render_frontmatter(
            {
                "title": "四级手术死亡讨论",
                "type": "concept",
                "status": "mature",
                "created": "2026-12-13",
                "updated": "2026-12-13",
                "tags": ["领域/质量管理"],
                "sources": ["raw/sources/policy.pdf"],
                "aliases": [],
                "summary": "死亡讨论时限",
            },
            "规定四级手术围手术期死亡应当在5日内组织完成多学科讨论 [policy.pdf#p7]。",
        ),
    )
    rebuild_index(v)
    update_search_index(v, use_vector=False, rebuild=True)

    # CLI search --verify auto --record-review
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPTS_DIR / "wiki_cli.py"), "--vault", str(v),
            "search", "四级手术死亡讨论时限要求", "--verify", "auto", "--record-review", "--no-vector", "--json",
        ],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    payload = json.loads(proc.stdout)
    ver = payload["verification"]
    assert ver["triggered"] is True
    assert ver["drift_detected"] is True
    assert any(ev["page"] == 7 for ev in ver["primary_evidence"])
    assert ver["review_records"][0]["recorded"] is True

    review_txt = (v / "wiki" / "review.md").read_text(encoding="utf-8")
    assert "四级手术死亡讨论" in review_txt
    assert "- （暂无记录）" not in review_txt.split("## 已完成", 1)[0]

    # Running again must deduplicate review entry
    res2 = two_stage_verify_search(
        v, "四级手术死亡讨论时限要求", verify_mode="always", use_vector=False, record_review=True
    )
    assert res2["verification"]["review_records"][0]["recorded"] is False

    # Standalone `verify` CLI subcommand works
    proc_ver = subprocess.run(
        [
            sys.executable, str(SCRIPTS_DIR / "wiki_cli.py"), "--vault", str(v),
            "verify", "四级手术死亡讨论", "--no-vector", "--json",
        ],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    assert json.loads(proc_ver.stdout)["verification"]["drift_detected"] is True


def test_review_conflict_dedup_exact_title_no_substring_swallow(tmp_path: Path) -> None:
    """L8: Shorter conflict title must NOT be swallowed by an existing longer prefix title."""
    v = tmp_path / "vault"
    (v / "wiki").mkdir(parents=True)
    r1 = append_review_conflict(
        v,
        title="回源核验冲突：核心规范（2022）",
        source_locator="raw/sources/a.pdf#p1",
        description="长标题冲突",
        pages=["wiki/concepts/核心规范（2022）.md"],
    )
    r2 = append_review_conflict(
        v,
        title="回源核验冲突：核心规范",
        source_locator="raw/sources/b.pdf#p2",
        description="短标题冲突不应被吞掉",
        pages=["wiki/concepts/核心规范.md"],
    )
    r3 = append_review_conflict(
        v,
        title="回源核验冲突：核心规范",
        source_locator="raw/sources/b.pdf#p2",
        description="完全相同标题才应去重",
        pages=["wiki/concepts/核心规范.md"],
    )
    assert r1["recorded"] is True
    assert r2["recorded"] is True
    assert r3["recorded"] is False


def test_threshold_direction_and_frequency() -> None:
    for wiki, source in [
        ("达标率≤90%", "达标率>= 90%"),
        ("评分>5", "评分≥5"),
        ("每月5次", "每月3次"),
        ("每周3次", "每月3次"),
        ("达标率低于90%", "达标率不低于90%"),
    ]:
        assert verify_wiki_against_extracted(wiki, [source])["drift_detected"], wiki
    for wiki, source in [
        ("达标率≥90%", "达标率不低于 90％"),
        ("达标率≤90%", "达标率 <= 90%"),
        ("每月3次", "每月 3 次"),
    ]:
        assert not verify_wiki_against_extracted(wiki, [source])["drift_detected"], wiki


def test_reversed_claims_need_matching_context() -> None:
    for wiki, source in [
        ("分子为乙，分母为甲", "分子为甲，分母为乙"),
        ("甲10分钟，乙20分钟", "甲20分钟，乙10分钟"),
        ("不包括甲", "包括甲"),
        ("包括甲", "不包括甲"),
    ]:
        assert verify_wiki_against_extracted(wiki, [source])["drift_detected"], wiki
        assert not verify_wiki_against_extracted(wiki, [wiki])["drift_detected"]
    assert not verify_wiki_against_extracted("包括甲", ["不包括乙"])["drift_detected"]
    assert verify_wiki_against_extracted("分子为甲", ["另见附表"])["status"] == "needs_review"


def test_absent_evidence_is_not_a_successful_check() -> None:
    for evidence in ([], ["  ", "\n"]):
        result = verify_wiki_against_extracted("达标率≥90%", evidence)
        assert result["status"] == "insufficient_evidence"
        assert not result["drift_detected"]
    assert verify_wiki_against_extracted("详见附件", ["附录"])["status"] == "needs_review"


def test_cli_isolates_sources_and_cited_pages(tmp_path: Path) -> None:
    for folder in ("wiki/concepts", "raw/sources", "raw/extracted"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "wiki/SCHEMA.md").write_text("# SCHEMA", encoding="utf-8")
    for version, content in [
        ("old", "<!-- page 1 -->\n测试指标≥90%"),
        ("new", "<!-- page 1 -->\n测试指标≥80%\n<!-- page 2 -->\n测试指标≥90%"),
    ]:
        write_text_atomic(
            tmp_path / f"raw/extracted/{version}.md",
            render_frontmatter({"source_file": f"raw/sources/{version}/policy.pdf"}, content),
        )

    def verify(version: str, page: int) -> dict:
        write_text_atomic(
            tmp_path / "wiki/concepts/指标.md",
            render_frontmatter(
                {"title": "测试指标", "type": "concept", "sources": [f"raw/sources/{version}/policy.pdf"]},
                f"测试指标≥90% [policy.pdf#p{page}]",
            ),
        )
        update_search_index(tmp_path, use_vector=False, rebuild=True)
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "wiki_cli.py"), "--vault", str(tmp_path),
             "verify", "测试指标", "--no-vector", "--json"],
            capture_output=True, text=True, encoding="utf-8", check=True,
        )
        return json.loads(proc.stdout)["verification"]

    result = verify("new", 1)
    assert result["drift_detected"]
    assert [e["path"] for e in result["primary_evidence"]] == ["raw/extracted/new.md#p1"]
    assert verify("new", 2)["status"] == "no_drift_detected"
    for version, page in [("missing", 1), ("new", 3)]:
        missing = verify(version, page)
        assert missing["status"] == "insufficient_evidence"
        assert not missing["primary_evidence"]
        assert not missing["conflicts"]


def test_ambiguous_support_and_multi_source_claims(tmp_path: Path) -> None:
    assert verify_wiki_against_extracted("甲≥90%，乙≥80%", ["甲≥80%，乙≥90%"])["drift_detected"]
    assert not verify_wiki_against_extracted("每月3次", ["每月三次，每月 3 次"])["drift_detected"]
    for folder in ("wiki/concepts", "raw/sources", "raw/extracted"):
        (tmp_path / folder).mkdir(parents=True)
    sources = ["raw/sources/a.pdf", "raw/sources/b.pdf"]
    for name, source, value in zip(("a", "b"), sources, (80, 90)):
        write_text_atomic(
            tmp_path / f"raw/extracted/{name}.md",
            render_frontmatter({"source_file": source}, f"<!-- page 1 -->\n指标≥{value}%"),
        )
    write_text_atomic(
        tmp_path / "wiki/concepts/指标.md",
        render_frontmatter({"title": "指标", "sources": sources},
                           "指标≥90% [a.pdf#p1]。指标≥80% [b.pdf#p1]。"),
    )
    result = two_stage_verify_search(tmp_path, "指标", verify_mode="always", use_vector=False)
    assert result["verification"]["status"] == "conflict"


def test_auto_checks_inclusion_without_numbers(tmp_path: Path) -> None:
    for folder in ("wiki/concepts", "raw/extracted"):
        (tmp_path / folder).mkdir(parents=True)
    source = "raw/sources/policy.md"
    write_text_atomic(
        tmp_path / "wiki/concepts/适用范围.md",
        render_frontmatter({"title": "适用范围", "sources": [source]}, "不包括临时人员"),
    )
    write_text_atomic(
        tmp_path / "raw/extracted/policy.md",
        render_frontmatter({"source_file": source}, "包括临时人员"),
    )
    result = two_stage_verify_search(tmp_path, "适用范围", use_vector=False)
    assert result["verification"]["status"] == "conflict"
    assert result["verification"]["conflicts"][0]["exclusion_conflict"]

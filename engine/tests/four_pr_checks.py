"""Cross-PR acceptance probes. Run explicitly via pytest engine/tests/four_pr_checks.py."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import cascade_delete as deletion
from ingest_extract import extract_file
from page_gateway import HEADING_ANCHOR, HTML_START, PageGateway
from search_engine import hybrid_search, update_search_index
from vault_ops import ConflictError, archive_inbox, parse_frontmatter, render_frontmatter
from verify_engine import two_stage_verify_search

SOURCE = "raw/sources/policy.txt"
NOTE = "wiki/sources/policy.md"
CLAIM = "目标达标率≥90%"
FENCE = f"\r\n{HTML_START}\r\n{HEADING_ANCHOR}\r\n保留此行\r\n"


class LocalEncoder:
    model_name = "offline"

    def embed(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32)


@pytest.fixture
def vault(tmp_path):
    for folder in ("inbox", "wiki/sources", "raw/sources", "raw/extracted"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "wiki/SCHEMA.md").write_bytes(b"schema")
    return tmp_path


def seed(vault, notes=""):
    src = vault / "inbox/policy.txt"
    src.write_text(CLAIM, encoding="utf-8")
    cache = extract_file(src, vault)["extracted_path"]
    archive_inbox(vault)
    meta = {"title": "目标达标率", "type": "source", "sources": [SOURCE], "status": "mature"}
    PageGateway().write_page(vault / NOTE, render_frontmatter(meta, CLAIM) + notes)
    update_search_index(vault, embedder=LocalEncoder())
    return vault / cache


def verify(vault):
    return two_stage_verify_search(vault, "目标达标率", use_vector=False, verify_mode="always")["verification"]


def test_protected_delete_drops_evidence_and_stale_vector(vault):
    cache = seed(vault, FENCE)
    assert verify(vault)["status"] == "no_drift_detected"
    plan = deletion.plan_cascade_delete(vault, SOURCE)
    deletion.apply_cascade_delete(vault, SOURCE, use_vector=False, expected_plan=plan["plan_hash"])
    assert not cache.exists()
    assert (vault / NOTE).read_bytes().endswith(FENCE.encode())
    assert verify(vault)["status"] == "insufficient_evidence"
    hits = hybrid_search(vault, "目标达标率", scope="all", embedder=LocalEncoder())
    assert [r["path"] for r in hits["results"]] == [NOTE]
    assert not any(s.startswith("vec#") for s in hits["results"][0]["signals"])


def test_recovery_restores_evidence_and_allows_vector_rebuild(vault, monkeypatch):
    cache = seed(vault, FENCE)
    before = {p: p.read_bytes() for p in (cache, vault / NOTE, vault / SOURCE)}
    with monkeypatch.context() as patch:
        def interrupt_after_index(*args, **kwargs):
            update_search_index(*args, **kwargs)
            raise KeyboardInterrupt

        patch.setattr(deletion, "update_search_index", interrupt_after_index)
        with pytest.raises(KeyboardInterrupt):
            deletion.apply_cascade_delete(vault, SOURCE, use_vector=False)
    assert deletion.recover_cascade_delete(vault)["recovered"]
    assert all(p.read_bytes() == content for p, content in before.items())
    assert verify(vault)["status"] == "no_drift_detected"
    update_search_index(vault, embedder=LocalEncoder())
    hits = hybrid_search(vault, "目标达标率", scope="all", embedder=LocalEncoder())
    assert len(hits["results"]) == 2
    assert all(any(s.startswith("vec#") for s in r["signals"]) for r in hits["results"])


def test_gateway_edit_invalidates_confirmed_delete(vault):
    seed(vault)
    plan = deletion.plan_cascade_delete(vault, SOURCE)
    gateway = PageGateway()
    snap = gateway.read_page(vault / NOTE)
    gateway.write_page(vault / NOTE, snap.raw_text + FENCE, expected_hash=snap.canonical_sha256)
    with pytest.raises(ConflictError):
        deletion.apply_cascade_delete(vault, SOURCE, use_vector=False, expected_plan=plan["plan_hash"])
    assert (vault / SOURCE).exists() and (vault / NOTE).read_bytes().endswith(FENCE.encode())


@pytest.mark.parametrize("confirmed", [False, True])
def test_delete_cannot_interleave_with_final_gateway_replace(vault, monkeypatch, confirmed):
    seed(vault)
    plan = deletion.plan_cascade_delete(vault, SOURCE)
    kwargs = {"expected_plan": plan["plan_hash"]} if confirmed else {}
    page = vault / NOTE
    gateway = PageGateway()
    snap = gateway.read_page(page)
    replace = os.replace
    outcomes = []

    def interleave(src, dst):
        if Path(dst) == page:
            try:
                deletion.apply_cascade_delete(vault, SOURCE, use_vector=False, **kwargs)
                outcomes.append("deleted")
            except ConflictError:
                outcomes.append("blocked")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", interleave)
    try:
        gateway.write_page(page, snap.raw_text.replace("90%", "91%"), expected_hash=snap.canonical_sha256)
    except FileNotFoundError:
        pytest.fail(f"staging file missing: {outcomes}, page={page.exists()}, source={(vault / SOURCE).exists()}")
    assert outcomes == ["blocked"], (outcomes, page.exists(), (vault / SOURCE).exists())


def test_equal_bytes_across_formats_do_not_confuse_verification(vault):
    for suffix in (".txt", ".html"):
        path = vault / ("inbox/dual" + suffix)
        path.write_text(CLAIM, encoding="utf-8")
        extract_file(path, vault)
    source = archive_inbox(vault)["archived"][0]["raw_path"]
    (vault / NOTE).write_text(render_frontmatter({"type": "source", "sources": [source]}, CLAIM),
                              encoding="utf-8")
    update_search_index(vault, use_vector=False)
    targets = [parse_frontmatter(p.read_text(encoding="utf-8"))[0]["source_file"]
               for p in (vault / "raw/extracted").glob("dual*.md")]
    result = verify(vault)
    assert result["primary_evidence"] and not result["drift_detected"], (targets, result.get("status"))


def test_deleting_one_format_preserves_other_source_cache(vault):
    seed(vault)
    other = vault / "raw/sources/other.html"
    other.write_bytes((vault / SOURCE).read_bytes())
    cache = vault / extract_file(other, vault)["extracted_path"]
    plan = deletion.plan_cascade_delete(vault, SOURCE)
    assert cache.relative_to(vault).as_posix() not in plan["extracted_caches_to_delete"]


def test_reextraction_at_same_path_replaces_superseded_evidence(vault):
    seed(vault)
    source = vault / SOURCE
    source.write_text("目标达标率≥80%", encoding="utf-8")
    extract_file(source, vault, force=True)
    update_search_index(vault, use_vector=False)
    result = verify(vault)
    assert result["drift_detected"], result.get("status")


def test_reindex_removes_superseded_source_text(vault):
    seed(vault)
    source = vault / SOURCE
    source.write_text("目标达标率≥80%", encoding="utf-8")
    extract_file(source, vault, force=True)
    update_search_index(vault, use_vector=False)
    hits = hybrid_search(vault, "90", scope="extracted", use_vector=False)
    assert not hits["results"], [card["path"] for card in hits["results"]]


def test_personal_note_is_not_a_policy_threshold(vault):
    seed(vault, FENCE + "院内拟定目标≥95%\r\n")
    result = verify(vault)
    assert not result["drift_detected"], result["conflicts"]

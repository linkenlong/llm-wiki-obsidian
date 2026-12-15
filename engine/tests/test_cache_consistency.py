"""Offline regression tests for extraction and retrieval cache identity."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ingest_extract
from ingest_extract import extract_file
from search_engine import hybrid_search, update_search_index
from vault_ops import archive_inbox, parse_frontmatter, render_frontmatter


class Encoder:
    def __init__(self, name="a", fail=False):
        self.model_name = name
        self.fail = fail

    def embed(self, texts):
        if self.fail:
            raise RuntimeError("offline")
        return np.ones((len(texts), 2), dtype=np.float32)


@pytest.fixture
def vault(tmp_path):
    for folder in ("wiki/concepts", "raw/extracted", "raw/sources", "inbox"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "wiki/SCHEMA.md").write_bytes(b"schema")
    return tmp_path


def has_vector(card):
    return any(signal.startswith("vec#") for signal in card["signals"])


@pytest.mark.parametrize("scope", ["wiki", "extracted", "all"])
def test_same_dimension_different_model_falls_back_to_fts(vault, scope):
    (vault / "wiki/concepts/note.md").write_bytes(b"alpha")
    (vault / "raw/extracted/doc.md").write_bytes(b"alpha")
    update_search_index(vault, embedder=Encoder())
    result = hybrid_search(vault, "alpha", scope=scope, embedder=Encoder("b"))
    assert result["results"] and not any(map(has_vector, result["results"]))
    assert update_search_index(vault, embedder=Encoder("b"))["vectors_updated"] == 2
    assert all(map(has_vector, hybrid_search(vault, "alpha", scope=scope, embedder=Encoder("b"))["results"]))


@pytest.mark.parametrize("fail", [False, True])
def test_stale_vectors_excluded_until_reindexed(vault, fail):
    page = vault / "wiki/concepts/changed.md"
    page.write_bytes(b"old")
    (vault / "wiki/concepts/unchanged.md").write_bytes(b"alpha")
    update_search_index(vault, embedder=Encoder())
    page.write_bytes(b"alpha new")
    update_search_index(vault, use_vector=fail, embedder=Encoder(fail=fail))
    result = hybrid_search(vault, "alpha", embedder=Encoder())
    assert {Path(c["path"]).stem: has_vector(c) for c in result["results"]} == {
        "unchanged": True, "changed": False,
    }
    assert update_search_index(vault, embedder=Encoder())["vectors_updated"] == 1
    assert all(map(has_vector, hybrid_search(vault, "alpha", embedder=Encoder())["results"]))


@pytest.mark.parametrize("body", ["<!-- page 1 -->\nalpha", "alpha " * 500])
def test_chunk_title_change_refreshes_index(vault, body):
    cache = vault / "raw/extracted/doc.md"
    for name in ("before.pdf", "after.pdf"):
        cache.write_text(render_frontmatter({"source_file": name}, body), encoding="utf-8")
        update_search_index(vault, embedder=Encoder())
    result = hybrid_search(vault, "alpha", scope="extracted", embedder=Encoder())
    assert result["results"] and all("after.pdf" in c["title"] for c in result["results"])


def test_ocr_toggle_refreshes_same_cache_and_keeps_archived_source(vault, monkeypatch):
    original = vault / "inbox/original.png"
    Image.new("RGB", (20, 20)).save(original)
    first = extract_file(original, vault, use_ocr=False)
    archive_inbox(vault)
    renamed = vault / "inbox/renamed.png"
    renamed.write_bytes((vault / "raw/sources/original.png").read_bytes())
    monkeypatch.setattr(ingest_extract, "_run_rapidocr_bytes", lambda data: "recognized")
    refreshed = extract_file(renamed, vault, use_ocr=True)
    assert not refreshed["cache_hit"]
    assert refreshed["extracted_path"] == first["extracted_path"]
    cache = vault / refreshed["extracted_path"]
    meta, body = parse_frontmatter(cache.read_text(encoding="utf-8"))
    assert meta["source_file"] == "raw/sources/original.png"
    assert "recognized" in body and "inbox/renamed.png" not in body
    assert extract_file(renamed, vault, use_ocr=True)["cache_hit"]
    assert not extract_file(renamed, vault, use_ocr=False)["cache_hit"]
    assert "recognized" not in cache.read_text(encoding="utf-8")


def test_pdf_backend_and_ocr_identity(vault, monkeypatch):
    pdf = vault / "inbox/doc.pdf"
    pdf.write_bytes(b"test")
    monkeypatch.setattr(ingest_extract, "_extract_pdf_pymupdf",
                        lambda *a, **kw: ("default", {"extractor": "pymupdf4llm"}))
    monkeypatch.setattr(ingest_extract, "_extract_pdf_mineru",
                        lambda *a: ("alternative", {"extractor": "mineru-pipeline"}))
    first = extract_file(pdf, vault, use_ocr=False)
    assert extract_file(pdf, vault, pdf_backend="pymupdf", use_ocr=False)["cache_hit"]
    assert not extract_file(pdf, vault, use_ocr=True)["cache_hit"]
    result = extract_file(pdf, vault, pdf_backend="mineru")
    assert not result["cache_hit"] and result["extractor"] == "mineru-pipeline"
    assert result["extracted_path"] == first["extracted_path"]
    assert extract_file(pdf, vault, pdf_backend="mineru", use_ocr=False)["cache_hit"]
    assert not extract_file(pdf, vault)["cache_hit"]


def test_legacy_cache_and_force_refresh(vault):
    src = vault / "inbox/note.txt"
    src.write_bytes(b"actual")
    first = extract_file(src, vault)
    cache = vault / first["extracted_path"]
    cache.write_text(render_frontmatter({"sha256": first["sha256"], "format": "txt"}, "stale"), encoding="utf-8")
    assert not extract_file(src, vault)["cache_hit"]
    assert "actual" in cache.read_text(encoding="utf-8")
    assert extract_file(src, vault, use_ocr=False, pdf_backend="mineru")["cache_hit"]
    assert not extract_file(src, vault, force=True)["cache_hit"]


def test_same_bytes_different_format_and_full_digest(vault):
    text = vault / "inbox/same.txt"
    html = text.with_suffix(".html")
    text.write_bytes(b"<b>Hello</b>")
    html.write_bytes(text.read_bytes())
    first = extract_file(text, vault)
    second = extract_file(html, vault)
    assert second["extractor"] == "beautifulsoup4"
    assert first["extracted_path"] != second["extracted_path"]
    assert extract_file(text, vault)["cache_hit"] and extract_file(html, vault)["cache_hit"]
    cache = vault / first["extracted_path"]
    meta, _ = parse_frontmatter(cache.read_text(encoding="utf-8"))
    meta["sha256"] = first["sha256"][:8] + "0" * 56
    cache.write_text(render_frontmatter(meta, "other document"), encoding="utf-8")
    result = extract_file(text, vault)
    assert not result["cache_hit"]
    assert "other document" in cache.read_text(encoding="utf-8")
    assert extract_file(text, vault)["cache_hit"]


def test_parser_version_invalidates_cache_and_failed_refresh_keeps_previous(vault, monkeypatch):
    src = vault / "inbox/diagram.png"
    Image.new("RGB", (20, 20)).save(src)
    first = extract_file(src, vault, use_ocr=False)
    cache = vault / first["extracted_path"]
    assert extract_file(src, vault, use_ocr=False)["cache_hit"]
    monkeypatch.setattr(ingest_extract.metadata, "version", lambda name: "test-update")
    assert not extract_file(src, vault, use_ocr=False)["cache_hit"]
    previous = cache.read_bytes()

    def unavailable(data):
        raise RuntimeError("OCR unavailable")

    monkeypatch.setattr(ingest_extract, "_run_rapidocr_bytes", unavailable)
    with pytest.raises(RuntimeError, match="OCR unavailable"):
        extract_file(src, vault, use_ocr=True)
    assert cache.read_bytes() == previous
    assert extract_file(src, vault, use_ocr=False)["cache_hit"]


def test_partial_encoder_output_is_not_reported_as_ready(vault):
    class PartialEncoder(Encoder):
        def embed(self, texts):
            return super().embed(texts[:1])

    for name in ("one", "two"):
        (vault / f"wiki/concepts/{name}.md").write_bytes(b"alpha")
    stats = update_search_index(vault, embedder=PartialEncoder())
    assert stats["vectors_updated"] == 0 and stats["vector_status"].startswith("unavailable")
    assert update_search_index(vault, embedder=Encoder())["vectors_updated"] == 2

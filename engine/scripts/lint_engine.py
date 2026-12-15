"""Deterministic vault health linter: broken wikilinks/embeds, missing sources,
orphans, frontmatter & schema checks, synthesis provenance, and concept duplicates."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from page_gateway import FenceSyntaxError, HEADING_ANCHOR, HTML_START, parse_fenced_page
from vault_ops import (
    WIKI_TYPE_ORDER,
    extract_wikilinks,
    iter_content_wiki_pages,
    parse_frontmatter,
    read_text_utf8,
    rel_posix,
    resolve_models_dir,
    strip_code_spans,
)

REQUIRED_BASE_FIELDS = ("title", "type", "updated")
STRICT_SCHEMA_FIELDS = ("title", "type", "status", "created", "updated", "tags", "summary")
TYPE_FOLDERS = {key: folder for key, _, folder in WIKI_TYPE_ORDER}
VALID_STATUSES = frozenset({"draft", "review", "mature"})
_EMBED_RE = re.compile(r"!\[\[([^\[\]\n]+)\]\]")
_LOCAL_PAGE_LINK = re.compile(
    r"(?<!!)\[[^\]\n]+\]\((?![ \t]*<?(?:[a-z][\w+.-]*:|/))[ \t]*<?[^)\n>]+\.md(?:#[^)\n>]*)?>?\s*\)", re.I,
)
_LOCATOR = re.compile(r"(?<!\[)\[[^\[\]\n#]+\.[\w-]+#[^\[\]\n]+\](?!\]|\()")
_UNRESOLVED = re.compile(r"待核实|待裁决|尚有分歧|待复核|未(?:说明|注明)[^。\n]{0,20}优先")
_TAG = re.compile(r"[^\s#/]+(?:/[^\s#/]+)?")


def _archived_source(vault: Path, source: str) -> bool:
    """Accept only canonical Vault paths that resolve inside the original archive."""
    parts = source.split("/")
    if parts[:2] != ["raw", "sources"] or len(parts) < 3 or any(
        p in {"", ".", ".."} or ":" in p for p in parts
    ):
        return False
    try:
        root = vault.resolve() / "raw" / "sources"
        target = root.joinpath(*parts[2:]).resolve()
        return target.is_relative_to(root) and target.is_file()
    except (OSError, ValueError, RuntimeError):
        return False


def _aliases(meta: dict[str, Any]) -> list[str]:
    value = meta.get("aliases")
    if isinstance(value, str):
        return [value]
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _extra_schema_issues(meta: dict[str, Any], path: str, ptype: str, body: str) -> list[str]:
    issues = []
    folder = TYPE_FOLDERS.get(ptype)
    if folder and not path.startswith(folder + "/"):
        issues.append(f"type_path:{ptype} -> {folder}/")
    for key, value in meta.items():
        if isinstance(value, dict):
            issues.append(f"nested_dict:{key}")
        if isinstance(value, list) and any(isinstance(v, (list, dict)) for v in value):
            issues.append(f"nested_list:{key} -> use a flat list")
        if key in ("aliases", "tags", "sources") and (
            not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value)
        ):
            issues.append(f"invalid_list:{key} -> use a list of nonempty strings")
    tags = meta.get("tags")
    if isinstance(tags, list):
        for tag in tags:
            if isinstance(tag, str) and not _TAG.fullmatch(tag):
                issues.append(f"invalid_tag:{tag} -> 主题 or 领域/主题")
    for key in ("created", "updated"):
        if key not in meta:
            continue
        value = str(meta[key])
        try:
            valid = date.fromisoformat(value).isoformat() == value
        except ValueError:
            valid = False
        if not valid:
            issues.append(f"invalid_date:{key} -> YYYY-MM-DD")
    if HEADING_ANCHOR in body or HTML_START in body:
        try:
            # Already split the YAML above. Do not parse a leading body separator as a second header.
            body = parse_fenced_page("\n" + body).ai_zone
        except FenceSyntaxError as exc:
            issues.append(f"human_fence:{exc}")
            return issues
    prose = strip_code_spans(body)
    if _LOCAL_PAGE_LINK.search(prose):
        issues.append("relative_page_link -> use [[页面名]] or [[页面名|显示文本]]")
    if not ptype:
        ptype = next((key for key, prefix in TYPE_FOLDERS.items() if path.startswith(prefix + "/")), "")
    if ptype in ("synthesis", "comparison"):
        sources = meta.get("sources")
        if isinstance(sources, list) and len(sources) > 1 and meta.get("status") != "review":
            if _UNRESOLVED.search(prose):
                issues.append("possible_conflict -> check evidence for status: review")
        if "raw/sources/" in prose and not _LOCATOR.search(prose):
            issues.append("missing_locator -> cite [文件名#章节名] or [文件名#pN]")
    return issues


def _extract_embeds(text: str) -> list[str]:
    """Extract ![[EmbedTarget]] names outside code spans independently of regular wikilinks."""
    cleaned = strip_code_spans(text)
    results: list[str] = []
    seen: set[str] = set()
    for m in _EMBED_RE.finditer(cleaned):
        inner = m.group(1).strip()
        target = inner.split("|", 1)[0].split("#", 1)[0].strip()
        if target and target not in seen:
            seen.add(target)
            results.append(target)
    return results


def run_lint(vault: Path, check_duplicates: bool = False) -> dict[str, Any]:
    """Run deterministic health checks and long-term risk warnings across wiki/ and raw/sources/."""
    pages = iter_content_wiki_pages(vault)
    lookup: dict[str, str] = {}
    page_records: list[dict[str, Any]] = []
    by_path: dict[str, dict[str, Any]] = {}

    for page in pages:
        rel = rel_posix(page, vault)
        text = read_text_utf8(page)
        try:
            meta, body = parse_frontmatter(text)
        except (ValueError, OverflowError):
            # PyYAML can raise ValueError for impossible unquoted timestamps.
            meta, body = {}, text
        title = str(meta.get("title") or "").strip()
        aliases = _aliases(meta)
        for key in (page.stem, title, *aliases):
            k = key.strip().lower()
            if k and k not in lookup:
                lookup[k] = rel
        regular_links = extract_wikilinks(body, include_embeds=False)
        embeds = _extract_embeds(body)
        rec = {
            "path": rel,
            "stem": page.stem,
            "meta": meta,
            "body": body,
            "links": regular_links,
            "embeds": embeds,
        }
        page_records.append(rec)
        by_path[rel] = rec

    # Collect known media files so ![[img.png]] / [[img.png]] to wiki/media doesn't false-positive,
    # and track every live media file for orphan / size / captionless checks.
    media_names: set[str] = set()
    all_media_files: dict[str, Path] = {}
    media_dir = vault / "wiki" / "media"
    if media_dir.is_dir():
        for mf in sorted(media_dir.rglob("*")):
            if mf.is_file() and mf.name != ".gitkeep":
                media_names.add(mf.name.lower())
                media_names.add(rel_posix(mf, media_dir).lower())
                all_media_files[rel_posix(mf, vault)] = mf

    in_degree: dict[str, int] = {r["path"]: 0 for r in page_records}
    out_degree: dict[str, int] = {r["path"]: 0 for r in page_records}
    broken_wikilinks: list[dict[str, str]] = []
    broken_embeds: list[dict[str, str]] = []
    missing_frontmatter: list[dict[str, Any]] = []
    missing_source_files: list[dict[str, str]] = []
    schema_warnings: list[dict[str, Any]] = []
    synthesis_provenance_warnings: list[dict[str, Any]] = []
    referenced_sources: set[str] = set()
    referenced_media: set[str] = set()
    captionless_embeds: list[dict[str, str]] = []
    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"}

    for rec in page_records:
        src_path = rec["path"]
        meta = rec["meta"]
        missing = [f for f in REQUIRED_BASE_FIELDS if not str(meta.get(f) or "").strip()]
        ptype = str(meta.get("type") or "").strip().lower()
        status = str(meta.get("status") or "").strip().lower()
        sources_val = meta.get("sources")
        sources_norm: list[str] = []
        if isinstance(sources_val, list):
            sources_norm = [
                s.strip().replace("\\", "/") for s in sources_val if isinstance(s, str) and s.strip()
            ]

        invalid_sources = []
        if ptype != "query" and not sources_norm:
            missing.append("sources")
        for source in sources_norm:
            if ptype == "query" or _archived_source(vault, source):
                referenced_sources.add(source)
            else:
                invalid_sources.append(source)
                missing_source_files.append({"path": src_path, "missing_source": source})

        if missing:
            missing_frontmatter.append({"path": src_path, "missing_fields": missing})

        # Non-blocking strict schema audit
        warn_issues = _extra_schema_issues(meta, src_path, ptype, rec["body"])
        if not meta and rec["body"].startswith("---"):
            warn_issues.append("invalid_frontmatter -> check YAML and YYYY-MM-DD dates")
        if invalid_sources or "sources" in missing:
            warn_issues.append("sources -> use existing raw/sources/<file> paths")
        for sf in STRICT_SCHEMA_FIELDS:
            val = meta.get(sf)
            if val is None or val == "" or val == []:
                warn_issues.append(f"missing:{sf}")
        if ptype and ptype not in TYPE_FOLDERS:
            warn_issues.append(f"invalid_type:{ptype}")
        if status and status not in VALID_STATUSES:
            warn_issues.append(f"invalid_status:{status}")
        if warn_issues:
            schema_warnings.append({"path": src_path, "issues": warn_issues})

        linked_statuses: list[str] = []
        for target in rec["links"]:
            if target.startswith("raw/sources/"):
                found = _archived_source(vault, target)
                if not found and not target.lower().endswith(".md"):
                    found = _archived_source(vault, target + ".md")
                if not found:
                    broken_wikilinks.append({"source": src_path, "target": target})
                continue
            t_lower = target.strip().lower()
            t_stem = Path(target).stem.strip().lower()
            resolved = lookup.get(t_lower) or lookup.get(t_stem)
            if resolved:
                if resolved != src_path:
                    out_degree[src_path] += 1
                    in_degree[resolved] += 1
                    linked_statuses.append(str(by_path[resolved]["meta"].get("status") or "draft").strip().lower())
            elif t_lower not in media_names and Path(target).name.lower() not in media_names:
                broken_wikilinks.append({"source": src_path, "target": target})

        for emb_target in rec["embeds"]:
            e_lower = emb_target.strip().lower()
            e_name = Path(emb_target).name.lower()
            e_stem = Path(emb_target).stem.strip().lower()
            if e_lower not in media_names and e_name not in media_names and e_lower not in lookup and e_stem not in lookup:
                broken_embeds.append({"source": src_path, "target": emb_target})
            else:
                for mrel in all_media_files:
                    sub = mrel.removeprefix("wiki/media/").lower()
                    if e_lower == sub or e_name == Path(mrel).name.lower():
                        referenced_media.add(mrel)
                if Path(emb_target.strip()).suffix.lower() in image_exts:
                    lines = rec["body"].splitlines()
                    has_caption = False
                    for idx, ln in enumerate(lines):
                        if emb_target in ln:
                            ctx = " ".join(lines[max(0, idx - 3) : min(len(lines), idx + 4)])
                            ctx_clean = re.sub(r"!\[\[[^\]]+\]\]", "", ctx).strip()
                            if len(ctx_clean) >= 20:
                                has_caption = True
                                break
                    if not has_caption:
                        captionless_embeds.append({"path": src_path, "embed": emb_target})

        if ptype in ("synthesis", "comparison"):
            has_valid_primary = (
                bool(sources_norm) and not invalid_sources and len(sources_norm) == len(sources_val)
            )
            only_drafts = bool(linked_statuses) and all(st == "draft" for st in linked_statuses)
            if not has_valid_primary or only_drafts:
                synthesis_provenance_warnings.append({
                    "path": src_path,
                    "has_primary_source": has_valid_primary,
                    "only_draft_targets": only_drafts,
                    "linked_statuses": linked_statuses,
                })

    orphan_pages = [
        rec["path"]
        for rec in page_records
        if in_degree[rec["path"]] == 0 and out_degree[rec["path"]] == 0
    ]

    raw_sources_dir = vault / "raw" / "sources"
    unreferenced_raw_sources: list[str] = []
    if raw_sources_dir.is_dir():
        for raw_file in sorted(raw_sources_dir.rglob("*")):
            if raw_file.is_file() and raw_file.name != ".gitkeep":
                rel_raw = rel_posix(raw_file, vault)
                if rel_raw not in referenced_sources:
                    unreferenced_raw_sources.append(rel_raw)

    # Zero-cost normalized title/alias duplicate check across non-source pages
    non_source = [
        r for r in page_records
        if str(r["meta"].get("type") or "").strip().lower() != "source"
    ]
    key_to_pages: dict[str, list[str]] = defaultdict(list)
    for r in non_source:
        meta = r["meta"]
        aliases = _aliases(meta)
        for cand in (r["stem"], str(meta.get("title") or ""), *aliases):
            norm_k = "".join(ch for ch in cand.lower().strip() if ch.isalnum())
            if norm_k:
                key_to_pages[norm_k].append(r["path"])

    duplicate_concept_candidates: list[dict[str, Any]] = []
    seen_dup_pairs: set[tuple[str, str]] = set()
    for norm_k, paths in key_to_pages.items():
        uniq = sorted(set(paths))
        if len(uniq) >= 2:
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    pair = (uniq[i], uniq[j])
                    if pair not in seen_dup_pairs:
                        seen_dup_pairs.add(pair)
                        duplicate_concept_candidates.append({
                            "page_a": pair[0],
                            "page_b": pair[1],
                            "reason": "title_or_alias_collision",
                            "key": norm_k,
                        })

    if check_duplicates and len(non_source) >= 2:
        try:
            from search_engine import FastEmbedder

            emb = FastEmbedder(cache_dir=resolve_models_dir(vault))
            texts = [
                f"{r['meta'].get('title') or r['stem']} {r['meta'].get('summary') or ''}"
                for r in non_source
            ]
            vecs = emb.embed(texts)
            sims = vecs @ vecs.T
            for i in range(len(non_source)):
                for j in range(i + 1, len(non_source)):
                    cos = float(sims[i, j])
                    if cos >= 0.80:
                        pair_raw = sorted((non_source[i]["path"], non_source[j]["path"]))
                        pair = (pair_raw[0], pair_raw[1])
                        if pair not in seen_dup_pairs:
                            seen_dup_pairs.add(pair)
                            duplicate_concept_candidates.append({
                                "page_a": pair[0],
                                "page_b": pair[1],
                                "reason": "semantic_similarity",
                                "cosine": round(cos, 4),
                            })
        except Exception:
            pass

    # Check index.md staleness
    index_path = vault / "wiki" / "index.md"
    stale_index = False
    if not index_path.is_file():
        stale_index = True
    else:
        index_links = {
            Path(lnk).stem.strip().lower()
            for lnk in extract_wikilinks(read_text_utf8(index_path))
        }
        actual_stems = {rec["stem"].lower() for rec in page_records}
        if index_links != actual_stems:
            stale_index = True

    orphan_media = sorted(mrel for mrel in all_media_files if mrel not in referenced_media)
    oversized_media = [
        {"path": mrel, "size_kb": round(mf.stat().st_size / 1024.0, 2)}
        for mrel, mf in all_media_files.items()
        if mf.stat().st_size > 512 * 1024
    ]
    media_size_warnings = [
        {"path": mrel, "size_kb": round(mf.stat().st_size / 1024.0, 2)}
        for mrel, mf in all_media_files.items()
        if 300 * 1024 < mf.stat().st_size <= 512 * 1024
    ]

    issue_count = (
        len(broken_wikilinks)
        + len(broken_embeds)
        + len(orphan_pages)
        + len(missing_frontmatter)
        + len(missing_source_files)
        + len(unreferenced_raw_sources)
        + len(orphan_media)
        + len(oversized_media)
        + (1 if stale_index else 0)
    )

    return {
        "healthy": issue_count == 0,
        "issue_count": issue_count,
        "total_wiki_pages": len(page_records),
        "broken_wikilinks": broken_wikilinks,
        "broken_embeds": broken_embeds,
        "orphan_pages": orphan_pages,
        "orphan_media": orphan_media,
        "oversized_media": oversized_media,
        "media_size_warnings": media_size_warnings,
        "captionless_embeds": captionless_embeds,
        "missing_frontmatter": missing_frontmatter,
        "missing_source_files": missing_source_files,
        "unreferenced_raw_sources": unreferenced_raw_sources,
        "stale_index": stale_index,
        "schema_warnings": schema_warnings,
        "synthesis_provenance_warnings": synthesis_provenance_warnings,
        "duplicate_concept_candidates": duplicate_concept_candidates,
    }

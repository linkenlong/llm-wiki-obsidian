"""Safe cascade deletion for raw sources: 3-way matching, shared entity preservation, and dead wikilink cleanup."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from delete_recovery import DeleteJournal, deletion_lock, digest
from page_gateway import PageGateway, parse_fenced_page, split_frontmatter_exact
from search_engine import update_search_index
from vault_ops import (
    ConflictError,
    extract_wikilinks,
    iter_content_wiki_pages,
    load_manifest,
    resolve_runtime_dir,
    parse_frontmatter,
    read_text_utf8,
    rebuild_index,
    rel_posix,
    render_frontmatter,
    save_manifest,
    sha256_file,
    sha256_text,
)

_WIKILINK_TOKEN_RE = re.compile(r"\[\[([^\[\]\n]+)\]\]")


def _normalize_rel_source(vault: Path, source_path: str) -> str:
    vault_res = vault.resolve()
    raw_sources_root = (vault_res / "raw" / "sources").resolve()
    candidate = Path(source_path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        norm = source_path.strip().replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        if not norm or norm in (".", ".."):
            raise ValueError(f"安全拒绝：无效的源文件路径：{source_path}")
        if not norm.startswith("raw/sources/") and not norm.startswith("../"):
            maybe = (raw_sources_root / norm).resolve()
            if maybe.exists():
                resolved = maybe
            else:
                resolved = (vault_res / norm).resolve()
        else:
            resolved = (vault_res / norm).resolve()

    if not resolved.is_relative_to(raw_sources_root) or resolved == raw_sources_root:
        raise ValueError(f"安全拒绝：仅允许删除 raw/sources/ 内的源文件，越界路径：{source_path}")
    return rel_posix(resolved, vault_res)


def _clean_dead_wikilinks(body: str, dead_names: set[str]) -> tuple[str, int]:
    """Replace [[DeadTarget|Alias]] -> Alias and [[DeadTarget]] -> DeadTarget outside fenced code."""
    dead_lower = {name.lower() for name in dead_names}
    replacements = 0
    lines = body.splitlines(keepends=True)
    in_fence = False
    out_lines: list[str] = []

    def _replace_match(m: re.Match[str]) -> str:
        nonlocal replacements
        inner = m.group(1)
        if "|" in inner:
            target_part, alias_part = inner.split("|", 1)
        else:
            target_part, alias_part = inner, ""
        base = target_part.split("#", 1)[0].strip()
        stem = Path(base).stem.lower()
        if base.lower() in dead_lower or stem in dead_lower:
            replacements += 1
            return alias_part.strip() or base
        return m.group(0)

    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            out_lines.append(ln)
            continue
        if in_fence:
            out_lines.append(ln)
            continue
        out_lines.append(_WIKILINK_TOKEN_RE.sub(_replace_match, ln))

    return "".join(out_lines), replacements


def _find_extracted_caches(vault: Path, raw_rel: str, raw_sha: str | None) -> list[str]:
    extracted_dir = vault / "raw" / "extracted"
    if not extracted_dir.is_dir():
        return []
    matches: list[str] = []
    for ef in sorted(extracted_dir.glob("*.md")):
        meta, _ = parse_frontmatter(read_text_utf8(ef))
        sf = str(meta.get("source_file") or "").replace("\\", "/")
        esha = str(meta.get("sha256") or "")
        if sf == raw_rel or (raw_sha and esha == raw_sha):
            matches.append(rel_posix(ef, vault))
    return matches


def _collect_media_impact(
    vault: Path,
    raw_rel: str,
    delete_page_set: set[str],
    parsed_pages: list[tuple[Path, str, dict[str, Any], str]],
) -> tuple[list[str], list[str]]:
    media_dir = vault / "wiki" / "media"
    if not media_dir.is_dir():
        return [], []
    all_media = {
        rel_posix(mf, vault): mf
        for mf in sorted(media_dir.rglob("*"))
        if mf.is_file() and mf.name != ".gitkeep"
    }
    if not all_media:
        return [], []

    manifest = load_manifest(vault, strict=True)
    media_manifest = manifest.get("media") or {}
    refs_surviving: set[str] = set()
    refs_deleted: set[str] = set()

    for _, rel, _, body in parsed_pages:
        embeds = extract_wikilinks(body, include_embeds=True)
        for emb in embeds:
            emb_norm = emb.strip().replace("\\", "/")
            for mrel in all_media:
                sub = mrel.removeprefix("wiki/media/")
                if emb_norm.lower() == sub.lower() or Path(emb_norm).name.lower() == Path(mrel).name.lower():
                    if rel in delete_page_set:
                        refs_deleted.add(mrel)
                    else:
                        refs_surviving.add(mrel)

    media_to_delete: list[str] = []
    media_retained_shared: list[str] = []
    for mrel in sorted(all_media):
        info = media_manifest.get(mrel, {})
        m_sources = list(info.get("sources") or [])
        associated = (raw_rel in m_sources) or (mrel in refs_deleted)
        if not associated:
            continue
        remaining_sources = [s for s in m_sources if s != raw_rel]
        if mrel in refs_surviving or remaining_sources:
            media_retained_shared.append(mrel)
        else:
            media_to_delete.append(mrel)
    return media_to_delete, media_retained_shared


def plan_cascade_delete(vault: Path, source_path: str) -> dict[str, Any]:
    """Compute a non-mutating cascade deletion plan for a raw source."""
    plan, _ = _plan(vault, source_path)
    return plan


def _plan(vault: Path, source_path: str) -> tuple[dict[str, Any], dict[str, str | None]]:
    raw_rel = _normalize_rel_source(vault, source_path)
    raw_abs = vault / raw_rel
    raw_exists = raw_abs.is_file()
    raw_sha = sha256_file(raw_abs) if raw_exists else None
    versions = {raw_rel: raw_sha, "@manifest": digest(resolve_runtime_dir(vault, create=False) / "manifest.json"),
                "wiki/index.md": digest(vault / "wiki/index.md")}
    raw_stem = Path(raw_rel).stem.lower()

    pages = iter_content_wiki_pages(vault)
    pages_to_delete: list[dict[str, str]] = []
    protected_pages: list[str] = []
    pages_to_prune: list[dict[str, Any]] = []
    single_source_retained: list[str] = []
    dead_names: set[str] = set()

    # Pass 1: identify exclusive source summary pages vs shared concept/entity pages
    parsed_pages: list[tuple[Path, str, dict[str, Any], str]] = []
    for p in pages:
        rel = rel_posix(p, vault)
        versions[rel] = sha256_file(p)
        raw_txt = read_text_utf8(p)
        meta, body = parse_frontmatter(raw_txt)
        parsed_pages.append((p, rel, meta, body))

        sources_list = meta.get("sources")
        sources_norm = (
            [str(s).strip().replace("\\", "/") for s in sources_list if str(s).strip()]
            if isinstance(sources_list, list)
            else []
        )
        ptype = str(meta.get("type") or "").strip().lower()
        is_source_summary = ptype == "source" or rel.startswith("wiki/sources/")
        matches_by_source = raw_rel in sources_norm
        matches_by_stem = (is_source_summary and bool(meta) and "sources" not in meta
                           and p.stem.lower() == raw_stem)

        if is_source_summary and (matches_by_source or matches_by_stem):
            remaining = [s for s in sources_norm if s != raw_rel]
            if not remaining and parse_fenced_page(raw_txt).has_fence:
                protected_pages.append(rel)
                pages_to_prune.append({"path": rel, "removed_source": raw_rel, "remaining_sources": []})
            elif not remaining:
                pages_to_delete.append({"path": rel, "title": str(meta.get("title") or p.stem)})
                dead_names.add(p.stem)
                if meta.get("title"):
                    dead_names.add(str(meta["title"]).strip())
            else:
                pages_to_prune.append({
                    "path": rel,
                    "removed_source": raw_rel,
                    "remaining_sources": remaining,
                })
        elif matches_by_source:
            remaining = [s for s in sources_norm if s != raw_rel]
            pages_to_prune.append({
                "path": rel,
                "removed_source": raw_rel,
                "remaining_sources": remaining,
            })
            if not remaining:
                single_source_retained.append(rel)

    delete_path_set = {item["path"] for item in pages_to_delete}

    # Pass 2: scan surviving pages (AI zone only) for dead [[wikilinks]] pointing to pages_to_delete
    wikilink_cleanups: list[dict[str, Any]] = []
    if dead_names:
        for _, rel, _, body in parsed_pages:
            if rel in delete_path_set:
                continue
            if _clean_dead_wikilinks(body, dead_names)[1] == 0:
                continue
            parsed_page = parse_fenced_page(body, scheme="heading_eof")
            _, count = _clean_dead_wikilinks(parsed_page.ai_zone, dead_names)
            if count > 0:
                wikilink_cleanups.append({"path": rel, "cleaned_links": count})

    extracted_caches = _find_extracted_caches(vault, raw_rel, raw_sha)
    media_to_delete, media_retained_shared = _collect_media_impact(vault, raw_rel, delete_path_set, parsed_pages)

    for rel in extracted_caches + media_to_delete:
        versions[rel] = sha256_file(vault / rel)
    plan = {
        "apply": False,
        "target_source": raw_rel,
        "source_exists": raw_exists,
        "extracted_caches_to_delete": extracted_caches,
        "pages_to_delete": pages_to_delete,
        "protected_pages": protected_pages,
        "pages_to_prune_sources": pages_to_prune,
        "wikilink_cleanups": wikilink_cleanups,
        "single_source_retained_pages": single_source_retained,
        "media_to_delete": media_to_delete,
        "media_retained_shared": media_retained_shared,
    }
    plan["plan_hash"] = sha256_text(json.dumps([plan, versions], sort_keys=True))
    return plan, versions


def _rollback(vault: Path, journal: DeleteJournal) -> dict[str, Any]:
    data = journal.rollback()
    if data["search_started"]:
        try:
            update_search_index(vault, use_vector=False)
        except Exception as exc:
            raise ConflictError("文件已恢复，检索索引修复失败，请排除故障后重试 delete --recover") from exc
    journal.finish()
    return {"recovered": True, "target_source": data["source"]}


def recover_cascade_delete(vault: Path) -> dict[str, Any]:
    with deletion_lock(vault) as folder:
        journal = DeleteJournal(vault, folder)
        if not folder.exists() and folder.with_name("delete-finished").exists():
            return journal.cleanup_finished()
        return _rollback(vault, journal)


def apply_cascade_delete(
    vault: Path,
    source_path: str,
    use_vector: bool = True,
    *,
    expected_plan: str | None = None,
) -> dict[str, Any]:
    """Execute the cascade deletion plan safely and rebuild index + search DB."""
    with deletion_lock(vault) as folder:
        if folder.exists() or folder.with_name("delete-finished").exists() or (vault / ".delete-pending").exists():
            raise ConflictError("存在未完成的删除，请先执行 delete --recover")
        plan, versions = _plan(vault, source_path)
        if expected_plan is not None and expected_plan != plan["plan_hash"]:
            raise ConflictError("删除计划已变更，请重新预览并确认")
        if not plan["source_exists"]:
            raise ValueError("目标源文件不存在")
        journal = DeleteJournal(vault, folder)
        journal.begin(plan["target_source"])
        try:
            result = _execute(vault, plan, use_vector, journal, versions)
            journal.finish()
        except Exception:
            if folder.exists():
                _rollback(vault, journal)
            raise
        return result


def _execute(vault: Path, plan: dict[str, Any], use_vector: bool, journal: DeleteJournal,
             versions: dict[str, str | None]) -> dict[str, Any]:
    raw_rel = plan["target_source"]
    manifest = load_manifest(vault, strict=True)

    delete_path_set = {item["path"] for item in plan["pages_to_delete"]}
    prune_map = {item["path"]: item["remaining_sources"] for item in plan["pages_to_prune_sources"]}
    dead_names: set[str] = set()
    for item in plan["pages_to_delete"]:
        dead_names.add(Path(item["path"]).stem)
        dead_names.add(item["title"])

    # Pre-validate and prepare writes ONLY on actually-affected surviving pages BEFORE unlinking anything.
    gateway = PageGateway(scheme="heading_eof", lock_mode="yaml_canonical", violation_policy="reject")
    prepared_updates: list[tuple[Path, str, str, dict[str, Any], str]] = []
    for page in iter_content_wiki_pages(vault):
        rel = rel_posix(page, vault)
        if rel in delete_path_set:
            continue
        raw_txt = read_text_utf8(page)
        _, quick_meta, quick_body = split_frontmatter_exact(raw_txt)
        needs_prune = rel in prune_map
        maybe_dead = bool(dead_names) and _clean_dead_wikilinks(quick_body, dead_names)[1] > 0
        if not needs_prune and not maybe_dead:
            continue

        snap = gateway.read_page(page)
        _, meta, body = split_frontmatter_exact(snap.raw_text)
        parsed_body = parse_fenced_page(body, scheme="heading_eof")
        ai_part = parsed_body.ai_zone
        human_part = parsed_body.human_zone or ""

        changed = False
        if needs_prune:
            meta["sources"] = prune_map[rel]
            if rel in plan["protected_pages"]:
                meta["status"] = "review"
            changed = True
        if dead_names:
            new_ai, cleaned_n = _clean_dead_wikilinks(ai_part, dead_names)
            if cleaned_n > 0:
                ai_part = new_ai
                changed = True
        if changed:
            new_body = f"{ai_part}{human_part}" if human_part else ai_part
            prepared_updates.append((page, rel, snap.canonical_sha256, meta, new_body))

    def remove(rel: str) -> None:
        journal.prepare(rel, versions[rel], None)
        (vault / rel).unlink()

    deleted_pages = [item["path"] for item in plan["pages_to_delete"]]
    for rel in deleted_pages:
        remove(rel)

    # 2. Prune sources[] and clean dead wikilinks on surviving pages via PageGateway (protecting human fence)
    updated_pages: list[str] = []
    for page, rel, expected_sha, meta, new_body in prepared_updates:
        proposed = render_frontmatter(meta, new_body)
        journal.prepare(rel, versions[rel], sha256_text(proposed))
        gateway.write_page(
            page,
            proposed,
            expected_hash=expected_sha,
            allow_shrink=True,
        )
        updated_pages.append(rel)
        versions[rel] = sha256_text(proposed)

    # 3. Delete raw source, extracted cache, and exclusive media files (preserving shared media)
    deleted_files = [raw_rel, *plan["extracted_caches_to_delete"]]
    for rel in deleted_files:
        remove(rel)

    media_dir = vault / "wiki" / "media"
    deleted_media = plan["media_to_delete"]
    if deleted_media:
        # A newly added reference can turn an exclusive image into a shared one.
        surviving = {rel_posix(p, vault): sha256_file(p) for p in iter_content_wiki_pages(vault)}
        expected = {k: v for k, v in versions.items()
                    if k.startswith("wiki/") and k.lower().endswith(".md") and k != "wiki/index.md"
                    and k not in delete_path_set}
        if surviving != expected:
            raise ConflictError("知识页已变化，请重新检查共享媒体")
    for mrel in deleted_media:
        remove(mrel)
        parent = (vault / mrel).parent
        if parent != media_dir and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()

    # 4. Update manifest, index, and search index
    if raw_rel in manifest.get("sources", {}):
        del manifest["sources"][raw_rel]
    media_manifest = manifest.get("media") or {}
    for mrel in deleted_media:
        media_manifest.pop(mrel, None)
    for mrel in plan.get("media_retained_shared", []):
        if mrel in media_manifest:
            media_manifest[mrel]["sources"] = [s for s in media_manifest[mrel].get("sources", []) if s != raw_rel]
    if media_manifest:
        manifest["media"] = media_manifest
    def prepare_manifest(content: str) -> None:
        journal.prepare("@manifest", versions["@manifest"], sha256_text(content))

    save_manifest(vault, manifest, before_write=prepare_manifest)

    def prepare_index(content: str) -> None:
        journal.prepare("wiki/index.md", versions["wiki/index.md"], sha256_text(content))

    index_res = rebuild_index(vault, before_write=prepare_index)
    journal.mark_search()
    search_res = update_search_index(vault, use_vector=use_vector)

    return {
        **plan,
        "apply": True,
        "deleted_pages": deleted_pages,
        "updated_pages": updated_pages,
        "deleted_files": deleted_files,
        "deleted_media": deleted_media,
        "index": index_res,
        "search_index": search_res,
    }

"""Core Windows-native vault operations: atomic writes, frontmatter, manifest, index, log, and Git checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml

CONTROL_WIKI_FILES = frozenset({
    "PURPOSE.md",
    "SCHEMA.md",
    "index.md",
    "overview.md",
    "log.md",
    "review.md",
})

WIKI_TYPE_ORDER = [
    ("source", "来源摘要（Sources）", "wiki/sources"),
    ("concept", "概念与理论（Concepts）", "wiki/concepts"),
    ("entity", "实体与工具（Entities）", "wiki/entities"),
    ("synthesis", "综合分析（Synthesis）", "wiki/synthesis"),
    ("comparison", "横向对比（Comparisons）", "wiki/comparisons"),
    ("query", "沉淀问答（Queries）", "wiki/queries"),
]

_FENCED_CODE_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_WIKILINK_RE = re.compile(r"!?\[\[([^\[\]\n]+)\]\]")
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)


class ConflictError(RuntimeError):
    """Raised when an atomic write detects an external modification via SHA-256 mismatch."""


class VaultResolutionError(FileNotFoundError):
    """Raised when a valid Obsidian LLM Wiki vault root cannot be resolved (fail-closed)."""


def now_iso_local() -> str:
    """Return local ISO-8601 timestamp up to seconds."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today_str() -> str:
    """Return local YYYY-MM-DD date string."""
    return datetime.now().strftime("%Y-%m-%d")


def rel_posix(path: Path, root: Path) -> str:
    """Return POSIX-style relative path even on Windows."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.resolve().relative_to(root.resolve()).as_posix()


def sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 of UTF-8 text."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    """Stream-compute hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_RUNTIME_OVERRIDE: Path | None = None


def is_valid_vault_root(candidate: Path) -> bool:
    """Return True if candidate is a valid Vault root (strictly requires wiki/SCHEMA.md)."""
    return (candidate / "wiki" / "SCHEMA.md").is_file()


def _load_vault_pointer(base: Path) -> dict[str, Any] | None:
    """Read optional .wiki-vault.json pointer file if present under base."""
    ptr = base / ".wiki-vault.json"
    if not ptr.is_file():
        return None
    try:
        data = json.loads(ptr.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError) as exc:
        raise VaultResolutionError(f"指针文件解析失败（{ptr}）：{exc}") from exc


def _resolve_pointer_entry(base: Path) -> tuple[Path, dict[str, Any]] | None:
    """Read and resolve .wiki-vault.json under base, returning (resolved_vault, cfg)."""
    cfg = _load_vault_pointer(base)
    if not cfg or not cfg.get("vault_path"):
        return None
    raw_vp = Path(str(cfg["vault_path"])).expanduser()
    vp = (base / raw_vp).resolve() if not raw_vp.is_absolute() else raw_vp.resolve()
    return vp, cfg


def resolve_vault_root(
    cli_vault: str | None = None,
    *,
    start: Path | None = None,
    engine_root: Path | None = None,
) -> Path:
    """Resolve Vault root fail-closed: --vault > WIKI_VAULT > .wiki-vault.json (CWD/ancestors) > CWD upward > engine .wiki-vault.json."""
    if cli_vault:
        p = Path(cli_vault).expanduser().resolve()
        if not is_valid_vault_root(p):
            raise VaultResolutionError(f"--vault 指定路径不是合法知识库（缺少 wiki/SCHEMA.md）：{p}")
        return p

    env_vault = os.environ.get("WIKI_VAULT", "").strip()
    if env_vault:
        p = Path(env_vault).expanduser().resolve()
        if not is_valid_vault_root(p):
            raise VaultResolutionError(f"WIKI_VAULT 指定路径不是合法知识库（缺少 wiki/SCHEMA.md）：{p}")
        return p

    cur = (start or Path.cwd()).resolve()
    if cur.is_file():
        cur = cur.parent

    # Explicit .wiki-vault.json in CWD or its ancestors takes precedence over any legacy/backup wiki/ folder
    for base in (cur, *cur.parents):
        entry = _resolve_pointer_entry(base)
        if entry is not None:
            vp, _ = entry
            if not is_valid_vault_root(vp):
                raise VaultResolutionError(f".wiki-vault.json 指向无效知识库（缺少 wiki/SCHEMA.md）：{vp}")
            return vp

    for candidate in (cur, *cur.parents):
        if is_valid_vault_root(candidate):
            return candidate

    eng_bases = (
        [engine_root.resolve()]
        if engine_root is not None
        else [
            Path(__file__).resolve().parent.parent,
            Path(__file__).resolve().parent.parent.parent,
        ]
    )
    for eng_base in eng_bases:
        entry = _resolve_pointer_entry(eng_base)
        if entry is not None:
            vp, _ = entry
            if not is_valid_vault_root(vp):
                raise VaultResolutionError(f".wiki-vault.json 指向无效知识库（缺少 wiki/SCHEMA.md）：{vp}")
            return vp

    raise VaultResolutionError(
        f"无法从 {cur} 定位合法知识库（fail-closed：缺少 wiki/SCHEMA.md）。请传 --vault <Vault路径> 或设置 WIKI_VAULT。"
    )


def find_vault_root(start: Path | None = None) -> Path:
    """Resolve the vault root containing wiki/SCHEMA.md (fail-closed wrapper)."""
    return resolve_vault_root(start=start)


def read_text_utf8(path: Path) -> str:
    """Read UTF-8 text with fallback for legacy Chinese encodings."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def write_text_atomic(
    path: Path,
    content: str,
    expected_sha256: str | None = None,
) -> str:
    """Atomically write UTF-8 text via a same-directory temp file + os.replace.

    If expected_sha256 is provided, verifies the existing file's SHA-256 before
    replacing it so concurrent Obsidian edits are never silently overwritten.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if expected_sha256 is not None:
        if not path.exists():
            raise ConflictError(f"目标文件已不存在，无法验证预期哈希：{path}")
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise ConflictError(
                f"检测到并发修改冲突（{path.name}）：预期 {expected_sha256[:12]}，实际 {actual[:12]}。"
            )

    encoded = content.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".md", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return sha256_bytes(encoded)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split YAML frontmatter and body. Returns ({}, text) if no valid frontmatter exists."""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw_yaml = m.group(1)
    body = text[m.end():]
    try:
        loaded = yaml.safe_load(raw_yaml)
    except yaml.YAMLError:
        return {}, text
    if not isinstance(loaded, dict):
        return {}, text
    return loaded, body


def render_frontmatter(meta: dict[str, Any], body: str) -> str:
    """Serialize YAML frontmatter and Markdown body cleanly with UTF-8 Unicode preserved."""
    dumped = yaml.safe_dump(
        meta,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=120,
    ).strip()
    clean_body = body.lstrip("\r\n")
    return f"---\n{dumped}\n---\n\n{clean_body}" if clean_body else f"---\n{dumped}\n---\n"


def strip_code_spans(text: str) -> str:
    """Remove fenced and inline code spans before scanning links."""
    no_fence = _FENCED_CODE_RE.sub("", text)
    return _INLINE_CODE_RE.sub("", no_fence)


def extract_wikilinks(text: str, include_embeds: bool = False) -> list[str]:
    """Extract Obsidian [[Target]] names, stripping |alias and #heading, ignoring code blocks."""
    cleaned = strip_code_spans(text)
    results: list[str] = []
    seen: set[str] = set()
    for m in _WIKILINK_RE.finditer(cleaned):
        full = m.group(0)
        if not include_embeds and full.startswith("!"):
            continue
        inner = m.group(1).strip()
        target = inner.split("|", 1)[0].split("#", 1)[0].strip()
        if target and target not in seen:
            seen.add(target)
            results.append(target)
    return results


def is_content_wiki_page(path: Path, vault: Path) -> bool:
    """Return True if path is a knowledge content Markdown page under wiki/."""
    if path.suffix.lower() != ".md":
        return False
    try:
        rel = path.resolve().relative_to((vault / "wiki").resolve())
    except ValueError:
        return False
    if len(rel.parts) == 1 and rel.name in CONTROL_WIKI_FILES:
        return False
    return True


def scan_content_wiki_entries(vault: Path) -> list[tuple[Path, str, int, int]]:
    """Scan content Markdown pages under wiki/ in a single os.scandir pass.

    Returns deterministically sorted tuples of (resolved_path, rel_posix, mtime_ns, size).
    """
    wiki_dir = vault.resolve() / "wiki"
    if not wiki_dir.is_dir():
        return []

    entries: list[tuple[Path, str, int, int]] = []
    stack: list[tuple[Path, str]] = [(wiki_dir, "wiki")]
    while stack:
        cur_dir, prefix = stack.pop()
        is_root_wiki = prefix == "wiki"
        with os.scandir(cur_dir) as it:
            for entry in it:
                name = entry.name
                if entry.is_dir(follow_symlinks=False):
                    stack.append((Path(entry.path), f"{prefix}/{name}"))
                    continue
                if not name.lower().endswith(".md"):
                    continue
                if is_root_wiki and name in CONTROL_WIKI_FILES:
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                st = entry.stat(follow_symlinks=False)
                entries.append((Path(entry.path), f"{prefix}/{name}", int(st.st_mtime_ns), int(st.st_size)))

    entries.sort(key=lambda item: item[1])
    return entries


def iter_content_wiki_pages(vault: Path) -> list[Path]:
    """List all content Markdown pages under wiki/ sorted deterministically."""
    return [page for page, _, _, _ in scan_content_wiki_entries(vault)]


def set_runtime_dir_override(runtime_dir: Path | None) -> None:
    """Set process-level runtime directory override (used by CLI --runtime-dir)."""
    global _RUNTIME_OVERRIDE
    _RUNTIME_OVERRIDE = runtime_dir.expanduser().resolve() if runtime_dir is not None else None


def _matching_pointer_config(vault: Path) -> tuple[Path, dict[str, Any]] | None:
    """Return (base_dir, cfg) only if a .wiki-vault.json pointer explicitly targets `vault`."""
    vault_res = vault.resolve()
    cwd_res = Path.cwd().resolve()
    seen: set[Path] = set()
    candidates = [
        cwd_res,
        *cwd_res.parents,
        Path(__file__).resolve().parent.parent,
        Path(__file__).resolve().parent.parent.parent,
        vault_res,
        *vault_res.parents,
    ]
    for base in candidates:
        if base in seen:
            continue
        seen.add(base)
        entry = _resolve_pointer_entry(base)
        if entry is not None:
            vp, cfg = entry
            if vp == vault_res:
                return base, cfg
    return None


def resolve_runtime_dir(vault: Path, cli_runtime: str | None = None, *, create: bool = True) -> Path:
    """Resolve runtime directory without polluting pure Vault when externalized.

    Priority: cli_runtime > process override > WIKI_RUNTIME_DIR > matching .wiki-vault.json["runtime_dir"] > vault/.wiki-runtime.
    """
    if cli_runtime:
        rt = Path(cli_runtime).expanduser().resolve()
    elif _RUNTIME_OVERRIDE is not None:
        rt = _RUNTIME_OVERRIDE
    else:
        env_rt = os.environ.get("WIKI_RUNTIME_DIR", "").strip()
        if env_rt:
            rt = Path(env_rt).expanduser().resolve()
        else:
            rt = None
            matched = _matching_pointer_config(vault)
            if matched is not None:
                base, cfg = matched
                if cfg.get("runtime_dir"):
                    raw_rt = Path(str(cfg["runtime_dir"])).expanduser()
                    rt = (base / raw_rt).resolve() if not raw_rt.is_absolute() else raw_rt.resolve()
            if rt is None:
                rt = vault.resolve() / ".wiki-runtime"
    if create:
        rt.mkdir(parents=True, exist_ok=True)
    return rt


def resolve_models_dir(vault: Path, runtime_dir: Path | None = None) -> Path:
    """Resolve embedding model cache directory.

    Priority: WIKI_MODELS_DIR > matching .wiki-vault.json["models_dir"] > existing vault/.wiki-runtime/models
    > (%LOCALAPPDATA%/llm-wiki/models if runtime is externalized) > <runtime_dir>/models.
    """
    env_m = os.environ.get("WIKI_MODELS_DIR", "").strip()
    if env_m:
        mp = Path(env_m).expanduser().resolve()
        mp.mkdir(parents=True, exist_ok=True)
        return mp

    matched = _matching_pointer_config(vault)
    if matched is not None:
        base, cfg = matched
        if cfg.get("models_dir"):
            raw_mp = Path(str(cfg["models_dir"])).expanduser()
            mp = (base / raw_mp).resolve() if not raw_mp.is_absolute() else raw_mp.resolve()
            mp.mkdir(parents=True, exist_ok=True)
            return mp

    legacy_models = vault.resolve() / ".wiki-runtime" / "models"
    if legacy_models.is_dir():
        return legacy_models

    rt = runtime_dir or resolve_runtime_dir(vault)
    is_external_runtime = rt.resolve() != (vault.resolve() / ".wiki-runtime")
    if is_external_runtime:
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            mp = Path(local_app) / "llm-wiki" / "models"
            mp.mkdir(parents=True, exist_ok=True)
            return mp
    mp = rt / "models"
    mp.mkdir(parents=True, exist_ok=True)
    return mp


def _runtime_dir(vault: Path) -> Path:
    return resolve_runtime_dir(vault)


def manifest_path(vault: Path) -> Path:
    """Return path to .wiki-runtime/manifest.json."""
    return _runtime_dir(vault) / "manifest.json"


def load_manifest(vault: Path, *, strict: bool = False) -> dict[str, Any]:
    """Load runtime manifest or return initialized defaults."""
    p = resolve_runtime_dir(vault, create=False) / "manifest.json"
    if not p.is_file():
        return {
            "version": 1,
            "ingest_count": 0,
            "sources": {},
        }
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if strict and any(not isinstance(data.get(k, {}), dict) for k in ("sources", "media")):
                raise ConflictError("来源或媒体清单格式错误，请检查 manifest.json")
            data.setdefault("version", 1)
            data.setdefault("ingest_count", 0)
            data.setdefault("sources", {})
            return data
    except (OSError, ValueError) as exc:
        if strict:
            raise ConflictError("无法读取 manifest.json，请先修复清单") from exc
    if strict:
        raise ConflictError("manifest.json 必须是对象")
    return {"version": 1, "ingest_count": 0, "sources": {}}


def save_manifest(vault: Path, data: dict[str, Any], *, before_write: Callable[[str], None] | None = None) -> None:
    """Atomically save .wiki-runtime/manifest.json."""
    p = manifest_path(vault)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if before_write is not None:
        before_write(text)
    write_text_atomic(p, text)


def get_calibration_status(vault: Path) -> dict[str, Any]:
    """Return current ingest calibration status (first 3 ingests require confirmation)."""
    manifest = load_manifest(vault)
    count = int(manifest.get("ingest_count", 0))
    return {
        "ingest_count": count,
        "calibration_limit": 3,
        "calibration_mode": count < 3,
        "remaining_calibration_ingests": max(0, 3 - count),
    }


def _unique_destination(dest: Path) -> Path:
    """Ensure destination path does not collide with an existing different file."""
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    idx = 2
    while True:
        candidate = dest.with_name(f"{stem}_{idx}{suffix}")
        if not candidate.exists():
            return candidate
        idx += 1


def list_inbox_files(vault: Path) -> list[Path]:
    """List actionable files currently in inbox/ (ignoring .gitkeep)."""
    inbox = vault / "inbox"
    if not inbox.is_dir():
        return []
    files = [
        p for p in inbox.rglob("*")
        if p.is_file() and p.name != ".gitkeep" and not p.name.startswith("~$")
    ]
    files.sort(key=lambda p: rel_posix(p, vault))
    return files


def archive_inbox(
    vault: Path,
    target_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Move files from inbox/ into raw/sources/ with SHA-256 deduplication."""
    inbox = vault / "inbox"
    raw_sources = vault / "raw" / "sources"
    raw_sources.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(vault)
    sources_map: dict[str, Any] = manifest.setdefault("sources", {})

    existing_hashes: dict[str, str] = {}
    for rel_path, info in sources_map.items():
        digest = info.get("sha256")
        if digest and (vault / rel_path).is_file():
            existing_hashes[digest] = rel_path

    # Disk SHA-256 fallback scan so rebuilt .wiki-runtime/manifest.json never breaks dedup
    for rf in sorted(raw_sources.rglob("*")):
        if not rf.is_file() or rf.name == ".gitkeep":
            continue
        rel_rf = rel_posix(rf, vault)
        entry = sources_map.get(rel_rf)
        digest = entry.get("sha256") if isinstance(entry, dict) else None
        if not digest:
            digest = sha256_file(rf)
            sources_map[rel_rf] = {
                "sha256": digest,
                "size_bytes": rf.stat().st_size,
                "archived_at": now_iso_local(),
                "original_name": rf.name,
            }
        existing_hashes.setdefault(digest, rel_rf)

    candidates = (
        [p.resolve() for p in target_files]
        if target_files is not None
        else list_inbox_files(vault)
    )

    vault_res = vault.resolve()
    archived: list[dict[str, Any]] = []
    skipped_duplicates: list[dict[str, Any]] = []
    rel_updates_by_sha: dict[str, str] = {}
    rel_updates_by_old: dict[str, str] = {}

    for src in candidates:
        if not src.is_file():
            continue
        if not src.resolve().is_relative_to(vault_res):
            raise ValueError(f"安全拒绝：待归档文件必须位于 Vault 目录内（请先放入 inbox/）：{src}")
        old_rel = rel_posix(src, vault)
        digest = sha256_file(src)
        if digest in existing_hashes:
            skipped_duplicates.append({
                "inbox_path": old_rel,
                "existing_raw_path": existing_hashes[digest],
                "sha256": digest,
            })
            continue

        try:
            rel_inside_inbox = src.resolve().relative_to(inbox.resolve())
        except ValueError:
            rel_inside_inbox = Path(src.name)

        dest = _unique_destination(raw_sources / rel_inside_inbox)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))

        rel_dest = rel_posix(dest, vault)
        rel_updates_by_sha[digest] = rel_dest
        rel_updates_by_old[old_rel] = rel_dest
        sources_map[rel_dest] = {
            "sha256": digest,
            "size_bytes": dest.stat().st_size,
            "archived_at": now_iso_local(),
            "original_name": src.name,
        }
        existing_hashes[digest] = rel_dest
        archived.append({
            "raw_path": rel_dest,
            "sha256": digest,
            "size_bytes": dest.stat().st_size,
        })

    updated_extracted_caches: list[str] = []
    extracted_dir = vault / "raw" / "extracted"
    if (rel_updates_by_sha or rel_updates_by_old) and extracted_dir.is_dir():
        for ef in sorted(extracted_dir.glob("*.md")):
            raw_ext = read_text_utf8(ef)
            ext_meta, ext_body = parse_frontmatter(raw_ext)
            if not ext_meta:
                continue
            ext_sha = str(ext_meta.get("sha256") or "")
            ext_src = str(ext_meta.get("source_file") or "").replace("\\", "/")
            new_src = rel_updates_by_sha.get(ext_sha) or rel_updates_by_old.get(ext_src)
            if new_src and ext_src != new_src:
                ext_meta["source_file"] = new_src
                write_text_atomic(ef, render_frontmatter(ext_meta, ext_body))
                updated_extracted_caches.append(rel_posix(ef, vault))

    save_manifest(vault, manifest)
    return {
        "archived": archived,
        "skipped_duplicates": skipped_duplicates,
        "updated_extracted_caches": updated_extracted_caches,
        "remaining_inbox": [rel_posix(p, vault) for p in list_inbox_files(vault)],
    }


def _infer_page_type(path: Path, meta: dict[str, Any], vault: Path) -> str:
    declared = str(meta.get("type", "")).strip().lower()
    if declared in {t for t, _, _ in WIKI_TYPE_ORDER}:
        return declared
    rel = rel_posix(path, vault)
    for type_key, _, folder in WIKI_TYPE_ORDER:
        if rel.startswith(folder + "/"):
            return type_key
    return "other"


def rebuild_index(vault: Path, *, before_write: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Deterministically rebuild wiki/index.md from all content pages under wiki/."""
    pages = iter_content_wiki_pages(vault)
    grouped: dict[str, list[dict[str, str]]] = {t: [] for t, _, _ in WIKI_TYPE_ORDER}
    grouped["other"] = []

    for page in pages:
        text = read_text_utf8(page)
        meta, _ = parse_frontmatter(text)
        ptype = _infer_page_type(page, meta, vault)
        title = str(meta.get("title") or page.stem).strip()
        summary = str(meta.get("summary") or "").strip().replace("\n", " ")
        status = str(meta.get("status") or "draft").strip()
        updated = str(meta.get("updated") or "").strip()
        grouped.setdefault(ptype, []).append({
            "stem": page.stem,
            "title": title,
            "summary": summary,
            "status": status,
            "updated": updated,
            "rel_path": rel_posix(page, vault),
        })

    lines = [
        "# 知识库索引（Index）",
        "",
        "> 本文件由 `engine/scripts/vault_ops.py` 自动确定性重建，请勿手动大段改写，也不要让 Agent 全量重写。",
        f"> 最后重建：{now_iso_local()} ｜ 总页面数：{len(pages)}",
        "",
    ]

    if not pages:
        lines.append("_知识库尚无正文页面。请先将资料放入 `inbox/` 并对 Agent 说「处理 inbox」。_")
    else:
        sections = list(WIKI_TYPE_ORDER) + [("other", "其他页面（Other）", "wiki")]
        for type_key, heading, _ in sections:
            items = grouped.get(type_key, [])
            if not items:
                continue
            items.sort(key=lambda item: item["title"].lower())
            lines.append(f"## {heading}（{len(items)}）")
            lines.append("")
            for item in items:
                link = f"[[{item['stem']}]]" if item["stem"] == item["title"] else f"[[{item['stem']}|{item['title']}]]"
                meta_bits = [bit for bit in (item["status"], item["updated"]) if bit]
                meta_str = f" `{' · '.join(meta_bits)}`" if meta_str_flag(meta_bits) else ""
                summary_str = f" — {item['summary']}" if item["summary"] else ""
                lines.append(f"- {link}{meta_str}{summary_str}")
            lines.append("")

    content = "\n".join(lines).rstrip() + "\n"
    index_path = vault / "wiki" / "index.md"
    if index_path.is_file():
        existing_content = read_text_utf8(index_path)
        norm_new = re.sub(r"^> 最后重建：.*$", "> 最后重建：<TS>", content, flags=re.MULTILINE)
        norm_old = re.sub(r"^> 最后重建：.*$", "> 最后重建：<TS>", existing_content, flags=re.MULTILINE)
        if norm_new == norm_old:
            return {
                "index_path": rel_posix(index_path, vault),
                "total_pages": len(pages),
                "counts": {k: len(v) for k, v in grouped.items() if v},
                "sha256": sha256_text(existing_content),
                "unchanged": True,
            }
    if before_write is not None:
        before_write(content)
    new_sha = write_text_atomic(index_path, content)
    return {
        "index_path": rel_posix(index_path, vault),
        "total_pages": len(pages),
        "counts": {k: len(v) for k, v in grouped.items() if v},
        "sha256": new_sha,
        "unchanged": False,
    }


def meta_str_flag(bits: list[str]) -> bool:
    return bool(bits)


def append_log(
    vault: Path,
    action: str,
    summary: str,
    files: list[str] | None = None,
) -> dict[str, Any]:
    """Prepend an operation record to wiki/log.md (newest first) and update ingest_count."""
    log_path = vault / "wiki" / "log.md"
    ts = now_iso_local()
    entry_lines = [f"### [{ts}] {action.upper()} — {summary}"]
    if files:
        for f in files:
            entry_lines.append(f"- `{f}`")
    entry_block = "\n".join(entry_lines)

    if log_path.is_file():
        existing = read_text_utf8(log_path)
    else:
        existing = "# 操作日志（Log）\n\n## 操作记录\n\n"

    marker = "## 操作记录"
    placeholder = "- （尚未产生操作记录）"
    cleaned = existing.replace(placeholder + "\n", "").replace(placeholder, "")
    if marker in cleaned:
        before, after = cleaned.split(marker, 1)
        new_content = f"{before}{marker}\n\n{entry_block}\n\n{after.lstrip()}".rstrip() + "\n"
    else:
        new_content = f"{cleaned.rstrip()}\n\n{marker}\n\n{entry_block}\n"

    write_text_atomic(log_path, new_content)

    manifest = load_manifest(vault)
    if action.lower() == "ingest":
        manifest["ingest_count"] = int(manifest.get("ingest_count", 0)) + 1
        save_manifest(vault, manifest)

    return {
        "log_path": rel_posix(log_path, vault),
        "timestamp": ts,
        "action": action,
        "ingest_count": int(manifest.get("ingest_count", 0)),
        "calibration_mode": int(manifest.get("ingest_count", 0)) < 3,
    }


def git_checkpoint(vault: Path, message: str | None = None) -> dict[str, Any]:
    """Create a Git commit checkpoint scoped strictly to managed paths inside Vault."""
    vault_res = vault.resolve()
    top_proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(vault_res),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if top_proc.returncode != 0:
        return {"committed": False, "reason": "未检测到 .git 仓库（Vault 未初始化 Git）。"}

    repo_root = Path(top_proc.stdout.strip()).resolve()
    try:
        rel_vault = vault_res.relative_to(repo_root)
    except ValueError:
        return {"committed": False, "reason": "Vault 路径与 Git 仓库根不匹配，拒绝越界提交。"}

    layout = "dual_repo" if rel_vault.as_posix() == "." else "monorepo_subdir"
    if layout == "monorepo_subdir":
        has_marker = (repo_root / ".wiki-monorepo").is_file()
        tracked_wiki = subprocess.run(
            ["git", "ls-files", "--", f"{rel_vault.as_posix()}/wiki"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()
        if not has_marker and not tracked_wiki:
            return {
                "committed": False,
                "reason": (
                    f"Vault（{vault_res}）自身未初始化 .git，且祖先仓库（{repo_root}）未声明 monorepo；"
                    "为防误提交到无关父仓库已拒绝操作。"
                ),
            }

    managed_paths: list[str] = []
    for sub in ("wiki", "raw", "AGENTS.md"):
        cand = vault_res / sub
        if cand.exists():
            managed_paths.append(cand.relative_to(repo_root).as_posix())
    if not managed_paths:
        return {"committed": False, "reason": "未找到受管知识库路径，跳过检查点提交。"}

    status_proc = subprocess.run(
        ["git", "status", "--porcelain", "--", *managed_paths],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if status_proc.returncode != 0:
        return {"committed": False, "reason": status_proc.stderr.strip()}
    if not status_proc.stdout.strip():
        return {
            "committed": False,
            "reason": "受管知识库路径无变更，跳过检查点提交。",
            "layout": layout,
            "repo_root": str(repo_root),
        }

    add_proc = subprocess.run(
        ["git", "add", "-A", "--", *managed_paths],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if add_proc.returncode != 0:
        return {"committed": False, "reason": add_proc.stderr.strip()}

    commit_msg = message or f"wiki: checkpoint {now_iso_local()}"
    cmd = ["git"]
    name_check = subprocess.run(["git", "config", "user.name"], cwd=str(repo_root), capture_output=True, text=True)
    email_check = subprocess.run(["git", "config", "user.email"], cwd=str(repo_root), capture_output=True, text=True)
    if not name_check.stdout.strip() or not email_check.stdout.strip():
        cmd.extend(["-c", "user.name=Wiki Agent", "-c", "user.email=wiki-agent@local"])
    cmd.extend(["commit", "-m", commit_msg, "--", *managed_paths])

    commit_proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if commit_proc.returncode != 0:
        return {"committed": False, "reason": commit_proc.stderr.strip() or commit_proc.stdout.strip()}

    rev_proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return {
        "committed": True,
        "commit_sha": rev_proc.stdout.strip(),
        "message": commit_msg,
        "layout": layout,
        "repo_root": str(repo_root),
        "scoped_paths": managed_paths,
    }

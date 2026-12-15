"""Unified CLI entry point for the pure-Python Obsidian LLM Wiki engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure sibling script imports work regardless of current working directory
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cascade_delete import apply_cascade_delete, plan_cascade_delete, recover_cascade_delete
from graph_engine import build_graph, compute_insights, get_node_neighbors
from ingest_extract import extract_file
from lint_engine import run_lint
from media_manager import persist_image_file, persist_pdf_figure
from page_gateway import FenceError, PageGateway
from search_engine import hybrid_search, update_search_index
from vault_ops import (
    ConflictError,
    VaultResolutionError,
    append_log,
    archive_inbox,
    get_calibration_status,
    git_checkpoint,
    iter_content_wiki_pages,
    list_inbox_files,
    rebuild_index,
    rel_posix,
    resolve_vault_root,
    set_runtime_dir_override,
)
from verify_engine import two_stage_verify_search


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _emit(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if isinstance(data, dict):
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(str(data))


def _resolve_vault(vault_arg: str | None) -> Path:
    return resolve_vault_root(cli_vault=vault_arg)


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="wiki_cli.py",
        description="Windows-native pure-Python CLI for Obsidian + Agent LLM Wiki",
    )
    parser.add_argument("--vault", help="Vault root path (auto-detected if omitted; fail-closed)")
    parser.add_argument("--runtime-dir", help="External runtime dir (overrides WIKI_RUNTIME_DIR / .wiki-runtime)")
    sub = parser.add_subparsers(dest="command", required=True)

    # status
    p_status = sub.add_parser("status", help="Show vault, inbox, and calibration status")
    p_status.add_argument("--json", action="store_true", help="JSON output")

    # extract
    p_ext = sub.add_parser("extract", help="Extract files (default: all inbox/ files)")
    p_ext.add_argument("files", nargs="*", help="Specific file paths to extract")
    p_ext.add_argument("--pdf-backend", choices=("auto", "pymupdf", "mineru"), default="auto")
    p_ext.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR fallback")
    p_ext.add_argument("--render-pages", help="Comma-separated 1-based PDF pages to render as PNG (e.g. 2,5)")
    p_ext.add_argument("--force", action="store_true", help="Ignore raw/extracted cache")
    p_ext.add_argument("--json", action="store_true", help="JSON output")

    # archive
    p_arch = sub.add_parser("archive", help="Archive inbox/ files into raw/sources/ with SHA-256 dedup")
    p_arch.add_argument("files", nargs="*", help="Specific files to archive (default: all inbox/)")
    p_arch.add_argument("--json", action="store_true", help="JSON output")

    # index
    p_idx = sub.add_parser("index", help="Rebuild wiki/index.md and update FTS5 + fastembed search index")
    p_idx.add_argument("--no-vector", action="store_true", help="Skip fastembed vector generation")
    p_idx.add_argument("--rebuild-search", action="store_true", help="Rebuild search DB from scratch")
    p_idx.add_argument("--model", help="Override fastembed embedding model")
    p_idx.add_argument("--json", action="store_true", help="JSON output")

    # search
    p_srch = sub.add_parser("search", help="Run local hybrid search (FTS5 + fastembed + 4-signal graph)")
    p_srch.add_argument("query", help="Search query")
    p_srch.add_argument("--top-k", type=int, default=8)
    p_srch.add_argument("--max-chars", type=int, default=4000)
    p_srch.add_argument("--scope", choices=("wiki", "extracted", "all"), default="wiki")
    p_srch.add_argument("--model", help="Override fastembed embedding model")
    p_srch.add_argument("--no-vector", action="store_true")
    p_srch.add_argument("--no-graph", action="store_true")
    p_srch.add_argument("--verify", choices=("off", "auto", "always"), default="off", help="Two-stage source verification mode")
    p_srch.add_argument("--record-review", action="store_true", help="Record detected conflicts to wiki/review.md")
    p_srch.add_argument("--json", action="store_true", help="JSON output")

    # verify (shortcut for two-stage strict source verification)
    p_ver = sub.add_parser("verify", help="Run two-stage strict source verification on a query")
    p_ver.add_argument("query", help="Question or claim to verify against raw/extracted")
    p_ver.add_argument("--top-k", type=int, default=6)
    p_ver.add_argument("--max-chars", type=int, default=4000)
    p_ver.add_argument("--model", help="Override fastembed embedding model")
    p_ver.add_argument("--no-vector", action="store_true")
    p_ver.add_argument("--record-review", action="store_true")
    p_ver.add_argument("--json", action="store_true")

    # page (fenced human-AI co-editing gateway)
    p_page = sub.add_parser("page", help="Safe fenced read/write gateway for wiki pages")
    page_sub = p_page.add_subparsers(dest="page_cmd", required=True)
    p_pg_read = page_sub.add_parser("read", help="Read page with fence split and hashes")
    p_pg_read.add_argument("page_path", help="Relative path inside vault (e.g. wiki/concepts/foo.md)")
    p_pg_read.add_argument("--json", action="store_true")
    p_pg_write = page_sub.add_parser("write", help="Atomically write page through fence & concurrency lock")
    p_pg_write.add_argument("page_path", help="Relative path inside vault (e.g. wiki/concepts/foo.md)")
    p_pg_write.add_argument("--file", help="Read proposed Markdown content from UTF-8 file")
    p_pg_write.add_argument("--stdin", action="store_true", help="Read proposed Markdown content from stdin")
    p_pg_write.add_argument("--expected-hash", help="Required for updates (from `page read`), omit for creation")
    p_pg_write.add_argument("--lock-mode", choices=("yaml_canonical", "strict_raw"), default="yaml_canonical")
    p_pg_write.add_argument("--auto-restore", action="store_true", help="Force-restore human zone instead of rejecting")
    p_pg_write.add_argument("--allow-shrink", action="store_true", help="Allow >50%% AI content shrink")
    p_pg_write.add_argument("--json", action="store_true")

    # media (Caption-First figure persistence)
    p_media = sub.add_parser("media", help="Caption-First media persistence into wiki/media/")
    media_sub = p_media.add_subparsers(dest="media_cmd", required=True)
    p_m_per = media_sub.add_parser("persist", help="Crop, compress, deduplicate, and register a PDF figure or image")
    p_m_per.add_argument("target", help="Source PDF or image path")
    p_m_per.add_argument("--source", required=True, help="Canonical raw/sources/... path for provenance")
    p_m_per.add_argument("--name", required=True, help="Output filename stem or name (e.g. fig1_flow.webp)")
    p_m_per.add_argument("--dir-name", help="Subdirectory under wiki/media/ (defaults to source stem)")
    p_m_per.add_argument("--page", type=int, help="1-based PDF page number (required for PDF targets)")
    p_m_per.add_argument("--crop", choices=("auto", "image_bbox", "auto_trim", "full"), default="auto")
    p_m_per.add_argument("--dpi", type=int, default=200)
    p_m_per.add_argument("--format", choices=("auto", "webp_q90", "webp_lossless", "png"), default="auto")
    p_m_per.add_argument("--json", action="store_true")

    # graph
    p_graph = sub.add_parser("graph", help="Graph stats, Louvain insights, and neighbor inspection")
    graph_sub = p_graph.add_subparsers(dest="graph_cmd", required=True)
    p_g_stats = graph_sub.add_parser("stats", help="Basic graph node/edge counts")
    p_g_stats.add_argument("--json", action="store_true")
    p_g_ins = graph_sub.add_parser("insights", help="Louvain communities, gaps, bridges, surprising links")
    p_g_ins.add_argument("--json", action="store_true")
    p_g_nbr = graph_sub.add_parser("neighbors", help="Inspect 1-hop 4-signal neighbors of a page")
    p_g_nbr.add_argument("page", help="Relative path (e.g. wiki/concepts/foo.md)")
    p_g_nbr.add_argument("--json", action="store_true")

    # lint
    p_lint = sub.add_parser("lint", help="Run deterministic vault health checks")
    p_lint.add_argument("--check-duplicates", action="store_true", help="Run semantic duplicate check on concept/entity pages")
    p_lint.add_argument("--json", action="store_true")

    # delete
    p_del = sub.add_parser("delete", help="Cascade-delete a raw source (dry-run unless --apply)")
    p_del.add_argument("source", nargs="?", help="Source path (e.g. raw/sources/paper.pdf)")
    mode = p_del.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Actually execute deletion")
    mode.add_argument("--recover", action="store_true", help="Undo an interrupted deletion")
    p_del.add_argument("--expected-plan", help="Require plan_hash from a prior preview with --apply")
    p_del.add_argument("--no-vector", action="store_true")
    p_del.add_argument("--json", action="store_true")

    # log
    p_log = sub.add_parser("log", help="Append an operation record to wiki/log.md")
    p_log.add_argument("--action", required=True, help="Action tag (e.g. ingest, lint, delete, init)")
    p_log.add_argument("--summary", required=True, help="One-line summary")
    p_log.add_argument("--files", nargs="*", default=[], help="Affected relative paths")
    p_log.add_argument("--json", action="store_true")

    # checkpoint
    p_ckpt = sub.add_parser("checkpoint", help="Create a Git commit checkpoint")
    p_ckpt.add_argument("-m", "--message", help="Custom commit message")
    p_ckpt.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.runtime_dir:
        set_runtime_dir_override(Path(args.runtime_dir))
    else:
        set_runtime_dir_override(None)
    as_json = getattr(args, "json", False)
    try:
        vault = _resolve_vault(args.vault)
    except VaultResolutionError as exc:
        _emit({"error": "VaultResolutionError", "message": str(exc)}, as_json)
        return 2

    if args.command == "status":
        inbox_files = [rel_posix(p, vault) for p in list_inbox_files(vault)]
        wiki_pages = [rel_posix(p, vault) for p in iter_content_wiki_pages(vault)]
        cal = get_calibration_status(vault)
        _emit({
            "vault_root": str(vault),
            "inbox_count": len(inbox_files),
            "inbox_files": inbox_files,
            "wiki_page_count": len(wiki_pages),
            "calibration": cal,
        }, as_json)
        return 0

    if args.command == "extract":
        targets = [Path(f) if Path(f).is_absolute() else (vault / f) for f in args.files] if args.files else list_inbox_files(vault)
        render_pages = [int(x.strip()) for x in args.render_pages.split(",") if x.strip()] if args.render_pages else None
        try:
            results = [
                extract_file(
                    p,
                    vault,
                    pdf_backend=args.pdf_backend,
                    use_ocr=not args.no_ocr,
                    render_pages=render_pages,
                    force=args.force,
                )
                for p in targets
            ]
        except ValueError as exc:
            _emit({"error": "InvalidPath", "message": str(exc)}, as_json)
            return 2
        _emit({"extracted": results, "count": len(results)}, as_json)
        return 0

    if args.command == "archive":
        targets = [Path(f) if Path(f).is_absolute() else (vault / f) for f in args.files] if args.files else None
        try:
            _emit(archive_inbox(vault, target_files=targets), as_json)
        except ValueError as exc:
            _emit({"error": "InvalidPath", "message": str(exc)}, as_json)
            return 2
        return 0

    if args.command == "index":
        idx_res = rebuild_index(vault)
        srch_res = update_search_index(
            vault,
            use_vector=not args.no_vector,
            rebuild=args.rebuild_search,
            model_name=args.model,
        )
        _emit({"wiki_index": idx_res, "search_index": srch_res}, as_json)
        return 0

    if args.command == "search":
        if args.scope == "wiki" and args.verify != "off":
            res = two_stage_verify_search(
                vault,
                args.query,
                top_k=args.top_k,
                max_chars=args.max_chars,
                verify_mode=args.verify,
                use_vector=not args.no_vector,
                use_graph=not args.no_graph,
                model_name=args.model,
                record_review=args.record_review,
            )
        else:
            res = hybrid_search(
                vault,
                args.query,
                top_k=args.top_k,
                use_vector=not args.no_vector,
                use_graph=not args.no_graph,
                scope=args.scope,
                max_chars=args.max_chars,
                model_name=args.model,
            )
        _emit(res, as_json)
        return 0

    if args.command == "verify":
        res = two_stage_verify_search(
            vault,
            args.query,
            top_k=args.top_k,
            max_chars=args.max_chars,
            verify_mode="always",
            use_vector=not args.no_vector,
            use_graph=True,
            model_name=args.model,
            record_review=args.record_review,
        )
        _emit(res, as_json)
        return 0

    if args.command == "page":
        rel_p = args.page_path.replace("\\", "/")
        abs_p = (vault / rel_p).resolve()
        if not abs_p.is_relative_to(vault.resolve()):
            _emit({"error": "InvalidPath", "message": "页面路径不能越出 Vault 根目录"}, as_json)
            return 2
        if args.page_cmd == "read":
            if not abs_p.is_file():
                _emit({"error": "FileNotFound", "message": f"页面不存在：{rel_p}"}, as_json)
                return 2
            gw = PageGateway()
            snap = gw.read_page(abs_p)
            _emit({
                "path": rel_p,
                "raw_sha256": snap.raw_sha256,
                "canonical_sha256": snap.canonical_sha256,
                "has_fence": snap.has_fence,
                "ai_zone_chars": len(snap.ai_zone),
                "human_zone_chars": len(snap.human_zone) if snap.human_zone is not None else 0,
                "content": snap.raw_text,
            }, as_json)
            return 0
        if args.page_cmd == "write":
            if args.file:
                proposed = Path(args.file).read_bytes().decode("utf-8-sig")
            elif args.stdin:
                proposed = sys.stdin.buffer.read().decode("utf-8-sig")
            else:
                _emit({"error": "MissingContent", "message": "请提供 --file 或 --stdin"}, as_json)
                return 2
            gw = PageGateway(
                lock_mode=args.lock_mode,
                violation_policy="auto_restore" if args.auto_restore else "reject",
            )
            try:
                res = gw.write_page(
                    abs_p,
                    proposed,
                    expected_hash=args.expected_hash,
                    allow_shrink=args.allow_shrink,
                )
                _emit({"path": rel_p, **res}, as_json)
                return 0
            except (ConflictError, FenceError) as exc:
                _emit({"error": type(exc).__name__, "message": str(exc), "path": rel_p}, as_json)
                return 3

    if args.command == "media":
        if args.media_cmd == "persist":
            tgt = Path(args.target)
            if not tgt.is_absolute():
                tgt = (vault / tgt).resolve()
            dir_name = args.dir_name or Path(args.source).stem
            try:
                if tgt.suffix.lower() == ".pdf":
                    if not args.page:
                        _emit({"error": "MissingPage", "message": "PDF 持久化必须指定 --page <N>"}, as_json)
                        return 2
                    res = persist_pdf_figure(
                        tgt,
                        vault,
                        page_no=args.page,
                        dest_name=args.name,
                        source_rel=args.source.replace("\\", "/"),
                        target_dir_name=dir_name,
                        crop_mode=args.crop,
                        dpi=args.dpi,
                        fmt=args.format,
                    )
                else:
                    res = persist_image_file(
                        tgt,
                        vault,
                        source_rel=args.source.replace("\\", "/"),
                        target_dir_name=dir_name,
                        dest_filename=args.name,
                    )
            except ValueError as exc:
                _emit({"error": "MediaPersistError", "message": str(exc)}, as_json)
                return 2
            _emit(res, as_json)
            return 0

    if args.command == "graph":
        if args.graph_cmd == "stats":
            g, _ = build_graph(vault)
            _emit({"nodes": g.number_of_nodes(), "edges": g.number_of_edges()}, as_json)
        elif args.graph_cmd == "insights":
            _emit(compute_insights(vault), as_json)
        elif args.graph_cmd == "neighbors":
            _emit(get_node_neighbors(vault, args.page.replace("\\", "/")), as_json)
        return 0

    if args.command == "lint":
        _emit(run_lint(vault, check_duplicates=args.check_duplicates), as_json)
        return 0

    if args.command == "delete":
        try:
            if bool(args.source) == args.recover or (args.expected_plan is not None and not args.apply):
                raise ValueError("请指定源文件或单独使用 --recover，--expected-plan 只适用于 --apply")
            if args.recover:
                _emit(recover_cascade_delete(vault), as_json)
            elif args.apply:
                _emit(apply_cascade_delete(vault, args.source, use_vector=not args.no_vector,
                                           expected_plan=args.expected_plan), as_json)
            else:
                _emit(plan_cascade_delete(vault, args.source), as_json)
        except ValueError as exc:
            _emit({"error": "InvalidPath", "message": str(exc)}, as_json)
            return 2
        except (ConflictError, FenceError, OSError) as exc:
            _emit({"error": type(exc).__name__, "message": str(exc)}, as_json)
            return 3
        return 0

    if args.command == "log":
        _emit(append_log(vault, action=args.action, summary=args.summary, files=args.files), as_json)
        return 0

    if args.command == "checkpoint":
        _emit(git_checkpoint(vault, message=args.message), as_json)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

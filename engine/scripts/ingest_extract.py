"""Local multi-format document extraction into clean cached Markdown.

Supports PDF (pymupdf4llm + RapidOCR fallback + optional local MinerU),
DOCX, PPTX, XLSX/XLS/ODS, EPUB/MOBI, Images, Video/Audio, Markdown/TXT/HTML.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import warnings
from importlib import metadata
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from PIL import Image

from media_manager import render_page_for_review
from vault_ops import (
    now_iso_local,
    parse_frontmatter,
    read_text_utf8,
    rel_posix,
    render_frontmatter,
    resolve_runtime_dir,
    sha256_file,
    write_text_atomic,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg", ".tif", ".tiff"}
MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".mp3", ".wav", ".m4a", ".flac", ".ogg"}
TEXT_EXTS = {".md", ".markdown", ".txt", ".rst", ".csv", ".tsv", ".json", ".yaml", ".yml"}
HTML_EXTS = {".html", ".htm"}

_RAPID_OCR_INSTANCE: Any = None


def _safe_slug(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s()（）\[\]{}]+', "-", name.strip()).strip("-")
    return cleaned[:60] or "doc"


def join_cjk_wraps(text: str) -> str:
    """Remove spurious line-wrap/cell-wrap spaces between adjacent CJK characters."""
    return re.sub(r"(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])", "", text)


def _recommended_mode(char_count: int) -> str:
    if char_count < 12000:
        return "single_step"
    if char_count < 60000:
        return "two_step"
    return "section_chunked"


def _get_rapidocr() -> Any:
    """Lazily initialize RapidOCR once per process."""
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is not None:
        return _RAPID_OCR_INSTANCE
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        _RAPID_OCR_INSTANCE = RapidOCR()
        return _RAPID_OCR_INSTANCE
    except ImportError:
        from rapidocr import RapidOCR  # type: ignore

        _RAPID_OCR_INSTANCE = RapidOCR()
        return _RAPID_OCR_INSTANCE


def _run_rapidocr_bytes(img_bytes: bytes) -> str:
    """Run local ONNX RapidOCR on PNG/JPEG image bytes."""
    import numpy as np
    from io import BytesIO

    ocr = _get_rapidocr()
    with Image.open(BytesIO(img_bytes)) as im:
        arr = np.array(im.convert("RGB"))
    result, _ = ocr(arr)
    if not result:
        return ""
    lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
    return "\n".join(lines)


def _extract_pdf_pymupdf(
    path: Path,
    vault: Path,
    slug: str,
    use_ocr: bool,
    render_pages: list[int] | None,
) -> tuple[str, dict[str, Any]]:
    import pymupdf as fitz
    import pymupdf4llm

    try:
        chunks = pymupdf4llm.to_markdown(
            str(path),
            page_chunks=True,
            write_images=False,
            use_ocr=False,
        )
    except TypeError:
        chunks = pymupdf4llm.to_markdown(
            str(path),
            page_chunks=True,
            write_images=False,
        )

    doc = fitz.open(str(path))
    ocr_pages: list[int] = []
    visual_review_pages: list[int] = []
    detected_figure_pages: list[int] = []
    page_sections: list[str] = []
    rendered_files: list[str] = []
    has_fallback_ocr = False

    try:
        for idx, chunk in enumerate(chunks):
            meta_chunk = chunk.get("metadata") or {}
            page_no = int(meta_chunk.get("page_number") or meta_chunk.get("page") or (idx + 1))
            raw_chunk_text = str(chunk.get("text") or "")
            page_text = join_cjk_wraps(raw_chunk_text).strip()

            has_large_image = False
            if 1 <= page_no <= len(doc):
                page = doc[page_no - 1]
                infos = page.get_image_info(xrefs=False)
                has_large_image = any(
                    inf.get("width", 0) >= 100 or inf.get("height", 0) >= 100
                    for inf in infos
                )
                if has_large_image:
                    detected_figure_pages.append(page_no)

                if use_ocr and len(re.sub(r"\s+", "", page_text)) < 30:
                    if page.get_images(full=True) or page.get_drawings():
                        pix = page.get_pixmap(dpi=180)
                        ocr_text = _run_rapidocr_bytes(pix.tobytes("png"))
                        if ocr_text:
                            has_fallback_ocr = True
                            ocr_pages.append(page_no)
                            page_text = (
                                f"{page_text}\n\n<!-- OCR page {page_no} -->\n{ocr_text}".strip()
                                if page_text
                                else f"<!-- OCR page {page_no} -->\n{ocr_text}"
                            )

            if (
                "<!-- Start of picture text -->" in raw_chunk_text
                or "激活Windows" in page_text
                or page_no in ocr_pages
                or has_large_image
            ):
                visual_review_pages.append(page_no)

            page_sections.append(f"<!-- page {page_no} -->\n\n{page_text}".strip())

        if render_pages:
            rendered_files = render_page_for_review(path, vault, slug, render_pages, dpi=180)
    finally:
        page_count = len(doc)
        doc.close()

    md_text = "\n\n---\n\n".join(page_sections)

    return md_text, {
        "extractor": "pymupdf4llm+rapidocr" if has_fallback_ocr else "pymupdf4llm",
        "page_count": page_count,
        "ocr_pages": ocr_pages,
        "visual_review_pages": visual_review_pages,
        "detected_figure_pages": detected_figure_pages,
        "media_files": [],
        "rendered_pages": rendered_files,
    }


def _extract_pdf_mineru(path: Path, vault: Path, slug: str) -> tuple[str, dict[str, Any]]:
    mineru_bin = shutil.which("mineru")
    if not mineru_bin:
        raise RuntimeError(
            "未检测到本地 `mineru` 命令。如需启用 MinerU，请运行 `uv sync --extra mineru`，"
            "或改用默认 `--pdf-backend auto`（pymupdf4llm + RapidOCR）。"
        )

    with tempfile.TemporaryDirectory(prefix="mineru_") as tmp_dir:
        proc = subprocess.run(
            [mineru_bin, "-p", str(path), "-o", tmp_dir, "-b", "pipeline"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"MinerU 执行失败（exit {proc.returncode}）：{proc.stderr.strip()}")

        md_files = sorted(Path(tmp_dir).rglob("*.md"))
        if not md_files:
            raise RuntimeError("MinerU 执行完成但未产出 Markdown 文件。")

        md_file = md_files[0]
        md_text = read_text_utf8(md_file)
        rt_images_dir = resolve_runtime_dir(vault) / "review-renders" / slug / "mineru-images"
        rendered_images: list[str] = []
        img_dir = md_file.parent / "images"
        if img_dir.is_dir():
            rt_images_dir.mkdir(parents=True, exist_ok=True)
            for img in sorted(img_dir.iterdir()):
                if img.is_file():
                    dest = rt_images_dir / img.name
                    shutil.copy2(img, dest)
                    rendered_images.append(str(dest))
                    md_text = md_text.replace(f"images/{img.name}", f"review-renders/{slug}/mineru-images/{img.name}")

        return md_text, {
            "extractor": "mineru-pipeline",
            "ocr_pages": [],
            "media_files": [],
            "rendered_pages": rendered_images,
        }


def _md_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [
        [join_cjk_wraps(str(c).replace("\n", " ").replace("|", "\\|").strip()) for c in (r + [""] * (width - len(r)))]
        for r in rows
    ]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([header, sep, *body])


def _extract_docx(path: Path) -> str:
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    blocks: list[str] = []
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style else ""
            if style.startswith("heading"):
                digits = "".join(ch for ch in style if ch.isdigit())
                level = min(6, max(1, int(digits))) if digits else 2
                blocks.append(f"{'#' * level} {text}")
            elif "list" in style or "bullet" in style:
                blocks.append(f"- {text}")
            else:
                runs_md: list[str] = []
                for run in para.runs:
                    rt = run.text
                    if not rt:
                        continue
                    if run.bold and rt.strip():
                        rt = f"**{rt.strip()}**"
                    elif run.italic and rt.strip():
                        rt = f"*{rt.strip()}*"
                    runs_md.append(rt)
                blocks.append("".join(runs_md).strip() or text)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            t_md = _md_table(rows)
            if t_md:
                blocks.append(t_md)
    return join_cjk_wraps("\n\n".join(blocks))


def _extract_pptx(path: Path) -> str:
    from pptx import Presentation

    prs = Presentation(str(path))
    slides_md: list[str] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = [f"## Slide {idx}"]
        for shape in slide.shapes:
            if shape.has_text_frame:
                for p in shape.text_frame.paragraphs:
                    txt = p.text.strip()
                    if txt:
                        prefix = "  " * min(3, p.level) + "- " if p.level > 0 else ""
                        parts.append(f"{prefix}{txt}")
            if shape.has_table:
                rows = [[c.text.strip() for c in r.cells] for r in shape.table.rows]
                t_md = _md_table(rows)
                if t_md:
                    parts.append(t_md)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"> 演讲备注：{notes}")
        slides_md.append("\n\n".join(parts))
    return "\n\n---\n\n".join(slides_md)


def _extract_spreadsheet(path: Path) -> str:
    ext = path.suffix.lower()
    sheets_md: list[str] = []

    if ext == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
        try:
            for name in wb.sheetnames:
                ws = wb[name]
                rows = [["" if v is None else str(v) for v in row] for row in ws.iter_rows(values_only=True)]
                rows = [r for r in rows if any(c.strip() for c in r)]
                if rows:
                    sheets_md.append(f"## Sheet: {name}\n\n{_md_table(rows)}")
        finally:
            wb.close()
    elif ext == ".xls":
        import xlrd

        wb = xlrd.open_workbook(str(path))
        for sheet in wb.sheets():
            rows = [[str(sheet.cell_value(r, c)) for c in range(sheet.ncols)] for r in range(sheet.nrows)]
            rows = [r for r in rows if any(c.strip() for c in r)]
            if rows:
                sheets_md.append(f"## Sheet: {sheet.name}\n\n{_md_table(rows)}")
    elif ext == ".ods":
        from odf.opendocument import load
        from odf.table import Table, TableCell, TableRow
        from odf.teletype import extractText

        doc = load(str(path))
        for table in doc.spreadsheet.getElementsByType(Table):
            rows: list[list[str]] = []
            for tr in table.getElementsByType(TableRow):
                row_vals = [extractText(tc).strip() for tc in tr.getElementsByType(TableCell)]
                if any(row_vals):
                    rows.append(row_vals)
            if rows:
                tname = table.getAttribute("name") or "Sheet"
                sheets_md.append(f"## Sheet: {tname}\n\n{_md_table(rows)}")
    return "\n\n".join(sheets_md)


def _html_to_text(html_bytes_or_str: bytes | str) -> str:
    soup = BeautifulSoup(html_bytes_or_str, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    lines = [ln.strip() for ln in soup.get_text("\n").splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _extract_ebook(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".epub":
        import ebooklib
        from ebooklib import epub

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            book = epub.read_epub(str(path))
        title_meta = book.get_metadata("DC", "title")
        book_title = title_meta[0][0] if title_meta else path.stem
        chapters: list[str] = [f"# {book_title}"]
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            txt = _html_to_text(item.get_content())
            if txt.strip():
                chapters.append(txt)
        return "\n\n".join(chapters)

    import mobi

    tempdir, filepath = mobi.extract(str(path))
    try:
        extracted_path = Path(filepath)
        raw_content = extracted_path.read_bytes()
        if extracted_path.suffix.lower() in {".html", ".htm", ".xhtml"}:
            return _html_to_text(raw_content)
        return read_text_utf8(extracted_path)
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)


def _extract_image(path: Path, vault: Path, use_ocr: bool) -> tuple[str, dict[str, Any]]:
    meta_lines = [f"# 图片资源：{path.name}", ""]
    if path.suffix.lower() == ".svg":
        meta_lines.append("- 格式：SVG 矢量图")
        meta_lines.append(f"- 大小：{path.stat().st_size} bytes")
        return "\n".join(meta_lines), {"extractor": "image-svg", "ocr_pages": []}

    with Image.open(path) as im:
        width, height = im.size
        fmt = im.format or path.suffix.lstrip(".").upper()
        mode = im.mode

    meta_lines.extend([
        f"- 格式：{fmt}（{mode}）",
        f"- 尺寸：{width} x {height}",
        f"- 大小：{path.stat().st_size} bytes",
        f"- 原文路径：`{rel_posix(path, vault)}`",
        "",
        "> 提示：如图片包含复杂图表，多模态 Agent 可直接读取原图进行语义分析。",
    ])
    if use_ocr:
        ocr_text = _run_rapidocr_bytes(path.read_bytes())
        if ocr_text:
            meta_lines.extend(["", "## 本地 RapidOCR 识别文字", "", ocr_text])
    return "\n".join(meta_lines), {"extractor": "pillow+rapidocr" if use_ocr else "pillow", "ocr_pages": []}


def _extract_media(path: Path, vault: Path) -> str:
    size_mb = path.stat().st_size / (1024 * 1024)
    return "\n".join([
        f"# 音视频资源：{path.name}",
        "",
        f"- 格式：{path.suffix.lstrip('.').upper()}",
        f"- 大小：{size_mb:.2f} MB（{path.stat().st_size} bytes）",
        f"- 路径：`{rel_posix(path, vault)}`",
        "",
        "> 当前为音视频元数据索引桩；如需自动转写字幕，后续可挂载本地 faster-whisper。",
    ])


def _extraction_profile(ext: str, pdf_backend: str, use_ocr: bool) -> dict[str, Any]:
    """Only include options that affect the extracted text, never review renders."""
    packages = {
        ".docx": ["python-docx"], ".pptx": ["python-pptx"], ".xlsx": ["openpyxl"],
        ".xls": ["xlrd"], ".ods": ["odfpy"],
        ".epub": ["ebooklib", "beautifulsoup4"], ".mobi": ["mobi", "beautifulsoup4"],
    }.get(ext, [])
    if ext == ".pdf":
        packages = ["mineru"] if pdf_backend == "mineru" else ["pymupdf4llm", "pymupdf"]
    elif ext in IMAGE_EXTS and ext != ".svg":
        packages = ["Pillow"]
    elif ext in HTML_EXTS:
        packages = ["beautifulsoup4"]

    # Bump the revision when the engine's own extraction rules change.
    profile: dict[str, Any] = {"revision": 1, "extension": ext}
    if ext == ".pdf":
        profile["pdf_backend"] = "mineru" if pdf_backend == "mineru" else "pymupdf"
    if "pymupdf4llm" in packages or "Pillow" in packages:
        profile["use_ocr"] = use_ocr
        if use_ocr:
            packages.extend(["rapidocr-onnxruntime", "rapidocr"])
    for package in packages:
        try:
            profile[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            profile[package] = "unknown"
    return profile


def _cache_slot(preferred: Path, digest: str, fmt: str) -> tuple[Path, dict[str, Any], str]:
    """Reuse a renamed source's slot, but never overwrite a short-hash collision."""
    def matches(meta: dict[str, Any]) -> bool:
        return meta.get("sha256") == digest and meta.get("format") == fmt

    if preferred.is_file():
        meta, body = parse_frontmatter(read_text_utf8(preferred))
        if matches(meta):
            return preferred, meta, body
    for path in sorted(preferred.parent.glob("*.md")):
        if path != preferred:
            meta, body = parse_frontmatter(read_text_utf8(path))
            if matches(meta):
                return path, meta, body
    candidate = preferred
    suffix = 1
    while candidate.exists():
        candidate = preferred.with_name(f"{preferred.stem}-{suffix}.md")
        suffix += 1
    return candidate, {}, ""


def extract_file(
    path: Path,
    vault: Path,
    pdf_backend: str = "auto",
    use_ocr: bool = True,
    render_pages: list[int] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Extract a supported source file into raw/extracted/<stem>-<sha8>.md (with SHA-256 cache)."""
    src = path.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"待提取文件不存在：{src}")
    if not src.is_relative_to(vault.resolve()):
        raise ValueError(f"安全拒绝：待提取文件必须位于 Vault 目录内（请先放入 inbox/）：{src}")

    digest = sha256_file(src)
    slug = f"{_safe_slug(src.stem)}-{digest[:8]}"
    extracted_dir = vault / "raw" / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()
    fmt = ext.lstrip(".") or "text"
    profile = _extraction_profile(ext, pdf_backend, use_ocr)
    cache_path, meta, body = _cache_slot(extracted_dir / f"{slug}.md", digest, fmt)
    if not force and meta.get("extraction_profile") == profile:
        char_count = int(meta.get("char_count", len(body)))
        rendered_files: list[str] = []
        if render_pages and src.suffix.lower() == ".pdf":
            rendered_files = render_page_for_review(src, vault, cache_path.stem, render_pages, dpi=180)
        return {
            "source_path": rel_posix(src, vault),
            "extracted_path": rel_posix(cache_path, vault),
            "sha256": digest,
            "cache_hit": True,
            "extractor": meta.get("extractor", "cached"),
            "char_count": char_count,
            "recommended_mode": _recommended_mode(char_count),
            "media_files": meta.get("media_files", []),
            "ocr_pages": meta.get("ocr_pages", []),
            "visual_review_pages": meta.get("visual_review_pages", []),
            "detected_figure_pages": meta.get("detected_figure_pages", []),
            "rendered_pages": rendered_files,
        }

    # A duplicate in inbox may be skipped during archive. Keep the original reference
    # on refresh only when the archived source still matches this file.
    requested = rel_posix(src, vault)
    old_source = str(meta.get("source_file") or "").replace("\\", "/")
    if old_source.startswith("raw/sources/") and requested.startswith("inbox/"):
        archived = (vault / old_source).resolve()
        if (archived.is_relative_to(vault.resolve() / "raw" / "sources")
                and archived.suffix.lower() == ext and archived.is_file() and sha256_file(archived) == digest):
            src = archived
    slug = cache_path.stem
    extra_meta: dict[str, Any] = {
        "ocr_pages": [],
        "visual_review_pages": [],
        "detected_figure_pages": [],
        "media_files": [],
        "rendered_pages": [],
    }

    if ext == ".pdf":
        if pdf_backend == "mineru":
            body, extra_meta = _extract_pdf_mineru(src, vault, slug)
        else:
            body, extra_meta = _extract_pdf_pymupdf(src, vault, slug, use_ocr=use_ocr, render_pages=render_pages)
    elif ext == ".docx":
        body = _extract_docx(src)
        extra_meta["extractor"] = "python-docx"
    elif ext == ".pptx":
        body = _extract_pptx(src)
        extra_meta["extractor"] = "python-pptx"
    elif ext in {".xlsx", ".xls", ".ods"}:
        body = _extract_spreadsheet(src)
        extra_meta["extractor"] = f"spreadsheet({ext.lstrip('.')})"
    elif ext in {".epub", ".mobi"}:
        body = _extract_ebook(src)
        extra_meta["extractor"] = f"ebook({ext.lstrip('.')})"
    elif ext in IMAGE_EXTS:
        body, img_meta = _extract_image(src, vault, use_ocr=use_ocr)
        extra_meta.update(img_meta)
    elif ext in MEDIA_EXTS:
        body = _extract_media(src, vault)
        extra_meta["extractor"] = "media-stub"
    elif ext in HTML_EXTS:
        body = _html_to_text(read_text_utf8(src))
        extra_meta["extractor"] = "beautifulsoup4"
    elif ext in {".md", ".markdown"}:
        raw_md = read_text_utf8(src)
        orig_meta, stripped_body = parse_frontmatter(raw_md)
        if orig_meta:
            body = stripped_body
            for src_key, dst_key in (("title", "original_title"), ("source", "original_source"), ("published", "original_published")):
                val = orig_meta.get(src_key)
                if val is not None and str(val).strip():
                    extra_meta[dst_key] = str(val).strip()
        else:
            body = raw_md
        extra_meta["extractor"] = "text-utf8"
    elif ext in TEXT_EXTS or ext == "":
        body = read_text_utf8(src)
        extra_meta["extractor"] = "text-utf8"
    else:
        raise ValueError(f"暂不支持的文件格式：{ext or '<无扩展名>'}（{src.name}）")

    char_count = len(body)
    meta = {
        "source_file": rel_posix(src, vault),
        "sha256": digest,
        "format": fmt,
        "extraction_profile": profile,
        "extractor": extra_meta.get("extractor", "unknown"),
        "char_count": char_count,
        "extracted_at": now_iso_local(),
        "ocr_pages": extra_meta.get("ocr_pages", []),
        "visual_review_pages": extra_meta.get("visual_review_pages", []),
        "detected_figure_pages": extra_meta.get("detected_figure_pages", []),
        "media_files": extra_meta.get("media_files", []),
    }
    for k in ("original_title", "original_source", "original_published"):
        if k in extra_meta:
            meta[k] = extra_meta[k]
    write_text_atomic(cache_path, render_frontmatter(meta, body))

    return {
        "source_path": requested,
        "extracted_path": rel_posix(cache_path, vault),
        "sha256": digest,
        "cache_hit": False,
        "extractor": meta["extractor"],
        "char_count": char_count,
        "recommended_mode": _recommended_mode(char_count),
        "media_files": meta["media_files"],
        "ocr_pages": meta["ocr_pages"],
        "visual_review_pages": meta["visual_review_pages"],
        "detected_figure_pages": meta["detected_figure_pages"],
        "rendered_pages": extra_meta.get("rendered_pages", []),
    }

"""Fenced human-AI co-editing gateway with optimistic concurrency lock and shrink guard.

Default fence scheme: `heading_eof`:
    <!-- WIKI:HUMAN-START -->
    ## 人工批注（AI 禁改区）
    ... everything from this anchor until EOF belongs exclusively to human notes ...

Default lock mode: `yaml_canonical` (canonicalizes YAML key order/quoting while preserving raw body bytes).
Default violation policy: `reject` (hard-aborts if AI modifies or deletes protected human zone).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import date, datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from vault_ops import ConflictError, read_text_utf8, sha256_bytes, sha256_text

FenceScheme = Literal["heading_eof", "html_comment"]
LockMode = Literal["yaml_canonical", "strict_raw"]
ViolationPolicy = Literal["reject", "auto_restore"]

FENCED_CODE_LINE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(\r?\n|\Z)", re.DOTALL)

HTML_START = "<!-- WIKI:HUMAN-START -->"
HTML_END = "<!-- WIKI:HUMAN-END -->"
HEADING_ANCHOR = "## 人工批注（AI 禁改区）"


class FenceError(RuntimeError):
    """Base error for fence parsing or protection violations."""


class FenceSyntaxError(FenceError):
    """Malformed fence markers (unclosed, duplicate, nested, or misplaced)."""


class FenceViolationError(FenceError):
    """AI attempted to modify or delete protected human-owned zone."""


class AbnormalShrinkError(FenceError):
    """AI content shrank beyond allowed ratio without explicit allow_shrink override."""


@dataclass(frozen=True)
class ParsedPage:
    raw_text: str
    raw_sha256: str
    canonical_sha256: str
    frontmatter_raw: str
    meta: dict[str, Any]
    ai_zone: str
    human_zone: str | None
    fence_scheme: FenceScheme
    has_fence: bool


def split_frontmatter_exact(text: str) -> tuple[str, dict[str, Any], str]:
    """Split YAML frontmatter and body while preserving exact frontmatter bytes."""
    m = FRONTMATTER_RE.match(text)
    if not m:
        return "", {}, text
    raw_yaml = m.group(1)
    try:
        loaded = yaml.safe_load(raw_yaml)
    except yaml.YAMLError:
        return "", {}, text
    if not isinstance(loaded, dict):
        return "", {}, text
    return text[: m.end()], loaded, text[m.end() :]


def _canonical_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _canonical_value(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    if isinstance(val, list):
        return [_canonical_value(v) for v in val]
    if isinstance(val, (date, datetime)):
        return val.isoformat()
    return val


def compute_canonical_sha256(text: str) -> str:
    """Hash canonicalized YAML metadata + exact raw body (tolerant to YAML key/quote reformatting)."""
    fm_raw, meta, body = split_frontmatter_exact(text)
    if not fm_raw:
        return sha256_text(text)
    canon_meta = json.dumps(
        _canonical_value(meta), ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    )
    return sha256_text(f"META:{canon_meta}\nBODY:{body}")


def _scan_lines_outside_code(text: str) -> list[tuple[int, int, str, bool]]:
    """Return (start_offset, end_offset, line_without_eol, in_code_fence) tuples."""
    results: list[tuple[int, int, str, bool]] = []
    pos = 0
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in text.splitlines(keepends=True):
        end = pos + len(line)
        stripped = line.rstrip("\r\n")
        m = FENCED_CODE_LINE_RE.match(stripped)
        if m:
            marker = m.group(1)
            ch, ln = marker[0], len(marker)
            if not in_fence:
                in_fence = True
                fence_char = ch
                fence_len = ln
                results.append((pos, end, stripped, True))
            elif ch == fence_char and ln >= fence_len and stripped[m.end() :].strip() == "":
                results.append((pos, end, stripped, True))
                in_fence = False
                fence_char = ""
                fence_len = 0
            else:
                results.append((pos, end, stripped, True))
        else:
            results.append((pos, end, stripped, in_fence))
        pos = end
    return results


def parse_fenced_page(text: str, scheme: FenceScheme = "heading_eof") -> ParsedPage:
    """Parse a Markdown page into AI-owned prefix and exact byte-preserved human-owned suffix."""
    fm_raw, meta, body = split_frontmatter_exact(text)
    lines = _scan_lines_outside_code(body)

    human_zone: str | None = None
    ai_zone = body
    has_fence = False

    if scheme == "heading_eof":
        starts = [i for i, ln in enumerate(lines) if not ln[3] and ln[2].strip() == HTML_START]
        anchors = [i for i, ln in enumerate(lines) if not ln[3] and ln[2].strip() == HEADING_ANCHOR]
        ends = [i for i, ln in enumerate(lines) if not ln[3] and ln[2].strip() == HTML_END]
        if len(starts) > 1 or len(anchors) > 1 or len(ends) > 1:
            raise FenceSyntaxError("检测到重复人工区围栏标记")
        if ends and not starts:
            raise FenceSyntaxError("检测到孤立闭合标记")
        if anchors:
            a_idx = anchors[0]
            if starts:
                s_idx = starts[0]
                if s_idx > a_idx or (a_idx - s_idx) > 1:
                    raise FenceSyntaxError("HTML 锚点与人工区标题未紧邻配对")
                s_off = lines[s_idx][0]
            else:
                s_off = lines[a_idx][0]
            if ends and ends[0] < a_idx:
                raise FenceSyntaxError("闭合标签位于人工区标题之前")
            has_fence = True
            human_zone = body[s_off:]
            ai_zone = body[:s_off]
        elif starts:
            raise FenceSyntaxError("检测到人工区起始标记但缺少可见二级标题锚点")

    elif scheme == "html_comment":
        starts = [ln for ln in lines if not ln[3] and ln[2].strip() == HTML_START]
        ends = [ln for ln in lines if not ln[3] and ln[2].strip() == HTML_END]
        if len(starts) > 1 or len(ends) > 1:
            raise FenceSyntaxError(f"检测到重复围栏标记：starts={len(starts)}, ends={len(ends)}")
        if len(starts) != len(ends):
            raise FenceSyntaxError("围栏起止标记不匹配（缺失闭合或起始标签）")
        if starts:
            s_off = starts[0][0]
            e_off = ends[0][1]
            if e_off <= s_off:
                raise FenceSyntaxError("闭合标签出现在起始标签之前")
            has_fence = True
            human_zone = body[s_off:e_off]
            ai_zone = body[:s_off] + body[e_off:]
    else:
        raise ValueError(f"不支持的围栏模式：{scheme}")

    return ParsedPage(
        raw_text=text,
        raw_sha256=sha256_text(text),
        canonical_sha256=compute_canonical_sha256(text),
        frontmatter_raw=fm_raw,
        meta=meta,
        ai_zone=ai_zone,
        human_zone=human_zone,
        fence_scheme=scheme,
        has_fence=has_fence,
    )


def _atomic_write_exact(path: Path, content: str, previous: str | None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = content.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_gw_", suffix=".md", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        # Serialize the final check and replace across cooperating gateway writers.
        # External editors do not take this lock, so re-read after staging.
        lock = path.with_name(f".{path.name}.write.lock")
        try:
            lock.touch(exist_ok=False)
        except FileExistsError as exc:
            raise ConflictError(f"页面正在写入，请重新读取后重试：{path.name}") from exc
        try:
            try:
                current = read_text_utf8(path)
            except FileNotFoundError:
                current = None
            if current != previous:
                raise ConflictError(f"写入期间页面已变更，请重新读取：{path.name}")
            os.replace(tmp_path, path)
        finally:
            lock.unlink(missing_ok=True)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return sha256_bytes(encoded)


class PageGateway:
    """Safe read/write gateway enforcing fence integrity, concurrency hash, and shrink guard."""

    def __init__(
        self,
        scheme: FenceScheme = "heading_eof",
        lock_mode: LockMode = "yaml_canonical",
        violation_policy: ViolationPolicy = "reject",
        max_shrink_ratio: float = 0.5,
        min_shrink_check_chars: int = 200,
    ) -> None:
        self.scheme = scheme
        self.lock_mode = lock_mode
        self.violation_policy = violation_policy
        self.max_shrink_ratio = max_shrink_ratio
        self.min_shrink_check_chars = min_shrink_check_chars

    def read_page(self, path: Path) -> ParsedPage:
        raw = read_text_utf8(path)
        return parse_fenced_page(raw, self.scheme)

    def write_page(
        self,
        path: Path,
        proposed_text: str,
        *,
        expected_hash: str | None = None,
        allow_shrink: bool = False,
    ) -> dict[str, Any]:
        warnings: list[str] = []
        restored = False

        if expected_hash is None:
            if path.exists():
                raise ConflictError(f"更新已有页面必须先读取并提供 --expected-hash：{path.name}")
            disk_parsed = None
        else:
            try:
                disk_parsed = self.read_page(path)
            except FileNotFoundError as exc:
                raise ConflictError(f"待更新页面已不存在：{path.name}") from exc
            actual_hash = (
                disk_parsed.raw_sha256
                if self.lock_mode == "strict_raw"
                else disk_parsed.canonical_sha256
            )
            if actual_hash != expected_hash:
                raise ConflictError(
                    f"检测到并发修改冲突（{path.name} / {self.lock_mode}）："
                    f"预期 {expected_hash[:12]}，实际 {actual_hash[:12]}。"
                )

        prop_parsed = parse_fenced_page(proposed_text, self.scheme)
        final_text = proposed_text

        if disk_parsed and disk_parsed.has_fence:
            assert disk_parsed.human_zone is not None
            fence_tampered = (
                not prop_parsed.has_fence
                or prop_parsed.human_zone != disk_parsed.human_zone
            )
            if fence_tampered:
                if self.violation_policy == "reject":
                    raise FenceViolationError(
                        f"AI 试图修改或删除受保护的人工批注区（{path.name}），已按 reject 策略硬中止。"
                    )
                restored = True
                warnings.append("检测到 AI 试图修改或删除人工区，已按 auto_restore 策略强制回填原人工区并告警。")
                fm_raw, _, prop_body = split_frontmatter_exact(proposed_text)
                ai_prefix = prop_parsed.ai_zone if prop_parsed.has_fence else prop_body
                eol = "\r\n" if "\r\n" in disk_parsed.human_zone else "\n"
                if not ai_prefix:
                    sep = ""
                elif ai_prefix.endswith(("\n\n", "\r\n\r\n")):
                    sep = ""
                elif ai_prefix.endswith(("\n", "\r\n")):
                    sep = eol
                else:
                    sep = eol * 2
                final_text = f"{fm_raw}{ai_prefix}{sep}{disk_parsed.human_zone}"

            old_ai_len = len(disk_parsed.ai_zone.strip())
            new_ai_len = len(prop_parsed.ai_zone.strip())
            if (
                not allow_shrink
                and old_ai_len >= self.min_shrink_check_chars
                and new_ai_len < old_ai_len * self.max_shrink_ratio
            ):
                raise AbnormalShrinkError(
                    f"AI 正文异常大幅缩水（{old_ai_len} -> {new_ai_len} 字符），已熔断拦截。"
                )
        elif disk_parsed is not None:
            old_len = len(disk_parsed.ai_zone.strip())
            new_len = len(prop_parsed.ai_zone.strip())
            if (
                not allow_shrink
                and old_len >= self.min_shrink_check_chars
                and new_len < old_len * self.max_shrink_ratio
            ):
                raise AbnormalShrinkError(
                    f"页面正文异常大幅缩水（{old_len} -> {new_len} 字符），已熔断拦截。"
                )

        final_parsed = parse_fenced_page(final_text, self.scheme)
        new_raw_sha = _atomic_write_exact(path, final_text, disk_parsed.raw_text if disk_parsed else None)
        return {
            "written": True,
            "raw_sha256": new_raw_sha,
            "canonical_sha256": final_parsed.canonical_sha256,
            "has_fence": final_parsed.has_fence,
            "restored": restored,
            "warnings": warnings,
            "human_sha256": sha256_text(final_parsed.human_zone) if final_parsed.human_zone is not None else None,
        }

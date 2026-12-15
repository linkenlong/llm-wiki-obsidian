"""Two-stage strict source verification engine for numeric thresholds, formulas, and statutory clauses."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from search_engine import DEFAULT_MODEL, Embedder, FastEmbedder, hybrid_search
from vault_ops import (
    parse_frontmatter,
    read_text_utf8,
    rel_posix,
    resolve_models_dir,
    today_str,
    write_text_atomic,
)

ENHANCED_RULE_RE = re.compile(
    r"(多少|几日|几天|几分|几项|哪几|共包含|包括哪些|第.{1,3}条|比例|百分比|阈值|公式|分子|分母|分数线|标杆值|赋分|编码|ICD|时间|时限|分钟|小时|工作日|数量|发病率|死亡率"
    r"|除外|排除|不适用|禁忌|一票否决|底线|要求|规定|条件|口径|异同|差异|版本|一致|对应|填报|填[“\"]?/[”\"]?|不能填|评分|量表|目录|sPESI|Caprini|Khorana"
    r"|怎么处理|如何处理|如何对应|是什么|哪些情形|哪些要求|什么情况|特别规定|at\s+least|threshold|criteria)",
    re.IGNORECASE,
)

WIKI_CONTENT_TRIGGER_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:%|分|岁|分钟|min|小时|h|日|天|周|月|年|工作日|cm|ml|mmHg|次|台|例|人|个|项)"
    r"|≥|≤|>|<|第[一二三四五六七八九十百0-9]+条|分子|分母|包括|排除|不适用|除外|一票否决)",
    re.IGNORECASE,
)

CLAIM_TOKEN_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:%|cm2|cm²|mmHg|ml/min|ml/kg|分钟|min|小时|h|日|天|周|月|年版?|岁|分|次/min|次|台|例)|"
    r"\d+\s*[-~～]\s*\d+|"
    r"中、高风险|全部住院|涵盖全部|包括全部)"
)


def classify_query_verification(query: str) -> dict[str, Any]:
    """Classify whether a query requires strict source verification (including implicit thresholds/clauses)."""
    m = ENHANCED_RULE_RE.search(query)
    return {
        "needs_strict_verify": bool(m),
        "matched_trigger": m.group(0) if m else None,
    }


def _strip_wiki_markup_for_verify(text: str) -> str:
    """Remove [[wikilink|alias]] target names and [file#pN] locators so filenames don't look like claims."""
    cleaned = re.sub(r"!\[\[[^\]]+\]\]", "", text)
    cleaned = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", cleaned)
    cleaned = re.sub(r"\[\[[^\]]+\]\]", "", cleaned)
    cleaned = re.sub(r"\[[^\[\]\n#]+#[^\[\]\n]+\]", "", cleaned)
    return cleaned


def _normalize_claims(text: str) -> str:
    norm = _strip_wiki_markup_for_verify(text).replace("²", "2").replace("％", "%")
    for op, aliases in (
        ("≥", r">=|不低于|不少于|大于等于|至少"),
        ("≤", r"<=|不高于|不超过|小于等于|至多"),
        (">", r"高于|大于|超过"),
        ("<", r"低于|小于|少于"),
    ):
        norm = re.sub(rf"(?:{aliases})(?=\s*\d)", op, norm)
    return norm


def extract_verifiable_tokens(text: str) -> set[str]:
    """Extract normalized quantitative thresholds, ranges, years, and exclusion tokens."""
    norm = _normalize_claims(text)
    tokens: set[str] = set()
    for m in CLAIM_TOKEN_RE.finditer(norm):
        tokens.add(re.sub(r"\s+", "", m.group(0)))
    for m in re.finditer(r"[><≥≤]\s*\d+(?:\.\d+)?\s*%?|每[日天周月年]\s*\d+\s*次", norm):
        tokens.add(re.sub(r"\s+", "", m.group(0)))
    tokens.update(re.findall(r"\d+(?:\.\d+)?", norm))
    return tokens


def _claim_relations(text: str) -> set[tuple[str, str]]:
    """Only bind values to explicit labels within one short clause."""
    relations = set()
    for clause in re.split(r"[,，。；;\n、]", _normalize_claims(text)):
        clause = re.sub(r"\s+", "", clause)
        role = re.search(r"(分子|分母)(?:为|是|[：:])(.+)$", clause)
        inclusion = re.search(r"(不?包括)(?:[：:])?(.+)$", clause)
        metric = re.fullmatch(r"([\u4e00-\u9fffA-Za-z]{1,24})[：:]?([≥≤<>]?\d+(?:\.\d+)?(?:分钟|小时|天|日|次|%))", clause)
        for match in (role, inclusion, metric):
            if match:
                relations.add((match[1], match[2]))
    return relations


def verify_wiki_against_extracted(wiki_text: str, ext_texts: list[str]) -> dict[str, Any]:
    """Deterministically check whether numeric/unit/year/exclusion claims in wiki exist in extracted sources."""
    if not any(text.strip() for text in ext_texts):
        return {
            "status": "insufficient_evidence",
            "drift_detected": False,
            "unsupported_wiki_tokens": [],
            "exclusion_conflict": False,
        }

    meta, wiki_body = parse_frontmatter(wiki_text)
    summary_text = str(meta.get("summary") or "").strip() if meta else ""
    combined_claim_text = f"{summary_text}\n{wiki_body}" if summary_text else (wiki_body or wiki_text)
    body_text = _strip_wiki_markup_for_verify(combined_claim_text)
    wiki_tokens = extract_verifiable_tokens(body_text)
    src_joined = "\n".join(ext_texts)
    src_tokens = extract_verifiable_tokens(src_joined)

    high_signal_wiki = {
        t
        for t in wiki_tokens
        if re.search(
            r"([><≥≤%]|分钟|min|小时|h|日|天|年版?|岁|cm|mmHg|次|-|~|～|全部住院|涵盖全部|包括全部)",
            t,
            re.IGNORECASE,
        )
    }
    unsupported = sorted(
        t for t in high_signal_wiki if t not in src_tokens
    )
    exclusion_conflict = ("不包括" in src_joined) and ("不包括" not in body_text) and (
        "涵盖全部" in body_text or "包括全部" in body_text
    )
    source_pairs = _claim_relations(src_joined)
    wiki_pairs = _claim_relations(body_text)
    unresolved = wiki_pairs - source_pairs
    opposite = {"包括": "不包括", "不包括": "包括", "分子": "分母", "分母": "分子"}
    for label, value in sorted(unresolved):
        if label in opposite:
            if (opposite[label], value) in source_pairs:
                if label in ("包括", "不包括"):
                    exclusion_conflict = True
                unsupported.append(label + value)
        elif any(key == label for key, _ in source_pairs):
            unsupported.append(label + value)

    drift = bool(unsupported) or exclusion_conflict
    status = "no_drift_detected"
    if unresolved or not (high_signal_wiki or wiki_pairs):
        status = "needs_review"
    return {
        "status": "conflict" if drift else status,
        "drift_detected": drift,
        "unsupported_wiki_tokens": unsupported[:8],
        "exclusion_conflict": exclusion_conflict,
    }


def _parse_inline_locators(text: str) -> list[tuple[str, int | None]]:
    locs: list[tuple[str, int | None]] = []
    for m in re.finditer(r"\[([^\[\]\n#]+)#(?:p(\d+)|([^\[\]\n]+))\]", text):
        src_hint = m.group(1).strip()
        pno = int(m.group(2)) if m.group(2) else None
        locs.append((src_hint, pno))
    return locs


def _source_key(value: str) -> str:
    return Path(value.strip().replace("\\", "/")).as_posix()


def _source_targets(text: str, sources: list[str]) -> dict[str, set[int]]:
    """Resolve locator hints within one wiki page, never across search results."""
    targets: dict[str, set[int]] = {s: set() for s in sources}
    for hint, page in _parse_inline_locators(text):
        if page is None:
            continue
        hint = _source_key(hint)
        matches = [s for s in targets if hint in (s, Path(s).name, Path(s).stem)]
        if len(matches) == 1:
            targets[matches[0]].add(page)
        else:
            # An ambiguous or unknown locator cannot justify a whole-document fallback.
            return {}
    return targets


def _lookup_extracted_by_source(
    vault: Path,
    src_names: set[str],
) -> dict[str, tuple[str, str]]:
    """Keep only unambiguous caches keyed by their complete vault-relative source path."""
    hits: dict[str, tuple[str, str]] = {}
    ambiguous: set[str] = set()
    if not src_names:
        return hits
    for ef in sorted((vault / "raw" / "extracted").glob("*.md")):
        meta, body = parse_frontmatter(read_text_utf8(ef))
        source = _source_key(str(meta.get("source_file") or ""))
        if source not in src_names:
            continue
        if source in hits:
            ambiguous.add(source)
        hits[source] = (rel_posix(ef, vault), body)
    for source in ambiguous:
        del hits[source]
    return hits


def _page_evidence(
    targets: dict[str, set[int]],
    caches: dict[str, tuple[str, str]],
    search_cards: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    evidence = []
    missing = []
    for source, pages in targets.items():
        if source not in caches:
            missing.append(source)
            continue
        path, body = caches[source]
        if pages:
            chunks = re.split(r"<!--\s*page\s+(\d+)\s*-->", body)
            by_page = dict(zip(chunks[1::2], chunks[2::2]))
            for page in sorted(pages):
                piece = by_page.get(str(page), "").strip().removesuffix("---").strip()
                if not piece:
                    missing.append(f"{source}#p{page}")
                    continue
                evidence.append({
                    "path": f"{path}#p{page}",
                    "source": source,
                    "page": page,
                    "channel": "direct_locator",
                    "text": piece,
                })
        elif body.strip():
            # Use search to choose the preview, but compare against the current cache
            # rather than potentially stale snippets from the search database.
            card = next((c for c in search_cards if c["path"].split("#", 1)[0] == path), None)
            snippet = card["snippet"].strip("…") if card else ""
            if snippet not in body:
                snippet = ""
            evidence.append({
                "path": path,
                "source": source,
                "page": None,
                "channel": "extracted_search" if snippet else "direct_locator",
                "text": body,
                "preview": snippet or body,
            })
        else:
            missing.append(source)
    return evidence, missing


def _verify_page(text: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    result = verify_wiki_against_extracted(text, [item["text"] for item in evidence])
    if len(evidence) < 2 or result["drift_detected"]:
        return result

    # A value from another cited page must not mask a contradiction in this sentence.
    sources = sorted({item["source"] for item in evidence})
    _, body = parse_frontmatter(text)
    for sentence in re.split(r"[。；\n]", body):
        locators = _parse_inline_locators(sentence)
        if len(locators) != 1 or locators[0][1] is None:
            continue
        targets = _source_targets(sentence, sources)
        scoped = [
            item["text"] for item in evidence
            if item["page"] in targets.get(item["source"], set())
        ]
        check = verify_wiki_against_extracted(sentence, scoped)
        if check["drift_detected"]:
            return check
    # Other statements, including summaries, may lack an unambiguous locator.
    result["status"] = "needs_review"
    return result


def append_review_conflict(
    vault: Path,
    *,
    title: str,
    source_locator: str,
    description: str,
    pages: list[str],
) -> dict[str, Any]:
    """Append a deduplicated [status: pending] conflict entry into wiki/review.md."""
    review_path = vault / "wiki" / "review.md"
    if review_path.is_file():
        existing = read_text_utf8(review_path)
    else:
        existing = (
            "# 异步审阅队列（Review）\n\n"
            "## 待处理（Pending）\n\n"
            "- （暂无记录）\n\n"
            "## 已完成（Resolved）\n\n"
            "- （暂无记录）\n"
        )

    pending_section = existing.split("## 已完成", 1)[0]
    exact_header = f"- **{title}** "
    if any(line.strip().startswith(exact_header) for line in pending_section.splitlines()):
        return {"recorded": False, "reason": "duplicate_pending_entry", "review_path": "wiki/review.md"}

    links_str = "、".join(f"[[{Path(p).stem}]]" for p in pages if p)
    block = "\n".join([
        f"- **{title}** `[status: pending]`（发现日期：{today_str()}）",
        f"  - **来源位置**：`{source_locator}`",
        f"  - **问题描述**：{description}",
        f"  - **涉及页面**：{links_str or '（待补充）'}",
    ])

    marker = "## 待处理（Pending）"
    placeholder = "- （暂无记录）"
    if marker in existing:
        before, after = existing.split(marker, 1)
        # Remove placeholder only inside Pending section
        if "## 已完成" in after:
            pend_part, rest_part = after.split("## 已完成", 1)
            pend_part = pend_part.replace(placeholder + "\n", "").replace(placeholder, "").strip()
            new_pend = f"\n\n{pend_part}\n\n{block}\n\n" if pend_part else f"\n\n{block}\n\n"
            new_text = f"{before}{marker}{new_pend}## 已完成{rest_part}".rstrip() + "\n"
        else:
            pend_part = after.replace(placeholder + "\n", "").replace(placeholder, "").strip()
            new_pend = f"\n\n{pend_part}\n\n{block}\n" if pend_part else f"\n\n{block}\n"
            new_text = f"{before}{marker}{new_pend}"
    else:
        new_text = f"{existing.rstrip()}\n\n{marker}\n\n{block}\n"

    write_text_atomic(review_path, new_text)
    return {"recorded": True, "review_path": "wiki/review.md", "title": title}


def two_stage_verify_search(
    vault: Path,
    query: str,
    *,
    top_k: int = 8,
    max_chars: int = 4000,
    verify_mode: str = "auto",
    use_vector: bool = True,
    use_graph: bool = True,
    model_name: str | None = None,
    embedder: Embedder | None = None,
    record_review: bool = False,
) -> dict[str, Any]:
    """Run Stage-1 wiki search and optional Stage-2 targeted source verification."""
    active_embedder = embedder
    if use_vector and active_embedder is None:
        active_embedder = FastEmbedder(
            model_name=model_name or DEFAULT_MODEL,
            cache_dir=resolve_models_dir(vault),
        )

    wiki_res = hybrid_search(
        vault,
        query,
        top_k=top_k,
        use_vector=use_vector,
        use_graph=use_graph,
        scope="wiki",
        max_chars=max_chars,
        embedder=active_embedder,
        model_name=model_name,
    )

    if verify_mode == "off":
        return wiki_res

    q_cls = classify_query_verification(query)
    top_wiki_paths = [r["path"] for r in wiki_res["results"][:2]]
    top_wiki_texts: list[tuple[str, str, dict[str, Any]]] = []
    wiki_content_hit = False
    review_status_hit = False

    for wp in top_wiki_paths:
        abs_wp = vault / wp
        if abs_wp.is_file():
            txt = read_text_utf8(abs_wp)
            meta, _ = parse_frontmatter(txt)
            top_wiki_texts.append((wp, txt, meta))
            if str(meta.get("status") or "").strip().lower() == "review":
                review_status_hit = True
            if WIKI_CONTENT_TRIGGER_RE.search(txt):
                wiki_content_hit = True

    triggered = (
        (verify_mode == "always")
        or q_cls["needs_strict_verify"]
        or review_status_hit
        or wiki_content_hit
    )

    if not triggered:
        wiki_res["verification"] = {
            "mode": verify_mode,
            "triggered": False,
            "status": "not_checked",
            "checks": [],
            "reason": None,
            "primary_evidence": [],
            "conflicts": [],
            "drift_detected": False,
        }
        return wiki_res

    reasons = []
    if verify_mode == "always":
        reasons.append("forced_always")
    if q_cls["needs_strict_verify"]:
        reasons.append(f"query_rule:{q_cls['matched_trigger']}")
    if review_status_hit:
        reasons.append("wiki_status_review")
    if wiki_content_hit:
        reasons.append("wiki_numeric_clause")

    targets_by_page = {}
    for wp, txt, meta in top_wiki_texts:
        sources = meta.get("sources")
        if not isinstance(sources, list):
            sources = []
        paths = [_source_key(s) for s in sources if isinstance(s, str) and s.strip()]
        targets_by_page[wp] = _source_targets(txt, paths)
    caches = _lookup_extracted_by_source(vault, {s for targets in targets_by_page.values() for s in targets})

    ext_res = hybrid_search(
        vault,
        query,
        top_k=4,
        use_vector=use_vector,
        use_graph=False,
        scope="extracted",
        max_chars=1600,
        embedder=active_embedder,
        model_name=model_name,
    )

    primary_evidence: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    review_records: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    for wp, txt, _ in top_wiki_texts:
        targets = targets_by_page[wp]
        wiki_srcs = list(targets)
        evidence, missing = _page_evidence(targets, caches, ext_res["results"])
        for item in evidence:
            primary_evidence.append({
                "wiki_page": wp,
                "path": item["path"],
                "source": Path(item["source"]).name,
                "source_path": item["source"],
                "page": item["page"],
                "channel": item["channel"],
                "excerpt": item.get("preview", item["text"])[:400],
            })
        # Partial coverage does not establish a contradiction.
        ver = _verify_page(txt, [] if missing else evidence)
        checks.append({"wiki_page": wp, "status": ver["status"], "missing": missing})
        if ver["drift_detected"]:
            conflict_item = {
                "wiki_page": wp,
                "unsupported_wiki_tokens": ver["unsupported_wiki_tokens"],
                "exclusion_conflict": ver["exclusion_conflict"],
                "sources": [Path(s).name for s in wiki_srcs],
                "source_paths": wiki_srcs,
            }
            conflicts.append(conflict_item)
            if record_review:
                src_loc = ", ".join(wiki_srcs)
                desc = (
                    f"问答回源核验发现笔记 `{wp}` 与原始提取文本存在潜在漂移："
                    f"未在命中原文找到的阈值/条款={ver['unsupported_wiki_tokens']}"
                    f"{'；存在排除条款反转' if ver['exclusion_conflict'] else ''}"
                )
                rec = append_review_conflict(
                    vault,
                    title=f"回源核验冲突：{Path(wp).stem}",
                    source_locator=src_loc or wp,
                    description=desc,
                    pages=[wp],
                )
                review_records.append(rec)

    statuses = {check["status"] for check in checks} or {"insufficient_evidence"}
    priority = ("conflict", "insufficient_evidence", "needs_review", "no_drift_detected")
    wiki_res["verification"] = {
        "mode": verify_mode,
        "triggered": True,
        "status": next(status for status in priority if status in statuses),
        "checks": checks,
        "reasons": reasons,
        "primary_evidence": primary_evidence[:6],
        "conflicts": conflicts,
        "drift_detected": bool(conflicts),
        "review_records": review_records,
    }
    return wiki_res

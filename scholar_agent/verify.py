import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup

from scholar_agent.agent.run_control import thread_checkpoint
from scholar_agent.clients.cache import LocalCache
from scholar_agent.models import CitationIntent, InvestigationResult, ParsedDocument, POSITIVE_INTENTS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_document(row, cache: LocalCache) -> ParsedDocument:
    from scholar_agent.parser.pdf_parser import load_parsed, parser_signature

    key = row.evidence_id
    if row.pdf_source:
        require(row.pdf_source.sha256 == row.document_sha256 and row.pdf_source.version == row.version_read
                and row.pdf_source.url == row.citing_paper_url, f"{key} 证据来源与所读文件不一致")
    pdf = cache.source_path(row.pdf_source, row.citing_paper_id, row.citing_paper_url)
    if row.parser_signature:
        if row.parser_signature == parser_signature():
            doc = load_parsed(pdf, row.version_read, cache, row.document_sha256)
        else:
            # 历史调研按当时保存的解析版本回查，当前调研使用的版本由资料库单独校验。
            require(pdf.is_file() and hashlib.sha256(pdf.read_bytes()).hexdigest() == row.document_sha256,
                    f"{key} 原始 PDF 校验失败")
            path = cache.get_parsed_path(f"{pdf.name}:{row.version_read}:{row.document_sha256}:{row.parser_signature}")
            require(path.is_file(), f"{key} 缺少归档的解析文件")
            doc = ParsedDocument.model_validate_json(path.read_bytes())
            require(doc.source_sha256 == row.document_sha256 and doc.parser_signature == row.parser_signature and
                    Path(doc.pdf_path).name == pdf.name and doc.version_read == row.version_read,
                    f"{key} 归档的解析文件与调研版本不一致")
        require(doc is not None, f"{key} PDF 或解析文件校验失败，请启动调研补全资料。")
        require(hashlib.sha256(doc.model_dump_json().encode()).hexdigest() == row.parsed_sha256,
                f"{key} 解析内容与调研记录不一致")
        return doc
    require(not row.parsed_sha256, f"{key} 缺失解析版本")
    require(pdf.is_file() and hashlib.sha256(pdf.read_bytes()).hexdigest() == row.document_sha256, f"{key} PDF 校验失败")
    path = cache.get_parsed_path(f"{pdf.name}:{row.version_read}")
    doc = ParsedDocument.model_validate_json(path.read_bytes())
    require(Path(doc.pdf_path).name == pdf.name and doc.version_read == row.version_read, f"{key} 文件版本不一致")
    return doc


def verify_result(result: InvestigationResult, cache: LocalCache | None = None):
    usage = result.reuse
    if usage:
        require(usage.model_budget == result.query.model_budget, "请求预算与调研条件不一致")
        require(not usage.model_budget or usage.model_calls <= usage.model_budget, "模型请求超过预算")
        require(not usage.offline or usage.model_calls == 0, "离线复核出现模型请求")
        require(not usage.budget_limited or usage.model_calls == usage.model_budget > 0, "预算停止记录不一致")
    rows = result.evidence_records
    reps = {p.paper_id: p for p in result.representative_papers}
    verified = result.verified_projects
    urls = {m.url for m in verified}
    require(len(urls) == len(verified), "开源影响项目重复")
    for project in verified:
        require(bool(project.attribution_quote.strip() and project.match_basis.strip()
                     and project.attribution_source.startswith("https://")), "项目缺少归属依据")
        require(bool(project.related_paper_ids) and set(project.related_paper_ids) <= reps.keys(),
                "开源项目关联的代表作无效")
    for project in result.ecosystem_excluded:
        require(project.url not in urls and project.attribution in {"上游依赖", "待核实"},
                "开源项目的排除记录与统计不一致")
    ids = {r.evidence_id for r in rows}
    positive = {r.evidence_id for r in rows if r.include_in_positive_summary}
    require(len(ids) == len(rows), "证据编号重复")
    require(set(re.findall(r"\[(E\d+)\]", result.review_analysis)) <= positive, "终审引用了正向集合之外的编号")
    pairs = set()
    for row in rows:
        if cache is not None:
            thread_checkpoint()
        key = row.evidence_id
        target = reps.get(row.target_paper_id)
        require(target and target.title == row.target_paper_title, f"{key} 代表作不一致")
        require(row.valid_citation == (row.check_status == "VERIFIED"), f"{key} 核查状态不一致")
        require(row.include_in_positive_summary == (row.citation_intent in POSITIVE_INTENTS), f"{key} 摘要标记不一致")
        if row.citing_authors:
            authors = {(a.name, a.affiliation) for a in row.citing_authors}
            require(all((c.name, c.affiliation) in authors and c.source_url.startswith("https://")
                        and c.evidence.strip() for c in row.verified_scholars), f"{key} 学者身份与论文署名不一致")
            require(not row.personal_evaluation or (len(row.citing_authors) == 1 and row.verified_scholars
                    and row.citation_intent == CitationIntent.POSITIVE_EVALUATION), f"{key} 评价主体未核实")
            if row.include_in_positive_summary and row.analysis_method != "rule":
                require(any(t.step == "正向证据复核" and t.outcome.startswith(f"复核 {row.citation_intent.value}")
                            for t in row.decision_trace), f"{key} 缺少一致的二次审查")
        if result.reuse and row.check_status not in {"PARSE_FAILED", "UNAVAILABLE"}:
            require(row.document_sha256 and row.parser_signature and row.parsed_sha256, f"{key} 缺失来源指纹")
            require(not row.valid_citation or row.audit_signature, f"{key} 缺失审查依据")
        if cache and row.document_sha256:
            doc = verified_document(row, cache)
            if result.section_version == 2:
                from scholar_agent.parser.pdf_parser import find_citation_contexts, normalize_sections

                doc = normalize_sections(doc)
                contexts = find_citation_contexts(doc, target)
                if row.check_status == "ANCHOR_MISSING":
                    require(not contexts, f"{key} 存在可定位引用，需重新核查")
                else:
                    require(row.context in contexts, f"{key} 引用标记或参考条目与正文不一致")
            if row.context:
                ctx = row.context
                require(any(s.section_title == ctx.section_title and 0 <= ctx.paragraph_index < len(s.paragraphs)
                            and s.paragraphs[ctx.paragraph_index] == ctx.paragraph for s in doc.sections),
                        f"{key} 正文位置与解析文件不一致")
                if ctx.reference_entry:
                    document_text = " ".join(" ".join(p.split()) for s in doc.sections for p in s.paragraphs)
                    require(" ".join(ctx.reference_entry.split()) in document_text,
                            f"{key} 无法回查参考条目")
        if not row.valid_citation:
            expected = CitationIntent.FULLTEXT_UNAVAILABLE if row.check_status == "UNAVAILABLE" else None
            require(row.citation_intent == expected, f"{key} 未核查记录存在用途推断")
            continue
        pair = (row.target_paper_id, re.sub(r"\W", "", row.citing_paper_title.casefold()))
        require(pair not in pairs, f"{key} 重复的引用关系")
        pairs.add(pair)
        require(re.fullmatch(r"[0-9a-f]{64}", row.document_sha256), f"{key} 缺少所读文件指纹")
        if result.query.later_years_only:
            require(target.year and row.citing_paper_year and row.citing_paper_year > target.year, f"{key} 年份不符合范围")
        ctx = row.context
        require(ctx and ctx.section_category != "REFERENCES" and row.citation_intent and
                row.citation_intent != CitationIntent.FULLTEXT_UNAVAILABLE, f"{key} 缺少正文引用或分类")
        in_context = row.verbatim_quote in ctx.sentence or (
            row.citation_intent == CitationIntent.BASELINE_COMPARISON
            and row.verbatim_quote.startswith(ctx.sentence) and row.verbatim_quote in ctx.paragraph
        )
        require(row.verbatim_quote.strip() and in_context
                and ctx.sentence in ctx.paragraph, f"{key} 无法逐字回查短引")
        require(row.section_location == f"{ctx.section_title} (Para {ctx.paragraph_index + 1})", f"{key} 章节位置不一致")
        if row.include_in_positive_summary:
            require(ctx.matched_anchor and ctx.matched_anchor.casefold() in row.verbatim_quote.casefold(), f"{key} 缺少引用标记")
    counts = Counter(r.check_status for r in rows)
    intents = Counter(r.citation_intent for r in rows)
    expected = dict(candidate_citations_attempted=len(rows), valid_citations_completed=counts["VERIFIED"],
                    positive_included=len(positive), fulltext_unavailable=counts["UNAVAILABLE"],
                    parse_failed=counts["PARSE_FAILED"], anchor_missing=counts["ANCHOR_MISSING"],
                    analysis_failed=counts["ANALYSIS_FAILED"], representative_papers_count=len(reps),
                    fulltext_fetched=len(rows)-counts["UNAVAILABLE"]-counts["PARSE_FAILED"],
                    filtered_background=intents[CitationIntent.BACKGROUND_MENTION],
                    filtered_baseline=intents[CitationIntent.BASELINE_COMPARISON],
                    data_reuse_only=intents[CitationIntent.DATA_RESOURCE_REUSE])
    for field, count in expected.items():
        require(getattr(result.coverage, field) == count, f"{field} 统计与证据记录不一致")


def verify_export(directory: Path, cache: LocalCache | None = None) -> InvestigationResult:
    raw = json.loads((directory / "investigation_result.json").read_bytes())
    result = InvestigationResult.model_validate(raw)
    verify_result(result, cache)
    data = json.loads((directory / "evidence_table.json").read_bytes())
    require(data == raw["evidence_records"], "JSON 证据表不一致")
    for field in ("distinct_citing_papers", "distinct_positive_papers"):
        if field in raw:
            require(raw[field] == getattr(result, field), f"{field} 去重统计不一致")
    require(result.report_markdown == (directory / "report.md").read_text(encoding="utf-8"), "报告内容不一致")
    html = BeautifulSoup((directory / "report.html").read_text(encoding="utf-8"), "html.parser")
    details = html.select("details[id]")
    require([node["id"] for node in details] == [r.evidence_id for r in result.evidence_records],
            "HTML 证据编号与调研结果不一致")
    for node, record in zip(details, result.evidence_records, strict=True):
        if record.verbatim_quote:
            block = node.find("blockquote")
            require(block and block.get_text() == record.verbatim_quote, f"{record.evidence_id} HTML 短引不一致")
    with (directory / "evidence_table.csv").open(encoding="utf-8-sig", newline="") as stream:
        for record, row in zip(data, csv.DictReader(stream), strict=True):
            for field in ("evidence_id", "check_status", "target_paper_title", "citing_paper_title",
                          "citing_paper_url", "version_read", "verbatim_quote", "section_location",
                          "citation_intent", "include_in_positive_summary", "document_sha256", "citing_paper_id",
                          "analysis_method", "high_impact_scholar", "scholar_verification_url", "personal_evaluation"):
                value = record[field]
                require(row[field] == ("" if value is None else str(value)), f"{record['evidence_id']} CSV 字段 {field} 不一致")
            require(json.loads(row["verified_scholars"]) == record["verified_scholars"], "CSV 头衔来源不一致")
            if "citing_authors" in row:
                require(json.loads(row["citing_authors"]) == record["citing_authors"], "CSV 原始署名不一致")
                require(json.loads(row["decision_trace"]) == record["decision_trace"], "CSV 决策记录不一致")
    return result

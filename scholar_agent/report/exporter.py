import base64
import csv
import hashlib
import json
import shutil
import httpx
from openai import OpenAIError
from scholar_agent.config import Settings
from scholar_agent.report.review import generate_review
from scholar_agent.report.assessment import assessment, evidence_signature
from pathlib import Path
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from scholar_agent.agent.llm import BudgetExhausted, LLMClient
from scholar_agent.models import CitationIntent, InvestigationResult
from scholar_agent.verify import verify_result


INTENT_LABELS = {
    CitationIntent.METHOD_ADOPTION: "方法采用",
    CitationIntent.METHOD_EXTENSION: "方法扩展",
    CitationIntent.POSITIVE_EVALUATION: "明确正面评价",
    CitationIntent.DATA_RESOURCE_REUSE: "仅数据集或资源复用",
    CitationIntent.BASELINE_COMPARISON: "基线对比或局限性讨论",
    CitationIntent.BACKGROUND_MENTION: "背景提及",
    CitationIntent.FULLTEXT_UNAVAILABLE: "无全文-用途未知",
}

ROOT = Path(__file__).resolve().parent
TEMPLATES = Environment(
    loader=FileSystemLoader(ROOT), autoescape=True, undefined=StrictUndefined,
    trim_blocks=True, lstrip_blocks=True,
)


def scholar_name(result: InvestigationResult) -> str:
    query = result.query
    for profile in json.loads((ROOT.parent / "presets.json").read_bytes()):
        if (profile["name"] == query.name and profile["affiliation"] == query.affiliation
                and (not query.orcid or query.orcid == profile["orcid"])):
            return profile["zhName"]
    return query.name


def render_html(result: InvestigationResult, evaluation: dict | None = None) -> str:
    verify_result(result)
    name = scholar_name(result)
    logo_b64 = base64.b64encode((ROOT / "logo.png").read_bytes()).decode("ascii")
    model_logo_path = ROOT.parent.parent / "frontend" / "src" / "assets" / "model-logo.png"
    model_logo_b64 = base64.b64encode(model_logo_path.read_bytes()).decode("ascii")
    return TEMPLATES.get_template("template.html").render(
        result=result, title=f"{name} · 学术影响力调研", scholar_name=name,
        records=result.evidence_records, decisions=result.global_decision_trace,
        labels=INTENT_LABELS, evaluation=evaluation,
        logo_uri=f"data:image/png;base64,{logo_b64}",
        model_logo_uri=f"data:image/png;base64,{model_logo_b64}",
        css=(ROOT / "style.css").read_text(encoding="utf-8") + (ROOT / "narrative.css").read_text(encoding="utf-8"),
        js=(ROOT / "report.js").read_text(encoding="utf-8"),
    )


def build_restrained_report(result: InvestigationResult, llm: LLMClient | None, settings: Settings | None = None) -> str:
    if llm is not None and settings is None:
        settings = llm.settings
    positive_records = [r for r in result.evidence_records if r.include_in_positive_summary]
    filtered_records = [r for r in result.evidence_records if not r.include_in_positive_summary]

    lines: list[str] = [
        f"# 学者学术影响力调研报告：{result.query.name}（{result.query.affiliation}）",
        "",
        "## 一、调研范围与代表作筛选说明",
        f"- 检索时间窗口：{result.query.year_from}–{result.query.year_to}",
        f"- 模型请求上限：{str(result.query.model_budget) + ' 次' if result.query.model_budget else '按服务速率限制调度'}。",
        f"- 消歧保留作者实体：{', '.join(f'{a.name} ({a.author_id})' for a in result.resolved_authors)}",
        f"- 检索到的发表记录：{result.coverage.total_publications} 篇（每个作者编号最多取 100 篇），筛选代表作 {result.coverage.representative_papers_count} 篇",
        f"- 标题关键词：{'、'.join(result.query.title_terms) or '不限'}。代表作按{result.query.rep_selection_rule.value}，引用按{result.query.cite_selection_rule.value}。",
        f"- 引用年份：{'仅后续年份' if result.query.later_years_only else '包括同年记录'}。开放全文优先：{'是' if result.query.prefer_open_access else '否'}。",
        f"- 解析失败 {result.coverage.parse_failed} 篇，未定位引文 {result.coverage.anchor_missing} 篇，分析未完成 {result.coverage.analysis_failed} 篇。",
        f"- 候选元数据：{result.coverage.candidate_citations_raw} 条。实际核查 {result.coverage.candidate_citations_attempted} 条引用关系。",
        f"- 排除目标学者及代表作作者团队内部引用：{result.coverage.internal_citations_excluded} 条",
        f"- 有效引用关系：{result.coverage.valid_citations_completed} / {result.coverage.target_valid_citations} 条，按标题去重后涉及 {result.distinct_citing_papers} 篇论文，其中 {result.distinct_positive_papers} 篇提供正向证据。",
        f"- 正文解析成功 {result.coverage.fulltext_fetched} 条，无全文记录 {result.coverage.fulltext_unavailable} 条。",
        "",
        "### 代表作列表",
    ]
    for idx, rep in enumerate(result.representative_papers, start=1):
        lines.append(f"{idx}. **{rep.title}**（{rep.year}，{rep.venue or '未知会议/期刊'}，被引 {rep.cited_by_count} 次）")
        lines.append(f"   {rep.selection_reason}。文献编号 {rep.paper_id}。")

    lines.extend(["", "## 二、代表作实质正向学术影响力分析"])
    result.review_analysis = ""
    use_responses = bool(settings and settings.openai_api_key and positive_records)
    if use_responses:
        records = [
            {"evidence_id": r.evidence_id, "target": r.target_paper_title, "citing": r.citing_paper_title,
             "section": r.section_location, "intent": INTENT_LABELS[r.citation_intent],
             "verbatim_quote": r.verbatim_quote,
             "paragraph": r.context.paragraph if r.context and r.citation_intent == CitationIntent.POSITIVE_EVALUATION else ""}
            for r in positive_records
            if r.valid_citation and r.citation_intent and r.verbatim_quote.strip()
            and r.section_location != "未在正文锚点中命中"
        ]
        if records:
            try:
                analysis = generate_review(settings, records, bool(positive_records))
                result.review_analysis = analysis
            except BudgetExhausted as error:
                result.review_analysis = f"{error}，未进行模型终审。"
            except (OpenAIError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                reason = f"HTTP {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
                result.review_analysis = f"模型终审未完成（{reason}），下方展示逐条核查结果。"
        else:
            result.review_analysis = "本轮没有可回查的正文短引，无法生成综合分析。"
        lines.extend(["### 中文终审综合分析" if positive_records else "### 样本用途与核查范围", result.review_analysis, ""])
    if not positive_records:
        lines.append("本次实际核查到全文的引用文献中，尚未发现符合直接方法采用、方法扩展或明确正面评价条件的记录。")
    for rep in result.representative_papers:
        related = [r for r in positive_records if r.target_paper_id == rep.paper_id]
        valid = sum(r.valid_citation and r.target_paper_id == rep.paper_id for r in result.evidence_records)
        lines.extend(["", f"### {rep.title}", "", f"已完成 {valid} 条分类，其中 {len(related)} 条通过正向证据核查。", ""])
        for r in related:
            scholar_note = (
                f"（{r.high_impact_scholar}，[头衔来源]({r.scholar_verification_url})，"
                f"{'独著正文明确评价' if r.personal_evaluation else '仅确认作者署名'}）"
                if r.high_impact_scholar and r.scholar_verification_url else ""
            )
            lines.append(
                f"- [{r.evidence_id}](#{r.evidence_id}) **{INTENT_LABELS[r.citation_intent]}** · "
                f"《{r.citing_paper_title}》（{r.citing_paper_year or '未知年份'}）{scholar_note}。"
                f"{r.rationale}（{r.section_location}）"
            )

    lines.extend(
        [
            "",
            "## 三、过滤与未覆盖说明表",
            "| 证据编号 | 目标代表作 | 引用论文 | 核查状态与引用性质 | 章节定位 | 所读版本 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in filtered_records:
        lines.append(
            f"| [{r.evidence_id}](#{r.evidence_id}) | {r.target_paper_title} | {r.citing_paper_title} | "
            f"{INTENT_LABELS.get(r.citation_intent, r.check_status)} | {r.section_location} | {r.version_read} |"
        )

    switched = [r for r in result.evidence_records if r.valid_citation and r.pdf_source and r.pdf_source.versions_without_citation]
    if switched:
        lines.extend(["", "### 引用的版本差异", ""])
        for r in switched:
            missing = "、".join(r.pdf_source.versions_without_citation)
            lines.append(f"- [{r.evidence_id}] 在 {missing} 未定位到该引用。证据取自 {r.version_read}，正文标记 {r.context.matched_anchor}。")

    credentials = [(r.evidence_id, c) for r in result.evidence_records if r.valid_citation for c in r.verified_scholars]
    if credentials:
        lines.extend(["", "### 引用论文署名作者的公开头衔",
                      "头衔按核查时的公开资料记录，仅说明该作者参与论文。引用性质依据论文正文单独判断。", ""])
        for evidence_id, c in credentials:
            lines.append(f"- [{evidence_id}] 高声望学者 · {c.name}（{c.role}，{c.affiliation}）"
                         f" · [{c.credential}]({c.source_url})。{c.evidence}")

    if result.verified_projects:
        lines.extend(
            [
                "",
                "## 四、代表作团队的开源成果与外部应用",
                "",
                "| 类型 | 名称 | Star / 点赞 | Fork / 近 30 天下载量 | 来源 | 核对依据 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for m in result.verified_projects:
            metric_a = m.stars if m.platform == "github" else m.likes
            metric_b = m.forks if m.platform == "github" else m.downloads
            kind = {"repository": "GitHub 仓库", "model": "Hugging Face 模型", "dataset": "Hugging Face 数据集"}[m.resource_type]
            source = "、".join(f"P{i:02d}" for i, p in enumerate(result.representative_papers, 1)
                              if p.paper_id in m.related_paper_ids)
            lines.append(f"| {m.attribution} · {kind} | [{m.name}]({m.url}) | {metric_a} | {metric_b} | {source} | [{m.match_basis}]({m.attribution_source}) |")

    return "\n".join(lines)


def export_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "evidence_csv": output_dir / "evidence_table.csv",
        "evidence_json": output_dir / "evidence_table.json",
        "investigation_json": output_dir / "investigation_result.json",
        "report_md": output_dir / "report.md",
        "report_html": output_dir / "report.html",
    }


def export_outputs(result: InvestigationResult, output_dir: Path) -> dict[str, Path]:
    verify_result(result)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = export_paths(output_dir)
    previous = paths["investigation_json"]
    if previous.is_file() and previous.read_text(encoding="utf-8") != result.model_dump_json(indent=2):
        prior = InvestigationResult.model_validate_json(previous.read_bytes())
        digest = hashlib.sha256(previous.read_bytes()).hexdigest()
        archive = output_dir / "history" / digest
        archive.mkdir(parents=True, exist_ok=True)
        for item in [*paths.values(), output_dir / "report.pdf"]:
            if item.is_file() and not (archive / item.name).exists():
                shutil.copy2(item, archive / item.name)
        evaluation = output_dir / "evaluation"
        if evaluation.is_dir() and evidence_signature(prior) != evidence_signature(result):
            shutil.move(evaluation, archive / "evaluation")
        pdf = output_dir / "report.pdf"
        if pdf.is_file():
            pdf.replace(archive / "report.pdf")
    csv_path = output_dir / "evidence_table.csv"
    fieldnames = [
        "evidence_id",
        "check_status", "citing_paper_id", "document_sha256", "analysis_method", "citing_authors", "rationale",
        "target_paper_title",
        "citing_paper_title",
        "citing_paper_url",
        "version_read",
        "pdf_identity", "versions_without_citation", "citation_anchor", "reference_entry",
        "high_impact_scholar",
        "verified_scholars",
        "scholar_verification_url",
        "personal_evaluation",
        "section_location",
        "verbatim_quote",
        "citation_intent",
        "include_in_positive_summary",
        "decision_trace",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in result.evidence_records:
            trace_str = json.dumps([t.model_dump() for t in r.decision_trace], ensure_ascii=False)
            writer.writerow(
                {
                    "evidence_id": r.evidence_id,
                    "check_status": r.check_status, "citing_paper_id": r.citing_paper_id,
                    "citing_authors": json.dumps([a.model_dump() for a in r.citing_authors], ensure_ascii=False),
                    "rationale": r.rationale,
                    "document_sha256": r.document_sha256, "analysis_method": r.analysis_method,
                    "target_paper_title": r.target_paper_title,
                    "citing_paper_title": r.citing_paper_title,
                    "citing_paper_url": r.citing_paper_url,
                    "version_read": r.version_read,
                    "pdf_identity": r.pdf_source.identity if r.pdf_source else "",
                    "versions_without_citation": json.dumps(r.pdf_source.versions_without_citation if r.pdf_source else [], ensure_ascii=False),
                    "citation_anchor": r.context.matched_anchor if r.context else "",
                    "reference_entry": r.context.reference_entry if r.context else "",
                    "high_impact_scholar": r.high_impact_scholar,
                    "verified_scholars": json.dumps([entry.model_dump() for entry in r.verified_scholars], ensure_ascii=False),
                    "scholar_verification_url": r.scholar_verification_url,
                    "personal_evaluation": r.personal_evaluation,
                    "section_location": r.section_location,
                    "verbatim_quote": r.verbatim_quote,
                    "citation_intent": r.citation_intent.value if r.citation_intent else "",
                    "include_in_positive_summary": r.include_in_positive_summary,
                    "decision_trace": trace_str,
                }
            )

    ev_json_path = output_dir / "evidence_table.json"
    ev_json_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in result.evidence_records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    full_json_path = output_dir / "investigation_result.json"
    full_json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    md_path = output_dir / "report.md"
    md_path.write_text(result.report_markdown, encoding="utf-8")

    html_path = output_dir / "report.html"
    html_content = render_html(result, assessment(output_dir, result))
    html_path.write_text(html_content, encoding="utf-8")

    return paths

import asyncio
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from collections.abc import Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import httpx
from agno.agent import Agent
from agno.exceptions import AgnoError
from agno.models.openai import OpenAILike
from agno.models.openai.responses import OpenAIResponses
from agno.skills import LocalSkills, Skills
from agno.team import Team, TeamMode
from agno.tools.mcp import MCPTools
from mcp import StdioServerParameters
from scholar_agent.agent.credentials import (
    HIGH, INSTRUCTIONS, annotate, credential_excerpt, eligible_authors, identity, reviewed_sources, review_teams,
)

from scholar_agent.agent.decisions import (
    citation_batch_prompt,
    citation_review_batches,
    citation_review_result,
    reconcile_reviews,
    ReviewDisagreement,
    read_citation_batch,
    ScholarVerificationOutput,
    classify_citation_contexts,
    disambiguate_authors,
    merge_papers,
    select_citing_papers,
    select_representative_papers,
)
from scholar_agent.clients.arxiv_client import ArxivClient
from scholar_agent.clients.crossref import CrossrefClient, UnpaywallClient
from scholar_agent.clients.ecosystem import EcosystemClient
from scholar_agent.agent.followup import investigation_batches
from scholar_agent.clients.openalex import OpenAlexClient
from scholar_agent.clients.semantic_scholar import SemanticScholarClient
from scholar_agent.config import Settings
from scholar_agent.models import (
    AuthorCandidate,
    AuthorInfo,
    CitationContext,
    CitationIntent,
    CoverageStats,
    DecisionTraceEntry,
    EvidenceRecord,
    InvestigationResult,
    PaperMetadata,
    ReuseStats,
    SearchSource,
    ScholarQuery,
)
from scholar_agent.clients.fulltext import FulltextSearch
from scholar_agent.agent.llm import BudgetExhausted, completed_content, current_usage, reserve_request
from scholar_agent.agent.run_control import checkpoint
from scholar_agent.agent.attribution import audit_projects
from scholar_agent.parser.pdf_parser import parse_pdf_with_docling
from scholar_agent.prompts import CITATION_TOOLS
from scholar_agent.report.exporter import build_restrained_report, export_outputs
from scholar_agent.storage.sqlite_store import ScholarSQLiteStore, build_sqlite_agent_tools
from scholar_agent.storage.library import ResearchLibrary, audit_signature, parsed_digest, position_key, reusable


@dataclass
class PrelaunchedAuditResult:
    parsed_document: Any | None = None
    contexts: list[CitationContext] = field(default_factory=list)
    audit_response: Any | None = None
    parse_error: str = ""
    audit_error: BaseException | None = None


def _build_agno_model(settings: Settings, stage: str = "audit", *, offline: bool = False) -> OpenAIResponses | OpenAILike:
    if not settings.openai_api_key and not offline:
        raise ValueError("请配置 OPENAI_PROJECT_KEY 或 Chat Completions 模型参数。")
    model, effort = settings.route(stage)
    if settings.chat_completions:
        return OpenAILike(id=model, api_key=settings.openai_api_key, base_url=settings.openai_base_url,
                          timeout=settings.request_timeout, max_retries=0)
    return OpenAIResponses(
        id=model,
        api_key=settings.openai_api_key or "not-configured",
        base_url=settings.openai_base_url,
        timeout=settings.request_timeout,
        reasoning={"effort": effort},
        store=False,
        max_retries=0,
    )


def _paper_search_mcp_command() -> str:
    executable_dir = Path(sys.executable).parent
    for executable_name in ["uvx.exe", "uvx"]:
        venv_bin = executable_dir / executable_name
        if venv_bin.exists():
            return f'"{venv_bin}" --with "mcp<2" paper-search-mcp'
    return 'uvx --with "mcp<2" paper-search-mcp'


def build_agno_research_team(
    settings: Settings,
    paper_search_mcp: MCPTools | None,
    sqlite_store: ScholarSQLiteStore,
) -> dict[str, Any]:
    model = _build_agno_model(settings)
    agents = {
        "disambiguation": Agent(name="ScholarDisambiguationAgent", model=model),
        "pdf_audit": Agent(name="PdfCitationAuditAgent", model=model, tools=list(CITATION_TOOLS)),
        "pdf_auditors": [
            Agent(name=f"PdfCitationAuditSubagent-{index + 1}", model=_build_agno_model(settings),
                  tools=list(CITATION_TOOLS))
            for index in range(settings.analysis_subagents)
        ],
        "prestige": Agent(name="ScholarPrestigeAgent", model=_build_agno_model(settings, "credentials"), instructions=INSTRUCTIONS),
        "verifiers": [
            Agent(name=f"CitationVerifier-{index + 1}", model=_build_agno_model(settings, "verification"))
            for index in range(settings.analysis_subagents)
        ],
    }
    if paper_search_mcp is None:
        return agents
    skills = Skills(loaders=[LocalSkills(str(settings.skills_dir), validate=False)])
    sqlite_tools = build_sqlite_agent_tools(sqlite_store)

    retrieval_agent = Agent(
        name="CitationRetrievalAgent",
        role="后续引用检索与预印本降级获取智能体",
        model=model,
        skills=skills,
        tools=[paper_search_mcp],
        instructions=[
            "遵循 paper-search 与 fulltext-acquisition 技能规范，主链接失败时调用 paper-search-mcp 工具检索开放获取预印本。",
            "只调研目标论文发表之后被其他论文引用的文献，禁止使用目标论文自身的参考文献。",
        ],
    )

    coordinator = Team(
        name="ScholarCitationCoordinator",
        mode=TeamMode.coordinate,
        model=_build_agno_model(settings, "report"),
        members=[agents["disambiguation"], retrieval_agent, agents["pdf_audit"], agents["prestige"]],
        tools=sqlite_tools,
        skills=skills,
        instructions=[
            "你是著名学者学术影响力调研主协调器，先查询本地 SQLite 精读证据库，仅对缺口论文派发子智能体精读并写回 SQLite。",
            "所有结论必须对应具体证据编号与原文短引，无全文时必须如实标记 FULLTEXT_UNAVAILABLE。",
        ],
    )

    return {
        "coordinator": coordinator,
        **agents,
        "retrieval": retrieval_agent,
    }


def _emit_step(
    on_step: Callable[[dict[str, Any]], None] | None,
    *,
    step_index: int,
    batch: int,
    node_id: str,
    edge_id: str | None,
    status: str,
    paper_title: str,
    duration_ms: int,
    log_level: str,
    message: str,
    payload: dict[str, Any],
    http_code: int | None = None,
) -> None:
    if on_step is None:
        return
    usage = current_usage.get()
    if usage:
        payload = {**payload, "model_calls": usage.model_calls, "model_budget": usage.model_budget, "stage_calls": dict(usage.stage_calls)}
    on_step(
        {
            "stepIndex": step_index,
            "batch": batch,
            "nodeId": node_id,
            "edgeId": edge_id,
            "status": status,
            "paperTitle": paper_title,
            "httpCode": http_code,
            "durationMs": duration_ms,
            "logLevel": log_level,
            "message": message,
            "payloadSnapshot": payload,
        }
    )


def _normalize_person_name(name: str) -> str:
    return " ".join(re.findall(r"[\w]+", name.casefold(), flags=re.UNICODE))


def _prestige_author_context(
    authors: list[AuthorInfo],
    excluded_author_ids: set[str] | None = None,
    excluded_names: set[str] | None = None,
) -> str:
    excluded_ids = {author_id.casefold() for author_id in excluded_author_ids or set() if author_id}
    normalized_excluded_names = {
        _normalize_person_name(name) for name in excluded_names or set() if name
    }
    selected: list[AuthorInfo] = []
    corresponding = [author for author in authors if author.is_corresponding]
    first_authors = [author for author in authors if author.position == "first"] or authors[:2]
    last_authors = [author for author in authors if author.position == "last"] or authors[-2:]
    for author in [*corresponding, *first_authors, *authors[:3], *last_authors, *authors[-3:]]:
        if author.author_id and author.author_id.casefold() in excluded_ids:
            continue
        if _normalize_person_name(author.name) in normalized_excluded_names:
            continue
        if author.name and all(existing.name != author.name for existing in selected):
            selected.append(author)
    descriptions = []
    for author in selected:
        roles = []
        if author.is_corresponding:
            roles.append("corresponding author")
        if author.position:
            roles.append(f"{author.position} author")
        role_text = ", ".join(roles) or "coauthor"
        affiliation = author.affiliation or "affiliation unavailable"
        descriptions.append(f"{author.name} | {role_text} | {affiliation}")
    return "\n".join(descriptions)


def _is_verified_high_impact(result: ScholarVerificationOutput) -> bool:
    has_verification_url = result.verification_url.startswith(("https://", "http://"))
    return bool(
        result.is_high_impact
        and result.scholar_name.strip()
        and result.credential in HIGH
        and has_verification_url
    )


def _credential_evidence_from_page(result: ScholarVerificationOutput, page_text: str) -> str:
    if not _is_verified_high_impact(result):
        return ""
    return credential_excerpt(result.scholar_name, result.credential, page_text)


def _initial_prefetch_candidates(
    candidates: list[PaperMetadata],
    cached_records: dict[str, EvidenceRecord],
    target_count: int,
) -> list[PaperMetadata]:
    selected: list[PaperMetadata] = []
    potential_valid_count = 0
    for candidate in candidates:
        cached_record = cached_records.get(candidate.paper_id)
        if cached_record is not None:
            if cached_record.valid_citation:
                potential_valid_count += 1
        elif potential_valid_count < target_count:
            selected.append(candidate)
            potential_valid_count += 1
        if potential_valid_count >= target_count:
            break
    return selected


def _is_internal_team_citation(
    citing_paper: PaperMetadata,
    target_paper: PaperMetadata,
    target_author_ids: set[str],
    target_author_names: set[str],
) -> bool:
    internal_ids = {
        author_id.casefold() for author_id in target_author_ids if author_id
    }
    internal_ids.update(
        author.author_id.casefold()
        for author in target_paper.authors
        if author.author_id
    )
    internal_names = {
        _normalize_person_name(name) for name in target_author_names if name
    }
    internal_names.update(
        _normalize_person_name(author.name)
        for author in target_paper.authors
        if author.name
    )
    for author in citing_paper.authors:
        if author.author_id and author.author_id.casefold() in internal_ids:
            return True
        if author.name and _normalize_person_name(author.name) in internal_names:
            return True
    return False


def _citing_team_label(citing_paper: PaperMetadata) -> str:
    priority_authors = [
        *[author for author in citing_paper.authors if author.is_corresponding],
        *[author for author in citing_paper.authors if author.position == "first"],
        *citing_paper.authors,
    ]
    for author in priority_authors:
        if author.name:
            affiliation = author.affiliation or "机构待核验"
            role = "通讯作者" if author.is_corresponding else "第一作者" if author.position == "first" else "署名作者"
            return f"{author.name}（{role}） · {affiliation}"
    return f"《{citing_paper.title}》作者团队 · 机构待核验"


def _unavailable_record(
    evidence_id: str, target: PaperMetadata, search: FulltextSearch, traces: list[DecisionTraceEntry],
) -> EvidenceRecord:
    citing = search.paper
    stop = DecisionTraceEntry(
        step="停机边界",
        trigger="已启用的公开来源均未提供可读 PDF",
        action="标记 FULLTEXT_UNAVAILABLE 并停止内容推断",
        reason="遵守无原文不推断原则",
        outcome="写入未覆盖记录",
    )
    attempts = "。".join(f"{t.action}（{t.outcome}）" for t in search.traces)
    return EvidenceRecord(
        evidence_id=evidence_id,
        target_paper_id=target.paper_id,
        valid_citation=False,
        target_paper_title=target.title,
        citing_paper_title=citing.title,
        citing_paper_url=citing.landing_url or citing.oa_pdf_url or "N/A",
        citing_paper_year=citing.year,
        citing_venue=citing.venue,
        citing_team=_citing_team_label(citing),
        version_read="UNAVAILABLE",
        section_location="N/A",
        citing_paper_id=citing.paper_id, citing_authors=citing.authors, check_status="UNAVAILABLE",
        verbatim_quote="",
        citation_intent=CitationIntent.FULLTEXT_UNAVAILABLE,
        include_in_positive_summary=False,
        decision_trace=[*traces, *search.traces, stop],
        rationale="本次未取得可读全文。" + attempts,
        is_influential_s2=citing.is_influential,
    )


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        for part in parts:
            candidate = part.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                return json.loads(candidate)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    return json.loads(cleaned)


def create_mcp_clients(settings: Settings) -> tuple[MCPTools, MCPTools]:
    root = settings.cache_dir.resolve()
    work = root / "docling-mcp"
    work.mkdir(parents=True, exist_ok=True)
    tmp = {"TMPDIR": str(work), "TMP": str(work), "TEMP": str(work)}
    paper_search_env = {
        key: value
        for key, value in {
            "OPENALEX_API_KEY": settings.openalex_api_key,
            "OPENALEX_EMAIL": settings.openalex_email,
            "SEMANTIC_SCHOLAR_API_KEY": settings.semantic_scholar_api_key,
            "CROSSREF_MAILTO": settings.crossref_mailto,
            "UNPAYWALL_EMAIL": settings.unpaywall_email,
            "PAPER_SEARCH_MCP_UNPAYWALL_EMAIL": settings.unpaywall_email,
            "UV_CACHE_DIR": str(root / "uv-mcp"),
            **tmp,
        }.items()
        if value
    }
    paper_search_mcp = MCPTools(
        command=_paper_search_mcp_command(),
        env=paper_search_env,
        timeout_seconds=120,
        include_tools=[
            "search_papers",
            "search_semantic",
            "search_openalex",
            "search_arxiv",
            "download_with_fallback",
            "download_arxiv",
            "read_arxiv_paper",
            "get_crossref_paper_by_doi",
        ],
    )
    docling_mcp = MCPTools(
        server_params=StdioServerParameters(command=sys.executable,
            args=["-m", "docling_mcp.servers.mcp_server", "--transport", "stdio"], env={
            **tmp, "CACHE_DIR": str(work), "DOCLING_CACHE_DIR": str(work),
            "DOCLING_ARTIFACTS_PATH": str(root / "docling-models"),
            "DOCLING_MCP_CONVERSION_MODE": "local", "DOCLING_MCP_DO_OCR": "false",
            "DOCLING_MCP_DO_TABLE_STRUCTURE": "false", "DOCLING_MCP_KEEP_IMAGES": "false",
            "DOCLING_MCP_DO_PICTURE_DESCRIPTION": "false", "HF_HUB_OFFLINE": "1",
        }),
        timeout_seconds=240,
        include_tools=[
            "convert_document_into_docling_document",
            "export_docling_document_to_markdown",
            "get_overview_of_document_anchors",
            "search_for_text_in_document_anchors",
            "get_text_of_document_item_at_anchor",
            "check_document_in_local_cache",
        ],
    )
    return paper_search_mcp, docling_mcp


async def _run_agno_investigation_async(
    query: ScholarQuery,
    settings: Settings,
    use_llm: bool = True,
    use_mcp: bool = True,
    on_step: Callable[[dict[str, Any]], None] | None = None,
    preloaded_agents: dict[str, Any] | None = None,
    offline: bool = False,
) -> InvestigationResult:
    started = time.perf_counter()
    library = await asyncio.to_thread(ResearchLibrary, settings, query, use_llm, use_mcp)
    await checkpoint()
    if offline:
        _emit_step(on_step, step_index=0, batch=0, node_id="node-sqlite-cache", edge_id=None,
                   status="active", paper_title="校验本地资料", duration_ms=0, log_level="INFO",
                   message="正在逐篇校验本地 PDF、解析段落、引用标记及参考条目。", payload={})
        result = await asyncio.to_thread(library.read)
        await checkpoint()
        usage = ReuseStats(offline=True, prepared_at=result.reuse.prepared_at, model_budget=query.model_budget,
                           model_routes=result.reuse.model_routes,
                           stage_calls=dict(result.reuse.stage_calls),
                           reused_records=result.coverage.valid_citations_completed,
                           elapsed_ms=round((time.perf_counter() - started) * 1000))
        result.reuse = usage
        detail = f"复核 {usage.reused_records} 条有效引用，涉及 {result.distinct_citing_papers} 篇论文。"
        result.global_decision_trace.append(DecisionTraceEntry(
            step="离线复核", trigger=f"资料生成时间 {usage.prepared_at}", action="逐篇核对文件、段落和引用位置",
            reason="沿用相同调研范围、解析配置和审查模型下的资料", outcome=detail,
        ))
        _emit_step(on_step, step_index=1, batch=1, node_id="node-sqlite-cache", edge_id=None,
                   status="verified", paper_title="本地证据核验通过", duration_ms=usage.elapsed_ms, log_level="SUCCESS",
                   message=detail, payload={"cache_hits": usage.reused_records, "coverage": result.coverage.model_dump()})
        out_dir = settings.output_dir / "offline" / query.name.lower().replace(" ", "_")
        await asyncio.to_thread(export_outputs, result, out_dir)
        _emit_step(on_step, step_index=2, batch=2, node_id="node-report", edge_id="e-docling-report",
                   status="verified", paper_title="离线结果已导出", duration_ms=0, log_level="SUCCESS",
                   message=f"已将复核结果写入 {out_dir}，原始调研保留。", payload={"output_dir": str(out_dir)})
        return result
    usage = ReuseStats(model_budget=query.model_budget, model_routes=settings.routes() if use_llm else {})
    token = current_usage.set(usage)
    try:
        return await _investigate(query, settings, use_llm, use_mcp, on_step, preloaded_agents, library, usage, started)
    finally:
        current_usage.reset(token)


async def _investigate(query, settings, use_llm, use_mcp, on_step, preloaded_agents, library, usage, started):
    cache, sqlite_store = library.cache, library.store
    prompt_tag, model_tag = library.prompt_tag, library.model_tag
    selected_sources = set(query.sources)
    if not settings.semantic_scholar_enabled:
        selected_sources.discard(SearchSource.SEMANTIC_SCHOLAR)
    if not selected_sources:
        raise ValueError("至少需要选择一个学术检索来源。")
    if not selected_sources & {SearchSource.OPENALEX, SearchSource.SEMANTIC_SCHOLAR}:
        raise ValueError("学者实体与引用关系检索至少需要启用 OpenAlex 或 Semantic Scholar。")
    use_openalex = SearchSource.OPENALEX in selected_sources
    use_semantic_scholar = SearchSource.SEMANTIC_SCHOLAR in selected_sources
    semantic_scholar_active = use_semantic_scholar
    use_arxiv = SearchSource.ARXIV in selected_sources
    use_crossref = SearchSource.CROSSREF in selected_sources
    oa_client = OpenAlexClient(
        cache,
        api_key=settings.openalex_api_key,
        email=settings.openalex_email,
        timeout=settings.request_timeout,
    )
    s2_client = SemanticScholarClient(cache, api_key=settings.semantic_scholar_api_key, timeout=settings.request_timeout)
    arxiv_client = ArxivClient(cache, timeout=settings.request_timeout)
    crossref_client = CrossrefClient(cache, mailto=settings.crossref_mailto, timeout=settings.request_timeout)
    unpaywall_client = (
        UnpaywallClient(cache, email=settings.unpaywall_email, timeout=settings.request_timeout)
        if use_crossref and settings.unpaywall_email
        else None
    )

    global_traces: list[DecisionTraceEntry] = []
    global_traces.append(
        DecisionTraceEntry(
            step="检索来源配置",
            trigger="读取调研输入和调用预算",
            action="按所选来源分别执行检索、合并、去重、补全与排序",
            reason=(
                f"来源={', '.join(source.value for source in query.sources)}；"
                f"代表作规则={query.rep_selection_rule.value}；引用规则={query.cite_selection_rule.value}"
            ),
            outcome="已启用所选来源并记录筛选规则",
        )
    )
    coverage = CoverageStats()
    step_idx = 0

    def disable_semantic_scholar(stage: str, error: Exception, batch: int) -> None:
        nonlocal semantic_scholar_active, step_idx
        if not semantic_scholar_active:
            return
        semantic_scholar_active = False
        error_message = (str(error) or type(error).__name__).splitlines()[0][:300]
        global_traces.append(
            DecisionTraceEntry(
                step="Semantic Scholar 自动停用",
                trigger=f"{stage}请求失败：{error_message}",
                action="本次调研停止后续 Semantic Scholar 请求，继续使用其他已选来源",
                reason="避免单个外部来源限流或网络故障终止整个调研任务",
                outcome="继续检索：" + "、".join(s.value for s in query.sources if s != SearchSource.SEMANTIC_SCHOLAR),
            )
        )
        _emit_step(
            on_step,
            step_index=step_idx,
            batch=batch,
            node_id="node-disambiguate",
            edge_id=None,
            status="fallback",
            paper_title="Semantic Scholar 已自动停用",
            duration_ms=0,
            log_level="WARN",
            message=(
                f"{stage}请求失败，已停止本次任务中的 Semantic Scholar 请求；"
                "继续使用其余已启用来源。"
            ),
            payload={
                "source": "Semantic Scholar",
                "stage": stage,
                "error": error_message,
                "decision_tag": "来源故障 · 自动停用",
            },
        )
        step_idx += 1

    _emit_step(
        on_step,
        step_index=step_idx,
        batch=0,
        node_id="node-disambiguate",
        edge_id=None,
        status="active",
        paper_title=f"{query.name} 实体消歧",
        duration_ms=0,
        log_level="INFO",
        message=f"正在检索 {query.name} 的候选学者并核查身份信息。",
        payload={"query": query.name, "affiliation": query.affiliation, "decision_tag": "检索学者实体中"},
    )
    step_idx += 1

    async with AsyncExitStack() as stack:
        agents: dict[str, Any] = dict(preloaded_agents) if preloaded_agents else {}
        paper_search_mcp = None
        if use_mcp:
            paper_search_mcp, docling_mcp = create_mcp_clients(settings)
        if use_llm and not agents:
            agents = build_agno_research_team(settings, paper_search_mcp, sqlite_store)

            async def close_models():
                for agent in [agents["pdf_audit"], *agents["pdf_auditors"], *agents["verifiers"], agents["prestige"]]:
                    client = agent.model.async_client
                    if client is not None and not client.is_closed():
                        await client.close()

            stack.push_async_callback(close_models)

        # 阶段 1：同名学者消歧与代表作筛选（batch 0 -> 1）
        t0 = time.perf_counter()
        if query.author_id:
            source = "OpenAlex" if query.author_id.startswith("A") else "SemanticScholar"
            if source == "OpenAlex" and not use_openalex:
                raise ValueError("输入的是 OpenAlex 作者编号，但 sources 未选择 OpenAlex。")
            if source == "SemanticScholar" and not use_semantic_scholar:
                raise ValueError("输入的是 Semantic Scholar 作者编号，但 sources 未选择 Semantic Scholar。")
            try:
                specified_candidate = await asyncio.to_thread(
                    oa_client.fetch_author if source == "OpenAlex" else s2_client.fetch_author,
                    query.author_id,
                )
                specified_candidates = [specified_candidate]
            except (httpx.HTTPError, RuntimeError) as error:
                if source != "SemanticScholar":
                    raise
                disable_semantic_scholar("指定作者编号查询", error, 0)
                if not use_openalex:
                    raise ValueError(
                        "Semantic Scholar 请求失败，并且当前没有选择 OpenAlex，无法继续学者检索。"
                    ) from error
                specified_candidates = await asyncio.to_thread(
                    oa_client.search_authors,
                    query.name,
                    20,
                    query.affiliation,
                )
                if query.focus_topics:
                    specified_candidates.extend(
                        await asyncio.to_thread(
                            oa_client.reverse_lookup_authors_from_works,
                            query.name,
                            query.affiliation,
                            query.focus_topics,
                        )
                    )
            resolved_authors, specified_traces = disambiguate_authors(
                specified_candidates,
                query,
                llm=None,
            )
            global_traces.extend(specified_traces)
        else:
            candidates: list[AuthorCandidate] = []
            if use_openalex:
                if query.orcid:
                    orcid_candidate = await asyncio.to_thread(
                        oa_client.fetch_author_by_orcid,
                        query.orcid,
                    )
                    if orcid_candidate is None:
                        raise ValueError(f"OpenAlex 未找到 ORCID {query.orcid} 对应的学者实体。")
                    candidates.append(orcid_candidate)
                openalex_candidates, affiliated_candidates = await asyncio.gather(
                    asyncio.to_thread(oa_client.search_authors, query.name, limit=20),
                    asyncio.to_thread(oa_client.search_authors, query.name, limit=20, affiliation_hint=query.affiliation),
                )
                candidates.extend(openalex_candidates)
                candidates.extend(affiliated_candidates)
                if query.focus_topics:
                    reverse_candidates = await asyncio.to_thread(
                        oa_client.reverse_lookup_authors_from_works,
                        query.name,
                        query.affiliation,
                        query.focus_topics,
                    )
                    candidates.extend(reverse_candidates)
                    global_traces.append(
                        DecisionTraceEntry(
                            step="论文反查消歧",
                            trigger="作者候选缺少可用机构匹配证据",
                            action="使用姓名、机构与关注方向检索代表作并提取作者编号",
                            reason="补充机构历史、代表作和合著者证据",
                            outcome=f"反查得到 {len(reverse_candidates)} 个 OpenAlex 作者实体",
                        )
                    )
            if semantic_scholar_active:
                try:
                    candidates.extend(
                        await asyncio.to_thread(
                            s2_client.search_authors,
                            query.name,
                            query.affiliation,
                            query.focus_topics,
                            20,
                        )
                    )
                except (httpx.HTTPError, RuntimeError) as error:
                    disable_semantic_scholar("作者检索", error, 0)
                    if not use_openalex:
                        raise ValueError(
                            "Semantic Scholar 请求失败，并且当前没有选择 OpenAlex，无法继续学者检索。"
                        ) from error
            unique_candidates = {}
            for candidate in candidates:
                key = (candidate.source, candidate.author_id)
                previous = unique_candidates.setdefault(key, candidate)
                if previous is candidate:
                    continue
                previous.orcid = previous.orcid or candidate.orcid
                for field_name in ("affiliations", "top_concepts", "representative_titles", "coauthor_sample"):
                    values = [*getattr(previous, field_name), *getattr(candidate, field_name)]
                    setattr(previous, field_name, list(dict.fromkeys(values)))
            resolved_authors, disambiguation_traces = disambiguate_authors(
                list(unique_candidates.values()),
                query,
                llm=None,
            )
            global_traces.extend(disambiguation_traces)

        _emit_step(
            on_step,
            step_index=step_idx,
            batch=0,
            node_id="node-disambiguate",
            edge_id=None,
            status="verified",
            paper_title=f"{query.name} 实体消歧",
            duration_ms=int((time.perf_counter() - t0) * 1000),
            log_level="DECISION",
            message=f"完成学者实体消歧，保留 {len(resolved_authors)} 个实体。",
            payload={"resolved_ids": [a.author_id for a in resolved_authors], "decision_tag": "学者实体已锁定"},
        )
        step_idx += 1
        target_author_ids = {author.author_id for author in resolved_authors if author.author_id}
        target_author_names = {query.name, *(author.name for author in resolved_authors if author.name)}

        # 阶段 2：检索代表作与后续引用文献（batch 1）
        t1 = time.perf_counter()
        all_works: list[PaperMetadata] = []
        for auth in resolved_authors:
            await checkpoint()
            if auth.source == "OpenAlex":
                works = await asyncio.to_thread(
                    oa_client.fetch_author_works,
                    auth.author_id,
                    query.year_from,
                    query.year_to,
                    100,
                )
            elif semantic_scholar_active:
                try:
                    works = await asyncio.to_thread(
                        s2_client.fetch_author_works,
                        auth.author_id,
                        query.year_from,
                        query.year_to,
                        100,
                    )
                except (httpx.HTTPError, RuntimeError) as error:
                    disable_semantic_scholar("作者论文检索", error, 1)
                    works = []
            else:
                works = []
            all_works.extend(works)

        all_works = merge_papers(all_works)
        representative_papers = select_representative_papers(all_works, query)
        if not representative_papers:
            raise ValueError("当前时间与标题范围内没有符合条件的代表作。")
        if use_crossref:
            for representative in representative_papers:
                if representative.doi:
                    if not representative.venue:
                        crossref_client.enrich_paper(representative)
                    if unpaywall_client is not None and not representative.oa_pdf_url:
                        unpaywall_client.enrich_paper(representative)
        coverage.total_publications = len(all_works)
        coverage.representative_papers_count = len(representative_papers)

        citing_map: dict[str, list[PaperMetadata]] = {}
        raw_total = 0
        dedup_total = len(representative_papers) * query.max_citing_papers_per_work
        candidate_metadata_limit = query.max_citing_papers_per_work * 8
        metadata_gate = asyncio.Semaphore(min(4, settings.fulltext_concurrency))
        semantic_gate = asyncio.Lock()

        async def openalex_citations(rep):
            async with metadata_gate:
                if not rep.openalex_id and rep.doi:
                    work = await asyncio.to_thread(oa_client.fetch_work_by_doi, rep.doi)
                    if work:
                        rep.openalex_id = work.openalex_id
                if rep.openalex_id:
                    return await asyncio.to_thread(oa_client.fetch_citing_papers, rep.openalex_id,
                                                   max_results=candidate_metadata_limit)
                return []

        async def semantic_citations(rep):
            async with semantic_gate:
                if not semantic_scholar_active:
                    return []
                identifier = rep.s2_id or (f"DOI:{rep.doi}" if rep.doi else "")
                if not identifier and rep.arxiv_id:
                    identifier = f"ARXIV:{rep.arxiv_id.split('v')[0]}"
                if not identifier:
                    return []
                try:
                    return await asyncio.to_thread(s2_client.fetch_citing_papers, identifier,
                                                   limit=candidate_metadata_limit)
                except (httpx.HTTPError, RuntimeError) as error:
                    if not use_openalex:
                        raise
                    disable_semantic_scholar("后续引用检索", error, 1)
                    return []

        async def fetch_candidates(rep):
            jobs = []
            if use_openalex:
                jobs.append(openalex_citations(rep))
            if semantic_scholar_active:
                jobs.append(semantic_citations(rep))
            return [paper for group in await asyncio.gather(*jobs) for paper in group]

        await checkpoint()
        candidates_by_work = await asyncio.gather(*(fetch_candidates(rep) for rep in representative_papers))
        await checkpoint()
        if query.candidate_ids and set(query.candidate_ids) != {rep.paper_id for rep in representative_papers}:
            raise ValueError("代表作与登记的验证论文清单不一致")
        for rep, raw_cites in zip(representative_papers, candidates_by_work, strict=True):
            raw_total += len(raw_cites)
            merged_cites = [
                citing
                for citing in merge_papers(raw_cites)
                if citing.year and rep.year and (citing.year > rep.year if query.later_years_only else citing.year >= rep.year)
                and citing.title.casefold() != rep.title.casefold()
            ]
            external_cites = [
                citing
                for citing in merged_cites
                if not _is_internal_team_citation(
                    citing,
                    rep,
                    target_author_ids,
                    target_author_names,
                )
            ]
            coverage.internal_citations_excluded += len(merged_cites) - len(external_cites)
            merged_cites = external_cites
            if use_crossref:
                for citing in merged_cites:
                    if citing.doi:
                        if not citing.venue:
                            crossref_client.enrich_paper(citing)
                        if unpaywall_client is not None and not citing.oa_pdf_url:
                            unpaywall_client.enrich_paper(citing)
            pool_query = query.model_copy(
                update={"max_citing_papers_per_work": candidate_metadata_limit}
            )
            selected_cites = select_citing_papers(merged_cites, pool_query)
            if query.candidate_ids:
                by_id = {paper.paper_id: paper for paper in selected_cites}
                order = query.candidate_ids[rep.paper_id]
                selected_cites = [by_id[identifier] for identifier in order if identifier in by_id]
                global_traces.append(DecisionTraceEntry(
                    step="验证论文筛选", trigger=rep.title, action="按登记顺序核查未读论文",
                    reason="已读论文、重复标识和相同题名在抽样前排除",
                    outcome=f"已登记 {len(order)} 篇，本轮来源可用 {len(selected_cites)} 篇",
                ))
            citing_map[rep.paper_id] = selected_cites
            matched = [paper for paper in selected_cites if any(identity(a) in reviewed_sources() for a in paper.authors)]
            global_traces.append(DecisionTraceEntry(
                step="筛选后续引用", trigger=f"《{rep.title}》的外部候选中有 {len(matched)} 条匹配已核实的姓名和机构",
                action=f"采用{query.cite_selection_rule.value}，开放全文优先{'开启' if query.prefer_open_access else '关闭'}",
                reason="核查顺序由调研范围决定，引用用途以论文原文为准",
                outcome=f"保留 {len(selected_cites)} 条候选，计划核查 {query.max_citing_papers_per_work} 条有效引用",
            ))

        coverage.candidate_citations_raw = raw_total
        coverage.candidate_citations_deduped = sum(map(len, citing_map.values()))
        coverage.target_valid_citations = dedup_total
        _emit_step(
            on_step,
            step_index=step_idx,
            batch=1,
            node_id="node-select-works",
            edge_id="e-disambiguate-select",
            status="verified",
            paper_title=f"筛选 {len(representative_papers)} 篇代表作与 {dedup_total} 篇后续引用",
            duration_ms=int((time.perf_counter() - t1) * 1000),
            log_level="INFO",
            message=(
                f"从 {len(all_works)} 篇作品筛选 {len(representative_papers)} 篇代表作，"
                f"建立 {sum(len(items) for items in citing_map.values())} 条候选元数据；"
                f"排除 {coverage.internal_citations_excluded} 条作者团队内部引用；"
                f"仅将外部团队且正文核验通过的论文计入目标 {dedup_total} 篇。"
            ),
            payload={
                "representative_count": len(representative_papers),
                "citing_deduped": coverage.candidate_citations_deduped,
                "internal_citations_excluded": coverage.internal_citations_excluded,
                "representative_papers": [
                    {
                        "paper_id": rep.paper_id,
                        "title": rep.title,
                        "year": rep.year or 0,
                        "venue": rep.venue or "未知会议/期刊",
                        "cited_by_count": rep.cited_by_count,
                        "doi": rep.doi,
                        "arxiv_id": rep.arxiv_id,
                        "summary_zh": rep.abstract[:140] + ("..." if len(rep.abstract) > 140 else "")
                        if rep.abstract
                        else f"发表于 {rep.venue or '学术期刊'}（{rep.year or '未知年份'}），总被引 {rep.cited_by_count} 次。",
                    }
                    for rep in representative_papers
                ],
                "decision_tag": f"锁定 {len(representative_papers)} 篇代表作",
            },
        )
        step_idx += 1

        sqlite_store.save_scholars(resolved_authors)
        if resolved_authors:
            sqlite_store.save_representative_papers(resolved_authors[0].author_id, representative_papers)

        # 阶段 2.5：SQLite 精读证据库先查重，分离命中记录与待精读缺口（batch 2）
        t_cache = time.perf_counter()
        sqlite_hits_by_rep: dict[str, dict[str, EvidenceRecord]] = {}
        total_cache_hits = 0
        total_cache_misses = 0
        for rep in representative_papers:
            citing_ids = [c.paper_id for c in citing_map.get(rep.paper_id, [])]
            hits = sqlite_store.query_cached_evidence(rep.paper_id, citing_ids, model_tag)
            reused = {}
            for paper in citing_map.get(rep.paper_id, []):
                record = hits.get(paper.paper_id)
                if not record or not record.valid_citation:
                    continue
                await checkpoint()
                if await asyncio.to_thread(reusable, record, rep, paper, cache, model_tag, use_arxiv):
                    reused[paper.paper_id] = record
            hits = reused
            sqlite_hits_by_rep[rep.paper_id] = hits
            total_cache_hits += len(hits)
            total_cache_misses += len(citing_ids) - len(hits)

        global_traces.append(
            DecisionTraceEntry(
                step="SQLite 精读库查重",
                trigger=f"当前筛选范围内共 {coverage.candidate_citations_deduped} 条去重候选引用关系",
                action="调用 SQLite 精读证据库按 (代表作, 引用论文, 模型) 批量检索",
                reason="复用候选池中已完成的精读证据，后续按有效引用缺口逐批获取全文",
                outcome=f"候选池命中 {total_cache_hits} 篇，未缓存 {total_cache_misses} 篇",
            )
        )
        _emit_step(
            on_step,
            step_index=step_idx,
            batch=2,
            node_id="node-sqlite-cache",
            edge_id="e-select-sqlite",
            status="verified",
            paper_title=f"SQLite 命中 {total_cache_hits} 篇 · 缺口 {total_cache_misses} 篇",
            duration_ms=int((time.perf_counter() - t_cache) * 1000),
            log_level="DECISION",
            message=f"SQLite 精读库查重完成：候选池命中 {total_cache_hits} 篇，未缓存 {total_cache_misses} 篇。",
            payload={
                "cache_hits": total_cache_hits,
                "cache_misses": total_cache_misses,
                "db_path": str(sqlite_store.db_path),
                "decision_tag": f"命中 {total_cache_hits} · 缺口 {total_cache_misses}",
            },
        )
        step_idx += 1

        # 阶段 3：命中直接复用，缺口派发子智能体精读并写回 SQLite（batch 3）
        evidence_records: list[EvidenceRecord] = []
        authors_by_id: dict[str, list[AuthorInfo]] = {}

        single_author_ids: set[str] = set()

        def check_authors(record: EvidenceRecord, paper: PaperMetadata) -> None:
            record.citing_authors = paper.authors
            if len(paper.authors) == 1:
                single_author_ids.add(record.evidence_id)
            authors = eligible_authors(paper.authors, target_author_names, target_author_ids)
            authors_by_id[record.evidence_id] = authors
            record.citing_team = _citing_team_label(paper)
            annotate(record, authors, reviewed_sources())

        fulltext_semaphore = asyncio.Semaphore(settings.fulltext_concurrency)

        async def review_positions(agent, representative, citing, contexts, source_sha256, challenge=False):
            reviews = []
            stage = "verification" if challenge else "audit"
            for batch in citation_review_batches(contexts):
                prompt = citation_batch_prompt(representative, citing, batch, challenge=challenge)
                key = position_key([prompt_tag, settings.route(stage)], representative.paper_id, citing.paper_id, source_sha256, prompt)
                saved = cache.get_json("positions", key)
                if saved is not None:
                    reviews.extend(read_citation_batch(batch, saved, representative))
                    continue
                for attempt in range(2):
                    await reserve_request(settings, stage)
                    response = await asyncio.wait_for(agent.arun(prompt), timeout=settings.request_timeout)
                    raw = str(completed_content(response))
                    cache.set_json("audit", hashlib.sha256(raw.encode()).hexdigest(), {
                        "target": representative.paper_id, "citing": citing.paper_id,
                        "prompt": prompt, "output": raw, "model": agent.model.id,
                        "stage": stage, "reasoning_effort": settings.route(stage)[1],
                    })
                    try:
                        parsed = _extract_json_block(raw)
                        verified = list(read_citation_batch(batch, parsed, representative))
                    except ValueError:
                        if attempt:
                            raise
                        prompt += "\n上次输出未通过校验。重新检查每个位置的编号、枚举和逐字短引，原文拼写与标点必须保留。"
                        continue
                    cache.set_json("positions", key, parsed)
                    reviews.extend(verified)
                    break
            return reviews

        async def audit_contexts(worker_index, representative, citing, contexts, source_sha256):
            agent = audit_pool[worker_index]
            reviews = await review_positions(agent, representative, citing, contexts, source_sha256)
            positives = [item[0] for item in reviews if item[4]]
            if not positives:
                return citation_review_result(reviews)
            verifier = agents["verifiers"][worker_index]
            confirmations = await review_positions(verifier, representative, citing, positives, source_sha256, challenge=True)
            return reconcile_reviews(reviews, confirmations)

        async def prefetch_fulltext(
            representative: PaperMetadata,
            citing: PaperMetadata,
        ) -> FulltextSearch:
            async with fulltext_semaphore:
                await checkpoint()
                search = FulltextSearch(
                    citing, cache, arxiv_client, settings.request_timeout,
                    use_arxiv=use_arxiv, tavily_api_key=settings.tavily_api_key,
                )
                return await asyncio.to_thread(search.start)

        prefetch_tasks: dict[tuple[str, str], asyncio.Task[FulltextSearch]] = {}
        prefetch_limit = (query.model_budget if use_llm else 0) or dedup_total
        for representative in representative_papers:
            cached_records = sqlite_hits_by_rep.get(representative.paper_id, {})
            initial_candidates = _initial_prefetch_candidates(
                citing_map.get(representative.paper_id, []),
                cached_records,
                query.max_citing_papers_per_work,
            )
            for citing in initial_candidates:
                if len(prefetch_tasks) >= prefetch_limit:
                    break
                prefetch_tasks[(representative.paper_id, citing.paper_id)] = asyncio.create_task(
                    prefetch_fulltext(representative, citing)
                )

        if prefetch_tasks:
            _emit_step(
                on_step,
                step_index=step_idx,
                batch=3,
                node_id="node-mcp-search",
                edge_id="e-sqlite-search",
                status="active",
                paper_title=f"{len(prefetch_tasks)} 个全文获取子任务",
                duration_ms=0,
                log_level="INFO",
                message=(
                    f"按当前有效引用缺口启动 {len(prefetch_tasks)} 个全文获取子任务，"
                    f"后续仅在核验失败时补充下一篇；并发上限为 {settings.fulltext_concurrency}。"
                ),
                payload={"task_count": len(prefetch_tasks), "concurrency": settings.fulltext_concurrency},
            )
            step_idx += 1

        audit_pool = agents.get("pdf_auditors") or ([agents["pdf_audit"]] if use_llm else [])
        audit_locks = [asyncio.Lock() for _ in audit_pool]
        docling_semaphore = asyncio.Semaphore(1)
        prelaunched_audits: dict[tuple[str, str], asyncio.Task[Any]] = {}
        prelaunched_results: dict[tuple[str, str], PrelaunchedAuditResult] = {}
        prelaunched_assignments: dict[tuple[str, str], tuple[int, str, str]] = {}
        prelaunch_index = 0

        def cancel_prelaunched_on_owner_exit(_: asyncio.Task[Any]) -> None:
            for task in list(prelaunched_audits.values()):
                if not task.done():
                    task.cancel()

        owner_task = asyncio.current_task()
        if owner_task is not None:
            owner_task.add_done_callback(cancel_prelaunched_on_owner_exit)

        async def run_prelaunched_pipeline(
            *,
            worker_index: int,
            lock: asyncio.Lock,
            download: asyncio.Task,
            event_step_index: int,
            subagent_id: str,
            subagent_name: str,
            representative: PaperMetadata,
            citing: PaperMetadata,
        ) -> PrelaunchedAuditResult:
            search = await download
            if search.source is None:
                return PrelaunchedAuditResult()
            try:
                async with docling_semaphore:
                    await checkpoint()
                    parsed_doc, contexts = await asyncio.to_thread(search.locate, representative)
            except (OSError, RuntimeError, TimeoutError, ValueError) as error:
                return PrelaunchedAuditResult(
                    parse_error=(str(error) or type(error).__name__).splitlines()[0][:300]
                )
            if not contexts:
                return PrelaunchedAuditResult(
                    parsed_document=parsed_doc,
                    contexts=contexts,
                )
            async with lock:
                _emit_step(
                    on_step,
                    step_index=event_step_index,
                    batch=3,
                    node_id="node-mcp-docling",
                    edge_id="e-search-docling",
                    status="active",
                    paper_title=citing.title,
                    duration_ms=0,
                    log_level="INFO",
                    message=f"{subagent_name} 正在核查《{citing.title}》。",
                    payload={
                        "subagent_id": subagent_id,
                        "subagent_name": subagent_name,
                        "task_status": "running",
                        "target_paper_id": representative.paper_id,
                        "target_paper_title": representative.title,
                        "citing_paper_id": citing.paper_id,
                        "citing_paper_title": citing.title,
                        "decision_tag": f"{subagent_name} · 精读中",
                    },
                )
                try:
                    audit_response = await audit_contexts(worker_index, representative, citing, contexts, parsed_doc.source_sha256)
                except (TimeoutError, AgnoError, httpx.HTTPError, ValueError) as error:
                    return PrelaunchedAuditResult(
                        parsed_document=parsed_doc,
                        contexts=contexts,
                        audit_error=error,
                    )
            return PrelaunchedAuditResult(
                parsed_document=parsed_doc,
                contexts=contexts,
                audit_response=audit_response,
            )

        if use_llm and audit_pool:
            for representative in representative_papers:
                cached_records = sqlite_hits_by_rep.get(representative.paper_id, {})
                initial_candidates = _initial_prefetch_candidates(
                    citing_map.get(representative.paper_id, []),
                    cached_records,
                    query.max_citing_papers_per_work,
                )
                for citing in initial_candidates:
                    prefetch_key = (representative.paper_id, citing.paper_id)
                    if prefetch_key not in prefetch_tasks:
                        continue
                    audit_index = prelaunch_index % len(audit_pool)
                    prelaunch_index += 1
                    subagent_id = f"pdf-audit-{audit_index + 1}"
                    subagent_name = f"Citation Audit Subagent {audit_index + 1}"
                    event_step_index = step_idx
                    step_idx += 1
                    prelaunched_assignments[prefetch_key] = (
                        audit_index,
                        subagent_id,
                        subagent_name,
                    )
                    prelaunched_audits[prefetch_key] = asyncio.create_task(
                        run_prelaunched_pipeline(
                            worker_index=audit_index,
                            lock=audit_locks[audit_index],
                            download=prefetch_tasks[prefetch_key],
                            event_step_index=event_step_index,
                            subagent_id=subagent_id,
                            subagent_name=subagent_name,
                            representative=representative,
                            citing=citing,
                        )
                    )

        async def cancel_unused_prelaunched_audits() -> None:
            remaining = [*prelaunched_audits.values(), *prefetch_tasks.values()]
            for task in remaining:
                if not task.done():
                    task.cancel()
            if remaining:
                await asyncio.gather(*remaining, return_exceptions=True)
            prelaunched_audits.clear()
            prefetch_tasks.clear()

        stack.push_async_callback(cancel_unused_prelaunched_audits)
        ev_counter = 1
        arrived_count = 0
        for rep, batch, lead in investigation_batches(
            representative_papers, citing_map, evidence_records, query, usage, global_traces
        ):
            rep_hits = sqlite_hits_by_rep.get(rep.paper_id, {})
            valid_for_representative = 0
            for citing in batch:
                await checkpoint()
                if valid_for_representative >= query.max_citing_papers_per_work:
                    break
                if (usage.model_budget and usage.model_calls >= usage.model_budget
                        and citing.paper_id not in rep_hits and (rep.paper_id, citing.paper_id) not in prefetch_tasks):
                    usage.budget_limited = True
                    continue
                t_cite = time.perf_counter()
                ev_id = f"E{ev_counter:02d}"
                ev_counter += 1
                coverage.candidate_citations_attempted += 1
                item_traces = [DecisionTraceEntry(
                    step="候选排序", trigger=citing.title, action=query.cite_selection_rule.value,
                    reason=citing.selection_reason, outcome=f"候选论文编号 {citing.paper_id}，进入正文核查",
                )]
                if lead:
                    dedup_total += 1
                    coverage.target_valid_citations = dedup_total
                    trace = DecisionTraceEntry(
                        step="追踪引用线索", trigger=lead.source.evidence_id,
                        action=f"核查《{citing.title}》对《{rep.title}》的引用",
                        reason="，".join(lead.signals), outcome=ev_id,
                    )
                    item_traces.append(trace)
                    global_traces.append(trace)
                    _emit_step(on_step, step_index=step_idx, batch=3, node_id="node-mcp-search",
                               edge_id="e-sqlite-search", status="active", paper_title=citing.title,
                               duration_ms=0, log_level="DECISION",
                               message=f"从 {trace.trigger} 追踪至 {ev_id}。{trace.reason}。",
                               payload={"decision_tag": trace.step, "total": dedup_total})
                    step_idx += 1

                # 命中 SQLite 精读库：直接汇入终审节点
                if citing.paper_id in rep_hits:
                    usage.reused_records += 1
                    rec = rep_hits[citing.paper_id].model_copy(deep=True)
                    rec.decision_trace = item_traces + [
                        t for t in rec.decision_trace if t.step not in {"候选排序", "追踪引用线索"}
                    ]
                    rec.evidence_id = ev_id
                    rec.target_paper_id = rep.paper_id
                    if rec.valid_citation:
                        check_authors(rec, citing)
                    rec.citing_venue = citing.venue
                    rec.is_influential_s2 = citing.is_influential
                    rec.citing_paper_url = (
                        rec.citing_paper_url
                        if rec.citing_paper_url and rec.citing_paper_url != "N/A"
                        else citing.landing_url or citing.oa_pdf_url or "N/A"
                    )
                    evidence_records.append(rec)
                    if rec.citation_intent == CitationIntent.FULLTEXT_UNAVAILABLE:
                        coverage.fulltext_unavailable += 1
                    else:
                        coverage.fulltext_fetched += 1
                        if rec.include_in_positive_summary:
                            coverage.positive_included += 1
                        elif rec.citation_intent == CitationIntent.DATA_RESOURCE_REUSE:
                            coverage.data_reuse_only += 1
                        elif rec.citation_intent == CitationIntent.BASELINE_COMPARISON:
                            coverage.filtered_baseline += 1
                        else:
                            coverage.filtered_background += 1
                    if not rec.valid_citation:
                        _emit_step(
                            on_step,
                            step_index=step_idx,
                            batch=3,
                            node_id="node-report",
                            edge_id="e-docling-report",
                            status="filtered",
                            paper_title=citing.title,
                            duration_ms=int((time.perf_counter() - t_cite) * 1000),
                            log_level="INFO",
                            message=f"{ev_id} 命中已排除缓存记录，不占有效引用名额。",
                            payload={
                                "evidence_id": ev_id,
                                "arrived": arrived_count,
                                "total": dedup_total,
                                "evidence_record": rec.model_dump(mode="json"),
                                "coverage": coverage.model_dump(mode="json"),
                                "decision_tag": "缓存排除记录",
                            },
                        )
                        step_idx += 1
                        continue
                    valid_for_representative += 1
                    arrived_count += 1
                    coverage.valid_citations_completed = arrived_count
                    _emit_step(
                        on_step,
                        step_index=step_idx,
                        batch=3,
                        node_id="node-report",
                        edge_id="e-docling-report",
                        status="active",
                        paper_title=citing.title,
                        duration_ms=int((time.perf_counter() - t_cite) * 1000),
                        log_level="INFO",
                        message=f"{ev_id} 命中 SQLite 缓存并汇入终审汇总（{arrived_count}/{dedup_total}）",
                        payload={"evidence_id": ev_id, "arrived": arrived_count, "total": dedup_total, "evidence_record": rec.model_dump(mode="json"), "coverage": coverage.model_dump(mode="json"), "decision_tag": f"汇入 {arrived_count}/{dedup_total}"},
                    )
                    step_idx += 1
                    continue

                prefetch_key = (rep.paper_id, citing.paper_id)
                if prefetch_key in prefetch_tasks:
                    search = await prefetch_tasks[prefetch_key]
                else:
                    search = await prefetch_fulltext(rep, citing)
                await checkpoint()

                if search.source is None and use_mcp and use_arxiv:
                    from scholar_agent.agent.mcp_review import find_preprint

                    if paper_search_mcp.session is None:
                        await stack.enter_async_context(paper_search_mcp)
                    new_id = await find_preprint(paper_search_mcp, citing, item_traces)
                    if new_id and not any(f"/pdf/{new_id}" in t.action for t in search.traces):
                        await checkpoint()
                        pending = prelaunched_audits.pop(prefetch_key, None)
                        if pending is not None:
                            await pending
                        prelaunched_assignments.pop(prefetch_key, None)
                        await asyncio.to_thread(search.start_preprint, new_id)
                version_read = search.version
                if search.source is None:
                    coverage.fulltext_unavailable += 1
                    unavail_rec = _unavailable_record(ev_id, rep, search, item_traces)
                    evidence_records.append(unavail_rec)
                    sqlite_store.save_evidence(rep.paper_id, citing.paper_id, model_tag, unavail_rec)
                    _emit_step(
                        on_step,
                        step_index=step_idx,
                        batch=3,
                        node_id="node-mcp-search",
                        edge_id="e-sqlite-search",
                        status="fallback",
                        paper_title=citing.title,
                        duration_ms=int((time.perf_counter() - t_cite) * 1000),
                        log_level="WARN",
                        message=f"{ev_id} 无可用全文，已排除且不占有效引用名额（已核验 {arrived_count}/{dedup_total}）",
                        payload={"evidence_id": ev_id, "intent": "FULLTEXT_UNAVAILABLE", "decision_tag": "无全文停机"},
                    )
                    step_idx += 1
                    _emit_step(
                        on_step,
                        step_index=step_idx,
                        batch=3,
                        node_id="node-report",
                        edge_id="e-search-report",
                        status="active",
                        paper_title=citing.title,
                        duration_ms=int((time.perf_counter() - t_cite) * 1000),
                        log_level="INFO",
                        message=f"{ev_id} 未覆盖记录已送达排除表（有效引用 {arrived_count}/{dedup_total}）",
                        payload={"evidence_id": ev_id, "arrived": arrived_count, "total": dedup_total, "evidence_record": unavail_rec.model_dump(mode="json"), "coverage": coverage.model_dump(mode="json"), "decision_tag": "不占有效引用名额"},
                    )
                    step_idx += 1
                    continue

                # 已找到一篇全文，立即推送到 Docling 精读节点并激活 04-B 状态
                _emit_step(
                    on_step,
                    step_index=step_idx,
                    batch=3,
                    node_id="node-mcp-search",
                    edge_id="e-sqlite-search",
                    status="verified",
                    paper_title=citing.title,
                    duration_ms=int((time.perf_counter() - t_cite) * 1000),
                    log_level="INFO",
                    message=f"{ev_id} 全文已就绪（{version_read}），已送入 Docling 精读。",
                    payload={"evidence_id": ev_id, "version": version_read, "decision_tag": "已获取全文"},
                )
                step_idx += 1
                _emit_step(
                    on_step,
                    step_index=step_idx,
                    batch=3,
                    node_id="node-mcp-docling",
                    edge_id="e-search-docling",
                    status="active",
                    paper_title=citing.title,
                    duration_ms=0,
                    log_level="INFO",
                    message=f"{ev_id} 正在核查 Docling 解析的正文与文内引用。",
                    payload={"evidence_id": ev_id, "decision_tag": "Docling 精读中"},
                )
                step_idx += 1

                try:
                    pipeline_task = prelaunched_audits.get(prefetch_key)
                    if pipeline_task is not None:
                        pipeline_result = await pipeline_task
                        prelaunched_results[prefetch_key] = pipeline_result
                        if pipeline_result.parse_error:
                            raise RuntimeError(pipeline_result.parse_error)
                        parsed_doc = pipeline_result.parsed_document
                        if parsed_doc is None:
                            raise RuntimeError("Docling 未返回结构化文档。")
                        contexts = pipeline_result.contexts
                    else:
                        async with docling_semaphore:
                            await checkpoint()
                            parsed_doc, contexts = await asyncio.to_thread(search.locate, rep)
                except (OSError, RuntimeError, TimeoutError, ValueError) as error:
                    item_traces.extend(search.traces)
                    coverage.parse_failed += 1
                    error_message = (str(error) or type(error).__name__).splitlines()[0][:300]
                    item_traces.append(
                        DecisionTraceEntry(
                            step="全文解析失败",
                            trigger=error_message,
                            action="记录失败并从下一条候选引用补充有效名额",
                            reason="只有成功解析且定位到显式引用语境的论文才计入有效配额",
                            outcome="当前论文不占有效引用名额",
                        )
                    )
                    parse_failure_record = EvidenceRecord(
                        evidence_id=ev_id,
                        target_paper_id=rep.paper_id,
                        valid_citation=False,
                        target_paper_title=rep.title,
                        citing_paper_title=citing.title,
                        citing_paper_url=search.url, pdf_source=search.source,
                        citing_paper_year=citing.year,
                        citing_venue=citing.venue,
                        citing_team=_citing_team_label(citing),
                        version_read=search.version,
                        section_location="全文解析失败",
                        citing_paper_id=citing.paper_id, citing_authors=citing.authors, check_status="PARSE_FAILED",
                        verbatim_quote="", citation_intent=None,
                        include_in_positive_summary=False,
                        decision_trace=item_traces,
                        rationale=f"Docling 解析失败：{error_message}",
                        is_influential_s2=citing.is_influential,
                    )
                    evidence_records.append(parse_failure_record)
                    sqlite_store.save_evidence(
                        rep.paper_id,
                        citing.paper_id,
                        model_tag,
                        parse_failure_record,
                    )
                    _emit_step(
                        on_step,
                        step_index=step_idx,
                        batch=3,
                        node_id="node-mcp-docling",
                        edge_id="e-search-docling",
                        status="fallback",
                        paper_title=citing.title,
                        duration_ms=int((time.perf_counter() - t_cite) * 1000),
                        log_level="WARN",
                        message=f"{ev_id} 全文解析失败，已记录并补充下一篇候选。",
                        payload={
                            "evidence_id": ev_id,
                            "error": error_message,
                            "evidence_record": parse_failure_record.model_dump(mode="json"),
                            "coverage": coverage.model_dump(mode="json"),
                            "decision_tag": "解析失败 · 补充候选",
                        },
                    )
                    step_idx += 1
                    continue
                coverage.fulltext_fetched += 1
                item_traces.extend(search.traces)
                version_read = search.version

                if not contexts:
                    if use_mcp:
                        from scholar_agent.agent.mcp_review import inspect_anchors

                        if docling_mcp.session is None:
                            await stack.enter_async_context(docling_mcp)
                        await inspect_anchors(docling_mcp, search.path, rep, item_traces)
                    coverage.anchor_missing += 1
                    bg_rec = EvidenceRecord(
                        evidence_id=ev_id,
                        target_paper_id=rep.paper_id,
                        valid_citation=False,
                        target_paper_title=rep.title,
                        citing_paper_title=citing.title,
                        citing_paper_url=search.url, pdf_source=search.source,
                        citing_paper_year=citing.year,
                        citing_venue=citing.venue,
                        citing_team=_citing_team_label(citing),
                        version_read=version_read,
                        section_location="未在正文锚点中命中",
                        citing_paper_id=citing.paper_id, citing_authors=citing.authors, check_status="ANCHOR_MISSING",
                        document_sha256=parsed_doc.source_sha256, parser_signature=parsed_doc.parser_signature,
                        parsed_sha256=parsed_digest(parsed_doc),
                        verbatim_quote="", citation_intent=None,
                        include_in_positive_summary=False,
                        decision_trace=item_traces,
                        rationale="正文已解析，尚未定位到目标论文的引用句。",
                        is_influential_s2=citing.is_influential,
                        code_urls=parsed_doc.code_urls,
                        hf_urls=parsed_doc.hf_urls,
                    )
                    evidence_records.append(bg_rec)
                    sqlite_store.save_evidence(rep.paper_id, citing.paper_id, model_tag, bg_rec)
                    _emit_step(
                        on_step,
                        step_index=step_idx,
                        batch=3,
                        node_id="node-report",
                        edge_id="e-docling-report",
                        status="active",
                        paper_title=citing.title,
                        duration_ms=int((time.perf_counter() - t_cite) * 1000),
                        log_level="INFO",
                        message=f"{ev_id} 未定位到显式引文，已排除且不占有效引用名额（{arrived_count}/{dedup_total}）",
                        payload={"evidence_id": ev_id, "arrived": arrived_count, "total": dedup_total, "evidence_record": bg_rec.model_dump(mode="json"), "coverage": coverage.model_dump(mode="json"), "decision_tag": f"汇入 {arrived_count}/{dedup_total}"},
                    )
                    step_idx += 1
                    continue

                primary_ctx = contexts[0]
                if primary_ctx.was_expanded:
                    item_traces.append(
                        DecisionTraceEntry(
                            step="上下文扩展",
                            trigger="单句信息不足",
                            action="向前后扩展读取相邻段落",
                            reason="确认是否真正采用方法",
                            outcome=f"定位章节 {primary_ctx.section_title}",
                        )
                    )
                    _emit_step(
                        on_step,
                        step_index=step_idx,
                        batch=3,
                        node_id="node-mcp-docling",
                        edge_id="e-search-docling",
                        status="active",
                        paper_title=citing.title,
                        duration_ms=int((time.perf_counter() - t_cite) * 1000),
                        log_level="DECISION",
                        message=f"{ev_id} 单句语境不足，已扩展读取 {primary_ctx.section_title} 上下文段落。",
                        payload={"evidence_id": ev_id, "section": primary_ctx.section_title, "decision_tag": "上下文扩展"},
                    )
                    step_idx += 1

                subagent_id = ""
                subagent_name = ""
                if use_llm:
                    assignment = prelaunched_assignments.get(prefetch_key)
                    audit_index = (
                        assignment[0]
                        if assignment is not None
                        else (ev_counter - 2) % len(audit_pool)
                    )
                    subagent_id = assignment[1] if assignment is not None else f"pdf-audit-{audit_index + 1}"
                    subagent_name = (
                        assignment[2]
                        if assignment is not None
                        else f"Citation Audit Subagent {audit_index + 1}"
                    )
                    if prefetch_key not in prelaunched_audits:
                        _emit_step(
                            on_step,
                            step_index=step_idx,
                            batch=3,
                            node_id="node-mcp-docling",
                            edge_id="e-search-docling",
                            status="active",
                            paper_title=citing.title,
                            duration_ms=0,
                            log_level="INFO",
                            message=f"{subagent_name} 正在核查 {ev_id}《{citing.title}》。",
                            payload={
                                "subagent_id": subagent_id,
                                "subagent_name": subagent_name,
                                "task_status": "running",
                                "evidence_id": ev_id,
                                "target_paper_id": rep.paper_id,
                                "target_paper_title": rep.title,
                                "citing_paper_id": citing.paper_id,
                                "citing_paper_title": citing.title,
                                "decision_tag": f"{subagent_name} · 精读中",
                            },
                        )
                        step_idx += 1
                    try:
                        prelaunched_task = prelaunched_audits.pop(prefetch_key, None)
                        if prelaunched_task is not None:
                            pipeline_result = prelaunched_results.get(prefetch_key)
                            if pipeline_result is None:
                                pipeline_result = await prelaunched_task
                                prelaunched_results[prefetch_key] = pipeline_result
                            if pipeline_result.audit_error is not None:
                                raise pipeline_result.audit_error
                            audit_resp = pipeline_result.audit_response
                            if audit_resp is None:
                                raise ValueError("subagent 未返回引文分类结果。")
                        else:
                            async with audit_locks[audit_index]:
                                audit_resp = await audit_contexts(audit_index, rep, citing, contexts, parsed_doc.source_sha256)
                        primary_ctx, intent, quote, rationale, include_positive, traces = audit_resp
                        _emit_step(
                            on_step,
                            step_index=step_idx,
                            batch=3,
                            node_id="node-mcp-docling",
                            edge_id="e-search-docling",
                            status="verified",
                            paper_title=citing.title,
                            duration_ms=int((time.perf_counter() - t_cite) * 1000),
                            log_level="SUCCESS",
                            message=f"{subagent_name} 已完成 {ev_id}，判定为 {intent.value}。",
                            payload={
                                "subagent_id": subagent_id,
                                "subagent_name": subagent_name,
                                "task_status": "completed",
                                "evidence_id": ev_id,
                                "target_paper_id": rep.paper_id,
                                "target_paper_title": rep.title,
                                "citing_paper_id": citing.paper_id,
                                "citing_paper_title": citing.title,
                                "intent": intent.value,
                                "decision_tag": f"{subagent_name} · 已完成",
                            },
                        )
                        step_idx += 1
                    except (TimeoutError, AgnoError, httpx.HTTPError, ValueError) as error:
                        coverage.analysis_failed += 1
                        error_message = type(error).__name__
                        if isinstance(error, ReviewDisagreement):
                            primary_ctx = error.context
                            item_traces.extend(error.traces)
                            error_message = str(error)
                        if isinstance(error, BudgetExhausted):
                            error_message = str(error)
                        item_traces.append(
                            DecisionTraceEntry(
                                step="引文分析故障隔离",
                                trigger=error_message,
                                action="保留引用位置，停止推断",
                                reason="模型请求预算已用完" if isinstance(error, BudgetExhausted) else "审查结果未通过一致性校验或调用未完成",
                                outcome="引用性质待核实",
                            )
                        )
                        incomplete = EvidenceRecord(
                            evidence_id=ev_id, target_paper_id=rep.paper_id, target_paper_title=rep.title,
                            citing_paper_id=citing.paper_id, citing_paper_title=citing.title, citing_authors=citing.authors,
                            citing_paper_url=search.url, pdf_source=search.source,
                            citing_paper_year=citing.year, version_read=version_read, context=primary_ctx,
                            section_location=primary_ctx.section_title, verbatim_quote=primary_ctx.sentence,
                            document_sha256=parsed_doc.source_sha256, parser_signature=parsed_doc.parser_signature,
                            parsed_sha256=parsed_digest(parsed_doc),
                            analysis_method=settings.route_label("audit"),
                            check_status="ANALYSIS_FAILED", citation_intent=None, include_in_positive_summary=False,
                            decision_trace=item_traces, rationale=f"引文分析未完成（{error_message}）",
                        )
                        evidence_records.append(incomplete)
                        _emit_step(
                            on_step,
                            step_index=step_idx,
                            batch=3,
                            node_id="node-mcp-docling",
                            edge_id="e-search-docling",
                            status="fallback",
                            paper_title=citing.title,
                            duration_ms=int((time.perf_counter() - t_cite) * 1000),
                            log_level="WARN",
                            message=(
                                f"{ev_id} 引文分析未完成，保留原文供核查。"
                            ),
                            payload={
                                "evidence_id": ev_id,
                                "subagent_id": subagent_id,
                                "subagent_name": subagent_name,
                                "task_status": "failed",
                                "target_paper_id": rep.paper_id,
                                "target_paper_title": rep.title,
                                "citing_paper_id": citing.paper_id,
                                "citing_paper_title": citing.title,
                                "error": error_message,
                                "evidence_record": incomplete.model_dump(mode="json"),
                                "decision_tag": "引文分析未完成",
                            },
                            http_code=504 if isinstance(error, TimeoutError) else None,
                        )
                        step_idx += 1
                        continue
                else:
                    primary_ctx, intent, quote, rationale, include_positive, traces = classify_citation_contexts(
                        rep, citing, contexts, llm=None
                    )
                item_traces.extend(traces)
                if include_positive:
                    coverage.positive_included += 1
                elif intent == CitationIntent.DATA_RESOURCE_REUSE:
                    coverage.data_reuse_only += 1
                elif intent == CitationIntent.BASELINE_COMPARISON:
                    coverage.filtered_baseline += 1
                else:
                    coverage.filtered_background += 1

                record = EvidenceRecord(
                    evidence_id=ev_id,
                    target_paper_id=rep.paper_id,
                    valid_citation=True,
                    target_paper_title=rep.title,
                    citing_paper_title=citing.title,
                    citing_paper_url=search.url, pdf_source=search.source,
                    citing_paper_year=citing.year,
                    citing_venue=citing.venue,
                    citing_team=_citing_team_label(citing),
                    version_read=version_read,
                    section_location=f"{primary_ctx.section_title} (Para {primary_ctx.paragraph_index + 1})",
                    citing_paper_id=citing.paper_id, context=primary_ctx,
                    document_sha256=parsed_doc.source_sha256, parser_signature=parsed_doc.parser_signature,
                    parsed_sha256=parsed_digest(parsed_doc), audit_signature=audit_signature(rep, citing, contexts, model_tag),
                    analysis_method=settings.route_label("audit") if use_llm else "rule",
                    verbatim_quote=quote,
                    citation_intent=intent,
                    include_in_positive_summary=include_positive,
                    decision_trace=item_traces,
                    rationale=rationale,
                    is_influential_s2=citing.is_influential,
                    code_urls=parsed_doc.code_urls,
                    hf_urls=parsed_doc.hf_urls,
                )
                check_authors(record, citing)
                evidence_records.append(record)
                sqlite_store.save_evidence(rep.paper_id, citing.paper_id, model_tag, record)
                arrived_count += 1
                valid_for_representative += 1
                coverage.valid_citations_completed = arrived_count
                _emit_step(
                    on_step,
                    step_index=step_idx,
                    batch=3,
                    node_id="node-mcp-docling",
                    edge_id="e-search-docling",
                    status="verified" if include_positive else "filtered",
                    paper_title=citing.title,
                    duration_ms=int((time.perf_counter() - t_cite) * 1000),
                    log_level="SUCCESS" if include_positive else "INFO",
                    message=f"{ev_id} 精读入库完成：{intent.value}（{primary_ctx.section_title}）",
                    payload={"evidence_id": ev_id, "intent": intent.value, "section": primary_ctx.section_title, "decision_tag": intent.value},
                )
                step_idx += 1
                _emit_step(
                    on_step,
                    step_index=step_idx,
                    batch=3,
                    node_id="node-report",
                    edge_id="e-docling-report",
                    status="active",
                    paper_title=citing.title,
                    duration_ms=int((time.perf_counter() - t_cite) * 1000),
                    log_level="INFO",
                    message=f"{ev_id} 精读结果已送达终审节点，等待全部汇齐后生成报告（{arrived_count}/{dedup_total}）",
                    payload={"evidence_id": ev_id, "arrived": arrived_count, "total": dedup_total, "evidence_record": record.model_dump(mode="json"), "coverage": coverage.model_dump(mode="json"), "decision_tag": f"汇入 {arrived_count}/{dedup_total}"},
                )
                step_idx += 1

            if lead and not valid_for_representative:
                dedup_total -= 1
                coverage.target_valid_citations = dedup_total
            if not lead and valid_for_representative != query.max_citing_papers_per_work:
                global_traces.append(DecisionTraceEntry(
                    step="停止检索", trigger=rep.title, action="保留已核查记录",
                    reason="模型请求已达上限" if usage.budget_limited else "候选论文已用尽",
                    outcome=f"核查到 {valid_for_representative} 篇有效引用",
                ))

        await cancel_unused_prelaunched_audits()

        # 阶段 4：开源生态采集与最终报告生成（batch 4 -> 5）
        t_eco = time.perf_counter()
        _emit_step(
            on_step, step_index=step_idx, batch=3, node_id="node-prestige-eco",
            edge_id="e-sqlite-prestige", status="active", paper_title="作者头衔与机构核验",
            duration_ms=0, log_level="INFO", message=f"核查 {len(authors_by_id)} 篇有效引用的作者身份与头衔来源。",
            payload={"paper_count": len(authors_by_id)},
        )
        step_idx += 1
        eco_traces = []

        async def collect_resources():
            documents = {}
            if query.ecosystem_scope != "positive":
                downloads = await asyncio.gather(*(prefetch_fulltext(rep, rep) for rep in representative_papers))
                for rep, search in zip(representative_papers, downloads, strict=True):
                    eco_traces.extend(search.traces)
                    if search.path:
                        await checkpoint()
                        rep.pdf_source = search.source
                        document = await asyncio.to_thread(parse_pdf_with_docling, search.path, search.version, cache)
                        documents[rep.paper_id] = document
                        rep.code_urls, rep.hf_urls = document.code_urls, document.hf_urls
            client = EcosystemClient(cache, github_token=settings.github_token, hf_token=settings.hf_token)
            with client.client:
                candidates = await asyncio.to_thread(client.collect, query, representative_papers, evidence_records, eco_traces)
                await checkpoint()
                return await asyncio.to_thread(audit_projects, client, candidates, representative_papers,
                                               evidence_records, documents, settings if use_llm else None, eco_traces)

        await checkpoint()
        _, (ecosystem_metrics, ecosystem_excluded) = await asyncio.gather(
            review_teams(agents.get("prestige") if use_llm else None, evidence_records, authors_by_id,
                         cache, settings.tavily_api_key, query.watch_scholars, global_traces, settings),
            collect_resources(),
        )
        global_traces.extend(eco_traces)
        for record in evidence_records:
            record.personal_evaluation = bool(
                record.verified_scholars and record.evidence_id in single_author_ids
                and record.citation_intent == CitationIntent.POSITIVE_EVALUATION
            )
        _emit_step(
            on_step,
            step_index=step_idx,
            batch=3,
            node_id="node-prestige-eco",
            edge_id="e-sqlite-prestige",
            status="verified",
            paper_title="学者身份与开源项目归属核验",
            duration_ms=int((time.perf_counter() - t_eco) * 1000),
            log_level="INFO",
            message=f"{global_traces[-1].outcome}。已采集 {len(ecosystem_metrics)} 个开源项目指标。",
            payload={"ecosystem_count": len(ecosystem_metrics), "positive_included": coverage.positive_included, "decision_tag": f"{len(ecosystem_metrics)} 个开源项目"},
        )
        step_idx += 1

        report_started = time.perf_counter()
        result = InvestigationResult(
            section_version=2,
            query=query,
            resolved_authors=resolved_authors,
            representative_papers=representative_papers,
            evidence_records=evidence_records,
            coverage=coverage,
            ecosystem_metrics=ecosystem_metrics,
            ecosystem_excluded=ecosystem_excluded,
            global_decision_trace=global_traces,
            report_markdown="",
        )
        await checkpoint()
        result.report_markdown = await asyncio.to_thread(
            build_restrained_report, result, None, settings if use_llm else None
        )
        if usage.model_budget:
            reason = "达到上限后停止新的模型请求，保留可复用的原文证据" if usage.budget_limited else "只有实际提交的请求占用预算"
            result.global_decision_trace.append(DecisionTraceEntry(
                step="模型调用预算", trigger=f"单次调研上限 {usage.model_budget} 次",
                action="初审、复核、重试、身份核查与报告共用额度",
                reason=reason, outcome=f"已请求 {usage.model_calls} 次，已核实 {coverage.valid_citations_completed} 条引用",
            ))
            result.report_markdown += f"\n\n模型请求 {usage.model_calls} / {usage.model_budget} 次。{reason}。\n"
        usage.prepared_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        usage.elapsed_ms = round((time.perf_counter() - started) * 1000)
        result.reuse = usage
        await checkpoint()
        await asyncio.to_thread(library.save, result, citing_map)
        await checkpoint()

        sqlite_store.save_decision_traces(f"{query.name}:{int(time.time())}", global_traces)
        out_dir = settings.output_dir / query.name.lower().replace(" ", "_")
        export_outputs(result, out_dir)

        _emit_step(
            on_step,
            step_index=step_idx,
            batch=4,
            node_id="node-report",
            edge_id="e-docling-report",
            status="verified",
            paper_title="已达到模型请求上限" if usage.budget_limited else "报告与证据表已就绪",
            duration_ms=int((time.perf_counter() - report_started) * 1000),
            log_level="SUCCESS",
            message=f"已确认 {arrived_count} 条有效引用，调研报告与证据表已导出至 {out_dir}",
            payload={"output_dir": str(out_dir), "sqlite_stats": sqlite_store.get_stats(),
                     "decision_tag": "已达请求上限" if usage.budget_limited else "报告就绪"},
        )
        return result


def run_agno_investigation(
    query: ScholarQuery,
    settings: Settings,
    use_llm: bool = True,
    use_mcp: bool = True,
    on_step: Callable[[dict[str, Any]], None] | None = None,
    offline: bool = False,
) -> InvestigationResult:
    return asyncio.run(
        _run_agno_investigation_async(
            query=query,
            settings=settings,
            use_llm=use_llm,
            use_mcp=use_mcp,
            on_step=on_step,
            offline=offline,
        )
    )

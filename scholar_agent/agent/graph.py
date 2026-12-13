from typing import TypedDict
from langgraph.graph import END, START, StateGraph

from scholar_agent.clients.fulltext import FulltextSearch, PdfParseFailed
from scholar_agent.agent.credentials import annotate, eligible_authors, identity, reviewed_sources
from scholar_agent.agent.decisions import (
    classify_citation_contexts,
    deduplicate_citing_papers,
    disambiguate_authors,
    select_representative_papers,
)
from scholar_agent.agent.llm import LLMClient
from scholar_agent.agent.attribution import audit_projects
from scholar_agent.clients.arxiv_client import ArxivClient
from scholar_agent.clients.cache import LocalCache
from scholar_agent.clients.ecosystem import EcosystemClient
from scholar_agent.clients.openalex import OpenAlexClient
from scholar_agent.clients.semantic_scholar import SemanticScholarClient
from scholar_agent.config import Settings
from scholar_agent.models import (
    AuthorCandidate,
    CitationIntent,
    CoverageStats,
    DecisionTraceEntry,
    EvidenceRecord,
    InvestigationResult,
    PaperMetadata,
    RepoMetrics,
    ScholarQuery,
    SearchSource,
)
from scholar_agent.storage.library import parsed_digest
from scholar_agent.report.exporter import build_restrained_report
from scholar_agent.clients.honors import verify_high_impact_scholar


class AgentState(TypedDict):
    query: ScholarQuery
    resolved_authors: list[AuthorCandidate]
    representative_papers: list[PaperMetadata]
    citing_map: dict[str, list[PaperMetadata]]
    evidence_records: list[EvidenceRecord]
    coverage: CoverageStats
    ecosystem_metrics: list[RepoMetrics]
    ecosystem_excluded: list[RepoMetrics]
    global_decision_trace: list[DecisionTraceEntry]
    report_markdown: str


def build_investigation_graph(settings: Settings, use_llm: bool = True):
    cache = LocalCache(settings.cache_dir)
    use_openalex = bool(settings.openalex_api_key)
    oa_client = OpenAlexClient(
        cache,
        api_key=settings.openalex_api_key,
        email=settings.openalex_email,
        timeout=settings.request_timeout,
    )
    s2_client = SemanticScholarClient(cache, api_key=settings.semantic_scholar_api_key, timeout=settings.request_timeout)
    arxiv_client = ArxivClient(cache, timeout=settings.request_timeout)
    llm = LLMClient(settings) if (use_llm and settings.openai_api_key) else None

    def node_disambiguate_scholar(state: AgentState) -> dict:
        query = state["query"]
        if query.author_id:
            source = "OpenAlex" if query.author_id.startswith("A") else "SemanticScholar"
            resolved = [
                AuthorCandidate(
                    author_id=query.author_id,
                    source=source,
                    name=query.name,
                    affiliations=[query.affiliation],
                    accepted=True,
                    reason="输入已指定明确学者编号",
                )
            ]
            traces = [
                DecisionTraceEntry(
                    step="同名消歧",
                    trigger=f"输入指定学者编号 {query.author_id}",
                    action="跳过模糊检索并直接锁定目标学者实体",
                    reason="已提供消歧线索",
                    outcome=f"锁定 {query.name} ({query.author_id})",
                )
            ]
            return {"resolved_authors": resolved, "global_decision_trace": [*state["global_decision_trace"], *traces]}

        if use_openalex:
            candidates = oa_client.search_authors(query.name, limit=10)
        else:
            candidates = s2_client.search_authors(query.name, affiliation_hint=query.affiliation, limit=20)
        resolved, traces = disambiguate_authors(candidates, query)
        return {
            "resolved_authors": resolved,
            "global_decision_trace": [*state["global_decision_trace"], *traces],
        }

    def node_select_works(state: AgentState) -> dict:
        query = state["query"]
        all_works: list[PaperMetadata] = []
        for auth in state["resolved_authors"]:
            if auth.source == "OpenAlex":
                works = oa_client.fetch_author_works(auth.author_id, query.year_from, query.year_to, max_works=100)
            else:
                works = s2_client.fetch_author_works(auth.author_id, query.year_from, query.year_to, max_works=100)
            all_works.extend(works)
        reps = select_representative_papers(all_works, query)
        cov = state["coverage"]
        cov.total_publications = len(all_works)
        cov.representative_papers_count = len(reps)
        return {"representative_papers": reps, "coverage": cov}

    def node_fetch_citations(state: AgentState) -> dict:
        query = state["query"]
        citing_map: dict[str, list[PaperMetadata]] = {}
        raw_total = 0
        dedup_total = 0
        cov = state["coverage"]

        for rep in state["representative_papers"]:
            if rep.openalex_id and use_openalex:
                oa_cites = oa_client.fetch_citing_papers(rep.openalex_id, max_results=query.max_citing_papers_per_work * 2)
                s2_map = (
                    s2_client.fetch_influential_citations(doi=rep.doi, arxiv_id=rep.arxiv_id, limit=50)
                    if settings.semantic_scholar_enabled else {}
                )
                for cp in oa_cites:
                    info = s2_map.get(cp.title.strip().lower())
                    if info:
                        cp.is_influential = info["is_influential"]
                        if not cp.oa_pdf_url and info["oa_pdf_url"]:
                            cp.oa_pdf_url = info["oa_pdf_url"]
                        if not cp.arxiv_id and info["arxiv_id"]:
                            cp.arxiv_id = info["arxiv_id"]
                cites = oa_cites
            else:
                cites = s2_client.fetch_citing_papers(rep.s2_id, limit=query.max_citing_papers_per_work * 2)

            raw_total += len(cites)
            deduped = deduplicate_citing_papers(cites, rep.title)
            deduped.sort(key=lambda p: (p.is_influential, p.cited_by_count), reverse=True)
            selected = deduped[: query.max_citing_papers_per_work]
            dedup_total += len(selected)
            citing_map[rep.paper_id] = selected

        cov.candidate_citations_raw = raw_total
        cov.candidate_citations_deduped = dedup_total
        return {"citing_map": citing_map, "coverage": cov}

    def node_inspect_citations(state: AgentState) -> dict:
        records: list[EvidenceRecord] = []
        global_traces = list(state["global_decision_trace"])
        cov = state["coverage"]
        ev_idx = 1

        for rep in state["representative_papers"]:
            citing_list = state["citing_map"].get(rep.paper_id, [])
            for cp in citing_list:
                ev_id = f"E{ev_idx:02d}"
                ev_idx += 1

                cov.candidate_citations_attempted += 1
                search = FulltextSearch(
                    cp, cache, arxiv_client, timeout=settings.request_timeout,
                    use_arxiv=SearchSource.ARXIV in state["query"].sources, tavily_api_key=settings.tavily_api_key,
                ).start()
                item_traces = search.traces

                parsed_doc = None
                if search.source is not None:
                    try:
                        parsed_doc, contexts = search.locate(rep)
                    except PdfParseFailed as error:
                        cov.parse_failed += 1
                        rationale = str(error)
                else:
                    cov.fulltext_unavailable += 1
                    rationale = "未能获取可用开放全文，停止内容推断。"

                if parsed_doc is None:
                    unavailable = search.source is None
                    global_traces.extend(item_traces)
                    records.append(
                        EvidenceRecord(
                            evidence_id=ev_id,
                            target_paper_id=rep.paper_id,
                            valid_citation=False,
                            target_paper_title=rep.title,
                            citing_paper_title=cp.title,
                            citing_paper_url=search.url,
                            pdf_source=search.source,
                            citing_authors=cp.authors,
                            citing_paper_year=cp.year,
                            citing_venue=cp.venue,
                            version_read=search.version, citing_paper_id=cp.paper_id,
                            check_status="UNAVAILABLE" if unavailable else "PARSE_FAILED",
                            section_location="未获取全文" if unavailable else "全文解析失败",
                            verbatim_quote="",
                            citation_intent=CitationIntent.FULLTEXT_UNAVAILABLE if unavailable else None,
                            include_in_positive_summary=False,
                            decision_trace=item_traces,
                            rationale=rationale,
                            is_influential_s2=cp.is_influential,
                        )
                    )
                    continue

                cov.fulltext_fetched += 1
                cp.code_urls = parsed_doc.code_urls
                cp.hf_urls = parsed_doc.hf_urls

                chosen, intent, quote, rationale, include_pos, ctx_traces = classify_citation_contexts(
                    rep, cp, contexts, llm
                )
                item_traces.extend(ctx_traces)
                global_traces.extend(item_traces)

                if chosen is None:
                    cov.anchor_missing += 1
                    intent = None
                elif include_pos:
                    cov.positive_included += 1
                elif intent == CitationIntent.DATA_RESOURCE_REUSE:
                    cov.data_reuse_only += 1
                elif intent == CitationIntent.BASELINE_COMPARISON:
                    cov.filtered_baseline += 1
                else:
                    cov.filtered_background += 1

                cov.valid_citations_completed += int(chosen is not None)
                sec_loc = f"{chosen.section_title} (Para {chosen.paragraph_index + 1})" if chosen else "全文未匹配到显式锚点"
                records.append(
                    EvidenceRecord(
                        evidence_id=ev_id,
                        target_paper_id=rep.paper_id,
                        valid_citation=chosen is not None,
                        target_paper_title=rep.title,
                        citing_paper_title=cp.title,
                        citing_paper_url=search.url, pdf_source=search.source, citing_paper_id=cp.paper_id,
                        check_status="VERIFIED" if chosen else "ANCHOR_MISSING", context=chosen,
                        document_sha256=parsed_doc.source_sha256, parser_signature=parsed_doc.parser_signature,
                        parsed_sha256=parsed_digest(parsed_doc), analysis_method=settings.route_label("audit") if llm else "rule",
                        citing_paper_year=cp.year,
                        citing_venue=cp.venue,
                        version_read=search.version,
                        section_location=sec_loc,
                        verbatim_quote=quote,
                        citation_intent=intent,
                        include_in_positive_summary=include_pos,
                        decision_trace=item_traces,
                        rationale=rationale,
                        is_influential_s2=cp.is_influential,
                        code_urls=cp.code_urls,
                        hf_urls=cp.hf_urls,
                    )
                )
                authors = eligible_authors(cp.authors, {state["query"].name, *(a.name for a in state["resolved_authors"])},
                                           {a.author_id for a in state["resolved_authors"]})
                sources = reviewed_sources().copy()
                if chosen:
                    credentials, verification_traces = verify_high_impact_scholar(authors, settings.tavily_api_key)
                    sources.update({identity(c): c for c in credentials})
                    records[-1].decision_trace.extend(verification_traces)
                    global_traces.extend(verification_traces)
                annotate(records[-1], authors, sources)
                records[-1].personal_evaluation = bool(
                    records[-1].verified_scholars and len(cp.authors) == 1 and intent == CitationIntent.POSITIVE_EVALUATION
                )

        return {
            "evidence_records": records,
            "coverage": cov,
            "global_decision_trace": global_traces,
        }

    def node_collect_ecosystem(state: AgentState) -> dict:
        traces = list(state["global_decision_trace"])
        client = EcosystemClient(cache, github_token=settings.github_token, hf_token=settings.hf_token)
        with client.client:
            metrics = client.collect(state["query"], state["representative_papers"], state["evidence_records"], traces)
            metrics, excluded = audit_projects(client, metrics, state["representative_papers"],
                                               state["evidence_records"], {}, settings if llm else None, traces)
        return {"ecosystem_metrics": metrics, "ecosystem_excluded": excluded, "global_decision_trace": traces}

    def node_generate_report(state: AgentState) -> dict:
        result = InvestigationResult(
            query=state["query"],
            resolved_authors=state["resolved_authors"],
            representative_papers=state["representative_papers"],
            evidence_records=state["evidence_records"],
            coverage=state["coverage"],
            ecosystem_metrics=state["ecosystem_metrics"],
            ecosystem_excluded=state["ecosystem_excluded"],
            global_decision_trace=state["global_decision_trace"],
        )
        report_md = build_restrained_report(result, llm, settings if use_llm else None)
        return {"report_markdown": report_md}

    graph = StateGraph(AgentState)
    graph.add_node("disambiguate_scholar", node_disambiguate_scholar)
    graph.add_node("select_works", node_select_works)
    graph.add_node("fetch_citations", node_fetch_citations)
    graph.add_node("inspect_citations", node_inspect_citations)
    graph.add_node("collect_ecosystem", node_collect_ecosystem)
    graph.add_node("generate_report", node_generate_report)

    graph.add_edge(START, "disambiguate_scholar")
    graph.add_edge("disambiguate_scholar", "select_works")
    graph.add_edge("select_works", "fetch_citations")
    graph.add_edge("fetch_citations", "inspect_citations")
    graph.add_edge("inspect_citations", "collect_ecosystem")
    graph.add_edge("collect_ecosystem", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()

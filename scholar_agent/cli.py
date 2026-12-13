import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from scholar_agent.agent.agno_team import run_agno_investigation
from scholar_agent.config import load_settings
from scholar_agent.models import InvestigationResult, ScholarQuery
from scholar_agent.report.exporter import export_paths
from scholar_agent.storage.library import ResearchLibrary

app = typer.Typer(help="著名学者引用智能体系统命令行入口")
console = Console()


def presets(name: str) -> list[ScholarQuery]:
    entries = json.loads(Path(__file__).with_name("presets.json").read_bytes())
    selected = [entry for entry in entries if name.casefold() in {
        "all", entry["id"], entry["zhName"], entry["name"].casefold(),
    }]
    if not selected:
        raise typer.BadParameter("预设可选俞凯、陈露、王瑞或 all。自定义调研请使用 run。")
    return [ScholarQuery.model_validate(item) for item in selected]


@app.command("mcp")
def serve_mcp():
    """通过标准输入输出提供只读的调研结果、原文证据和开源项目检索。"""
    from scholar_agent.mcp_server import main

    main()


@app.command()
def prepare(
    name: str = typer.Argument("俞凯", help="教师中文名、英文名或 all"),
    refresh: bool = typer.Option(False, help="重新检查来源并补查未完成记录，复用合格的精读证据"),
    status: bool = typer.Option(False, help="只核验资料库，不访问外部服务"),
) -> None:
    """按网页预设提前准备本地资料。相同条件且资料可用时跳过联网调研。"""
    settings = load_settings()
    for query in presets(name):
        library = ResearchLibrary(settings, query, use_llm=True, use_mcp=False)
        state = library.status()
        if not status and (refresh or not state.ready):
            result = run_agno_investigation(query, settings, use_mcp=False)
            console.print(f"{query.name} 复用 {result.reuse.reused_records} 条有效引用，模型请求 {result.reuse.model_calls} 次。")
            state = library.status()
            if not state.ready:
                raise ValueError(state.reason)
        if state.ready:
            console.print(f"{query.name} 已核验 {state.documents} 份全文，{state.records} 条记录中有 "
                          f"{state.pending} 条待核查。资料生成于 {state.prepared_at}。")
        else:
            console.print(f"{query.name} {state.reason}")


@app.command()
def deliver(
    name: str = typer.Argument("俞凯", help="教师姓名或 all"),
    refresh: bool = typer.Option(False, help="联网补查，复用已核实的原文判断"),
    offline: bool = typer.Option(False, help="禁止联网，只使用已备齐的资料与评测预测"),
    labels: Path | None = typer.Option(None, exists=True, dir_okay=False, help="导入有来源标记的分类标注"),
    semantic_labels: Path | None = typer.Option(None, exists=True, dir_okay=False, help="导入有来源标记的语义核验"),
) -> None:
    """核对预设资料、运行三组评测、生成交互报告与 A4 打印版。"""
    from scholar_agent.clients.cache import LocalCache
    from scholar_agent.evaluate import evaluate
    from scholar_agent.report.assessment import evidence_signature
    from scholar_agent.report.exporter import export_outputs
    from scholar_agent.report.printing import publish_report
    from scholar_agent.verify import verify_export

    if offline and refresh:
        raise typer.BadParameter("离线复核无法同时联网补查。")
    queries = presets(name)
    if len(queries) > 1 and (labels or semantic_labels):
        raise typer.BadParameter("请逐位教师指定相应的标注文件。")
    settings = load_settings()
    for query in queries:
        directory = settings.output_dir / query.name.lower().replace(" ", "_")
        path = directory / "investigation_result.json"
        library = ResearchLibrary(settings, query, True, False)
        if offline or (not refresh and library.status().ready):
            result = library.read()
            if not path.exists() or evidence_signature(InvestigationResult.model_validate_json(
                    path.read_bytes())) != evidence_signature(result):
                export_outputs(result, directory)
        else:
            result = run_agno_investigation(query, settings, use_mcp=False)
        verify_export(directory, LocalCache(settings.cache_dir))
        if result.distinct_citing_papers >= 30:
            existing = directory / "evaluation" / "ai_review.json"
            selected = labels or (existing if existing.is_file() else None)
            semantic_file = directory / "evaluation" / "ai_semantic.json"
            selected_semantics = semantic_labels or (semantic_file if semantic_file.is_file() and not labels else None)
            evaluate(path, selected, offline=offline, semantic_labels=selected_semantics)
            evaluate(path, prepare_semantic=True)
        elif labels or semantic_labels:
            raise ValueError("独立有效论文不足 30 篇，无法使用这批评测标注。")
        pdf = publish_report(directory, settings)
        verify_export(directory)
        console.print(f"{query.name} 已生成 {pdf.with_suffix('.html')} 与 {pdf}")


@app.command()
def publish(directory: Path = typer.Argument(..., exists=True, file_okay=False)) -> None:
    """从已导出的证据和评测结果重建 HTML 与 PDF，无需调用模型。"""
    from scholar_agent.report.printing import publish_report

    console.print(publish_report(directory, load_settings()))


@app.command()
def lookup(
    keyword: str = typer.Argument(..., help="题名、作者、章节、引用内容或论文编号"),
    name: str = typer.Option("俞凯", help="教师姓名"),
    limit: int = typer.Option(10, min=1, max=100),
) -> None:
    """在已核查记录和候选目录中检索，回查原文，无需联网。"""
    if not keyword.strip():
        raise typer.BadParameter("请输入检索词")
    settings = load_settings()
    for query in presets(name):
        library = ResearchLibrary(settings, query, use_llm=True, use_mcp=False)
        for hit in library.lookup(keyword.strip(), limit):
            console.print(hit, markup=False)


@app.command()
def run(
    name: str = typer.Option("Kai Yu", help="目标学者姓名"),
    affiliation: str = typer.Option("Shanghai Jiao Tong University", help="目标学者所属机构"),
    author_id: str = typer.Option("", help="可选学者编号（OpenAlex 或 Semantic Scholar Author ID）"),
    orcid: str = typer.Option("", help="目标学者 ORCID"),
    homepage: str = typer.Option("", help="目标学者主页"),
    title_terms: str = typer.Option("", help="标题关键词，使用英文逗号分隔"),
    later_years_only: bool = typer.Option(False, help="限后续年份"),
    prefer_open_access: bool = typer.Option(False, help="优先核查开放全文"),
    year_from: int = typer.Option(2018, help="代表作检索起始年份"),
    year_to: int = typer.Option(2026, help="代表作检索结束年份"),
    max_reps: int = typer.Option(3, help="筛选代表作篇数上限"),
    max_cites: int = typer.Option(5, help="每篇代表作核查后续引用篇数上限"),
    sources: str = typer.Option("OpenAlex,arXiv,Crossref", help="以逗号分隔的学术检索来源"),
    rep_rule: str = typer.Option("顶会期刊与高被引综合", help="代表作筛选规则"),
    cite_rule: str = typer.Option("影响力引用与高被引优先", help="引用文献筛选规则"),
    focus_topics: str = typer.Option("", help="以逗号分隔的研究方向关键词"),
    watch_scholars: str = typer.Option("", help="关注引用者姓名，用逗号分隔"),
    ecosystem_types: str = typer.Option("repository,model,dataset", help="开源资源类型，逗号分隔"),
    ecosystem_scope: str = typer.Option("all", help="来源范围 all、representatives、positive 或 papers"),
    ecosystem_search_limit: int = typer.Option(12, min=0, max=30, help="每篇代表作每类资源的平台补查数量"),
    model_budget: int | None = typer.Option(None, min=0, max=500, help="单次调研模型请求总上限，0 仅遵守速率限制"),
    followup_limit: int | None = typer.Option(None, min=0, max=30, help="全部代表作共享的追加核查篇数上限"),
    use_llm: bool = typer.Option(True, help="是否启用 Agno 智能体推理（需配置模型密钥）"),
    use_mcp: bool = typer.Option(False, help="是否挂载 paper-search-mcp 与 docling-mcp 服务"),
    query_from: Path | None = typer.Option(None, exists=True, dir_okay=False, help="复用 investigation_result.json 中的全部查询条件"),
    offline: bool = typer.Option(False, help="只使用本地资料库，重新校验 PDF 和引文，不发送外部请求"),
) -> None:
    settings = load_settings()
    query = InvestigationResult.model_validate_json(query_from.read_bytes()).query if query_from else ScholarQuery(
        name=name,
        affiliation=affiliation,
        author_id=author_id,
        orcid=orcid, homepage_url=homepage,
        title_terms=[term.strip() for term in title_terms.split(",") if term.strip()],
        later_years_only=later_years_only, prefer_open_access=prefer_open_access,
        year_from=year_from,
        year_to=year_to,
        max_representative_papers=max_reps,
        max_citing_papers_per_work=max_cites,
        sources=[source.strip() for source in sources.split(",") if source.strip()],
        rep_selection_rule=rep_rule,
        cite_selection_rule=cite_rule,
        focus_topics=[topic.strip() for topic in focus_topics.replace("、", ",").split(",") if topic.strip()],
        watch_scholars=watch_scholars.replace("、", ",").replace("，", ",").split(","),
        ecosystem_types=[kind.strip() for kind in ecosystem_types.split(",") if kind.strip()],
        ecosystem_scope=ecosystem_scope, ecosystem_search_limit=ecosystem_search_limit,
    )

    if model_budget is not None:
        query.model_budget = model_budget
    if followup_limit is not None:
        query = ScholarQuery.model_validate({**query.model_dump(), "followup_limit": followup_limit})
    mode = "离线复核" if offline else "在线调研"
    console.print(f"[bold blue]{mode}[/bold blue] {query.name} ({query.affiliation})")
    result = run_agno_investigation(query=query, settings=settings, use_llm=use_llm, use_mcp=use_mcp, offline=offline)

    root = settings.output_dir / "offline" if offline else settings.output_dir
    out_dir = root / query.name.lower().replace(" ", "_")
    paths = export_paths(out_dir)

    table = Table(title="调研覆盖统计")
    table.add_column("指标", style="cyan")
    table.add_column("数值", style="green")
    table.add_row("消歧保留学者实体", str(len(result.resolved_authors)))
    table.add_row("筛选代表作", str(result.coverage.representative_papers_count))
    table.add_row(
        "有效引用完成",
        f"{result.coverage.valid_citations_completed}/{result.coverage.target_valid_citations}",
    )
    table.add_row("实际核查候选", str(result.coverage.candidate_citations_attempted))
    table.add_row("正文解析成功", str(result.coverage.fulltext_fetched))
    table.add_row("独立有效论文", str(result.distinct_citing_papers))
    table.add_row("无全文记录", str(result.coverage.fulltext_unavailable))
    table.add_row("纳入正向结论", str(result.coverage.positive_included))
    table.add_row("复用有效引用", str(result.reuse.reused_records))
    table.add_row("模型请求次数", str(result.reuse.model_calls))
    table.add_row("核查耗时", f"{result.reuse.elapsed_ms / 1000:.2f} 秒")
    console.print(table)

    for label, p in paths.items():
        console.print(f"[green]{label}:[/green] {p}")


@app.command()
def verify(directory: Path, local: bool = typer.Option(False, help="比对本地 PDF 哈希与 Docling 段落")) -> None:
    from scholar_agent.clients.cache import LocalCache
    from scholar_agent.verify import verify_export

    result = verify_export(directory, LocalCache(load_settings().cache_dir) if local else None)
    console.print(f"核验通过，共 {len(result.evidence_records)} 条记录，{result.distinct_citing_papers} 篇独立有效论文。")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="监听地址"),
    port: int = typer.Option(8000, help="监听端口"),
    open_browser: bool = typer.Option(False, help="服务就绪后自动打开浏览器"),
) -> None:
    import threading
    import time
    import webbrowser
    import httpx
    import uvicorn

    if open_browser:
        def _wait_and_open() -> None:
            health_url = f"http://{host}:{port}/api/health"
            for _ in range(60):
                try:
                    if httpx.get(health_url, timeout=1.5).status_code == 200:
                        webbrowser.open(f"http://{host}:{port}")
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)

        threading.Thread(target=_wait_and_open, daemon=True).start()

    service_url = f"http://{host}:{port}"
    console.print(f"[bold green]TraceCite 服务地址：[/bold green]{service_url}")
    console.print("[dim]请保持当前终端运行；需要停止服务时按 Ctrl+C。[/dim]")
    uvicorn.run(
        "scholar_agent.server:app",
        host=host,
        port=port,
        reload=False,
        access_log=True,
    )


if __name__ == "__main__":
    app()

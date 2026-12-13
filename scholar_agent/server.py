import asyncio
import json
import logging
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import quote

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.os import AgentOS
from agno.skills import LocalSkills, Skills
from agno.team import Team, TeamMode
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from playwright.sync_api import Error as BrowserError
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, ValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from scholar_agent.agent.agno_team import (
    _build_agno_model,
    _run_agno_investigation_async,
)
from scholar_agent.config import academic_source_status, load_settings
from scholar_agent.agent.credentials import INSTRUCTIONS
from scholar_agent.agent.run_control import RunControl, current_control
from scholar_agent.evaluate import ReviewSet, SemanticReviewSet, evaluate
from scholar_agent.models import InvestigationResult, ScholarQuery
from scholar_agent.report.assessment import assessment, evaluation_dir
from scholar_agent.report.exporter import render_html, scholar_name
from scholar_agent.report.printing import print_pdf
from scholar_agent.verify import verify_export
from scholar_agent.storage.sqlite_store import ScholarSQLiteStore, build_sqlite_agent_tools
from scholar_agent.storage.library import LibraryStatus, ResearchLibrary


def _create_agent_os() -> AgentOS:
    settings = load_settings()
    db = SqliteDb(id="scholar-audit-db", db_file=str(settings.cache_dir / "agno_sessions.db"))
    sqlite_store = ScholarSQLiteStore(settings.cache_dir / "scholar_audit.db")
    sqlite_tools = build_sqlite_agent_tools(sqlite_store)
    skills = Skills(loaders=[LocalSkills(str(settings.skills_dir), validate=False)])
    model = _build_agno_model(settings, offline=True)

    disambiguation_agent = Agent(
        id="scholar-disambiguation-agent",
        name="ScholarDisambiguationAgent",
        role="同名学者消歧与代表作筛选智能体",
        model=model,
        db=db,
        skills=skills,
        instructions=[
            "参考 paper-lookup 与 literature-review 技能核验学者机构、ORCID 与代表作列表。",
        ],
    )

    retrieval_agent = Agent(
        id="citation-retrieval-agent",
        name="CitationRetrievalAgent",
        role="后续引用检索与预印本降级智能体",
        model=model,
        db=db,
        skills=skills,
        instructions=[
            "遵循 paper-search 与 fulltext-acquisition 技能检索后续引用论文并执行开放获取降级。",
        ],
    )

    pdf_audit_agent = Agent(
        id="pdf-citation-audit-agent",
        name="PdfCitationAuditAgent",
        role="Docling 结构化正文解析与引文意图核查智能体",
        model=model,
        db=db,
        skills=skills,
        instructions=[
            "遵循 citation-verification 技能区分方法采用、数据集复用、基线对比与背景提及。",
        ],
    )

    prestige_agent = Agent(
        id="scholar-prestige-agent",
        name="ScholarPrestigeAgent",
        role="高声望学者核验与开源生态调研智能体",
        model=_build_agno_model(settings, "credentials", offline=True),
        db=db,
        skills=skills,
        instructions=INSTRUCTIONS,
    )

    coordinator_team = Team(
        id="scholar-citation-coordinator",
        name="ScholarCitationCoordinator",
        mode=TeamMode.coordinate,
        model=_build_agno_model(settings, "report", offline=True),
        db=db,
        tools=sqlite_tools,
        skills=skills,
        members=[disambiguation_agent, retrieval_agent, pdf_audit_agent, prestige_agent],
        instructions=[
            "先查询本地 SQLite 精读证据库，复用筛选范围内已精读记录，仅对缺口论文派发并行子智能体精读并写回 SQLite，最后汇总输出调研报告。",
        ],
        show_members_responses=True,
    )

    return AgentOS(
        id="scholar-audit-os",
        description="基于 Agno AgentOS、Skills 与双 MCP 的著名学者引用调研多智能体系统",
        db=db,
        teams=[coordinator_team],
        agents=[disambiguation_agent, retrieval_agent, pdf_audit_agent, prestige_agent],
    )


agent_os = _create_agent_os()
app = agent_os.get_app()

@asynccontextmanager
async def _lifespan(target_app: FastAPI):
    target_app.state.preloaded_agents = None
    yield


app.router.lifespan_context = _lifespan

app.add_middleware(
    CORSMiddleware,
    allow_origins=["null"],
    allow_origin_regex=r"https?://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]+)?",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Report-Filename"],
)

dist_dir = Path(__file__).resolve().parents[1] / "frontend" / "dist"


@app.middleware("http")
async def serve_frontend_root(request: Request, call_next):
    if request.url.path == "/" and request.method in {"GET", "HEAD"} and dist_dir.exists():
        return FileResponse(dist_dir / "index.html")
    return await call_next(request)


def preset_matches(profile: ScholarQuery, query: ScholarQuery) -> bool:
    return (profile.model_dump(exclude={"sources"}) == query.model_dump(exclude={"sources"})
            and set(profile.sources) == set(query.sources))


def _format_sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = load_settings()
    return {
        "status": "ok",
        "runtime": "agno-agent-os",
        "team_id": "scholar-citation-coordinator",
        "mcp_servers": ["paper-search-mcp", "docling-mcp"],
        "mcp_startup": "on_investigation",
        "skills_dir": "skills",
        "academic_sources": academic_source_status(settings),
    }


@app.get("/api/config/status")
def config_status() -> dict[str, Any]:
    settings = load_settings()
    return {
        "academic_sources": academic_source_status(settings),
        "llm_configured": bool(settings.openai_api_key),
        "model_routes": settings.routes(),
        "ecosystem": {
            "github": "configured" if settings.github_token else "public",
            "hugging_face": "configured" if settings.hf_token else "public",
            "tavily": "configured" if settings.tavily_api_key else "missing",
        },
    }


@app.get("/api/cache/stats")
def cache_stats() -> dict[str, Any]:
    settings = load_settings()
    store = ScholarSQLiteStore(settings.cache_dir / "scholar_audit.db")
    return store.get_stats()


def checked_assessment(name: str, result: InvestigationResult | None = None, *, validation: bool = False):
    try:
        root = load_settings().output_dir
        if validation or result and result.query.candidate_ids:
            root /= "validation"
        directory = evaluation_dir(root, name)
        return directory, assessment(directory, result)
    except ValueError as error:
        raise HTTPException(422, detail=str(error)) from error


@app.post("/api/report/{format_name}")
def download_report(format_name: str, result: InvestigationResult):
    if format_name not in {"html", "pdf"}:
        raise HTTPException(404, detail="请选择 HTML 或 PDF")
    _, data = checked_assessment(result.query.name, result)
    try:
        html = render_html(result, data)
        body = print_pdf(html, load_settings(), result) if format_name == "pdf" else html.encode()
    except ValueError as error:
        raise HTTPException(422, detail=str(error)) from error
    except BrowserError as error:
        raise HTTPException(503, detail="打印服务启动失败，请检查 REPORT_BROWSER 与本机浏览器安装。") from error
    kind = "独立验证集" if result.query.candidate_ids else "后续引用调研"
    filename = quote(f"{scholar_name(result)}-{kind}.{format_name}", safe="")
    return Response(
        content=body, media_type="application/pdf" if format_name == "pdf" else "text/html",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}",
                 "X-Report-Filename": filename, "Cache-Control": "no-store"},
    )


def assessment_status(data):
    if data is None:
        return {"available": False, "source": "", "semantic_source": None,
                "sample_id": "", "metrics": None, "disagreements": 0}
    return {"available": True, "disagreements": len(data["disagreements"]),
            **{key: data[key] for key in ("source", "semantic_source", "sample_id", "metrics", "score_scope", "development")}}


@app.get("/api/evaluation/status")
def evaluation_status(name: str, validation: bool = False):
    return assessment_status(checked_assessment(name, validation=validation)[1])


@app.post("/api/evaluation/status")
def matching_evaluation_status(result: InvestigationResult):
    return assessment_status(checked_assessment(result.query.name, result)[1])


class ScoringRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    result: InvestigationResult
    labels: ReviewSet
    semantic_labels: SemanticReviewSet | None = None
    use_excerpts: bool = False


_scoring = Lock()


@app.post("/api/evaluation/score")
def score_evaluation(request: ScoringRequest):
    with _scoring:
        result = request.result
        directory, current = checked_assessment(result.query.name, result)
        if current is None or current["sample_id"] != request.labels.sample_id:
            raise HTTPException(409, detail="标注或调研结果与当前评测样本不一致，请核对样本编号。")
        if request.semantic_labels and request.semantic_labels.sample_id != current["sample_id"]:
            raise HTTPException(409, detail="语义核验与分类标注属于不同样本。")
        try:
            evaluate(directory / "investigation_result.json", request.labels, offline=True,
                     semantic_labels=request.semantic_labels, use_excerpts=request.use_excerpts)
        except FileNotFoundError as exc:
            raise HTTPException(409, detail="缺少评测文件，请核对评测目录和选用的原文范围。") from exc
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc).splitlines()[0]) from exc
        return assessment_status(checked_assessment(result.query.name, result)[1])


@app.get("/api/evaluation/{kind}")
def evaluation_file(kind: str, name: str, sample_id: str, validation: bool = False):
    directory, data = checked_assessment(name, validation=validation)
    if not data or sample_id != data["sample_id"]:
        raise HTTPException(409, detail="评测样本发生变化，请重新加载调研结果。")
    if kind in {"metrics", "disagreements"}:
        return JSONResponse(content=data[kind], headers={
            "Content-Disposition": f'attachment; filename="{kind}.json"', "Cache-Control": "no-store",
        })
    pages = {"labels": "标注.html", "semantic": "语义核验.html"}
    if kind not in pages:
        raise HTTPException(404, detail="未找到该评测文件")
    path = directory / "evaluation" / pages[kind]
    if not path.is_file():
        raise HTTPException(404, detail="本轮尚未生成该核验页面")
    return FileResponse(path, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/api/result/saved")
def saved_result(preset_id: str, validation: bool = False):
    profiles = json.loads(Path(__file__).with_name("presets.json").read_bytes())
    profile = next((entry for entry in profiles if entry["id"] == preset_id), None)
    if profile is None:
        raise HTTPException(404, detail="没有对应的学者预设。")
    query = ScholarQuery.model_validate(profile)
    root = load_settings().output_dir
    directory = evaluation_dir(root / "validation" if validation else root, query.name)
    if not (directory / "investigation_result.json").is_file():
        raise HTTPException(404, detail="当前预设还没有保存的调研结果。")
    try:
        if validation:
            from scholar_agent.validation import check

            result = check(directory)
            query = query.model_copy(update={"candidate_ids": result.query.candidate_ids,
                                             "ecosystem_scope": "representatives", "ecosystem_search_limit": 0})
        else:
            result = verify_export(directory)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, detail="已保存的报告与证据文件不完整或不一致。") from exc
    if not preset_matches(query, result.query):
        raise HTTPException(409, detail="现有结果的查询条件与所选预设不同，请核对调研范围。")
    return JSONResponse(result.model_dump(mode="json"), headers={"Cache-Control": "no-store"})


@app.get("/api/result/latest")
def latest_result() -> JSONResponse:
    settings = load_settings()
    candidates = sorted(
        [*settings.output_dir.glob("*/investigation_result.json"),
         *settings.output_dir.glob("custom/*/investigation_result.json"),
         *settings.output_dir.glob("custom/offline/*/investigation_result.json"),
         *settings.output_dir.glob("offline/*/investigation_result.json")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return JSONResponse(status_code=404, content={"detail": "尚未生成调研结果"})
    data = json.loads(candidates[0].read_text(encoding="utf-8"))
    return JSONResponse(content=data)


def investigation_query(
    name: str = Query(default="Kai Yu"),
    affiliation: str = Query(default="Shanghai Jiao Tong University"),
    author_id: str = Query(default=""),
    orcid: str = Query(default=""),
    homepage_url: str = Query(default=""),
    year_from: int = Query(default=2018),
    year_to: int = Query(default=2026),
    max_reps: int = Query(default=5, ge=1, le=15),
    max_cites: int = Query(default=15, ge=1, le=30),
    sources: str = Query(default="OpenAlex,arXiv,Crossref"),
    rep_rule: str = Query(default="顶会期刊与高被引综合"),
    cite_rule: str = Query(default="影响力引用与高被引优先"),
    focus_topics: str = Query(default=""),
    title_terms: str = Query(default=""),
    later_years_only: bool = Query(default=False),
    prefer_open_access: bool = Query(default=False),
    watch_scholars: str = Query(default=""),
    ecosystem_types: str = Query(default="repository,model,dataset"),
    ecosystem_scope: str = Query(default="all"),
    ecosystem_search_limit: int = Query(default=12, ge=0, le=30),
    model_budget: int = Query(default=0, ge=0, le=500),
    followup_limit: int = Query(default=0, ge=0, le=30),
) -> ScholarQuery:
    fields = dict(
        name=name,
        affiliation=affiliation,
        author_id=author_id,
        orcid=orcid,
        homepage_url=homepage_url,
        title_terms=title_terms.replace("、", ",").replace("，", ",").split(","),
        later_years_only=later_years_only,
        prefer_open_access=prefer_open_access,
        year_from=year_from,
        year_to=year_to,
        max_representative_papers=max_reps,
        max_citing_papers_per_work=max_cites,
        sources=[s.strip() for s in sources.split(",") if s.strip()],
        rep_selection_rule=rep_rule,
        cite_selection_rule=cite_rule,
        focus_topics=[t.strip() for t in focus_topics.replace("、", ",").split(",") if t.strip()],
        watch_scholars=[w.strip() for w in watch_scholars.replace("、", ",").split(",") if w.strip()],
        ecosystem_types=[kind.strip() for kind in ecosystem_types.split(",") if kind.strip()],
        ecosystem_scope=ecosystem_scope, ecosystem_search_limit=ecosystem_search_limit, model_budget=model_budget,
        followup_limit=followup_limit,
    )
    try:
        return ScholarQuery(**fields)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors(include_context=False)) from exc


@app.get("/api/library/status")
def library_status(
    query: ScholarQuery = Depends(investigation_query),
    use_llm: bool = Query(default=True),
    use_mcp: bool = Query(default=False),
) -> LibraryStatus:
    return ResearchLibrary(load_settings(), query, use_llm, use_mcp).status()


active_runs: dict[str, RunControl] = {}


@app.post("/api/investigate/{token}/{action}")
async def control_run(token: str, action: str):
    control = active_runs.get(token)
    if control is None:
        raise HTTPException(404, "当前调研已结束。")
    if action == "pause":
        control.pause()
    elif action == "resume":
        control.resume()
    else:
        raise HTTPException(400, "未知调研操作。")
    return {"paused": not control.ready.is_set()}


@app.get("/api/investigate/stream")
async def investigate_stream(
    query: ScholarQuery = Depends(investigation_query),
    use_llm: bool = Query(default=True),
    use_mcp: bool = Query(default=False),
    offline: bool = Query(default=False),
) -> StreamingResponse:
    settings = load_settings()
    name = query.name
    presets = json.loads(Path(__file__).with_name("presets.json").read_bytes())
    if use_mcp or not use_llm or not any(preset_matches(ScholarQuery.model_validate(p), query) for p in presets):
        settings = settings.model_copy(update={"output_dir": settings.output_dir / "custom"})

    run_id = f"{name.lower().replace(' ', '-')}-{uuid.uuid4().hex[:12]}"
    trace_store = ScholarSQLiteStore(settings.cache_dir / "scholar_audit.db")
    trace_store.start_run(run_id, name, {**query.model_dump(mode="json"), "offline": offline,
                                        "use_llm": use_llm, "use_mcp": use_mcp})

    queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
    control = RunControl()
    token = uuid.uuid4().hex

    def on_step(step_payload: dict[str, Any]) -> None:
        step_payload["runId"] = run_id
        trace_store.save_workflow_event(run_id, step_payload)
        queue.put_nowait(("step", step_payload))

    async def worker() -> None:
        current_control.set(control)
        try:
            if use_llm and not offline and not settings.openai_api_key:
                raise ValueError("模型审查需要在 .env 中配置 OPENAI_PROJECT_KEY 或 Chat Completions 模型参数。")
            result = await _run_agno_investigation_async(
                query=query,
                settings=settings,
                use_llm=use_llm,
                use_mcp=use_mcp,
                offline=offline,
                on_step=on_step,
                preloaded_agents=getattr(app.state, "preloaded_agents", None),
            )
            await control.wait()
            trace_store.finish_run(run_id, "completed")
            await queue.put(("complete", result.model_dump(mode="json")))
        except asyncio.CancelledError:
            trace_store.finish_run(
                run_id,
                "interrupted",
                "SSE 客户端连接关闭，运行已终止。",
            )
            raise
        except Exception as exc:
            error_trace = traceback.format_exc()
            trace_store.finish_run(run_id, "failed", str(exc), error_trace)
            logging.getLogger(__name__).exception("调研失败：%s", query.name)
            await queue.put(("error", {"message": str(exc), "run_id": run_id}))
        finally:
            active_runs.pop(token, None)
            control.resume()
            queue.put_nowait(None)

    async def event_generator():
        active_runs[token] = control
        task = asyncio.create_task(worker())
        try:
            yield _format_sse("control", {"token": token})
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev_name, payload = item
                if ev_name == "step":
                    await control.wait()
                yield _format_sse(ev_name, payload)
        finally:
            active_runs.pop(token, None)
            control.close()
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if dist_dir.exists():
    app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

import hashlib
import json
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

from pydantic import BaseModel

from scholar_agent.agent.decisions import citation_batch_prompt, citation_review_batches
from scholar_agent.clients.cache import LocalCache
from scholar_agent.clients.fulltext import current_source
from scholar_agent.config import Settings
from scholar_agent.models import InvestigationResult, ScholarQuery
from scholar_agent.parser.pdf_parser import find_citation_contexts, load_parsed, parser_signature
from scholar_agent.prompts import CITATION_TEMPLATES, CITATION_TOOLS, LIBRARY_TEMPLATES, prompt_files
from scholar_agent.storage.sqlite_store import ScholarSQLiteStore
from scholar_agent.verify import verify_result


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_versions(*paths: str) -> list[str]:
    root = Path(__file__).resolve().parents[1]
    return [hashlib.sha256((root / relative).read_bytes()).hexdigest() for relative in paths]


def parsed_digest(document) -> str:
    return hashlib.sha256(document.model_dump_json().encode()).hexdigest()


def position_key(prompt_tag, target_id, citing_id, source_sha256, prompt) -> str:
    return digest([prompt_tag, target_id, citing_id, source_sha256, prompt])


def audit_signature(target, citing, contexts, model_tag: str) -> str:
    prompts = [citation_batch_prompt(target, citing, batch, challenge=challenge)
               for batch in citation_review_batches(contexts) for challenge in (False, True)]
    return digest([model_tag, prompts, [ctx.model_dump(mode="json") for ctx in contexts]])


def reusable(record, target, citing, cache: LocalCache, model_tag: str, use_arxiv: bool = True) -> bool:
    if not record or not record.valid_citation or not record.context or not record.audit_signature:
        return False
    if (record.citing_paper_year != citing.year or record.target_paper_title != target.title
            or record.citing_paper_title != citing.title or record.parser_signature != parser_signature()):
        return False
    source = record.pdf_source
    if not current_source(cache, source, citing, use_arxiv):
        return False
    if (source.sha256, source.url, source.version) != (record.document_sha256, record.citing_paper_url, record.version_read):
        return False
    pdf = cache.source_path(source, citing.paper_id, source.url)
    doc = load_parsed(pdf, record.version_read, cache, record.document_sha256)
    if doc is None or parsed_digest(doc) != record.parsed_sha256:
        return False
    contexts = find_citation_contexts(doc, target)
    return record.context in contexts and record.audit_signature == audit_signature(target, citing, contexts, model_tag)


class LibraryStatus(BaseModel):
    ready: bool = False
    prepared_at: str = ""
    expires_at: str = ""
    papers: int = 0
    records: int = 0
    documents: int = 0
    pending: int = 0
    reason: str = ""


class ResearchLibrary:
    def __init__(self, settings: Settings, query: ScholarQuery, use_llm: bool, use_mcp: bool):
        self.cache = LocalCache(settings.cache_dir)
        self.store = ScholarSQLiteStore(settings.cache_dir / "scholar_audit.db")
        params = query.model_dump(mode="json")
        params["sources"] = sorted(params["sources"])
        self.query_key = digest(params)
        model = settings.openai_model if use_llm else "rule"
        protocol = "chat" if settings.chat_completions else "responses"
        engine = [settings.route("audit"), settings.openai_base_url, protocol, version("agno"), bool(CITATION_TOOLS)] if use_llm else [model]
        self.prompt_tag = digest(engine)
        classification = file_versions("agent/decisions.py", *prompt_files(*CITATION_TEMPLATES))
        verification = settings.route("verification") if use_llm else None
        self.model_tag = f"{model}:{digest([engine, verification, parser_signature(), classification])}"
        self.profile = digest([
            self.model_tag, settings.semantic_scholar_enabled,
            [settings.route("report"), settings.route("credentials")] if use_llm else [],
            file_versions("agent/agno_team.py", "agent/credentials.py", "agent/credential_sources.json",
                          "agent/byline.py", "agent/verified_bylines.json", "agent/llm.py",
                          "report/review.py", "parser/pdf_parser.py", "parser/pdf_identity.py", "clients/arxiv_client.py",
                          "clients/academic_search.py", "clients/openalex.py", "clients/semantic_scholar.py",
                          "clients/fulltext.py", "clients/honors.py", "clients/ecosystem.py",
                          "agent/attribution.py", "prompts/attribution.txt",
                          *prompt_files(*LIBRARY_TEMPLATES)),
        ])
        if use_mcp:
            self.profile = digest([self.profile, "mcp", file_versions("agent/mcp_review.py")])
        if query.followup_limit:
            self.profile = digest([self.profile, file_versions("agent/followup.py")])
        self.key = digest([self.query_key, self.profile])

    def save(self, result: InvestigationResult, candidates: dict) -> None:
        verify_result(result, self.cache)
        if not result.coverage.valid_citations_completed:
            return
        prepared = datetime.fromisoformat(result.reuse.prepared_at)
        expires = prepared + timedelta(days=7)
        header = result.model_dump(mode="json", exclude={"evidence_records"})
        records = [row.model_dump(mode="json") for row in result.evidence_records]
        with self.store.connect() as db:
            db.execute(
                """INSERT OR REPLACE INTO library_runs
                   (run_key, query_key, prepared_at, expires_at, header_json, content_sha256)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (self.key, self.query_key, prepared.isoformat(), expires.isoformat(),
                 json.dumps(header, ensure_ascii=False), digest([self.key, header, records])),
            )
            db.execute("DELETE FROM library_records WHERE run_key=?", (self.key,))
            db.executemany(
                """INSERT INTO library_records
                   (run_key, ordinal, target_id, citing_id, status, document_sha256, evidence_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [(self.key, i, r["target_paper_id"], r["citing_paper_id"], r["check_status"],
                  r["document_sha256"], json.dumps(r, ensure_ascii=False)) for i, r in enumerate(records)],
            )
            db.execute("DELETE FROM library_candidates WHERE run_key=?", (self.key,))
            db.executemany(
                """INSERT INTO library_candidates (run_key, target_id, ordinal, citing_id, metadata_json)
                   VALUES (?, ?, ?, ?, ?)""",
                [(self.key, target_id, i, paper.paper_id, paper.model_dump_json())
                 for target_id, papers in candidates.items() for i, paper in enumerate(papers)],
            )

    def read(self) -> InvestigationResult:
        with self.store.connect() as db:
            db.execute("BEGIN")
            entry = db.execute("SELECT * FROM library_runs WHERE run_key=?", (self.key,)).fetchone()
            if entry is None:
                prior = db.execute("SELECT 1 FROM library_runs WHERE query_key=?", (self.query_key,)).fetchone()
                if prior:
                    raise ValueError("模型或核查规则已变化，请启动调研更新资料。")
                raise ValueError("当前范围还没有本地资料，启动调研后将自动保存。")
            if datetime.fromisoformat(entry["expires_at"]) <= datetime.now(timezone.utc):
                raise ValueError("资料超过七天，请启动调研更新来源。")
            header = json.loads(entry["header_json"])
            rows = [json.loads(row[0]) for row in db.execute(
                "SELECT evidence_json FROM library_records WHERE run_key=? ORDER BY ordinal", (self.key,)
            )]
        if digest([self.key, header, rows]) != entry["content_sha256"]:
            raise ValueError("资料库记录校验失败，请重新核查。")
        result = InvestigationResult.model_validate({**header, "evidence_records": rows})
        verify_result(result, self.cache)
        return result

    def status(self) -> LibraryStatus:
        try:
            result = self.read()
        except ValueError as exc:
            return LibraryStatus(reason=str(exc).splitlines()[0])
        prepared = datetime.fromisoformat(result.reuse.prepared_at)
        return LibraryStatus(
            ready=True, prepared_at=prepared.isoformat(), expires_at=(prepared + timedelta(days=7)).isoformat(),
            papers=len(result.representative_papers), records=len(result.evidence_records),
            documents=len({r.document_sha256 for r in result.evidence_records if r.document_sha256}),
            pending=sum(not r.valid_citation for r in result.evidence_records),
        )

    def lookup(self, keyword: str, limit: int) -> list[str]:
        result = self.read()
        targets = {p.paper_id: p.title for p in result.representative_papers}
        evidence = {(r.target_paper_id, r.citing_paper_id): r for r in result.evidence_records}
        matches = []
        with self.store.connect() as db:
            candidates = db.execute(
                """SELECT c.target_id, c.citing_id, c.metadata_json
                   FROM library_candidates c LEFT JOIN library_records r
                     ON c.run_key=r.run_key AND c.target_id=r.target_id AND c.citing_id=r.citing_id
                   WHERE c.run_key=? ORDER BY r.ordinal IS NULL, r.ordinal, c.ordinal""",
                (self.key,),
            )
            for target, citing, data in candidates:
                candidate = json.loads(data)
                record = evidence.get((target, citing))
                fields = [targets[target], candidate["title"], target, citing, candidate["doi"],
                          *(a["name"] for a in candidate["authors"])]
                if record:
                    fields.extend([record.evidence_id, record.section_location, record.verbatim_quote,
                                   record.context.paragraph if record.context else ""])
                if not any(keyword.casefold() in value.casefold() for value in fields):
                    continue
                heading = f"{candidate['title']} → {targets[target]}"
                if record:
                    status = record.citation_intent.value if record.valid_citation else record.check_status
                    matches.append(f"[{record.evidence_id}] {status} · {heading}\n"
                                   f"{record.section_location} {record.verbatim_quote}\n{record.citing_paper_url}")
                else:
                    matches.append(f"候选文献，尚未核查 · {heading}\n{candidate['landing_url']}")
                if len(matches) == limit:
                    break
        return matches

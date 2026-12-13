import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from agno.tools import tool

from scholar_agent.models import AuthorCandidate, DecisionTraceEntry, EvidenceRecord, PaperMetadata


class ScholarSQLiteStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def connect(self):
        with closing(self._connect()) as db, db:
            yield db

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS scholars (
                    author_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    name TEXT NOT NULL,
                    affiliations_json TEXT NOT NULL,
                    works_count INTEGER NOT NULL DEFAULT 0,
                    cited_by_count INTEGER NOT NULL DEFAULT 0,
                    orcid TEXT NOT NULL DEFAULT '',
                    homepage_url TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS representative_papers (
                    paper_id TEXT PRIMARY KEY,
                    author_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    year INTEGER,
                    venue TEXT NOT NULL DEFAULT '',
                    cited_by_count INTEGER NOT NULL DEFAULT 0,
                    doi TEXT NOT NULL DEFAULT '',
                    arxiv_id TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS citation_evidence (
                    cache_key TEXT PRIMARY KEY,
                    target_paper_id TEXT NOT NULL,
                    citing_paper_id TEXT NOT NULL,
                    target_paper_title TEXT NOT NULL,
                    citing_paper_title TEXT NOT NULL,
                    model_tag TEXT NOT NULL,
                    citation_intent TEXT NOT NULL,
                    include_in_positive_summary INTEGER NOT NULL DEFAULT 0,
                    record_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_evidence_target_model
                    ON citation_evidence(target_paper_id, model_tag);

                CREATE TABLE IF NOT EXISTS decision_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step TEXT NOT NULL,
                    trigger TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS investigation_runs (
                    run_id TEXT PRIMARY KEY,
                    scholar_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    query_json TEXT NOT NULL,
                    error_message TEXT NOT NULL DEFAULT '',
                    error_trace TEXT NOT NULL DEFAULT '',
                    started_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workflow_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    event_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_workflow_events_run
                    ON workflow_events(run_id, step_index);

                CREATE TABLE IF NOT EXISTS library_runs (
                    run_key TEXT PRIMARY KEY,
                    query_key TEXT NOT NULL,
                    prepared_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    header_json TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_library_query ON library_runs(query_key);
                CREATE TABLE IF NOT EXISTS library_records (
                    run_key TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    target_id TEXT NOT NULL,
                    citing_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    document_sha256 TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    PRIMARY KEY (run_key, ordinal)
                );
                CREATE TABLE IF NOT EXISTS library_candidates (
                    run_key TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    citing_id TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY (run_key, target_id, ordinal)
                );
                CREATE INDEX IF NOT EXISTS idx_library_paper ON library_candidates(citing_id, target_id);
                """
            )

    @staticmethod
    def make_cache_key(target_paper_id: str, citing_paper_id: str, model_tag: str) -> str:
        return f"{target_paper_id}::{citing_paper_id}::{model_tag}"

    def save_scholars(self, authors: list[AuthorCandidate]) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            for auth in authors:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO scholars (
                        author_id, source, name, affiliations_json,
                        works_count, cited_by_count, orcid, homepage_url, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        auth.author_id,
                        auth.source,
                        auth.name,
                        json.dumps(auth.affiliations, ensure_ascii=False),
                        auth.works_count,
                        auth.cited_by_count,
                        auth.orcid,
                        auth.homepage_url,
                        now,
                    ),
                )

    def save_representative_papers(self, author_id: str, papers: list[PaperMetadata]) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            for paper in papers:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO representative_papers (
                        paper_id, author_id, title, year, venue,
                        cited_by_count, doi, arxiv_id, metadata_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        paper.paper_id,
                        author_id,
                        paper.title,
                        paper.year,
                        paper.venue,
                        paper.cited_by_count,
                        paper.doi,
                        paper.arxiv_id,
                        json.dumps(paper.model_dump(mode="json"), ensure_ascii=False),
                        now,
                    ),
                )

    def query_cached_evidence(
        self,
        target_paper_id: str,
        citing_paper_ids: list[str],
        model_tag: str,
    ) -> dict[str, EvidenceRecord]:
        if not citing_paper_ids:
            return {}
        keys = [self.make_cache_key(target_paper_id, cid, model_tag) for cid in citing_paper_ids]
        placeholders = ",".join("?" for _ in keys)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT citing_paper_id, record_json FROM citation_evidence WHERE cache_key IN ({placeholders})",
                keys,
            ).fetchall()
        found: dict[str, EvidenceRecord] = {}
        for row in rows:
            found[str(row["citing_paper_id"])] = EvidenceRecord(**json.loads(row["record_json"]))
        return found

    def save_evidence(
        self,
        target_paper_id: str,
        citing_paper_id: str,
        model_tag: str,
        record: EvidenceRecord,
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        cache_key = self.make_cache_key(target_paper_id, citing_paper_id, model_tag)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO citation_evidence (
                    cache_key, target_paper_id, citing_paper_id,
                    target_paper_title, citing_paper_title, model_tag,
                    citation_intent, include_in_positive_summary, record_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    target_paper_id,
                    citing_paper_id,
                    record.target_paper_title,
                    record.citing_paper_title,
                    model_tag,
                    record.citation_intent.value if record.citation_intent else "",
                    1 if record.include_in_positive_summary else 0,
                    json.dumps(record.model_dump(mode="json"), ensure_ascii=False),
                    now,
                ),
            )

    def save_decision_traces(self, run_id: str, traces: list[DecisionTraceEntry]) -> None:
        with self.connect() as conn:
            for tr in traces:
                conn.execute(
                    """
                    INSERT INTO decision_traces (run_id, step, trigger, action, reason, outcome, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (run_id, tr.step, tr.trigger, tr.action, tr.reason, tr.outcome, tr.timestamp),
                )

    def start_run(self, run_id: str, scholar_name: str, query: dict[str, Any]) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO investigation_runs (
                    run_id, scholar_name, status, query_json,
                    error_message, error_trace, started_at, updated_at
                ) VALUES (?, ?, 'running', ?, '', '', ?, ?)
                """,
                (run_id, scholar_name, json.dumps(query, ensure_ascii=False), now, now),
            )

    def save_workflow_event(self, run_id: str, event: dict[str, Any]) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO workflow_events (run_id, step_index, event_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    run_id,
                    int(event.get("stepIndex") or 0),
                    json.dumps(event, ensure_ascii=False),
                    now,
                ),
            )

    def finish_run(
        self,
        run_id: str,
        status: str,
        error_message: str = "",
        error_trace: str = "",
    ) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE investigation_runs
                SET status = ?, error_message = ?, error_trace = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (status, error_message, error_trace, now, run_id),
            )

    def get_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            scholars_cnt = conn.execute("SELECT COUNT(*) FROM scholars").fetchone()[0]
            reps_cnt = conn.execute("SELECT COUNT(*) FROM representative_papers").fetchone()[0]
            ev_cnt = conn.execute("SELECT COUNT(*) FROM citation_evidence").fetchone()[0]
            pos_cnt = conn.execute(
                "SELECT COUNT(*) FROM citation_evidence WHERE include_in_positive_summary = 1"
            ).fetchone()[0]
            trace_cnt = conn.execute("SELECT COUNT(*) FROM decision_traces").fetchone()[0]
            prepared, papers, valid = conn.execute(
                """SELECT COUNT(DISTINCT query_key), COUNT(DISTINCT NULLIF(document_sha256,'')),
                          COUNT(DISTINCT CASE WHEN status='VERIFIED' THEN target_id || ':' || citing_id END)
                   FROM library_records JOIN library_runs USING (run_key)"""
            ).fetchone()
            candidates = conn.execute(
                "SELECT COUNT(DISTINCT target_id || ':' || citing_id) FROM library_candidates"
            ).fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "scholars_cached": int(scholars_cnt),
            "representative_papers_cached": int(reps_cnt),
            "evidence_records_cached": int(ev_cnt),
            "positive_evidence_cached": int(pos_cnt),
            "decision_traces_logged": int(trace_cnt),
            "library_queries": prepared,
            "library_documents": papers,
            "library_verified_relations": valid,
            "library_candidates": candidates,
        }


def build_sqlite_agent_tools(store: ScholarSQLiteStore) -> list[Any]:
    # 封装供 Agno 智能体直接调用的 SQLite 精读证据库查写工具
    @tool
    def query_sqlite_evidence_cache(target_paper_id: str, citing_paper_ids: list[str], model_tag: str) -> str:
        """查询本地 SQLite 精读库，返回已命中的引用论文编号列表与待精读缺口列表。"""
        hits = store.query_cached_evidence(target_paper_id, citing_paper_ids, model_tag)
        hit_ids = list(hits.keys())
        miss_ids = [cid for cid in citing_paper_ids if cid not in hits]
        return json.dumps(
            {
                "target_paper_id": target_paper_id,
                "hit_count": len(hit_ids),
                "miss_count": len(miss_ids),
                "hit_ids": hit_ids,
                "miss_ids": miss_ids,
            },
            ensure_ascii=False,
        )

    @tool
    def get_sqlite_cache_summary() -> str:
        """获取本地 SQLite 精读证据库的当前存储统计信息。"""
        return json.dumps(store.get_stats(), ensure_ascii=False)

    return [query_sqlite_evidence_cache, get_sqlite_cache_summary]

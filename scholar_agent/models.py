import re
from datetime import datetime
from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field, computed_field, field_validator, model_validator


class CitationIntent(str, Enum):
    METHOD_ADOPTION = "METHOD_ADOPTION"
    METHOD_EXTENSION = "METHOD_EXTENSION"
    POSITIVE_EVALUATION = "POSITIVE_EVALUATION"
    DATA_RESOURCE_REUSE = "DATA_RESOURCE_REUSE"
    BASELINE_COMPARISON = "BASELINE_COMPARISON"
    BACKGROUND_MENTION = "BACKGROUND_MENTION"
    FULLTEXT_UNAVAILABLE = "FULLTEXT_UNAVAILABLE"


class SearchSource(str, Enum):
    OPENALEX = "OpenAlex"
    SEMANTIC_SCHOLAR = "Semantic Scholar"
    ARXIV = "arXiv"
    CROSSREF = "Crossref"


class RepresentativeSelectionRule(str, Enum):
    VENUE_AND_CITATIONS = "顶会期刊与高被引综合"
    CITATIONS = "总被引次数优先"
    RECENT = "近年代表作优先"


class CitationSelectionRule(str, Enum):
    INFLUENTIAL_AND_CITATIONS = "影响力引用与高被引优先"
    PRESTIGE = "高声望学者团队优先"
    RECENT = "最新发表后续文献优先"


POSITIVE_INTENTS = {
    CitationIntent.METHOD_ADOPTION,
    CitationIntent.METHOD_EXTENSION,
    CitationIntent.POSITIVE_EVALUATION,
}


class ScholarQuery(BaseModel):
    name: str = Field(min_length=1)
    affiliation: str = Field(min_length=1)
    author_id: str = ""
    homepage_url: str = ""
    orcid: str = ""
    year_from: int = Field(default=2015, ge=1800, le=2100)
    year_to: int = Field(default=2026, ge=1800, le=2100)
    max_representative_papers: int = Field(default=5, ge=1, le=15)
    max_citing_papers_per_work: int = Field(default=12, ge=1, le=100)
    sources: list[SearchSource] = Field(
        default_factory=lambda: [
            SearchSource.OPENALEX,
            SearchSource.ARXIV,
            SearchSource.CROSSREF,
        ]
    )
    rep_selection_rule: RepresentativeSelectionRule = RepresentativeSelectionRule.VENUE_AND_CITATIONS
    cite_selection_rule: CitationSelectionRule = CitationSelectionRule.INFLUENTIAL_AND_CITATIONS
    focus_topics: list[str] = Field(default_factory=list)
    title_terms: list[str] = Field(default_factory=list)
    later_years_only: bool = False
    prefer_open_access: bool = False
    watch_scholars: list[str] = Field(default_factory=list)
    ecosystem_types: list[Literal["repository", "model", "dataset"]] = Field(
        default_factory=lambda: ["repository", "model", "dataset"], min_length=1
    )
    ecosystem_scope: Literal["all", "representatives", "positive", "papers"] = "all"
    ecosystem_search_limit: int = Field(default=12, ge=0, le=30)
    followup_limit: int = Field(default=0, ge=0, le=30, exclude_if=lambda n: n == 0)
    model_budget: int = Field(default=0, ge=0, le=500, exclude_if=lambda n: n == 0)
    candidate_ids: dict[str, list[str]] = Field(default_factory=dict, exclude_if=lambda mapping: not mapping)

    @field_validator("name", "affiliation", "author_id", "homepage_url", "orcid")
    @classmethod
    def strip_identity_fields(cls, value: str) -> str:
        return value.strip()

    @field_validator("orcid")
    @classmethod
    def normalize_orcid(cls, value: str) -> str:
        return value.removeprefix("https://orcid.org/").strip()

    @model_validator(mode="after")
    def validate_query_range_and_sources(self) -> "ScholarQuery":
        if self.candidate_ids and self.followup_limit:
            raise ValueError("独立验证集只核查预先登记的论文。")
        if not self.name or self.name in {".", ".."} or re.search(r"[/\\\x00]", self.name):
            raise ValueError("请填写有效的学者姓名。")
        if not self.affiliation:
            raise ValueError("请填写所属机构。")
        self.title_terms = list(dict.fromkeys(term.strip() for term in self.title_terms if term.strip()))
        if self.year_from > self.year_to:
            raise ValueError("year_from 不能晚于 year_to。")
        if not self.sources:
            raise ValueError("至少需要选择一个学术检索来源。")
        self.sources = list(dict.fromkeys(self.sources))
        self.ecosystem_types = [kind for kind in ("repository", "model", "dataset") if kind in self.ecosystem_types]
        self.focus_topics = list(dict.fromkeys(topic.strip() for topic in self.focus_topics if topic.strip()))
        self.watch_scholars = list(dict.fromkeys(name.strip() for name in self.watch_scholars if name.strip()))
        return self


class AuthorCandidate(BaseModel):
    author_id: str
    source: str
    name: str
    affiliations: list[str] = Field(default_factory=list)
    works_count: int = 0
    cited_by_count: int = 0
    orcid: str = ""
    homepage_url: str = ""
    institution_ids: list[str] = Field(default_factory=list)
    affiliation_years: dict[str, list[int]] = Field(default_factory=dict)
    coauthor_sample: list[str] = Field(default_factory=list)
    top_concepts: list[str] = Field(default_factory=list)
    representative_titles: list[str] = Field(default_factory=list)
    disambiguation_score: float = 0.0
    disambiguation_evidence: list[str] = Field(default_factory=list)
    accepted: bool = False
    reason: str = ""


class AuthorInfo(BaseModel):
    author_id: str = ""
    name: str
    affiliation: str = ""
    position: str = ""
    is_corresponding: bool = False


class PaperMetadata(BaseModel):
    pdf_source: "PdfSource | None" = None
    paper_id: str
    first_page: str = ""
    last_page: str = ""
    doi: str = ""
    arxiv_id: str = ""
    openalex_id: str = ""
    s2_id: str = ""
    title: str
    year: int | None = None
    venue: str = ""
    cited_by_count: int = 0
    is_influential: bool = False
    oa_pdf_url: str = ""
    published_pdf_urls: list[str] = Field(default_factory=list)
    alternate_pdf_urls: list[str] = Field(default_factory=list)
    landing_url: str = ""
    authors: list[AuthorInfo] = Field(default_factory=list)
    abstract: str = ""
    code_urls: list[str] = Field(default_factory=list)
    hf_urls: list[str] = Field(default_factory=list)
    metadata_sources: list[str] = Field(default_factory=list)
    selection_score: float = 0.0
    selection_reason: str = ""


class PdfSource(BaseModel):
    url: str
    version: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    checked_at: float
    arxiv_id: str = ""
    doi: str = ""
    identity: str
    metadata_key: str
    versions_without_citation: list[str] = Field(default_factory=list)


class ParsedSection(BaseModel):
    section_title: str
    section_category: str
    paragraphs: list[str] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    pdf_path: str
    version_read: str
    source_sha256: str = ""
    parser_signature: str = ""
    sections: list[ParsedSection] = Field(default_factory=list)
    code_urls: list[str] = Field(default_factory=list)
    hf_urls: list[str] = Field(default_factory=list)


class CitationContext(BaseModel):
    section_title: str
    section_category: str
    paragraph_index: int
    matched_anchor: str
    reference_entry: str = ""
    sentence: str
    paragraph: str
    expanded_context: str = ""
    was_expanded: bool = False


class DecisionTraceEntry(BaseModel):
    step: str
    trigger: str
    action: str
    reason: str
    outcome: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class ScholarCredential(BaseModel):
    name: str
    affiliation: str
    credential: Literal["院士", "IEEE Fellow", "ACM Fellow", "ACL Fellow", "ISCA Fellow", "AAAI Fellow"]
    tier: Literal["high"]
    source_url: str
    evidence: str
    role: str = ""


class EvidenceRecord(BaseModel):
    pdf_source: PdfSource | None = None
    evidence_id: str
    citing_paper_id: str = ""
    check_status: Literal["VERIFIED", "UNAVAILABLE", "PARSE_FAILED", "ANCHOR_MISSING", "ANALYSIS_FAILED"] = "VERIFIED"
    context: CitationContext | None = None
    document_sha256: str = ""
    parsed_sha256: str = ""
    parser_signature: str = ""
    audit_signature: str = ""
    analysis_method: str = ""
    target_paper_id: str = ""
    valid_citation: bool = False
    target_paper_title: str
    citing_paper_title: str
    citing_paper_url: str
    citing_paper_year: int | None = None
    citing_venue: str = ""
    citing_team: str = ""
    citing_authors: list[AuthorInfo] = Field(default_factory=list)
    version_read: str
    high_impact_scholar: str = ""
    verified_scholars: list[ScholarCredential] = Field(default_factory=list)
    scholar_verification_url: str = ""
    personal_evaluation: bool = False
    section_location: str
    verbatim_quote: str
    citation_intent: CitationIntent | None
    include_in_positive_summary: bool
    decision_trace: list[DecisionTraceEntry] = Field(default_factory=list)
    rationale: str = ""
    is_influential_s2: bool = False
    code_urls: list[str] = Field(default_factory=list)
    hf_urls: list[str] = Field(default_factory=list)

    @field_validator("verified_scholars", mode="before")
    @classmethod
    def filter_cached_credentials(cls, entries):
        return [item for item in entries if not isinstance(item, dict) or item.get("tier") == "high"]

    def set_verified_scholars(self, scholars: list[ScholarCredential]) -> None:
        self.verified_scholars = scholars if self.valid_citation else []
        self.high_impact_scholar = "、".join(f"{c.name} · {c.credential}" for c in self.verified_scholars)
        self.scholar_verification_url = self.verified_scholars[0].source_url if self.verified_scholars else ""

    @model_validator(mode="after")
    def sync_credentials(self):
        self.set_verified_scholars(self.verified_scholars)
        return self


class RepoMetrics(BaseModel):
    url: str
    platform: str
    name: str
    stars: int = 0
    forks: int = 0
    downloads: int = 0
    likes: int = 0
    description: str = ""
    derivatives: list[str] = Field(default_factory=list)
    derivatives_truncated: bool = False
    derivatives_checked: bool = False
    resource_type: Literal["repository", "model", "dataset"] = "repository"
    discovery: Literal["paper", "search"] = "paper"
    related_paper_ids: list[str] = Field(default_factory=list)
    match_basis: str = ""
    attribution: Literal["团队成果", "衍生项目", "外部采用", "上游依赖", "待核实"] = "待核实"
    attribution_source: str = ""
    attribution_quote: str = ""
    source_papers: list[str] = Field(default_factory=list)
    checked_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @model_validator(mode="after")
    def identify_resource(self):
        if self.platform == "huggingface" and "resource_type" not in self.model_fields_set:
            self.resource_type = "dataset" if "/datasets/" in self.url else "model"
        return self


class CoverageStats(BaseModel):
    parse_failed: int = 0
    anchor_missing: int = 0
    analysis_failed: int = 0
    total_publications: int = 0
    representative_papers_count: int = 0
    candidate_citations_raw: int = 0
    candidate_citations_deduped: int = 0
    candidate_citations_attempted: int = 0
    internal_citations_excluded: int = 0
    target_valid_citations: int = 0
    valid_citations_completed: int = 0
    fulltext_fetched: int = 0
    fulltext_unavailable: int = 0
    positive_included: int = 0
    data_reuse_only: int = 0
    filtered_baseline: int = 0
    filtered_background: int = 0


class ReuseStats(BaseModel):
    model_routes: dict[str, str] = Field(default_factory=dict, exclude_if=lambda routes: not routes)
    stage_calls: dict[str, int] = Field(default_factory=dict, exclude_if=lambda counts: not counts)
    offline: bool = False
    prepared_at: str = ""
    model_calls: int = Field(default=0, ge=0)
    model_budget: int = Field(default=0, ge=0, le=500, exclude_if=lambda n: n == 0)
    budget_limited: bool = Field(default=False, exclude_if=lambda value: not value)
    reused_records: int = 0
    elapsed_ms: int = 0


class InvestigationResult(BaseModel):
    reuse: ReuseStats | None = None
    section_version: int = 1
    review_analysis: str = ""
    query: ScholarQuery
    resolved_authors: list[AuthorCandidate] = Field(default_factory=list)
    representative_papers: list[PaperMetadata] = Field(default_factory=list)
    evidence_records: list[EvidenceRecord] = Field(default_factory=list)
    coverage: CoverageStats = Field(default_factory=CoverageStats)
    ecosystem_metrics: list[RepoMetrics] = Field(default_factory=list)
    ecosystem_excluded: list[RepoMetrics] = Field(default_factory=list, exclude_if=lambda rows: not rows)
    global_decision_trace: list[DecisionTraceEntry] = Field(default_factory=list)
    report_markdown: str = ""

    @property
    def verified_projects(self) -> list[RepoMetrics]:
        order = ("团队成果", "衍生项目", "外部采用")
        return sorted((m for m in self.ecosystem_metrics if m.attribution in order),
                      key=lambda m: order.index(m.attribution))

    @computed_field
    @property
    def distinct_citing_papers(self) -> int:
        return len({re.sub(r"\W", "", r.citing_paper_title.casefold())
                    for r in self.evidence_records if r.valid_citation})

    @computed_field
    @property
    def distinct_positive_papers(self) -> int:
        return len({re.sub(r"\W", "", r.citing_paper_title.casefold())
                    for r in self.evidence_records if r.include_in_positive_summary})

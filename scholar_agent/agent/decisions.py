from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlparse
from pydantic import BaseModel

from scholar_agent.agent.credentials import identity, reviewed_sources
from scholar_agent.clients.arxiv_client import arxiv_identifier
from scholar_agent.models import (
    AuthorCandidate,
    CitationContext,
    CitationIntent,
    DecisionTraceEntry,
    POSITIVE_INTENTS,
    PaperMetadata,
    CitationSelectionRule,
    RepresentativeSelectionRule,
    ScholarQuery,
)
from scholar_agent.prompts import render_prompt

if TYPE_CHECKING:
    from scholar_agent.agent.llm import LLMClient


class CitationClassificationOutput(BaseModel):
    citation_intent: CitationIntent
    verbatim_quote: str
    rationale: str


class ScholarVerificationOutput(BaseModel):
    is_high_impact: bool
    scholar_name: str = ""
    credential: str = ""
    summary: str = ""
    verification_url: str


_TOPIC_ALIASES = {
    "对话系统": "dialogue systems",
    "语音识别": "speech recognition",
    "语音合成": "speech synthesis",
    "多模态大模型": "multimodal large language models",
    "大语言模型": "large language models",
    "智能体系统": "agent systems",
    "科学智能": "ai for science",
    "机器翻译": "machine translation",
    "大语言模型推理": "large language model reasoning",
    "自然语言处理": "natural language processing",
}


def _expanded_topics(topics: list[str]) -> list[str]:
    expanded: list[str] = []
    for topic in topics:
        expanded.append(topic)
        for chinese_name, english_name in _TOPIC_ALIASES.items():
            if chinese_name in topic:
                expanded.append(english_name)
    return list(dict.fromkeys(expanded))


def _normalize_title(title: str) -> str:
    normalized = re.sub(r"[^\w]+", " ", title.casefold(), flags=re.UNICODE)
    return " ".join(normalized.split())


def _text_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) >= 3}


_GENERIC_INSTITUTION_TOKENS = {
    "university", "college", "school", "department", "faculty", "institute",
    "institution", "laboratory", "lab", "center", "centre", "academy", "research",
}

_GENERIC_TOPIC_TOKENS = {
    "advanced", "application", "applications", "approach", "approaches", "model",
    "models", "research", "study", "studies", "system", "systems", "technique",
    "techniques", "using",
}


def _institution_tokens(text: str) -> set[str]:
    normalized = text.lower().replace("jiaotong", "jiao tong")
    return _text_tokens(normalized) - _GENERIC_INSTITUTION_TOKENS


def _canonical_doi(value: str) -> str:
    normalized = value.strip().lower()
    normalized = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", normalized)
    return normalized.rstrip(" .")


def _topic_overlap(candidate: AuthorCandidate, query: ScholarQuery) -> set[str]:
    topic_tokens = _text_tokens(" ".join(_expanded_topics(query.focus_topics)))
    concept_tokens = _text_tokens(" ".join(candidate.top_concepts))
    return (topic_tokens & concept_tokens) - _GENERIC_TOPIC_TOKENS


def _candidate_score(candidate: AuthorCandidate, query: ScholarQuery) -> tuple[float, list[str]]:
    score = 0.0
    evidence: list[str] = []
    candidate_name = _normalize_title(candidate.name)
    query_name = _normalize_title(query.name)
    if candidate_name == query_name or sorted(candidate_name.split()) == sorted(query_name.split()):
        score += 18
        evidence.append("姓名完全一致")
    elif candidate_name and query_name and (query_name in candidate_name or candidate_name in query_name):
        score += 8
        evidence.append("姓名变体一致")
    elif query.orcid and candidate_name.isascii() and query_name.isascii():
        return -1000.0, ["ORCID 对应姓名与输入姓名不符"]

    query_orcid = query.orcid.strip().casefold().removeprefix("https://orcid.org/").rstrip("/")
    candidate_orcid = candidate.orcid.strip().casefold().removeprefix("https://orcid.org/").rstrip("/")
    if query_orcid:
        if candidate_orcid == query_orcid:
            score += 100
            evidence.append("ORCID 完全一致")
        else:
            return -1000.0, ["ORCID 与输入不一致"]

    affiliation_tokens = _institution_tokens(query.affiliation)
    if affiliation_tokens and any(affiliation_tokens <= _institution_tokens(a) for a in candidate.affiliations):
        score += 45
        evidence.append(f"机构核心名称匹配：{', '.join(candidate.affiliations[:3])}")
    elif affiliation_tokens and candidate.affiliations:
        score -= 35
        evidence.append(f"候选机构明确不匹配：{', '.join(candidate.affiliations[:3])}")

    if query.homepage_url and candidate.homepage_url:
        query_host = urlparse(query.homepage_url).hostname or ""
        candidate_host = urlparse(candidate.homepage_url).hostname or ""
        if query_host and query_host == candidate_host and (
            urlparse(query.homepage_url).path.rstrip("/") == urlparse(candidate.homepage_url).path.rstrip("/")
        ):
            score += 45
            evidence.append("主页地址一致")

    topic_tokens = _text_tokens(" ".join(_expanded_topics(query.focus_topics))) - _GENERIC_TOPIC_TOKENS
    topic_hits = _topic_overlap(candidate, query)
    if topic_hits:
        score += min(30, 8 + len(topic_hits) * 4)
        evidence.append(f"研究方向匹配：{', '.join(sorted(topic_hits)[:6])}")

    representative_tokens = _text_tokens(" ".join(candidate.representative_titles))
    representative_hits = topic_tokens & representative_tokens
    if representative_hits:
        score += min(25, 8 + len(representative_hits) * 3)
        evidence.append("反查代表作与关注方向一致")

    watch_names = {_normalize_title(name) for name in query.watch_scholars}
    coauthors = {_normalize_title(name) for name in candidate.coauthor_sample}
    if watch_names & coauthors:
        score += 15
        evidence.append("合著者线索匹配")

    score += min(4.0, math.log10(max(candidate.cited_by_count, 1)))
    return round(score, 2), evidence


def _has_strong_identity_evidence(candidate: AuthorCandidate, query: ScholarQuery) -> bool:
    evidence = candidate.disambiguation_evidence
    if any(item.startswith("ORCID 完全一致") for item in evidence):
        return True
    if any(item.startswith("主页地址一致") for item in evidence):
        return True
    institution_match = any(item.startswith("机构核心名称匹配") for item in evidence)
    if institution_match and not query.focus_topics:
        return True
    if institution_match and len(_topic_overlap(candidate, query)) >= 2:
        return True
    if institution_match and candidate.representative_titles and any(
        item.startswith("反查代表作") for item in evidence
    ):
        return True
    return False


def disambiguate_authors(
    candidates: list[AuthorCandidate],
    query: ScholarQuery,
    llm: LLMClient | None = None,
) -> tuple[list[AuthorCandidate], list[DecisionTraceEntry]]:
    traces: list[DecisionTraceEntry] = []
    if not candidates:
        raise ValueError(f"未检索到任何名为 {query.name} 的学者候选实体。")

    for cand in candidates:
        cand.accepted = False
        score, evidence = _candidate_score(cand, query)
        cand.disambiguation_score = score
        cand.disambiguation_evidence = evidence
        cand.reason = "；".join(evidence) if evidence else "缺少有效身份匹配证据"

    ranked = sorted(candidates, key=lambda candidate: candidate.disambiguation_score, reverse=True)
    best_score = ranked[0].disambiguation_score
    accepted = [
        candidate
        for candidate in ranked
        if candidate.disambiguation_score >= 55
        and best_score - candidate.disambiguation_score <= 12
        and _has_strong_identity_evidence(candidate, query)
    ]
    if not accepted:
        details = "；".join(
            f"{candidate.source}:{candidate.author_id}={candidate.disambiguation_score}"
            for candidate in ranked[:5]
        )
        raise ValueError(f"同名消歧证据不足，未锁定 {query.name}。候选评分：{details}")
    for candidate in accepted:
        candidate.accepted = True

    traces.append(
        DecisionTraceEntry(
            step="同名消歧",
            trigger=f"检索到 {len(candidates)} 个名为 {query.name} 的候选作者实体",
            action="综合姓名、ORCID、机构历史、主页、研究方向、代表作与合著者线索评分",
            reason="；".join(f"{candidate.source}:{candidate.author_id}={candidate.disambiguation_score}" for candidate in ranked[:5]),
            outcome=f"保留 {len(accepted)} 个实体，剔除 {len(candidates) - len(accepted)} 个同名实体",
        )
    )
    return accepted, traces


def select_representative_papers(works: list[PaperMetadata], query: ScholarQuery) -> list[PaperMetadata]:
    dedup = {_paper_key(work): work for work in merge_papers(works)}

    filtered = [
        w
        for w in dedup.values()
        if w.year is not None and query.year_from <= w.year <= query.year_to and w.cited_by_count > 0
        and (not query.title_terms or any(term.casefold() in w.title.casefold() for term in query.title_terms))
    ]
    topic_words = [topic.lower() for topic in _expanded_topics(query.focus_topics)]
    top_venue_terms = {
        "acl", "emnlp", "naacl", "eacl", "coling", "tacl", "tpami", "taslp",
        "neurips", "icml", "iclr", "aaai", "ijcai", "interspeech", "icassp",
        "computer speech", "speech communication",
    }
    for work in filtered:
        topic_match = any(topic in (work.title + " " + work.abstract).lower() for topic in topic_words)
        venue_match = any(term in work.venue.lower() for term in top_venue_terms)
        citation_score = math.log1p(work.cited_by_count) * 10
        recency_score = max(0, (work.year or query.year_from) - query.year_from)
        if query.rep_selection_rule == RepresentativeSelectionRule.CITATIONS:
            work.selection_score = float(work.cited_by_count)
            work.selection_reason = "按总被引次数排序"
        elif query.rep_selection_rule == RepresentativeSelectionRule.RECENT:
            work.selection_score = float((work.year or 0) * 1_000_000 + work.cited_by_count)
            work.selection_reason = "按发表年份排序，同年按被引次数排序"
        else:
            work.selection_score = citation_score + recency_score + (80 if venue_match else 0) + (30 if topic_match else 0)
            work.selection_reason = (
                f"顶会期刊={venue_match}，关注方向={topic_match}，被引={work.cited_by_count}，年份={work.year}"
            )
    if query.rep_selection_rule == RepresentativeSelectionRule.RECENT:
        filtered.sort(key=lambda work: ((work.year or 0), work.cited_by_count), reverse=True)
    else:
        filtered.sort(key=lambda work: work.selection_score, reverse=True)

    return filtered[: query.max_representative_papers]


def _paper_key(paper: PaperMetadata) -> str:
    return (
        _canonical_doi(paper.doi)
        or (paper.arxiv_id.lower().split("v")[0] if paper.arxiv_id else "")
        or _normalize_title(paper.title)
    )


def merge_papers(papers: list[PaperMetadata], *, by_title: bool = False) -> list[PaperMetadata]:
    # 预印本、会议版与补充元数据可分别携带不同的标识符，先连通再聚合。
    roots = list(range(len(papers)))
    seen: dict[tuple[str, str], int] = {}

    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    for i, paper in enumerate(papers):
        doi = _canonical_doi(paper.doi)
        preprint = arxiv_identifier(paper.arxiv_id, doi, paper.landing_url, paper.oa_pdf_url).split("v")[0]
        identities = {"doi": doi, "arxiv": preprint, "openalex": paper.openalex_id, "s2": paper.s2_id}
        if by_title or not (doi or preprint):
            identities["title"] = re.sub(r"\W", "", paper.title.casefold())
        for kind, value in identities.items():
            if value:
                other = seen.setdefault((kind, value), i)
                a, b = root(i), root(other)
                roots[max(a, b)] = min(a, b)

    merged: dict[int, PaperMetadata] = {}
    for i, paper in enumerate(papers):
        key = root(i)
        if key not in merged:
            merged[key] = paper.model_copy(deep=True)
            continue
        current = merged[key]
        current.arxiv_id = current.arxiv_id or paper.arxiv_id or arxiv_identifier(
            current.doi, paper.doi, current.landing_url, paper.landing_url,
        )
        if not current.doi or (arxiv_identifier(current.doi) and paper.doi and not arxiv_identifier(paper.doi)):
            current.doi = paper.doi
        current.openalex_id = current.openalex_id or paper.openalex_id
        current.s2_id = current.s2_id or paper.s2_id
        current.year = current.year or paper.year
        current.venue = current.venue or paper.venue
        if not current.first_page and paper.first_page and paper.last_page:
            current.first_page, current.last_page = paper.first_page, paper.last_page
        current.cited_by_count = max(current.cited_by_count, paper.cited_by_count)
        current.is_influential = current.is_influential or paper.is_influential
        current.oa_pdf_url = current.oa_pdf_url or paper.oa_pdf_url
        current.published_pdf_urls = list(dict.fromkeys([*current.published_pdf_urls, *paper.published_pdf_urls]))
        current.alternate_pdf_urls = list(dict.fromkeys(
            url for url in [*current.alternate_pdf_urls, paper.oa_pdf_url, *paper.alternate_pdf_urls]
            if url and url != current.oa_pdf_url
        ))
        current.landing_url = current.landing_url or paper.landing_url
        current.authors = current.authors or paper.authors
        current.abstract = current.abstract or paper.abstract
        current.metadata_sources = list(dict.fromkeys([*current.metadata_sources, *paper.metadata_sources]))
    return list(merged.values())


def select_citing_papers(papers: list[PaperMetadata], query: ScholarQuery) -> list[PaperMetadata]:
    deduped = deduplicate_citing_papers(papers, "")
    watch_names = {_normalize_title(name) for name in query.watch_scholars}
    for paper in deduped:
        author_names = {_normalize_title(author.name) for author in paper.authors}
        watch_match = bool(watch_names & author_names)
        if query.cite_selection_rule == CitationSelectionRule.RECENT:
            paper.selection_score = float((paper.year or 0) * 1_000_000 + paper.cited_by_count)
            paper.selection_reason = "按发表年份排序，同年按被引次数排序"
        elif query.cite_selection_rule == CitationSelectionRule.PRESTIGE:
            sources = reviewed_sources()
            score = 300 if any(identity(a) in sources for a in paper.authors) else 0
            paper.selection_score = (1000 if watch_match else 0) + score + (100 if paper.is_influential else 0) + math.log1p(paper.cited_by_count)
            paper.selection_reason = f"关注学者命中={watch_match}，核验头衔加分={score}，高影响引用={paper.is_influential}"
        else:
            paper.selection_score = (1000 if paper.is_influential else 0) + math.log1p(paper.cited_by_count) * 10
            paper.selection_reason = f"高影响引用={paper.is_influential}，被引={paper.cited_by_count}"
    deduped.sort(key=lambda paper: (
        query.prefer_open_access and bool(paper.oa_pdf_url or paper.arxiv_id), paper.selection_score
    ), reverse=True)
    return deduped[: query.max_citing_papers_per_work]


def deduplicate_citing_papers(papers: list[PaperMetadata], target_title: str) -> list[PaperMetadata]:
    target_norm = _normalize_title(target_title)
    candidates = [p for p in papers if not target_norm or _normalize_title(p.title) != target_norm]
    return merge_papers(candidates, by_title=True)


def target_clauses(ctx: CitationContext) -> list[str]:
    """Keep clauses tied to the target and exclude ambiguous numeric citations."""
    anchor = ctx.matched_anchor.casefold()
    clauses = re.split(r";(?![^\[]*\])|\b(?:whereas|while|but)\b", ctx.sentence, flags=re.I)
    allowed = []
    for clause in clauses:
        markers = re.findall(r"\[([\d,;\s–-]+)\]", clause)
        if anchor.startswith("["):
            if not re.fullmatch(r"\[\d+\]", anchor) or not markers or any(m.strip() != anchor[1:-1] for m in markers):
                continue
        elif anchor not in clause.casefold():
            continue
        elif len(markers) > 1 or (markers and not re.search(
            re.escape(anchor) + r"(?:\s+\d{1,3})?\s*\[\d+\]", clause.casefold()
        )):
            continue
        allowed.append(clause.strip())
    return allowed


def verify_positive(ctx, intent, quote, rationale):
    if intent in POSITIVE_INTENTS and (ctx.paragraph.lstrip().startswith("|") or not ctx.reference_entry):
        return CitationIntent.BACKGROUND_MENTION, ctx.sentence, "缺少能独立归因的正文和参考文献依据。"
    if intent in POSITIVE_INTENTS and (
        ctx.sentence.count("(") > ctx.sentence.count(")") or re.search(r"\bet al\.?$", ctx.sentence)
    ):
        return CitationIntent.BACKGROUND_MENTION, ctx.sentence, "引文被截断，当前片段不足以确认具体用途。"
    if intent in POSITIVE_INTENTS and not any(
        quote.strip() and quote.strip() in clause and ctx.matched_anchor.casefold() in quote.casefold()
        for clause in target_clauses(ctx)
    ):
        return CitationIntent.BACKGROUND_MENTION, ctx.sentence, "短引无法单独支持对目标文献的正向归因。"
    return intent, quote, rationale


class CitationOccurrenceOutput(CitationClassificationOutput):
    position: int
    evaluated_entity: Literal["target", "citing_model_on_target_benchmark", "other"]


class CitationBatchOutput(BaseModel):
    reviews: list[CitationOccurrenceOutput]


def citation_review_batches(contexts):
    batch = []
    size = 0
    for ctx in contexts:
        length = len(ctx.expanded_context or ctx.paragraph) + len(ctx.sentence)
        if batch and (len(batch) >= 8 or size + length > 24000):
            yield batch
            batch = []
            size = 0
        batch.append(ctx)
        size += length
    if batch:
        yield batch


def _contrast(ctx: CitationContext) -> str:
    rest = ctx.paragraph.partition(ctx.sentence)[2]
    adjacent = re.match(r"\s+(?:However|But|Nevertheless),?\s+(?:such|this|these|it|they)\b[^.!?]{1,320}[.!?]", rest, re.I)
    return adjacent.group() if adjacent else ""


def citation_batch_prompt(target, citing, batch, *, challenge=False):
    references, windows, entries = [], [], []
    for i, ctx in enumerate(batch, 1):
        entry = dict(position=i, section=ctx.section_title, anchor=ctx.matched_anchor, sentence=ctx.sentence)
        contrast = _contrast(ctx)
        if contrast:
            entry["contrast"] = contrast.strip()
            entry["review_scope"] = (
                "核实转折句是否指向前述工作。明确指出这组方法的局限时选择 BASELINE_COMPARISON，"
                "理由写清组别、适用条件与局限，完整保留否定、条件和例外。"
                "局限性讨论可连续摘录 sentence 和 contrast，必须保留指代对象。不要将受限扩大成不可用。"
            )
        window = review_window(ctx)
        if ctx.reference_entry:
            if ctx.reference_entry not in references:
                references.append(ctx.reference_entry)
            entry["reference_index"] = references.index(ctx.reference_entry)
        if window != ctx.sentence:
            if window not in windows:
                windows.append(window)
            entry["context_index"] = windows.index(window)
        entries.append(entry)
    return render_prompt(
        "citation_batch",
        challenge=challenge,
        target_title=target.title,
        citing_title=citing.title,
        entries=json.dumps({"references": references, "contexts": windows, "positions": entries},
                           ensure_ascii=False, separators=(",", ":")),
    )


def _describe_use(ctx, intent, text, target):
    short = target.title.partition(":")[0] if target and ":" in target.title else "目标论文"
    text = re.sub(r"(?<![a-zA-Z0-9\-])Y(?![a-zA-Z0-9\-])", "后续论文作者", text)
    text = re.sub(r"(?<![a-zA-Z0-9\-])X(?![a-zA-Z0-9\-])", lambda _: short, text)
    if intent == CitationIntent.BACKGROUND_MENTION:
        if len(re.findall(r"\[\d+\]|\bet al\.", ctx.sentence)) > 1 and re.search(r"\bor\b|\band\b.*\band\b", ctx.sentence):
            return f"作者在介绍相关工作时将 {short} 与其他研究并列引用。"
        text = re.sub(r"^该句仅?将", "作者将", text)
    return text.strip()


def _training_data_use(ctx: CitationContext) -> bool:
    for clause in target_clauses(ctx):
        if re.search(r"\b(?:we|this (?:study|paper)|our (?:work|model))\s+(?:use|utilize|employ)s?\b",
                     clause, re.I) and re.search(r"\b(?:datasets?|corpora|corpus)\b", clause, re.I) and re.search(
            r"\b(?:to|for)\s+(?:pre[- ]?)?train(?:ing)?\b", clause, re.I
        ) and not re.search(r"\b(?:never|not|except|excluding|without|neither)\b", clause, re.I):
            return True
    return False


def read_citation_batch(batch, output, target=None):
    rows = CitationBatchOutput.model_validate(output).reviews
    if sorted(row.position for row in rows) != list(range(1, len(batch) + 1)):
        raise ValueError("引用审查结果缺少位置或包含重复位置")
    for row in sorted(rows, key=lambda r: r.position):
        ctx = batch[row.position - 1]
        intent = row.citation_intent
        rationale = row.rationale
        if intent in (CitationIntent.METHOD_ADOPTION, CitationIntent.METHOD_EXTENSION) and _training_data_use(ctx) and not re.search(
            r"\b(?:algorithm|architecture|module|framework|method)\b", ctx.sentence, re.I
        ):
            intent = CitationIntent.DATA_RESOURCE_REUSE
            rationale = "引用方将目标数据集用于训练模型。"
        elif row.evaluated_entity == "citing_model_on_target_benchmark":
            intent = CitationIntent.DATA_RESOURCE_REUSE
            rationale = "引用方在目标评测集上报告模型成绩。"
        elif intent == CitationIntent.POSITIVE_EVALUATION and row.evaluated_entity != "target":
            intent = CitationIntent.BACKGROUND_MENTION
            rationale = "评价对象未明确指向目标工作。"
        intent, quote, rationale = verify_positive(ctx, intent, row.verbatim_quote.strip(), rationale)
        if (intent == CitationIntent.DATA_RESOURCE_REUSE and ctx.matched_anchor.startswith("[")
                and not re.fullmatch(r"\[\d+\]", ctx.matched_anchor)):
            intent = CitationIntent.BACKGROUND_MENTION
            quote = ctx.sentence
            rationale = "作者并列引用多项工作，当前原文无法单独确认资源归属。"
        continuation = _contrast(ctx) if intent == CitationIntent.BASELINE_COMPARISON else ""
        exact = quote in ctx.sentence or (continuation and quote == ctx.sentence + continuation)
        if not re.search(r"[\u4e00-\u9fff]", rationale) or not quote or not exact or intent == CitationIntent.FULLTEXT_UNAVAILABLE:
            raise ValueError(f"第 {row.position} 处引文缺少可回查的短引或分类不适用")
        traces = []
        if (intent == CitationIntent.DATA_RESOURCE_REUSE
                and re.search(r"\bbaselines?\b", ctx.section_title, re.I)
                and re.search(r"\b(?:checkpoint[s]?|weights|pretrained model)\b", quote, re.I)
                and re.search(r"\b(?:generate|synthesize|produce)\s+(?:evaluation|test|comparison)\s+samples\b", quote, re.I)):
            intent = CitationIntent.BASELINE_COMPARISON
            rationale = "引用方在基线设置中说明，使用目标模型的权重生成评测样本，用作实验对照。"
            traces.append(DecisionTraceEntry(
                step="核对资源用途", trigger=ctx.section_title, action="核查模型权重的使用目的",
                reason=quote, outcome="实验对照使用了模型权重，主要用途记为基线对比",
            ))
        if intent == CitationIntent.METHOD_ADOPTION and re.match(r"To \w+", ctx.sentence):
            if ctx.sentence in target_clauses(ctx) and len(ctx.sentence) <= 320:
                quote = ctx.sentence
        if intent == CitationIntent.METHOD_EXTENSION:
            clause = next(c for c in target_clauses(ctx) if quote in c)
            if len(clause) <= 600 and re.search(r"\b(?:replace|remove|instead|adaptation|modify)\b", clause, re.I):
                quote = clause
        if continuation and (len(ctx.sentence) < 280 or quote == ctx.sentence + continuation):
            quote = ctx.sentence + continuation
            traces.append(DecisionTraceEntry(
                step="核对转折语境", trigger=ctx.sentence, action="向后读取同段内的转折句",
                reason=continuation.strip(), outcome="保存包含局限与适用条件的连续原文",
            ))
        yield ctx, intent, quote, _describe_use(ctx, intent, rationale, target), intent in POSITIVE_INTENTS, traces


def review_window(ctx: CitationContext) -> str:
    text = ctx.expanded_context or ctx.paragraph
    position = text.find(ctx.sentence)
    if position < 0:
        raise ValueError("引用句与上下文无法对应")
    if len(text) <= 5500:
        return text
    start = max(0, min(position - 2200, len(text) - 5500))
    return text[start:max(start + 5500, position + len(ctx.sentence))]


class ReviewDisagreement(ValueError):
    def __init__(self, ctx, traces):
        super().__init__("初审与复核分类不一致")
        self.context = ctx
        self.traces = traces


def reconcile_reviews(reviews, confirmations):
    if len(confirmations) != sum(item[4] for item in reviews):
        raise ValueError("正向复核位置数量不一致")
    confirmed = iter(confirmations)
    result = []
    disputed = []
    for item in reviews:
        ctx, intent, quote, rationale, positive, traces = item
        if positive:
            other_ctx, other_intent, other_quote, other_reason, _, _ = next(confirmed)
            if other_ctx != ctx:
                raise ValueError("复核位置与初审不一致")
            traces.append(DecisionTraceEntry(
                step="正向证据复核", trigger=f"初审 {intent.value}：{quote}",
                action="隐藏初审结论，重新审查动作对象、比较关系与限定条件",
                reason=other_reason, outcome=f"复核 {other_intent.value}：{other_quote}",
            ))
            if intent != other_intent:
                disputed.append((ctx, traces))
                continue
        result.append(item)
    if disputed and not any(item[4] for item in result):
        raise ReviewDisagreement(disputed[0][0], [t for _, traces in disputed for t in traces])
    chosen = citation_review_result(result, len(reviews))
    for ctx, traces in disputed:
        chosen[-1].append(DecisionTraceEntry(
            step="排除有分歧的位置", trigger=f"{ctx.section_title} 第 {ctx.paragraph_index + 1} 段",
            action="单独核查同篇论文的其他位置", reason=traces[-1].trigger + "。" + traces[-1].outcome,
            outcome="仅采用另有两次审查一致的原文判断该篇论文的用途",
        ))
    return chosen


def citation_review_result(reviews, total=None):
    priority = (
        CitationIntent.METHOD_EXTENSION, CitationIntent.METHOD_ADOPTION,
        CitationIntent.POSITIVE_EVALUATION, CitationIntent.DATA_RESOURCE_REUSE,
        CitationIntent.BASELINE_COMPARISON, CitationIntent.BACKGROUND_MENTION,
    )
    chosen, intent, quote, rationale, positive, traces = min(
        reviews, key=lambda review: priority.index(review[1])
    )
    traces.append(DecisionTraceEntry(
        step="综合引用判定", trigger=f"全文定位到 {total or len(reviews)} 处引用",
        action="逐处核查引用句及上下文，再选择有原文支持的主要用途",
        reason="同一篇论文可能在不同位置以不同方式引用目标",
        outcome=f"{chosen.section_title}：{intent.value}",
    ))
    return chosen, intent, quote, rationale, positive, traces


def classify_citation_contexts(
    target_paper: PaperMetadata,
    citing_paper: PaperMetadata,
    contexts: list[CitationContext],
    llm: LLMClient | None,
) -> tuple[CitationContext | None, CitationIntent, str, str, bool, list[DecisionTraceEntry]]:
    traces: list[DecisionTraceEntry] = []
    if not contexts:
        return (
            None,
            CitationIntent.BACKGROUND_MENTION,
            "",
            "已解析全文但未定位到显式文内引用锚点。",
            False,
            traces,
        )

    reviews = []
    if llm is None:
        reviews = [classify_occurrence(ctx) for ctx in contexts]
    else:
        for batch in citation_review_batches(contexts):
            response = llm.complete_json(
                render_prompt("citation_system", challenge=False),
                citation_batch_prompt(target_paper, citing_paper, batch),
                CitationBatchOutput,
            )
            reviews.extend(read_citation_batch(batch, response, target_paper))
        confirmations = []
        for batch in citation_review_batches([item[0] for item in reviews if item[4]]):
            response = llm.complete_json(
                render_prompt("citation_system", challenge=True),
                citation_batch_prompt(target_paper, citing_paper, batch, challenge=True),
                CitationBatchOutput,
                stage="verification",
            )
            confirmations.extend(read_citation_batch(batch, response, target_paper))
        return reconcile_reviews(reviews, confirmations)
    return citation_review_result(reviews)


def classify_occurrence(chosen: CitationContext):
    traces = []

    clauses = target_clauses(chosen)
    quote = clauses[0] if clauses else chosen.sentence
    lower_ctx = quote.lower() if clauses else ""
    resource = re.search(r"\b(?:datasets?|corpus|corpora|benchmarks?|codebase|metrics?)\b", lower_ctx)
    uses_resource = re.search(r"\b(?:we (?:use|utilize|test|evaluate)|tested on|evaluated on|leads? on)\b", lower_ctx)
    if (resource and uses_resource) or _training_data_use(chosen):
        intent = CitationIntent.DATA_RESOURCE_REUSE
    elif re.search(r"\bwe (?:extend|build upon|modify|adapt)\b", lower_ctx):
        intent = CitationIntent.METHOD_EXTENSION
    elif re.search(r"\bwe (?:adopt|follow|implement)\b", lower_ctx):
        intent = CitationIntent.METHOD_ADOPTION
    elif re.search(r"\b(?:is|was|proved|remains) (?:highly )?effective\b|\bshows? strong performance\b", lower_ctx):
        intent = CitationIntent.POSITIVE_EVALUATION
    elif re.search(r"\b(?:baselines?|compar(?:e[ds]?|isons?|ative)|outperforms?|limited in (?:scale|scope))\b", chosen.sentence, re.I):
        intent = CitationIntent.BASELINE_COMPARISON
        quote = chosen.sentence
    else:
        intent = CitationIntent.BACKGROUND_MENTION

    rationale = f"基于章节 ({chosen.section_category}) 与语境关键词完成分类"
    intent, quote, rationale = verify_positive(chosen, intent, quote, rationale)
    include_positive = intent in POSITIVE_INTENTS
    return chosen, intent, quote, rationale, include_positive, traces

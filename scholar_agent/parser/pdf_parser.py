import hashlib
import inspect
import json
import re
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import httpx
from pydantic import ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from scholar_agent.clients.arxiv_client import _normalize_title, arxiv_identifier
from scholar_agent.clients.crossref import _canonical_doi
from scholar_agent.clients.cache import LocalCache
from scholar_agent.models import CitationContext, PaperMetadata, ParsedDocument, ParsedSection


_CONVERTER: DocumentConverter | None = None
_CONVERTER_LOCK = Lock()
_DOCLING_ARTIFACTS_PATH = Path(__file__).resolve().parents[2] / ".cache" / "docling-models"


def build_pdf_pipeline_options(artifacts_path: Path) -> PdfPipelineOptions:
    return PdfPipelineOptions(
        artifacts_path=artifacts_path,
        document_timeout=180,
        do_ocr=False,
        do_table_structure=False,
    )


def _get_converter() -> DocumentConverter:
    global _CONVERTER
    if _CONVERTER is None:
        if not _DOCLING_ARTIFACTS_PATH.is_dir():
            raise RuntimeError(
                "缺少 Docling 本地模型，请执行 uv run docling-tools models download "
                "--output-dir .cache/docling-models layout tableformer"
            )
        pipeline_options = build_pdf_pipeline_options(_DOCLING_ARTIFACTS_PATH)
        _CONVERTER = DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            },
        )
    return _CONVERTER


def classify_section_title(title: str) -> str:
    lower = title.strip().lower()
    if re.fullmatch(
        r"(?:(?:[\d.]+|[ivxlcdm]+|[a-z])[.)]?\s+)?"
        r"(?:(?:bibliographical|bibliographic|selected|literature|additional)\s+)?"
        r"(?:references?|bibliography|works cited|acm reference format)\s*[:.]?", lower
    ):
        return "REFERENCES"
    if any(k in lower for k in ["related work", "literature", "background", "prior work", "preliminaries"]):
        return "RELATED_WORK"
    if any(k in lower for k in ["introduction", "overview"]):
        return "INTRODUCTION"
    if any(k in lower for k in ["experiment", "evaluation", "result", "ablation", "benchmark", "setup",
                                "implementation", "baseline", "metrics", "comparison"]):
        return "EXPERIMENTS"
    if any(k in lower for k in ["conclusion", "discussion", "limitation", "future work"]):
        return "CONCLUSION"
    if any(k in lower for k in ["method", "approach", "framework", "architecture", "algorithm", "design",
                                "proposed", "inference", "training strategy", "training objective",
                                "dataset construction", "data construction"]):
        return "METHODOLOGY"
    return "OTHER"


_PAGE_HEADER = re.compile(r"^\d+\s*[·•]\s+[\w.'-]+(?:\s+[\w.'-]+){0,3}\s+et al\.$", re.IGNORECASE)


def normalize_sections(document: ParsedDocument) -> ParsedDocument:
    # 页眉有时被识别为小节标题，后续段落仍属于上一小节。
    sections: list[ParsedSection] = []
    parents = {}
    for section in document.sections:
        title = section.section_title.strip()
        if sections and _PAGE_HEADER.fullmatch(title):
            sections[-1].paragraphs.extend(section.paragraphs)
            continue
        category = classify_section_title(title)
        number = re.match(r"^(\d+)(?:\.(\d+))?\.?\s+", title)
        if number:
            major, minor = number.groups()
            if not minor:
                parents[major] = category
            elif parents.get(major) in {"RELATED_WORK", "EXPERIMENTS", "METHODOLOGY"}:
                category = parents[major]
        section.section_category = category
        sections.append(section)
    document.sections = sections
    return document


def download_pdf(url: str, dest_path: Path, timeout: float = 60.0) -> tuple[bool, str]:
    try:
        return _download_pdf_attempt(url, dest_path, timeout)
    except httpx.HTTPStatusError as exc:
        return False, f"http_{exc.response.status_code}"
    except httpx.TransportError as exc:
        return False, f"{type(exc).__name__}: {exc}"


@retry(retry=retry_if_exception_type(httpx.TransportError), stop=stop_after_attempt(2), wait=wait_exponential(min=2, max=4), reraise=True)
def _download_pdf_attempt(url: str, dest_path: Path, timeout: float) -> tuple[bool, str]:
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        return True, "cached"

    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    with httpx.Client(
        timeout=httpx.Timeout(timeout, connect=10.0),
        headers=headers,
        follow_redirects=True,
        limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
    ) as client:
        resp = client.get(url)
        if not resp.is_success:
            return False, f"http_{resp.status_code}"
        content = resp.content
        if not content.startswith(b"%PDF"):
            return False, "not_pdf_content"
        dest_path.write_bytes(content)
        return True, "downloaded"


def extract_project_links(document: ParsedDocument) -> ParsedDocument:
    text = "\n".join(p for s in document.sections for p in s.paragraphs)
    text = re.sub(r"https?:\s*//\s*", "https://", text, flags=re.I)
    github = r"https://github\.com/\s*([\w.-]+)/\s*([\w.-]+)"
    models = r"https://huggingface\.co/\s*([\w.-]+)/\s*([\w.-]+)"
    document.code_urls = sorted({
        f"https://github.com/{org}/{repo.rstrip('.')}" for org, repo in re.findall(github, text, re.I)
    })
    document.hf_urls = sorted({
        f"https://huggingface.co/{org}/{model.rstrip('.')}" for org, model in re.findall(models, text, re.I)
        if org.lower() not in {"datasets", "spaces", "docs", "collections", "papers", "blog"}
    })
    return document


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=1)
def parser_signature() -> str:
    packages = ("docling", "docling-core", "docling-parse", "docling-ibm-models")
    steps = (build_pdf_pipeline_options, _get_converter, classify_section_title, normalize_sections,
             extract_project_links, parse_pdf_with_docling)
    profile = {
        "versions": {name: version(name) for name in packages},
        # 库版本覆盖默认配置，显式参数独立记录，避免未启用模块的无序集合影响签名。
        "options": build_pdf_pipeline_options(_DOCLING_ARTIFACTS_PATH).model_dump(
            mode="json", exclude={"artifacts_path"}, exclude_unset=True
        ),
        "steps": [inspect.getsource(step) for step in steps],
        "page_header": _PAGE_HEADER.pattern,
        "layout": {path.name: _file_sha256(path)
                   for path in _DOCLING_ARTIFACTS_PATH.glob("*layout*/*")
                   if path.suffix in {".json", ".safetensors"}},
    }
    return hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()


def _parsed_path(pdf_path: Path, version_read: str, cache: LocalCache, document_sha256: str) -> Path:
    return cache.get_parsed_path(f"{pdf_path.name}:{version_read}:{document_sha256}:{parser_signature()}")


def load_parsed(
    pdf_path: Path, version_read: str, cache: LocalCache, document_sha256: str
) -> ParsedDocument | None:
    cache_path = _parsed_path(pdf_path, version_read, cache, document_sha256)
    if not cache_path.is_file() or not pdf_path.is_file() or _file_sha256(pdf_path) != document_sha256:
        return None
    try:
        payload = json.loads(cache_path.read_bytes())
        if not isinstance(payload, dict):
            return None
        expected = payload.pop("payload_sha256", None)
        document = ParsedDocument.model_validate(payload)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, ValidationError):
        return None
    if (document.source_sha256 != document_sha256 or document.parser_signature != parser_signature()
            or Path(document.pdf_path).name != pdf_path.name or document.version_read != version_read
            or hashlib.sha256(document.model_dump_json().encode()).hexdigest() != expected):
        return None
    return document


class IncompleteConversion(RuntimeError):
    pass


def parse_pdf_with_docling(pdf_path: Path, version_read: str, cache: LocalCache) -> ParsedDocument:
    sha256 = _file_sha256(pdf_path)
    cached = load_parsed(pdf_path, version_read, cache, sha256)
    if cached is not None:
        return cached

    with _CONVERTER_LOCK:
        result = _get_converter().convert(str(pdf_path))
    if result.status != ConversionStatus.SUCCESS:
        raise IncompleteConversion(f"Docling 未完整解析文献，返回状态 {result.status.value}")
    if _file_sha256(pdf_path) != sha256:
        raise RuntimeError("解析期间 PDF 内容发生变化")
    markdown_text = result.document.export_to_markdown()

    sections: list[ParsedSection] = []
    current_title = "Document Header"
    current_lines: list[str] = []

    def _flush_section() -> None:
        nonlocal current_lines
        raw_text = "\n".join(current_lines).strip()
        if raw_text or current_title != "Document Header":
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
            sections.append(
                ParsedSection(
                    section_title=current_title,
                    section_category=classify_section_title(current_title),
                    paragraphs=paragraphs,
                )
            )
        current_lines = []

    for line in markdown_text.splitlines():
        heading_match = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if heading_match:
            _flush_section()
            current_title = heading_match.group(2).strip()
        else:
            current_lines.append(line)
    _flush_section()
    if not any(section.paragraphs for section in sections):
        raise ValueError("Docling 未提取到正文段落")

    document = ParsedDocument(
        pdf_path=str(pdf_path),
        version_read=version_read,
        source_sha256=sha256,
        parser_signature=parser_signature(),
        sections=sections,
    )
    parsed = extract_project_links(normalize_sections(document))
    payload = parsed.model_dump(mode="json")
    payload["payload_sha256"] = hashlib.sha256(parsed.model_dump_json().encode()).hexdigest()
    cache_path = _parsed_path(pdf_path, version_read, cache, sha256)
    with TemporaryDirectory(dir=cache_path.parent) as folder:
        staging = Path(folder) / cache_path.name
        staging.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        staging.replace(cache_path)
    return parsed


_REFERENCE_NUMBER = re.compile(r"^\s*(?:[-*+•]\s*)?(?:\[(\d+)\]|(\d+)[.)])\s+")
_YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b")
_DASH = r"[-–—−‑]"
_NUMERIC_CITATION = re.compile(
    rf"\[\s*(\d+)\s*\]\s*{_DASH}\s*\[\s*(\d+)\s*\]"
    rf"|\[\s*((?:\d+\s*[,;]\s*|\d+\s*{_DASH}\s*\d+\s*[,;]\s*)*"
    rf"\d+(?:\s*{_DASH}\s*\d+)?)\s*\]"
)


def _bibliography_paragraph(section: ParsedSection, paragraph: str) -> bool:
    if section.section_category == "REFERENCES":
        return True
    # 部分论文省略参考文献标题，Docling 会把整组条目保存在前一章节。
    if not _REFERENCE_NUMBER.match(paragraph):
        return False
    return sum(bool(_REFERENCE_NUMBER.match(line) and _YEAR.search(line))
               for line in paragraph.splitlines()) >= 2


def body_paragraphs(document: ParsedDocument) -> list[str]:
    return [
        p for s in normalize_sections(document).sections
        for p in s.paragraphs if not _bibliography_paragraph(s, p)
    ]


def _bibliography_lines(parsed_doc: ParsedDocument) -> list[str]:
    lines = []
    for section in parsed_doc.sections:
        previous_numbered = False
        for paragraph in section.paragraphs:
            if not _bibliography_paragraph(section, paragraph):
                continue
            for raw in paragraph.splitlines():
                line = raw.strip()
                if not line:
                    continue
                numbered = bool(_REFERENCE_NUMBER.match(line))
                if previous_numbered and not numbered and not line.startswith(("-", "*", "•", "<")):
                    lines[-1] += " " + line
                else:
                    lines.append(line)
                    previous_numbered = numbered
    return lines


def _matches_untitled_reference(line: str, paper: PaperMetadata) -> bool:
    # 缺少标题时要求完整作者顺序、会议、年份和起止页同时一致。
    if not (paper.first_page and paper.last_page and paper.year and paper.venue and len(paper.authors) >= 2):
        return False
    if not re.search(rf"\b{re.escape(paper.first_page)}\s*{_DASH}\s*{re.escape(paper.last_page)}\b", line):
        return False
    if str(paper.year) not in _YEAR.findall(line) or _normalize_title(paper.venue) not in _normalize_title(line):
        return False
    names = [a.name.split() for a in paper.authors]
    if not all(len(name) >= 2 for name in names):
        return False
    authors = [re.escape(name[0][0]) + r"\.\s*" + re.escape(name[-1]) for name in names]
    pattern = r",\s*(?:and\s+)?".join(authors)
    return bool(re.match(pattern + r",\s+in\s+", _REFERENCE_NUMBER.sub("", line), re.IGNORECASE))


def _reference_entries(lines: list[str], target_paper: PaperMetadata) -> dict[str, str]:
    title = _normalize_title(target_paper.title)
    if not title:
        return {}
    entries = {}
    doi = _canonical_doi(target_paper.doi)
    preprint = arxiv_identifier(target_paper.arxiv_id, doi, target_paper.landing_url).partition("v")[0]
    for line in lines:
        match = _REFERENCE_NUMBER.match(line)
        by_doi = doi and re.search(rf"(?<![\w.]){re.escape(doi)}(?=$|[\s,;)\]]|\.(?:\s|$))", line, re.I)
        by_arxiv = preprint and re.search(
            rf"arxiv(?:\s*:\s*|\.org/(?:abs|pdf)/|\.){re.escape(preprint)}(?:v\d+)?\b", line, re.I
        )
        if by_doi or by_arxiv or title in _normalize_title(line) or (match and _matches_untitled_reference(line, target_paper)):
            number = (match.group(1) or match.group(2)) if match else ""
            entries[number] = line
    return entries


def _numeric_anchor(sentence: str, numbers: list[str]) -> tuple[str, str]:
    for mark in _NUMERIC_CITATION.finditer(sentence):
        if mark.group(1):
            spans = [(int(mark.group(1)), int(mark.group(2)))]
        else:
            spans = []
            for item in re.split(r"[,;]", mark.group(3)):
                limits = re.split(_DASH, item)
                spans.append((int(limits[0]), int(limits[-1])))
        for number in numbers:
            if any(lo <= int(number) <= hi for lo, hi in spans):
                return mark.group(), number
    return "", ""


def _sentence_split(paragraph: str) -> list[str]:
    # 保留紧接采用动作的改动说明，始终取原文连续片段。
    boundary = (r"(?<!et al\.)(?<=[.!?])\s+(?!In our (?:adaptation|modification|extension),)"
                r"|\n(?=\s*\|)")
    return [s.strip() for s in re.split(boundary, paragraph) if s.strip()]


def _table_excerpt(line: str, match: re.Match) -> str:
    # Docling 有时把整张表合成一行，围绕模型名保留连续原文及相邻数据。
    start = line.rfind(" ", 0, max(0, match.start() - 120))
    end = line.find(" ", match.end() + 180)
    return line[start + 1:end if end != -1 else None].strip()


def find_citation_contexts(parsed_doc: ParsedDocument, target_paper: PaperMetadata) -> list[CitationContext]:
    bibliography = _bibliography_lines(parsed_doc)
    references = _reference_entries(bibliography, target_paper)
    if not references:
        return []
    ref_numbers = [n for n in references if n]
    first_author_last = ""
    if target_paper.authors:
        parts = target_paper.authors[0].name.strip().split()
        if parts:
            first_author_last = parts[-1]
    year_str = str(target_paper.year) if target_paper.year else ""
    # 从已核对标题的参考文献提取所读版本的年份，兼容预印本年份。
    reference_years: set[str] = set()
    for line in references.values():
        years_in_line = _YEAR.findall(line)
        if years_in_line:
            reference_years.add(next((y for y in years_in_line if y[-1].isalpha()), years_in_line[0]))
    years = reference_years or ({year_str} if year_str else set())
    author_pattern = None
    if first_author_last and years and not ref_numbers:
        # 同姓同年且无消歧后缀时，必须另有明确的专名或题名。
        first_author = re.compile(
            rf"^\s*[-•*\[]?\s*(?:[\w.'-]+\s+){{0,3}}{re.escape(first_author_last)}\b", re.IGNORECASE
        )
        for line in bibliography:
            if line not in references.values() and first_author.match(line):
                years.difference_update(_YEAR.findall(line))
    if first_author_last and years and not ref_numbers:
        year_pattern = "|".join(re.escape(y) for y in sorted(years))
        author_pattern = re.compile(
            rf"\b{re.escape(first_author_last)}\b\s*"
            rf"(?:et\s+al\.?\s*|(?:,?\s+(?:and\s+)?[A-Z][\w'-]+){{0,2}}\s*)"
            rf"[,;(\s]*\b(?:{year_pattern})\b\)?", re.IGNORECASE
        )
    # 冒号前的专名可以单独出现在正文；仅接受有明显缩写特征的名称。
    short_name = target_paper.title.split(":", 1)[0].strip() if ":" in target_paper.title else ""
    short_pattern = None
    if short_name and len(short_name.split()) <= 2 and (
        sum(c.isupper() for c in short_name) >= 2 or short_name.casefold().endswith("diff")
    ):
        compact_name = re.sub(r"[^a-zA-Z0-9]", "", short_name)
        short_pattern = re.compile(r"(?<!\w)" + r"[\s‐‑–-]*".join(map(re.escape, compact_name)) + r"(?!\w)", re.IGNORECASE)
    title = target_paper.title.strip()

    contexts: list[CitationContext] = []
    for sec in parsed_doc.sections:
        if sec.section_category == "REFERENCES":
            continue
        for idx, para in enumerate(sec.paragraphs):
            if _bibliography_paragraph(sec, para):
                continue
            prev_para = sec.paragraphs[idx - 1] if idx > 0 else ""
            next_para = sec.paragraphs[idx + 1] if idx + 1 < len(sec.paragraphs) else ""
            is_table = para.startswith("|")
            sentences = para.splitlines() if is_table else _sentence_split(para)
            for pos, sent in enumerate(sentences):
                if re.match(r"^\s*(?:\[\d+\s+)?https?://", sent):
                    continue
                named = next((m for m in short_pattern.finditer(sent)
                              if not re.search(r"https?://\S*$", sent[:m.start()])), None) if short_pattern else None
                if is_table:
                    if not (references and named):
                        continue
                    sent = _table_excerpt(sent, named)
                matched_anchor, number = _numeric_anchor(sent, ref_numbers)
                if named and not matched_anchor:
                    if not is_table and re.match(r"\s*\[\s*\d+", sent[named.end():]):
                        continue
                    matched_anchor = named.group()
                if not matched_anchor and author_pattern:
                    match = author_pattern.search(sent)
                    if match:
                        matched_anchor = match.group()
                if not matched_anchor and len(title) >= 12 and title.lower() in sent.lower():
                    matched_anchor = sent[sent.lower().index(title.lower()):][:len(title)]
                if not matched_anchor:
                    continue
                if named and not is_table and pos + 1 < len(sentences):
                    following = sentences[pos + 1]
                    if (len(following) <= 350 and not _NUMERIC_CITATION.search(following)
                            and not _YEAR.search(following) and re.match(
                                r"^(?:we|our (?:study|work|experiments?))\s+(?:also\s+)?(?:use|adopt|follow|utilize|evaluate on|train on)"
                                r"\s+(?:its|this|the (?:official|provided|original))\s+(?:data\s*set|partition|split|corpus|protocol)\b",
                                following, re.I)):
                        start = para.index(sent)
                        sent = para[start:para.index(following, start + len(sent)) + len(following)]
                needs_context = is_table or len(sent.split()) < 25 or bool(re.search(
                    r"\b(it|this|these|they|their|former|latter|following|however|but)\b|\[[\d, -]+\]|et al",
                    sent, re.I,
                ))
                expanded = "\n\n".join(p for p in (prev_para, para, next_para) if p) if needs_context else sent
                if len(expanded) > 5500:
                    start = max(0, expanded.index(sent) - max(0, 5500 - len(sent)) // 2)
                    expanded = expanded[start:start + max(5500, len(sent))]
                contexts.append(CitationContext(
                    section_title=sec.section_title,
                    section_category=sec.section_category,
                    paragraph_index=idx,
                    matched_anchor=matched_anchor,
                    reference_entry=references.get(number, next(iter(references.values()), "")),
                    sentence=sent,
                    paragraph=para,
                    expanded_context=expanded,
                    was_expanded=expanded != sent,
                ))
    section_priority = {
        "METHODOLOGY": 0,
        "EXPERIMENTS": 1,
        "CONCLUSION": 2,
        "INTRODUCTION": 3,
        "OTHER": 4,
        "RELATED_WORK": 5,
    }
    return sorted(
        contexts,
        key=lambda context: (
            section_priority.get(context.section_category, 4),
            context.paragraph_index,
        ),
    )

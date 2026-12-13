import hashlib
import re
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit
from xml.etree.ElementTree import ParseError

import httpx
import pypdfium2 as pdfium
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from bs4 import BeautifulSoup
from docling.exceptions import ConversionError

from scholar_agent.clients.academic_search import search_academic_pages
from scholar_agent.agent.run_control import thread_checkpoint
from scholar_agent.clients.arxiv_client import ArxivClient, _normalize_title, arxiv_identifier
from scholar_agent.clients.cache import LocalCache
from scholar_agent.models import CitationContext, DecisionTraceEntry, PaperMetadata, ParsedDocument, PdfSource
from scholar_agent.parser.pdf_identity import PdfMismatch, file_digest, verify_pdf
from scholar_agent.parser.pdf_parser import IncompleteConversion, find_citation_contexts, parse_pdf_with_docling


REFRESH_SECONDS = 24 * 60 * 60


class PdfParseFailed(RuntimeError):
    pass


def public_pdf_url(url: str) -> str:
    parts = urlsplit(url)
    identifiers = {"id", "paperid", "article", "articleid", "arnumber", "doi", "handle", "version", "fileid"}
    query = urlencode([(key, value) for key, value in parse_qsl(parts.query) if key.lower() in identifiers])
    return parts._replace(query=query, fragment="").geturl()


def metadata_key(paper: PaperMetadata) -> str:
    return LocalCache._hash_key("\n".join([
        paper.paper_id, paper.doi, paper.arxiv_id, _normalize_title(paper.title),
        *(a.name for a in paper.authors), *paper.published_pdf_urls,
        paper.oa_pdf_url, *paper.alternate_pdf_urls, paper.landing_url,
    ]))


def current_source(cache: LocalCache, source: PdfSource | None, paper: PaperMetadata, use_arxiv: bool) -> bool:
    if not source or source.metadata_key != metadata_key(paper):
        return False
    parts = urlsplit(source.url)
    if parts.hostname == "openreview.net" and parts.path == "/pdf" and not parts.query:
        return False
    if source.arxiv_id and not use_arxiv:
        return False
    if not 0 <= time.time() - source.checked_at < REFRESH_SECONDS:
        return False
    path = cache.pdf_dir / f"{source.sha256}.pdf"
    return path.is_file() and file_digest(path) == source.sha256


def publisher_pdf(paper: PaperMetadata, timeout: float) -> str:
    doi = paper.doi.removeprefix("https://doi.org/").strip()
    if not re.fullmatch(r"10\.\d{4,9}/[^\s?#]+", doi):
        return ""
    if doi.lower().startswith("10.18653/v1/"):
        return f"https://aclanthology.org/{doi.split('/', 2)[2]}.pdf"
    response = httpx.get(f"https://doi.org/{doi}", timeout=timeout, follow_redirects=True)
    response.raise_for_status()
    if "application/pdf" in response.headers.get("content-type", ""):
        return str(response.url)
    soup = BeautifulSoup(response.content, "html.parser")

    def meta(name: str) -> str:
        tag = soup.find("meta", attrs={"name": name})
        return str(tag.get("content", "")).strip() if tag else ""

    declared = meta("citation_doi").removeprefix("https://doi.org/")
    if declared and declared.casefold() != doi.casefold():
        return ""
    if not declared and _normalize_title(meta("citation_title")) != _normalize_title(paper.title):
        return ""
    url = meta("citation_pdf_url")
    if not url:
        return ""
    pdf = urljoin(str(response.url), url)
    parsed = urlsplit(pdf)
    return pdf if parsed.scheme == "https" and parsed.hostname == response.url.host else ""


class FulltextSearch:
    def __init__(self, paper: PaperMetadata, cache: LocalCache, arxiv_client: ArxivClient,
                 timeout: float, *, use_arxiv: bool, tavily_api_key: str = ""):
        self.paper = paper
        self.cache = cache
        self.arxiv = arxiv_client
        self.timeout = timeout
        self.use_arxiv = use_arxiv
        self.tavily_key = tavily_api_key
        self.traces: list[DecisionTraceEntry] = []
        self.source: PdfSource | None = None
        self._versions = self._verified_versions()

    def _trace(self, action: str, outcome: str) -> None:
        self.traces.append(DecisionTraceEntry(
            step="全文版本核验", trigger=self.paper.title, action=action,
            reason="核对论文身份、版本及正文引用", outcome=outcome,
        ))

    @property
    def path(self) -> Path | None:
        return self.cache.pdf_dir / f"{self.source.sha256}.pdf" if self.source else None

    @property
    def version(self) -> str:
        return self.source.version if self.source else "UNAVAILABLE"

    @property
    def url(self) -> str:
        return self.source.url if self.source else self.paper.landing_url or "N/A"

    def _links(self) -> Iterator[tuple[str, str]]:
        paper = self.paper
        short_timeout = min(self.timeout, 10.0)
        for url in paper.published_pdf_urls:
            yield url, "PUBLISHER_PDF"
        if paper.doi and not arxiv_identifier(paper.doi):
            thread_checkpoint()
            try:
                url = publisher_pdf(paper, short_timeout)
            except (httpx.HTTPError, httpx.InvalidURL) as error:
                self._trace("DOI 出版页面", type(error).__name__)
            else:
                if url:
                    yield url, "PUBLISHER_PDF"
                else:
                    self._trace("DOI 出版页面", "缺少身份一致的公开 PDF")

        links = [paper.oa_pdf_url, *paper.alternate_pdf_urls]
        for url in links:
            if url and not arxiv_identifier(url):
                yield url, "OA_PDF"

        if self.use_arxiv:
            identifier = arxiv_identifier(paper.arxiv_id, paper.doi, paper.landing_url, *links)
            if not identifier:
                thread_checkpoint()
                try:
                    match = self.arxiv.search_preprint_by_title(paper.title)
                    identifier = match[0] if match else ""
                except (httpx.HTTPError, ParseError) as error:
                    self._trace("arXiv 题名检索", type(error).__name__)
            if identifier:
                yield from self._arxiv_links(identifier)

        if self.tavily_key and paper.authors:
            thread_checkpoint()
            try:
                pages = search_academic_pages(f'"{paper.title}" filetype:pdf', self.tavily_key,
                                              self.cache, short_timeout, papers=True)
            except httpx.HTTPError as error:
                self._trace("公开学术站点检索", type(error).__name__)
                return
            for page in pages:
                heading = _normalize_title(page["text"][:1600])
                if _normalize_title(paper.title) in heading and any(
                    a.name and _normalize_title(a.name) in heading for a in paper.authors
                ):
                    yield page["url"], "PUBLIC_PDF"

    def _arxiv_links(self, identifier: str) -> Iterator[tuple[str, str]]:
        base = identifier.split("v")[0]
        yield f"https://arxiv.org/pdf/{base}", "ARXIV_PREPRINT"
        thread_checkpoint()
        try:
            versions = self.arxiv.revisions(base)
        except httpx.HTTPError as error:
            self._trace("arXiv 修订记录", type(error).__name__)
            versions = []
        for revision in [*versions, identifier]:
            yield f"https://arxiv.org/pdf/{revision}", "ARXIV_PREPRINT"

    def start_preprint(self, identifier: str) -> None:
        if not self.use_arxiv or not arxiv_identifier(identifier) or self.source:
            raise ValueError("无法使用该预印本编号补查全文")
        self._versions = self._verified_versions(self._arxiv_links(arxiv_identifier(identifier)))
        self.start()

    @retry(retry=retry_if_exception_type(httpx.TransportError), stop=stop_after_attempt(2),
           wait=wait_exponential(min=2, max=4), reraise=True)
    def _download(self, url: str, version: str) -> PdfSource:
        thread_checkpoint()
        key = f"{metadata_key(self.paper)}:{url}"
        cached = self.cache.get_json("pdf_identity", key)
        if cached:
            source = PdfSource.model_validate(cached)
            if current_source(self.cache, source, self.paper, self.use_arxiv):
                self._trace("PDF 缓存核验", f"{source.version} · SHA-256 一致")
                return source
        headers = {"User-Agent": "Mozilla/5.0 (compatible; TraceCite)"}
        try:
            response = httpx.get(url, timeout=httpx.Timeout(self.timeout, connect=10.0), follow_redirects=True, headers=headers)
            response.raise_for_status()
        except httpx.HTTPError as error:
            status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
            if not url.startswith("https://arxiv.org/pdf/") or url.endswith(".pdf") or status in (401, 403, 429):
                raise
            self._trace(public_pdf_url(url), f"{type(error).__name__}，检查同一版本的 .pdf 链接")
            response = httpx.get(f"{url}.pdf", timeout=self.timeout, follow_redirects=True, headers=headers)
            response.raise_for_status()
        data = response.content
        final_url = str(response.url)
        identity = verify_pdf(data, self.paper, url)
        arxiv_id = identity.arxiv_id or arxiv_identifier(final_url)
        if arxiv_id:
            if not self.use_arxiv:
                raise PdfMismatch("未选择 arXiv 来源")
            version = f"ARXIV_PREPRINT {arxiv_id}"
        digest = hashlib.sha256(data).hexdigest()
        path = self.cache.pdf_dir / f"{digest}.pdf"
        if not path.exists() or file_digest(path) != digest:
            self.cache.write_atomic(path, data)
        # 出版社重定向可能附带临时签名，仅保留可公开访问的入口。
        public_url = public_pdf_url(final_url)
        if response.url.query and not urlsplit(public_url).query:
            public_url = public_pdf_url(url)
        if arxiv_id and "v" in arxiv_id:
            public_url = f"https://arxiv.org/pdf/{arxiv_id}"
        doi = identity.doi or (self.paper.doi if version == "PUBLISHER_PDF" else "")
        source = PdfSource(url=public_url, version=version, sha256=digest,
                           checked_at=time.time(), arxiv_id=arxiv_id, doi=doi,
                           identity=identity.basis, metadata_key=metadata_key(self.paper))
        self.cache.set_json("pdf_identity", key, source.model_dump())
        return source

    def _verified_versions(self, links: Iterator[tuple[str, str]] | None = None) -> Iterator[PdfSource]:
        urls: set[str] = set()
        hashes: set[str] = set()
        for url, version in links if links is not None else self._links():
            thread_checkpoint()
            if url in urls or (not self.use_arxiv and arxiv_identifier(url)):
                continue
            urls.add(url)
            label = f"{version} · {public_pdf_url(url)}"
            try:
                source = self._download(url, version)
            except (httpx.HTTPError, httpx.InvalidURL, pdfium.PdfiumError, PdfMismatch) as error:
                outcome = str(error) if isinstance(error, PdfMismatch) else type(error).__name__
                if isinstance(error, httpx.HTTPStatusError):
                    outcome = f"HTTP {error.response.status_code}"
                self._trace(label, outcome)
                continue
            if source.sha256 in hashes:
                self._trace(label, "同一文件已核查")
                continue
            hashes.add(source.sha256)
            urls.add(source.url)
            self._trace(label, f"{source.version} · {source.identity} · SHA-256 {source.sha256}")
            yield source

    def start(self) -> "FulltextSearch":
        self.source = next(self._versions, None)
        return self

    def _parsed_versions(self) -> Iterator[ParsedDocument]:
        if not self.source:
            raise ValueError("没有通过身份核验的 PDF")
        while self.source:
            thread_checkpoint()
            try:
                doc = parse_pdf_with_docling(self.path, self.version, self.cache)
            except (ConversionError, pdfium.PdfiumError, FileNotFoundError, TimeoutError, ValueError, IncompleteConversion) as error:
                if isinstance(error, FileNotFoundError) and self.path.is_file():
                    raise
                self._trace(self.version, f"解析失败 {type(error).__name__}")
            else:
                if doc.source_sha256 != self.source.sha256:
                    raise RuntimeError("解析期间 PDF 内容发生变化")
                yield doc
            candidate = next(self._versions, None)
            if not candidate:
                break
            self.source = candidate

    def parse_first(self) -> ParsedDocument | None:
        return next(self._parsed_versions(), None)

    def locate(self, target: PaperMetadata) -> tuple[ParsedDocument, list[CitationContext]]:
        last_parsed = None
        missing = []
        for doc in self._parsed_versions():
            contexts = find_citation_contexts(doc, target)
            if contexts:
                self.source = self.source.model_copy(update={"versions_without_citation": missing})
                self._trace(self.version, f"定位到 {len(contexts)} 处引用，选用此版本")
                return doc, contexts
            missing.append(self.version)
            self._trace(self.version, "未定位目标引用，继续检查其他版本")
            last_parsed = self.source, doc
        if last_parsed:
            self.source, doc = last_parsed
            return doc, []
        raise PdfParseFailed("所有通过身份核验的版本均未成功解析")


def acquire_fulltext_with_fallback(
    citing_paper: PaperMetadata, cache: LocalCache, arxiv_client: ArxivClient, timeout: float = 30.0,
    *, use_arxiv: bool = True, tavily_api_key: str = "",
) -> tuple[Path | None, str, list[DecisionTraceEntry]]:
    search = FulltextSearch(citing_paper, cache, arxiv_client, timeout,
                            use_arxiv=use_arxiv, tavily_api_key=tavily_api_key).start()
    return search.path, search.version, search.traces

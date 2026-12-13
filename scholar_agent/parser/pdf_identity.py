import hashlib
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from html import unescape
from pathlib import Path

import pypdfium2 as pdfium
from docling.utils.locks import pypdfium2_lock

from scholar_agent.clients.arxiv_client import _normalize_title, arxiv_identifier
from scholar_agent.clients.crossref import _canonical_doi
from scholar_agent.models import PaperMetadata


class PdfMismatch(ValueError):
    pass


@dataclass(frozen=True)
class PdfIdentity:
    arxiv_id: str
    doi: str
    basis: str


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    return re.findall(r"[^\W\d_]+", "".join(c for c in normalized if not unicodedata.combining(c)))


def _matching_authors(paper: PaperMetadata, byline: str) -> int:
    tokens = set(_words(byline))
    compact = _normalize_title(byline)
    matched = set()
    for author in paper.authors:
        parts = _words(author.name)
        if not parts:
            continue
        if ("".join(parts) in compact or "".join(reversed(parts)) in compact) or (
            len(parts) > 1 and parts[-1] in tokens and (
                parts[0] in tokens or parts[0][0] in tokens or len(parts[0]) == 1
            )
        ):
            matched.add(tuple(parts))
    return len(matched)


def verify_pdf(data: bytes, paper: PaperMetadata, url: str) -> PdfIdentity:
    if not data:
        raise PdfMismatch("下载内容为空")
    # 只核查封面和署名区，避免参考文献中的题名、作者或 DOI 造成误认。
    with pypdfium2_lock, pdfium.PdfDocument(data) as doc:
        if not len(doc):
            raise PdfMismatch("PDF 没有可读页面")
        meta = doc.get_metadata_dict()
        page = doc[0]
        header = page.get_textpage().get_text_bounded()
        cover = header
        if len(doc) > 1 and re.search(r"^\s*(?:1\s+)?(?:contents|table of contents)\b", header, re.I):
            header = doc[1].get_textpage().get_text_bounded()
    title = _normalize_title(unescape(paper.title))
    front = re.split(r"(?im)^\s*(?:abstract|introduction|references)\b", header[:3200])[0]
    heading = front[:1500]
    if re.search(r"(?im)^\s*(?:supplement(?:ary|al)? (?:material|information)|appendix)\b", heading[:300]):
        raise PdfMismatch("文件标注为补充材料或附录")
    byline = front + "\n" + meta.get("Author", "")
    author_match = _matching_authors(paper, byline)
    if any(a.name.strip() for a in paper.authors) and not author_match:
        raise PdfMismatch("首页署名与候选作者不一致")

    stamp = re.search(r"(?im)^\s*arxiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)\b", cover)
    linked = arxiv_identifier(url)
    expected = arxiv_identifier(paper.arxiv_id, paper.doi, paper.landing_url)
    if linked and expected and linked.split("v")[0] != expected.split("v")[0]:
        raise PdfMismatch("链接的 arXiv 编号与候选论文不一致")
    actual = stamp[1].lower() if stamp else ""
    if actual and any(v and actual.split("v")[0] != v.split("v")[0] for v in [linked, expected]):
        raise PdfMismatch("PDF 中的 arXiv 编号与候选论文不一致")
    if actual and "v" in linked and "v" in actual and actual != linked:
        raise PdfMismatch("下载的 arXiv 修订版与指定版本不一致")

    doi_match = re.search(r"(?im)^\s*(?:doi\s*:\s*|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/[^\s]+)", front)
    doi = _canonical_doi(doi_match[1]) if doi_match else ""
    expected_doi = _canonical_doi(paper.doi)
    if doi and expected_doi and not arxiv_identifier(doi) and not arxiv_identifier(expected_doi) and doi != expected_doi:
        raise PdfMismatch("首页 DOI 与候选论文不一致")
    same_id = (doi and doi == expected_doi) or (
        actual and expected and actual.split("v")[0] == expected.split("v")[0]
    )
    if not author_match and not same_id:
        raise PdfMismatch("题名以外缺少可核对的作者或标识符")
    exact = title and (title in _normalize_title(heading) or title == _normalize_title(meta.get("Title", "")))
    if not exact:
        # 允许版本间标题调整，必须有独立身份依据。
        lines = [line.strip() for line in heading.splitlines() if line.strip()]
        titles = [_normalize_title(" ".join(lines[i:j])) for i in range(min(5, len(lines)))
                  for j in range(i + 1, min(i + 5, len(lines)) + 1)]
        score = max((SequenceMatcher(None, title, candidate).ratio() for candidate in titles), default=0)
        if len(title) < 20 or not (
            (score >= 0.97 and author_match >= 2) or (score >= 0.74 and same_id and author_match)
        ):
            raise PdfMismatch("首页题名与候选论文不一致")
    basis = ["题名" if exact else f"题名变体（相似度 {score:.2f}）"]
    if author_match:
        basis.append("署名")
    if actual:
        basis.append(f"arXiv:{actual}")
    if doi:
        basis.append(f"DOI {doi}")
    return PdfIdentity(actual or linked, doi, "、".join(basis))

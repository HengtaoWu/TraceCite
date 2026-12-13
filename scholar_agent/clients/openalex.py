import re
import unicodedata
from urllib.parse import quote
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from scholar_agent.clients.cache import LocalCache
from scholar_agent.agent.run_control import thread_checkpoint
from scholar_agent.clients.arxiv_client import arxiv_identifier
from scholar_agent.models import AuthorCandidate, AuthorInfo, PaperMetadata


OPENALEX_BASE = "https://api.openalex.org"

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


def _normalize_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.findall(r"[a-z0-9]+", normalized.lower()))


def _extract_arxiv_id(ids_dict: dict, locations: list[dict]) -> str:
    return arxiv_identifier(
        str(ids_dict.get("arxiv") or ""), str(ids_dict.get("doi") or ""),
        *(loc.get(key) or "" for loc in locations for key in ("landing_page_url", "pdf_url")),
    )


def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    max_pos = max(pos for positions in inverted_index.values() for pos in positions)
    words = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(w for w in words if w)


def _normalize_work(work: dict) -> PaperMetadata:
    oa_id = (work.get("id") or "").replace("https://openalex.org/", "")
    ids = work.get("ids") or {}
    doi = (work.get("doi") or ids.get("doi") or "").replace("https://doi.org/", "")
    locations = work.get("locations") or []
    best_oa = work.get("best_oa_location") or {}
    primary_loc = work.get("primary_location") or {}
    source = primary_loc.get("source") or {}

    oa_pdf_url = best_oa.get("pdf_url") or ""
    if not oa_pdf_url:
        for loc in locations:
            if loc.get("pdf_url"):
                oa_pdf_url = loc["pdf_url"]
                break

    landing_url = (
        best_oa.get("landing_page_url")
        or primary_loc.get("landing_page_url")
        or (f"https://doi.org/{doi}" if doi else work.get("id") or "")
    )
    arxiv_id = _extract_arxiv_id({**ids, "doi": doi}, [best_oa, primary_loc, *locations])

    authors: list[AuthorInfo] = []
    for auth in work.get("authorships") or []:
        author_obj = auth.get("author") or {}
        insts = auth.get("institutions") or []
        inst_name = insts[0].get("display_name", "") if insts else ""
        authors.append(
            AuthorInfo(
                author_id=(author_obj.get("id") or "").replace("https://openalex.org/", ""),
                name=author_obj.get("display_name") or "",
                affiliation=inst_name,
                position=auth.get("author_position") or "",
                is_corresponding=bool(auth.get("is_corresponding")),
            )
        )

    return PaperMetadata(
        paper_id=oa_id or doi or (work.get("title") or ""),
        first_page=str((work.get("biblio") or {}).get("first_page") or ""),
        last_page=str((work.get("biblio") or {}).get("last_page") or ""),
        doi=doi,
        arxiv_id=arxiv_id,
        openalex_id=oa_id,
        title=(work.get("title") or "").strip(),
        year=work.get("publication_year"),
        venue=source.get("display_name") or "",
        cited_by_count=int(work.get("cited_by_count") or 0),
        oa_pdf_url=oa_pdf_url,
        published_pdf_urls=list(dict.fromkeys(
            loc["pdf_url"] for loc in [primary_loc, best_oa, *locations]
            if loc.get("pdf_url") and loc.get("version") == "publishedVersion"
            and not arxiv_identifier(loc["pdf_url"])
        )),
        alternate_pdf_urls=list(dict.fromkeys(
            loc["pdf_url"] for loc in [primary_loc, *locations]
            if loc.get("pdf_url") and loc["pdf_url"] != oa_pdf_url
        )),
        landing_url=landing_url,
        authors=authors,
        abstract=_reconstruct_abstract(work.get("abstract_inverted_index")),
        metadata_sources=["OpenAlex"],
    )


def _normalize_author(item: dict) -> AuthorCandidate:
    affiliation_years: dict[str, list[int]] = {}
    institution_ids: list[str] = []
    affiliations: list[str] = []
    for affiliation in item.get("affiliations") or []:
        institution = affiliation.get("institution") or {}
        name = str(institution.get("display_name") or "").strip()
        institution_id = str(institution.get("id") or "").replace("https://openalex.org/", "")
        if name:
            affiliations.append(name)
            affiliation_years[name] = [int(year) for year in affiliation.get("years") or []]
        if institution_id:
            institution_ids.append(institution_id)
    for institution in item.get("last_known_institutions") or []:
        name = str(institution.get("display_name") or "").strip()
        institution_id = str(institution.get("id") or "").replace("https://openalex.org/", "")
        if name:
            affiliations.append(name)
        if institution_id:
            institution_ids.append(institution_id)
    topics = [
        str(topic.get("display_name") or "").strip()
        for topic in (item.get("topics") or [])[:10]
        if topic.get("display_name")
    ]
    return AuthorCandidate(
        author_id=(item.get("id") or "").replace("https://openalex.org/", ""),
        source="OpenAlex",
        name=item.get("display_name") or "",
        affiliations=list(dict.fromkeys(affiliations))[:12],
        institution_ids=list(dict.fromkeys(institution_ids)),
        affiliation_years=affiliation_years,
        works_count=int(item.get("works_count") or 0),
        cited_by_count=int(item.get("cited_by_count") or 0),
        orcid=(item.get("orcid") or "").replace("https://orcid.org/", ""),
        top_concepts=topics,
    )


class OpenAlexClient:
    def __init__(self, cache: LocalCache, api_key: str = "", email: str = "", timeout: float = 30.0) -> None:
        self.cache = cache
        self.email = email
        self.headers = {"User-Agent": f"ScholarCitationAgent/0.1 (mailto:{email})" if email else "ScholarCitationAgent/0.1"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(
            timeout=timeout,
            headers=self.headers,
            follow_redirects=True,
            limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
    def _get(self, path: str, params: dict) -> dict:
        if self.email:
            params = {**params, "mailto": self.email}
        thread_checkpoint()
        resp = self.client.get(f"{OPENALEX_BASE}{path}", params=params)
        resp.raise_for_status()
        return resp.json()

    def resolve_institution(self, affiliation: str) -> tuple[str, str]:
        cache_key = f"institution:v2:{affiliation}"
        data = self.cache.get_json("openalex", cache_key)
        if data is None:
            data = self._get(
                "/institutions",
                {"search": affiliation, "per_page": 5, "select": "id,display_name,ror,lineage"},
            )
            self.cache.set_json("openalex", cache_key, data)
        results = data.get("results") or []
        if not results:
            raise ValueError(f"OpenAlex 未找到机构：{affiliation}")
        target = _normalize_name(affiliation)
        exact = [item for item in results if _normalize_name(item.get("display_name") or "") == target]
        chosen = (exact or results)[0]
        return (
            str(chosen.get("id") or "").replace("https://openalex.org/", ""),
            str(chosen.get("ror") or ""),
        )

    def search_authors(
        self,
        name: str,
        limit: int = 20,
        affiliation_hint: str = "",
    ) -> list[AuthorCandidate]:
        cache_key = f"authors:v3:{name}:{affiliation_hint}:{limit}"
        data = self.cache.get_json("openalex", cache_key)
        if data is None:
            params: dict[str, str | int] = {
                "search": name,
                "per_page": limit,
                "select": (
                    "id,display_name,orcid,affiliations,last_known_institutions,"
                    "topics,works_count,cited_by_count"
                ),
            }
            if affiliation_hint:
                institution_id, _ = self.resolve_institution(affiliation_hint)
                params["filter"] = f"affiliations.institution.id:{institution_id}"
            data = self._get("/authors", params)
            self.cache.set_json("openalex", cache_key, data)
        return [_normalize_author(item) for item in data.get("results") or []]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
    def fetch_author_by_orcid(self, orcid: str) -> AuthorCandidate | None:
        clean_orcid = orcid.removeprefix("https://orcid.org/").strip()
        if not clean_orcid:
            return None
        cache_key = f"author_orcid:v1:{clean_orcid}"
        data = self.cache.get_json("openalex", cache_key)
        if data is None:
            params = {"mailto": self.email} if self.email else {}
            thread_checkpoint()
            response = self.client.get(
                f"{OPENALEX_BASE}/authors/orcid:{quote(clean_orcid, safe='')}",
                params=params,
            )
            if response.status_code == 404:
                self.cache.set_json("openalex", cache_key, {})
                return None
            response.raise_for_status()
            data = response.json()
            self.cache.set_json("openalex", cache_key, data)
        return _normalize_author(data) if data.get("id") else None

    def fetch_author(self, author_id: str) -> AuthorCandidate:
        clean_author_id = author_id.replace("https://openalex.org/", "").strip()
        if not clean_author_id:
            raise ValueError("OpenAlex 作者查询缺少作者编号。")
        cache_key = f"author:v1:{clean_author_id}"
        data = self.cache.get_json("openalex", cache_key)
        if data is None:
            data = self._get(
                f"/authors/{clean_author_id}",
                {
                    "select": (
                        "id,display_name,orcid,affiliations,last_known_institutions,"
                        "topics,works_count,cited_by_count"
                    )
                },
            )
            self.cache.set_json("openalex", cache_key, data)
        return _normalize_author(data)

    def reverse_lookup_authors_from_works(
        self,
        name: str,
        affiliation: str,
        keywords: list[str],
        limit: int = 50,
    ) -> list[AuthorCandidate]:
        institution_id, _ = self.resolve_institution(affiliation)
        search_terms: list[str] = []
        for keyword in keywords:
            clean_keyword = keyword.strip()
            if not clean_keyword:
                continue
            aliases = [
                english_name
                for chinese_name, english_name in _TOPIC_ALIASES.items()
                if chinese_name in clean_keyword
            ]
            search_terms.extend(aliases or [clean_keyword])
        search_terms = list(dict.fromkeys(search_terms))[:4]
        if not search_terms:
            raise ValueError("论文反查需要至少一个代表作或关注方向关键词。")
        candidates: dict[str, AuthorCandidate] = {}
        target_name = _normalize_name(name)
        for term in search_terms:
            cache_key = f"reverse:v2:{name}:{institution_id}:{term}:{limit}"
            data = self.cache.get_json("openalex", cache_key)
            if data is None:
                data = self._get(
                    "/works",
                    {
                        "search": term,
                        "filter": f"institutions.id:{institution_id}",
                        "per_page": limit,
                        "select": "id,title,authorships",
                    },
                )
                self.cache.set_json("openalex", cache_key, data)
            for work in data.get("results") or []:
                authorships = work.get("authorships") or []
                for authorship in authorships:
                    author = authorship.get("author") or {}
                    author_name = str(author.get("display_name") or "")
                    if _normalize_name(author_name) != target_name:
                        continue
                    author_id = str(author.get("id") or "").replace("https://openalex.org/", "")
                    if not author_id:
                        continue
                    candidate = candidates.get(author_id)
                    if candidate is None:
                        candidate = AuthorCandidate(
                            author_id=author_id,
                            source="OpenAlex",
                            name=author_name,
                        )
                        candidates[author_id] = candidate
                    for institution in authorship.get("institutions") or []:
                        institution_name = str(institution.get("display_name") or "").strip()
                        institution_id = str(institution.get("id") or "").replace("https://openalex.org/", "")
                        if institution_name and institution_name not in candidate.affiliations:
                            candidate.affiliations.append(institution_name)
                        if institution_id and institution_id not in candidate.institution_ids:
                            candidate.institution_ids.append(institution_id)
                    title = str(work.get("title") or "").strip()
                    if title and title not in candidate.representative_titles:
                        candidate.representative_titles.append(title)
                    for coauthorship in authorships:
                        coauthor_name = str((coauthorship.get("author") or {}).get("display_name") or "")
                        if coauthor_name and coauthor_name != author_name and coauthor_name not in candidate.coauthor_sample:
                            candidate.coauthor_sample.append(coauthor_name)
        hydrated: list[AuthorCandidate] = []
        for candidate in candidates.values():
            full_candidate = self.fetch_author(candidate.author_id)
            full_candidate.affiliations = list(
                dict.fromkeys([*candidate.affiliations, *full_candidate.affiliations])
            )[:12]
            full_candidate.institution_ids = list(
                dict.fromkeys([*candidate.institution_ids, *full_candidate.institution_ids])
            )
            full_candidate.representative_titles = candidate.representative_titles[:10]
            full_candidate.coauthor_sample = candidate.coauthor_sample[:20]
            hydrated.append(full_candidate)
        return hydrated

    def fetch_work_by_doi(self, doi: str) -> PaperMetadata | None:
        clean_doi = doi.strip().lower().removeprefix("https://doi.org/")
        if not clean_doi:
            return None
        cache_key = f"doi:v2:{clean_doi}"
        data = self.cache.get_json("openalex", cache_key)
        if data is None:
            params = {"mailto": self.email} if self.email else {}
            thread_checkpoint()
            response = self.client.get(
                f"{OPENALEX_BASE}/works/doi:{quote(clean_doi, safe='')}",
                params=params,
            )
            if response.status_code == 404:
                self.cache.set_json("openalex", cache_key, {})
                return None
            response.raise_for_status()
            data = response.json()
            self.cache.set_json("openalex", cache_key, data)
        return _normalize_work(data) if data.get("title") else None

    def fetch_author_works(self, author_id: str, year_from: int, year_to: int, max_works: int = 200) -> list[PaperMetadata]:
        cache_key = f"works:{author_id}:{year_from}:{year_to}:{max_works}"
        works_raw = self.cache.get_json("openalex", cache_key)
        if works_raw is None:
            works_raw = []
            page = 1
            while len(works_raw) < max_works:
                per_page = min(100, max_works - len(works_raw))
                data = self._get(
                    "/works",
                    {
                        "filter": f"author.id:{author_id},publication_year:{year_from}-{year_to}",
                        "sort": "cited_by_count:desc",
                        "per_page": per_page,
                        "page": page,
                    },
                )
                results = data.get("results") or []
                if not results:
                    break
                works_raw.extend(results)
                if len(results) < per_page:
                    break
                page += 1
            self.cache.set_json("openalex", cache_key, works_raw)

        return [_normalize_work(w) for w in works_raw if w.get("title")]

    def fetch_citing_papers(self, openalex_work_id: str, max_results: int = 50) -> list[PaperMetadata]:
        cache_key = f"cites:{openalex_work_id}:{max_results}"
        works_raw = self.cache.get_json("openalex", cache_key)
        if works_raw is None:
            works_raw = []
            page = 1
            while len(works_raw) < max_results:
                per_page = min(50, max_results - len(works_raw))
                data = self._get(
                    "/works",
                    {
                        "filter": f"cites:{openalex_work_id}",
                        "sort": "cited_by_count:desc",
                        "per_page": per_page,
                        "page": page,
                    },
                )
                results = data.get("results") or []
                if not results:
                    break
                works_raw.extend(results)
                if len(results) < per_page:
                    break
                page += 1
            self.cache.set_json("openalex", cache_key, works_raw)

        return [_normalize_work(w) for w in works_raw if w.get("title")]

import base64
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from scholar_agent.clients.cache import LocalCache
from scholar_agent.agent.run_control import current_control
from scholar_agent.models import DecisionTraceEntry, EvidenceRecord, RepoMetrics


def project_url(url):
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower().removeprefix("www.")
    if parts.scheme not in {"https", "http"} or host not in {"github.com", "huggingface.co", "hf.co"}:
        return ""
    segments = parts.path.strip("/").split("/")
    if host == "github.com":
        prefix = "https://github.com/"
        if segments[0] in {"topics", "orgs", "features", "settings", "users", "marketplace"}:
            return ""
    else:
        prefix = "https://huggingface.co/"
        if segments[0] == "datasets":
            segments = segments[1:]
            prefix += "datasets/"
        elif segments[0] in {"spaces", "docs", "collections", "papers", "blog", "learn", "tasks", "api", "models"}:
            return ""
    if len(segments) < 2:
        return ""
    owner, slug = segments[:2]
    slug = slug.rstrip(".,);]").removesuffix(".git")
    if not all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", s) for s in (owner, slug)):
        return ""
    return prefix + owner + "/" + slug


def kind_of(url):
    if url.startswith("https://github.com/"):
        return "repository"
    return "dataset" if url.startswith("https://huggingface.co/datasets/") else "model"


def slug_of(url):
    return "/".join(url.split("/")[-2:])


def compact(text):
    return re.sub(r"[\W_]", "", text.casefold())


def decision(trigger, action, reason, outcome):
    return DecisionTraceEntry(step="开源生态", trigger=trigger, action=action, reason=reason, outcome=outcome)


def pdf_links(path: Path, cache, expected=""):
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and expected != fingerprint:
        raise ValueError("提取开源链接时 PDF 指纹与正文核查记录不符")
    key = "pdf-links:v1:" + fingerprint
    saved = cache.get_json("pdf-links", key)
    if saved is not None:
        return set(saved)
    links = set()
    for page in PdfReader(path).pages:
        for entry in page.annotations or ():
            action = entry.get_object().get("/A")
            if action:
                url = str(action.get_object().get("/URI", ""))
                if any(domain in url.lower() for domain in ("github.com/", "huggingface.co/", "hf.co/")):
                    link = project_url(url)
                    if link:
                        links.add(link)
    cache.set_json("pdf-links", key, sorted(links))
    return links


def paper_projects(paper, cache, traces):
    is_record = isinstance(paper, EvidenceRecord)
    key = paper.evidence_id if is_record else paper.paper_id
    pdf_id = paper.citing_paper_id if is_record else paper.paper_id
    pdf_url = paper.citing_paper_url if is_record else paper.oa_pdf_url
    path = cache.source_path(paper.pdf_source, pdf_id, pdf_url)
    links = {link for raw in [*paper.code_urls, *paper.hf_urls] if (link := project_url(raw))}
    if path.is_file():
        try:
            annotations = pdf_links(path, cache, paper.document_sha256 if is_record else "")
            links = {url for url in links if url in annotations or not any(
                link.startswith((url + "_", url + "-")) for link in annotations
            )}
            links.update(annotations)
        except PdfReadError as exc:
            traces.append(decision(key, "读取 PDF 超链接", type(exc).__name__, "未能提取 PDF 链接注释"))
    # PDF 链接注释保留了排版换行造成的断词，优先采用完整地址。
    paper.code_urls = sorted(url for url in links if kind_of(url) == "repository")
    paper.hf_urls = sorted(links.difference(paper.code_urls))
    return key, links


def description_match(paper, name, description, tags):
    title, sep, _ = paper.title.partition(":")
    if paper.arxiv_id and f"arxiv:{paper.arxiv_id.split('v')[0]}" in tags:
        return f"平台标注了论文编号 arXiv:{paper.arxiv_id.split('v')[0]}"
    if compact(paper.title) in compact(description):
        return "项目说明包含代表作完整题名"
    if not sep or len(title) < 4 or len(title.split()) > 2:
        return ""
    identity = compact(title)
    if identity not in compact(name.split("/")[-1] + " " + description):
        return ""
    # 姓名相同的产品可能属于不同研究领域，简称须与具体任务或方法共同出现。
    scope = compact(" ".join([description, *tags]))
    phrases = re.findall(r"[a-zA-Z0-9]+", paper.title.partition(":")[2])
    for left, right in zip(phrases, phrases[1:]):
        if min(len(left), len(right)) >= 4 and compact(left + right) in scope:
            return f"项目提及 {title}，说明或标签匹配 {left} {right}"
    if "texttospeech" in compact(paper.title) and (
        "texttospeech" in compact(description) or "text-to-speech" in tags or "task_categories:text-to-speech" in tags
    ) and "automatic-speech-recognition" not in tags:
        return f"项目提及 {title}，说明或标签指向语音合成"
    return ""


class EcosystemClient:
    def __init__(self, cache: LocalCache, github_token: str = "", hf_token: str = "", timeout: float = 20.0) -> None:
        self.cache = cache
        self.github_headers = {"Accept": "application/vnd.github+json", "User-Agent": "ScholarCitationAgent/0.1"}
        if github_token:
            self.github_headers["Authorization"] = f"Bearer {github_token}"
        self.hf_headers = {"User-Agent": "ScholarCitationAgent/0.1"}
        if hf_token:
            self.hf_headers["Authorization"] = f"Bearer {hf_token}"
        self.client = httpx.Client(timeout=timeout, follow_redirects=True)
        self.control = current_control.get()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.6, max=3),
           retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)), reraise=True)
    def _get(self, url, params):
        if self.control:
            self.control.wait_sync()
        headers = self.github_headers if url.startswith("https://api.github.com/") else self.hf_headers
        response = self.client.get(url, headers=headers, params=params)
        if response.is_server_error:
            response.raise_for_status()
        return response

    def _request(self, url, params, traces, task):
        key = str(httpx.URL(url, params=params))
        cached = self.cache.get_json("ecosystem", key)
        if cached is not None:
            return cached["data"]
        try:
            response = self._get(url, params)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            reason = type(exc).__name__
            if isinstance(exc, httpx.HTTPStatusError):
                reason = f"HTTP {exc.response.status_code}"
                if exc.response.status_code in {403, 429}:
                    reason += "，访问受限"
            traces.append(decision(key, task, reason, "本次未取得平台数据"))
            return None
        data = response.json()
        self.cache.set_json("ecosystem", key, {"data": data})
        return data

    def _github(self, item):
        name = item["full_name"]
        metric = RepoMetrics(url="https://github.com/" + name, name=name, platform="github",
                             stars=item["stargazers_count"], forks=item["forks_count"],
                             description=item.get("description") or "")
        self.cache.set_json("ecosystem", "gh:" + name, {"found": True, **metric.model_dump()})
        return metric

    def readme(self, metric, traces):
        data = self._request(f"https://api.github.com/repos/{metric.name}/readme", {}, traces, "核对项目 README")
        if not data or data.get("encoding") != "base64":
            return ""
        return base64.b64decode(data["content"]).decode("utf-8", errors="replace")

    def _repositories(self, urls, traces):
        remaining = []
        for url in urls:
            slug = slug_of(url)
            cached = self.cache.get_json("ecosystem", "gh:" + slug)
            if cached and cached.get("found"):
                yield url, RepoMetrics.model_validate(cached)
            else:
                remaining.append(slug)
        # 按完整仓库名批量检索，只接受返回列表中名称一致的条目。
        groups = []
        for slug in remaining:
            term = "repo:" + slug
            if not groups or len(" ".join([*groups[-1], term])) > 240:
                groups.append([])
            groups[-1].append(term)
        for group in groups:
            params = {"q": " ".join(group), "per_page": len(group)}
            data = self._request("https://api.github.com/search/repositories", params, traces, "按仓库全名批量核对") if len(group) > 1 else None
            items = {r["full_name"].casefold(): r for r in data["items"]} if data else {}
            for term in group:
                slug = term[5:]
                item = items.get(slug.casefold())
                if not item:
                    item = self._request("https://api.github.com/repos/" + slug, {}, traces, "核对单个仓库及更名记录")
                if item:
                    yield "https://github.com/" + slug, self._github(item)

    @staticmethod
    def _hf(item, kind):
        name = item["id"]
        prefix = "datasets/" if kind == "dataset" else ""
        return RepoMetrics(url=f"https://huggingface.co/{prefix}{name}", name=name, platform="huggingface",
                           resource_type=kind, downloads=item["downloads"], likes=item["likes"],
                           description=item.get("pipeline_tag") or "")

    def _hub_project(self, url, traces):
        kind = kind_of(url)
        data = self._request(f"https://huggingface.co/api/{kind}s/{slug_of(url)}", {}, traces, "获取下载量和点赞数")
        return self._hf(data, kind) if data else None

    def _derivatives(self, metric, traces):
        tags = (f"base_model:{metric.name}", f"base_model:finetune:{metric.name}")
        results = self._request("https://huggingface.co/api/models",
                                {"filter": tags[0], "limit": 101, "sort": "downloads"}, traces, "查询衍生模型")
        if results is None:
            return
        children = [m["id"] for m in results if m["id"] != metric.name and set(tags).intersection(m.get("tags", []))]
        metric.derivatives = list(dict.fromkeys(children))[:100]
        metric.derivatives_truncated = len(results) > 100
        metric.derivatives_checked = True

    def _search(self, paper, kind, limit, traces):
        title = paper.title.partition(":")[0].strip()
        if kind == "repository":
            field = "name,description" if ":" in paper.title else "description,readme"
            query = f'"{title.replace(chr(34), "")[:160]}" in:{field}'
            data = self._request("https://api.github.com/search/repositories",
                                 {"q": query, "per_page": limit}, traces, "按代表作题名补查 GitHub")
            for item in data["items"] if data else ():
                basis = description_match(paper, item["full_name"], item.get("description") or "", item.get("topics", []))
                if basis:
                    yield self._github(item), basis
            return
        queries = []
        if paper.arxiv_id:
            queries.append({"filter": "arxiv:" + paper.arxiv_id.split("v")[0]})
        queries.append({"search": title})
        seen = set()
        for params in queries:
            params.update(limit=limit, sort="downloads")
            data = self._request(f"https://huggingface.co/api/{kind}s", params, traces, "按论文编号或名称补查 Hugging Face")
            for item in data or ():
                basis = description_match(paper, item["id"], item.get("pipeline_tag") or "", item.get("tags", []))
                if item["id"] in seen or not basis:
                    continue
                seen.add(item["id"])
                yield self._hf(item, kind), basis
                if len(seen) == limit:
                    return

    def collect(self, query, papers, records, traces):
        origins = {}
        targets = {p.paper_id: p.paper_id for p in papers}
        targets.update({r.evidence_id: r.target_paper_id for r in records})
        for item in [*papers, *records]:
            if query.ecosystem_scope == "positive" and not getattr(item, "include_in_positive_summary", False):
                continue
            if query.ecosystem_scope == "representatives" and isinstance(item, EvidenceRecord):
                continue
            source, links = paper_projects(item, self.cache, traces)
            for url in sorted(links):
                if kind_of(url) in query.ecosystem_types:
                    origins.setdefault(url, set()).add(source)
        metrics = {}
        def add(metric, sources, related, basis):
            key = metric.resource_type, metric.name.casefold()
            entry = metrics.setdefault(key, metric)
            entry.source_papers = sorted(set(entry.source_papers) | sources)
            entry.related_paper_ids = sorted(set(entry.related_paper_ids) | related)
            entry.discovery = "paper" if entry.source_papers else "search"
            if basis and basis not in entry.match_basis:
                entry.match_basis = "。".join(filter(None, (entry.match_basis, basis)))

        def direct(url, metric):
            if metric:
                refs = origins[url]
                add(metric, refs, {targets[k] for k in refs}, "所读论文直接给出项目链接")

        github = [url for url in origins if kind_of(url) == "repository"]
        hub = [url for url in origins if kind_of(url) != "repository"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [(url, pool.submit(self._hub_project, url, traces)) for url in hub]
            for url, metric in self._repositories(github, traces):
                direct(url, metric)
            for url, future in futures:
                direct(url, future.result())
            direct_count = len(metrics)
            if query.ecosystem_scope in {"all", "representatives"} and query.ecosystem_search_limit:
                for p in papers:
                    count = len(metrics)
                    for kind in query.ecosystem_types:
                        for metric, basis in self._search(p, kind, query.ecosystem_search_limit, traces):
                            add(metric, set(), {p.paper_id}, basis)
                    traces.append(decision(p.title, "按论文编号、项目说明和技术主题补查",
                                           "论文给出的链接可能未覆盖后续发布的资源",
                                           f"新增 {len(metrics)-count} 项平台线索，单独记录来源"))
            jobs = [pool.submit(self._derivatives, item, traces) for item in metrics.values()
                    if item.resource_type == "model"]
            for job in jobs:
                job.result()
        traces.append(decision(f"选定范围内共 {len(origins)} 个不同链接", "逐一查询平台并合并同一项目",
                               "平台上的同名结果需核对题名、论文编号或主题",
                               f"论文链接核实 {direct_count} 项，平台补查新增 {len(metrics)-direct_count} 项"))
        return list(metrics.values())

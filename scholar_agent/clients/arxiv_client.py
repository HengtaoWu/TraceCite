import time
import re
import threading
import unicodedata
import xml.etree.ElementTree as ET
import httpx
from bs4 import BeautifulSoup
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from scholar_agent.clients.cache import LocalCache


ARXIV_API = "https://export.arxiv.org/api/query"


def _normalize_title(title: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", title.casefold()) if ch.isalnum())


def arxiv_identifier(*values: str) -> str:
    for value in values:
        match = re.search(
            r"(?:^|arxiv\.org/(?:abs|pdf|html)/|10\.48550/arxiv\.|arxiv:)(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?/?(?:$|[?#])",
            value.strip(), re.I,
        )
        if match:
            return match[1].lower()
    return ""


class ArxivClient:
    def __init__(self, cache: LocalCache, timeout: float = 30.0) -> None:
        self.cache = cache
        self.client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10.0),
            follow_redirects=True,
            limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
        )
        self._last_req_ts = 0.0
        self._lock = threading.Lock()

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < 3.0:
            time.sleep(3.0 - elapsed)
        self._last_req_ts = time.monotonic()

    def revisions(self, base: str) -> list[str]:
        if not re.fullmatch(r"\d{4}\.\d{4,5}", base):
            raise ValueError("无效 arXiv 编号")
        key = f"revisions:{base}"
        cached = self.cache.get_json("arxiv", key)
        if cached and time.time() - cached["checked_at"] < 86400:
            return cached["ids"]
        with self._lock:
            self._throttle()
            response = self.client.get(f"https://arxiv.org/abs/{base}", follow_redirects=True)
        response.raise_for_status()
        history = BeautifulSoup(response.content, "html.parser").select_one(".submission-history")
        if not history:
            return []
        numbers = {int(v) for v in re.findall(r"\[v(\d+)\]", history.get_text(" "))}
        ids = [f"{base}v{v}" for v in sorted(numbers, reverse=True)]
        self.cache.set_json("arxiv", key, {"ids": ids, "checked_at": time.time()})
        return ids

    @retry(retry=retry_if_exception_type(httpx.TransportError), stop=stop_after_attempt(2), wait=wait_exponential(min=2, max=4), reraise=True)
    def search_preprint_by_title(self, title: str) -> tuple[str, str] | None:
        cache_key = f"arxiv_title:v3:{_normalize_title(title)}"
        cached = self.cache.get_json("arxiv", cache_key)
        if cached is not None:
            if cached.get("found") and time.time() - cached["checked_at"] < 86400:
                return cached["arxiv_id"], cached["pdf_url"]
            if time.time() - cached["checked_at"] < 21600:
                return None

        clean_query = title.replace('"', "").strip()
        terms = sorted(dict.fromkeys(re.findall(r"[^\W_]{4,}", clean_query)), key=len, reverse=True)[:5]
        expressions = [f'ti:"{clean_query}"']
        if len(terms) >= 3:
            expressions.append(" AND ".join(f"ti:{word}" for word in terms))
        for expression in expressions:
            with self._lock:
                self._throttle()
                resp = self.client.get(ARXIV_API, params={"search_query": expression, "max_results": 10})
            result = self._match_response(resp, title)
            if result:
                self.cache.set_json("arxiv", cache_key, {"found": True, "arxiv_id": result[0], "pdf_url": result[1],
                                                       "checked_at": time.time()})
                return result
        self.cache.set_json("arxiv", cache_key, {"found": False, "checked_at": time.time()})
        return None

    @staticmethod
    def _match_response(resp: httpx.Response, title: str) -> tuple[str, str] | None:
        resp.raise_for_status()

        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        target_norm = _normalize_title(title)

        for entry in root.findall("atom:entry", ns):
            entry_title = entry.findtext("atom:title", default="", namespaces=ns)
            if _normalize_title(entry_title) == target_norm:
                entry_id = entry.findtext("atom:id", default="", namespaces=ns)
                arxiv_id = arxiv_identifier(entry_id)
                if not arxiv_id:
                    continue
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
                return arxiv_id, pdf_url

        return None

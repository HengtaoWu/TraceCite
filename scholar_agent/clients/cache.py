import hashlib
import json
import time
from uuid import uuid4
from pathlib import Path
from typing import Any


class LocalCache:
    retention_days = {
        "openalex": 7, "s2": 7, "crossref": 7, "unpaywall": 7, "arxiv": 7,
        "ecosystem": 1, "tavily": 7, "credentials": 7, "acl": 1, "official": 7,
    }

    def __init__(self, cache_dir: Path) -> None:
        self.json_dir = cache_dir / "json"
        self.pdf_dir = cache_dir / "pdfs"
        self.parsed_dir = cache_dir / "parsed"
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self.parsed_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _hash_key(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]

    def get_json(self, namespace: str, key: str) -> Any | None:
        path = self.json_dir / f"{namespace}_{self._hash_key(key)}.json"
        if not path.exists():
            return None
        days = self.retention_days.get(namespace)
        if days is not None and time.time() - path.stat().st_mtime >= days * 86400:
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set_json(self, namespace: str, key: str, data: Any) -> Path:
        path = self.json_dir / f"{namespace}_{self._hash_key(key)}.json"
        self.write_atomic(path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
        return path

    @staticmethod
    def write_atomic(path: Path, data: bytes) -> None:
        pending = path.with_suffix(f".{uuid4().hex}.pending")
        pending.write_bytes(data)
        pending.replace(path)

    def get_pdf_path(self, key: str) -> Path:
        return self.pdf_dir / f"{self._hash_key(key)}.pdf"

    def source_path(self, source, paper_id: str, url: str) -> Path:
        if source:
            return self.pdf_dir / f"{source.sha256}.pdf"
        return self.get_pdf_path(f"{paper_id}:{url}")

    def get_parsed_path(self, key: str) -> Path:
        return self.parsed_dir / f"{self._hash_key(key)}.json"

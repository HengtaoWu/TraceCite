from pathlib import Path
from typing import Literal
import sys
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_key: str = Field(default="", validation_alias="OPENAI_PROJECT_KEY", repr=False)
    openai_api_key: str = Field(default="", repr=False)
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = ""
    gpt_audit_model: str = "gpt-6-sol"
    verification_model: str = "gpt-6.3-astra"
    report_model: str = "gpt-6.3-astra"
    audit_effort: Literal["low", "medium", "high"] = "medium"
    credential_effort: Literal["low", "medium", "high"] = "low"
    verification_effort: Literal["low", "medium", "high", "xhigh"] = "high"
    report_effort: Literal["low", "medium", "high", "xhigh"] = "high"

    @property
    def chat_completions(self) -> bool:
        return bool(self.openai_api_key and not self.project_key)

    @model_validator(mode="after")
    def configure_models(self):
        if self.chat_completions:
            if not self.openai_model or not self.openai_base_url:
                raise ValueError("Chat Completions 需要配置 OPENAI_MODEL 和 OPENAI_BASE_URL")
            if "verification_model" not in self.model_fields_set:
                self.verification_model = self.openai_model
            if "report_model" not in self.model_fields_set:
                self.report_model = self.openai_model
        else:
            self.openai_api_key = self.project_key
            self.openai_base_url = "https://api.openai.com/v1"
            self.openai_model = self.gpt_audit_model
        return self

    def route(self, stage: str) -> tuple[str, str]:
        return {
            "audit": (self.openai_model, self.audit_effort),
            "credentials": (self.openai_model, self.credential_effort),
            "verification": (self.verification_model, self.verification_effort),
            "report": (self.report_model, self.report_effort),
        }[stage]

    def route_label(self, stage: str) -> str:
        return "/".join(self.route(stage))

    def routes(self) -> dict[str, str]:
        return {stage: self.route_label(stage) for stage in ("audit", "verification", "credentials", "report")}

    report_browser: str = "msedge" if sys.platform in {"darwin", "win32"} else "chromium"

    openalex_api_key: str = Field(default="")
    openalex_email: str = Field(default="")
    semantic_scholar_api_key: str = Field(default="")
    semantic_scholar_enabled: bool = Field(default=True)
    crossref_mailto: str = Field(default="")
    unpaywall_email: str = Field(default="")
    github_token: str = Field(default="")
    hf_token: str = Field(default="")
    tavily_api_key: str = Field(default="")

    cache_dir: Path = Field(default=Path(".cache"))
    output_dir: Path = Field(default=Path("outputs"))
    skills_dir: Path = Field(default=Path("skills"))
    request_timeout: float = Field(default=90.0, gt=0)
    fulltext_concurrency: int = Field(default=6, ge=1, le=12)
    analysis_subagents: int = Field(default=3, ge=1, le=6)
    llm_requests_per_minute: int = Field(default=18, ge=1)


def load_settings() -> Settings:
    settings = Settings()
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    return settings


def academic_source_status(settings: Settings) -> dict[str, str]:
    return {
        "OpenAlex": "configured" if settings.openalex_api_key else "anonymous",
        "Semantic Scholar": ("configured" if settings.semantic_scholar_api_key else "anonymous")
        if settings.semantic_scholar_enabled else "disabled",
        "arXiv": "available",
        "Crossref": "polite_pool" if settings.crossref_mailto else "public_pool",
        "Unpaywall": "configured" if settings.unpaywall_email else "missing_email",
    }

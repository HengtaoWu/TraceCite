import asyncio
import json
import threading
import time
from collections import deque
from contextvars import ContextVar
from typing import Any
from agno.exceptions import AgnoError
from agno.run.agent import RunOutput
from agno.run.base import RunStatus
from openai import OpenAI
from pydantic import BaseModel

from scholar_agent.config import Settings
from scholar_agent.agent.run_control import checkpoint, thread_checkpoint
from scholar_agent.models import ReuseStats


_schedule_lock = threading.Lock()
_requests: deque[float] = deque()
current_usage: ContextVar[ReuseStats | None] = ContextVar("current_usage", default=None)


class BudgetExhausted(ValueError):
    pass


def _reserve(settings: Settings, stage: str = "audit") -> float:
    # 并发审读、署名核查与报告共用一次调研的计数，等待速率额度时不占用预算。
    with _schedule_lock:
        usage = current_usage.get()
        if usage and usage.model_budget and usage.model_calls >= usage.model_budget:
            usage.budget_limited = True
            raise BudgetExhausted(f"已达到本次调研的 {usage.model_budget} 次模型请求上限")
        now = time.monotonic()
        while _requests and now - _requests[0] >= 60:
            _requests.popleft()
        if len(_requests) >= settings.llm_requests_per_minute:
            return _requests[0] + 60 - now
        _requests.append(now)
        if usage:
            usage.model_calls += 1
            usage.stage_calls[stage] = usage.stage_calls.get(stage, 0) + 1
        return 0.0


def wait_for_request_slot(settings: Settings, stage: str = "audit") -> None:
    thread_checkpoint()
    while delay := _reserve(settings, stage):
        time.sleep(delay)
        thread_checkpoint()


async def reserve_request(settings: Settings, stage: str = "audit") -> None:
    await checkpoint()
    while delay := _reserve(settings, stage):
        await asyncio.sleep(delay)
        await checkpoint()


def completed_content(response: RunOutput) -> Any:
    if response.status == RunStatus.completed:
        return response.content
    message = str(response.content).casefold()
    if "timed out" in message or "timeout" in message:
        raise TimeoutError("模型接口请求超时")
    raise AgnoError(f"模型请求未完成，状态为 {response.status.value}")


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise ValueError("请配置 OPENAI_PROJECT_KEY 或 Chat Completions 模型参数。")
        self.model = settings.openai_model
        self.settings = settings
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout=settings.request_timeout,
            max_retries=0,
        )

    def _chat(self, model: str, system_prompt: str, user_prompt: str, schema: type[BaseModel] | None = None) -> str:
        options = {}
        if schema:
            options["response_format"] = {"type": "json_object"}
            system_prompt += "\n仅返回符合以下 schema 的 JSON 对象。\n" + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        resp = self.client.chat.completions.create(
            model=model, messages=[{"role": "system", "content": system_prompt},
                                   {"role": "user", "content": user_prompt}], **options,
        )
        if not resp.choices or resp.choices[0].finish_reason != "stop" or not resp.choices[0].message.content:
            raise ValueError("模型响应未完整结束")
        return resp.choices[0].message.content.strip()

    def complete_json(self, system_prompt: str, user_prompt: str, schema: type[BaseModel],
                      *, stage: str = "audit") -> BaseModel:
        model, effort = self.settings.route(stage)
        wait_for_request_slot(self.settings, stage)
        if self.settings.chat_completions:
            return schema.model_validate_json(self._chat(model, system_prompt, user_prompt, schema))
        resp = self.client.responses.parse(
            model=model, reasoning={"effort": effort}, store=False,
            instructions=system_prompt, input=user_prompt, text_format=schema,
        )
        if resp.status != "completed" or resp.output_parsed is None:
            raise ValueError("模型响应未完整结束")
        return resp.output_parsed

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        wait_for_request_slot(self.settings)
        if self.settings.chat_completions:
            return self._chat(self.model, system_prompt, user_prompt)
        resp = self.client.responses.create(
            model=self.model, reasoning={"effort": self.settings.audit_effort}, store=False,
            instructions=system_prompt, input=user_prompt,
        )
        if resp.status != "completed" or not resp.output_text:
            raise ValueError("模型响应未完整结束")
        return resp.output_text.strip()

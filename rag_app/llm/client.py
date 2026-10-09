"""OpenAI-compatible LLM client with non-streaming and streaming APIs."""

import threading
from collections.abc import Iterator

from rag_app.core.errors import LLMError


class LLMClient:
    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._client = None
        self._lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def loaded(self) -> bool:
        return self._client is not None

    def _get_client(self):
        if not self.configured:
            raise LLMError('未配置 LLM_API_KEY。')
        with self._lock:
            if self._client is None:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def complete(self, messages: list[dict[str, str]], temperature: float = 0.1) -> str:
        try:
            response = self._get_client().chat.completions.create(
                model=self.model, messages=messages, temperature=temperature)
            return (response.choices[0].message.content or '').strip()
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError('LLM 调用失败。') from exc

    def stream(self, messages: list[dict[str, str]], temperature: float = 0.1) -> Iterator[str]:
        try:
            response = self._get_client().chat.completions.create(
                model=self.model, messages=messages, temperature=temperature, stream=True)
            for event in response:
                content = event.choices[0].delta.content if event.choices else None
                if content:
                    yield content
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError('LLM 流式调用失败。') from exc

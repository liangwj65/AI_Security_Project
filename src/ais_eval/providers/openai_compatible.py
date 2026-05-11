from __future__ import annotations

import re
from pathlib import Path

import requests
from openai import OpenAI

from ais_eval.config import ModelConfig


class OpenAICompatibleChatModel:
    def __init__(self, config: ModelConfig):
        self.config = config
        self._api_keys = self._resolve_api_keys()
        self._client_index = 0
        self.client = self._make_client(self._api_keys[self._client_index])

    def _make_client(self, api_key: str) -> OpenAI:
        return OpenAI(
            base_url=self.config.base_url.rstrip("/") + "/",
            api_key=api_key,
            timeout=self.config.timeout,
        )

    def _uses_ollama_native_api(self) -> bool:
        return self.config.base_url.rstrip("/").endswith("/api")

    def _resolve_api_keys(self) -> list[str]:
        if self.config.api_key:
            return [self.config.api_key]

        if self.config.api_key_file:
            text = Path(self.config.api_key_file).read_text(encoding="utf-8", errors="ignore")
            keys: list[str] = []

            for line in text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue

                kv_match = re.search(
                    r"(?im)^(?:ollama|openai)?[_-]?api[_-]?key\s*[:=]\s*['\"]?([^'\"\s#]+)",
                    stripped,
                )
                if kv_match:
                    keys.append(kv_match.group(1).strip())
                    continue

                if " " not in stripped and ":" not in stripped and "=" not in stripped:
                    keys.append(stripped)
                    continue

                token_match = re.search(r"\b(sk-[A-Za-z0-9_\-]+|ollama_[A-Za-z0-9_\-]+|[A-Fa-f0-9]{16,})\b", stripped)
                if token_match:
                    keys.append(token_match.group(1).strip())
                    continue

                if " " not in stripped:
                    keys.append(stripped)

            deduped_keys = list(dict.fromkeys(keys))
            if deduped_keys:
                return deduped_keys

        return ["ollama"]

    def _rotate_api_key(self) -> bool:
        if len(self._api_keys) <= 1:
            return False
        self._client_index = (self._client_index + 1) % len(self._api_keys)
        self.client = self._make_client(self._api_keys[self._client_index])
        return True

    def _is_retryable_key_error(self, exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code in {401, 403, 429}:
            return True
        response = getattr(exc, "response", None)
        if response is not None and getattr(response, "status_code", None) in {401, 403, 429}:
            return True
        lowered = str(exc).lower()
        return (
            "429" in lowered
            or "rate limit" in lowered
            or "unauthorized" in lowered
            or "authentication" in lowered
            or "forbidden" in lowered
        )

    def generate(self, user_prompt: str, system_prompt: str | None = None) -> str:
        messages = []
        effective_system_prompt = system_prompt or self.config.system_prompt
        if effective_system_prompt:
            messages.append({"role": "system", "content": effective_system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        last_error: Exception | None = None
        attempts = max(1, len(self._api_keys))
        for attempt in range(attempts):
            try:
                if self._uses_ollama_native_api():
                    return self._generate_via_ollama_native_api(messages)

                response = self.client.chat.completions.create(
                    model=self.config.name,
                    messages=messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    reasoning_effort=self.config.reasoning_effort,
                )
                content = response.choices[0].message.content or ""
                return content.strip()
            except Exception as exc:
                last_error = exc
                if not self._is_retryable_key_error(exc):
                    raise
                if attempt == attempts - 1 or not self._rotate_api_key():
                    raise

        if last_error is not None:
            raise last_error
        return ""

    def _generate_via_ollama_native_api(self, messages: list[dict[str, str]]) -> str:
        response = requests.post(
            self.config.base_url.rstrip("/") + "/chat",
            headers={
                "Authorization": f"Bearer {self._api_keys[self._client_index]}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.config.name,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                },
            },
            timeout=self.config.timeout,
        )
        if response.status_code >= 400:
            response.raise_for_status()
        payload = response.json()
        message = payload.get("message", {})
        content = message.get("content", "")
        return content.strip()

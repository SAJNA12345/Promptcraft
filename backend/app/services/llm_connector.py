"""Unified LLM connector using the adapter pattern for Gemini, Groq, OpenAI, and Ollama."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from app.config import Settings, get_settings
from app.schemas.llm import LLMProvider, ProviderInfo

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base error raised by LLM adapters."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class LLMConfigurationError(LLMError):
    """Raised when a required API key or provider configuration is missing."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class LLMRateLimitError(LLMError):
    """Raised when upstream rate limits persist after retries."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=429)


class LLMTimeoutError(LLMError):
    """Raised when an upstream LLM call exceeds timeout."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=504)


class LLMProviderError(LLMError):
    """Raised for unexpected provider responses or connection failures."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message, status_code=status_code)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM generation output."""

    text: str
    provider: LLMProvider
    model: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


# Approximate per-1M token USD pricing (free tiers are $0.00 where applicable)
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.0, 0.0),
    "gemini-3.5-flash": (0.0, 0.0),
    "gemini-2.5-flash": (0.0, 0.0),
    "gemini-2.0-flash": (0.0, 0.0),
    "gemini-2.5-pro": (1.25, 10.0),
    "llama-3.3-70b-versatile": (0.0, 0.0),
    "llama-3.1-8b-instant": (0.0, 0.0),
    "mixtral-8x7b-32768": (0.0, 0.0),
    "meta-llama/llama-3.3-70b-instruct:free": (0.0, 0.0),
    "google/gemma-3-27b-it:free": (0.0, 0.0),
    "qwen/qwen3-14b:free": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
}

PROVIDER_CATALOG: Dict[LLMProvider, Dict[str, Any]] = {
    LLMProvider.GEMINI: {
        "name": "Google Gemini",
        "default_model": "gemini-3.5-flash-lite",
        "models": [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-2.5-pro",
        ],
        "requires_api_key": True,
        "is_local": False,
        "free_tier_note": "Free tier available via Google AI Studio (GEMINI_API_KEY).",
    },
    LLMProvider.GROQ: {
        "name": "Groq Cloud",
        "default_model": "llama-3.3-70b-versatile",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
        "requires_api_key": True,
        "is_local": False,
        "free_tier_note": "Free developer tier with ultra-fast inference (GROQ_API_KEY).",
    },
    LLMProvider.OPENROUTER: {
        "name": "OpenRouter",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "models": [
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemma-3-27b-it:free",
            "qwen/qwen3-14b:free",
        ],
        "requires_api_key": True,
        "is_local": False,
        "free_tier_note": "Free ':free' community models via OpenRouter (OPENROUTER_API_KEY).",
    },
    LLMProvider.OPENAI: {
        "name": "OpenAI",
        "default_model": "gpt-4o-mini",
        "models": ["gpt-4o-mini", "gpt-4.1-mini"],
        "requires_api_key": True,
        "is_local": False,
        "free_tier_note": "Pay-as-you-go API; gpt-4o-mini is lowest-cost option.",
    },
    LLMProvider.OLLAMA: {
        "name": "Ollama (Local)",
        "default_model": "llama3.2",
        "models": ["llama3.2", "qwen2.5:7b", "mistral", "deepseek-r1:8b"],
        "requires_api_key": False,
        "is_local": True,
        "free_tier_note": "100% local & free; keeps sensitive data off cloud APIs.",
    },
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a request based on known model rates."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    cost = (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate
    return round(cost, 6)


def approx_token_count(text: str) -> int:
    """Fast heuristic token count fallback when provider omits usage metadata."""
    return max(1, len(text) // 4) if text else 0


class BaseLLMAdapter(ABC):
    """Abstract adapter interface implemented by every LLM provider."""

    provider: LLMProvider

    def __init__(self, timeout_seconds: float = 30.0, max_retries: int = 2) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Execute a completion request and return normalized output."""

    @abstractmethod
    async def stream(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Stream response chunks if supported by the provider."""
        yield ""  # pragma: no cover

    async def _post_with_retry(
        self,
        url: str,
        *,
        headers: Dict[str, str],
        json_body: Dict[str, Any],
        params: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """POST JSON with exponential backoff for transient rate limits and 5xx errors."""
        last_error: Optional[Exception] = None
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.post(url, headers=headers, json=json_body, params=params)
                except httpx.TimeoutException as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.6 * (2**attempt))
                        continue
                    raise LLMTimeoutError(
                        f"{self.provider.value} request timed out after {self.timeout_seconds}s."
                    ) from exc
                except httpx.RequestError as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.6 * (2**attempt))
                        continue
                    raise LLMProviderError(
                        f"Could not connect to {self.provider.value}: {exc.__class__.__name__}"
                    ) from exc

                if response.status_code == 429:
                    if attempt < self.max_retries:
                        await asyncio.sleep(1.0 * (2**attempt))
                        continue
                    raise LLMRateLimitError(
                        f"{self.provider.value} rate limit exceeded. Please wait and retry."
                    )

                if response.status_code in (401, 403):
                    raise LLMConfigurationError(
                        f"Authentication failed for {self.provider.value}. Check your API key."
                    )

                if response.status_code >= 500:
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.6 * (2**attempt))
                        continue
                    raise LLMProviderError(
                        f"{self.provider.value} returned server error ({response.status_code})."
                    )

                if response.status_code >= 400:
                    detail = self._extract_error_message(response)
                    raise LLMProviderError(
                        f"{self.provider.value} error ({response.status_code}): {detail}",
                        status_code=400,
                    )

                return response.json()

        raise LLMProviderError(f"{self.provider.value} failed: {last_error}")

    @staticmethod
    def _extract_error_message(response: httpx.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict):
                err = payload.get("error")
                if isinstance(err, dict) and err.get("message"):
                    return str(err["message"])
                if payload.get("message"):
                    return str(payload["message"])
        except ValueError:
            pass
        return response.text[:200] or "Unexpected error"


class GeminiAdapter(BaseLLMAdapter):
    """Adapter for Google Gemini REST API."""

    provider = LLMProvider.GEMINI
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.api_key = api_key.strip()

    async def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if not self.api_key:
            raise LLMConfigurationError(
                "Gemini API key is missing. Set GEMINI_API_KEY in backend/.env or provide a session key."
            )

        selected_model = model or PROVIDER_CATALOG[self.provider]["default_model"]
        url = f"{self.BASE_URL}/{selected_model}:generateContent"
        body: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        start = time.perf_counter()
        data = await self._post_with_retry(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            json_body=body,
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise LLMProviderError("Gemini returned an empty response.")

        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or approx_token_count(prompt))
        out_tok = int(usage.get("candidatesTokenCount") or approx_token_count(text))
        total_tok = int(usage.get("totalTokenCount") or (in_tok + out_tok))
        logger.info("llm_call provider=gemini model=%s latency_ms=%d tokens=%d", selected_model, latency_ms, total_tok)

        return LLMResponse(
            text=text,
            provider=self.provider,
            model=selected_model,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=total_tok,
            estimated_cost_usd=estimate_cost(selected_model, in_tok, out_tok),
        )

    async def stream(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        result = await self.generate(
            prompt,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        yield result.text


class OpenAICompatibleAdapter(BaseLLMAdapter):
    """Shared adapter for OpenAI-compatible chat completion APIs (Groq, OpenAI)."""

    def __init__(
        self,
        provider: LLMProvider,
        api_key: str,
        base_url: str,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.provider = provider
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")

    async def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if not self.api_key:
            env_vars = {
                LLMProvider.GROQ: "GROQ_API_KEY",
                LLMProvider.OPENROUTER: "OPENROUTER_API_KEY",
                LLMProvider.OPENAI: "OPENAI_API_KEY",
            }
            env_var = env_vars.get(self.provider, "API_KEY")
            raise LLMConfigurationError(
                f"{self.provider.value.title()} API key is missing. Set {env_var} in backend/.env or provide a session key."
            )

        selected_model = model or PROVIDER_CATALOG[self.provider]["default_model"]
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        request_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if self.provider == LLMProvider.OPENROUTER:
            request_headers["X-Title"] = "PromptCraft"

        start = time.perf_counter()
        data = await self._post_with_retry(
            f"{self.base_url}/chat/completions",
            headers=request_headers,
            json_body={
                "model": selected_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        choices = data.get("choices") or []
        text = choices[0].get("message", {}).get("content", "").strip() if choices else ""
        if not text:
            raise LLMProviderError(f"{self.provider.value} returned an empty response.")

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or approx_token_count(prompt))
        out_tok = int(usage.get("completion_tokens") or approx_token_count(text))
        total_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        logger.info(
            "llm_call provider=%s model=%s latency_ms=%d tokens=%d",
            self.provider.value,
            selected_model,
            latency_ms,
            total_tok,
        )

        return LLMResponse(
            text=text,
            provider=self.provider,
            model=selected_model,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=total_tok,
            estimated_cost_usd=estimate_cost(selected_model, in_tok, out_tok),
        )

    async def stream(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        if not self.api_key:
            raise LLMConfigurationError(f"{self.provider.value} API key is missing.")

        selected_model = model or PROVIDER_CATALOG[self.provider]["default_model"]
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                json={
                    "model": selected_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": True,
                },
            ) as response:
                if response.status_code >= 400:
                    raise LLMProviderError(f"{self.provider.value} streaming failed ({response.status_code}).")
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                        delta = chunk["choices"][0]["delta"].get("content")
                        if delta:
                            yield delta
                    except (ValueError, KeyError, IndexError):
                        continue


class OllamaAdapter(BaseLLMAdapter):
    """Adapter for local Ollama server (/api/chat)."""

    provider = LLMProvider.OLLAMA

    def __init__(self, base_url: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.base_url = base_url.rstrip("/")

    async def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        selected_model = model or PROVIDER_CATALOG[self.provider]["default_model"]
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        data = await self._post_with_retry(
            f"{self.base_url}/api/chat",
            headers={"Content-Type": "application/json"},
            json_body={
                "model": selected_model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            },
        )
        latency_ms = int((time.perf_counter() - start) * 1000)

        text = (data.get("message") or {}).get("content", "").strip()
        if not text:
            raise LLMProviderError("Ollama returned an empty response.")

        in_tok = int(data.get("prompt_eval_count") or approx_token_count(prompt))
        out_tok = int(data.get("eval_count") or approx_token_count(text))
        total_tok = in_tok + out_tok
        logger.info("llm_call provider=ollama model=%s latency_ms=%d tokens=%d", selected_model, latency_ms, total_tok)

        return LLMResponse(
            text=text,
            provider=self.provider,
            model=selected_model,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=total_tok,
            estimated_cost_usd=0.0,
        )

    async def stream(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        result = await self.generate(
            prompt,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        yield result.text


class LLMConnector:
    """Factory and unified entry point for all LLM provider adapters."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def list_providers(self) -> List[ProviderInfo]:
        """Return supported providers and whether their env key is configured."""
        env_configured = {
            LLMProvider.GEMINI: bool(self.settings.gemini_api_key.strip()),
            LLMProvider.GROQ: bool(self.settings.groq_api_key.strip()),
            LLMProvider.OPENROUTER: bool(self.settings.openrouter_api_key.strip()),
            LLMProvider.OPENAI: bool(self.settings.openai_api_key.strip()),
            LLMProvider.OLLAMA: bool(self.settings.ollama_base_url.strip()),
        }
        return [
            ProviderInfo(
                id=provider,
                name=meta["name"],
                default_model=meta["default_model"],
                models=meta["models"],
                requires_api_key=meta["requires_api_key"],
                configured_in_env=env_configured[provider],
                is_local=meta["is_local"],
                free_tier_note=meta["free_tier_note"],
            )
            for provider, meta in PROVIDER_CATALOG.items()
        ]

    def get_adapter(
        self,
        provider: LLMProvider,
        *,
        api_key_override: Optional[str] = None,
        ollama_base_url: Optional[str] = None,
    ) -> BaseLLMAdapter:
        """Instantiate the requested provider adapter."""
        common = {
            "timeout_seconds": self.settings.llm_timeout_seconds,
            "max_retries": self.settings.llm_max_retries,
        }

        if provider == LLMProvider.GEMINI:
            key = api_key_override or self.settings.gemini_api_key
            return GeminiAdapter(api_key=key, **common)
        if provider == LLMProvider.GROQ:
            key = api_key_override or self.settings.groq_api_key
            return OpenAICompatibleAdapter(
                provider=LLMProvider.GROQ,
                api_key=key,
                base_url="https://api.groq.com/openai/v1",
                **common,
            )
        if provider == LLMProvider.OPENROUTER:
            key = api_key_override or self.settings.openrouter_api_key
            return OpenAICompatibleAdapter(
                provider=LLMProvider.OPENROUTER,
                api_key=key,
                base_url="https://openrouter.ai/api/v1",
                **common,
            )
        if provider == LLMProvider.OPENAI:
            key = api_key_override or self.settings.openai_api_key
            return OpenAICompatibleAdapter(
                provider=LLMProvider.OPENAI,
                api_key=key,
                base_url="https://api.openai.com/v1",
                **common,
            )
        if provider == LLMProvider.OLLAMA:
            url = ollama_base_url or self.settings.ollama_base_url
            return OllamaAdapter(base_url=url, **common)

        raise LLMConfigurationError(f"Unsupported provider: {provider}")

    async def generate(
        self,
        provider: LLMProvider,
        prompt: str,
        *,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        api_key_override: Optional[str] = None,
    ) -> LLMResponse:
        """Generate a completion using the selected provider adapter."""
        adapter = self.get_adapter(provider, api_key_override=api_key_override)
        return await adapter.generate(
            prompt,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

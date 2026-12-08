"""Tests for the unified LLMConnector adapter layer."""

import pytest
import httpx

from app.config import Settings
from app.schemas.llm import LLMProvider
from app.services.llm_connector import (
    GeminiAdapter,
    LLMConfigurationError,
    LLMConnector,
    LLMRateLimitError,
    OllamaAdapter,
    OpenAICompatibleAdapter,
)


def test_list_providers_hides_keys_and_reports_env_status() -> None:
    settings = Settings(gemini_api_key="fake-gemini-key", groq_api_key="", openrouter_api_key="", openai_api_key="")
    connector = LLMConnector(settings=settings)
    providers = {p.id: p for p in connector.list_providers()}

    assert providers[LLMProvider.GEMINI].configured_in_env is True
    assert providers[LLMProvider.GEMINI].default_model == "gemini-3.5-flash-lite"
    assert "gemini-3.5-flash-lite" in providers[LLMProvider.GEMINI].models
    assert providers[LLMProvider.GROQ].configured_in_env is False
    assert providers[LLMProvider.OPENROUTER].configured_in_env is False
    assert providers[LLMProvider.OLLAMA].requires_api_key is False


@pytest.mark.asyncio
async def test_gemini_adapter_uses_default_flash_lite_and_parses_response(monkeypatch: pytest.MonkeyPatch) -> None:
    async def mock_post_with_retry(self, url, *, headers, json_body, params=None):
        assert url.endswith("/gemini-3.5-flash-lite:generateContent")
        assert headers["x-goog-api-key"] == "test-gemini-key"
        return {
            "candidates": [{"content": {"parts": [{"text": "Mocked Gemini answer"}]}}],
            "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 6, "totalTokenCount": 14},
        }

    monkeypatch.setattr(GeminiAdapter, "_post_with_retry", mock_post_with_retry)
    connector = LLMConnector(settings=Settings(gemini_api_key="test-gemini-key"))
    resp = await connector.generate(LLMProvider.GEMINI, "Hello Gemini")

    assert resp.text == "Mocked Gemini answer"
    assert resp.model == "gemini-3.5-flash-lite"
    assert resp.total_tokens == 14


@pytest.mark.asyncio
async def test_missing_api_key_raises_configuration_error() -> None:
    adapter = GeminiAdapter(api_key="")
    with pytest.raises(LLMConfigurationError):
        await adapter.generate("Hello")


@pytest.mark.asyncio
async def test_groq_adapter_parses_response(monkeypatch: pytest.MonkeyPatch) -> None:
    async def mock_post_with_retry(self, url, *, headers, json_body, params=None):
        assert "chat/completions" in url
        assert headers["Authorization"] == "Bearer test-key"
        return {
            "choices": [{"message": {"content": "Mocked Groq answer"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        }

    monkeypatch.setattr(OpenAICompatibleAdapter, "_post_with_retry", mock_post_with_retry)
    connector = LLMConnector(settings=Settings(groq_api_key="test-key"))
    resp = await connector.generate(LLMProvider.GROQ, "Explain REST")

    assert resp.text == "Mocked Groq answer"
    assert resp.provider == LLMProvider.GROQ
    assert resp.total_tokens == 20


@pytest.mark.asyncio
async def test_ollama_adapter_parses_local_response(monkeypatch: pytest.MonkeyPatch) -> None:
    async def mock_post_with_retry(self, url, *, headers, json_body, params=None):
        assert url.endswith("/api/chat")
        return {
            "message": {"content": "Local Ollama response"},
            "prompt_eval_count": 10,
            "eval_count": 15,
        }

    monkeypatch.setattr(OllamaAdapter, "_post_with_retry", mock_post_with_retry)
    connector = LLMConnector(settings=Settings(ollama_base_url="http://localhost:11434"))
    resp = await connector.generate(LLMProvider.OLLAMA, "Hello local")

    assert resp.text == "Local Ollama response"
    assert resp.estimated_cost_usd == 0.0
    assert resp.total_tokens == 25


@pytest.mark.asyncio
async def test_rate_limit_retries_and_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    class DummyClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            return httpx.Response(status_code=429, json={"error": {"message": "Rate limit"}})

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(httpx, "AsyncClient", DummyClient)
    monkeypatch.setattr("asyncio.sleep", no_sleep)

    adapter = GeminiAdapter(api_key="abc", max_retries=1)
    with pytest.raises(LLMRateLimitError):
        await adapter.generate("Test")
    assert calls == 2


def test_llm_routes_require_auth_and_run_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.database import Base, get_db
    from app.main import app
    from app.services.llm_connector import LLMResponse

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    async def fake_generate(self, provider, prompt, **kwargs):
        return LLMResponse(
            text="Mocked studio completion",
            provider=provider,
            model=kwargs.get("model") or "gemini-3.5-flash-lite",
            latency_ms=42,
            input_tokens=15,
            output_tokens=10,
            total_tokens=25,
            estimated_cost_usd=0.0,
        )

    app.dependency_overrides[get_db] = override_db
    monkeypatch.setattr(LLMConnector, "generate", fake_generate)

    client = TestClient(app)
    try:
        unauth = client.get("/api/llm/providers")
        assert unauth.status_code == 401

        reg = client.post(
            "/api/auth/register",
            json={"name": "Alex", "email": "alex@example.com", "password": "Password123!"},
        )
        token = reg.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        providers = client.get("/api/llm/providers", headers=headers)
        assert providers.status_code == 200
        assert len(providers.json()) == 5

        run_resp = client.post(
            "/api/llm/run",
            headers=headers,
            json={
                "prompt": "Explain binary search",
                "provider": "gemini",
                "audience": "CS student",
                "word_limit": 120,
            },
        )
        assert run_resp.status_code == 200
        body = run_resp.json()
        assert body["output"] == "Mocked studio completion"
        assert "Target audience: CS student" in body["assembled_prompt"]
        assert "Maximum length: 120 words" in body["assembled_prompt"]
    finally:
        app.dependency_overrides.clear()


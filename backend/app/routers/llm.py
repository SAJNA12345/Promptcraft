"""LLM provider discovery, testing, and Phase 1 Prompt Studio execution endpoints."""

from typing import List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException

from app.models.user import User
from app.schemas.llm import (
    LLMTestRequest,
    LLMTestResponse,
    PromptStudioRunRequest,
    PromptStudioRunResponse,
    ProviderInfo,
)
from app.services.auth_service import get_current_user
from app.services.llm_connector import LLMConnector, LLMError

router = APIRouter(prefix="/api/llm", tags=["LLM Connector"])


def _assemble_studio_prompt(payload: PromptStudioRunRequest) -> str:
    """Combine user's rough prompt with optional Prompt Studio constraints."""
    constraints: List[str] = []
    if payload.audience:
        constraints.append(f"Target audience: {payload.audience.strip()}")
    if payload.tone:
        constraints.append(f"Tone: {payload.tone.strip()}")
    if payload.word_limit:
        constraints.append(f"Maximum length: {payload.word_limit} words")
    if payload.output_format:
        constraints.append(f"Output format: {payload.output_format.strip()}")
    if payload.language and payload.language.strip().lower() != "english":
        constraints.append(f"Respond in language: {payload.language.strip()}")

    base = payload.prompt.strip()
    if not constraints:
        return base
    return f"{base}\n\nConstraints:\n" + "\n".join(f"- {item}" for item in constraints)


@router.get("/providers", response_model=List[ProviderInfo])
def list_providers(_: User = Depends(get_current_user)) -> List[ProviderInfo]:
    """List available LLM providers, free-tier models, and environment key status."""
    connector = LLMConnector()
    return connector.list_providers()


@router.post("/test", response_model=LLMTestResponse)
async def test_provider(
    payload: LLMTestRequest,
    x_llm_api_key: Optional[str] = Header(default=None, alias="X-LLM-API-Key"),
    _: User = Depends(get_current_user),
) -> LLMTestResponse:
    """Verify connectivity to the selected LLM provider with a minimal prompt."""
    connector = LLMConnector()
    try:
        result = await connector.generate(
            payload.provider,
            "Reply with exactly: OK",
            model=payload.model,
            temperature=0.0,
            max_tokens=16,
            api_key_override=x_llm_api_key,
        )
        return LLMTestResponse(
            ok=True,
            provider=result.provider,
            model=result.model,
            latency_ms=result.latency_ms,
            message=f"Connected to {result.provider.value} ({result.model}) in {result.latency_ms} ms.",
        )
    except LLMError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/run", response_model=PromptStudioRunResponse)
async def run_prompt_studio(
    payload: PromptStudioRunRequest,
    x_llm_api_key: Optional[str] = Header(default=None, alias="X-LLM-API-Key"),
    _: User = Depends(get_current_user),
) -> PromptStudioRunResponse:
    """Execute a prompt in the Phase 1 Prompt Studio."""
    connector = LLMConnector()
    assembled = _assemble_studio_prompt(payload)
    try:
        result = await connector.generate(
            payload.provider,
            assembled,
            model=payload.model,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            api_key_override=x_llm_api_key,
        )
    except LLMError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    return PromptStudioRunResponse(
        provider=result.provider,
        model=result.model,
        assembled_prompt=assembled,
        output=result.text,
        latency_ms=result.latency_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        total_tokens=result.total_tokens,
        estimated_cost_usd=result.estimated_cost_usd,
    )

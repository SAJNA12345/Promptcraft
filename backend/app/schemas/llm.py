"""Pydantic schemas for LLM providers, prompt studio execution, and responses."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class LLMProvider(str, Enum):
    """Supported LLM backend providers."""

    GEMINI = "gemini"
    GROQ = "groq"
    OPENROUTER = "openrouter"
    OPENAI = "openai"
    OLLAMA = "ollama"


class ProviderInfo(BaseModel):
    """Metadata describing an LLM provider and its available models."""

    id: LLMProvider
    name: str
    default_model: str
    models: List[str]
    requires_api_key: bool
    configured_in_env: bool
    is_local: bool
    free_tier_note: str


class PromptStudioRunRequest(BaseModel):
    """Request to run a prompt against the selected LLM provider (Phase 1 Studio)."""

    prompt: str = Field(..., min_length=1, max_length=20000)
    provider: LLMProvider = LLMProvider.GEMINI
    model: Optional[str] = Field(default=None, max_length=120)
    audience: Optional[str] = Field(default=None, max_length=200)
    tone: Optional[str] = Field(default=None, max_length=100)
    word_limit: Optional[int] = Field(default=None, ge=10, le=5000)
    output_format: Optional[str] = Field(default=None, max_length=100)
    language: str = Field(default="English", max_length=50)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=8192)


class PromptStudioRunResponse(BaseModel):
    """LLM execution response returned to the Prompt Studio."""

    provider: LLMProvider
    model: str
    assembled_prompt: str
    output: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class LLMTestRequest(BaseModel):
    """Lightweight connectivity test payload."""

    provider: LLMProvider = LLMProvider.GEMINI
    model: Optional[str] = None


class LLMTestResponse(BaseModel):
    """Connectivity test result."""

    ok: bool
    provider: LLMProvider
    model: str
    latency_ms: int
    message: str

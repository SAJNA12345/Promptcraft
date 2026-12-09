"""Pydantic v2 request and response schemas for PromptCraft."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# --- Auth ---
class UserRegister(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    email: str = Field(..., min_length=5, max_length=128)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(default="user", pattern="^(user|admin)$")


class UserLogin(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    id: int
    username: str
    email: str
    role: str
    created_at: datetime

    model_config = {"from_attributes": True}


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# --- Weights & Preferences ---
class PreferenceWeights(BaseModel):
    effectiveness: float = Field(default=0.55, ge=0.0, le=1.0)
    speed: float = Field(default=0.25, ge=0.0, le=1.0)
    cost: float = Field(default=0.20, ge=0.0, le=1.0)


# --- Privacy Guard ---
class PIIEntity(BaseModel):
    entity_type: str
    original_masked_preview: str
    placeholder: str
    start: int
    end: int
    detector: str  # regex | ner | domain


class PrivacyCheckRequest(BaseModel):
    text: str = Field(..., min_length=1)
    strict_mode: bool = False


class PrivacyCheckResponse(BaseModel):
    masked_text: str
    entities: List[PIIEntity]
    pii_count: int
    risk_level: float
    risk_label: str  # low | medium | high | critical
    route_target: str  # local | cloud
    routing_reason: str
    sensitive_domains: List[str]


# --- Task Encoder & Recommender ---
class TaskFeatures(BaseModel):
    task_category: str
    task_group: str
    needs_facts: float
    needs_code: float
    risk_level: float
    length_norm: float
    word_count: int
    is_creative: float
    is_multistep_reasoning: float
    embedding_backend: str
    embedding_dim: int


class StrategyScore(BaseModel):
    strategy: str
    label: str
    family: str
    supervised_prob: float
    bandit_score: float
    utility_score: float
    expected_quality: float
    expected_cost: float
    expected_latency_s: float
    paper_aligned: bool


class RecommendRequest(BaseModel):
    task: str = Field(..., min_length=1)
    weights: PreferenceWeights = Field(default_factory=PreferenceWeights)
    recommender_mode: str = Field(default="hybrid", pattern="^(hybrid|supervised|linucb|thompson)$")
    risk_level_override: Optional[float] = None


class RecommendResponse(BaseModel):
    features: TaskFeatures
    recommended_strategy: str
    lambda_cost: float
    candidates: List[StrategyScore]
    rationale: str


# --- Prompt Linter ---
class ShapContribution(BaseModel):
    feature: str
    label: str
    value: float
    shap_value: float
    direction: str  # positive | negative
    suggestion: Optional[str] = None
    estimated_gain: float = 0.0


class LintRequest(BaseModel):
    task: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    strategy: str = "chain_of_thought"


class LintResponse(BaseModel):
    predicted_quality: float
    base_value: float
    grade: str
    shap_contributions: List[ShapContribution]
    suggested_fixes: List[str]
    optimized_prompt: str
    predicted_quality_after_fix: float


# --- Cascade & Full Pipeline ---
class CascadeStep(BaseModel):
    tier: str
    tier_index: int
    prompt_used: str
    output_preview: str
    verifier_name: str
    verifier_passed: bool
    verifier_details: List[str]
    latency_ms: float
    tokens_used: int
    cost_usd: float


class PipelineRunRequest(BaseModel):
    task: str = Field(..., min_length=1)
    draft_prompt: Optional[str] = None
    weights: PreferenceWeights = Field(default_factory=PreferenceWeights)
    recommender_mode: str = Field(default="hybrid", pattern="^(hybrid|supervised|linucb|thompson)$")
    auto_apply_linter_fixes: bool = True
    strict_privacy: bool = False
    enable_cascade: bool = True
    strategy_override: Optional[str] = None


class PipelineRunResponse(BaseModel):
    run_id: int
    privacy: PrivacyCheckResponse
    recommendation: RecommendResponse
    lint: LintResponse
    cascade_trace: List[CascadeStep]
    final_tier: str
    verifier_passed: bool
    routed_model: str
    total_cost_usd: float
    total_latency_ms: float
    final_output: str
    explanation: str


class LLMProviderSettingsIn(BaseModel):
    preferred_provider: str = Field(default="auto", pattern="^(auto|gemini|groq|openrouter|ollama|local_fallback)$")
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    groq_api_key: Optional[str] = None
    groq_model: Optional[str] = None
    openrouter_api_key: Optional[str] = None
    openrouter_model: Optional[str] = None
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None


class BanditFeedbackRequest(BaseModel):
    run_id: int
    rating: int = Field(..., ge=1, le=5)
    algorithm: str = Field(default="linucb", pattern="^(linucb|thompson)$")


class BanditFeedbackResponse(BaseModel):
    run_id: int
    strategy: str
    algorithm: str
    reward: float
    pulls: int
    avg_reward: float


# --- Rigorous Judge Evaluation ---
class EvalRunRequest(BaseModel):
    suite_name: str = "Cross-Strategy Rigorous Benchmark"
    task_category: str = "Reasoning & Logical Analysis"
    strategies: List[str] = Field(
        default=["zero_shot", "few_shot", "persona", "chain_of_thought", "self_consistency", "self_refine"]
    )
    judges: List[str] = Field(
        default=["ChatGPT-5", "Claude Sonnet 4", "Gemini 2.5 Flash", "Qwen3-Max", "Grok 4 Fast", "DeepSeek-V3.1"]
    )
    n_repeats: int = Field(default=5, ge=3, le=20)


class BradleyTerryEntry(BaseModel):
    strategy: str
    strength_beta: float
    win_probability: float
    mean_score: float
    ci_lower: float
    ci_upper: float
    rank: int


class LooSensitivityEntry(BaseModel):
    dropped_judge: str
    top_strategy: str
    kendall_tau_vs_full: float
    max_rank_shift: int


class EvalRunResponse(BaseModel):
    eval_id: int
    suite_name: str
    task_category: str
    n_repeats: int
    bradley_terry: List[BradleyTerryEntry]
    krippendorff_alpha: float
    position_swap_consistency: float
    loo_sensitivity: List[LooSensitivityEntry]
    pairwise_win_matrix: Dict[str, Dict[str, float]]


# --- User Study ---
class UserStudyTrialIn(BaseModel):
    participant_id: str = Field(..., min_length=2, max_length=64)
    experience_level: str = Field(default="non-expert", pattern="^(non-expert|intermediate|expert)$")
    task_id: str
    task_category: str
    condition: str = Field(..., pattern="^(baseline|promptcraft)$")
    prompt_used: str = Field(..., min_length=3)
    iterations: int = Field(default=1, ge=1, le=15)
    latency_sec: float = Field(..., gt=0.1, le=600.0)
    quality_score: float = Field(..., ge=0.0, le=10.0)
    compliance_pass: bool = True
    ease_rating: float = Field(..., ge=1.0, le=10.0)
    cognitive_load: float = Field(..., ge=1.0, le=10.0)

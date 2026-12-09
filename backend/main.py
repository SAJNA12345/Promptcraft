"""PromptCraft FastAPI Backend."""

import csv
import io
import json
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from auth import (
    create_access_token,
    get_current_user,
    get_current_user_optional,
    hash_password,
    require_admin,
    verify_password,
)
from config import BASE_DIR, settings
from core.cascade import run_cascade
from core.evaluator import run_rigorous_evaluation
from core.llm_client import provider_status, update_runtime_llm_config
from core.privacy_guard import inspect_and_mask, restore_pii
from core.prompt_linter import PromptLinter
from core.recommender import STRATEGIES, StrategyRecommender
from core.task_encoder import TaskEncoder
from core.user_study import summarize_user_study
from data.paper_benchmarks import (
    CASE_STUDY_PRESETS,
    DECISION_TABLE_II,
    FIG_4_RATINGS,
    FIG_5_OVERALL,
    FIG_7_IMAGE_EVAL,
    PAPER_METADATA,
    TABLE_III_LEETCODE,
    TAXONOMY_TABLE_I,
)
from database import Base, SessionLocal, engine, get_db
from models import BanditArm, EvalRun, PipelineRun, User, UserStudyTrial
from schemas import (
    BanditFeedbackRequest,
    BanditFeedbackResponse,
    EvalRunRequest,
    EvalRunResponse,
    LintRequest,
    LintResponse,
    LLMProviderSettingsIn,
    PipelineRunRequest,
    PipelineRunResponse,
    PrivacyCheckRequest,
    PrivacyCheckResponse,
    RecommendRequest,
    RecommendResponse,
    TokenOut,
    UserLogin,
    UserOut,
    UserRegister,
    UserStudyTrialIn,
)
from seed import seed_database


task_encoder: Optional[TaskEncoder] = None
strategy_recommender: Optional[StrategyRecommender] = None
prompt_linter: Optional[PromptLinter] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global task_encoder, strategy_recommender, prompt_linter
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
    finally:
        db.close()

    task_encoder = TaskEncoder()
    strategy_recommender = StrategyRecommender(task_encoder)
    prompt_linter = PromptLinter()
    yield


app = FastAPI(
    title="PromptCraft API",
    description="Adaptive prompting workbench with learned strategy recommender, SHAP quality linter, verifier-driven escalation cascade, Bradley-Terry judge evaluation, and privacy guard.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_ml():
    assert task_encoder is not None and strategy_recommender is not None and prompt_linter is not None
    return task_encoder, strategy_recommender, prompt_linter


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "providers": provider_status(),
        "models_loaded": task_encoder is not None and strategy_recommender is not None and prompt_linter is not None,
    }


@app.get("/api/settings/llm")
def get_llm_settings():
    return provider_status()


@app.post("/api/settings/llm")
def save_llm_settings(payload: LLMProviderSettingsIn):
    return update_runtime_llm_config({k: v for k, v in payload.model_dump().items() if v is not None})


# --- Authentication ---
@app.post("/api/auth/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegister, db: Session = Depends(get_db)):
    if db.query(User).filter((User.username == payload.username) | (User.email == payload.email)).first():
        raise HTTPException(status_code=400, detail="Username or email already registered.")
    user = User(
        username=payload.username,
        email=payload.email,
        hashed_password=hash_password(payload.password),
        role="user",  # public registration always defaults to standard user
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return TokenOut(access_token=create_access_token(user), user=UserOut.model_validate(user))


@app.post("/api/auth/login", response_model=TokenOut)
def login(payload: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == payload.username).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")
    return TokenOut(access_token=create_access_token(user), user=UserOut.model_validate(user))


@app.get("/api/auth/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return UserOut.model_validate(user)


# --- Taxonomy & Benchmark Reference Endpoints ---
@app.get("/api/reference/taxonomy")
@app.get("/api/paper/taxonomy")
def get_reference_taxonomy():
    return {
        "metadata": PAPER_METADATA,
        "taxonomy_table_i": TAXONOMY_TABLE_I,
        "decision_table_ii": DECISION_TABLE_II,
        "strategies": STRATEGIES,
        "case_studies": CASE_STUDY_PRESETS,
    }


@app.get("/api/reference/benchmarks")
@app.get("/api/paper/benchmarks")
def get_reference_benchmarks():
    return {
        "fig_4_ratings": FIG_4_RATINGS,
        "fig_5_overall": FIG_5_OVERALL,
        "table_iii_leetcode": TABLE_III_LEETCODE,
        "fig_7_image_eval": FIG_7_IMAGE_EVAL,
    }


# --- Core Pipeline Endpoints ---
@app.post("/api/pipeline/privacy-check", response_model=PrivacyCheckResponse)
def privacy_check(payload: PrivacyCheckRequest):
    res, _ = inspect_and_mask(payload.text, strict_mode=payload.strict_mode)
    return res


@app.post("/api/pipeline/recommend", response_model=RecommendResponse)
def recommend_strategy(payload: RecommendRequest, db: Session = Depends(get_db)):
    _, rec, _ = _get_ml()
    return rec.recommend(
        db=db,
        task=payload.task,
        weights=payload.weights,
        recommender_mode=payload.recommender_mode,
        risk_level_override=payload.risk_level_override,
    )


@app.post("/api/pipeline/lint", response_model=LintResponse)
def lint_prompt(payload: LintRequest):
    _, _, linter = _get_ml()
    return linter.lint(task=payload.task, prompt=payload.prompt, strategy=payload.strategy)


@app.post("/api/pipeline/run", response_model=PipelineRunResponse)
def run_full_pipeline(
    payload: PipelineRunRequest,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    _, rec, linter = _get_ml()

    # 1. Privacy Guard
    privacy_res, pii_map = inspect_and_mask(payload.task, strict_mode=payload.strict_privacy)
    masked_task = privacy_res.masked_text

    # 2. Task Encoder + Learned Strategy Recommender
    rec_res = rec.recommend(
        db=db,
        task=masked_task,
        weights=payload.weights,
        recommender_mode=payload.recommender_mode,
        risk_level_override=privacy_res.risk_level,
    )
    chosen_strategy = payload.strategy_override or rec_res.recommended_strategy

    # 3. Prompt Builder & SHAP Linter
    initial_prompt = payload.draft_prompt.strip() if (payload.draft_prompt and payload.draft_prompt.strip()) else masked_task
    # Also mask draft prompt if user included PII there
    masked_draft, draft_pii_map = inspect_and_mask(initial_prompt, strict_mode=payload.strict_privacy)
    pii_map.update(draft_pii_map)

    lint_res = linter.lint(task=masked_task, prompt=masked_draft.masked_text, strategy=chosen_strategy)
    prompt_for_cascade = lint_res.optimized_prompt if payload.auto_apply_linter_fixes else masked_draft.masked_text

    # 4. Cost-Aware Escalation Cascade + Domain Verifiers
    trace, final_tier, verifier_passed, total_cost, total_latency, raw_output, model_used = run_cascade(
        masked_task=masked_task,
        features=rec_res.features,
        recommended_strategy=chosen_strategy,
        optimized_prompt=prompt_for_cascade,
        route_target=privacy_res.route_target,
        linter=linter,
        enable_cascade=payload.enable_cascade,
    )

    # 5. Restore PII in final response
    restored_output = restore_pii(raw_output, pii_map)

    explanation = (
        f"Privacy Guard detected {privacy_res.pii_count} PII entities (risk={privacy_res.risk_level:.2f}, {privacy_res.risk_label}) "
        f"and routed to `{model_used}`. Recommender classified task as '{rec_res.features.task_category}' and chose "
        f"`{chosen_strategy}` (λ={rec_res.lambda_cost}). Prompt Linter improved estimated quality from {lint_res.predicted_quality} "
        f"to {lint_res.predicted_quality_after_fix}. Escalation Cascade terminated at `{final_tier}` across {len(trace)} tier(s) "
        f"(verifier {'PASSED' if verifier_passed else 'FAILED'})."
    )

    db_run = PipelineRun(
        user_id=current_user.id if current_user else None,
        raw_task_preview=masked_task[:230],
        masked_task=masked_task,
        pii_count=privacy_res.pii_count,
        pii_entities_json=json.dumps([e.model_dump() for e in privacy_res.entities]),
        risk_level=privacy_res.risk_level,
        routed_model=model_used,
        task_category=rec_res.features.task_category,
        task_group=rec_res.features.task_group,
        recommended_strategy=chosen_strategy,
        recommender_mode=payload.recommender_mode,
        weights_json=json.dumps(payload.weights.model_dump()),
        prompt_initial=masked_draft.masked_text,
        prompt_optimized=prompt_for_cascade,
        linter_score_before=lint_res.predicted_quality,
        linter_score_after=lint_res.predicted_quality_after_fix,
        shap_json=json.dumps([s.model_dump() for s in lint_res.shap_contributions]),
        cascade_trace_json=json.dumps([c.model_dump() for c in trace]),
        final_tier=final_tier,
        verifier_passed=verifier_passed,
        total_cost_usd=total_cost,
        total_latency_ms=total_latency,
        final_output=restored_output,
        explanation=explanation,
    )
    db.add(db_run)
    db.commit()
    db.refresh(db_run)

    return PipelineRunResponse(
        run_id=db_run.id,
        privacy=privacy_res,
        recommendation=rec_res,
        lint=lint_res,
        cascade_trace=trace,
        final_tier=final_tier,
        verifier_passed=verifier_passed,
        routed_model=model_used,
        total_cost_usd=total_cost,
        total_latency_ms=total_latency,
        final_output=restored_output,
        explanation=explanation,
    )


@app.post("/api/pipeline/feedback", response_model=BanditFeedbackResponse)
def submit_bandit_feedback(payload: BanditFeedbackRequest, db: Session = Depends(get_db)):
    enc, rec, _ = _get_ml()
    run = db.query(PipelineRun).filter(PipelineRun.id == payload.run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found.")

    context, _ = enc.encode(run.masked_task, risk_level=run.risk_level)
    weights_dict = json.loads(run.weights_json)
    w_sum = max(1e-6, weights_dict["effectiveness"] + weights_dict["speed"] + weights_dict["cost"])
    lambda_cost = 0.15 + 1.35 * ((weights_dict["cost"] + 0.5 * weights_dict["speed"]) / w_sum)

    quality_norm = (payload.rating - 1.0) / 4.0  # map 1-5 stars to [0.0, 1.0]
    reward, pulls, avg_reward = rec.update_bandit(
        db=db,
        strategy=run.recommended_strategy,
        context=context,
        quality_norm=quality_norm,
        cost_usd=run.total_cost_usd,
        lambda_cost=lambda_cost,
        algorithm=payload.algorithm,
    )
    run.user_rating = payload.rating
    run.bandit_reward = reward
    db.commit()

    return BanditFeedbackResponse(
        run_id=run.id,
        strategy=run.recommended_strategy,
        algorithm=payload.algorithm,
        reward=reward,
        pulls=pulls,
        avg_reward=avg_reward,
    )


@app.get("/api/bandit/stats")
def get_bandit_stats(algorithm: str = Query(default="linucb", pattern="^(linucb|thompson)$"), db: Session = Depends(get_db)):
    _, rec, _ = _get_ml()
    arms = rec.ensure_bandit_arms(db, algorithm)
    return [
        {
            "strategy": arm.strategy,
            "algorithm": arm.algorithm,
            "pulls": arm.pulls,
            "total_reward": round(arm.total_reward, 4),
            "avg_reward": round(arm.total_reward / arm.pulls, 4) if arm.pulls > 0 else 0.0,
        }
        for arm in arms.values()
    ]


# --- Rigorous Judge Evaluation Endpoints ---
@app.post("/api/eval/run", response_model=EvalRunResponse)
def run_eval_suite(
    payload: EvalRunRequest,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    if len(payload.strategies) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 strategies for pairwise Bradley-Terry ranking.")
    if len(payload.judges) < 2:
        raise HTTPException(status_code=400, detail="Select at least 2 judges for inter-rater agreement.")

    res = run_rigorous_evaluation(
        task_category=payload.task_category,
        strategies=payload.strategies,
        judges=payload.judges,
        n_repeats=payload.n_repeats,
    )

    row = EvalRun(
        user_id=current_user.id if current_user else None,
        suite_name=payload.suite_name,
        task_category=payload.task_category,
        strategies_json=json.dumps(payload.strategies),
        judges_json=json.dumps(payload.judges),
        n_repeats=payload.n_repeats,
        bradley_terry_json=json.dumps(res["bradley_terry"]),
        krippendorff_alpha=res["krippendorff_alpha"],
        position_swap_consistency=res["position_swap_consistency"],
        loo_sensitivity_json=json.dumps(res["loo_sensitivity"]),
        raw_summary_json=json.dumps(res["raw_summary"]),
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    return EvalRunResponse(
        eval_id=row.id,
        suite_name=row.suite_name,
        task_category=row.task_category,
        n_repeats=row.n_repeats,
        bradley_terry=res["bradley_terry"],
        krippendorff_alpha=res["krippendorff_alpha"],
        position_swap_consistency=res["position_swap_consistency"],
        loo_sensitivity=res["loo_sensitivity"],
        pairwise_win_matrix=res["pairwise_win_matrix"],
    )


@app.get("/api/eval/history")
def list_eval_history(db: Session = Depends(get_db)):
    rows = db.query(EvalRun).order_by(EvalRun.created_at.desc()).limit(20).all()
    return [
        {
            "eval_id": r.id,
            "suite_name": r.suite_name,
            "task_category": r.task_category,
            "n_repeats": r.n_repeats,
            "strategies": json.loads(r.strategies_json),
            "judges": json.loads(r.judges_json),
            "bradley_terry": json.loads(r.bradley_terry_json),
            "krippendorff_alpha": r.krippendorff_alpha,
            "position_swap_consistency": r.position_swap_consistency,
            "loo_sensitivity": json.loads(r.loo_sensitivity_json),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


# --- User Study Endpoints ---
@app.get("/api/study/summary")
def get_study_summary(db: Session = Depends(get_db)):
    return summarize_user_study(db)


@app.post("/api/study/trial", status_code=status.HTTP_201_CREATED)
def submit_study_trial(payload: UserStudyTrialIn, db: Session = Depends(get_db)):
    trial = UserStudyTrial(**payload.model_dump())
    db.add(trial)
    db.commit()
    db.refresh(trial)
    return {"id": trial.id, "status": "recorded"}


# --- History & Export ---
@app.get("/api/runs")
def list_runs(
    limit: int = Query(default=40, ge=1, le=200),
    category: Optional[str] = None,
    route_only: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
):
    q = db.query(PipelineRun)
    if current_user and current_user.role != "admin":
        q = q.filter((PipelineRun.user_id == current_user.id) | (PipelineRun.user_id.is_(None)))
    if category:
        q = q.filter(PipelineRun.task_category == category)
    if route_only:
        q = q.filter(PipelineRun.routed_model.contains(route_only))

    rows = q.order_by(PipelineRun.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "raw_task_preview": r.raw_task_preview,
            "pii_count": r.pii_count,
            "risk_level": r.risk_level,
            "routed_model": r.routed_model,
            "task_category": r.task_category,
            "task_group": r.task_group,
            "recommended_strategy": r.recommended_strategy,
            "recommender_mode": r.recommender_mode,
            "linter_score_before": r.linter_score_before,
            "linter_score_after": r.linter_score_after,
            "final_tier": r.final_tier,
            "verifier_passed": r.verifier_passed,
            "total_cost_usd": r.total_cost_usd,
            "total_latency_ms": r.total_latency_ms,
            "user_rating": r.user_rating,
            "bandit_reward": r.bandit_reward,
            "explanation": r.explanation,
            "final_output": r.final_output,
            "prompt_optimized": r.prompt_optimized,
            "cascade_trace": json.loads(r.cascade_trace_json),
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@app.get("/api/runs/export/csv")
def export_runs_csv(db: Session = Depends(get_db)):
    rows = db.query(PipelineRun).order_by(PipelineRun.created_at.desc()).limit(500).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "created_at",
            "task_preview",
            "task_category",
            "task_group",
            "recommended_strategy",
            "final_tier",
            "verifier_passed",
            "pii_count",
            "risk_level",
            "routed_model",
            "linter_before",
            "linter_after",
            "total_cost_usd",
            "total_latency_ms",
            "user_rating",
            "bandit_reward",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.id,
                r.created_at.isoformat(),
                r.raw_task_preview,
                r.task_category,
                r.task_group,
                r.recommended_strategy,
                r.final_tier,
                r.verifier_passed,
                r.pii_count,
                r.risk_level,
                r.routed_model,
                r.linter_score_before,
                r.linter_score_after,
                r.total_cost_usd,
                r.total_latency_ms,
                r.user_rating or "",
                r.bandit_reward or "",
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=promptcraft_pipeline_runs.csv"},
    )


@app.post("/api/admin/retrain")
def retrain_models(admin: User = Depends(require_admin)):
    from train_models import train_all

    summary = train_all()
    task_encoder._load_or_fit()
    strategy_recommender._load_or_fit()
    prompt_linter._load_or_fit()
    return {"retrained_by": admin.username, **summary}


FRONTEND_DIST = BASE_DIR.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")

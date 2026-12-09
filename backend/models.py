"""SQLAlchemy ORM models for users, pipeline runs, bandit state, evaluations, and user study."""

from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(128), unique=True, nullable=False, index=True)
    hashed_password = Column(String(256), nullable=False)
    role = Column(String(32), default="user", nullable=False)  # 'admin' or 'user'
    created_at = Column(DateTime(timezone=timezone.utc), default=utcnow)

    runs = relationship("PipelineRun", back_populates="user", cascade="all, delete-orphan")
    evals = relationship("EvalRun", back_populates="user", cascade="all, delete-orphan")


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)

    raw_task_preview = Column(String(240), nullable=False)
    masked_task = Column(Text, nullable=False)
    pii_count = Column(Integer, default=0)
    pii_entities_json = Column(Text, default="[]")
    risk_level = Column(Float, default=0.0)
    routed_model = Column(String(64), nullable=False)

    task_category = Column(String(64), nullable=False)
    task_group = Column(String(32), nullable=False)  # Organizational | Innovative
    recommended_strategy = Column(String(64), nullable=False)
    recommender_mode = Column(String(32), default="hybrid")
    weights_json = Column(Text, nullable=False)

    prompt_initial = Column(Text, nullable=False)
    prompt_optimized = Column(Text, nullable=False)
    linter_score_before = Column(Float, default=0.0)
    linter_score_after = Column(Float, default=0.0)
    shap_json = Column(Text, default="[]")

    cascade_trace_json = Column(Text, default="[]")
    final_tier = Column(String(64), nullable=False)
    verifier_passed = Column(Boolean, default=True)
    total_cost_usd = Column(Float, default=0.0)
    total_latency_ms = Column(Float, default=0.0)

    final_output = Column(Text, nullable=False)
    explanation = Column(Text, nullable=False)

    user_rating = Column(Integer, nullable=True)  # 1-5
    bandit_reward = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=timezone.utc), default=utcnow, index=True)

    user = relationship("User", back_populates="runs")


class BanditArm(Base):
    __tablename__ = "bandit_arms"

    id = Column(Integer, primary_key=True, index=True)
    strategy = Column(String(64), nullable=False, index=True)
    algorithm = Column(String(32), nullable=False, index=True)  # linucb | thompson
    dim = Column(Integer, nullable=False)
    a_matrix_json = Column(Text, nullable=False)
    b_vector_json = Column(Text, nullable=False)
    pulls = Column(Integer, default=0)
    total_reward = Column(Float, default=0.0)
    updated_at = Column(DateTime(timezone=timezone.utc), default=utcnow, onupdate=utcnow)


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    suite_name = Column(String(128), nullable=False)
    task_category = Column(String(64), nullable=False)
    strategies_json = Column(Text, nullable=False)
    judges_json = Column(Text, nullable=False)
    n_repeats = Column(Integer, default=5)
    bradley_terry_json = Column(Text, nullable=False)
    krippendorff_alpha = Column(Float, nullable=False)
    position_swap_consistency = Column(Float, nullable=False)
    loo_sensitivity_json = Column(Text, nullable=False)
    raw_summary_json = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=timezone.utc), default=utcnow)

    user = relationship("User", back_populates="evals")


class UserStudyTrial(Base):
    __tablename__ = "user_study_trials"

    id = Column(Integer, primary_key=True, index=True)
    participant_id = Column(String(64), nullable=False, index=True)
    experience_level = Column(String(32), default="non-expert")
    task_id = Column(String(64), nullable=False)
    task_category = Column(String(64), nullable=False)
    condition = Column(String(32), nullable=False)  # baseline | promptcraft
    prompt_used = Column(Text, nullable=False)
    iterations = Column(Integer, default=1)
    latency_sec = Column(Float, nullable=False)
    quality_score = Column(Float, nullable=False)  # 0 - 10
    compliance_pass = Column(Boolean, default=True)
    ease_rating = Column(Float, nullable=False)  # 1 - 10
    cognitive_load = Column(Float, nullable=False)  # NASA-TLX 1 - 10
    created_at = Column(DateTime(timezone=timezone.utc), default=utcnow)

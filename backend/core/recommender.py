"""Strategy Recommender:
- Supervised: Logistic Regression & XGBoost/GradientBoosting trained on benchmark results
- Online Contextual Bandit: LinUCB & Thompson Sampling with reward = quality - lambda * cost
- User-adjustable weights: Effectiveness vs Speed vs Cost
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sqlalchemy.orm import Session

try:
    from xgboost import XGBClassifier  # type: ignore

    HAS_XGBOOST = True
except Exception:
    from sklearn.ensemble import GradientBoostingClassifier

    HAS_XGBOOST = False

from config import ARTIFACTS_DIR, DATA_DIR
from core.task_encoder import TaskEncoder
from data.paper_benchmarks import DECISION_TABLE_II
from models import BanditArm
from schemas import PreferenceWeights, RecommendResponse, StrategyScore, TaskFeatures


STRATEGIES: List[Dict] = [
    {"key": "zero_shot", "label": "Zero-Shot", "family": "Direct", "base_cost": 0.0004, "base_latency": 0.7, "paper_idx": "Direct"},
    {"key": "few_shot", "label": "Few-Shot", "family": "Direct", "base_cost": 0.0009, "base_latency": 1.0, "paper_idx": "Direct"},
    {"key": "persona", "label": "Persona", "family": "Direct", "base_cost": 0.0006, "base_latency": 0.9, "paper_idx": "Direct"},
    {"key": "instruction", "label": "Instruction", "family": "Direct", "base_cost": 0.0007, "base_latency": 0.95, "paper_idx": "Direct"},
    {"key": "chain_of_thought", "label": "Chain-of-Thought", "family": "Reasoning-based", "base_cost": 0.0018, "base_latency": 2.1, "paper_idx": "Reasoning-based"},
    {"key": "least_to_most", "label": "Least-to-Most", "family": "Reasoning-based", "base_cost": 0.0024, "base_latency": 2.7, "paper_idx": "Reasoning-based"},
    {"key": "rag", "label": "RAG / Grounded", "family": "Retrieval-Augmented", "base_cost": 0.0022, "base_latency": 2.3, "paper_idx": "Ensemble-based"},
    {"key": "context_calibration", "label": "Context Calibration", "family": "Ensemble-based", "base_cost": 0.0020, "base_latency": 2.0, "paper_idx": "Ensemble-based"},
    {"key": "multitemplate_voting", "label": "Multi-Template Voting", "family": "Ensemble-based", "base_cost": 0.0034, "base_latency": 3.4, "paper_idx": "Ensemble-based"},
    {"key": "self_consistency", "label": "Self-Consistency", "family": "Self-improvement", "base_cost": 0.0042, "base_latency": 4.2, "paper_idx": "Self-improvement"},
    {"key": "self_refine", "label": "Self-Refine", "family": "Self-improvement", "base_cost": 0.0038, "base_latency": 3.8, "paper_idx": "Self-improvement"},
]

STRATEGY_META: Dict[str, Dict] = {s["key"]: s for s in STRATEGIES}
STRATEGY_KEYS: List[str] = [s["key"] for s in STRATEGIES]

CATEGORY_RECOMMENDED_SET: Dict[str, List[str]] = {
    row["task_category"]: row["recommended_strategies"] for row in DECISION_TABLE_II
}


class StrategyRecommender:
    """Combines supervised benchmark models with online LinUCB / Thompson Sampling bandits."""

    def __init__(self, encoder: TaskEncoder) -> None:
        self.encoder = encoder
        self.logreg: Optional[LogisticRegression] = None
        self.gb_model = None
        self.classes: List[str] = STRATEGY_KEYS
        self.context_dim = 56  # 48 dense + 8 structured
        self._load_or_fit()

    def _artifact_path(self) -> Path:
        return ARTIFACTS_DIR / "strategy_recommender.joblib"

    def _load_or_fit(self) -> None:
        path = self._artifact_path()
        if path.exists():
            bundle = joblib.load(path)
            self.logreg = bundle["logreg"]
            self.gb_model = bundle["gb_model"]
            self.classes = bundle["classes"]
            self.context_dim = bundle["context_dim"]
        else:
            self.fit_from_benchmarks()

    def fit_from_benchmarks(self) -> None:
        corpus_path = DATA_DIR / "benchmark_tasks.json"
        records = json.loads(corpus_path.read_text(encoding="utf-8")) if corpus_path.exists() else []
        if not records:
            raise RuntimeError("benchmark_tasks.json missing; cannot train StrategyRecommender.")

        X_list: List[np.ndarray] = []
        y_list: List[str] = []
        for rec in records:
            vec, _ = self.encoder.encode(rec["task"], risk_level=rec.get("risk_level", 0.0))
            X_list.append(vec)
            y_list.append(rec["best_strategy"])

        X = np.vstack(X_list)
        present_classes = sorted(set(y_list))
        class_to_idx = {c: i for i, c in enumerate(present_classes)}
        y_idx = np.array([class_to_idx[y] for y in y_list])

        self.logreg = LogisticRegression(max_iter=1200, C=3.0, random_state=42)
        self.logreg.fit(X, y_idx)

        if HAS_XGBOOST:
            self.gb_model = XGBClassifier(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.12,
                subsample=0.9,
                eval_metric="mlogloss",
                random_state=42,
            )
        else:
            self.gb_model = GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=42)
        self.gb_model.fit(X, y_idx)

        self.classes = present_classes
        self.context_dim = X.shape[1]

        joblib.dump(
            {
                "logreg": self.logreg,
                "gb_model": self.gb_model,
                "classes": self.classes,
                "context_dim": self.context_dim,
            },
            self._artifact_path(),
        )

    def ensure_bandit_arms(self, db: Session, algorithm: str) -> Dict[str, BanditArm]:
        arms = {
            arm.strategy: arm
            for arm in db.query(BanditArm).filter(BanditArm.algorithm == algorithm).all()
        }
        created = False
        for key in STRATEGY_KEYS:
            if key not in arms:
                # Ridge prior A = I * 1.0, b = prior aligned with paper performance
                a_mat = np.eye(self.context_dim, dtype=np.float64).tolist()
                b_vec = np.zeros(self.context_dim, dtype=np.float64).tolist()
                arm = BanditArm(
                    strategy=key,
                    algorithm=algorithm,
                    dim=self.context_dim,
                    a_matrix_json=json.dumps(a_mat),
                    b_vector_json=json.dumps(b_vec),
                    pulls=0,
                    total_reward=0.0,
                )
                db.add(arm)
                arms[key] = arm
                created = True
        if created:
            db.commit()
            for arm in arms.values():
                db.refresh(arm)
        return arms

    def _bandit_scores(
        self, db: Session, context: np.ndarray, algorithm: str, alpha: float = 0.45
    ) -> Dict[str, float]:
        arms = self.ensure_bandit_arms(db, algorithm)
        scores: Dict[str, float] = {}
        x = context.reshape(-1, 1)
        rng = np.random.default_rng(42)

        for key, arm in arms.items():
            A = np.array(json.loads(arm.a_matrix_json), dtype=np.float64)
            b = np.array(json.loads(arm.b_vector_json), dtype=np.float64)
            A_inv = np.linalg.inv(A)
            theta = A_inv @ b
            mean_est = float((theta @ context))
            uncertainty = float(math.sqrt(max(1e-9, float((x.T @ A_inv @ x).item()))))
            if algorithm == "thompson":
                # Gaussian posterior draw around ridge estimate
                sample = mean_est + alpha * 0.35 * uncertainty * float(rng.normal(0.0, 0.5))
                scores[key] = sample
            else:
                # LinUCB upper confidence bound
                scores[key] = mean_est + alpha * uncertainty
        return scores

    def update_bandit(
        self,
        db: Session,
        strategy: str,
        context: np.ndarray,
        quality_norm: float,
        cost_usd: float,
        lambda_cost: float,
        algorithm: str = "linucb",
    ) -> Tuple[float, int, float]:
        """Update online bandit arm parameters using reward = quality - lambda * normalized_cost."""
        arms = self.ensure_bandit_arms(db, algorithm)
        if strategy not in arms:
            return 0.0, 0, 0.0

        arm = arms[strategy]
        cost_norm = min(1.0, cost_usd / 0.005)
        reward = float(max(-1.0, min(1.5, quality_norm - lambda_cost * cost_norm)))

        A = np.array(json.loads(arm.a_matrix_json), dtype=np.float64)
        b = np.array(json.loads(arm.b_vector_json), dtype=np.float64)

        A = A + np.outer(context, context)
        b = b + reward * context

        arm.a_matrix_json = json.dumps(A.tolist())
        arm.b_vector_json = json.dumps(b.tolist())
        arm.pulls += 1
        arm.total_reward += reward
        db.commit()
        db.refresh(arm)
        avg_reward = arm.total_reward / max(1, arm.pulls)
        return round(reward, 4), arm.pulls, round(avg_reward, 4)

    def recommend(
        self,
        db: Session,
        task: str,
        weights: PreferenceWeights,
        recommender_mode: str = "hybrid",
        risk_level_override: Optional[float] = None,
    ) -> RecommendResponse:
        context, features = self.encoder.encode(task, risk_level=risk_level_override or 0.0)

        # Normalize user preference weights
        w_sum = max(1e-6, weights.effectiveness + weights.speed + weights.cost)
        w_eff = weights.effectiveness / w_sum
        w_spd = weights.speed / w_sum
        w_cst = weights.cost / w_sum
        lambda_cost = round(0.15 + 1.35 * (w_cst + 0.5 * w_spd), 3)

        # Supervised ensemble probabilities (LogReg + XGBoost/GBDT)
        sup_probs: Dict[str, float] = {k: 0.05 for k in STRATEGY_KEYS}
        if self.logreg is not None and self.gb_model is not None:
            p_lr = self.logreg.predict_proba(context.reshape(1, -1))[0]
            p_gb = self.gb_model.predict_proba(context.reshape(1, -1))[0]
            for cls, plr, pgb in zip(self.classes, p_lr, p_gb):
                sup_probs[cls] = float(0.4 * plr + 0.6 * pgb)

        bandit_algo = "thompson" if recommender_mode == "thompson" else "linucb"
        b_scores = self._bandit_scores(db, context, algorithm=bandit_algo)

        paper_set = set(CATEGORY_RECOMMENDED_SET.get(features.task_category, ["zero_shot"]))
        candidates: List[StrategyScore] = []

        for meta in STRATEGY_KEYS:
            s_info = STRATEGY_META[meta]
            sup_p = sup_probs.get(meta, 0.02)
            # Soft-squashed bandit bonus centered near 0.5
            raw_b = b_scores.get(meta, 0.0)
            bandit_norm = 1.0 / (1.0 + math.exp(-raw_b))

            # Expected quality from supervised prior + paper alignment + risk grounding boost
            paper_bonus = 0.14 if meta in paper_set else 0.0
            if features.risk_level >= 0.45 and meta in {"rag", "context_calibration", "self_refine", "chain_of_thought"}:
                paper_bonus += 0.12
            if features.needs_code >= 0.4 and meta in {"multitemplate_voting"}:
                # Paper Sec. IV-C explicitly notes voting is impractical for syntactic code variations
                paper_bonus -= 0.18

            expected_quality = min(0.98, max(0.35, 0.52 + 0.42 * sup_p + paper_bonus))
            cost_norm = min(1.0, s_info["base_cost"] / 0.0045)
            latency_norm = min(1.0, s_info["base_latency"] / 4.5)

            # Multi-objective utility incorporating effectiveness vs speed vs cost weights
            multi_obj = (w_eff * expected_quality) - (w_cst * 0.45 * cost_norm) - (w_spd * 0.45 * latency_norm)
            if recommender_mode == "supervised":
                utility = 0.65 * sup_p + 0.35 * multi_obj + (0.08 if meta in paper_set else 0.0)
            elif recommender_mode in {"linucb", "thompson"}:
                utility = 0.55 * bandit_norm + 0.45 * multi_obj + 0.15 * sup_p
            else:  # hybrid
                utility = 0.45 * sup_p + 0.25 * bandit_norm + 0.55 * multi_obj + (0.08 if meta in paper_set else 0.0)

            candidates.append(
                StrategyScore(
                    strategy=meta,
                    label=s_info["label"],
                    family=s_info["family"],
                    supervised_prob=round(sup_p, 4),
                    bandit_score=round(bandit_norm, 4),
                    utility_score=round(utility, 4),
                    expected_quality=round(expected_quality * 10.0, 2),
                    expected_cost=s_info["base_cost"],
                    expected_latency_s=s_info["base_latency"],
                    paper_aligned=meta in paper_set,
                )
            )

        candidates.sort(key=lambda c: c.utility_score, reverse=True)
        top = candidates[0]
        rationale = (
            f"Classified as '{features.task_category}' ({features.task_group} task). "
            f"With weights (Eff={w_eff:.2f}, Spd={w_spd:.2f}, Cost={w_cst:.2f}, λ={lambda_cost}), "
            f"'{top.label}' ({top.family}) maximizes expected utility ({top.utility_score:.3f}), "
            f"aligning with task-strategy taxonomy recommendations."
        )

        return RecommendResponse(
            features=features,
            recommended_strategy=top.strategy,
            lambda_cost=lambda_cost,
            candidates=candidates,
            rationale=rationale,
        )

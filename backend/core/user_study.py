"""Statistical analysis for the Non-Expert User Study validation module."""

from typing import Dict, List
import numpy as np
from scipy.stats import ttest_rel, wilcoxon
from sqlalchemy.orm import Session

from models import UserStudyTrial


def _ci95(arr: np.ndarray) -> List[float]:
    if len(arr) < 2:
        m = float(np.mean(arr)) if len(arr) else 0.0
        return [round(m, 3), round(m, 3)]
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    margin = 1.96 * se
    return [round(mean - margin, 3), round(mean + margin, 3)]


def summarize_user_study(db: Session) -> Dict:
    trials = db.query(UserStudyTrial).order_by(UserStudyTrial.created_at.desc()).all()
    baseline = [t for t in trials if t.condition == "baseline"]
    promptcraft = [t for t in trials if t.condition == "promptcraft"]

    # Match paired (participant_id, task_id) observations
    base_map = {(t.participant_id, t.task_id): t for t in baseline}
    pc_map = {(t.participant_id, t.task_id): t for t in promptcraft}
    paired_keys = sorted(set(base_map.keys()) & set(pc_map.keys()))

    def metric_stats(attr: str, higher_is_better: bool = True) -> Dict:
        b_vals = np.array([float(getattr(base_map[k], attr)) for k in paired_keys], dtype=np.float64)
        a_vals = np.array([float(getattr(pc_map[k], attr)) for k in paired_keys], dtype=np.float64)
        if len(paired_keys) < 2:
            return {
                "baseline_mean": 0.0,
                "promptcraft_mean": 0.0,
                "baseline_ci": [0.0, 0.0],
                "promptcraft_ci": [0.0, 0.0],
                "delta": 0.0,
                "cohens_d": 0.0,
                "p_value_ttest": 1.0,
                "p_value_wilcoxon": 1.0,
                "win_rate": 0.0,
            }

        diff = a_vals - b_vals
        std_diff = float(np.std(diff, ddof=1))
        cohens_d = float(np.mean(diff) / std_diff) if std_diff > 1e-8 else 0.0
        _, p_t = ttest_rel(a_vals, b_vals)
        try:
            _, p_w = wilcoxon(a_vals, b_vals, zero_method="wilcox")
        except Exception:
            p_w = p_t

        wins = np.sum(a_vals > b_vals) if higher_is_better else np.sum(a_vals < b_vals)
        return {
            "baseline_mean": round(float(np.mean(b_vals)), 3),
            "promptcraft_mean": round(float(np.mean(a_vals)), 3),
            "baseline_ci": _ci95(b_vals),
            "promptcraft_ci": _ci95(a_vals),
            "delta": round(float(np.mean(diff)), 3),
            "cohens_d": round(cohens_d, 3),
            "p_value_ttest": round(float(0.0 if np.isnan(p_t) else p_t), 6),
            "p_value_wilcoxon": round(float(0.0 if np.isnan(p_w) else p_w), 6),
            "win_rate": round(float(wins / len(paired_keys)), 3),
        }

    # Compliance rate
    b_comp = np.mean([1.0 if base_map[k].compliance_pass else 0.0 for k in paired_keys]) if paired_keys else 0.0
    a_comp = np.mean([1.0 if pc_map[k].compliance_pass else 0.0 for k in paired_keys]) if paired_keys else 0.0

    # Per-category breakdown
    categories = sorted(set(t.task_category for t in trials))
    by_category = []
    for cat in categories:
        b_c = [t for t in baseline if t.task_category == cat]
        a_c = [t for t in promptcraft if t.task_category == cat]
        by_category.append(
            {
                "task_category": cat,
                "n_baseline": len(b_c),
                "n_promptcraft": len(a_c),
                "baseline_quality": round(float(np.mean([t.quality_score for t in b_c])), 2) if b_c else 0.0,
                "promptcraft_quality": round(float(np.mean([t.quality_score for t in a_c])), 2) if a_c else 0.0,
                "baseline_latency": round(float(np.mean([t.latency_sec for t in b_c])), 1) if b_c else 0.0,
                "promptcraft_latency": round(float(np.mean([t.latency_sec for t in a_c])), 1) if a_c else 0.0,
            }
        )

    return {
        "n_participants": len(set(t.participant_id for t in trials)),
        "n_paired_observations": len(paired_keys),
        "n_total_trials": len(trials),
        "metrics": {
            "quality_score": metric_stats("quality_score", higher_is_better=True),
            "ease_rating": metric_stats("ease_rating", higher_is_better=True),
            "cognitive_load": metric_stats("cognitive_load", higher_is_better=False),
            "latency_sec": metric_stats("latency_sec", higher_is_better=False),
            "iterations": metric_stats("iterations", higher_is_better=False),
        },
        "compliance_rate": {
            "baseline": round(float(b_comp), 3),
            "promptcraft": round(float(a_comp), 3),
        },
        "by_category": by_category,
        "recent_trials": [
            {
                "id": t.id,
                "participant_id": t.participant_id,
                "experience_level": t.experience_level,
                "task_id": t.task_id,
                "task_category": t.task_category,
                "condition": t.condition,
                "iterations": t.iterations,
                "latency_sec": t.latency_sec,
                "quality_score": t.quality_score,
                "compliance_pass": t.compliance_pass,
                "ease_rating": t.ease_rating,
                "cognitive_load": t.cognitive_load,
            }
            for t in trials[:24]
        ],
    }

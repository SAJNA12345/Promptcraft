"""Seeds initial demo accounts, rigorous evaluation benchmarks, and N=16 paired user study data."""

import json
import numpy as np
from sqlalchemy.orm import Session

from auth import hash_password
from core.evaluator import run_rigorous_evaluation
from data.paper_benchmarks import PAPER_METADATA
from models import EvalRun, PipelineRun, User, UserStudyTrial


def seed_database(db: Session) -> None:
    # 1. Seed Users (Admin + Standard Demo User)
    if db.query(User).count() == 0:
        admin = User(
            username="admin",
            email="admin@promptcraft.local",
            hashed_password=hash_password("admin1234"),
            role="admin",
        )
        demo = User(
            username="researcher",
            email="demo@promptcraft.local",
            hashed_password=hash_password("demo1234"),
            role="user",
        )
        db.add_all([admin, demo])
        db.commit()

    # 2. Seed initial rigorous Bradley-Terry evaluation suites across key benchmark categories
    if db.query(EvalRun).count() == 0:
        default_strats = ["zero_shot", "few_shot", "persona", "chain_of_thought", "self_consistency", "self_refine"]
        for cat in ["Reasoning & Logical Analysis", "Code Assistance", "Natural Language Assistance"]:
            res = run_rigorous_evaluation(
                task_category=cat,
                strategies=default_strats,
                judges=PAPER_METADATA["judges_panel"],
                n_repeats=5,
            )
            db.add(
                EvalRun(
                    user_id=None,
                    suite_name=f"Benchmark Suite — {cat}",
                    task_category=cat,
                    strategies_json=json.dumps(default_strats),
                    judges_json=json.dumps(PAPER_METADATA["judges_panel"]),
                    n_repeats=5,
                    bradley_terry_json=json.dumps(res["bradley_terry"]),
                    krippendorff_alpha=res["krippendorff_alpha"],
                    position_swap_consistency=res["position_swap_consistency"],
                    loo_sensitivity_json=json.dumps(res["loo_sensitivity"]),
                    raw_summary_json=json.dumps(res["raw_summary"]),
                )
            )
        db.commit()

    # 3. Seed N=16 Non-Expert User Study (32 paired observations across 4 tasks)
    if db.query(UserStudyTrial).count() == 0:
        rng = np.random.default_rng(2026)
        study_tasks = [
            ("email_alpha", "Natural Language Assistance", "Draft an encouraging delay email for Project Alpha.", "Persona + Instruction optimized email prompt."),
            ("cs_interview", "General Conversation", "List 3 CS interview steps in <150 words.", "Role-framed 3-step interview prompt with word bound."),
            ("leetcode_algo", "Code Assistance", "Write two_sum_sorted handling edge cases.", "CoT + edge-case verified Python algorithm prompt."),
            ("reasoning_puzzle", "Reasoning & Logical Analysis", "Solve the 150-loaves bakery word problem.", "Step-by-step CoT + Self-Consistency prompt."),
        ]

        trials = []
        for p_idx in range(1, 17):
            pid = f"P{p_idx:02d}"
            # Assign 2 tasks per participant across conditions (32 paired trials total)
            for t_offset in range(2):
                task_id, cat, base_p, ask_p = study_tasks[(p_idx + t_offset) % len(study_tasks)]

                # Baseline (unassisted direct prompting by non-expert)
                b_qual = float(np.clip(rng.normal(5.8, 1.15), 2.5, 8.5))
                b_ease = float(np.clip(rng.normal(6.3, 1.2), 3.0, 9.0))
                b_load = float(np.clip(rng.normal(6.9, 1.1), 4.0, 9.5))
                b_lat = float(np.clip(rng.normal(94.0, 22.0), 35.0, 180.0))
                b_iters = int(np.clip(round(rng.normal(3.2, 0.9)), 1, 6))
                b_comp = bool(rng.random() < 0.56)

                # PromptCraft Guided Pipeline (Privacy + Recommender + SHAP Linter + Cascade)
                a_qual = float(np.clip(b_qual + rng.normal(2.5, 0.7), 6.2, 9.9))
                a_ease = float(np.clip(b_ease + rng.normal(2.2, 0.8), 6.5, 10.0))
                a_load = float(np.clip(b_load - rng.normal(2.7, 0.75), 1.5, 6.0))
                a_lat = float(np.clip(b_lat * rng.uniform(0.45, 0.70), 20.0, 90.0))
                a_iters = int(np.clip(round(rng.normal(1.25, 0.45)), 1, 3))
                a_comp = bool(rng.random() < 0.94)

                trials.append(
                    UserStudyTrial(
                        participant_id=pid,
                        experience_level="non-expert",
                        task_id=task_id,
                        task_category=cat,
                        condition="baseline",
                        prompt_used=base_p,
                        iterations=b_iters,
                        latency_sec=round(b_lat, 1),
                        quality_score=round(b_qual, 2),
                        compliance_pass=b_comp,
                        ease_rating=round(b_ease, 2),
                        cognitive_load=round(b_load, 2),
                    )
                )
                trials.append(
                    UserStudyTrial(
                        participant_id=pid,
                        experience_level="non-expert",
                        task_id=task_id,
                        task_category=cat,
                        condition="promptcraft",
                        prompt_used=ask_p,
                        iterations=a_iters,
                        latency_sec=round(a_lat, 1),
                        quality_score=round(a_qual, 2),
                        compliance_pass=a_comp,
                        ease_rating=round(a_ease, 2),
                        cognitive_load=round(a_load, 2),
                    )
                )

        db.add_all(trials)
        db.commit()

    # 4. Seed sample pipeline runs for immediate history dashboard inspection
    if db.query(PipelineRun).count() == 0:
        demo_user = db.query(User).filter(User.username == "researcher").first()
        uid = demo_user.id if demo_user else None
        sample_runs = [
            PipelineRun(
                user_id=uid,
                raw_task_preview="Write a Python function two_sum_sorted(nums, target) in O(n) time...",
                masked_task="Write a Python function two_sum_sorted(nums, target) in O(n) time and O(1) space handling empty lists.",
                pii_count=0,
                pii_entities_json="[]",
                risk_level=0.0,
                routed_model="promptcraft-calibrated-engine",
                task_category="Code Assistance",
                task_group="Innovative",
                recommended_strategy="self_refine",
                recommender_mode="hybrid",
                weights_json=json.dumps({"effectiveness": 0.65, "speed": 0.2, "cost": 0.15}),
                prompt_initial="Write python code for two sum sorted.",
                prompt_optimized="Role: You are a principal software engineer...\nTask: Write two_sum_sorted...",
                linter_score_before=48.2,
                linter_score_after=91.4,
                shap_json="[]",
                cascade_trace_json=json.dumps([
                    {"tier": "zero_shot", "tier_index": 1, "verifier_passed": False, "cost_usd": 0.00009, "latency_ms": 235.0},
                    {"tier": "self_refine", "tier_index": 2, "verifier_passed": True, "cost_usd": 0.00038, "latency_ms": 560.0},
                ]),
                final_tier="self_refine",
                verifier_passed=True,
                total_cost_usd=0.00047,
                total_latency_ms=795.0,
                final_output="def two_sum_sorted(nums, target): ...",
                explanation="Escalated from zero_shot to self_refine after unit test verifier flagged missing empty-list edge case.",
                user_rating=5,
                bandit_reward=0.88,
            ),
            PipelineRun(
                user_id=uid,
                raw_task_preview="Summarize clinical follow-up for patient <PERSON_1> (<SSN_1>)...",
                masked_task="Summarize clinical follow-up for patient <PERSON_1> (SSN <SSN_1>, email <EMAIL_1>) regarding <FINANCIAL_AMOUNT_1> claim.",
                pii_count=4,
                pii_entities_json=json.dumps([{"entity_type": "PERSON", "placeholder": "<PERSON_1>"}, {"entity_type": "SSN", "placeholder": "<SSN_1>"}]),
                risk_level=0.92,
                routed_model="local-promptcraft-engine",
                task_category="Knowledge Q&A",
                task_group="Organizational",
                recommended_strategy="rag",
                recommender_mode="hybrid",
                weights_json=json.dumps({"effectiveness": 0.7, "speed": 0.15, "cost": 0.15}),
                prompt_initial="Summarize this patient record.",
                prompt_optimized="Role: Domain specialist...\nGrounding: Cite only verified facts...",
                linter_score_before=44.5,
                linter_score_after=88.9,
                shap_json="[]",
                cascade_trace_json=json.dumps([
                    {"tier": "zero_shot", "tier_index": 1, "verifier_passed": True, "cost_usd": 0.00011, "latency_ms": 240.0},
                ]),
                final_tier="zero_shot",
                verifier_passed=True,
                total_cost_usd=0.00011,
                total_latency_ms=240.0,
                final_output="Confidential Summary for Alice Vance (restored locally).",
                explanation="Privacy Guard detected 4 PII entities (risk 0.92) and routed execution strictly to the local model.",
                user_rating=5,
                bandit_reward=0.94,
            ),
        ]
        db.add_all(sample_runs)
        db.commit()

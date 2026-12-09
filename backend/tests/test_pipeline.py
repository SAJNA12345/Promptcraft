"""End-to-end backend tests for PromptCraft."""

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402


def test_health_and_paper_reference():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["models_loaded"] is True

        tax = client.get("/api/paper/taxonomy")
        assert tax.status_code == 200
        assert len(tax.json()["decision_table_ii"]) == 6

        bench = client.get("/api/paper/benchmarks")
        assert bench.status_code == 200
        assert len(bench.json()["table_iii_leetcode"]) == 4


def test_privacy_guard_mask_route_and_restore():
    with TestClient(app) as client:
        task = "Summarize cardiac report for patient Alice Vance (SSN 123-45-6789, email alice@clinic.org) with key sk-proj-abcd1234567890efgh."
        r = client.post("/api/pipeline/run", json={"task": task})
        assert r.status_code == 200
        data = r.json()
        assert data["privacy"]["pii_count"] >= 3
        assert data["privacy"]["route_target"] == "local"
        assert "123-45-6789" not in data["privacy"]["masked_text"]
        assert "Alice Vance" in data["final_output"]


def test_escalation_cascade_code_and_reasoning():
    with TestClient(app) as client:
        # Code task triggers zero-shot failure (missing empty list guard) -> escalates to tier 2
        code_task = "Write a Python function two_sum_sorted(nums, target) handling empty and single-element lists."
        r_code = client.post("/api/pipeline/run", json={"task": code_task, "enable_cascade": True})
        assert r_code.status_code == 200
        d_code = r_code.json()
        assert len(d_code["cascade_trace"]) >= 2
        assert d_code["verifier_passed"] is True

        # Reasoning bakery task triggers zero-shot failure -> escalates to CoT and passes
        math_task = "A bakery has 150 loaves, sells 40% in the morning, bakes 60 more, and donates 1/3 at closing. How many loaves are left?"
        r_math = client.post("/api/pipeline/run", json={"task": math_task, "enable_cascade": True})
        assert r_math.status_code == 200
        d_math = r_math.json()
        assert d_math["verifier_passed"] is True
        assert "100" in d_math["final_output"]


def test_linter_shap_and_bandit_feedback():
    with TestClient(app) as client:
        lint = client.post(
            "/api/pipeline/lint",
            json={
                "task": "Draft an email about Project Alpha delay.",
                "prompt": "Write something good about project delay.",
                "strategy": "persona",
            },
        )
        assert lint.status_code == 200
        ld = lint.json()
        assert ld["predicted_quality_after_fix"] > ld["predicted_quality"]
        assert len(ld["shap_contributions"]) == 8

        run = client.post("/api/pipeline/run", json={"task": "What is the capital of Australia?"})
        assert run.status_code == 200
        run_id = run.json()["run_id"]

        fb = client.post("/api/pipeline/feedback", json={"run_id": run_id, "rating": 5, "algorithm": "linucb"})
        assert fb.status_code == 200
        assert fb.json()["pulls"] >= 1


def test_rigorous_judge_evaluation_and_user_study():
    with TestClient(app) as client:
        ev = client.post(
            "/api/eval/run",
            json={
                "suite_name": "Test Suite",
                "task_category": "Code Assistance",
                "strategies": ["zero_shot", "chain_of_thought", "self_refine"],
                "judges": ["ChatGPT-5", "Claude Sonnet 4", "Gemini 2.5 Flash", "DeepSeek-V3.1"],
                "n_repeats": 4,
            },
        )
        assert ev.status_code == 200
        ed = ev.json()
        assert -1.0 <= ed["krippendorff_alpha"] <= 1.0
        assert 0.0 <= ed["position_swap_consistency"] <= 1.0
        assert len(ed["bradley_terry"]) == 3
        assert len(ed["loo_sensitivity"]) == 4

        study = client.get("/api/study/summary")
        assert study.status_code == 200
        assert study.json()["n_participants"] >= 16
        assert study.json()["metrics"]["quality_score"]["delta"] > 1.5


def test_java_palindrome_language_respect_and_llm_settings():
    with TestClient(app) as client:
        # Verify LLM settings endpoint & December 2026 free-tier defaults
        s_get = client.get("/api/settings/llm")
        assert s_get.status_code == 200
        llm_data = s_get.json()
        assert llm_data["built_in_local_engine"] is True
        assert llm_data["gemini_model"] == "gemini-3.5-flash-lite"
        assert llm_data["groq_model"] == "openai/gpt-oss-120b"
        assert llm_data["openrouter_model"] == "openrouter/free"
        assert llm_data["ollama_model"] == "llama3.2"
        assert "openai_configured" not in llm_data

        s_post = client.post("/api/settings/llm", json={"preferred_provider": "groq", "groq_model": "qwen/qwen3.8-27b"})
        assert s_post.status_code == 200
        assert s_post.json()["groq_model"] == "qwen/qwen3.8-27b"
        client.post("/api/settings/llm", json={"preferred_provider": "auto"})

        # Verify Java task stays strictly Java in Upgraded Prompt, Verifier, and Output
        java_task = "Write a Java program to check whether a string and a number are palindromes, handling null and negative numbers."
        res = client.post(
            "/api/pipeline/run",
            json={"task": java_task, "draft_prompt": "check palindrome in java", "enable_cascade": True},
        )
        assert res.status_code == 200
        data = res.json()
        assert "```java```" in data["lint"]["optimized_prompt"]
        assert "```python```" not in data["lint"]["optimized_prompt"]
        assert data["verifier_passed"] is True
        assert "public class PalindromeChecker" in data["final_output"]
        assert "def " not in data["final_output"]
        assert len(data["cascade_trace"]) >= 2
        assert data["routed_model"] == "local-fallback-engine"

"""Cost-Aware Escalation Cascade:
Starts at Tier 1 (zero_shot) and escalates to Tier 2 (chain_of_thought / recommended)
and Tier 3 (self_consistency K=3 majority vote / self_refine) ONLY when the domain verifier fails.
"""

from typing import List, Tuple

from core.llm_client import generate_completion
from core.prompt_linter import PromptLinter
from core.verifiers import verify_code, verify_reasoning, verify_text_constraints
from schemas import CascadeStep, TaskFeatures


COST_PER_1K_TOKENS = {
    "zero_shot": 0.0006,
    "chain_of_thought": 0.0018,
    "self_consistency": 0.0036,
}


def _select_verifier(features: TaskFeatures, task: str, outputs: List[str]) -> Tuple[bool, str, List[str], str]:
    if features.needs_code >= 0.4 or features.task_category == "Code Assistance":
        ok, name, details = verify_code(task, outputs[0])
        return ok, name, details, outputs[0]
    if features.is_multistep_reasoning >= 0.45 or features.task_category == "Reasoning & Logical Analysis":
        return verify_reasoning(task, outputs)
    ok, name, details = verify_text_constraints(task, outputs[0])
    return ok, name, details, outputs[0]


def run_cascade(
    masked_task: str,
    features: TaskFeatures,
    recommended_strategy: str,
    optimized_prompt: str,
    route_target: str,
    linter: PromptLinter,
    enable_cascade: bool = True,
) -> Tuple[List[CascadeStep], str, bool, float, float, str, str]:
    """Execute cost-aware escalation cascade and return trace + final output."""
    tiers: List[Tuple[str, str]] = [
        ("zero_shot", f"Complete the following task concisely and accurately:\n\n{masked_task}"),
        (
            recommended_strategy if recommended_strategy not in {"zero_shot", "self_consistency"} else "chain_of_thought",
            optimized_prompt,
        ),
        (
            "self_consistency",
            linter.build_optimized_prompt(masked_task, masked_task, "self_consistency"),
        ),
    ]

    if not enable_cascade:
        tiers = [tiers[1]]

    trace: List[CascadeStep] = []
    total_cost = 0.0
    total_latency = 0.0
    final_output = ""
    final_tier = tiers[0][0]
    final_passed = False
    model_used = "local-promptcraft-engine"

    for idx, (tier_name, tier_prompt) in enumerate(tiers, start=1):
        # Tier 3 (self_consistency) runs K=3 independent paths when reasoning or multi-sample verification is active
        k_samples = 3 if (tier_name == "self_consistency" and (features.is_multistep_reasoning >= 0.4 or features.task_category == "Reasoning & Logical Analysis")) else 1
        outputs: List[str] = []
        tier_latency = 0.0
        tier_tokens = 0

        for s_idx in range(k_samples):
            temp = 0.15 if k_samples == 1 else 0.45
            out, m_used, lat_ms, toks = generate_completion(
                task=masked_task,
                prompt=tier_prompt,
                tier=tier_name if idx < 3 else "self_consistency",
                route_target=route_target,
                sample_idx=s_idx,
                temperature=temp,
            )
            model_used = m_used
            outputs.append(out)
            tier_latency += lat_ms
            tier_tokens += toks

        tier_cost = round((tier_tokens / 1000.0) * COST_PER_1K_TOKENS.get(tier_name, 0.0018), 6)
        ok, v_name, v_details, selected_out = _select_verifier(features, masked_task, outputs)

        total_cost += tier_cost
        total_latency += tier_latency
        final_output = selected_out
        final_tier = tier_name
        final_passed = ok

        trace.append(
            CascadeStep(
                tier=tier_name,
                tier_index=idx,
                prompt_used=tier_prompt,
                output_preview=selected_out[:260] + ("..." if len(selected_out) > 260 else ""),
                verifier_name=v_name,
                verifier_passed=ok,
                verifier_details=v_details,
                latency_ms=round(tier_latency, 1),
                tokens_used=tier_tokens,
                cost_usd=tier_cost,
            )
        )

        if ok:
            break

    return (
        trace,
        final_tier,
        final_passed,
        round(total_cost, 6),
        round(total_latency, 1),
        final_output,
        model_used,
    )

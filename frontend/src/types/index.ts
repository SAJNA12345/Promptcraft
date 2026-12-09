export interface User {
  id: number;
  username: string;
  email: string;
  role: "admin" | "user";
  created_at: string;
}

export interface PreferenceWeights {
  effectiveness: number;
  speed: number;
  cost: number;
}

export interface PIIEntity {
  entity_type: string;
  original_masked_preview: string;
  placeholder: string;
  start: number;
  end: number;
  detector: string;
}

export interface PrivacyCheckResponse {
  masked_text: string;
  entities: PIIEntity[];
  pii_count: number;
  risk_level: number;
  risk_label: string;
  route_target: "local" | "cloud";
  routing_reason: string;
  sensitive_domains: string[];
}

export interface TaskFeatures {
  task_category: string;
  task_group: string;
  needs_facts: number;
  needs_code: number;
  risk_level: number;
  length_norm: number;
  word_count: number;
  is_creative: number;
  is_multistep_reasoning: number;
  embedding_backend: string;
  embedding_dim: number;
}

export interface StrategyScore {
  strategy: string;
  label: string;
  family: string;
  supervised_prob: number;
  bandit_score: number;
  utility_score: number;
  expected_quality: number;
  expected_cost: number;
  expected_latency_s: number;
  paper_aligned: boolean;
}

export interface RecommendResponse {
  features: TaskFeatures;
  recommended_strategy: string;
  lambda_cost: number;
  candidates: StrategyScore[];
  rationale: string;
}

export interface ShapContribution {
  feature: string;
  label: string;
  value: number;
  shap_value: number;
  direction: "positive" | "negative";
  suggestion?: string | null;
  estimated_gain: number;
}

export interface LintResponse {
  predicted_quality: number;
  base_value: number;
  grade: string;
  shap_contributions: ShapContribution[];
  suggested_fixes: string[];
  optimized_prompt: string;
  predicted_quality_after_fix: number;
}

export interface CascadeStep {
  tier: string;
  tier_index: number;
  prompt_used: string;
  output_preview: string;
  verifier_name: string;
  verifier_passed: boolean;
  verifier_details: string[];
  latency_ms: number;
  tokens_used: number;
  cost_usd: number;
}

export interface PipelineRunResponse {
  run_id: number;
  privacy: PrivacyCheckResponse;
  recommendation: RecommendResponse;
  lint: LintResponse;
  cascade_trace: CascadeStep[];
  final_tier: string;
  verifier_passed: boolean;
  routed_model: string;
  total_cost_usd: number;
  total_latency_ms: number;
  final_output: string;
  explanation: string;
}

export interface CaseStudyPreset {
  id: string;
  title: string;
  category: string;
  task: string;
  draft_prompt: string;
  highlight: string;
}

export interface BradleyTerryEntry {
  strategy: string;
  strength_beta: number;
  win_probability: number;
  mean_score: number;
  ci_lower: number;
  ci_upper: number;
  rank: number;
}

export interface LooSensitivityEntry {
  dropped_judge: string;
  top_strategy: string;
  kendall_tau_vs_full: number;
  max_rank_shift: number;
}

export interface EvalRunResponse {
  eval_id: number;
  suite_name: string;
  task_category: string;
  n_repeats: number;
  bradley_terry: BradleyTerryEntry[];
  krippendorff_alpha: number;
  position_swap_consistency: number;
  loo_sensitivity: LooSensitivityEntry[];
  pairwise_win_matrix: Record<string, Record<string, number>>;
}

export interface HistoryRunItem {
  id: number;
  raw_task_preview: string;
  pii_count: number;
  risk_level: number;
  routed_model: string;
  task_category: string;
  task_group: string;
  recommended_strategy: string;
  recommender_mode: string;
  linter_score_before: number;
  linter_score_after: number;
  final_tier: string;
  verifier_passed: boolean;
  total_cost_usd: number;
  total_latency_ms: number;
  user_rating?: number | null;
  bandit_reward?: number | null;
  explanation: string;
  final_output: string;
  prompt_optimized: string;
  cascade_trace: CascadeStep[];
  created_at: string;
}

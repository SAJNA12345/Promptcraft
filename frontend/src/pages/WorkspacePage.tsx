import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Layers,
  Loader2,
  Lock,
  Play,
  Settings2,
  Shield,
  Sliders,
  Sparkles,
  Star,
  Wand2,
  X,
  XCircle,
} from "lucide-react";
import { api } from "../api/client";
import { ShapWaterfall } from "../components/ShapWaterfall";
import type {
  CaseStudyPreset,
  PipelineRunResponse,
  PreferenceWeights,
  PrivacyCheckResponse,
} from "../types";

interface WorkspacePageProps {
  initialPreset: CaseStudyPreset | null;
}

const FREE_MODELS = {
  gemini: ["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
  groq: ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
  openrouter: [
    "openrouter/free",
    "google/gemma-4-31b:free",
    "nvidia/nemotron-3.5-super-vl:free",
  ],
  ollama: ["llama3.2"],
} as const;

export const WorkspacePage: React.FC<WorkspacePageProps> = ({ initialPreset }) => {
  const [task, setTask] = useState(
    initialPreset?.task ||
      "Write a Python function `two_sum_sorted(nums, target)` that finds 1-based indices of two numbers adding up to target in O(n) time and O(1) space, handling empty or single-element lists safely."
  );
  const [draftPrompt, setDraftPrompt] = useState(
    initialPreset?.draft_prompt || "Write python code for two sum sorted."
  );
  const [weights, setWeights] = useState<PreferenceWeights>({
    effectiveness: 0.55,
    speed: 0.25,
    cost: 0.2,
  });
  const [recommenderMode, setRecommenderMode] = useState<"hybrid" | "supervised" | "linucb" | "thompson">("hybrid");
  const [autoApplyFixes, setAutoApplyFixes] = useState(true);
  const [strictPrivacy, setStrictPrivacy] = useState(false);
  const [enableCascade, setEnableCascade] = useState(true);

  const [presets, setPresets] = useState<CaseStudyPreset[]>([]);
  const [privacyPreview, setPrivacyPreview] = useState<PrivacyCheckResponse | null>(null);
  const [result, setResult] = useState<PipelineRunResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [feedbackSent, setFeedbackSent] = useState<string | null>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  // Runtime LLM provider configuration modal (Free-tier providers only)
  const [llmOpen, setLlmOpen] = useState(false);
  const [llmStatus, setLlmStatus] = useState<Record<string, any> | null>(null);
  const [llmProvider, setLlmProvider] = useState("auto");
  const [geminiKey, setGeminiKey] = useState("");
  const [geminiModel, setGeminiModel] = useState("gemini-3.5-flash-lite");
  const [groqKey, setGroqKey] = useState("");
  const [groqModel, setGroqModel] = useState("openai/gpt-oss-120b");
  const [openrouterKey, setOpenrouterKey] = useState("");
  const [openrouterModel, setOpenrouterModel] = useState("openrouter/free");
  const [ollamaUrl, setOllamaUrl] = useState("http://localhost:11434");
  const [ollamaModel, setOllamaModel] = useState("llama3.2");
  const [savingLlm, setSavingLlm] = useState(false);

  useEffect(() => {
    api.getTaxonomy().then((d) => setPresets(d.case_studies || [])).catch(() => {});
    api.getLLMSettings().then((s) => {
      setLlmStatus(s);
      if (s.preferred_provider) setLlmProvider(s.preferred_provider);
      if (s.gemini_model) setGeminiModel(s.gemini_model);
      if (s.groq_model) setGroqModel(s.groq_model);
      if (s.openrouter_model) setOpenrouterModel(s.openrouter_model);
      if (s.ollama_url) setOllamaUrl(s.ollama_url);
      if (s.ollama_model) setOllamaModel(s.ollama_model);
    }).catch(() => {});
  }, []);

  useEffect(() => {
    if (initialPreset) {
      setTask(initialPreset.task);
      setDraftPrompt(initialPreset.draft_prompt);
      setResult(null);
      setFeedbackSent(null);
    }
  }, [initialPreset]);

  // Live debounced privacy check preview as user types
  useEffect(() => {
    if (!task.trim()) return;
    const timer = setTimeout(() => {
      api
        .privacyCheck(task, strictPrivacy)
        .then(setPrivacyPreview)
        .catch(() => {});
    }, 300);
    return () => clearTimeout(timer);
  }, [task, strictPrivacy]);

  const handleRun = async () => {
    if (!task.trim()) return;
    setLoading(true);
    setError(null);
    setFeedbackSent(null);
    try {
      const res = await api.runPipeline({
        task,
        draft_prompt: draftPrompt,
        weights,
        recommender_mode: recommenderMode,
        auto_apply_linter_fixes: autoApplyFixes,
        strict_privacy: strictPrivacy,
        enable_cascade: enableCascade,
      });
      setResult(res);
    } catch (e: any) {
      setError(e.message || "Pipeline execution failed");
    } finally {
      setLoading(false);
    }
  };

  const handleRate = async (rating: number) => {
    if (!result) return;
    const algo = recommenderMode === "thompson" ? "thompson" : "linucb";
    try {
      const fb = await api.submitFeedback(result.run_id, rating, algo);
      setFeedbackSent(
        `Updated ${fb.algorithm.toUpperCase()} arm '${fb.strategy}' → reward=${fb.reward} (pulls=${fb.pulls}, avg=${fb.avg_reward})`
      );
    } catch (e: any) {
      setError(e.message);
    }
  };

  const handleSaveLlm = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingLlm(true);
    try {
      const updated = await api.saveLLMSettings({
        preferred_provider: llmProvider,
        gemini_api_key: geminiKey || undefined,
        gemini_model: geminiModel,
        groq_api_key: groqKey || undefined,
        groq_model: groqModel,
        openrouter_api_key: openrouterKey || undefined,
        openrouter_model: openrouterModel,
        ollama_base_url: ollamaUrl,
        ollama_model: ollamaModel,
      });
      setLlmStatus(updated);
      setLlmOpen(false);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setSavingLlm(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header + Quick Presets + LLM Provider Config */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900 dark:text-white">Adaptive Prompting Pipeline Studio</h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Task → Privacy Guard → Learned Recommender → SHAP Linter → Verifier Cascade → Restored Output
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setLlmOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:border-indigo-500"
          >
            <Settings2 className="h-3.5 w-3.5 text-indigo-500" />
            LLM:{" "}
            <span className="font-mono text-indigo-600 dark:text-indigo-400">
              {llmStatus?.active_cloud_provider && llmStatus.active_cloud_provider !== "none"
                ? llmStatus.active_cloud_provider
                : "Local Fallback"}
            </span>
          </button>

          <select
            value=""
            onChange={(e) => {
              const p = presets.find((x) => x.id === e.target.value);
              if (p) {
                setTask(p.task);
                setDraftPrompt(p.draft_prompt);
                setResult(null);
              }
            }}
            className="rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2 text-xs font-medium text-slate-800 dark:text-slate-200"
          >
            <option value="">Load a Case Study / Privacy Demo...</option>
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.title}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Left Control Column */}
        <div className="xl:col-span-5 space-y-4">
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-4">
            <div>
              <label className="block text-xs font-bold uppercase tracking-wider text-slate-500 mb-1.5">
                1. User Task Specification
              </label>
              <textarea
                rows={4}
                value={task}
                onChange={(e) => setTask(e.target.value)}
                placeholder="Describe your task (try pasting PII like an email, SSN, or API key to test Privacy Guard)..."
                className="w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 p-3 text-sm text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-bold uppercase tracking-wider text-slate-500 mb-1.5">
                2. Initial Draft Prompt (Scored by SHAP Linter)
              </label>
              <textarea
                rows={2}
                value={draftPrompt}
                onChange={(e) => setDraftPrompt(e.target.value)}
                placeholder="Optional rough prompt to lint & upgrade..."
                className="w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 p-3 text-sm text-slate-900 dark:text-slate-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            {/* Live Privacy Guard Preview */}
            {privacyPreview && (
              <div
                className={`rounded-xl border p-3 text-xs ${
                  privacyPreview.route_target === "local"
                    ? "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-200"
                    : "border-emerald-500/30 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200"
                }`}
              >
                <div className="flex items-center justify-between font-semibold mb-1">
                  <span className="flex items-center gap-1.5">
                    <Shield className="h-4 w-4" />
                    Live Privacy Guard: {privacyPreview.risk_label.toUpperCase()} ({privacyPreview.risk_level})
                  </span>
                  <span className="rounded px-2 py-0.5 text-[10px] uppercase bg-black/10 dark:bg-white/10">
                    Route: {privacyPreview.route_target}
                  </span>
                </div>
                <p className="text-[11px] opacity-90">
                  {privacyPreview.pii_count} PII entities detected
                  {privacyPreview.sensitive_domains.length > 0 &&
                    ` · Sensitive domains: ${privacyPreview.sensitive_domains.join(", ")}`}
                </p>
              </div>
            )}

            {/* User-Adjustable Weights */}
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3.5 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-slate-800 dark:text-slate-200 flex items-center gap-1.5">
                  <Sliders className="h-3.5 w-3.5 text-indigo-500" />
                  Objective Trade-Off Weights
                </span>
                <span className="text-[11px] text-slate-500">Auto-normalized</span>
              </div>

              {[
                { key: "effectiveness" as const, label: "Effectiveness (Accuracy / Factuality)", color: "accent-indigo-600" },
                { key: "speed" as const, label: "Speed (Low Latency)", color: "accent-sky-500" },
                { key: "cost" as const, label: "Cost Efficiency (Low λ Penalty)", color: "accent-emerald-500" },
              ].map((slider) => (
                <div key={slider.key}>
                  <div className="flex justify-between text-[11px] mb-0.5">
                    <span className="text-slate-600 dark:text-slate-300">{slider.label}</span>
                    <span className="font-mono font-semibold text-slate-900 dark:text-white">
                      {weights[slider.key].toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={weights[slider.key]}
                    onChange={(e) => setWeights({ ...weights, [slider.key]: parseFloat(e.target.value) })}
                    className={`w-full h-1.5 rounded-lg cursor-pointer ${slider.color}`}
                  />
                </div>
              ))}
            </div>

            {/* Mode & Toggles */}
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <label className="block text-[11px] font-semibold text-slate-500 mb-1">Recommender Engine</label>
                <select
                  value={recommenderMode}
                  onChange={(e) => setRecommenderMode(e.target.value as any)}
                  className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-2 text-xs"
                >
                  <option value="hybrid">Hybrid (GBDT + LinUCB)</option>
                  <option value="linucb">Online Bandit: LinUCB</option>
                  <option value="thompson">Online Bandit: Thompson</option>
                  <option value="supervised">Supervised: LogReg + XGB</option>
                </select>
              </div>
              <div className="flex flex-col justify-end gap-1.5">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoApplyFixes}
                    onChange={(e) => setAutoApplyFixes(e.target.checked)}
                    className="rounded accent-indigo-600"
                  />
                  <span>Auto-apply Linter Fixes</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={enableCascade}
                    onChange={(e) => setEnableCascade(e.target.checked)}
                    className="rounded accent-indigo-600"
                  />
                  <span>Cost-Aware Cascade</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={strictPrivacy}
                    onChange={(e) => setStrictPrivacy(e.target.checked)}
                    className="rounded accent-amber-500"
                  />
                  <span>Strict Privacy Mode</span>
                </label>
              </div>
            </div>

            {error && (
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-500">
                {error}
              </div>
            )}

            <button
              onClick={handleRun}
              disabled={loading || !task.trim()}
              className="w-full flex items-center justify-center gap-2 rounded-xl bg-indigo-600 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 hover:bg-indigo-500 disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              {loading ? "Executing Pipeline..." : "Run Adaptive Prompt Pipeline"}
            </button>
          </div>
        </div>

        {/* Right Pipeline Trace & Output Column */}
        <div className="xl:col-span-7 space-y-4">
          {!result ? (
            <div className="rounded-2xl border border-dashed border-slate-300 dark:border-slate-700 bg-white/50 dark:bg-slate-900/40 p-12 text-center">
              <Sparkles className="h-10 w-10 text-indigo-500 mx-auto mb-3 opacity-80" />
              <h3 className="text-base font-semibold text-slate-900 dark:text-white">
                Ready to Execute Pipeline
              </h3>
              <p className="mt-1 text-xs text-slate-500 max-w-md mx-auto">
                Adjust your Effectiveness / Speed / Cost sliders on the left and click{" "}
                <strong>Run Adaptive Prompt Pipeline</strong> to inspect PII masking, bandit strategy scores, SHAP
                quality explanations, and verifier-driven escalation.
              </p>
            </div>
          ) : (
            <>
              {/* Summary Strip */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3">
                  <div className="text-[11px] text-slate-500">Strategy Selected</div>
                  <div className="text-sm font-bold text-indigo-600 dark:text-indigo-400 mt-0.5">
                    {result.recommendation.recommended_strategy}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3">
                  <div className="text-[11px] text-slate-500">Linter Quality Lift</div>
                  <div className="text-sm font-bold text-emerald-600 dark:text-emerald-400 mt-0.5">
                    {result.lint.predicted_quality} → {result.lint.predicted_quality_after_fix}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3">
                  <div className="text-[11px] text-slate-500">Final Cascade Tier</div>
                  <div className="text-sm font-bold text-slate-900 dark:text-white mt-0.5">
                    {result.final_tier} ({result.cascade_trace.length} step{result.cascade_trace.length > 1 ? "s" : ""})
                  </div>
                </div>
                <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-3">
                  <div className="text-[11px] text-slate-500">Cost & Latency</div>
                  <div className="text-sm font-bold text-slate-900 dark:text-white mt-0.5">
                    ${result.total_cost_usd.toFixed(5)} · {result.total_latency_ms}ms
                  </div>
                </div>
              </div>

              {/* 1. Upgraded Prompt (Ready to Copy) */}
              <div className="rounded-2xl border border-indigo-500/30 bg-white dark:bg-slate-900 p-5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                    <Wand2 className="h-4 w-4 text-indigo-500" />
                    Upgraded Prompt (Score: {result.lint.predicted_quality} → {result.lint.predicted_quality_after_fix} / 100)
                  </h3>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard.writeText(result.lint.optimized_prompt);
                      setCopiedPrompt(true);
                      setTimeout(() => setCopiedPrompt(false), 1800);
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 dark:border-slate-700 px-2.5 py-1 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
                  >
                    {copiedPrompt ? <Check className="h-3.5 w-3.5 text-emerald-500" /> : <Copy className="h-3.5 w-3.5" />}
                    {copiedPrompt ? "Copied" : "Copy Prompt"}
                  </button>
                </div>
                <pre className="whitespace-pre-wrap rounded-xl bg-slate-100 dark:bg-slate-950 text-slate-800 dark:text-slate-200 p-3.5 text-xs leading-relaxed border border-slate-200 dark:border-slate-800">
                  {result.lint.optimized_prompt}
                </pre>
              </div>

              {/* 2. Final Output & Explanation + Bandit Feedback */}
              <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                    {result.verifier_passed ? (
                      <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                    ) : (
                      <AlertTriangle className="h-4 w-4 text-amber-500" />
                    )}
                    Verified Output (PII Restored)
                  </h3>
                  <div className="flex items-center gap-2">
                    <span className="rounded-full bg-indigo-500/15 text-indigo-600 dark:text-indigo-300 px-2.5 py-0.5 text-[11px] font-mono">
                      {result.routed_model}
                    </span>
                    <span className="rounded-full bg-slate-100 dark:bg-slate-800 px-2.5 py-0.5 text-[11px] font-mono">
                      Run #{result.run_id}
                    </span>
                  </div>
                </div>

                <pre className="whitespace-pre-wrap rounded-xl bg-slate-950 text-slate-100 p-4 text-xs leading-relaxed overflow-x-auto border border-slate-800">
                  {result.final_output}
                </pre>

                <p className="text-xs text-slate-600 dark:text-slate-300 bg-indigo-500/5 border border-indigo-500/20 rounded-xl p-3">
                  <strong>Pipeline Explanation:</strong> {result.explanation}
                </p>

                {/* Live Online Bandit Feedback */}
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pt-2 border-t border-slate-200 dark:border-slate-800">
                  <div className="text-xs text-slate-600 dark:text-slate-300">
                    Rate output to update online contextual bandit (reward = quality − λ·cost):
                  </div>
                  <div className="flex items-center gap-1">
                    {[1, 2, 3, 4, 5].map((r) => (
                      <button
                        key={r}
                        onClick={() => handleRate(r)}
                        className="rounded-lg border border-slate-300 dark:border-slate-700 px-2.5 py-1 text-xs font-semibold hover:bg-amber-500/20 hover:border-amber-500 flex items-center gap-1"
                      >
                        <Star className="h-3 w-3 text-amber-500" />
                        {r}
                      </button>
                    ))}
                  </div>
                </div>
                {feedbackSent && (
                  <p className="text-xs font-medium text-emerald-600 dark:text-emerald-400">{feedbackSent}</p>
                )}
              </div>

              {/* 2. Privacy Guard & Task Encoder + Strategy Ranking */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-2.5">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                    <Lock className="h-3.5 w-3.5 text-emerald-500" />
                    Privacy Guard & Task Encoder
                  </h4>
                  <p className="text-xs text-slate-600 dark:text-slate-300">{result.privacy.routing_reason}</p>
                  <div className="rounded-lg bg-slate-100 dark:bg-slate-950 p-2.5 text-[11px] font-mono text-slate-700 dark:text-slate-300">
                    Masked Input: {result.privacy.masked_text}
                  </div>
                  <div className="flex flex-wrap gap-1.5 text-[11px]">
                    <span className="rounded bg-indigo-500/15 px-2 py-0.5 text-indigo-600 dark:text-indigo-300 font-semibold">
                      {result.recommendation.features.task_category}
                    </span>
                    <span className="rounded bg-slate-100 dark:bg-slate-800 px-2 py-0.5">
                      Code: {result.recommendation.features.needs_code}
                    </span>
                    <span className="rounded bg-slate-100 dark:bg-slate-800 px-2 py-0.5">
                      Facts: {result.recommendation.features.needs_facts}
                    </span>
                    <span className="rounded bg-slate-100 dark:bg-slate-800 px-2 py-0.5">
                      Reasoning: {result.recommendation.features.is_multistep_reasoning}
                    </span>
                  </div>
                </div>

                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-2">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                    <Cpu className="h-3.5 w-3.5 text-indigo-500" />
                    Top Recommended Strategies (λ={result.recommendation.lambda_cost})
                  </h4>
                  <div className="space-y-1.5">
                    {result.recommendation.candidates.slice(0, 4).map((c, idx) => (
                      <div
                        key={c.strategy}
                        className={`flex items-center justify-between rounded-lg px-2.5 py-1.5 text-xs ${
                          idx === 0
                            ? "bg-indigo-600/15 border border-indigo-500/30 font-semibold"
                            : "bg-slate-50 dark:bg-slate-950"
                        }`}
                      >
                        <span>
                          {idx + 1}. {c.label}{" "}
                          <span className="text-[10px] text-slate-400">({c.family})</span>
                        </span>
                        <span className="font-mono text-[11px]">
                          util={c.utility_score.toFixed(3)} · p={c.supervised_prob.toFixed(2)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* 3. Prompt Linter (TreeSHAP) & Escalation Cascade */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-3">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                    <Wand2 className="h-3.5 w-3.5 text-amber-500" />
                    Prompt Quality Linter (TreeSHAP) — Grade {result.lint.grade}
                  </h4>
                  <ShapWaterfall
                    contributions={result.lint.shap_contributions.slice(0, 6)}
                    baseValue={result.lint.base_value}
                    predictedQuality={result.lint.predicted_quality}
                  />
                </div>

                <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 space-y-3">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                    <Layers className="h-3.5 w-3.5 text-violet-500" />
                    Cost-Aware Escalation Cascade Trace
                  </h4>
                  <div className="space-y-2.5">
                    {result.cascade_trace.map((step) => (
                      <div
                        key={step.tier_index}
                        className={`rounded-xl border p-3 text-xs ${
                          step.verifier_passed
                            ? "border-emerald-500/30 bg-emerald-500/5"
                            : "border-rose-500/30 bg-rose-500/5"
                        }`}
                      >
                        <div className="flex items-center justify-between font-semibold mb-1">
                          <span className="flex items-center gap-1.5">
                            {step.verifier_passed ? (
                              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
                            ) : (
                              <XCircle className="h-3.5 w-3.5 text-rose-500" />
                            )}
                            Tier {step.tier_index}: {step.tier}
                          </span>
                          <span className="font-mono text-[11px] text-slate-500">
                            {step.tokens_used} tok · ${step.cost_usd.toFixed(5)} · {step.latency_ms}ms
                          </span>
                        </div>
                        <div className="text-[11px] font-medium text-slate-700 dark:text-slate-300">
                          {step.verifier_name}
                        </div>
                        <ul className="mt-1 list-disc list-inside text-[11px] text-slate-600 dark:text-slate-400">
                          {step.verifier_details.map((d, i) => (
                            <li key={i}>{d}</li>
                          ))}
                        </ul>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      </div>

      {/* LLM Provider Settings Modal */}
      {llmOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 backdrop-blur-sm p-4">
          <div className="w-full max-w-lg rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-2xl space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-slate-900 dark:text-white flex items-center gap-2">
                <Settings2 className="h-4 w-4 text-indigo-500" />
                Live LLM Provider Settings (Session RAM Only)
              </h3>
              <button onClick={() => setLlmOpen(false)} className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800">
                <X className="h-5 w-5" />
              </button>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Connect a free-tier LLM provider (Google Gemini, Groq Cloud, OpenRouter, or local Ollama). High-risk PII
              tasks stay strictly local via Privacy Guard.
            </p>
            <form onSubmit={handleSaveLlm} className="space-y-3 text-xs">
              <div>
                <label className="block font-semibold text-slate-600 dark:text-slate-300 mb-1">LLM Provider</label>
                <select
                  value={llmProvider}
                  onChange={(e) => setLlmProvider(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2"
                >
                  <option value="auto">Auto (Configured Free-Tier API → Ollama → Local Fallback)</option>
                  <option value="gemini">Google Gemini (Free Tier)</option>
                  <option value="groq">Groq Cloud (Free Tier)</option>
                  <option value="openrouter">OpenRouter (Free Models)</option>
                  <option value="ollama">Ollama (Local)</option>
                  <option value="local_fallback">Built-in Local Fallback Only</option>
                </select>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-slate-500 mb-1">Google Gemini API Key</label>
                  <input
                    type="password"
                    value={geminiKey}
                    onChange={(e) => setGeminiKey(e.target.value)}
                    placeholder={llmStatus?.gemini_configured ? "Configured (leave blank to keep)" : "AIza..."}
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                  />
                </div>
                <div>
                  <label className="block text-slate-500 mb-1">Google Gemini Model</label>
                  <select
                    value={geminiModel}
                    onChange={(e) => setGeminiModel(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                  >
                    {FREE_MODELS.gemini.map((m) => (
                      <option key={m} value={m}>
                        {m}{m === "gemini-3.5-flash-lite" ? " (default)" : ""}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-slate-500 mb-1">Groq Cloud API Key</label>
                  <input
                    type="password"
                    value={groqKey}
                    onChange={(e) => setGroqKey(e.target.value)}
                    placeholder={llmStatus?.groq_configured ? "Configured (leave blank to keep)" : "gsk_..."}
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                  />
                </div>
                <div>
                  <label className="block text-slate-500 mb-1">Groq Cloud Model</label>
                  <select
                    value={groqModel}
                    onChange={(e) => setGroqModel(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                  >
                    {FREE_MODELS.groq.map((m) => (
                      <option key={m} value={m}>
                        {m}{m === "openai/gpt-oss-120b" ? " (default)" : ""}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-slate-500 mb-1">OpenRouter API Key</label>
                  <input
                    type="password"
                    value={openrouterKey}
                    onChange={(e) => setOpenrouterKey(e.target.value)}
                    placeholder={llmStatus?.openrouter_configured ? "Configured (leave blank to keep)" : "sk-or-..."}
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                  />
                </div>
                <div>
                  <label className="block text-slate-500 mb-1">OpenRouter Model</label>
                  <select
                    value={openrouterModel}
                    onChange={(e) => setOpenrouterModel(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                  >
                    {FREE_MODELS.openrouter.map((m) => (
                      <option key={m} value={m}>
                        {m}{m === "openrouter/free" ? " (default)" : ""}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-slate-500 mb-1">Ollama (Local) Base URL</label>
                  <input
                    value={ollamaUrl}
                    onChange={(e) => setOllamaUrl(e.target.value)}
                    placeholder="http://localhost:11434"
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                  />
                </div>
                <div>
                  <label className="block text-slate-500 mb-1">Ollama (Local) Model</label>
                  <select
                    value={ollamaModel}
                    onChange={(e) => setOllamaModel(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                  >
                    {FREE_MODELS.ollama.map((m) => (
                      <option key={m} value={m}>
                        {m} (default)
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setLlmOpen(false)}
                  className="rounded-lg border border-slate-300 dark:border-slate-700 px-3 py-1.5 font-medium"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={savingLlm}
                  className="rounded-lg bg-indigo-600 px-4 py-1.5 font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  {savingLlm ? "Saving..." : "Apply Provider"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};

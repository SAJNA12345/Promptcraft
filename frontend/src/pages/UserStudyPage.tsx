import React, { useEffect, useState } from "react";
import { CheckCircle2, ClipboardCheck, Loader2, PlusCircle, Users } from "lucide-react";
import { api } from "../api/client";

export const UserStudyPage: React.FC = () => {
  const [summary, setSummary] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const [participantId, setParticipantId] = useState("P17");
  const [taskId, setTaskId] = useState("email_alpha");
  const [taskCategory, setTaskCategory] = useState("Natural Language Assistance");
  const [condition, setCondition] = useState<"baseline" | "promptcraft">("promptcraft");
  const [promptUsed, setPromptUsed] = useState("Role: Friendly team leader. Draft a reassuring Project Alpha delay email...");
  const [qualityScore, setQualityScore] = useState(8.7);
  const [easeRating, setEaseRating] = useState(8.8);
  const [cognitiveLoad, setCognitiveLoad] = useState(3.8);
  const [latencySec, setLatencySec] = useState(42);
  const [iterations, setIterations] = useState(1);
  const [compliancePass, setCompliancePass] = useState(true);

  const loadSummary = () => {
    setLoading(true);
    api
      .getStudySummary()
      .then(setSummary)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadSummary();
  }, []);

  const submitTrial = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    setSuccessMsg(null);
    try {
      await api.submitStudyTrial({
        participant_id: participantId,
        experience_level: "non-expert",
        task_id: taskId,
        task_category: taskCategory,
        condition,
        prompt_used: promptUsed,
        iterations,
        latency_sec: latencySec,
        quality_score: qualityScore,
        compliance_pass: compliancePass,
        ease_rating: easeRating,
        cognitive_load: cognitiveLoad,
      });
      setSuccessMsg(`Recorded ${condition.toUpperCase()} trial for participant ${participantId}.`);
      loadSummary();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  if (loading && !summary) {
    return (
      <div className="flex items-center justify-center p-12 text-slate-500 gap-2 text-sm">
        <Loader2 className="h-4 w-4 animate-spin" /> Loading user study validation...
      </div>
    );
  }

  const m = summary?.metrics;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-bold text-slate-900 dark:text-white">
          Non-Expert User Study Validation Lab
        </h2>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Paired within-subject evaluation comparing unassisted Baseline prompting vs. PromptCraft Guided Pipeline across non-expert users
        </p>
      </div>

      {error && <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-3 text-xs text-rose-500">{error}</div>}

      {summary && (
        <>
          {/* Headline Paired Statistical Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
              <div className="text-xs text-slate-500">Output Quality (0–10)</div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-bold text-emerald-600 dark:text-emerald-400">
                  +{m.quality_score.delta.toFixed(2)}
                </span>
                <span className="text-xs text-slate-400">
                  ({m.quality_score.baseline_mean.toFixed(2)} → {m.quality_score.promptcraft_mean.toFixed(2)})
                </span>
              </div>
              <div className="mt-1.5 text-[11px] font-mono text-slate-500">
                Cohen's d={m.quality_score.cohens_d.toFixed(2)} · p={m.quality_score.p_value_wilcoxon.toExponential(1)}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
              <div className="text-xs text-slate-500">Constraint Compliance</div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-bold text-indigo-600 dark:text-indigo-400">
                  {(summary.compliance_rate.promptcraft * 100).toFixed(0)}%
                </span>
                <span className="text-xs text-slate-400">
                  vs {(summary.compliance_rate.baseline * 100).toFixed(0)}% baseline
                </span>
              </div>
              <div className="mt-1.5 text-[11px] text-slate-500">
                N={summary.n_participants} non-experts · {summary.n_paired_observations} paired tasks
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
              <div className="text-xs text-slate-500">Cognitive Load (NASA-TLX ↓)</div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-bold text-sky-600 dark:text-sky-400">
                  {m.cognitive_load.delta.toFixed(2)}
                </span>
                <span className="text-xs text-slate-400">
                  ({m.cognitive_load.baseline_mean.toFixed(2)} → {m.cognitive_load.promptcraft_mean.toFixed(2)})
                </span>
              </div>
              <div className="mt-1.5 text-[11px] font-mono text-slate-500">
                d={m.cognitive_load.cohens_d.toFixed(2)} · p={m.cognitive_load.p_value_ttest.toExponential(1)}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
              <div className="text-xs text-slate-500">Task Completion Time (sec ↓)</div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-bold text-amber-600 dark:text-amber-400">
                  {m.latency_sec.promptcraft_mean.toFixed(1)}s
                </span>
                <span className="text-xs text-slate-400">
                  vs {m.latency_sec.baseline_mean.toFixed(1)}s baseline
                </span>
              </div>
              <div className="mt-1.5 text-[11px] font-mono text-slate-500">
                Win rate: {(m.latency_sec.win_rate * 100).toFixed(0)}% faster
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Per-Category Table & Paired Metrics */}
            <div className="lg:col-span-7 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-4">
              <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                <Users className="h-4 w-4 text-indigo-500" />
                Paired Statistical Breakdown by Task Category
              </h3>

              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-left text-slate-500">
                      <th className="py-2">Task Category</th>
                      <th className="py-2">Baseline Quality</th>
                      <th className="py-2">PromptCraft Quality</th>
                      <th className="py-2">Time Saved</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {summary.by_category.map((row: any) => (
                      <tr key={row.task_category}>
                        <td className="py-2.5 font-semibold text-slate-900 dark:text-white">{row.task_category}</td>
                        <td className="py-2.5 font-mono text-slate-500">{row.baseline_quality.toFixed(2)} / 10</td>
                        <td className="py-2.5 font-mono font-bold text-emerald-600 dark:text-emerald-400">
                          {row.promptcraft_quality.toFixed(2)} / 10
                        </td>
                        <td className="py-2.5 font-mono text-sky-600 dark:text-sky-400">
                          -{(row.baseline_latency - row.promptcraft_latency).toFixed(1)}s
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <h4 className="text-xs font-bold uppercase text-slate-500 pt-2">Recent Participant Trials</h4>
              <div className="max-h-56 overflow-y-auto space-y-1.5">
                {summary.recent_trials.slice(0, 10).map((t: any) => (
                  <div
                    key={t.id}
                    className="flex items-center justify-between rounded-lg bg-slate-50 dark:bg-slate-950 px-3 py-2 text-xs"
                  >
                    <div className="flex items-center gap-2">
                      <span className="font-mono font-bold">{t.participant_id}</span>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                          t.condition === "promptcraft"
                            ? "bg-indigo-500/15 text-indigo-600 dark:text-indigo-300"
                            : "bg-slate-500/15 text-slate-500"
                        }`}
                      >
                        {t.condition}
                      </span>
                      <span className="text-slate-600 dark:text-slate-300">{t.task_category}</span>
                    </div>
                    <div className="font-mono text-[11px]">
                      Q={t.quality_score} · TLX={t.cognitive_load} · {t.latency_sec}s
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Live Trial Logger */}
            <div className="lg:col-span-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5">
              <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3 flex items-center gap-2">
                <ClipboardCheck className="h-4 w-4 text-emerald-500" />
                Log New Non-Expert Participant Trial
              </h3>

              <form onSubmit={submitTrial} className="space-y-3 text-xs">
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-slate-500 mb-1">Participant ID</label>
                    <input
                      value={participantId}
                      onChange={(e) => setParticipantId(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-500 mb-1">Condition</label>
                    <select
                      value={condition}
                      onChange={(e) => setCondition(e.target.value as any)}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                    >
                      <option value="baseline">Baseline (Direct)</option>
                      <option value="promptcraft">PromptCraft Guided Pipeline</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-slate-500 mb-1">Task Preset ID</label>
                    <select
                      value={taskId}
                      onChange={(e) => setTaskId(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                    >
                      <option value="email_alpha">email_alpha</option>
                      <option value="cs_interview">cs_interview</option>
                      <option value="leetcode_algo">leetcode_algo</option>
                      <option value="reasoning_puzzle">reasoning_puzzle</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-slate-500 mb-1">Category</label>
                    <select
                      value={taskCategory}
                      onChange={(e) => setTaskCategory(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2.5 py-1.5"
                    >
                      <option>Natural Language Assistance</option>
                      <option>General Conversation</option>
                      <option>Code Assistance</option>
                      <option>Reasoning & Logical Analysis</option>
                    </select>
                  </div>
                </div>

                <div>
                  <label className="block text-slate-500 mb-1">Prompt Used</label>
                  <textarea
                    rows={2}
                    value={promptUsed}
                    onChange={(e) => setPromptUsed(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 p-2"
                  />
                </div>

                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label className="block text-slate-500 mb-1">Quality (0–10)</label>
                    <input
                      type="number"
                      step={0.1}
                      min={0}
                      max={10}
                      value={qualityScore}
                      onChange={(e) => setQualityScore(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1.5"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-500 mb-1">Ease (1–10)</label>
                    <input
                      type="number"
                      step={0.1}
                      min={1}
                      max={10}
                      value={easeRating}
                      onChange={(e) => setEaseRating(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1.5"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-500 mb-1">Load (1–10)</label>
                    <input
                      type="number"
                      step={0.1}
                      min={1}
                      max={10}
                      value={cognitiveLoad}
                      onChange={(e) => setCognitiveLoad(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1.5"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-slate-500 mb-1">Time (sec)</label>
                    <input
                      type="number"
                      step={1}
                      min={1}
                      value={latencySec}
                      onChange={(e) => setLatencySec(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1.5"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-500 mb-1">Iterations</label>
                    <input
                      type="number"
                      min={1}
                      max={15}
                      value={iterations}
                      onChange={(e) => setIterations(Number(e.target.value))}
                      className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-2 py-1.5"
                    />
                  </div>
                </div>

                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={compliancePass}
                    onChange={(e) => setCompliancePass(e.target.checked)}
                    className="rounded accent-indigo-600"
                  />
                  <span>Passed all task constraints</span>
                </label>

                {successMsg && (
                  <p className="flex items-center gap-1.5 text-emerald-600 dark:text-emerald-400 font-medium">
                    <CheckCircle2 className="h-3.5 w-3.5" /> {successMsg}
                  </p>
                )}

                <button
                  type="submit"
                  disabled={submitting}
                  className="w-full flex items-center justify-center gap-2 rounded-xl bg-indigo-600 py-2.5 font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                >
                  <PlusCircle className="h-4 w-4" />
                  {submitting ? "Saving Trial..." : "Record Participant Trial"}
                </button>
              </form>
            </div>
          </div>
        </>
      )}
    </div>
  );
};

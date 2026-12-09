import React, { useEffect, useState } from "react";
import { Award, BarChart3, Loader2, Play, Printer } from "lucide-react";
import { api } from "../api/client";
import { RadarChart } from "../components/RadarChart";
import type { EvalRunResponse } from "../types";

const ALL_STRATEGIES = [
  "zero_shot",
  "few_shot",
  "persona",
  "instruction",
  "chain_of_thought",
  "least_to_most",
  "rag",
  "context_calibration",
  "self_consistency",
  "self_refine",
];

const ALL_JUDGES = [
  "ChatGPT-5",
  "Claude Sonnet 4",
  "Gemini 2.5 Flash",
  "Qwen3-Max",
  "Grok 4 Fast",
  "DeepSeek-V3.1",
];

export const AnalyticsPage: React.FC = () => {
  const [benchmarks, setBenchmarks] = useState<any>(null);
  const [evalHistory, setEvalHistory] = useState<any[]>([]);
  const [activeEval, setActiveEval] = useState<EvalRunResponse | null>(null);

  const [taskCategory, setTaskCategory] = useState("Reasoning & Logical Analysis");
  const [selectedStrategies, setSelectedStrategies] = useState<string[]>([
    "zero_shot",
    "few_shot",
    "persona",
    "chain_of_thought",
    "self_consistency",
    "self_refine",
  ]);
  const [nRepeats, setNRepeats] = useState(5);
  const [runningEval, setRunningEval] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getBenchmarks().then(setBenchmarks).catch((e) => setError(e.message));
    api.listEvalHistory().then((rows) => {
      setEvalHistory(rows);
      if (rows.length > 0 && !activeEval) {
        setActiveEval({
          eval_id: rows[0].eval_id,
          suite_name: rows[0].suite_name,
          task_category: rows[0].task_category,
          n_repeats: rows[0].n_repeats,
          bradley_terry: rows[0].bradley_terry,
          krippendorff_alpha: rows[0].krippendorff_alpha,
          position_swap_consistency: rows[0].position_swap_consistency,
          loo_sensitivity: rows[0].loo_sensitivity,
          pairwise_win_matrix: {},
        });
      }
    });
  }, []);

  const toggleStrategy = (s: string) => {
    setSelectedStrategies((prev) =>
      prev.includes(s) ? (prev.length > 2 ? prev.filter((x) => x !== s) : prev) : [...prev, s]
    );
  };

  const runEval = async () => {
    setRunningEval(true);
    setError(null);
    try {
      const res = await api.runEvaluation({
        suite_name: `Rigorous Eval — ${taskCategory}`,
        task_category: taskCategory,
        strategies: selectedStrategies,
        judges: ALL_JUDGES,
        n_repeats: nRepeats,
      });
      setActiveEval(res);
      const rows = await api.listEvalHistory();
      setEvalHistory(rows);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setRunningEval(false);
    }
  };

  const radarColors = ["#ef4444", "#0ea5e9", "#10b981", "#a855f7"];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900 dark:text-white">
            Analytics & Statistically Rigorous Judge Lab
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Strategy Benchmarks + Upgraded Evaluation (Bradley-Terry, Bootstrap CIs, LOO, Position-Swap, Krippendorff's α)
          </p>
        </div>
        <button
          onClick={() => window.print()}
          className="no-print inline-flex items-center gap-2 rounded-xl border border-slate-300 dark:border-slate-700 px-3.5 py-2 text-xs font-semibold hover:bg-slate-100 dark:hover:bg-slate-800"
        >
          <Printer className="h-4 w-4 text-indigo-500" />
          Export PDF Report
        </button>
      </div>

      {/* Rigorous Judge Evaluation Runner */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-200 dark:border-slate-800 pb-4">
          <div className="space-y-2 flex-1">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <Award className="h-4 w-4 text-indigo-500" />
              Pairwise Bradley–Terry & Multi-Judge Reliability Runner
            </h3>
            <div className="flex flex-wrap gap-1.5">
              {ALL_STRATEGIES.map((s) => {
                const active = selectedStrategies.includes(s);
                return (
                  <button
                    key={s}
                    onClick={() => toggleStrategy(s)}
                    className={`rounded-lg px-2.5 py-1 text-[11px] font-mono border transition-colors ${
                      active
                        ? "bg-indigo-600 text-white border-indigo-600"
                        : "border-slate-300 dark:border-slate-700 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
                    }`}
                  >
                    {s}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={taskCategory}
              onChange={(e) => setTaskCategory(e.target.value)}
              className="rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-xs"
            >
              <option>General Conversation</option>
              <option>Knowledge Q&A</option>
              <option>Natural Language Assistance</option>
              <option>Reasoning & Logical Analysis</option>
              <option>Content Generation</option>
              <option>Code Assistance</option>
            </select>
            <select
              value={nRepeats}
              onChange={(e) => setNRepeats(Number(e.target.value))}
              className="rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-xs"
            >
              <option value={3}>3 repeats/judge</option>
              <option value={5}>5 repeats/judge</option>
              <option value={10}>10 repeats/judge</option>
            </select>
            <button
              onClick={runEval}
              disabled={runningEval}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {runningEval ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Run Statistical Eval
            </button>
          </div>
        </div>

        {error && <p className="text-xs text-rose-500">{error}</p>}

        {activeEval && (
          <div className="space-y-4">
            {/* Reliability KPIs */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 p-3.5">
                <div className="text-[11px] text-slate-500">Krippendorff's α (6-Judge Agreement)</div>
                <div className="text-xl font-bold text-indigo-600 dark:text-indigo-400 mt-0.5">
                  {activeEval.krippendorff_alpha.toFixed(4)}
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5">Interval reliability across repeated trials</div>
              </div>
              <div className="rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 p-3.5">
                <div className="text-[11px] text-slate-500">Position-Swap Consistency</div>
                <div className="text-xl font-bold text-emerald-600 dark:text-emerald-400 mt-0.5">
                  {(activeEval.position_swap_consistency * 100).toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5">(A vs B) invariant under (B vs A) swap</div>
              </div>
              <div className="rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 p-3.5">
                <div className="text-[11px] text-slate-500">Top Ranked Strategy (Bradley-Terry)</div>
                <div className="text-xl font-bold text-slate-900 dark:text-white mt-0.5 font-mono">
                  {activeEval.bradley_terry[0]?.strategy}
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5">
                  Category: {activeEval.task_category} ({activeEval.n_repeats} repeats)
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              {/* Bradley-Terry Table with 95% CIs */}
              <div className="lg:col-span-7 overflow-x-auto">
                <h4 className="text-xs font-bold uppercase text-slate-500 mb-2">
                  Bradley–Terry Latent Strength (β) & 95% Bootstrap CIs
                </h4>
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 dark:border-slate-800 text-left text-slate-500">
                      <th className="py-2">Rank</th>
                      <th className="py-2">Strategy</th>
                      <th className="py-2">BT β</th>
                      <th className="py-2">Win Prob</th>
                      <th className="py-2">Mean [95% CI]</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {activeEval.bradley_terry.map((row) => (
                      <tr key={row.strategy}>
                        <td className="py-2 font-bold">#{row.rank}</td>
                        <td className="py-2 font-mono font-semibold text-indigo-600 dark:text-indigo-400">
                          {row.strategy}
                        </td>
                        <td className="py-2 font-mono">
                          {row.strength_beta >= 0 ? `+${row.strength_beta.toFixed(3)}` : row.strength_beta.toFixed(3)}
                        </td>
                        <td className="py-2">{(row.win_probability * 100).toFixed(1)}%</td>
                        <td className="py-2 font-mono">
                          {row.mean_score.toFixed(2)}{" "}
                          <span className="text-slate-400">
                            [{row.ci_lower.toFixed(2)}, {row.ci_upper.toFixed(2)}]
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Leave-One-Out Judge Sensitivity */}
              <div className="lg:col-span-5">
                <h4 className="text-xs font-bold uppercase text-slate-500 mb-2">
                  Leave-One-Out (LOO) Judge Sensitivity
                </h4>
                <div className="space-y-1.5">
                  {activeEval.loo_sensitivity.map((loo) => (
                    <div
                      key={loo.dropped_judge}
                      className="flex items-center justify-between rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-xs"
                    >
                      <div>
                        <span className="text-slate-500">Drop </span>
                        <strong className="text-slate-900 dark:text-white">{loo.dropped_judge}</strong>
                      </div>
                      <div className="font-mono text-[11px]">
                        τ={loo.kendall_tau_vs_full.toFixed(2)} · top={loo.top_strategy} · Δrank≤{loo.max_rank_shift}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Strategy Benchmarks: 5-Indicator Radar + LeetCode Difficulty Tiers */}
      {benchmarks && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-4 flex items-center gap-2">
              <BarChart3 className="h-4 w-4 text-indigo-500" />
              Overall 5-Indicator Capability Radar
            </h3>
            <RadarChart
              axes={["Task Perf", "Factuality", "Compliance", "Easy-Using", "Low Time Cost"]}
              series={benchmarks.fig_5_overall.map((item: any, idx: number) => ({
                label: item.category,
                color: radarColors[idx % radarColors.length],
                values: [
                  item.task_performance,
                  item.factuality,
                  item.compliance,
                  item.easy_using,
                  item.time_cost,
                ],
              }))}
            />
          </div>

          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3">
              Algorithmic Coding Benchmark (Difficulty Tiers)
            </h3>
            <p className="text-xs text-slate-500 mb-3">
              Justifies our Cost-Aware Cascade: Zero-Shot matches CoT on Simple/Medium (100% Acc, fastest 5.52s), while
              CoT is required on Hard problems (100% vs 77.78% Acc).
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-left text-slate-500">
                    <th className="py-2">Strategy</th>
                    <th className="py-2">Simple (t / Acc)</th>
                    <th className="py-2">Medium (t / Acc)</th>
                    <th className="py-2">Hard (t / Acc)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {benchmarks.table_iii_leetcode.map((row: any) => (
                    <tr key={row.strategy}>
                      <td className="py-2.5 font-bold text-slate-900 dark:text-white">{row.strategy}</td>
                      <td className="py-2.5 font-mono">
                        {row.simple_time ? `${row.simple_time}s` : "—"} /{" "}
                        <span className="text-emerald-500 font-semibold">{row.simple_acc.toFixed(1)}%</span>
                      </td>
                      <td className="py-2.5 font-mono">
                        {row.medium_time ? `${row.medium_time}s` : "—"} /{" "}
                        <span className="text-emerald-500 font-semibold">{row.medium_acc.toFixed(1)}%</span>
                      </td>
                      <td className="py-2.5 font-mono">
                        {row.hard_time ? `${row.hard_time}s` : "—"} /{" "}
                        <span
                          className={`font-semibold ${
                            row.hard_acc >= 95 ? "text-emerald-500" : "text-amber-500"
                          }`}
                        >
                          {row.hard_acc.toFixed(1)}%
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {evalHistory.length > 0 && (
              <div className="mt-4 pt-4 border-t border-slate-200 dark:border-slate-800">
                <div className="text-xs font-bold text-slate-500 mb-2">Saved Evaluation Suites</div>
                <div className="flex flex-wrap gap-2">
                  {evalHistory.slice(0, 4).map((ev) => (
                    <button
                      key={ev.eval_id}
                      onClick={() =>
                        setActiveEval({
                          eval_id: ev.eval_id,
                          suite_name: ev.suite_name,
                          task_category: ev.task_category,
                          n_repeats: ev.n_repeats,
                          bradley_terry: ev.bradley_terry,
                          krippendorff_alpha: ev.krippendorff_alpha,
                          position_swap_consistency: ev.position_swap_consistency,
                          loo_sensitivity: ev.loo_sensitivity,
                          pairwise_win_matrix: {},
                        })
                      }
                      className="rounded-lg border border-slate-200 dark:border-slate-700 px-2.5 py-1 text-[11px] hover:border-indigo-500"
                    >
                      {ev.suite_name} (α={ev.krippendorff_alpha.toFixed(2)})
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

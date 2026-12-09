import React, { useEffect, useState } from "react";
import { Download, History, Lock, Printer, RefreshCw, ShieldCheck } from "lucide-react";
import { api } from "../api/client";
import type { HistoryRunItem } from "../types";

export const HistoryPage: React.FC = () => {
  const [runs, setRuns] = useState<HistoryRunItem[]>([]);
  const [selected, setSelected] = useState<HistoryRunItem | null>(null);
  const [categoryFilter, setCategoryFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadRuns = () => {
    setLoading(true);
    api
      .listRuns({ category: categoryFilter || undefined })
      .then((data) => {
        setRuns(data);
        if (data.length > 0 && !selected) setSelected(data[0]);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadRuns();
  }, [categoryFilter]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900 dark:text-white">
            Pipeline Run History & Privacy Audit Logs
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            SQLite-persisted execution trace, PII routing decisions, bandit rewards, and downloadable reports
          </p>
        </div>

        <div className="no-print flex flex-wrap items-center gap-2">
          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            className="rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 px-3 py-2 text-xs"
          >
            <option value="">All Categories</option>
            <option>General Conversation</option>
            <option>Knowledge Q&A</option>
            <option>Natural Language Assistance</option>
            <option>Reasoning & Logical Analysis</option>
            <option>Content Generation</option>
            <option>Code Assistance</option>
          </select>

          <button
            onClick={loadRuns}
            className="rounded-xl border border-slate-300 dark:border-slate-700 p-2 hover:bg-slate-100 dark:hover:bg-slate-800"
            title="Refresh"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
          </button>

          <a
            href="/api/runs/export/csv"
            download="promptcraft_pipeline_runs.csv"
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            <Download className="h-3.5 w-3.5" />
            Export CSV
          </a>

          <button
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 dark:border-slate-700 px-3.5 py-2 text-xs font-semibold hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <Printer className="h-3.5 w-3.5" />
            Print / PDF
          </button>
        </div>
      </div>

      {error && <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-3 text-xs text-rose-500">{error}</div>}

      {runs.length === 0 && !loading ? (
        <div className="rounded-2xl border border-dashed border-slate-300 dark:border-slate-700 p-10 text-center text-sm text-slate-500">
          No pipeline runs match the current filter. Run a task in Pipeline Studio first!
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
          <div className="xl:col-span-7 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-left text-slate-500">
                  <tr>
                    <th className="py-3 px-4">Run</th>
                    <th className="py-3 px-3">Task & Category</th>
                    <th className="py-3 px-3">Strategy / Tier</th>
                    <th className="py-3 px-3">Privacy Route</th>
                    <th className="py-3 px-4">Cost</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {runs.map((run) => (
                    <tr
                      key={run.id}
                      onClick={() => setSelected(run)}
                      className={`cursor-pointer transition-colors ${
                        selected?.id === run.id
                          ? "bg-indigo-500/10"
                          : "hover:bg-slate-50 dark:hover:bg-slate-800/50"
                      }`}
                    >
                      <td className="py-3 px-4 font-mono font-bold">#{run.id}</td>
                      <td className="py-3 px-3">
                        <div className="font-medium text-slate-900 dark:text-white line-clamp-1">
                          {run.raw_task_preview}
                        </div>
                        <div className="text-[11px] text-slate-500">{run.task_category}</div>
                      </td>
                      <td className="py-3 px-3 font-mono text-[11px]">
                        <div>{run.recommended_strategy}</div>
                        <div className="text-slate-400">final: {run.final_tier}</div>
                      </td>
                      <td className="py-3 px-3">
                        {run.routed_model.includes("local") || run.routed_model.includes("ollama") ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold text-amber-600 dark:text-amber-300">
                            <Lock className="h-3 w-3" /> Local ({run.pii_count} PII)
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-600 dark:text-emerald-300">
                            <ShieldCheck className="h-3 w-3" /> Standard
                          </span>
                        )}
                      </td>
                      <td className="py-3 px-4 font-mono">${run.total_cost_usd.toFixed(5)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="xl:col-span-5">
            {selected && (
              <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-2">
                    <History className="h-4 w-4 text-indigo-500" />
                    Audit Inspection — Run #{selected.id}
                  </h3>
                  <span className="text-[11px] text-slate-400">
                    {new Date(selected.created_at).toLocaleString()}
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="rounded-lg bg-slate-50 dark:bg-slate-950 p-2.5">
                    <div className="text-slate-500 text-[11px]">Linter Score</div>
                    <div className="font-bold">
                      {selected.linter_score_before} → {selected.linter_score_after}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 dark:bg-slate-950 p-2.5">
                    <div className="text-slate-500 text-[11px]">Bandit Reward</div>
                    <div className="font-bold">
                      {selected.bandit_reward !== null && selected.bandit_reward !== undefined
                        ? `${selected.bandit_reward} (★${selected.user_rating})`
                        : "Awaiting feedback"}
                    </div>
                  </div>
                </div>

                <div>
                  <div className="text-[11px] font-bold uppercase text-slate-500 mb-1">Explanation</div>
                  <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">{selected.explanation}</p>
                </div>

                <div>
                  <div className="text-[11px] font-bold uppercase text-slate-500 mb-1">Optimized Prompt</div>
                  <pre className="whitespace-pre-wrap rounded-xl bg-slate-100 dark:bg-slate-950 p-3 text-[11px] max-h-40 overflow-y-auto">
                    {selected.prompt_optimized}
                  </pre>
                </div>

                <div>
                  <div className="text-[11px] font-bold uppercase text-slate-500 mb-1">Final Output</div>
                  <pre className="whitespace-pre-wrap rounded-xl bg-slate-950 text-slate-100 p-3 text-[11px] max-h-44 overflow-y-auto border border-slate-800">
                    {selected.final_output}
                  </pre>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

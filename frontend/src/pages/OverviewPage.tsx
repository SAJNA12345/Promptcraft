import React, { useEffect, useState } from "react";
import {
  ArrowRight,
  Cpu,
  Database,
  Layers,
  Lock,
  Play,
  Scale,
  Sparkles,
  Wrench,
} from "lucide-react";
import { api } from "../api/client";
import type { CaseStudyPreset } from "../types";

interface OverviewPageProps {
  onLoadPreset: (preset: CaseStudyPreset) => void;
  onGoWorkspace: () => void;
}

const PIPELINE_STAGES = [
  { title: "1. Privacy Guard", desc: "Regex + NER masks PII & routes sensitive tasks locally", icon: Lock, color: "text-emerald-500" },
  { title: "2. Task Encoder", desc: "Dense embedding + facts/code/risk/length features", icon: Cpu, color: "text-sky-500" },
  { title: "3. Recommender", desc: "LogReg/XGBoost + LinUCB / Thompson bandit", icon: Sparkles, color: "text-indigo-500" },
  { title: "4. Prompt Linter", desc: "RF quality scorer + TreeSHAP attribution fixes", icon: Wrench, color: "text-amber-500" },
  { title: "5. Escalation Cascade", desc: "Zero-shot → CoT → Self-consistency via verifiers", icon: Layers, color: "text-violet-500" },
  { title: "6. Rigorous Eval", desc: "Bradley-Terry, CIs, LOO & Krippendorff's α", icon: Scale, color: "text-rose-500" },
];

export const OverviewPage: React.FC<OverviewPageProps> = ({ onLoadPreset, onGoWorkspace }) => {
  const [taxonomy, setTaxonomy] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getTaxonomy()
      .then(setTaxonomy)
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-400">
        Failed to load strategy taxonomy: {error}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-gradient-to-br from-indigo-600/10 via-white to-sky-500/10 dark:from-indigo-950/60 dark:via-slate-900 dark:to-slate-900 p-6 shadow-sm">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="max-w-3xl">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-500/15 px-3 py-1 text-xs font-semibold text-indigo-600 dark:text-indigo-300 mb-3">
              PromptCraft Platform · Adaptive Prompt Engineering & Evaluation
            </span>
            <h2 className="text-2xl font-bold text-slate-900 dark:text-white tracking-tight">
              PromptCraft: Adaptive Prompting & Statistical Evaluation Workbench
            </h2>
            <p className="mt-2 text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
              Operationalizes structured prompting across <strong>Organizational</strong> and{" "}
              <strong>Innovative</strong> tasks—with a privacy-preserving PII router, learned supervised +
              contextual bandit recommender, SHAP-explained prompt linter, verifier-driven escalation cascade, and
              Bradley–Terry statistical judging.
            </p>
          </div>
          <button
            onClick={onGoWorkspace}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-600/25 hover:bg-indigo-500 shrink-0"
          >
            <Play className="h-4 w-4" />
            Open Pipeline Studio
          </button>
        </div>

        {/* 6-Stage End-to-End Pipeline */}
        <div className="mt-6 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
          {PIPELINE_STAGES.map((stage, i) => {
            const Icon = stage.icon;
            return (
              <div
                key={stage.title}
                className="relative rounded-xl border border-slate-200 dark:border-slate-800 bg-white/90 dark:bg-slate-950/80 p-3.5"
              >
                <div className="flex items-center justify-between mb-1.5">
                  <Icon className={`h-4 w-4 ${stage.color}`} />
                  {i < PIPELINE_STAGES.length - 1 && (
                    <ArrowRight className="hidden lg:block h-3.5 w-3.5 text-slate-400" />
                  )}
                </div>
                <div className="text-xs font-bold text-slate-900 dark:text-white">{stage.title}</div>
                <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400 leading-snug">{stage.desc}</p>
              </div>
            );
          })}
        </div>
      </div>

      {/* Quick-Start Case Studies & Privacy Scenarios */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-base font-bold text-slate-900 dark:text-white">
            Benchmark Case Studies & Privacy Scenarios
          </h3>
          <span className="text-xs text-slate-500">Click any scenario to run end-to-end</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {(taxonomy?.case_studies || []).map((cs: CaseStudyPreset) => (
            <button
              key={cs.id}
              onClick={() => onLoadPreset(cs)}
              className="group text-left rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 hover:border-indigo-500/60 hover:shadow-md transition-all"
            >
              <div className="flex items-center justify-between gap-2 mb-2">
                <span className="rounded-md bg-indigo-500/10 px-2 py-0.5 text-[11px] font-semibold text-indigo-600 dark:text-indigo-300">
                  {cs.category}
                </span>
                <ArrowRight className="h-4 w-4 text-slate-400 group-hover:text-indigo-500 group-hover:translate-x-0.5 transition-transform" />
              </div>
              <div className="text-sm font-bold text-slate-900 dark:text-white">{cs.title}</div>
              <p className="mt-1.5 text-xs text-slate-600 dark:text-slate-400 line-clamp-2">{cs.task}</p>
              <p className="mt-2 text-[11px] font-medium text-emerald-600 dark:text-emerald-400">{cs.highlight}</p>
            </button>
          ))}
        </div>
      </div>

      {/* Task-Strategy Decision Matrix & Prompting Taxonomy */}
      {taxonomy && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3 flex items-center gap-2">
              <Database className="h-4 w-4 text-indigo-500" />
              Task-Strategy Decision Matrix
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-slate-800 text-left text-slate-500">
                    <th className="py-2 pr-3">Group</th>
                    <th className="py-2 pr-3">Task Scenario</th>
                    <th className="py-2">Recommended Strategies</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {taxonomy.decision_table_ii.map((row: any) => (
                    <tr key={row.category_key}>
                      <td className="py-2.5 pr-3">
                        <span
                          className={`rounded px-2 py-0.5 text-[10px] font-semibold ${
                            row.task_group === "Organizational"
                              ? "bg-sky-500/15 text-sky-600 dark:text-sky-300"
                              : "bg-violet-500/15 text-violet-600 dark:text-violet-300"
                          }`}
                        >
                          {row.task_group}
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 font-semibold text-slate-800 dark:text-slate-200">
                        {row.task_category}
                      </td>
                      <td className="py-2.5">
                        <div className="flex flex-wrap gap-1">
                          {row.recommended_strategies.map((s: string) => (
                            <span
                              key={s}
                              className="rounded bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-700 dark:text-slate-300"
                            >
                              {s}
                            </span>
                          ))}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white mb-3">
              Prompting Strategy Taxonomy & Trade-Offs
            </h3>
            <div className="space-y-2 max-h-[340px] overflow-y-auto pr-1">
              {taxonomy.taxonomy_table_i.map((item: any) => (
                <div
                  key={item.key}
                  className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-slate-900 dark:text-white">{item.category}</span>
                    <span
                      className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${
                        item.user_accessible
                          ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-300"
                          : "bg-slate-500/15 text-slate-500"
                      }`}
                    >
                      {item.user_accessible ? "Natural Language" : "Specialized Setup"}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-300">{item.principle}</p>
                  <p className="mt-1 text-[11px] text-amber-600 dark:text-amber-400">
                    Limitation: {item.limitations}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

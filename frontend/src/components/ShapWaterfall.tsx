import React from "react";
import type { ShapContribution } from "../types";

interface ShapWaterfallProps {
  contributions: ShapContribution[];
  baseValue: number;
  predictedQuality: number;
}

export const ShapWaterfall: React.FC<ShapWaterfallProps> = ({
  contributions,
  baseValue,
  predictedQuality,
}) => {
  const maxAbs = Math.max(4, ...contributions.map((c) => Math.abs(c.shap_value)));

  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
        <span>
          TreeSHAP Baseline: <strong className="text-slate-800 dark:text-slate-200">{baseValue.toFixed(1)}</strong>
        </span>
        <span>
          Predicted Quality:{" "}
          <strong className="text-indigo-600 dark:text-indigo-400">{predictedQuality.toFixed(1)} / 100</strong>
        </span>
      </div>

      <div className="space-y-1.5">
        {contributions.map((c) => {
          const pct = Math.min(100, (Math.abs(c.shap_value) / maxAbs) * 100);
          const isPos = c.shap_value >= 0;
          return (
            <div key={c.feature} className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/60 p-2">
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="font-medium text-slate-800 dark:text-slate-200">{c.label}</span>
                <span
                  className={`font-mono font-semibold ${
                    isPos ? "text-emerald-600 dark:text-emerald-400" : "text-rose-600 dark:text-rose-400"
                  }`}
                >
                  {isPos ? `+${c.shap_value.toFixed(2)}` : c.shap_value.toFixed(2)} pts
                </span>
              </div>
              <div className="h-2 w-full rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div
                  className={`h-full rounded-full transition-all ${
                    isPos ? "bg-emerald-500" : "bg-rose-500"
                  }`}
                  style={{ width: `${Math.max(4, pct)}%` }}
                />
              </div>
              {c.suggestion && (
                <p className="mt-1 text-[11px] text-amber-700 dark:text-amber-300">
                  Fix: {c.suggestion}
                </p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};

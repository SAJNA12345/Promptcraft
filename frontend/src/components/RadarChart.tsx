import React from "react";

interface SeriesItem {
  label: string;
  color: string;
  values: number[]; // length 5 matching axes
}

interface RadarChartProps {
  axes: string[];
  series: SeriesItem[];
  maxVal?: number;
}

export const RadarChart: React.FC<RadarChartProps> = ({ axes, series, maxVal = 10 }) => {
  const size = 300;
  const cx = size / 2;
  const cy = size / 2;
  const radius = 100;
  const levels = 5;

  const angleFor = (idx: number) => -Math.PI / 2 + (idx * 2 * Math.PI) / axes.length;

  const pointAt = (idx: number, val: number) => {
    const angle = angleFor(idx);
    const r = (Math.max(0, Math.min(maxVal, val)) / maxVal) * radius;
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
  };

  return (
    <div className="flex flex-col items-center">
      <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[310px] overflow-visible">
        {/* Concentric grid polygons */}
        {Array.from({ length: levels }, (_, lvl) => {
          const v = ((lvl + 1) / levels) * maxVal;
          const pts = axes.map((_, i) => pointAt(i, v).join(",")).join(" ");
          return (
            <polygon
              key={lvl}
              points={pts}
              fill="none"
              stroke="currentColor"
              className="text-slate-300 dark:text-slate-700"
              strokeWidth={1}
              strokeDasharray={lvl < levels - 1 ? "2,3" : undefined}
            />
          );
        })}

        {/* Axis lines & labels */}
        {axes.map((axis, i) => {
          const [x2, y2] = pointAt(i, maxVal);
          const [lx, ly] = pointAt(i, maxVal * 1.24);
          return (
            <g key={axis}>
              <line
                x1={cx}
                y1={cy}
                x2={x2}
                y2={y2}
                stroke="currentColor"
                className="text-slate-300 dark:text-slate-700"
                strokeWidth={1}
              />
              <text
                x={lx}
                y={ly}
                textAnchor="middle"
                dominantBaseline="middle"
                className="fill-slate-600 dark:fill-slate-300 text-[10px] font-medium"
              >
                {axis}
              </text>
            </g>
          );
        })}

        {/* Series polygons */}
        {series.map((s) => {
          const pts = s.values.map((v, i) => pointAt(i, v).join(",")).join(" ");
          return (
            <g key={s.label}>
              <polygon
                points={pts}
                fill={s.color}
                fillOpacity={0.14}
                stroke={s.color}
                strokeWidth={2}
              />
              {s.values.map((v, i) => {
                const [px, py] = pointAt(i, v);
                return <circle key={i} cx={px} cy={py} r={3} fill={s.color} />;
              })}
            </g>
          );
        })}
      </svg>

      <div className="mt-2 flex flex-wrap justify-center gap-3 text-xs">
        {series.map((s) => (
          <div key={s.label} className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: s.color }} />
            <span className="text-slate-600 dark:text-slate-300 font-medium">{s.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
};

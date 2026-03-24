import { Fragment } from "react";
import { cn } from "@/lib/utils";

export type HeatmapCell = {
  approach: string;
  tier: string;
  score: number;
};

type ScoreHeatmapProps = {
  data: HeatmapCell[];
};

function scoreColor(score: number): string {
  if (score >= 0.85) return "bg-emerald-600/80 text-white";
  if (score >= 0.65) return "bg-amber-600/70 text-white";
  if (score >= 0.45) return "bg-orange-700/70 text-white";
  return "bg-red-900/70 text-red-100";
}

/** Heatmap: approach x tier grid with colored score cells. */
export function ScoreHeatmap({ data }: ScoreHeatmapProps) {
  const approaches = [...new Set(data.map((d) => d.approach))];
  const tiers = [...new Set(data.map((d) => d.tier))];

  const lookup = new Map(
    data.map((d) => [`${d.approach}::${d.tier}`, d.score] as const),
  );

  if (data.length === 0) {
    return (
      <p className="rounded-lg border border-dashed border-slate-700 p-8 text-center text-sm text-slate-500">
        No heatmap data available.
      </p>
    );
  }

  return (
    <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/40 p-4">
      <div
        className="grid gap-1"
        style={{
          gridTemplateColumns: `minmax(120px,1fr) repeat(${tiers.length}, minmax(64px,1fr))`,
        }}
      >
        <div />
        {tiers.map((t) => (
          <div
            key={t}
            className="px-2 py-1 text-center text-xs font-medium capitalize text-slate-500"
          >
            {t}
          </div>
        ))}
        {approaches.map((a) => (
          <Fragment key={a}>
            <div className="flex items-center text-xs font-medium text-slate-400">
              <span className="truncate" title={a}>
                {a}
              </span>
            </div>
            {tiers.map((t) => {
              const score = lookup.get(`${a}::${t}`);
              return (
                <div
                  key={`${a}-${t}`}
                  className={cn(
                    "flex h-10 items-center justify-center rounded-md text-xs font-semibold",
                    score != null ? scoreColor(score) : "bg-slate-800 text-slate-600",
                  )}
                  title={score != null ? `${a} / ${t}: ${score.toFixed(2)}` : "—"}
                >
                  {score != null ? score.toFixed(2) : "—"}
                </div>
              );
            })}
          </Fragment>
        ))}
      </div>
    </div>
  );
}

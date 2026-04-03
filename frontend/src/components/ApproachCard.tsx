import type { Approach } from "@/api/client";
import { cn } from "@/lib/utils";

type ApproachCardProps = {
  approach: Approach;
};

export function ApproachCard({ approach }: ApproachCardProps) {
  return (
    <article className="flex flex-col rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-sm transition-colors hover:border-slate-700">
      <div className="flex items-start justify-between gap-2">
        <h3 className="text-lg font-semibold text-white">{approach.name}</h3>
        <div className="flex shrink-0 gap-1.5">
          {approach.deployed === false && (
            <span className="rounded-full px-2.5 py-0.5 text-xs font-medium bg-slate-700/60 text-slate-400 ring-1 ring-slate-600/40">
              Not Deployed
            </span>
          )}
          {approach.category ? (
            <span
              className={cn(
                "rounded-full px-2.5 py-0.5 text-xs font-medium",
                "bg-indigo-500/20 text-indigo-300 ring-1 ring-indigo-500/30",
              )}
            >
              {approach.category}
            </span>
          ) : null}
        </div>
      </div>
      <p className="mt-1 font-mono text-xs text-slate-500">{approach.id}</p>
      {approach.description ? (
        <p className="mt-3 text-sm leading-relaxed text-slate-400">
          {approach.description}
        </p>
      ) : (
        <p className="mt-3 text-sm italic text-slate-600">No description.</p>
      )}
      {approach.teaching_point ? (
        <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2">
          <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Teaching point
          </p>
          <p className="mt-1 text-sm text-slate-300">{approach.teaching_point}</p>
        </div>
      ) : null}
    </article>
  );
}

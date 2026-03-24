import { Link } from "react-router-dom";

export type ComparisonResponse = {
  approach?: string;
  text?: string;
  traceId?: string;
  latencyMs?: number;
  metadata?: Record<string, unknown>;
};

type SideBySideComparisonProps = {
  left: ComparisonResponse;
  right: ComparisonResponse;
};

export function SideBySideComparison({
  left,
  right,
}: SideBySideComparisonProps) {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      <Panel label={left.approach ?? "Left"} text={left.text} traceId={left.traceId} latencyMs={left.latencyMs} />
      <Panel label={right.approach ?? "Right"} text={right.text} traceId={right.traceId} latencyMs={right.latencyMs} />
    </div>
  );
}

function Panel({ label, text, traceId, latencyMs }: { label: string; text?: string; traceId?: string; latencyMs?: number }) {
  return (
    <section className="flex min-h-[200px] flex-col rounded-xl border border-slate-800 bg-slate-900/50">
      <header className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
        <h3 className="text-sm font-semibold text-indigo-300">{label}</h3>
        {latencyMs != null && (
          <span className="text-xs text-slate-500">{latencyMs.toFixed(0)} ms</span>
        )}
      </header>
      <div className="flex-1 p-4">
        {text ? (
          <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-200">
            {text}
          </p>
        ) : (
          <p className="text-sm italic text-slate-600">
            Response will appear here after Run.
          </p>
        )}
      </div>
      {traceId && (
        <footer className="border-t border-slate-800 px-4 py-2">
          <Link to={`/traces?id=${traceId}`} className="text-xs text-indigo-400 hover:text-indigo-300">
            View Trace {traceId.slice(0, 8)}...
          </Link>
        </footer>
      )}
    </section>
  );
}

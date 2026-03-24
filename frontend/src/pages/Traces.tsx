import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { getTraces } from "@/api/client";
import { TraceViewer } from "@/components/TraceViewer";

export function Traces() {
  const [status, setStatus] = useState("");
  const [approach, setApproach] = useState("");
  const [searchId, setSearchId] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const { data = [], isLoading, isError } = useQuery({
    queryKey: ["traces", status, approach],
    queryFn: () =>
      getTraces({
        status: status || undefined,
        approach: approach || undefined,
        max_results: 50,
      }),
  });

  const filtered = searchId
    ? data.filter((t) => t.trace_id.toLowerCase().includes(searchId.toLowerCase()))
    : data;

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-2xl font-bold text-white">Trace Viewer</h2>
        <p className="mt-1 text-slate-400">
          Inspect MLflow traces and tool spans.
        </p>
      </div>
      <div className="flex flex-wrap gap-4 rounded-xl border border-slate-800 bg-slate-900/50 p-4">
        <label className="text-sm">
          <span className="block text-slate-500">Status</span>
          <input
            className="mt-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            placeholder="e.g. OK"
            value={status}
            onChange={(e) => setStatus(e.target.value)}
          />
        </label>
        <label className="text-sm">
          <span className="block text-slate-500">Approach</span>
          <input
            className="mt-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            placeholder="filter"
            value={approach}
            onChange={(e) => setApproach(e.target.value)}
          />
        </label>
        <label className="text-sm">
          <span className="block text-slate-500">Search Trace ID</span>
          <input
            className="mt-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
            placeholder="trace ID..."
            value={searchId}
            onChange={(e) => setSearchId(e.target.value)}
          />
        </label>
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
          <h3 className="text-sm font-semibold text-slate-400">Trace list</h3>
          {isLoading ? (
            <p className="mt-4 text-slate-500">Loading...</p>
          ) : isError ? (
            <p className="mt-4 text-red-400">Failed to load traces.</p>
          ) : (
            <ul className="mt-4 max-h-[480px] space-y-2 overflow-auto">
              {filtered.map((t) => (
                <li key={t.trace_id}>
                  <button
                    type="button"
                    onClick={() => setSelectedId(t.trace_id)}
                    className={`w-full rounded-lg border px-3 py-2 text-left text-sm transition-colors ${
                      selectedId === t.trace_id
                        ? "border-indigo-500 bg-indigo-950/40 text-white"
                        : "border-slate-800 bg-slate-950/50 text-slate-300 hover:border-slate-600"
                    }`}
                  >
                    <span className="font-mono text-xs">{t.trace_id}</span>
                    {t.name ? (
                      <span className="mt-1 block text-slate-500">{t.name}</span>
                    ) : null}
                    {t.duration_ms != null && (
                      <span className="ml-2 text-xs text-slate-500">{t.duration_ms.toFixed(0)}ms</span>
                    )}
                  </button>
                </li>
              ))}
              {filtered.length === 0 ? (
                <li className="text-slate-500 text-sm">
                  No traces match the current filters.
                </li>
              ) : null}
            </ul>
          )}
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
          {selectedId ? (
            <TraceViewer traceId={selectedId} />
          ) : (
            <p className="text-sm text-slate-500">
              Select a trace to preview detail.
            </p>
          )}
        </div>
      </div>
    </div>
  );
}

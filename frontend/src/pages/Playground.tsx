import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { fetchApproaches, sendChat, type ChatResponse } from "@/api/client";
import { SideBySideComparison } from "@/components/SideBySideComparison";
import { STATIC_APPROACHES } from "@/data/staticApproaches";
import { PLAYGROUND_PRESETS } from "@/data/playgroundPresets";
import { cn } from "@/lib/utils";

export function Playground() {
  const { data: apiApproaches } = useQuery({
    queryKey: ["approaches"],
    queryFn: fetchApproaches,
  });

  const approaches = apiApproaches && apiApproaches.length > 0
    ? apiApproaches
    : STATIC_APPROACHES;
  const approachIds = approaches.map((a) => a.id);

  const [leftApproach, setLeftApproach] = useState<string>("");
  const [rightApproach, setRightApproach] = useState<string>("");
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [leftResult, setLeftResult] = useState<ChatResponse | null>(null);
  const [rightResult, setRightResult] = useState<ChatResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!leftApproach && approachIds[0]) setLeftApproach(approachIds[0]);
    if (!rightApproach && approachIds[1]) setRightApproach(approachIds[1]);
  }, [approachIds, leftApproach, rightApproach]);

  function applyPreset(preset: (typeof PLAYGROUND_PRESETS)[number]) {
    if (approachIds.includes(preset.leftId)) setLeftApproach(preset.leftId);
    if (approachIds.includes(preset.rightId)) setRightApproach(preset.rightId);
    setQuestion(preset.sampleQuestion);
    setLeftResult(null);
    setRightResult(null);
    setError(null);
  }

  async function run() {
    if (!question.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const [a, b] = await Promise.all([
        sendChat(leftApproach, question),
        sendChat(rightApproach, question),
      ]);
      setLeftResult(a);
      setRightResult(b);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
      setLeftResult(null);
      setRightResult(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto max-w-5xl space-y-8">
      <div>
        <h2 className="text-2xl font-bold text-white">Interactive Playground</h2>
        <p className="mt-1 text-slate-400">
          Compare two approaches side by side. Use a preset for a typical customer narrative (e.g. vector RAG vs LangGraph).
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        <span className="w-full text-xs font-semibold uppercase tracking-wide text-slate-500">Presets</span>
        {PLAYGROUND_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            onClick={() => applyPreset(p)}
            className="rounded-full border border-slate-700 bg-slate-900/80 px-3 py-1.5 text-xs text-slate-300 hover:border-indigo-500/50 hover:text-white"
          >
            {p.label}
          </button>
        ))}
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 space-y-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="block text-sm">
            <span className="text-slate-400">Left approach</span>
            <select
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              value={leftApproach}
              onChange={(e) => setLeftApproach(e.target.value)}
            >
              {approaches.map((a) => (
                <option key={a.id} value={a.id}>{a.name}</option>
              ))}
            </select>
          </label>
          <label className="block text-sm">
            <span className="text-slate-400">Right approach</span>
            <select
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              value={rightApproach}
              onChange={(e) => setRightApproach(e.target.value)}
            >
              {approaches.map((a) => (
                <option key={a.id} value={a.id}>{a.name}</option>
              ))}
            </select>
          </label>
        </div>
        <label className="block text-sm">
          <span className="text-slate-400">Question</span>
          <textarea
            className="mt-1 w-full min-h-[100px] rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white placeholder:text-slate-600"
            placeholder="Enter a question for the agents..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />
        </label>
        <button
          type="button"
          onClick={() => void run()}
          disabled={loading || !question.trim() || !leftApproach || !rightApproach}
          className={cn(
            "rounded-lg px-4 py-2 text-sm font-semibold transition-colors",
            loading || !question.trim() || !leftApproach || !rightApproach
              ? "cursor-not-allowed bg-slate-700 text-slate-400"
              : "bg-indigo-600 text-white hover:bg-indigo-500",
          )}
        >
          {loading ? "Running..." : "Run"}
        </button>
        {error ? (
          <p className="text-sm text-red-400" role="alert">{error}</p>
        ) : null}
      </div>

      <SideBySideComparison
        left={{
          approach: leftApproach,
          text: leftResult?.answer,
          traceId: leftResult?.trace_id,
          latencyMs: leftResult?.latency_ms,
        }}
        right={{
          approach: rightApproach,
          text: rightResult?.answer,
          traceId: rightResult?.trace_id,
          latencyMs: rightResult?.latency_ms,
        }}
      />
    </div>
  );
}

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { getTrace, type TraceSpan } from "@/api/client";
import { cn } from "@/lib/utils";

function SpanTree({ span, depth }: { span: TraceSpan; depth: number }) {
  const [open, setOpen] = useState(depth < 1);
  const hasChildren = span.children && span.children.length > 0;
  const isTool =
    span.name.toLowerCase().includes("tool") ||
    span.name.toLowerCase().includes("invoke");

  return (
    <div className={cn("border-l border-slate-700 pl-3", depth > 0 && "mt-2")}>
      <button
        type="button"
        disabled={!hasChildren}
        onClick={() => hasChildren && setOpen((o) => !o)}
        className={cn(
          "flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm",
          hasChildren && "hover:bg-slate-800/80",
          isTool && "text-amber-300/90",
        )}
      >
        <span className="font-mono text-xs text-slate-500">
          {hasChildren ? (open ? "▼" : "▶") : "·"}
        </span>
        <span className="font-medium text-slate-200">{span.name}</span>
        <span className="text-xs text-slate-500">{span.span_id}</span>
      </button>
      {open && span.attributes && Object.keys(span.attributes).length > 0 ? (
        <pre className="mt-1 max-h-32 overflow-auto rounded bg-slate-950 p-2 text-xs text-slate-400">
          {JSON.stringify(span.attributes, null, 2)}
        </pre>
      ) : null}
      {open && hasChildren
        ? span.children!.map((c) => (
            <SpanTree key={c.span_id} span={c} depth={depth + 1} />
          ))
        : null}
    </div>
  );
}

type TraceViewerProps = {
  traceId: string;
};

/** MLflow-style trace tree with expandable tool-like spans. */
export function TraceViewer({ traceId }: TraceViewerProps) {
  const { data, isLoading, isError } = useQuery({
    queryKey: ["trace", traceId],
    queryFn: () => getTrace(traceId),
  });

  if (isLoading) {
    return <p className="text-sm text-slate-500">Loading trace…</p>;
  }
  if (isError || !data) {
    return (
      <p className="text-sm text-red-400">
        Could not load trace.
      </p>
    );
  }

  return (
    <div className="space-y-3">
      <h3 className="text-sm font-semibold text-slate-300">
        Trace{" "}
        <span className="font-mono text-xs text-slate-500">{data.trace_id}</span>
      </h3>
      <div className="max-h-[480px] overflow-auto rounded-lg border border-slate-800 bg-slate-950/50 p-3">
        {data.spans.length === 0 ? (
          <p className="text-sm text-slate-500">
            No spans found for this trace.
          </p>
        ) : (
          data.spans.map((s) => <SpanTree key={s.span_id} span={s} depth={0} />)
        )}
      </div>
    </div>
  );
}

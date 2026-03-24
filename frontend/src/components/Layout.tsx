import type { ReactNode } from "react";
import { NavLink } from "react-router-dom";
import { cn } from "@/lib/utils";

const nav = [
  { to: "/benchmark", label: "Benchmark" },
  { to: "/playground", label: "Playground" },
  { to: "/approaches", label: "Approaches" },
  { to: "/eval-dataset", label: "Eval dataset" },
  { to: "/traces", label: "Traces" },
] as const;

export function Layout({ children }: { children: ReactNode }) {
  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      <aside className="flex w-56 flex-col border-r border-slate-800 bg-slate-900/80">
        <div className="border-b border-slate-800 px-4 py-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
            Databricks
          </p>
          <p className="text-lg font-semibold text-white">AgentBench</p>
        </div>
        <nav className="flex flex-1 flex-col gap-1 p-3">
          {nav.map(({ to, label }) => (
            <NavLink
              key={to}
              to={to}
              className={({ isActive }) =>
                cn(
                  "rounded-lg px-3 py-2 text-sm font-medium transition-colors",
                  isActive
                    ? "bg-indigo-600 text-white"
                    : "text-slate-400 hover:bg-slate-800 hover:text-white",
                )
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="border-b border-slate-800 bg-slate-900/40 px-8 py-4 backdrop-blur">
          <h1 className="text-xl font-semibold tracking-tight text-white">
            AgentBench
          </h1>
          <p className="text-sm text-slate-400">
            Agentic AI benchmarking on Databricks
          </p>
        </header>
        <main className="flex-1 overflow-auto p-8">{children}</main>
      </div>
    </div>
  );
}

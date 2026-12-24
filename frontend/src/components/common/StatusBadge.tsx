import React from "react";

type StatusTone = "safe" | "warn" | "danger" | "neutral" | "info";

const TONE_MAP: Record<StatusTone, string> = {
  safe: "bg-emerald-500/15 text-emerald-300 border-emerald-500/35",
  warn: "bg-amber-500/15 text-amber-300 border-amber-500/35",
  danger: "bg-red-500/15 text-red-300 border-red-500/35",
  info: "bg-cyan-500/15 text-cyan-300 border-cyan-500/35",
  neutral: "bg-slate-700/40 text-slate-300 border-slate-600/50",
};

const DOT_MAP: Record<StatusTone, string> = {
  safe: "bg-emerald-400",
  warn: "bg-amber-400",
  danger: "bg-red-400",
  info: "bg-cyan-400",
  neutral: "bg-slate-400",
};

export const StatusBadge: React.FC<{
  label: string;
  tone?: StatusTone;
}> = ({ label, tone = "neutral" }) => (
  <span
    className={`inline-flex items-center gap-1.5 px-2 py-0.5 text-[11px] font-mono uppercase tracking-wider border rounded-sm ${TONE_MAP[tone]}`}
  >
    <span className={`w-1.5 h-1.5 rounded-full ${DOT_MAP[tone]}`} />
    {label}
  </span>
);

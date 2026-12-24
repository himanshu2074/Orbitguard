import React from "react";
import { useNavigate } from "react-router-dom";
import { ArrowLeft, Layers } from "lucide-react";

interface ModulePlaceholderProps {
  title: string;
  phaseLabel: string;
  description: string;
}

export const ModuleShell: React.FC<ModulePlaceholderProps> = ({
  title,
  phaseLabel,
  description,
}) => {
  const navigate = useNavigate();

  return (
    <div className="mc-panel rounded-sm p-6">
      <div className="flex items-center justify-between pb-3 mb-4 mc-panel-header">
        <div>
          <span className="text-[11px] font-mono uppercase tracking-widest text-cyan-400">
            {phaseLabel}
          </span>
          <h1 className="font-display text-2xl font-bold text-white mt-0.5">{title}</h1>
        </div>
        <Layers className="w-5 h-5 text-cyan-400" />
      </div>
      <p className="text-sm text-slate-300 max-w-2xl">{description}</p>
      <button
        type="button"
        onClick={() => navigate("/overview")}
        className="mt-5 inline-flex items-center gap-2 px-3 py-1.5 text-xs font-mono uppercase tracking-wider border border-cyan-500/40 bg-cyan-500/10 text-cyan-200 rounded-sm hover:bg-cyan-500/20 transition"
      >
        <ArrowLeft className="w-3.5 h-3.5" />
        Return to Mission Overview
      </button>
    </div>
  );
};

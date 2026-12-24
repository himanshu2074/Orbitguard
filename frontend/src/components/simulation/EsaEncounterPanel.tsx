import React, { useEffect, useState } from "react";
import { AlertTriangle, Crosshair } from "lucide-react";
import { apiClient } from "../../services/api";
import { EsaEncounterResponse } from "../../types/system";

export const EsaEncounterPanel: React.FC<{ eventUid: string }> = ({ eventUid }) => {
  const [data, setData] = useState<EsaEncounterResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    apiClient
      .getEsaEncounter(eventUid)
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load ESA encounter");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [eventUid]);

  if (loading) {
    return (
      <div className="mc-panel p-4 rounded-sm text-xs font-mono text-slate-400">
        Loading ESA local RTN encounter geometry for {eventUid}...
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="mc-panel p-4 rounded-sm border-red-500/40 text-xs text-red-300 flex items-center gap-2">
        <AlertTriangle className="w-4 h-4 shrink-0" />
        <span>{error ?? "Encounter geometry unavailable."}</span>
      </div>
    );
  }

  const latest = data.cdms[data.cdms.length - 1] ?? {};
  const r = Number(latest.relative_position_r ?? 0);
  const t = Number(latest.relative_position_t ?? 0);
  const n = Number(latest.relative_position_n ?? 0);
  const maxAbs = Math.max(100, Math.abs(r), Math.abs(t), Math.abs(n));
  const px = 110 + (t / maxAbs) * 85;
  const py = 110 - (r / maxAbs) * 85;

  return (
    <div className="mc-panel rounded-sm p-4 space-y-3">
      <div className="flex items-center justify-between border-b border-slate-800 pb-2">
        <div className="flex items-center gap-2">
          <Crosshair className="w-4 h-4 text-amber-400" />
          <span className="text-xs font-mono uppercase tracking-wider text-amber-300">
            ESA Historical Encounter View — {data.event_uid}
          </span>
        </div>
        <span className="text-[10px] font-mono px-2 py-0.5 rounded-sm bg-amber-500/15 text-amber-200 border border-amber-500/35">
          {data.frame}
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
        <div className="md:col-span-5 flex justify-center">
          <svg
            viewBox="0 0 220 220"
            className="w-48 h-48 bg-[#04070d] border border-slate-800 rounded-sm"
            aria-label="ESA RTN encounter cross-section"
          >
            <line x1="110" y1="10" x2="110" y2="210" stroke="#1e293b" strokeDasharray="3 3" />
            <line x1="10" y1="110" x2="210" y2="110" stroke="#1e293b" strokeDasharray="3 3" />
            <circle cx="110" cy="110" r="6" fill="#22d3ee" />
            <circle cx={px} cy={py} r="5" fill="#f59e0b" />
            <line x1="110" y1="110" x2={px} y2={py} stroke="#ef4444" strokeWidth="1.5" />
            <text x="116" y="20" fill="#64748b" fontSize="9" fontFamily="monospace">
              +R (Radial)
            </text>
            <text x="150" y="105" fill="#64748b" fontSize="9" fontFamily="monospace">
              +T (In-Track)
            </text>
          </svg>
        </div>
        <div className="md:col-span-7 space-y-2 text-xs font-mono">
          <div className="grid grid-cols-2 gap-2">
            <div className="bg-slate-950/70 border border-slate-800 p-2 rounded-sm">
              <div className="text-[10px] text-slate-400">Latest Miss Distance</div>
              <div className="text-sm text-white">{Number(latest.miss_distance ?? 0).toFixed(1)} m</div>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 p-2 rounded-sm">
              <div className="text-[10px] text-slate-400">Relative Speed</div>
              <div className="text-sm text-white">{Number(latest.relative_speed ?? 0).toFixed(1)} m/s</div>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 p-2 rounded-sm">
              <div className="text-[10px] text-slate-400">RTN Offset (m)</div>
              <div className="text-[11px] text-cyan-300">
                [{r.toFixed(0)}, {t.toFixed(0)}, {n.toFixed(0)}]
              </div>
            </div>
            <div className="bg-slate-950/70 border border-slate-800 p-2 rounded-sm">
              <div className="text-[10px] text-slate-400">Latest CDM Risk (log10)</div>
              <div className="text-sm text-amber-300">{Number(latest.risk ?? -30).toFixed(3)}</div>
            </div>
          </div>
          <p className="text-[11px] font-sans text-slate-400 leading-relaxed">{data.disclaimer}</p>
        </div>
      </div>
    </div>
  );
};

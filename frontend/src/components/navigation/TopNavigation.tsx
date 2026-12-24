import React, { useState } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  Bell,
  Compass,
  Cpu,
  Globe2,
  Home,
  Menu,
  Orbit,
  Radar,
  Settings,
  ShieldAlert,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { useMission } from "../../contexts/MissionContext";
import { StatusBadge } from "../common/StatusBadge";

const NAV_ITEMS = [
  { to: "/", label: "Home", icon: Home, end: true },
  { to: "/overview", label: "Mission Overview", icon: Activity, end: false },
  { to: "/simulation", label: "Orbital Simulation", icon: Globe2, end: false },
  { to: "/collisions", label: "Collision Monitoring", icon: Radar, end: false },
  { to: "/predictions", label: "AI Predictions", icon: Cpu, end: false },
  { to: "/manoeuvres", label: "Manoeuvre Planner", icon: Compass, end: false },
  { to: "/performance", label: "Model Performance", icon: SlidersHorizontal, end: false },
];

export const TopNavigation: React.FC = () => {
  const { health, selectedScenarioId, activeModel } = useMission();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);

  const backendOnline = Boolean(health?.backend_online);
  const simReady = Boolean(health?.simulation_engine_ready);
  const recentCount = health?.recent_activity.length ?? 0;

  return (
    <header className="sticky top-0 z-40 bg-[#050912]/95 backdrop-blur-md border-b border-cyan-500/20">
      <div className="max-w-[1600px] mx-auto px-4 h-14 flex items-center justify-between gap-3">
        {/* Wordmark */}
        <NavLink to="/" className="flex items-center gap-2.5 shrink-0 group">
          <div className="w-7 h-7 rounded-sm bg-cyan-500/15 border border-cyan-400/40 flex items-center justify-center text-cyan-300 group-hover:bg-cyan-500/25 transition">
            <Orbit className="w-4 h-4" />
          </div>
          <div className="leading-none">
            <span className="font-display text-sm font-bold tracking-[0.14em] text-white uppercase">
              OrbitalGuard <span className="text-cyan-400">AI</span>
            </span>
            <span className="block text-[9px] font-mono text-slate-400 tracking-widest uppercase mt-0.5">
              Flight Dynamics Console
            </span>
          </div>
        </NavLink>

        {/* Single-row desktop horizontal navigation */}
        <nav
          aria-label="Primary Navigation"
          className="hidden xl:flex items-center gap-1 overflow-x-auto"
        >
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                `inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-sm border transition whitespace-nowrap ${
                  isActive
                    ? "bg-cyan-500/15 text-cyan-200 border-cyan-400/50 shadow-[0_0_12px_rgba(34,211,238,0.12)]"
                    : "text-slate-300 border-transparent hover:text-white hover:bg-slate-800/70"
                }`
              }
            >
              <Icon className="w-3.5 h-3.5 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        {/* Operational Status + Controls */}
        <div className="flex items-center gap-2 shrink-0">
          <div className="hidden md:flex items-center gap-2">
            <StatusBadge
              label={backendOnline ? "API Online" : "API Offline"}
              tone={backendOnline ? "safe" : "danger"}
            />
            <StatusBadge
              label={simReady ? "Sim Ready" : "Sim Standby"}
              tone={simReady ? "info" : "warn"}
            />
          </div>

          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setNotifOpen((prev) => !prev);
                setSettingsOpen(false);
              }}
              aria-label="Mission Notifications"
              className="relative p-1.5 rounded-sm border border-slate-700/70 bg-slate-900/80 text-slate-300 hover:text-cyan-300 hover:border-cyan-500/40 transition"
            >
              <Bell className="w-4 h-4" />
              {recentCount > 0 && (
                <span className="absolute -top-1 -right-1 w-4 h-4 rounded-full bg-cyan-500 text-[#04070d] text-[9px] font-mono font-bold flex items-center justify-center">
                  {Math.min(recentCount, 9)}
                </span>
              )}
            </button>

            {notifOpen && (
              <div className="absolute right-0 mt-2 w-80 mc-panel rounded-sm p-3 shadow-2xl z-50">
                <div className="flex items-center justify-between pb-2 mb-2 mc-panel-header">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-cyan-300">
                    Telemetry Notices
                  </span>
                  <button
                    type="button"
                    onClick={() => setNotifOpen(false)}
                    className="text-slate-400 hover:text-white"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
                <div className="space-y-2 max-h-60 overflow-y-auto">
                  {(health?.recent_activity ?? []).slice(0, 5).map((item) => (
                    <div
                      key={item.id}
                      className="text-xs border border-slate-800 bg-slate-950/60 p-2 rounded-sm"
                    >
                      <div className="font-mono text-[10px] text-cyan-400">{item.action_type}</div>
                      <div className="text-slate-200 mt-0.5">{item.summary}</div>
                    </div>
                  ))}
                  {recentCount === 0 && (
                    <p className="text-xs text-slate-400">No recent mission events recorded.</p>
                  )}
                </div>
              </div>
            )}
          </div>

          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setSettingsOpen((prev) => !prev);
                setNotifOpen(false);
              }}
              aria-label="Mission Settings"
              className="p-1.5 rounded-sm border border-slate-700/70 bg-slate-900/80 text-slate-300 hover:text-cyan-300 hover:border-cyan-500/40 transition"
            >
              <Settings className="w-4 h-4" />
            </button>

            {settingsOpen && (
              <div className="absolute right-0 mt-2 w-72 mc-panel rounded-sm p-3 shadow-2xl z-50 text-xs">
                <div className="flex items-center justify-between pb-2 mb-2 mc-panel-header">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-cyan-300">
                    Console Configuration
                  </span>
                  <button
                    type="button"
                    onClick={() => setSettingsOpen(false)}
                    className="text-slate-400 hover:text-white"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
                <dl className="space-y-2 font-mono text-[11px]">
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Schema Version</dt>
                    <dd className="text-cyan-300">{health?.feature_schema_version ?? "esa_cdm_v1"}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Active Scenario</dt>
                    <dd className="text-slate-200 truncate max-w-[140px]">{selectedScenarioId}</dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-slate-400">Preferred Model</dt>
                    <dd className="text-slate-200 uppercase">{activeModel}</dd>
                  </div>
                  <div className="pt-2 border-t border-slate-800 text-[10px] text-slate-400 font-sans flex items-start gap-1.5">
                    <ShieldAlert className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                    <span>
                      Prototype thresholds: Mod ≥ -6.0, High ≥ -5.0, Crit ≥ -4.0 (log10 ESA CDM risk).
                    </span>
                  </div>
                </dl>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-label="Toggle Menu"
            className="xl:hidden p-1.5 rounded-sm border border-slate-700/70 bg-slate-900/80 text-slate-200"
          >
            {mobileOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Compact responsive navigation drawer for smaller viewports */}
      {mobileOpen && (
        <nav
          aria-label="Mobile Navigation"
          className="xl:hidden border-t border-cyan-500/15 bg-[#060b16] px-4 py-2 grid grid-cols-2 sm:grid-cols-4 gap-1.5"
        >
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-2 px-3 py-2 text-xs font-medium rounded-sm border transition ${
                  isActive
                    ? "bg-cyan-500/15 text-cyan-200 border-cyan-400/50"
                    : "text-slate-300 border-slate-800/80 hover:bg-slate-800/70"
                }`
              }
            >
              <Icon className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">{label}</span>
            </NavLink>
          ))}
        </nav>
      )}
    </header>
  );
};

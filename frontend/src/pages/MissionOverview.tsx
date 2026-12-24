

import React from "react";
import { useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  Compass,
  Cpu,
  Database,
  Globe2,
  Radar,
  RefreshCw,
  Server,
  ShieldAlert,
  Orbit,
  ArrowUpRight,
} from "lucide-react";
import { useMission } from "../contexts/MissionContext";
import { StatusBadge } from "../components/common/StatusBadge";

type MetricCardProps = {
  label: string;
  value: React.ReactNode;
  description: string;
  icon: React.ComponentType<{ className?: string }>;
  accent?: "cyan" | "amber" | "blue" | "green";
};

const accentStyles = {
  cyan: {
    icon: "text-cyan-400",
    border: "hover:border-cyan-400/40",
    glow: "group-hover:shadow-cyan-500/10",
  },
  amber: {
    icon: "text-amber-400",
    border: "hover:border-amber-400/40",
    glow: "group-hover:shadow-amber-500/10",
  },
  blue: {
    icon: "text-blue-400",
    border: "hover:border-blue-400/40",
    glow: "group-hover:shadow-blue-500/10",
  },
  green: {
    icon: "text-emerald-400",
    border: "hover:border-emerald-400/40",
    glow: "group-hover:shadow-emerald-500/10",
  },
};

const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  description,
  icon: Icon,
  accent = "cyan",
}) => {
  const style = accentStyles[accent];

  return (
    <div
      className={`mc-card mc-panel group relative overflow-hidden rounded-sm p-4 transition-all duration-300 ${style.border} ${style.glow}`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-[10px] font-mono uppercase tracking-[0.14em] text-slate-400">
            {label}
          </p>
          <div className="mt-3 font-display text-2xl font-semibold tracking-tight text-white break-words">
            {value}
          </div>
        </div>

        <div className="rounded-sm border border-white/10 bg-white/[0.04] p-2">
          <Icon className={`h-4 w-4 ${style.icon}`} />
        </div>
      </div>

      <p className="mt-3 text-[10px] font-mono text-slate-500">
        {description}
      </p>

      <div className="absolute bottom-0 left-0 h-px w-0 bg-cyan-400/70 transition-all duration-500 group-hover:w-full" />
    </div>
  );
};

function formatBytes(bytes: number): string {
  if (!bytes) return "0 B";

  const mb = bytes / (1024 * 1024);

  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(2)} GB`;
  }

  return `${mb.toFixed(1)} MB`;
}

export const MissionOverview: React.FC = () => {
  const {
    health,
    loading,
    error,
    selectedEventId,
    selectedScenarioId,
    activeModel,
    refreshHealth,
  } = useMission();

  const navigate = useNavigate();

  const modelsAvailable = health
    ? [
        health.models.xgboost_available ? "XGBoost" : null,
        health.models.lstm_available ? "LSTM" : null,
        health.models.transformer_available ? "Transformer" : null,
      ].filter(Boolean)
    : [];

  const datasetVerified = Boolean(
    health?.dataset.train_csv_available &&
      health?.dataset.test_csv_available
  );

  const readiness = [
    {
      label: "Backend API",
      detail: health?.app_version
        ? `Version ${health.app_version}`
        : "Backend connectivity",
      ready: Boolean(health?.backend_online),
      status: health?.backend_online ? "Online" : "Offline",
      icon: Server,
    },
    {
      label: "ML Model Registry",
      detail: `Active model: ${activeModel}`,
      ready: modelsAvailable.length > 0,
      status:
        modelsAvailable.length > 0
          ? `${modelsAvailable.length} Ready`
          : "Untrained",
      icon: Cpu,
    },
    {
      label: "Simulation Engine",
      detail: "2-Body / J2 propagation",
      ready: Boolean(health?.simulation_engine_ready),
      status: health?.simulation_engine_ready
        ? "Nominal"
        : "Unavailable",
      icon: Globe2,
    },
    {
      label: "ESA Dataset",
      detail: health
        ? `${formatBytes(health.dataset.train_size_bytes)} + ${formatBytes(
            health.dataset.test_size_bytes
          )}`
        : "Dataset availability",
      ready: datasetVerified,
      status: datasetVerified ? "Verified" : "Missing",
      icon: Database,
    },
  ];

  const quickActions = [
    {
      title: "Orbital Simulation",
      description: "Explore 3D Earth, spacecraft, debris and orbital trajectories.",
      path: "/simulation",
      icon: Globe2,
      accent: "text-cyan-400",
    },
    {
      title: "Collision Monitoring",
      description: "Browse and investigate ESA historical conjunction events.",
      path: "/collisions",
      icon: Radar,
      accent: "text-amber-400",
    },
    {
      title: "AI Predictions",
      description: "Evaluate conjunction events using available ML models.",
      path: "/predictions",
      icon: Cpu,
      accent: "text-blue-400",
    },
    {
      title: "Manoeuvre Planner",
      description: "Explore avoidance burns and trajectory feasibility.",
      path: "/manoeuvres",
      icon: Compass,
      accent: "text-emerald-400",
    },
  ];

  return (
    <div className="animate-fade-in space-y-5">

      {/* PAGE HEADER */}
      <section className="flex flex-wrap items-center justify-between gap-4 border-b border-cyan-500/15 pb-4">
        <div>
          <div className="mb-2 flex items-center gap-2">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-400 status-pulse" />
            <p className="text-[10px] font-mono uppercase tracking-[0.22em] text-cyan-400">
              Orbital Safety Operations Center
            </p>
          </div>

          <h1 className="font-display text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Mission Overview
          </h1>

          <p className="mt-1 text-xs text-slate-400">
            System readiness, orbital intelligence and mission telemetry.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void refreshHealth()}
          disabled={loading}
          className="mc-button inline-flex items-center gap-2 rounded-sm border border-cyan-500/30 bg-cyan-500/10 px-4 py-2.5 text-[11px] font-mono uppercase tracking-wider text-cyan-200 transition-all duration-300 hover:border-cyan-400/60 hover:bg-cyan-500/20 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
          />
          {loading ? "Polling Telemetry..." : "Refresh Telemetry"}
        </button>
      </section>

      {/* BACKEND ERROR */}
      {error && (
        <div className="mc-panel flex items-start gap-3 rounded-sm border border-red-500/30 bg-red-950/20 p-4">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-red-400" />
          <div>
            <p className="text-sm font-semibold text-red-300">
              Backend Connection Unavailable
            </p>
            <p className="mt-1 font-mono text-xs text-slate-400">
              {error}
            </p>
          </div>
        </div>
      )}

      {/* SYSTEM READINESS */}
      <section className="mc-panel overflow-hidden rounded-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className="rounded-sm bg-cyan-500/10 p-2">
              <Activity className="h-4 w-4 text-cyan-400" />
            </div>
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-[0.14em] text-slate-200">
                System Readiness Telemetry
              </h2>
              <p className="mt-0.5 text-[10px] font-mono text-slate-500">
                Live subsystem status
              </p>
            </div>
          </div>

          <StatusBadge
            label={health ? health.status.toUpperCase() : "CONNECTING"}
            tone={
              health?.status === "nominal"
                ? "safe"
                : error
                  ? "danger"
                  : "warn"
            }
          />
        </div>

        <div className="grid grid-cols-1 divide-y divide-white/[0.06] sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x lg:divide-y-0">
          {readiness.map((item) => {
            const Icon = item.icon;

            return (
              <div
                key={item.label}
                className="group p-4 transition-colors duration-200 hover:bg-white/[0.025]"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                    {item.label}
                  </span>
                  <Icon className="h-4 w-4 text-slate-500 transition-colors group-hover:text-cyan-400" />
                </div>

                <div className="mt-3 flex items-center gap-2">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      item.ready
                        ? "bg-emerald-400"
                        : "bg-amber-400"
                    }`}
                  />

                  <span
                    className={`text-xs font-semibold ${
                      item.ready
                        ? "text-emerald-300"
                        : "text-amber-300"
                    }`}
                  >
                    {item.status}
                  </span>
                </div>

                <p className="mt-2 truncate text-[10px] font-mono text-slate-500">
                  {item.detail}
                </p>
              </div>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] bg-black/10 px-4 py-2">
          <span className="text-[9px] font-mono uppercase tracking-widest text-slate-500">
            Active Mission Scenario
          </span>
          <span className="max-w-full truncate text-[10px] font-mono text-cyan-300">
            {selectedScenarioId || "No scenario selected"}
          </span>
        </div>
      </section>

      {/* MISSION METRICS */}
      <section>
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-[0.15em] text-slate-200">
              Mission Metrics
            </h2>
            <p className="mt-1 text-[10px] font-mono text-slate-500">
              Dataset, simulation and model statistics
            </p>
          </div>

          <span className="text-[9px] font-mono uppercase tracking-widest text-slate-500">
            Operational Data
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
          <MetricCard
            label="ESA Train Events"
            value={
              health?.dataset.total_train_events != null
                ? health.dataset.total_train_events.toLocaleString()
                : "13,154"
            }
            description={
              health?.dataset.index_built
                ? "SQLite index active"
                : "Raw CSV / index status pending"
            }
            icon={Database}
            accent="cyan"
          />

          <MetricCard
            label="High-Risk Events"
            value={
              health?.dataset.high_risk_train_events != null
                ? health.dataset.high_risk_train_events.toLocaleString()
                : "Pending Index"
            }
            description="Prototype log10 threshold: -5.0"
            icon={ShieldAlert}
            accent="amber"
          />

          <MetricCard
            label="Simulated Scenarios"
            value={health?.metrics.simulated_scenarios_available ?? 4}
            description="Reproducible demo scenarios"
            icon={Globe2}
            accent="blue"
          />

          <MetricCard
            label="Avoidance Runs"
            value={health?.metrics.avoidance_runs_completed ?? 0}
            description="Completed avoidance simulations"
            icon={Orbit}
            accent="green"
          />

          <MetricCard
            label="Selected ESA Event"
            value={selectedEventId ?? "None selected"}
            description="Currently selected conjunction event"
            icon={Radar}
            accent="amber"
          />

          <MetricCard
            label="Loaded ML Models"
            value={
              modelsAvailable.length > 0
                ? modelsAvailable.join(", ")
                : "None trained"
            }
            description={`Schema ${health?.feature_schema_version ?? "esa_cdm_v1"}`}
            icon={Cpu}
            accent="blue"
          />
        </div>
      </section>

      {/* OPERATIONAL CONSOLES AND ACTIVITY */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">

        {/* QUICK ACTIONS */}
        <section className="mc-panel flex flex-col overflow-hidden rounded-sm xl:col-span-5">
          <div className="flex items-center gap-2.5 border-b border-white/[0.06] px-4 py-3">
            <div className="rounded-sm bg-cyan-500/10 p-2">
              <Compass className="h-4 w-4 text-cyan-400" />
            </div>
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-[0.14em] text-slate-200">
                Operational Consoles
              </h2>
              <p className="mt-0.5 text-[10px] font-mono text-slate-500">
                Mission navigation
              </p>
            </div>
          </div>

          <div className="grid flex-1 grid-cols-1 gap-2.5 p-4 sm:grid-cols-2">
            {quickActions.map((action) => {
              const Icon = action.icon;

              return (
                <button
                  key={action.path}
                  type="button"
                  onClick={() => navigate(action.path)}
                  className="mc-card group rounded-sm border border-white/[0.08] bg-[#080f1d]/80 p-3.5 text-left transition-all duration-300 hover:border-cyan-400/40 hover:bg-cyan-500/[0.06]"
                >
                  <div className="flex items-center justify-between">
                    <Icon className={`h-5 w-5 ${action.accent}`} />
                    <ArrowUpRight className="h-3.5 w-3.5 text-slate-600 transition-all duration-200 group-hover:-translate-y-0.5 group-hover:translate-x-0.5 group-hover:text-cyan-300" />
                  </div>

                  <h3 className="mt-3 text-xs font-semibold text-slate-200 transition-colors group-hover:text-cyan-200">
                    {action.title}
                  </h3>

                  <p className="mt-1.5 text-[10px] leading-relaxed text-slate-500">
                    {action.description}
                  </p>
                </button>
              );
            })}
          </div>
        </section>

        {/* MISSION ACTIVITY LOG */}
        <section className="mc-panel flex flex-col overflow-hidden rounded-sm xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] px-4 py-3">
            <div className="flex items-center gap-2.5">
              <div className="rounded-sm bg-cyan-500/10 p-2">
                <Activity className="h-4 w-4 text-cyan-400" />
              </div>
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-[0.14em] text-slate-200">
                  Mission Activity Log
                </h2>
                <p className="mt-0.5 text-[10px] font-mono text-slate-500">
                  Recent operational events
                </p>
              </div>
            </div>

            <span className="text-[10px] font-mono text-slate-500">
              {health?.metrics.activities_logged ?? 0} ENTRIES
            </span>
          </div>

          <div className="max-h-80 flex-1 divide-y divide-white/[0.05] overflow-y-auto">
            {(health?.recent_activity ?? []).map((item) => (
              <div
                key={item.id}
                className="flex items-start justify-between gap-3 px-4 py-3 transition-colors hover:bg-white/[0.02]"
              >
                <div className="min-w-0">
                  <span className="inline-block rounded-sm border border-cyan-500/20 bg-cyan-500/[0.07] px-2 py-1 text-[9px] font-mono uppercase tracking-wider text-cyan-300">
                    {item.action_type}
                  </span>

                  <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
                    {item.summary}
                  </p>
                </div>

                <span className="shrink-0 text-right text-[9px] font-mono text-slate-500">
                  {new Date(item.created_at).toLocaleString()}
                </span>
              </div>
            ))}

            {(!health || health.recent_activity.length === 0) && (
              <div className="flex min-h-40 items-center justify-center p-6 text-center">
                <div>
                  <Activity className="mx-auto mb-2 h-6 w-6 text-slate-600" />
                  <p className="text-xs font-mono text-slate-400">
                    {loading
                      ? "Loading mission activity..."
                      : "No recorded mission activity yet."}
                  </p>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* DATA PROVENANCE AND OPERATIONAL BOUNDARIES */}
      <section className="mc-panel flex items-start gap-3 rounded-sm border border-amber-500/20 p-4">
        <div className="rounded-sm bg-amber-500/10 p-2">
          <ShieldAlert className="h-4 w-4 text-amber-400" />
        </div>

        <div className="min-w-0">
          <h2 className="text-[10px] font-semibold uppercase tracking-[0.15em] text-amber-300">
            Data Provenance & Operational Boundaries
          </h2>

          <ul className="mt-2 list-disc space-y-1 pl-4 text-[10px] leading-relaxed text-slate-400">
            {(health?.disclaimers ?? [
              "ESA CDM risk is an ESA-derived log10 collision probability estimate (floored at -30.0), not an observed real-world collision outcome.",
              "Simulated 3D orbital scenarios and avoidance trajectories are decision-support prototypes clearly separated from ESA historical CDM observations.",
            ]).map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </div>
      </section>

      {/* FOOTER */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-3">
        <span className="text-[9px] font-mono uppercase tracking-widest text-slate-600">
          OrbitalGuard AI · Flight Dynamics Console
        </span>
        <span className="text-[9px] font-mono uppercase tracking-widest text-slate-600">
          Simulated Physics · Decision Support
        </span>
      </div>
    </div>
  );
};

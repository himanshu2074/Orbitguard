
import React, { useCallback, useEffect, useState } from "react";
import {
  Camera,
  Eye,
  EyeOff,
  Globe2,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Tag,
  Activity,
  Satellite,
  Crosshair,
  Gauge,
} from "lucide-react";
import { useSearchParams } from "react-router-dom";
import { StatusBadge } from "../components/common/StatusBadge";
import { EsaEncounterPanel } from "../components/simulation/EsaEncounterPanel";
import {
  OrbitalScene3D,
  SelectableObjectId,
} from "../components/simulation/OrbitalScene3D";
import { useMission } from "../contexts/MissionContext";
import { apiClient } from "../services/api";
import { ScenarioSummary, SimulationResult } from "../types/system";

const SPEED_OPTIONS = [1, 4, 10, 25];

const controlBase =
  "inline-flex items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-[11px] font-mono transition-all duration-200";

const activeControl =
  "border-cyan-400/40 bg-cyan-400/10 text-cyan-200 shadow-[0_0_14px_rgba(34,211,238,0.06)]";

const inactiveControl =
  "border-white/[0.08] bg-white/[0.025] text-slate-400 hover:border-cyan-400/25 hover:bg-cyan-400/[0.06] hover:text-slate-200";

function PanelHeading({
  icon: Icon,
  title,
  detail,
}: {
  icon: React.ElementType;
  title: string;
  detail?: string;
}) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-white/[0.07] pb-3">
      <div className="flex items-center gap-2">
        <div className="rounded-lg border border-cyan-400/20 bg-cyan-400/[0.08] p-2 text-cyan-300">
          <Icon size={15} />
        </div>
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-[0.12em] text-slate-200">
            {title}
          </h2>
          {detail && (
            <p className="mt-0.5 text-[10px] text-slate-500">{detail}</p>
          )}
        </div>
      </div>
    </div>
  );
}

function TelemetryValue({
  label,
  value,
  unit,
  accent = "text-slate-100",
}: {
  label: string;
  value: React.ReactNode;
  unit?: string;
  accent?: string;
}) {
  return (
    <div className="rounded-lg border border-white/[0.06] bg-[#071321]/75 p-3">
      <p className="text-[9px] uppercase tracking-[0.13em] text-slate-500">
        {label}
      </p>
      <p className={`mt-1.5 break-words font-mono text-sm font-semibold ${accent}`}>
        {value}
        {unit && (
          <span className="ml-1 text-[10px] font-normal text-slate-500">
            {unit}
          </span>
        )}
      </p>
    </div>
  );
}

export const OrbitalSimulation: React.FC = () => {
  const { selectedScenarioId, setSelectedScenarioId, selectedEventId } =
    useMission();

  const [searchParams] = useSearchParams();
  const esaParam = searchParams.get("esaEvent") ?? selectedEventId;

  const [scenarios, setScenarios] = useState<ScenarioSummary[]>([]);
  const [simulation, setSimulation] = useState<SimulationResult | null>(null);
  const [includeJ2, setIncludeJ2] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Playback and view state
  const [playing, setPlaying] = useState<boolean>(true);
  const [stepIndex, setStepIndex] = useState<number>(0);
  const [speedMultiplier, setSpeedMultiplier] = useState<number>(4);
  const [selectedObjectId, setSelectedObjectId] =
    useState<SelectableObjectId>("SC-TARGET");
  const [showOrbits, setShowOrbits] = useState<boolean>(true);
  const [showDebris, setShowDebris] = useState<boolean>(true);
  const [showLabels, setShowLabels] = useState<boolean>(true);
  const [showTelemetryOverlay, setShowTelemetryOverlay] =
    useState<boolean>(true);
  const [followSpacecraft, setFollowSpacecraft] = useState<boolean>(false);
  const [cameraResetSignal, setCameraResetSignal] = useState<number>(0);

  const loadScenario = useCallback(
    async (scenarioId: string, j2Flag?: boolean) => {
      setLoading(true);
      setError(null);

      try {
        const sim = await apiClient.runSimulation({
          scenario_id: scenarioId,
          include_j2: j2Flag,
        });

        setSimulation(sim);
        setIncludeJ2(sim.include_j2);
        setStepIndex(0);
        setSelectedObjectId("SC-TARGET");
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Failed to run orbital propagation"
        );
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    apiClient
      .listScenarios()
      .then((list) => {
        setScenarios(list);
      })
      .catch(() => {
        // handled by main run error if backend down
      });

    void loadScenario(selectedScenarioId);
  }, [selectedScenarioId, loadScenario]);

  // Playback timer driving simulation stepIndex smoothly
  useEffect(() => {
    if (!playing || !simulation) return;

    const total = simulation.time_seconds.length;
    if (total <= 1) return;

    const intervalMs = Math.max(40, Math.round(280 / speedMultiplier));

    const timer = window.setInterval(() => {
      setStepIndex((prev) => (prev + 1 >= total ? 0 : prev + 1));
    }, intervalMs);

    return () => window.clearInterval(timer);
  }, [playing, simulation, speedMultiplier]);

  const clampedIdx = simulation
    ? Math.max(0, Math.min(stepIndex, simulation.time_seconds.length - 1))
    : 0;

  const selectedTelemetry = (() => {
    if (!simulation) return null;

    if (selectedObjectId === "SC-TARGET") {
      const pos = simulation.spacecraft.positions_km[clampedIdx];
      const vel = simulation.spacecraft.velocities_km_s[clampedIdx];

      return {
        name: simulation.spacecraft.name,
        kind: "Active Spacecraft",
        pos,
        vel,
        elems: simulation.spacecraft.initial_elements,
      };
    }

    if (selectedObjectId === "DEB-PRIMARY") {
      const pos = simulation.primary_debris.positions_km[clampedIdx];
      const vel = simulation.primary_debris.velocities_km_s[clampedIdx];

      return {
        name: simulation.primary_debris.name,
        kind: "Primary Conjunction Debris",
        pos,
        vel,
        elems: simulation.primary_debris.initial_elements,
      };
    }

    const bg = simulation.background_debris.find(
      (b) => b.id === selectedObjectId
    );

    if (!bg) return null;

    return {
      name: bg.name,
      kind: bg.kind ?? "Catalog Debris",
      pos: bg.positions_km[clampedIdx],
      vel: bg.velocities_km_s[clampedIdx],
      elems: bg.elements,
    };
  })();

  const currentTime = simulation?.time_seconds[clampedIdx] ?? 0;
  const totalSteps = simulation?.time_seconds.length ?? 1;
  const progress = totalSteps > 1 ? (clampedIdx / (totalSteps - 1)) * 100 : 0;

  return (
    <div className="animate-fade-in space-y-5 pb-10">
      {/* Page header */}
      <section className="relative overflow-hidden rounded-2xl border border-cyan-400/15 bg-[#071426]/85 p-5 shadow-[0_12px_45px_rgba(0,0,0,0.18)] sm:p-6">
        <div className="pointer-events-none absolute -right-16 -top-24 h-64 w-64 rounded-full bg-cyan-500/[0.08] blur-3xl" />

        <div className="relative flex flex-col justify-between gap-5 xl:flex-row xl:items-center">
          <div>
            <div className="mb-2 flex items-center gap-2">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-400" />
              <span className="text-[10px] font-semibold uppercase tracking-[0.22em] text-cyan-400">
                Three.js ECI Dynamics Engine
              </span>
            </div>

            <h1 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">
              Orbital Simulation
            </h1>

            <p className="mt-2 max-w-xl text-xs leading-5 text-slate-400">
              Interactive orbital environment for spacecraft propagation,
              conjunction visualization, and telemetry inspection.
            </p>
          </div>

          <div className="relative flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-2 rounded-lg border border-white/[0.08] bg-[#050e1b]/80 px-3 py-2">
              <Globe2 size={15} className="text-cyan-300" />
              <select
                aria-label="Simulation Scenario"
                value={selectedScenarioId}
                onChange={(e) => setSelectedScenarioId(e.target.value)}
                className="max-w-[220px] bg-transparent text-xs text-slate-100 outline-none"
              >
                {(scenarios.length > 0
                  ? scenarios
                  : [
                      {
                        scenario_id: selectedScenarioId,
                        name: selectedScenarioId,
                      },
                    ]
                ).map((s) => (
                  <option
                    key={s.scenario_id}
                    value={s.scenario_id}
                    className="bg-[#081426]"
                  >
                    {s.name}
                  </option>
                ))}
              </select>
            </div>

            <button
              type="button"
              onClick={() => void loadScenario(selectedScenarioId, !includeJ2)}
              className={`${controlBase} ${
                includeJ2 ? activeControl : inactiveControl
              }`}
            >
              J2: {includeJ2 ? "ON" : "OFF"}
            </button>

            <StatusBadge label="SIMULATED_PHYSICS" tone="info" />
          </div>
        </div>
      </section>

      {error && (
        <div className="flex items-start gap-3 rounded-xl border border-red-400/20 bg-red-500/[0.07] p-4 text-sm text-red-200">
          <ShieldAlert size={17} className="mt-0.5 shrink-0 text-red-400" />
          <div>
            <p className="font-semibold">Simulation Error</p>
            <p className="mt-1 text-xs text-red-200/70">{error}</p>
          </div>
        </div>
      )}

      {/* Main simulation workspace */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* 3D viewport */}
        <section className="mc-panel overflow-hidden rounded-2xl xl:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.07] bg-[#09182a]/80 px-4 py-3">
            <div className="flex items-center gap-2.5">
              <div className="rounded-lg border border-cyan-400/20 bg-cyan-400/[0.08] p-2 text-cyan-300">
                <Globe2 size={16} />
              </div>
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-[0.13em] text-slate-200">
                  Orbital Environment
                </h2>
                <p className="mt-0.5 text-[10px] text-slate-500">
                  {simulation?.physics_model ?? "Initializing propagator"}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-[10px] font-mono">
              <span className="flex items-center gap-1.5 text-slate-400">
                <span className="h-1.5 w-1.5 rounded-full bg-red-400" />
                Original Orbit
              </span>
              <span className="flex items-center gap-1.5 text-slate-400">
                <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
                Debris Orbit
              </span>
              <span className="flex items-center gap-1.5 text-slate-400">
                <span className="h-1.5 w-1.5 rounded-full bg-cyan-300" />
                Spacecraft
              </span>
            </div>
          </div>

          <div className="simulation-viewport relative h-[420px] w-full overflow-hidden sm:h-[500px] lg:h-[560px]">
            {loading || !simulation ? (
              <div className="flex h-full flex-col items-center justify-center gap-4 bg-[#030914]">
                <div className="relative flex h-14 w-14 items-center justify-center">
                  <div className="absolute inset-0 animate-ping rounded-full border border-cyan-400/20" />
                  <div className="absolute inset-1 rounded-full border border-cyan-400/40" />
                  <Globe2 size={24} className="text-cyan-300" />
                </div>
                <div className="text-center">
                  <p className="text-xs font-semibold uppercase tracking-[0.15em] text-cyan-300">
                    Propagating Orbital Trajectories
                  </p>
                  <p className="mt-2 text-[10px] text-slate-500">
                    Computing ECI states via SciPy DOP853...
                  </p>
                </div>
              </div>
            ) : (
              <>
                <OrbitalScene3D
                  simulation={simulation}
                  stepIndex={clampedIdx}
                  selectedObjectId={selectedObjectId}
                  onSelectObject={setSelectedObjectId}
                  showOrbits={showOrbits}
                  showDebris={showDebris}
                  showLabels={showLabels}
                  followSpacecraft={followSpacecraft}
                  cameraResetSignal={cameraResetSignal}
                />

                {showTelemetryOverlay && (
                  <div className="pointer-events-none absolute left-3 top-3 max-w-[calc(100%-24px)] space-y-2 rounded-xl border border-cyan-400/20 bg-[#030a14]/85 p-3 shadow-lg backdrop-blur-md">
                    <div className="flex items-center gap-2">
                      <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-cyan-400" />
                      <span className="text-[10px] font-semibold uppercase tracking-[0.15em] text-cyan-300">
                        Live Simulation Telemetry
                      </span>
                    </div>

                    <div className="font-mono text-sm font-semibold text-white">
                      T+ {currentTime.toFixed(0)} s
                    </div>

                    <div className="text-[10px] text-slate-400">
                      Instantaneous Separation:{" "}
                      <span className="font-semibold text-slate-100">
                        {simulation.separation_km[clampedIdx]?.toFixed(2)} km
                      </span>
                    </div>

                    <div className="text-[10px] text-slate-400">
                      Predicted TCA Min Miss:{" "}
                      <span className="font-semibold text-amber-300">
                        {simulation.closest_approach.miss_distance_km.toFixed(
                          3
                        )}{" "}
                        km
                      </span>
                      <span className="ml-1 text-slate-500">
                        @ {simulation.closest_approach.tca_seconds.toFixed(0)}s
                      </span>
                    </div>
                  </div>
                )}

                <div className="pointer-events-none absolute bottom-3 right-3 rounded-lg border border-white/10 bg-[#030a14]/75 px-3 py-2 backdrop-blur-md">
                  <p className="text-[9px] uppercase tracking-widest text-slate-500">
                    Reference Frame
                  </p>
                  <p className="mt-0.5 font-mono text-xs text-cyan-200">
                    ECI / J2000
                  </p>
                </div>
              </>
            )}
          </div>

          {/* Playback controls */}
          <div className="space-y-4 border-t border-white/[0.07] bg-[#081525]/95 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setPlaying((p) => !p)}
                  className={`${controlBase} ${
                    playing ? activeControl : inactiveControl
                  }`}
                >
                  {playing ? <Pause size={14} /> : <Play size={14} />}
                  {playing ? "Pause" : "Play"}
                </button>

                <button
                  type="button"
                  onClick={() => {
                    setPlaying(false);
                    setStepIndex(0);
                  }}
                  className={`${controlBase} ${inactiveControl}`}
                >
                  <RotateCcw size={13} />
                  Reset
                </button>
              </div>

              <div className="flex items-center gap-1 rounded-lg border border-white/[0.06] bg-black/20 p-1">
                <span className="px-2 text-[9px] uppercase tracking-widest text-slate-500">
                  Speed
                </span>
                {SPEED_OPTIONS.map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    onClick={() => setSpeedMultiplier(sp)}
                    className={`rounded-md px-2.5 py-1.5 text-[10px] font-mono transition ${
                      speedMultiplier === sp
                        ? "bg-cyan-400/15 text-cyan-200"
                        : "text-slate-500 hover:text-slate-200"
                    }`}
                  >
                    {sp}x
                  </button>
                ))}
              </div>

              <div className="font-mono text-[10px] text-slate-400">
                <span className="text-cyan-300">{clampedIdx + 1}</span>
                {" / "}
                {totalSteps} STEPS
              </div>
            </div>

            <div>
              <div className="mb-2 flex items-center justify-between text-[10px] font-mono text-slate-500">
                <span>SIMULATION TIMELINE</span>
                <span>{currentTime.toFixed(1)} SEC</span>
              </div>

              <input
                aria-label="Simulation Time Slider"
                type="range"
                min={0}
                max={Math.max(0, totalSteps - 1)}
                value={clampedIdx}
                onChange={(e) => {
                  setPlaying(false);
                  setStepIndex(Number(e.target.value));
                }}
                className="w-full accent-cyan-400"
              />

              <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-white/[0.05]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-blue-400 transition-all duration-100"
                  style={{ width: `${progress}%` }}
                />
              </div>
            </div>

            {/* Visibility controls */}
            <div className="flex flex-wrap items-center gap-2 border-t border-white/[0.06] pt-3">
              <span className="mr-1 text-[9px] font-semibold uppercase tracking-widest text-slate-500">
                View Controls
              </span>

              <button
                type="button"
                onClick={() => setShowOrbits((v) => !v)}
                className={`${controlBase} ${
                  showOrbits ? activeControl : inactiveControl
                }`}
              >
                {showOrbits ? <Eye size={12} /> : <EyeOff size={12} />}
                Orbits
              </button>

              <button
                type="button"
                onClick={() => setShowDebris((v) => !v)}
                className={`${controlBase} ${
                  showDebris ? activeControl : inactiveControl
                }`}
              >
                {showDebris ? <Eye size={12} /> : <EyeOff size={12} />}
                Debris
              </button>

              <button
                type="button"
                onClick={() => setShowLabels((v) => !v)}
                className={`${controlBase} ${
                  showLabels ? activeControl : inactiveControl
                }`}
              >
                <Tag size={12} />
                Labels
              </button>

              <button
                type="button"
                onClick={() => setShowTelemetryOverlay((v) => !v)}
                className={`${controlBase} ${
                  showTelemetryOverlay ? activeControl : inactiveControl
                }`}
              >
                Overlay
              </button>

              <button
                type="button"
                onClick={() => setFollowSpacecraft((v) => !v)}
                className={`${controlBase} ${
                  followSpacecraft ? activeControl : inactiveControl
                }`}
              >
                <Crosshair size={12} />
                Follow Spacecraft
              </button>

              <button
                type="button"
                onClick={() => {
                  setFollowSpacecraft(false);
                  setCameraResetSignal((n) => n + 1);
                }}
                className={`${controlBase} ${inactiveControl}`}
              >
                <Camera size={12} />
                Reset Camera
              </button>
            </div>
          </div>
        </section>

        {/* Telemetry inspector */}
        <aside className="space-y-4 xl:col-span-4">
          <section className="mc-panel rounded-2xl p-4">
            <PanelHeading
              icon={Activity}
              title="Telemetry Inspector"
              detail="Object selection and state vectors"
            />

            <div className="mt-4">
              <p className="mb-2 text-[9px] font-semibold uppercase tracking-widest text-slate-500">
                Select Tracked Object
              </p>

              <div className="flex flex-wrap gap-1.5">
                <button
                  type="button"
                  onClick={() => setSelectedObjectId("SC-TARGET")}
                  className={`${controlBase} ${
                    selectedObjectId === "SC-TARGET"
                      ? activeControl
                      : inactiveControl
                  }`}
                >
                  <Satellite size={12} />
                  Spacecraft
                </button>

                <button
                  type="button"
                  onClick={() => setSelectedObjectId("DEB-PRIMARY")}
                  className={`${controlBase} ${
                    selectedObjectId === "DEB-PRIMARY"
                      ? "border-amber-400/40 bg-amber-400/10 text-amber-200"
                      : inactiveControl
                  }`}
                >
                  Primary Debris
                </button>

                {(simulation?.background_debris ?? []).map((bg) => (
                  <button
                    key={bg.id}
                    type="button"
                    onClick={() => setSelectedObjectId(bg.id)}
                    className={`${controlBase} ${
                      selectedObjectId === bg.id
                        ? "border-amber-400/40 bg-amber-400/10 text-amber-200"
                        : inactiveControl
                    }`}
                  >
                    {bg.id}
                  </button>
                ))}
              </div>
            </div>

            {selectedTelemetry ? (
              <div className="mt-5 space-y-4">
                <div>
                  <p className="text-[9px] uppercase tracking-widest text-slate-500">
                    Selected Object
                  </p>
                  <h3 className="mt-1 break-words text-base font-semibold text-white">
                    {selectedTelemetry.name}
                  </h3>
                  <p className="mt-1 text-[10px] text-cyan-300">
                    {selectedTelemetry.kind}
                  </p>
                </div>

                <div>
                  <div className="mb-2 flex items-center justify-between">
                    <p className="text-[9px] font-semibold uppercase tracking-widest text-slate-500">
                      Position Vector
                    </p>
                    <span className="text-[9px] font-mono text-slate-600">
                      KM
                    </span>
                  </div>

                  <div className="grid grid-cols-3 gap-2">
                    <TelemetryValue
                      label="X"
                      value={selectedTelemetry.pos[0]?.toFixed(1)}
                    />
                    <TelemetryValue
                      label="Y"
                      value={selectedTelemetry.pos[1]?.toFixed(1)}
                    />
                    <TelemetryValue
                      label="Z"
                      value={selectedTelemetry.pos[2]?.toFixed(1)}
                    />
                  </div>
                </div>

                <div>
                  <div className="mb-2 flex items-center justify-between">
                    <p className="text-[9px] font-semibold uppercase tracking-widest text-slate-500">
                      Velocity Vector
                    </p>
                    <span className="text-[9px] font-mono text-slate-600">
                      KM/S
                    </span>
                  </div>

                  <div className="grid grid-cols-3 gap-2">
                    <TelemetryValue
                      label="VX"
                      value={selectedTelemetry.vel[0]?.toFixed(3)}
                      accent="text-cyan-300"
                    />
                    <TelemetryValue
                      label="VY"
                      value={selectedTelemetry.vel[1]?.toFixed(3)}
                      accent="text-cyan-300"
                    />
                    <TelemetryValue
                      label="VZ"
                      value={selectedTelemetry.vel[2]?.toFixed(3)}
                      accent="text-cyan-300"
                    />
                  </div>
                </div>

                {selectedTelemetry.elems && (
                  <div>
                    <div className="mb-2 flex items-center justify-between">
                      <p className="text-[9px] font-semibold uppercase tracking-widest text-slate-500">
                        Orbital Elements
                      </p>
                      <span className="text-[9px] font-mono text-slate-600">
                        INITIAL STATE
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      <TelemetryValue
                        label="Semi-major Axis"
                        value={selectedTelemetry.elems.sma_km}
                        unit="km"
                      />
                      <TelemetryValue
                        label="Inclination"
                        value={selectedTelemetry.elems.inclination_deg}
                        unit="°"
                      />
                      <TelemetryValue
                        label="Eccentricity"
                        value={selectedTelemetry.elems.eccentricity}
                      />
                      <TelemetryValue
                        label="Orbital Period"
                        value={selectedTelemetry.elems.period_s}
                        unit="s"
                      />
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="mt-5 rounded-xl border border-white/[0.06] bg-white/[0.02] p-5 text-center text-xs text-slate-500">
                Select an object to inspect its telemetry.
              </div>
            )}
          </section>

          {/* Risk proxy */}
          {simulation && (
            <section className="mc-panel rounded-2xl border-amber-400/20 p-4">
              <PanelHeading
                icon={ShieldAlert}
                title="Risk Proxy"
                detail="Simulated physics screening indicator"
              />

              <div className="mt-4 flex items-center justify-between gap-2">
                <div>
                  <p className="text-[9px] uppercase tracking-widest text-slate-500">
                    Screening Level
                  </p>
                  <p className="mt-1 text-lg font-semibold text-amber-200">
                    {simulation.simulated_risk_proxy.screening_level}
                  </p>
                </div>

                <StatusBadge
                  label={simulation.simulated_risk_proxy.screening_level}
                  tone={
                    simulation.simulated_risk_proxy.screening_level ===
                      "Critical" ||
                    simulation.simulated_risk_proxy.screening_level === "High"
                      ? "danger"
                      : "warn"
                  }
                />
              </div>

              <div className="mt-4 grid grid-cols-2 gap-2">
                <TelemetryValue
                  label="Proxy Score"
                  value={simulation.simulated_risk_proxy.proxy_score}
                  accent="text-amber-200"
                />
                <TelemetryValue
                  label="Relative Speed"
                  value={simulation.closest_approach.relative_speed_km_s.toFixed(
                    2
                  )}
                  unit="km/s"
                  accent="text-amber-200"
                />
              </div>

              <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-400/10 bg-amber-400/[0.04] p-3">
                <ShieldAlert
                  size={14}
                  className="mt-0.5 shrink-0 text-amber-400"
                />
                <p className="text-[10px] leading-5 text-slate-400">
                  {simulation.simulated_risk_proxy.disclaimer}
                </p>
              </div>
            </section>
          )}

          {/* Simulation status */}
          <section className="mc-panel rounded-2xl p-4">
            <PanelHeading
              icon={Gauge}
              title="Simulation Status"
              detail="Current execution parameters"
            />

            <div className="mt-4 space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-500">Physics Model</span>
                <span className="max-w-[60%] truncate text-right text-slate-200">
                  {simulation?.physics_model ?? "—"}
                </span>
              </div>

              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-500">J2 Perturbation</span>
                <span
                  className={
                    includeJ2 ? "text-emerald-300" : "text-slate-400"
                  }
                >
                  {includeJ2 ? "Enabled" : "Disabled"}
                </span>
              </div>

              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-500">Playback</span>
                <span className={playing ? "text-cyan-300" : "text-slate-400"}>
                  {playing ? "Running" : "Paused"}
                </span>
              </div>

              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-500">Playback Speed</span>
                <span className="font-mono text-slate-200">
                  {speedMultiplier}x
                </span>
              </div>

              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-500">Current Time</span>
                <span className="font-mono text-cyan-200">
                  {currentTime.toFixed(1)} s
                </span>
              </div>
            </div>
          </section>
        </aside>
      </div>

      {/* ESA encounter panel */}
      {esaParam && <EsaEncounterPanel eventUid={esaParam} />}
    </div>
  );
};

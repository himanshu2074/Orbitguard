import React, { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  Compass,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  XCircle,
} from "lucide-react";
import { StatusBadge } from "../components/common/StatusBadge";
import { OrbitalScene3D, SelectableObjectId } from "../components/simulation/OrbitalScene3D";
import { useMission } from "../contexts/MissionContext";
import { apiClient } from "../services/api";
import {
  ManoeuvreOptimizeResult,
  ScenarioConstraints,
  ScenarioSummary,
  SimulationResult,
} from "../types/system";

export const ManoeuvrePlanner: React.FC = () => {
  const { selectedScenarioId, setSelectedScenarioId, refreshHealth } = useMission();

  const [scenarios, setScenarios] = useState<ScenarioSummary[]>([]);
  const [baselineSim, setBaselineSim] = useState<SimulationResult | null>(null);
  const [optResult, setOptResult] = useState<ManoeuvreOptimizeResult | null>(null);
  const [constraints, setConstraints] = useState<ScenarioConstraints>({
    max_dv_mps: 3.5,
    min_safe_miss_distance_km: 4.5,
    max_orbit_deviation_km: 8.0,
    min_burn_time_s: 300,
    max_burn_time_s: 2100,
  });
  const [weights, setWeights] = useState({
    risk_weight: 0.55,
    fuel_weight: 0.25,
    deviation_weight: 0.2,
  });

  const [loadingBaseline, setLoadingBaseline] = useState<boolean>(true);
  const [optimizing, setOptimizing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // 3D Playback controls
  const [playing, setPlaying] = useState<boolean>(true);
  const [stepIndex, setStepIndex] = useState<number>(0);
  const [selectedObj, setSelectedObj] = useState<SelectableObjectId>("SC-TARGET");
  const [cameraResetSignal, setCameraResetSignal] = useState<number>(0);

  const loadBaseline = useCallback(
    async (scenarioId: string, scenarioList?: ScenarioSummary[]) => {
      setLoadingBaseline(true);
      setError(null);
      setOptResult(null);
      try {
        const sim = await apiClient.runSimulation({ scenario_id: scenarioId });
        setBaselineSim(sim);
        const match = (scenarioList ?? scenarios).find((s) => s.scenario_id === scenarioId);
        setConstraints(match ? match.default_constraints : sim.default_constraints);
        setStepIndex(0);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load scenario baseline");
      } finally {
        setLoadingBaseline(false);
      }
    },
    [scenarios]
  );

  useEffect(() => {
    apiClient
      .listScenarios()
      .then((list) => {
        setScenarios(list);
        void loadBaseline(selectedScenarioId, list);
      })
      .catch(() => {
        void loadBaseline(selectedScenarioId);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedScenarioId]);

  const activeSimulation = optResult ? optResult.simulation : baselineSim;

  useEffect(() => {
    if (!playing || !activeSimulation) return;
    const total = activeSimulation.time_seconds.length;
    if (total <= 1) return;
    const timer = window.setInterval(() => {
      setStepIndex((prev) => (prev + 1 >= total ? 0 : prev + 1));
    }, 80);
    return () => window.clearInterval(timer);
  }, [playing, activeSimulation]);

  const handleOptimize = async () => {
    setOptimizing(true);
    setError(null);
    try {
      const res = await apiClient.optimizeManoeuvre({
        scenario_id: selectedScenarioId,
        constraints,
        weights,
      });
      setOptResult(res);
      setStepIndex(0);
      setPlaying(true);
      void refreshHealth();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Avoidance optimization failed");
    } finally {
      setOptimizing(false);
    }
  };

  const clampedIdx = activeSimulation
    ? Math.max(0, Math.min(stepIndex, activeSimulation.time_seconds.length - 1))
    : 0;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-cyan-500/15">
        <div>
          <p className="text-[11px] font-mono uppercase tracking-[0.2em] text-cyan-400">
            Impulsive Burn Screening & SciPy Trajectory Refinement
          </p>
          <h1 className="font-display text-2xl font-bold text-white tracking-tight mt-0.5">
            Avoidance Manoeuvre Planner
          </h1>
        </div>

        <div className="flex items-center gap-2">
          <select
            aria-label="Manoeuvre Scenario"
            value={selectedScenarioId}
            onChange={(e) => setSelectedScenarioId(e.target.value)}
            className="bg-[#08101e] border border-cyan-500/35 text-xs font-mono text-slate-100 px-3 py-1.5 rounded-sm"
          >
            {(scenarios.length > 0
              ? scenarios
              : [{ scenario_id: selectedScenarioId, name: selectedScenarioId }]
            ).map((s) => (
              <option key={s.scenario_id} value={s.scenario_id}>
                {s.name}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => void handleOptimize()}
            disabled={optimizing || loadingBaseline}
            className="inline-flex items-center gap-2 px-4 py-1.5 text-xs font-mono uppercase tracking-wider bg-emerald-400 hover:bg-emerald-300 text-[#04070d] font-semibold rounded-sm disabled:opacity-50 transition"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {optimizing ? "Optimizing Burn..." : "Optimize Manoeuvre"}
          </button>
        </div>
      </div>

      {error && (
        <div className="mc-panel border-red-500/40 bg-red-950/25 p-3 rounded-sm text-xs font-mono text-red-200">
          {error}
        </div>
      )}

      {/* Constraints & Weights Configuration */}
      <section className="mc-panel rounded-sm p-4 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 items-end text-xs font-mono">
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Max Δv (m/s)</label>
          <input
            type="number"
            step="0.1"
            min="0.05"
            max="50"
            value={constraints.max_dv_mps}
            onChange={(e) =>
              setConstraints((c) => ({ ...c, max_dv_mps: Number(e.target.value) }))
            }
            className="w-full bg-[#060b16] border border-slate-700 px-2 py-1.5 rounded-sm text-white"
          />
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Min Safe Miss (km)</label>
          <input
            type="number"
            step="0.5"
            min="0.2"
            max="100"
            value={constraints.min_safe_miss_distance_km}
            onChange={(e) =>
              setConstraints((c) => ({
                ...c,
                min_safe_miss_distance_km: Number(e.target.value),
              }))
            }
            className="w-full bg-[#060b16] border border-slate-700 px-2 py-1.5 rounded-sm text-white"
          />
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Max Orbit Dev (km)</label>
          <input
            type="number"
            step="0.5"
            min="0.2"
            max="100"
            value={constraints.max_orbit_deviation_km}
            onChange={(e) =>
              setConstraints((c) => ({
                ...c,
                max_orbit_deviation_km: Number(e.target.value),
              }))
            }
            className="w-full bg-[#060b16] border border-slate-700 px-2 py-1.5 rounded-sm text-white"
          />
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Min Burn T+ (s)</label>
          <input
            type="number"
            step="50"
            min="10"
            value={constraints.min_burn_time_s}
            onChange={(e) =>
              setConstraints((c) => ({ ...c, min_burn_time_s: Number(e.target.value) }))
            }
            className="w-full bg-[#060b16] border border-slate-700 px-2 py-1.5 rounded-sm text-white"
          />
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Max Burn T+ (s)</label>
          <input
            type="number"
            step="50"
            min="20"
            value={constraints.max_burn_time_s}
            onChange={(e) =>
              setConstraints((c) => ({ ...c, max_burn_time_s: Number(e.target.value) }))
            }
            className="w-full bg-[#060b16] border border-slate-700 px-2 py-1.5 rounded-sm text-white"
          />
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Risk Weight</label>
          <input
            type="number"
            step="0.05"
            min="0"
            max="1"
            value={weights.risk_weight}
            onChange={(e) => setWeights((w) => ({ ...w, risk_weight: Number(e.target.value) }))}
            className="w-full bg-[#060b16] border border-slate-700 px-2 py-1.5 rounded-sm text-cyan-300"
          />
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Fuel Weight</label>
          <input
            type="number"
            step="0.05"
            min="0"
            max="1"
            value={weights.fuel_weight}
            onChange={(e) => setWeights((w) => ({ ...w, fuel_weight: Number(e.target.value) }))}
            className="w-full bg-[#060b16] border border-slate-700 px-2 py-1.5 rounded-sm text-cyan-300"
          />
        </div>
        <div>
          <label className="block text-[10px] text-slate-400 mb-1">Deviation Weight</label>
          <input
            type="number"
            step="0.05"
            min="0"
            max="1"
            value={weights.deviation_weight}
            onChange={(e) =>
              setWeights((w) => ({ ...w, deviation_weight: Number(e.target.value) }))
            }
            className="w-full bg-[#060b16] border border-slate-700 px-2 py-1.5 rounded-sm text-cyan-300"
          />
        </div>
      </section>

      {/* Explicit Feasibility Status Banner */}
      {optResult && (
        <section
          className={`mc-panel rounded-sm p-4 border ${
            optResult.feasibility_status === "INFEASIBLE"
              ? "border-red-500/50 bg-red-950/20"
              : "border-emerald-500/40 bg-emerald-950/15"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              {optResult.feasibility_status === "INFEASIBLE" ? (
                <XCircle className="w-5 h-5 text-red-400" />
              ) : (
                <CheckCircle2 className="w-5 h-5 text-emerald-400" />
              )}
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-sm font-bold text-white">
                    {optResult.selected_manoeuvre.direction_label}
                  </span>
                  <StatusBadge
                    label={optResult.feasibility_status}
                    tone={optResult.feasibility_status === "INFEASIBLE" ? "danger" : "safe"}
                  />
                </div>
                <p className="text-xs text-slate-300 mt-0.5 font-mono">
                  {optResult.infeasibility_reason
                    ? optResult.infeasibility_reason
                    : `Burn @ T+${optResult.selected_manoeuvre.burn_time_s}s | Δv = ${optResult.selected_manoeuvre.dv_mps.toFixed(
                        3
                      )} m/s | RTN = [${optResult.selected_manoeuvre.dv_rtn_mps.join(", ")}] m/s`}
                </p>
              </div>
            </div>

            <span className="text-[11px] font-mono text-slate-400">
              {optResult.total_candidates_evaluated} candidates screened + SciPy Nelder-Mead
            </span>
          </div>
        </section>
      )}

      {/* 3D Trajectory Comparison + Comparison Table */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 mc-panel rounded-sm overflow-hidden flex flex-col">
          <div className="px-4 py-2 mc-panel-header flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Compass className="w-4 h-4 text-emerald-400" />
              <span className="text-xs font-mono uppercase tracking-wider text-slate-200">
                Original vs Optimized Trajectory (3D)
              </span>
            </div>
            <div className="flex items-center gap-3 text-[11px] font-mono">
              <span className="text-red-400">● Original</span>
              <span className="text-amber-400">● Debris</span>
              <span className="text-emerald-400">● Optimized</span>
            </div>
          </div>

          <div className="relative h-[420px] w-full">
            {loadingBaseline || !activeSimulation ? (
              <div className="h-full flex items-center justify-center text-xs font-mono text-cyan-300">
                Loading baseline trajectory...
              </div>
            ) : (
              <OrbitalScene3D
                simulation={activeSimulation}
                stepIndex={clampedIdx}
                optimizedPositionsKm={optResult ? optResult.optimized_positions_km : null}
                burnPositionKm={optResult ? optResult.selected_manoeuvre.burn_position_km : null}
                selectedObjectId={selectedObj}
                onSelectObject={setSelectedObj}
                showOrbits
                showDebris
                showLabels
                followSpacecraft={false}
                cameraResetSignal={cameraResetSignal}
              />
            )}
          </div>

          <div className="p-3 border-t border-cyan-500/15 bg-[#070c16] flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setPlaying((p) => !p)}
              className="inline-flex items-center gap-1.5 px-3 py-1 text-xs font-mono uppercase bg-cyan-500/15 border border-cyan-400/50 text-cyan-200 rounded-sm"
            >
              {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {playing ? "Pause" : "Play"}
            </button>
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                setStepIndex(0);
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-mono uppercase bg-slate-900 border border-slate-700 text-slate-200 rounded-sm"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset
            </button>
            <input
              aria-label="Manoeuvre Playback Slider"
              type="range"
              min={0}
              max={Math.max(0, (activeSimulation?.time_seconds.length ?? 1) - 1)}
              value={clampedIdx}
              onChange={(e) => {
                setPlaying(false);
                setStepIndex(Number(e.target.value));
              }}
              className="flex-1 min-w-[140px] accent-emerald-400"
            />
            <button
              type="button"
              onClick={() => setCameraResetSignal((n) => n + 1)}
              className="px-2.5 py-1 text-[11px] font-mono border border-slate-700 bg-slate-900 text-slate-300 rounded-sm"
            >
              Reset View
            </button>
          </div>
        </div>

        {/* Comparison & Constraint Table */}
        <div className="lg:col-span-5 space-y-4">
          <section className="mc-panel rounded-sm overflow-hidden">
            <div className="px-4 py-2.5 mc-panel-header">
              <h2 className="text-xs font-mono uppercase tracking-wider text-cyan-300">
                Original vs Optimized Comparison
              </h2>
            </div>
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#070c16] text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 px-3">Metric</th>
                  <th className="py-2 px-3">Original</th>
                  <th className="py-2 px-3">Optimized</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                <tr>
                  <td className="py-2.5 px-3 text-slate-300">Closest Approach</td>
                  <td className="py-2.5 px-3 text-red-300">
                    {baselineSim
                      ? `${baselineSim.closest_approach.miss_distance_km.toFixed(4)} km`
                      : "--"}
                  </td>
                  <td className="py-2.5 px-3 text-emerald-300 font-semibold">
                    {optResult
                      ? `${optResult.comparison.optimized_miss_distance_km.toFixed(4)} km`
                      : "Pending run"}
                  </td>
                </tr>
                <tr>
                  <td className="py-2.5 px-3 text-slate-300">Required Δv</td>
                  <td className="py-2.5 px-3 text-slate-400">0 m/s</td>
                  <td className="py-2.5 px-3 text-cyan-300 font-semibold">
                    {optResult ? `${optResult.comparison.delta_v_mps.toFixed(4)} m/s` : "--"}
                  </td>
                </tr>
                <tr>
                  <td className="py-2.5 px-3 text-slate-300">Orbit Deviation (RMS)</td>
                  <td className="py-2.5 px-3 text-slate-400">Baseline</td>
                  <td className="py-2.5 px-3 text-slate-200">
                    {optResult
                      ? `${optResult.comparison.orbit_deviation_km.toFixed(3)} km (Δa=${optResult.comparison.delta_sma_km.toFixed(3)} km)`
                      : "--"}
                  </td>
                </tr>
                <tr>
                  <td className="py-2.5 px-3 text-slate-300">Simulation Status</td>
                  <td className="py-2.5 px-3 text-slate-400">Baseline</td>
                  <td className="py-2.5 px-3">
                    {optResult ? (
                      <StatusBadge
                        label={optResult.comparison.status_label}
                        tone={optResult.constraints_satisfied ? "safe" : "danger"}
                      />
                    ) : (
                      <StatusBadge label="Baseline" tone="neutral" />
                    )}
                  </td>
                </tr>
              </tbody>
            </table>
          </section>

          {optResult && (
            <section className="mc-panel rounded-sm p-3.5 space-y-2">
              <div className="text-xs font-mono uppercase tracking-wider text-slate-300 pb-1.5 border-b border-slate-800">
                Constraint Verification
              </div>
              <div className="space-y-1.5 text-xs font-mono">
                {Object.entries(optResult.constraint_evaluation.checks).map(([key, chk]) => (
                  <div
                    key={key}
                    className="flex items-center justify-between bg-slate-950/70 px-2.5 py-1.5 border border-slate-800 rounded-sm"
                  >
                    <span className="text-slate-300">{key}</span>
                    <div className="flex items-center gap-2">
                      <span className="text-slate-400">
                        {chk.actual} / {chk.limit} {chk.unit}
                      </span>
                      <StatusBadge
                        label={chk.satisfied ? "PASS" : "VIOLATED"}
                        tone={chk.satisfied ? "safe" : "danger"}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}

          <div className="mc-panel rounded-sm p-3 border-amber-500/25 flex items-start gap-2 text-[11px] text-slate-400">
            <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <span>
              Decision-support simulation prototype only — NOT an operational flight-safety system.
              Minimizing geometric miss distance alone does not establish real-world operational safety.
            </span>
          </div>
        </div>
      </div>

      {/* Candidate Screening Summary */}
      {optResult && (
        <section className="mc-panel rounded-sm overflow-hidden">
          <div className="px-4 py-2.5 mc-panel-header flex items-center justify-between">
            <span className="text-xs font-mono uppercase tracking-wider text-slate-200">
              Top Screened Impulsive Manoeuvre Candidates
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-[#070c16] text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 px-3">ID</th>
                  <th className="py-2 px-3">Direction (RTN)</th>
                  <th className="py-2 px-3">Burn T+ (s)</th>
                  <th className="py-2 px-3">Δv (m/s)</th>
                  <th className="py-2 px-3">Miss Dist (km)</th>
                  <th className="py-2 px-3">Orbit Dev (km)</th>
                  <th className="py-2 px-3">Objective</th>
                  <th className="py-2 px-3">Feasible</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {optResult.candidate_summary.map((c) => (
                  <tr key={c.candidate_id} className="text-slate-300">
                    <td className="py-1.5 px-3 text-cyan-300">{c.candidate_id}</td>
                    <td className="py-1.5 px-3">{c.direction_label}</td>
                    <td className="py-1.5 px-3">{c.burn_time_s}</td>
                    <td className="py-1.5 px-3">{c.dv_mps}</td>
                    <td className="py-1.5 px-3">{c.new_miss_distance_km}</td>
                    <td className="py-1.5 px-3">{c.orbit_deviation_km}</td>
                    <td className="py-1.5 px-3">{c.objective_score}</td>
                    <td className="py-1.5 px-3">
                      <StatusBadge
                        label={c.feasible ? "YES" : "NO"}
                        tone={c.feasible ? "safe" : "danger"}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};

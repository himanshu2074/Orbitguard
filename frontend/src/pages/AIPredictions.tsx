import React, { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { AlertTriangle, Cpu, Info, PlayCircle, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { StatusBadge } from "../components/common/StatusBadge";
import { useMission } from "../contexts/MissionContext";
import { apiClient } from "../services/api";
import { EventSummaryItem, PredictionResult } from "../types/system";

export const AIPredictions: React.FC = () => {
  const { selectedEventId, setSelectedEventId, activeModel, setActiveModel } = useMission();
  const [searchParams] = useSearchParams();
  const initialEvent = searchParams.get("event") ?? selectedEventId ?? "train_0";

  const [eventUid, setEventUid] = useState<string>(initialEvent);
  const [sampleEvents, setSampleEvents] = useState<EventSummaryItem[]>([]);
  const [horizonDays, setHorizonDays] = useState<number>(2.0);
  const [modelsInfo, setModelsInfo] = useState<
    Array<{
      model_name: "xgboost" | "lstm" | "transformer";
      available: boolean;
      active_version: string | null;
    }>
  >([]);

  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiClient
      .listModels()
      .then((res) => setModelsInfo(res.models))
      .catch(() => {});
    apiClient
      .listEvents({ page: 1, page_size: 25, eligible_h2_only: true, sort_by: "final_risk", sort_dir: "desc" })
      .then((res) => {
        setSampleEvents(res.items);
        if (!searchParams.get("event") && !selectedEventId && res.items.length > 0) {
          setEventUid(res.items[0].event_uid);
        }
      })
      .catch(() => {});
  }, [searchParams, selectedEventId]);

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    setSelectedEventId(eventUid);
    try {
      const res = await apiClient.predictEvent({
        event_uid: eventUid.trim(),
        model_name: activeModel,
        horizon_days: horizonDays,
      });
      setPrediction(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
      setPrediction(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-cyan-500/15">
        <div>
          <p className="text-[11px] font-mono uppercase tracking-[0.2em] text-cyan-400">
            Causal Conjunction Risk Forecasting
          </p>
          <h1 className="font-display text-2xl font-bold text-white tracking-tight mt-0.5">
            AI Predictions & Explainability
          </h1>
        </div>
        <StatusBadge label="ESA_CDM_V1" tone="info" />
      </div>

      {/* Controls Bar */}
      <section className="mc-panel rounded-sm p-4 grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
        <div className="md:col-span-3">
          <label className="block text-[11px] font-mono uppercase text-slate-400 mb-1">
            Model Family
          </label>
          <select
            aria-label="Model Selector"
            value={activeModel}
            onChange={(e) =>
              setActiveModel(e.target.value as "xgboost" | "lstm" | "transformer")
            }
            className="w-full bg-[#060b16] border border-slate-700 rounded-sm px-3 py-2 text-xs font-mono text-white"
          >
            {(["xgboost", "lstm", "transformer"] as const).map((m) => {
              const info = modelsInfo.find((x) => x.model_name === m);
              const label = info
                ? `${m.toUpperCase()} (${info.available ? info.active_version : "Untrained"})`
                : m.toUpperCase();
              return (
                <option key={m} value={m}>
                  {label}
                </option>
              );
            })}
          </select>
        </div>

        <div className="md:col-span-4">
          <label className="block text-[11px] font-mono uppercase text-slate-400 mb-1">
            ESA Event UID (or pick sample)
          </label>
          <div className="flex gap-1.5">
            <input
              type="text"
              value={eventUid}
              onChange={(e) => setEventUid(e.target.value)}
              placeholder="e.g. train_0 or test_0"
              className="w-36 bg-[#060b16] border border-slate-700 rounded-sm px-2.5 py-2 text-xs font-mono text-cyan-200"
            />
            <select
              aria-label="Sample Events"
              value={sampleEvents.some((e) => e.event_uid === eventUid) ? eventUid : ""}
              onChange={(e) => {
                if (e.target.value) setEventUid(e.target.value);
              }}
              className="flex-1 bg-[#060b16] border border-slate-700 rounded-sm px-2 py-2 text-xs font-mono text-slate-200"
            >
              <option value="">High-risk H=2.0d sample...</option>
              {sampleEvents.map((ev) => (
                <option key={ev.event_uid} value={ev.event_uid}>
                  {ev.event_uid} ({ev.c_object_type}, risk {ev.final_risk.toFixed(2)})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="md:col-span-3">
          <label className="block text-[11px] font-mono uppercase text-slate-400 mb-1">
            Forecast Cutoff Horizon (Days to TCA)
          </label>
          <div className="grid grid-cols-3 gap-1.5">
            {[2.0, 1.0, 0.5].map((h) => (
              <button
                key={h}
                type="button"
                onClick={() => setHorizonDays(h)}
                className={`py-2 text-xs font-mono rounded-sm border transition ${
                  horizonDays === h
                    ? "bg-cyan-500/20 border-cyan-400 text-cyan-200"
                    : "bg-[#060b16] border-slate-700 text-slate-300 hover:border-slate-500"
                }`}
              >
                H = {h}d
              </button>
            ))}
          </div>
        </div>

        <div className="md:col-span-2">
          <button
            type="button"
            onClick={() => void handlePredict()}
            disabled={loading || !eventUid.trim()}
            className="w-full inline-flex items-center justify-center gap-2 py-2 px-4 text-xs font-mono uppercase tracking-wider bg-cyan-400 hover:bg-cyan-300 text-[#04070d] font-semibold rounded-sm disabled:opacity-50 transition"
          >
            <PlayCircle className="w-4 h-4" />
            {loading ? "Scoring..." : "Predict"}
          </button>
        </div>
      </section>

      {error && (
        <div className="mc-panel border-red-500/40 bg-red-950/25 p-4 rounded-sm flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-red-400 shrink-0 mt-0.5" />
          <div className="text-xs font-mono text-red-200">{error}</div>
        </div>
      )}

      {!prediction && !error && (
        <div className="mc-panel p-8 rounded-sm text-center text-xs font-mono text-slate-400">
          Select a trained model, an ESA event UID, and a causal horizon H, then click{" "}
          <span className="text-cyan-300">Predict</span> to forecast the final observed ESA CDM risk estimate.
        </div>
      )}

      {prediction && (
        <div className="space-y-4">
          {/* Prediction Summary Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            <div className="mc-panel p-4 rounded-sm">
              <div className="text-[10px] font-mono uppercase text-slate-400">
                Predicted Risk (log10)
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-cyan-300">
                {prediction.predicted_risk.toFixed(4)}
              </div>
              <div className="mt-1">
                <StatusBadge
                  label={prediction.risk_category}
                  tone={
                    prediction.risk_category === "Critical" || prediction.risk_category === "High"
                      ? "danger"
                      : prediction.risk_category === "Moderate"
                        ? "warn"
                        : "safe"
                  }
                />
              </div>
            </div>

            <div className="mc-panel p-4 rounded-sm">
              <div className="text-[10px] font-mono uppercase text-slate-400">
                {prediction.target_label}
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">
                {prediction.actual_final_risk !== null
                  ? prediction.actual_final_risk.toFixed(4)
                  : "N/A"}
              </div>
              <div className="mt-1 text-[11px] font-mono text-slate-400">
                Error:{" "}
                {prediction.prediction_error !== null
                  ? `${prediction.prediction_error >= 0 ? "+" : ""}${prediction.prediction_error.toFixed(4)}`
                  : "Held out (test >=2d)"}
              </div>
            </div>

            <div className="mc-panel p-4 rounded-sm">
              <div className="text-[10px] font-mono uppercase text-slate-400">
                Model & Version
              </div>
              <div className="mt-1 font-mono text-sm font-semibold text-white uppercase">
                {prediction.model_name}
              </div>
              <div className="mt-1 text-[11px] font-mono text-cyan-300 truncate">
                {prediction.model_version}
              </div>
            </div>

            <div className="mc-panel p-4 rounded-sm">
              <div className="text-[10px] font-mono uppercase text-slate-400">
                Causal Input Window
              </div>
              <div className="mt-1 font-mono text-sm font-semibold text-white">
                {prediction.cdms_used} / {prediction.total_cdms_in_event} CDMs
              </div>
              <div className="mt-1 text-[10px] font-mono text-slate-400">
                {prediction.input_availability_status}
              </div>
            </div>

            <div className="mc-panel p-4 rounded-sm">
              <div className="text-[10px] font-mono uppercase text-slate-400">
                Schema & Timestamp
              </div>
              <div className="mt-1 font-mono text-xs text-emerald-300">
                {prediction.feature_schema_version}
              </div>
              <div className="mt-1 text-[10px] font-mono text-slate-400">
                {new Date(prediction.timestamp).toLocaleTimeString()}
              </div>
            </div>
          </div>

          {/* Charts: Sequential Risk Trajectory & Feature Attribution */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <section className="lg:col-span-6 mc-panel rounded-sm p-4">
              <div className="flex items-center justify-between pb-2 mb-3 mc-panel-header">
                <div className="flex items-center gap-2">
                  <Cpu className="w-4 h-4 text-cyan-400" />
                  <h2 className="text-xs font-mono uppercase tracking-wider text-slate-200">
                    Prefix Forecast Evolution vs Observed CDM Risk
                  </h2>
                </div>
                <span className="text-[10px] font-mono text-slate-400">log10 scale</span>
              </div>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={prediction.trajectory}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis
                      dataKey="time_to_tca"
                      stroke="#94a3b8"
                      fontSize={11}
                      tickFormatter={(v) => `${Number(v).toFixed(1)}d`}
                    />
                    <YAxis stroke="#94a3b8" fontSize={11} domain={[-30, 0]} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#070c16",
                        borderColor: "#1e293b",
                        fontSize: "11px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Line
                      type="monotone"
                      dataKey="predicted_final_risk"
                      name="Model Forecast (Final Risk)"
                      stroke="#22d3ee"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                    />
                    <Line
                      type="monotone"
                      dataKey="observed_cdm_risk"
                      name="Instantaneous CDM Risk"
                      stroke="#f59e0b"
                      strokeWidth={1.5}
                      strokeDasharray="4 4"
                      dot={{ r: 2 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="lg:col-span-6 mc-panel rounded-sm p-4">
              <div className="flex items-center justify-between pb-2 mb-3 mc-panel-header">
                <h2 className="text-xs font-mono uppercase tracking-wider text-slate-200">
                  Top Feature Attributions ({prediction.explainability_method})
                </h2>
              </div>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={prediction.feature_explanations}
                    layout="vertical"
                    margin={{ left: 30, right: 16 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                    <YAxis
                      type="category"
                      dataKey="feature"
                      stroke="#cbd5e1"
                      fontSize={10}
                      width={130}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#070c16",
                        borderColor: "#1e293b",
                        fontSize: "11px",
                      }}
                    />
                    <Bar dataKey="attribution" name="Attribution">
                      {prediction.feature_explanations.map((item, idx) => (
                        <Cell
                          key={idx}
                          fill={item.attribution >= 0 ? "#ef4444" : "#10b981"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          {/* Interpretability & Uncertainty Disclaimer */}
          <div className="mc-panel rounded-sm p-3.5 border-amber-500/25 flex items-start gap-2.5 text-xs text-slate-300">
            <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <div className="flex items-center gap-2 font-mono text-[11px] text-amber-300 uppercase">
                <Info className="w-3.5 h-3.5" />
                Model Output Interpretation & Limitations
              </div>
              <p className="text-slate-400">{prediction.uncertainty_note}</p>
              <p className="text-slate-400">{prediction.explainability_limitation}</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

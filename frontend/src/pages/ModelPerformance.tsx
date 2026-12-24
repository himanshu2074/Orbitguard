import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, BarChart3, Play, RefreshCw, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { StatusBadge } from "../components/common/StatusBadge";
import { useMission } from "../contexts/MissionContext";
import { apiClient } from "../services/api";
import { ModelEvaluationReport, PerformanceSummaryResponse } from "../types/system";

const MODEL_COLORS: Record<string, string> = {
  xgboost: "#22d3ee",
  lstm: "#10b981",
  transformer: "#a855f7",
};

export const ModelPerformance: React.FC = () => {
  const { refreshHealth } = useMission();
  const [summary, setSummary] = useState<PerformanceSummaryResponse | null>(null);
  const [selectedModel, setSelectedModel] = useState<"xgboost" | "lstm" | "transformer">("xgboost");
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Background training job state
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<string | null>(null);
  const [jobMessage, setJobMessage] = useState<string | null>(null);

  const loadSummary = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiClient.getPerformanceSummary();
      setSummary(data);
      const availNames = Object.keys(data.models ?? {});
      if (availNames.length > 0 && !data.models[selectedModel]) {
        setSelectedModel(availNames[0] as "xgboost" | "lstm" | "transformer");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load evaluation summary");
    } finally {
      setLoading(false);
    }
  }, [selectedModel]);

  useEffect(() => {
    void loadSummary();
  }, [loadSummary]);

  useEffect(() => {
    if (!jobId) return;
    const timer = window.setInterval(async () => {
      try {
        const st = await apiClient.getTrainingStatus(jobId);
        setJobStatus(st.status);
        setJobMessage(st.progress_message ?? st.error_message);
        if (st.status === "completed" || st.status === "failed") {
          window.clearInterval(timer);
          setJobId(null);
          if (st.status === "completed") {
            await loadSummary();
            await refreshHealth();
          }
        }
      } catch {
        window.clearInterval(timer);
      }
    }, 3000);
    return () => window.clearInterval(timer);
  }, [jobId, loadSummary, refreshHealth]);

  const handleTrainModels = async () => {
    setError(null);
    try {
      const res = await apiClient.triggerTraining(["xgboost", "lstm", "transformer"], 18);
      setJobId(res.job_id);
      setJobStatus(res.status);
      setJobMessage("Background training queued for XGBoost, LSTM, and Transformer...");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to launch training job");
    }
  };

  const modelKeys = Object.keys(summary?.models ?? {});
  const activeReport: ModelEvaluationReport | undefined = summary?.models?.[selectedModel];

  // Build horizon comparison chart data across all available models
  const horizonChartData = ["2.0", "1.0", "0.5"].map((h) => {
    const row: Record<string, string | number> = { horizon: `H = ${h}d` };
    for (const m of modelKeys) {
      const hm = summary?.models[m]?.horizon_metrics?.[h]?.metrics;
      if (hm) {
        row[`${m}_mae`] = hm.mae;
        row[`${m}_rmse`] = hm.rmse;
      }
    }
    return row;
  });

  const lossData = activeReport
    ? activeReport.loss_history.epochs.map((ep, idx) => ({
        epoch: ep,
        train_loss: activeReport.loss_history.train_loss[idx],
        val_loss: activeReport.loss_history.val_loss[idx],
      }))
    : [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-cyan-500/15">
        <div>
          <p className="text-[11px] font-mono uppercase tracking-[0.2em] text-cyan-400">
            Event-Level Validation Analytics (2.0 / 1.0 / 0.5-Day Horizons)
          </p>
          <h1 className="font-display text-2xl font-bold text-white tracking-tight mt-0.5">
            Model Performance
          </h1>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void loadSummary()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono uppercase border border-slate-700 bg-slate-900 text-slate-200 rounded-sm hover:border-cyan-500/40"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => void handleTrainModels()}
            disabled={Boolean(jobId)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-mono uppercase bg-cyan-400 hover:bg-cyan-300 text-[#04070d] font-semibold rounded-sm disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {jobId ? `Training (${jobStatus})...` : "Train Models"}
          </button>
        </div>
      </div>

      {jobMessage && (
        <div className="mc-panel border-cyan-500/40 bg-cyan-950/20 p-3 rounded-sm text-xs font-mono text-cyan-200 flex items-center justify-between">
          <span>{jobMessage}</span>
          <StatusBadge label={(jobStatus ?? "running").toUpperCase()} tone="info" />
        </div>
      )}

      {error && (
        <div className="mc-panel border-red-500/40 bg-red-950/25 p-3 rounded-sm text-xs font-mono text-red-200 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {!loading && (!summary || !summary.available || modelKeys.length === 0) && (
        <div className="mc-panel rounded-sm p-8 text-center space-y-3">
          <BarChart3 className="w-8 h-8 text-cyan-400 mx-auto" />
          <div className="text-sm font-semibold text-white">No Trained Model Evaluations Found</div>
          <p className="text-xs text-slate-400 max-w-lg mx-auto">
            {summary?.message ??
              "Models have not been trained yet. Click 'Train Models' above to run the leakage-safe XGBoost, LSTM, and Transformer pipeline."}
          </p>
        </div>
      )}

      {summary?.available && modelKeys.length > 0 && (
        <div className="space-y-4">
          {/* Event-Level Model Comparison Table */}
          <section className="mc-panel rounded-sm overflow-hidden">
            <div className="px-4 py-2.5 mc-panel-header flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-mono uppercase tracking-wider text-slate-200">
                Event-Level Validation Summary @ H = 2.0 Days (Forecasting Final Observed ESA CDM Risk Estimate)
              </span>
              <span className="text-[11px] font-mono text-slate-400">
                Val Events: {summary.evaluation_protocol?.val_event_count ?? "--"} | Schema:{" "}
                {summary.feature_schema_version}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-[#070c16] text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2.5 px-4">Model</th>
                    <th className="py-2.5 px-4">Version</th>
                    <th className="py-2.5 px-4">Events (H=2d)</th>
                    <th className="py-2.5 px-4">MAE (log10)</th>
                    <th className="py-2.5 px-4">RMSE (log10)</th>
                    <th className="py-2.5 px-4">R²</th>
                    <th className="py-2.5 px-4">AUROC (≥ -6.0)</th>
                    <th className="py-2.5 px-4">PR-AUC (≥ -6.0)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {summary.evaluation_protocol?.val_h2_persistence_baseline && (
                    <tr className="bg-slate-900/40 text-slate-400">
                      <td className="py-2 px-4">Naive Persistence (Last ≥ 2.0d CDM)</td>
                      <td className="py-2 px-4">baseline</td>
                      <td className="py-2 px-4">
                        {summary.evaluation_protocol.val_h2_persistence_baseline.count}
                      </td>
                      <td className="py-2 px-4">
                        {summary.evaluation_protocol.val_h2_persistence_baseline.mae.toFixed(4)}
                      </td>
                      <td className="py-2 px-4">
                        {summary.evaluation_protocol.val_h2_persistence_baseline.rmse.toFixed(4)}
                      </td>
                      <td className="py-2 px-4">
                        {summary.evaluation_protocol.val_h2_persistence_baseline.r2.toFixed(4)}
                      </td>
                      <td className="py-2 px-4">--</td>
                      <td className="py-2 px-4">--</td>
                    </tr>
                  )}
                  {modelKeys.map((m) => {
                    const rep = summary.models[m];
                    const pm = rep.primary_metrics;
                    const active = m === selectedModel;
                    return (
                      <tr
                        key={m}
                        onClick={() => setSelectedModel(m as "xgboost" | "lstm" | "transformer")}
                        className={`cursor-pointer transition ${
                          active ? "bg-cyan-500/15 text-white" : "hover:bg-slate-800/40 text-slate-200"
                        }`}
                      >
                        <td className="py-2.5 px-4 font-semibold uppercase text-cyan-300">{m}</td>
                        <td className="py-2.5 px-4 text-[11px] text-slate-400">{rep.model_version}</td>
                        <td className="py-2.5 px-4">{pm.count}</td>
                        <td className="py-2.5 px-4">{pm.mae.toFixed(4)}</td>
                        <td className="py-2.5 px-4">{pm.rmse.toFixed(4)}</td>
                        <td className="py-2.5 px-4">{pm.r2.toFixed(4)}</td>
                        <td className="py-2.5 px-4">
                          {pm.auroc_ge_m6 !== null ? pm.auroc_ge_m6.toFixed(4) : "--"}
                        </td>
                        <td className="py-2.5 px-4">
                          {pm.prauc_ge_m6 !== null ? pm.prauc_ge_m6.toFixed(4) : "--"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Model Detail Tabs */}
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-mono text-slate-400 mr-1">Inspect Model Diagnostics:</span>
            {modelKeys.map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setSelectedModel(m as "xgboost" | "lstm" | "transformer")}
                className={`px-3 py-1.5 text-xs font-mono uppercase rounded-sm border transition ${
                  selectedModel === m
                    ? "bg-cyan-500/20 border-cyan-400 text-cyan-200"
                    : "bg-slate-900 border-slate-700 text-slate-300"
                }`}
              >
                {m}
              </button>
            ))}
          </div>

          {activeReport && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {/* Horizon Comparison */}
              <section className="mc-panel rounded-sm p-4">
                <div className="mc-panel-header pb-2 mb-3 text-xs font-mono uppercase tracking-wider text-slate-200">
                  RMSE Across Forecast Horizons (2.0d, 1.0d, 0.5d)
                </div>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={horizonChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="horizon" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#070c16",
                          borderColor: "#1e293b",
                          fontSize: "11px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      {modelKeys.map((m) => (
                        <Bar
                          key={m}
                          dataKey={`${m}_rmse`}
                          name={`${m.toUpperCase()} RMSE`}
                          fill={MODEL_COLORS[m] ?? "#38bdf8"}
                        />
                      ))}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>

              {/* Training & Validation Loss Curve */}
              <section className="mc-panel rounded-sm p-4">
                <div className="mc-panel-header pb-2 mb-3 text-xs font-mono uppercase tracking-wider text-slate-200">
                  {selectedModel.toUpperCase()} Training vs Validation Loss ({activeReport.loss_history.metric})
                </div>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={lossData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={11} />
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
                        dataKey="train_loss"
                        name="Train RMSE"
                        stroke="#22d3ee"
                        dot={false}
                        strokeWidth={2}
                      />
                      <Line
                        type="monotone"
                        dataKey="val_loss"
                        name="Validation RMSE"
                        stroke="#f59e0b"
                        dot={false}
                        strokeWidth={2}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>

              {/* Actual vs Predicted Scatter */}
              <section className="mc-panel rounded-sm p-4">
                <div className="mc-panel-header pb-2 mb-3 text-xs font-mono uppercase tracking-wider text-slate-200">
                  {selectedModel.toUpperCase()} Actual vs Predicted (H = 2.0d Event-Level)
                </div>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis
                        type="number"
                        dataKey="actual"
                        name="Actual ESA Risk"
                        stroke="#94a3b8"
                        fontSize={11}
                        domain={[-30, 0]}
                      />
                      <YAxis
                        type="number"
                        dataKey="predicted"
                        name="Predicted Risk"
                        stroke="#94a3b8"
                        fontSize={11}
                        domain={[-30, 0]}
                      />
                      <Tooltip
                        cursor={{ strokeDasharray: "3 3" }}
                        contentStyle={{
                          backgroundColor: "#070c16",
                          borderColor: "#1e293b",
                          fontSize: "11px",
                        }}
                      />
                      <Scatter
                        name="Validation Events"
                        data={activeReport.actual_vs_predicted_h2}
                        fill={MODEL_COLORS[selectedModel] ?? "#22d3ee"}
                        fillOpacity={0.65}
                      />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </section>

              {/* Residual Distribution */}
              <section className="mc-panel rounded-sm p-4">
                <div className="mc-panel-header pb-2 mb-3 text-xs font-mono uppercase tracking-wider text-slate-200">
                  {selectedModel.toUpperCase()} Residual Distribution (Predicted − Actual)
                </div>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={activeReport.residuals_h2}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="bin_center" stroke="#94a3b8" fontSize={10} />
                      <YAxis stroke="#94a3b8" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#070c16",
                          borderColor: "#1e293b",
                          fontSize: "11px",
                        }}
                      />
                      <Bar dataKey="count" name="Event Count" fill="#38bdf8" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>
            </div>
          )}

          {/* Risk Band Breakdown + Protocol Notes */}
          {activeReport?.horizon_metrics?.["2.0"]?.risk_bands && (
            <section className="mc-panel rounded-sm overflow-hidden">
              <div className="px-4 py-2.5 mc-panel-header text-xs font-mono uppercase tracking-wider text-slate-200">
                {selectedModel.toUpperCase()} Performance Across Risk Bands (H = 2.0d)
              </div>
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-[#070c16] text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 px-4">Risk Band (log10)</th>
                    <th className="py-2 px-4">Event Count</th>
                    <th className="py-2 px-4">MAE</th>
                    <th className="py-2 px-4">RMSE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {activeReport.horizon_metrics["2.0"].risk_bands.map((rb) => (
                    <tr key={rb.band} className="text-slate-300">
                      <td className="py-2 px-4">{rb.band}</td>
                      <td className="py-2 px-4">{rb.count}</td>
                      <td className="py-2 px-4">{rb.mae !== null ? rb.mae.toFixed(4) : "--"}</td>
                      <td className="py-2 px-4">{rb.rmse !== null ? rb.rmse.toFixed(4) : "--"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          )}

          <div className="mc-panel rounded-sm p-3.5 border-amber-500/25 flex items-start gap-2 text-xs text-slate-400">
            <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <div className="font-mono text-[11px] uppercase text-amber-300">
                Evaluation Protocol & Test-Dataset Scope
              </div>
              <p>{summary.evaluation_protocol?.horizon_eligibility_rule}</p>
              <p>{summary.evaluation_protocol?.test_csv_limitation_note}</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

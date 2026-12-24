import React, { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ChevronLeft,
  ChevronRight,
  Cpu,
  Globe2,
  Radar,
  Search,
  ShieldAlert,
} from "lucide-react";
import { StatusBadge } from "../components/common/StatusBadge";
import { useMission } from "../contexts/MissionContext";
import { apiClient } from "../services/api";
import {
  EventDetailResponse,
  EventSummaryItem,
  PaginatedEventsResponse,
  RiskCategory,
} from "../types/system";

function riskTone(cat: RiskCategory): "safe" | "info" | "warn" | "danger" {
  if (cat === "Critical" || cat === "High") return "danger";
  if (cat === "Moderate") return "warn";
  return "safe";
}

export const CollisionMonitoring: React.FC = () => {
  const navigate = useNavigate();
  const { selectedEventId, setSelectedEventId } = useMission();

  const [data, setData] = useState<PaginatedEventsResponse | null>(null);
  const [detail, setDetail] = useState<EventDetailResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Query state
  const [page, setPage] = useState<number>(1);
  const [search, setSearch] = useState<string>("");
  const [partition, setPartition] = useState<"" | "train" | "test">("");
  const [objectType, setObjectType] = useState<string>("");
  const [riskCategory, setRiskCategory] = useState<"" | RiskCategory>("");
  const [eligibleH2Only, setEligibleH2Only] = useState<boolean>(false);
  const [sortBy, setSortBy] = useState<string>("final_risk");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");

  const fetchEvents = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.listEvents({
        page,
        page_size: 20,
        search: search.trim() || undefined,
        partition,
        object_type: objectType || undefined,
        risk_category: riskCategory,
        eligible_h2_only: eligibleH2Only,
        sort_by: sortBy,
        sort_dir: sortDir,
      });
      setData(res);
      if (!selectedEventId && res.items.length > 0) {
        setSelectedEventId(res.items[0].event_uid);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load ESA events");
    } finally {
      setLoading(false);
    }
  }, [
    page,
    search,
    partition,
    objectType,
    riskCategory,
    eligibleH2Only,
    sortBy,
    sortDir,
    selectedEventId,
    setSelectedEventId,
  ]);

  useEffect(() => {
    void fetchEvents();
  }, [fetchEvents]);

  useEffect(() => {
    if (!selectedEventId) return;
    let active = true;
    setDetailLoading(true);
    apiClient
      .getEventDetail(selectedEventId)
      .then((res) => {
        if (active) setDetail(res);
      })
      .catch(() => {
        if (active) setDetail(null);
      })
      .finally(() => {
        if (active) setDetailLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedEventId]);

  const handleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
    setPage(1);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-cyan-500/15">
        <div>
          <p className="text-[11px] font-mono uppercase tracking-[0.2em] text-cyan-400">
            ESA Conjunction Data Message Catalog
          </p>
          <h1 className="font-display text-2xl font-bold text-white tracking-tight mt-0.5">
            Collision Monitoring
          </h1>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono">
          <StatusBadge label="ESA_HISTORICAL_CDM" tone="info" />
          <span className="text-slate-400">
            Total Matched: {data ? data.total.toLocaleString() : "--"}
          </span>
        </div>
      </div>

      {/* Filters Bar */}
      <section className="mc-panel rounded-sm p-3 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-2.5 items-center">
        <div className="relative lg:col-span-2">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search event_uid (e.g. train_0, test_12) or type..."
            className="w-full pl-8 pr-3 py-1.5 bg-[#060b16] border border-slate-700 rounded-sm text-xs font-mono text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-400"
          />
        </div>

        <select
          aria-label="Filter Partition"
          value={partition}
          onChange={(e) => {
            setPartition(e.target.value as "" | "train" | "test");
            setPage(1);
          }}
          className="bg-[#060b16] border border-slate-700 rounded-sm px-2.5 py-1.5 text-xs font-mono text-slate-200"
        >
          <option value="">All Partitions</option>
          <option value="train">train_* (13,154)</option>
          <option value="test">test_* (2,167)</option>
        </select>

        <select
          aria-label="Filter Object Type"
          value={objectType}
          onChange={(e) => {
            setObjectType(e.target.value);
            setPage(1);
          }}
          className="bg-[#060b16] border border-slate-700 rounded-sm px-2.5 py-1.5 text-xs font-mono text-slate-200"
        >
          <option value="">All Object Types</option>
          <option value="DEBRIS">DEBRIS</option>
          <option value="UNKNOWN">UNKNOWN</option>
          <option value="PAYLOAD">PAYLOAD</option>
          <option value="ROCKET BODY">ROCKET BODY</option>
          <option value="TBA">TBA</option>
        </select>

        <select
          aria-label="Filter Risk Category"
          value={riskCategory}
          onChange={(e) => {
            setRiskCategory(e.target.value as "" | RiskCategory);
            setPage(1);
          }}
          className="bg-[#060b16] border border-slate-700 rounded-sm px-2.5 py-1.5 text-xs font-mono text-slate-200"
        >
          <option value="">All Risk Bands</option>
          <option value="Critical">Critical (≥ -4.0)</option>
          <option value="High">High [-5.0, -4.0)</option>
          <option value="Moderate">Moderate [-6.0, -5.0)</option>
          <option value="Low">Low (&lt; -6.0)</option>
        </select>

        <label className="flex items-center gap-2 text-xs font-mono text-slate-300 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={eligibleH2Only}
            onChange={(e) => {
              setEligibleH2Only(e.target.checked);
              setPage(1);
            }}
            className="accent-cyan-400"
          />
          H=2.0d Eligible Only
        </label>
      </section>

      {error && (
        <div className="mc-panel border-red-500/40 bg-red-950/20 p-3 rounded-sm text-xs font-mono text-red-300">
          {error}
        </div>
      )}

      {/* Split Layout: Paginated Event Table + Selected Event Telemetry */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <section className="xl:col-span-7 mc-panel rounded-sm overflow-hidden flex flex-col">
          <div className="px-4 py-2.5 mc-panel-header flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Radar className="w-4 h-4 text-cyan-400" />
              <span className="text-xs font-mono uppercase tracking-wider text-slate-200">
                Conjunction Events (Server-Paginated)
              </span>
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              Page {data?.page ?? page} / {data?.total_pages ?? 1}
            </span>
          </div>

          <div className="overflow-x-auto flex-1">
            <table className="w-full text-left border-collapse text-xs font-mono">
              <thead>
                <tr className="bg-[#070c16] border-b border-slate-800 text-[11px] text-slate-400 uppercase">
                  <th className="py-2.5 px-3">Event UID</th>
                  <th
                    className="py-2.5 px-3 cursor-pointer hover:text-cyan-300"
                    onClick={() => handleSort("last_time_to_tca")}
                  >
                    Last TCA (d)
                  </th>
                  <th
                    className="py-2.5 px-3 cursor-pointer hover:text-cyan-300"
                    onClick={() => handleSort("min_miss_distance")}
                  >
                    Min Miss (m)
                  </th>
                  <th
                    className="py-2.5 px-3 cursor-pointer hover:text-cyan-300"
                    onClick={() => handleSort("last_relative_speed")}
                  >
                    Rel Speed (m/s)
                  </th>
                  <th
                    className="py-2.5 px-3 cursor-pointer hover:text-cyan-300"
                    onClick={() => handleSort("final_risk")}
                  >
                    ESA Risk (log10)
                  </th>
                  <th className="py-2.5 px-3">Band</th>
                  <th className="py-2.5 px-3">Source</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {loading && (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-slate-400">
                      Querying SQLite conjunction event index...
                    </td>
                  </tr>
                )}
                {!loading &&
                  (data?.items ?? []).map((ev: EventSummaryItem) => {
                    const active = ev.event_uid === selectedEventId;
                    return (
                      <tr
                        key={ev.event_uid}
                        onClick={() => setSelectedEventId(ev.event_uid)}
                        className={`cursor-pointer transition ${
                          active
                            ? "bg-cyan-500/15 text-white"
                            : "hover:bg-slate-800/40 text-slate-300"
                        }`}
                      >
                        <td className="py-2 px-3 font-semibold text-cyan-300">{ev.event_uid}</td>
                        <td className="py-2 px-3">{ev.last_time_to_tca.toFixed(3)}</td>
                        <td className="py-2 px-3">{ev.min_miss_distance.toLocaleString()}</td>
                        <td className="py-2 px-3">{ev.last_relative_speed.toLocaleString()}</td>
                        <td className="py-2 px-3">{ev.final_risk.toFixed(3)}</td>
                        <td className="py-2 px-3">
                          <StatusBadge label={ev.risk_category} tone={riskTone(ev.risk_category)} />
                        </td>
                        <td className="py-2 px-3 text-[10px] text-slate-400">{ev.c_object_type}</td>
                      </tr>
                    );
                  })}
                {!loading && (data?.items.length ?? 0) === 0 && (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-slate-400">
                      No ESA events match the current filter criteria.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <div className="px-4 py-2.5 border-t border-slate-800 bg-[#070c16] flex items-center justify-between text-xs font-mono">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-sm border border-slate-700 text-slate-200 disabled:opacity-40 hover:border-cyan-500/50"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
              Prev
            </button>
            <span className="text-slate-400">
              Showing {data?.items.length ?? 0} of {data?.total.toLocaleString() ?? 0} events
            </span>
            <button
              type="button"
              disabled={!data || page >= data.total_pages}
              onClick={() => setPage((p) => p + 1)}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-sm border border-slate-700 text-slate-200 disabled:opacity-40 hover:border-cyan-500/50"
            >
              Next
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </section>

        {/* Event Detail Panel */}
        <section className="xl:col-span-5 mc-panel rounded-sm flex flex-col">
          <div className="px-4 py-2.5 mc-panel-header flex items-center justify-between">
            <span className="text-xs font-mono uppercase tracking-wider text-cyan-300">
              Selected Event Telemetry
            </span>
            {detail && (
              <StatusBadge
                label={detail.summary.risk_category}
                tone={riskTone(detail.summary.risk_category)}
              />
            )}
          </div>

          {detailLoading && (
            <div className="p-8 text-center text-xs font-mono text-slate-400">
              Streaming CDM history for {selectedEventId}...
            </div>
          )}

          {!detailLoading && detail && (
            <div className="p-4 space-y-4 text-xs">
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 font-mono">
                <div className="bg-slate-950/70 border border-slate-800 p-2.5 rounded-sm">
                  <div className="text-[10px] text-slate-400">Event UID</div>
                  <div className="text-cyan-300 font-semibold">{detail.summary.event_uid}</div>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 p-2.5 rounded-sm">
                  <div className="text-[10px] text-slate-400">Chaser Type</div>
                  <div className="text-white">{detail.summary.c_object_type}</div>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 p-2.5 rounded-sm">
                  <div className="text-[10px] text-slate-400">CDM Count</div>
                  <div className="text-white">{detail.summary.num_observations}</div>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 p-2.5 rounded-sm">
                  <div className="text-[10px] text-slate-400">Latest Miss (m)</div>
                  <div className="text-white">
                    {detail.summary.last_miss_distance.toLocaleString()}
                  </div>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 p-2.5 rounded-sm">
                  <div className="text-[10px] text-slate-400">Rel Speed (m/s)</div>
                  <div className="text-white">
                    {detail.summary.last_relative_speed.toLocaleString()}
                  </div>
                </div>
                <div className="bg-slate-950/70 border border-slate-800 p-2.5 rounded-sm">
                  <div className="text-[10px] text-slate-400">Latest ESA Risk</div>
                  <div className="text-amber-300 font-semibold">
                    {detail.summary.final_risk.toFixed(3)}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => navigate(`/predictions?event=${detail.summary.event_uid}`)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono uppercase bg-cyan-500/15 border border-cyan-400/50 text-cyan-200 rounded-sm hover:bg-cyan-500/25 transition"
                >
                  <Cpu className="w-3.5 h-3.5" />
                  Run AI Prediction
                </button>
                <button
                  type="button"
                  onClick={() => navigate(`/simulation?esaEvent=${detail.summary.event_uid}`)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono uppercase bg-slate-900 border border-slate-700 text-slate-200 rounded-sm hover:border-cyan-500/50 transition"
                >
                  <Globe2 className="w-3.5 h-3.5" />
                  Inspect in Simulation
                </button>
              </div>

              <div>
                <div className="text-[11px] font-mono uppercase text-slate-400 mb-1.5">
                  Chronological CDM Sequence (Toward TCA)
                </div>
                <div className="max-h-56 overflow-y-auto border border-slate-800 rounded-sm">
                  <table className="w-full text-left font-mono text-[11px]">
                    <thead className="bg-[#070c16] text-slate-400 border-b border-slate-800 sticky top-0">
                      <tr>
                        <th className="py-1.5 px-2">TCA (d)</th>
                        <th className="py-1.5 px-2">Miss (m)</th>
                        <th className="py-1.5 px-2">Mahal.</th>
                        <th className="py-1.5 px-2">Risk (log10)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {detail.observations.map((obs, idx) => (
                        <tr key={idx} className="text-slate-300">
                          <td className="py-1.5 px-2">{Number(obs.time_to_tca ?? 0).toFixed(3)}</td>
                          <td className="py-1.5 px-2">{Number(obs.miss_distance ?? 0).toFixed(0)}</td>
                          <td className="py-1.5 px-2">
                            {Number(obs.mahalanobis_distance ?? 0).toFixed(1)}
                          </td>
                          <td className="py-1.5 px-2 text-cyan-300">
                            {Number(obs.risk ?? -30).toFixed(3)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="flex items-start gap-2 text-[11px] text-slate-400 bg-slate-950/60 p-2.5 border border-slate-800 rounded-sm">
                <ShieldAlert className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                <span>
                  Prototype thresholds: Moderate ≥ {data?.thresholds.moderate ?? -6.0}, High ≥{" "}
                  {data?.thresholds.high ?? -5.0}, Critical ≥ {data?.thresholds.critical ?? -4.0} (not
                  official NASA/ESA thresholds).
                </span>
              </div>
            </div>
          )}

          {!detailLoading && !detail && (
            <div className="p-8 text-center text-xs font-mono text-slate-400">
              Select a conjunction event row to inspect its CDM history.
            </div>
          )}
        </section>
      </div>
    </div>
  );
};

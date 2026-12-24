import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { AppRoutes } from "../App";
import { MissionProvider } from "../contexts/MissionContext";

const MOCK_HEALTH = {
  status: "nominal",
  app_name: "OrbitalGuard AI",
  app_version: "0.1.0",
  feature_schema_version: "esa_cdm_v1",
  backend_online: true,
  sqlite_ready: true,
  simulation_engine_ready: true,
  dataset: {
    canonical_dir: "d:/Orbitguard/data/raw",
    train_csv_available: true,
    test_csv_available: true,
    train_size_bytes: 233600296,
    test_size_bytes: 35303060,
    index_built: true,
    total_train_events: 13154,
    total_test_events: 2167,
    high_risk_train_events: 365,
  },
  models: {
    xgboost_available: true,
    lstm_available: true,
    transformer_available: true,
    active_models: [],
  },
  metrics: {
    simulated_scenarios_available: 4,
    predictions_recorded: 2,
    avoidance_runs_completed: 1,
    activities_logged: 5,
    risk_thresholds: { moderate: -6, high: -5, critical: -4 },
  },
  recent_activity: [],
  disclaimers: ["Prototype disclaimer"],
};

describe("OrbitalGuard AI Frontend Flows", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders cinematic Home page and navigates to Mission Overview", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => MOCK_HEALTH,
      })
    );

    render(
      <MissionProvider>
        <MemoryRouter initialEntries={["/"]}>
          <AppRoutes />
        </MemoryRouter>
      </MissionProvider>
    );

    expect(screen.getByText(/Predict\. Protect\. Preserve Orbit\./i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Enter Mission Control/i }));

    expect(await screen.findByText(/System Readiness Telemetry/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Collision Monitoring/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Manoeuvre Planner/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Model Performance/i })).toBeInTheDocument();
  });

  it("surfaces explicit error banner when backend API is unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new Error("Connection refused"))
    );

    render(
      <MissionProvider>
        <MemoryRouter initialEntries={["/overview"]}>
          <AppRoutes />
        </MemoryRouter>
      </MissionProvider>
    );

    expect(await screen.findByText(/Backend Connection Unavailable/i)).toBeInTheDocument();
    expect(screen.getByText(/Connection refused/i)).toBeInTheDocument();
  });

  it("renders Model Performance empty state when no models are trained", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(async (url: string) => {
        if (url.includes("/api/performance/summary")) {
          return {
            ok: true,
            json: async () => ({
              available: false,
              message: "No model evaluation results found yet.",
              models: {},
            }),
          };
        }
        return { ok: true, json: async () => MOCK_HEALTH };
      })
    );

    render(
      <MissionProvider>
        <MemoryRouter initialEntries={["/performance"]}>
          <AppRoutes />
        </MemoryRouter>
      </MissionProvider>
    );

    expect(await screen.findByText(/No Trained Model Evaluations Found/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Train Models/i })).toBeInTheDocument();
  });
});

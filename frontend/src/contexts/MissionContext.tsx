import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiClient } from "../services/api";
import { HealthResponse } from "../types/system";

interface MissionContextValue {
  health: HealthResponse | null;
  loading: boolean;
  error: string | null;
  selectedEventId: string | null;
  selectedScenarioId: string;
  activeModel: "xgboost" | "lstm" | "transformer";
  setSelectedEventId: (id: string | null) => void;
  setSelectedScenarioId: (id: string) => void;
  setActiveModel: (model: "xgboost" | "lstm" | "transformer") => void;
  refreshHealth: () => Promise<void>;
}

const MissionContext = createContext<MissionContextValue | undefined>(undefined);

export const MissionProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>("leo_sso_conjunction_v1");
  const [activeModel, setActiveModel] = useState<"xgboost" | "lstm" | "transformer">("xgboost");

  const refreshHealth = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await apiClient.getHealth();
      setHealth(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reach OrbitalGuard backend");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  return (
    <MissionContext.Provider
      value={{
        health,
        loading,
        error,
        selectedEventId,
        selectedScenarioId,
        activeModel,
        setSelectedEventId,
        setSelectedScenarioId,
        setActiveModel,
        refreshHealth,
      }}
    >
      {children}
    </MissionContext.Provider>
  );
};

export function useMission(): MissionContextValue {
  const ctx = useContext(MissionContext);
  if (!ctx) {
    throw new Error("useMission must be used inside MissionProvider");
  }
  return ctx;
}

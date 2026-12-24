import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { ErrorBoundary } from "./components/common/ErrorBoundary";
import { AppShell } from "./components/layout/AppShell";
import { MissionProvider } from "./contexts/MissionContext";
import { AIPredictions } from "./pages/AIPredictions";
import { CollisionMonitoring } from "./pages/CollisionMonitoring";
import { Home } from "./pages/Home";
import { ManoeuvrePlanner } from "./pages/ManoeuvrePlanner";
import { MissionOverview } from "./pages/MissionOverview";
import { ModelPerformance } from "./pages/ModelPerformance";
import { OrbitalSimulation } from "./pages/OrbitalSimulation";

export const AppRoutes: React.FC = () => (
  <Routes>
    <Route path="/" element={<Home />} />
    <Route
      path="/overview"
      element={
        <AppShell>
          <MissionOverview />
        </AppShell>
      }
    />
    <Route
      path="/simulation"
      element={
        <AppShell>
          <OrbitalSimulation />
        </AppShell>
      }
    />
    <Route
      path="/collisions"
      element={
        <AppShell>
          <CollisionMonitoring />
        </AppShell>
      }
    />
    <Route
      path="/predictions"
      element={
        <AppShell>
          <AIPredictions />
        </AppShell>
      }
    />
    <Route
      path="/manoeuvres"
      element={
        <AppShell>
          <ManoeuvrePlanner />
        </AppShell>
      }
    />
    <Route
      path="/performance"
      element={
        <AppShell>
          <ModelPerformance />
        </AppShell>
      }
    />
    <Route path="*" element={<Navigate to="/" replace />} />
  </Routes>
);

export const App: React.FC = () => (
  <ErrorBoundary>
    <MissionProvider>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </MissionProvider>
  </ErrorBoundary>
);

export default App;

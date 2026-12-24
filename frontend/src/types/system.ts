export interface DatasetStatus {
  canonical_dir: string;
  train_csv_available: boolean;
  test_csv_available: boolean;
  train_size_bytes: number;
  test_size_bytes: number;
  index_built: boolean;
  total_train_events: number | null;
  total_test_events: number | null;
  high_risk_train_events: number | null;
}

export interface ModelSummaryMeta {
  model_name: string;
  model_version: string;
  feature_schema_version: string;
  horizon_days?: number;
  created_at?: string;
}

export interface ModelAvailability {
  xgboost_available: boolean;
  lstm_available: boolean;
  transformer_available: boolean;
  active_models: ModelSummaryMeta[];
}

export interface ActivityItem {
  id: number;
  action_type: string;
  summary: string;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  app_version: string;
  feature_schema_version: string;
  backend_online: boolean;
  sqlite_ready: boolean;
  simulation_engine_ready: boolean;
  dataset: DatasetStatus;
  models: ModelAvailability;
  metrics: {
    simulated_scenarios_available: number;
    predictions_recorded: number;
    avoidance_runs_completed: number;
    activities_logged: number;
    risk_thresholds: {
      moderate: number;
      high: number;
      critical: number;
    };
  };
  recent_activity: ActivityItem[];
  disclaimers: string[];
}

export type RiskCategory = "Low" | "Moderate" | "High" | "Critical";

export interface EventSummaryItem {
  event_uid: string;
  partition: "train" | "test";
  raw_event_id: number;
  mission_id: number | null;
  c_object_type: string;
  num_observations: number;
  first_time_to_tca: number;
  last_time_to_tca: number;
  min_miss_distance: number;
  last_miss_distance: number;
  last_relative_speed: number;
  final_risk: number;
  max_observed_risk: number;
  risk_category: RiskCategory;
  eligible_h2: boolean;
  eligible_h1: boolean;
  eligible_h05: boolean;
  data_source: string;
}

export interface PaginatedEventsResponse {
  items: EventSummaryItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  thresholds: { moderate: number; high: number; critical: number };
}

export interface EventDetailResponse {
  summary: EventSummaryItem;
  observations: Array<Record<string, number | string | null>>;
  disclaimers: string[];
}

export interface PredictionResult {
  event_uid: string;
  partition: "train" | "test";
  model_name: "xgboost" | "lstm" | "transformer";
  model_version: string;
  feature_schema_version: string;
  horizon_days: number;
  predicted_risk: number;
  risk_category: RiskCategory;
  actual_final_risk: number | null;
  target_label: string;
  prediction_error: number | null;
  input_availability_status: string;
  cdms_used: number;
  total_cdms_in_event: number;
  explainability_method: string;
  explainability_limitation: string;
  feature_explanations: Array<{
    feature: string;
    attribution: number;
    direction: "increases_risk" | "decreases_risk";
  }>;
  trajectory: Array<{
    step: number;
    time_to_tca: number;
    predicted_final_risk: number;
    observed_cdm_risk: number | null;
  }>;
  uncertainty_note: string;
  timestamp: string;
}

export interface ScenarioConstraints {
  max_dv_mps: number;
  min_safe_miss_distance_km: number;
  max_orbit_deviation_km: number;
  min_burn_time_s: number;
  max_burn_time_s: number;
}

export interface ScenarioSummary {
  scenario_id: string;
  scenario_version: string;
  name: string;
  description: string;
  epoch_utc: string;
  regime: string;
  spacecraft_name: string;
  primary_debris_name: string;
  include_j2: boolean;
  duration_seconds: number;
  dt_seconds: number;
  seed: number;
  default_constraints: ScenarioConstraints;
  data_source: string;
}

export interface OrbitalObjectTrack {
  id: string;
  name: string;
  kind?: string;
  positions_km: number[][];
  velocities_km_s: number[][];
  initial_elements?: Record<string, number>;
  elements?: Record<string, number>;
}

export interface SimulationResult {
  scenario_id: string;
  scenario_version: string;
  name: string;
  description: string;
  epoch_utc: string;
  regime: string;
  seed: number;
  data_source: string;
  physics_model: string;
  include_j2: boolean;
  coordinate_frame: string;
  units: { distance: string; velocity: string; time: string };
  time_seconds: number[];
  spacecraft: OrbitalObjectTrack;
  primary_debris: OrbitalObjectTrack;
  background_debris: OrbitalObjectTrack[];
  separation_km: number[];
  closest_approach: {
    tca_seconds: number;
    grid_index: number;
    miss_distance_km: number;
    relative_speed_km_s: number;
    target_position_tca_km: number[];
    debris_position_tca_km: number[];
    relative_position_rtn_km: number[];
    relative_velocity_rtn_km_s: number[];
  };
  simulated_risk_proxy: {
    proxy_score: number;
    screening_level: string;
    miss_distance_km: number;
    relative_speed_km_s: number;
    metric_type: string;
    disclaimer: string;
  };
  default_constraints: ScenarioConstraints;
}

export interface EsaEncounterResponse {
  event_uid: string;
  data_source: string;
  frame: string;
  cdms: Array<Record<string, number | string | null>>;
  disclaimer: string;
}

export interface ManoeuvreOptimizeResult {
  scenario_id: string;
  scenario_name: string;
  data_source: string;
  feasibility_status: "OPTIMAL" | "FEASIBLE" | "INFEASIBLE";
  constraints_satisfied: boolean;
  infeasibility_reason: string | null;
  constraints_used: ScenarioConstraints;
  weights_used: { risk_weight: number; fuel_weight: number; deviation_weight: number };
  constraint_evaluation: {
    all_satisfied: boolean;
    violated_constraints: string[];
    checks: Record<
      string,
      { satisfied: boolean; actual: number; limit: number; unit: string; margin: number }
    >;
  };
  selected_manoeuvre: {
    candidate_id: string;
    burn_time_s: number;
    direction_label: string;
    dv_mps: number;
    dv_rtn_mps: number[];
    dv_eci_km_s: number[];
    burn_position_km: number[];
  };
  comparison: {
    baseline_miss_distance_km: number;
    optimized_miss_distance_km: number;
    miss_distance_gain_km: number;
    baseline_tca_s: number;
    optimized_tca_s: number;
    delta_v_mps: number;
    orbit_deviation_km: number;
    delta_sma_km: number;
    baseline_proxy_score: number;
    optimized_proxy_score: number;
    status_label: string;
  };
  optimized_positions_km: number[][];
  optimized_velocities_km_s: number[][];
  optimized_closest_approach: SimulationResult["closest_approach"];
  candidate_summary: Array<{
    candidate_id: string;
    burn_time_s: number;
    direction_label: string;
    dv_mps: number;
    new_miss_distance_km: number;
    orbit_deviation_km: number;
    objective_score: number;
    feasible: boolean;
    violated_constraints: string[];
  }>;
  total_candidates_evaluated: number;
  simulation: SimulationResult;
  disclaimers: string[];
}

export interface ModelEvaluationReport {
  model_version: string;
  best_epoch?: number;
  best_iteration?: number;
  hyperparameters: Record<string, unknown>;
  loss_history: {
    metric: string;
    epochs: number[];
    train_loss: number[];
    val_loss: number[];
  };
  primary_metrics: {
    count: number;
    mae: number;
    rmse: number;
    r2: number;
    auroc_ge_m6: number | null;
    prauc_ge_m6: number | null;
    auroc_ge_m5: number | null;
  };
  horizon_metrics: Record<
    string,
    {
      horizon_days: number;
      eligibility: Record<string, number>;
      metrics: { count: number; mae: number; rmse: number; r2: number; auroc_ge_m6: number | null };
      risk_bands: Array<{ band: string; count: number; mae: number | null; rmse: number | null }>;
    }
  >;
  residuals_h2: Array<{ bin_start: number; bin_end: number; bin_center: number; count: number }>;
  actual_vs_predicted_h2: Array<{
    event_uid: string;
    actual: number;
    predicted: number;
    error: number;
  }>;
  top_feature_importance?: Array<{ feature: string; importance: number }>;
}

export interface PerformanceSummaryResponse {
  available: boolean;
  message?: string;
  generated_at?: string;
  feature_schema_version?: string;
  schema_fingerprint?: string;
  evaluation_protocol?: {
    primary_method: string;
    split_strategy: string;
    train_event_count: number;
    val_event_count: number;
    horizons_days: number[];
    horizon_eligibility_rule: string;
    test_csv_limitation_note: string;
    val_h2_persistence_baseline: { mae: number; rmse: number; r2: number; count: number };
  };
  models: Record<string, ModelEvaluationReport>;
}

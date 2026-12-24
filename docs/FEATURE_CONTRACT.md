# OrbitalGuard AI — Feature & Evaluation Contract (`esa_cdm_v1`)

## 1. Dataset Partitions & Unique Identifiers
- **Canonical paths**: `data/raw/train_data.csv` (162,634 rows, 13,154 events) and `data/raw/test_data.csv` (24,484 rows, 2,167 events).
- **Event ID overlap**: All 2,167 numeric `event_id`s in `test_data.csv` overlap with `train_data.csv`. All APIs, SQLite records, and UI views strictly use partition-prefixed UIDs (`train_<id>`, `test_<id>`).

## 2. Target & Leakage Safeguards
- **Target**: `risk` — ESA-derived $\log_{10}(\text{collision probability})$ estimate floored at `-30.0` (not an observed real-world collision outcome and not a calibrated percentage probability).
- **Excluded columns**: `risk`, `event_id`, `mission_id`, `max_risk_estimate`, `max_risk_scaling`.
- **Training-only fit isolation**: Median imputer, `[0.001, 0.999]` quantile clip bounds, `RobustScaler`, and `OneHotEncoder(handle_unknown="ignore")` for `c_object_type` are fitted exclusively on training-split events.
- **Zero/negative/extreme safety**: Heavy-tailed and signed covariance/miss-distance columns (including `c_position_covariance_det` with observed zeros and negative values down to `-8.176e+18`) undergo `signed_log1p(x) = sign(x) * log1p(|x|)` prior to imputation and scaling.

## 3. Causal Horizon Eligibility & Test-Dataset Scope
- **Horizon eligibility**: For each horizon $H \in \{2.0, 1.0, 0.5\}$ days before TCA, an event is eligible **only** if it has:
  1. At least one CDM with `time_to_tca >= H`,
  2. At least one later CDM with `time_to_tca < H`, and
  3. A valid finite **final observed ESA CDM risk estimate**.
- **Test-dataset limitation**: `test_data.csv` spans `time_to_tca` in `[2.0002, 6.9932]` days with zero rows below `2.0` days. Therefore, genuine final observed ESA CDM risk estimate evaluation at `2.0`, `1.0`, and `0.5`-day horizons is conducted via **event-grouped validation splitting on `train_data.csv`**, while `test_data.csv` is used strictly for Collision Monitoring browsing and early-horizon inference demonstrations.

## 4. Hybrid ML vs Physics Simulation Boundary
- Trained ESA risk models (`xgboost`, `lstm`, `transformer`) are invoked **only** on valid `esa_cdm_v1` Conjunction Data Message sequences.
- Simulated 3D scenarios (`SIMULATED_PHYSICS`) compute ECI/RTN two-body + J2 trajectories and report a clearly labeled `SIMULATED_PHYSICS_RISK_PROXY` (never disguised as a trained ML collision probability).

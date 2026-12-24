# OrbitalGuard AI

**Predict. Protect. Preserve Orbit.**

An AI-powered orbital safety and mission-control platform that predicts spacecraft conjunction risk from ESA Conjunction Data Messages (CDMs), simulates two-body + J2 orbital encounters in interactive 3D, and identifies fuel-efficient, constraint-verified collision avoidance manoeuvres.

---

## Core Capabilities

1. **Cinematic Entry & Mission Control Console**: Dark aerospace interface inspired by modern satellite operations consoles with single-row horizontal navigation across 7 destinations (`/`, `/overview`, `/simulation`, `/collisions`, `/predictions`, `/manoeuvres`, `/performance`).
2. **Leakage-Safe ML Risk Forecasting (`XGBoost`, `PyTorch LSTM`, `PyTorch Transformer`)**:
   - Event-grouped stratified validation at `2.0`, `1.0`, and `0.5`-day horizons before TCA.
   - Safe `signed_log1p` + training-fitted `RobustScaler` handling zeros, negative covariance determinants, and missingness blocks.
   - Versioned model bundles (`model_version` + `feature_schema_version = esa_cdm_v1`), exact TreeSHAP attributions for XGBoost, and gradient-saliency explanations for LSTM/Transformer.
3. **Interactive 3D Orbital Simulation (Three.js / React Three Fiber)**:
   - Decoupled Python SciPy `DOP853` orbital propagator (two-body + toggleable J2 perturbation + SGP4 TLE helper) in ECI/RTN `(km, s, km/s)`.
   - Procedural Earth with atmosphere shader, multi-part spacecraft model, rotating debris meshes, color-coded orbits (red original, amber debris, green optimized), TCA marker, playback controls, camera follow/reset, and local-RTN ESA encounter inspection.
4. **Autonomous Avoidance Manoeuvre Planner (`SciPy`)**:
   - Screens impulsive RTN burns across directions, magnitudes, and burn windows, followed by SciPy Nelder-Mead local refinement.
   - Explicit `OPTIMAL`, `FEASIBLE`, and `INFEASIBLE` feasibility reporting with per-constraint margins and violation diagnostics.
5. **Collision Monitoring & Model Performance**:
   - Server-paginated SQLite event index (`train_*` / `test_*` partition prefixes) over 15,321 ESA conjunction events.
   - Real saved event-level validation metrics, horizon comparisons, loss curves, residual histograms, and background model training jobs.

---

## Folder Structure

```text
OrbitalGuard-AI/
├── frontend/                  # React + TypeScript + Vite + Tailwind + Three.js/R3F + Recharts
│   ├── public/assets/         # Local hero spacecraft image
│   └── src/
│       ├── components/        # Layout, top navigation, common badges, 3D scene & ESA encounter
│       ├── contexts/          # Global mission state
│       ├── pages/             # 7 routed pages
│       ├── services/          # Typed REST API client
│       └── types/             # API TypeScript interfaces
├── backend/
│   ├── app/
│   │   ├── api/routes/        # health, events, models, predictions, simulation, manoeuvres
│   │   ├── core/              # Settings, logging, SQLite persistence
│   │   ├── data/              # Loader, validation, preprocessing, feature engineering, sequences
│   │   ├── ml/                # XGBoost, LSTM, Transformer trainers, registry, inference, evaluation
│   │   ├── simulation/        # Two-body + J2, ECI/ECEF/RTN transforms, conjunctions, scenarios
│   │   ├── optimization/      # Candidate generator, objective/constraints, SciPy optimizer
│   │   └── schemas/           # Pydantic contracts
│   ├── models/                # Versioned trained model bundles
│   ├── results/               # Saved evaluation_summary.json
│   └── tests/                 # Pytest unit & API integration tests
├── data/raw/                  # Canonical ESA CSV files (train_data.csv, test_data.csv)
├── docs/                      # FEATURE_CONTRACT.md
├── scripts/                   # train_models.py CLI
├── .env.example
├── requirements.txt
└── pytest.ini
```

---

## Setup & Local Startup

### 1. Prerequisites
- **Python 3.13+** (`python -m venv`)
- **Node.js 20+ / 22+** & `npm`
- Canonical ESA CSV files placed in `data/raw/train_data.csv` and `data/raw/test_data.csv`

### 2. Backend Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Train ML Models & Build SQLite Event Index
```powershell
.\.venv\Scripts\python.exe scripts/train_models.py --epochs 18 --seed 42
```
This builds the SQLite event index (`backend/data_store/orbitalguard.db`), trains XGBoost, PyTorch LSTM, and PyTorch Transformer, saves versioned bundles under `backend/models/`, and writes `backend/results/evaluation_summary.json`.

### 4. Start Backend API
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 5. Frontend Setup & Startup
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## Running Tests

### Backend (`pytest`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Frontend (`tsc`, `vitest`, `vite build`)
```powershell
cd frontend
npx tsc --noEmit
npm test
npm run build
```

---

## Key API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend, SQLite, dataset, model, and simulation status |
| `GET` | `/api/events` | Server-paginated, filtered, sorted ESA conjunction events |
| `GET` | `/api/events/{event_uid}` | Full chronological CDM sequence for `train_*` or `test_*` |
| `GET` | `/api/models` | Versioned model registry listing |
| `POST` | `/api/models/train` | Non-blocking background training job |
| `POST` | `/api/predictions` | Horizon-aware ML prediction + attributions + prefix trajectory |
| `GET` | `/api/simulation/scenarios` | Deterministic simulated orbital scenarios |
| `POST` | `/api/simulation/run` | Propagate two-body / J2 ECI trajectories and TCA |
| `POST` | `/api/manoeuvres/optimize` | Screen & optimize impulsive avoidance burn with feasibility status |
| `GET` | `/api/performance/summary` | Event-level validation metrics across horizons |

---

## Scientific Notes & Limitations

- **Final Observed ESA CDM Risk Estimate**: The `risk` column in the ESA dataset is an ESA-derived $\log_{10}$ collision probability estimate floored at `-30.0`, not an observed real-world collision outcome and not a calibrated percentage probability.
- **Test CSV Horizon Limitation**: `test_data.csv` contains no observations with `time_to_tca < 2.0` days (`[2.0002, 6.9932]` days), so genuine `2.0`, `1.0`, and `0.5`-day final-risk forecasting is evaluated on an event-grouped validation split of `train_data.csv`.
- **Prototype Operational Thresholds**: Risk category bands (`Moderate >= -6.0`, `High >= -5.0`, `Critical >= -4.0`) are configurable prototype display thresholds, not official NASA or ESA flight-safety thresholds.
- **Simulation vs Operational Flight Safety**: The 3D simulation and manoeuvre planner are decision-support prototypes using simulated two-body/J2 physics and are not certified for operational spacecraft flight safety.

# EPL Season Predictor 2026/27 — Machine Learning & Simulation Engine

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-EB5424.svg?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![SciPy](https://img.shields.io/badge/SciPy-1.10+-8CAAE6.svg?logo=scipy&logoColor=white)](https://scipy.org/)
[![Pytest](https://img.shields.io/badge/Tests-40%20Passed-brightgreen.svg?logo=pytest&logoColor=white)](https://pytest.org/)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF.svg?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

A production-grade sports analytics and probabilistic forecasting system for the **2026/27 English Premier League (EPL)** season. Combining a time-discounted bivariate Dixon-Coles Poisson model blended with Expected Goals (xG) and club-specific home advantage, a gradient-boosted XGBoost classifier engineered with venue-split EWMA form, finishing regression, H2H, discipline, and positional injury splits, dynamic out-of-sample ensemble/meta-learner calibration, Asian Handicap & secondary market EV scanning, and a 10,000-iteration state-aware Monte Carlo simulation engine.

Delivered alongside an interactive 10-tab Streamlit dashboard (including Fixture Difficulty Rating matrix, Club Deep-Dive profile, FPL Projections Assistant, and Calibration/Upsets analytics), automated data ingestion pipelines (Fantasy Premier League API + `football-data.co.uk`), weekly matchweek digest alerts, and scheduled CI/CD automation.

---

## Table of Contents

- [Key Highlights](#key-highlights)
- [System Architecture](#system-architecture)
- [Statistical & Machine Learning Models](#statistical--machine-learning-models)
  - [1. Time-Discounted Dixon-Coles Poisson Model with xG Blending](#1-time-discounted-dixon-coles-poisson-model-with-xg-blending)
  - [2. Multi-Class XGBoost Match Outcome Classifier](#2-multi-class-xgboost-match-outcome-classifier)
  - [3. Dynamic Ensemble Stacking, Calibration & Backtest Benchmark](#3-dynamic-ensemble-stacking-calibration--backtest-benchmark)
  - [4. State-Aware Monte Carlo Season Simulation](#4-state-aware-monte-carlo-season-simulation)
- [Feature Engineering Pipeline](#feature-engineering-pipeline)
- [Live Data Feeds & Automation](#live-data-feeds--automation)
- [Streamlit Dashboard Walkthrough](#streamlit-dashboard-walkthrough)
- [Project Directory Structure](#project-directory-structure)
- [Quickstart & Usage](#quickstart--usage)
  - [Installation](#installation)
  - [Running the Streamlit Dashboard](#running-the-streamlit-dashboard)
  - [Running the Predictive Pipelines](#running-the-predictive-pipelines)
  - [Automated Weekly Refresh](#automated-weekly-refresh)
  - [Running the Test Suite](#running-the-test-suite)
- [CI/CD & Task Scheduling](#cicd--task-scheduling)
- [License](#license)

---

## Key Highlights

- **4,330 Historical & Live Matches (12 Seasons)**: Trained on comprehensive match statistics from 2015/16 through the live 2026/27 campaign (updated through Gameweek 15).
- **Team-Specific xG-Blended Dixon-Coles**: Blends continuous Expected Goals ($w_{\text{xG}} = 0.40$) and regularized club-specific home advantage offsets ($\gamma \cdot \exp(\delta_i)$) into Poisson likelihood optimization while preserving exact integer low-score adjustments.
- **63-Feature Rich Match Signals**: Combines dynamic Elo, squad valuations & transfers, 10-match rolling xG/SOT/corners/fouls/cards, EWMA recent form, finishing deltas ($\text{Goals} - \text{xG}$), 6-match home/away venue splits, H2H history, fixture congestion, and position-aware Attack/Defense injuries.
- **Multi-Spell Managerial Database**: Historical registry covering 234 verified managerial appointments across 35 clubs (2012–2026) to accurately model the "new manager bounce" across historical backtesting.
- **Dynamic Stacking, Calibration & Secondary Markets**: Jointly fits $(w_{\text{DC}}, T)$ and a 5-fold CV multinomial `StackedMetaLearner` out-of-sample on `2025/26` ($w_{\text{DC}} = 0.4266$, $T = 1.4029$), deriving `Over/Under 2.5%`, `BTTS%`, Clean Sheet %, and Asian Handicap (`AHh`) `+EV` market edges.
- **Live-State Post-GW Initialization**: Seamlessly incorporates completed 2026/27 results, running 10,000 vectorized Monte Carlo iterations from live standings with dynamic in-simulation Elo, EWMA, venue splits, and H2H buffers.
- **Automated Weekly Feeds, Digest & FPL Assistant**: Syncs live fixtures, all-20-club injuries/suspensions/ineligibility (`injuries_mock.csv`), 407 active FPL player projections (`fpl_players.csv`), upcoming bookmaker odds (`upcoming_odds.csv`), and weekly digest alerts (`output/weekly_digest.md`).

---

## System Architecture

```
                                  LIVE & HISTORICAL DATA FEEDS
                    ┌───────────────────────────┬───────────────────────────┐
                    │  football-data.co.uk API  │   Official FPL REST API   │
                    │  (Match stats, E0, Odds)  │ (Fixtures, Injuries, FPL) │
                    └─────────────┬─────────────┴─────────────┬─────────────┘
                                  │                           │
                                  ▼                           ▼
                     [data/raw/historical/*.csv]   [data/raw/injuries_mock.csv]
                     [data/raw/upcoming_odds.csv]  [data/raw/fpl_players.csv]
                                  │                           │
                                  └─────────────┬─────────────┘
                                                │
                                                ▼
                                    FEATURE ENGINEERING ENGINE
                                (src/feature_engineering.py)
                    ┌───────────────────────────────────────────────────────┐
                    │ • Dynamic Elo with MOV Multiplier & Seasonal Mean-Rev │
                    │ • 10-Match Rolling xG, xGA, SOT, Corners, Fouls, Cards│
                    │ • EWMA Form, Finishing Deltas & 6-Match Venue Splits  │
                    │ • H2H History, Manager Tenures & Transfer Impact      │
                    │ • Congestion Rest Days & Positional Attack/Def Injury │
                    └───────────────────────────┬───────────────────────────┘
                                                │
                                                ▼
                                    HYBRID MODELING ENSEMBLE
                    ┌───────────────────────────┴───────────────────────────┐
                    ▼                                                       ▼
        DIXON-COLES POISSON                                      XGBOOST CLASSIFIER
       (src/models.py: DixonColesModel)                        (src/models.py: XGBoostPredictor)
  • Time discounting (phi = 0.0012)                       • 63 match-level engineered features
  • xG Blending (w_xg = 0.40)                             • Tree gradient boosting
  • Club-specific HFA offsets + rho                       • Calibrated multiclass probabilities
                    │                                                       │
                    └───────────────────────────┬───────────────────────────┘
                                                │
                                                ▼
                        DYNAMIC ENSEMBLE STACKING & CALIBRATION
                       (L-BFGS-B dc_weight/T + StackedMetaLearner)
                                                │
                                                ▼
                                 STATE-AWARE MONTE CARLO SIMULATOR
                                    (src/pipeline_v2.py: 10,000 Runs)
                    ┌───────────────────────────────────────────────────────┐
                    │ • Seeded with completed fixtures (Points, GD, GF, GA) │
                    │ • Dynamic circular buffers for rolling team form      │
                    │ • In-season Elo adjustments per simulated match       │
                    └───────────────────────────┬───────────────────────────┘
                                                │
                         ┌──────────────────────┴──────────────────────┐
                         ▼                                             ▼
               PREDICTION ARTIFACTS                           INTERACTIVE STREAMLIT APP
         • output/predictions.csv                            (app.py: 10 Dedicated Tabs)
         • output/final_table_projection.csv           • Standings, Distributions & FDR
         • output/calibration_params.json              • Match Predictions & +EV Scanner
         • output/evaluation_report.md                 • FPL Assistant & Club Profiles
         • output/weekly_digest.md                     • Calibration, Upsets & Sandbox
```

---

## Statistical & Machine Learning Models

### 1. Time-Discounted Dixon-Coles Poisson Model with xG Blending

Standard Poisson models assume independence between home and away goals and treat goals scored five years ago equally to those scored yesterday. The implemented Dixon-Coles framework directly resolves both limitations:

$$\lambda_k = \alpha_i \cdot \beta_j \cdot \gamma \cdot \exp(\delta_i), \quad \mu_k = \alpha_j \cdot \beta_i$$

Where:
- $\alpha_i$ is the attacking strength of the home team.
- $\beta_j$ is the defensive vulnerability of the away team.
- $\gamma$ is the global home field advantage parameter and $\delta_i$ is the L2-regularized club-specific home advantage offset ($\sum_i \delta_i = 0$).
- $\lambda_k, \mu_k$ represent the expected goals for the home and away sides.

#### Low-Scoreline Correlation ($\rho$)
To adjust for the structural undercounting of low-scoring draws ($0\text{--}0$) and overcounting of $1\text{--}0, 0\text{--}1, 1\text{--}1$ scorelines, an adjustment factor $\tau_{\lambda, \mu}(x, y)$ is applied:

$$\tau_{\lambda, \mu}(x, y) = \begin{cases} 
1 - \lambda \mu \rho & \text{for } x = 0, y = 0 \\
1 + \lambda \rho & \text{for } x = 0, y = 1 \\
1 + \mu \rho & \text{for } x = 1, y = 0 \\
1 - \rho & \text{for } x = 1, y = 1 \\
1 & \text{otherwise}
\end{cases}$$

#### Time-Decay Weighting
Historical matches are discounted using an exponential weighting function:

$$w(t_k) = \exp(-\phi \cdot (t_{\text{current}} - t_k))$$

With $\phi = 0.0012$, corresponding to an empirical half-life of $\approx 577$ days (~1.5 seasons).

#### Continuous Expected Goals (xG) Blending
Rather than estimating attack and defense parameters strictly from integer goal tallies—which are vulnerable to finishing variance and goalkeeper hot-streaks—the objective function optimizes over blended goal expectations:

$$y_{i, \text{blend}} = (1 - w_{\text{xG}}) \cdot \text{FTHG}_i + w_{\text{xG}} \cdot \text{HxG}_i$$

Setting $w_{\text{xG}} = 0.40$ yields the lowest out-of-sample log-loss across validation seasons. Attack and defense parameters are identified under the constraint $\frac{1}{N} \sum_{i=1}^{N} \alpha_i = 1$ via L-BFGS-B optimization (`ftol=1e-7, gtol=1e-4`).

---

### 2. Multi-Class XGBoost Match Outcome Classifier

The XGBoost classifier operates on **63 pre-match engineered features** across 7 signal groups to predict discrete outcome probabilities $(P_{\text{Home}}, P_{\text{Draw}}, P_{\text{Away}})$:

| Feature Group | Features Included | Source / Methodology |
|:---|:---|:---|
| **Elo, Value & Transfers** | `EloDiff`, `Home/AwaySquadValPercentile`, `Home/AwayTransferImpact`, `Home/AwayNetSpend`, `Home/AwayNewManager`, `Home/AwayPromoted` | Dynamic Elo, Summer 2026 valuations, net spend & 180-day manager window |
| **10-Match Rolling Attack & Defense** | `Home/AwayRollingGoalsScored`, `GoalsConceded`, `Points`, `XG`, `XGA`, `SOTFor`, `SOTAgainst` | Calibrated xG & `football-data.co.uk` match statistics |
| **Discipline & Set-Piece Pressure** | `Home/AwayRollingCornersFor`, `CornersAgainst`, `Fouls`, `YellowCards`, `RedCards` | Pre-match rolling match-control & discipline trends |
| **EWMA Form & Finishing Regression** | `Home/AwayEWMAXG`, `EWMAXGA`, `EWMAPoints`, `FinishingDelta`, `DefendingDelta` | Exponentially decayed form ($\alpha = 0.82$) + goals minus xG deltas |
| **6-Match Venue-Split Form** | `HomeSplitRollingXG/XGA/Points`, `AwaySplitRollingXG/XGA/Points` | Home-only form for home club; away-only form for traveling club |
| **Head-to-Head Matchups** | `HomeH2HPoints`, `HomeH2HGoalDiff` | Rolling 6-meeting stylistic & H2H record between the two clubs |
| **Congestion & Positional Injuries** | `Home/AwayCongested`, `DaysSinceLast`, `Availability`, `AttackAvailability`, `DefenseAvailability` | Midweek European/cup rest days + FPL Attack vs. Defense absence splits |

---

### 3. Dynamic Ensemble Stacking, Calibration & Backtest Benchmark

To prevent overconfidence and balance Poisson vs. tree predictions dynamically, ensemble weights and calibration are fitted strictly out-of-sample on the prior completed validation season (`2025/26`, $n = 380$):

1. **Joint $(w_{\text{DC}}, T)$ Optimization**: `fit_ensemble_and_temperature` optimizes both Dixon-Coles blend weight and log-odds temperature $T$ via `L-BFGS-B`. On `2025/26`, this selected $w_{\text{DC}} = 0.4266, T = 1.4029$, reducing validation log-loss from **1.0409** to **1.0316**.
2. **Stacked Multinomial Meta-Learner**: `StackedMetaLearner` applies 5-fold cross-validated L2 multinomial logistic regression over Dixon-Coles `ScoreMatrix` features (`ExpGoals`, `P(0-0)`, `Over2.5%`, `BTTS%`), XGBoost probabilities, and `EloDiff`, activating automatically when it outperforms the scalar blend in out-of-fold CV.
3. **2024/25 Walk-Forward Ablation Summary** (`output/evaluation_report.md`):

| Configuration | Log-Loss | Brier Score | Accuracy |
|:---|:---:|:---:|:---:|
| **Baseline (v1 Model)** | 1.0367 | 0.2077 | 46.58% |
| **Upgraded Calibrated Ensemble (All ON)** | 1.0067 | 0.2004 | **54.47%** |
| **Stacked Logistic Meta-Learner ON** | **0.9980** | **0.1985** | 53.68% |
| *Betting Market Implied Odds (Benchmark)* | *0.9706* | *0.1930* | *54.21%* |

---

### 4. State-Aware Monte Carlo Season Simulation

The Monte Carlo simulation engine (`src/pipeline_v2.py`) simulates the remainder of the 2026/27 campaign across **10,000 independent stochastic runs**:

1. **State Initialization**: Automatically loads completed fixtures from `data/raw/fixtures_raw.csv`. Each simulation begins with the true current league table (actual points, goal differences, goals scored, and records).
2. **In-Season Dynamic Elo Adjustments**: When a simulated fixture finishes, both teams' Elo ratings shift dynamically based on the simulated margin of victory:
   $$K_{\text{adj}} = K \cdot (1 + 0.5 \cdot \max(0, |\Delta \text{Goals}| - 1))$$
3. **Circular State & Form Buffers**: Using `SimulationFeatureState`, teams maintain dynamic 10-match rolling stats, exponentially weighted (EWMA) form, 6-match home/away venue splits, and 6-match H2H history buffers updated after every simulated fixture.
4. **Tiebreakers**: Applies official Premier League ranking rules: Points $\rightarrow$ Goal Difference $\rightarrow$ Goals Scored $\rightarrow$ Head-to-Head Record.
5. **Output Aggregation**: Tracks finishing position frequencies, expected points ($\mathbb{E}[\text{Pts}]$), championship odds, UEFA Champions League / Europa League qualification odds, and relegation probabilities.

---

## Feature Engineering Pipeline

### Dynamic Elo Rating System
- Initialized from historical match results dating back to 2015.
- Inter-season regression to the mean:
  $$R_{\text{new}} = (1 - c) \cdot R_{\text{old}} + c \cdot \mu_{\text{league}}, \quad c = 0.30$$
- Promoted teams enter with a calibrated baseline Elo ($R_{\text{promoted}} = 1420$) blended with early-season results over their opening 10 matches.

### Unbiased Historical Shots-to-xG Formula
Prior to the wide availability of tracking-data xG in older seasons (2015–2020), an empirically fitted formulation is applied:

$$\text{xG}_{\text{est}} = 0.25 \cdot \text{HST} + 0.04 \cdot \max(0, \text{HS} - \text{HST})$$

Validation against modern tracking data confirms an average of **1.568 HxG** estimated vs. **1.566 HxG** actual ($r = 0.692$).

### Multi-Spell Managerial Tenure Database
- Located at `data/raw/historical_managers.csv` covering **234 managerial spells** across 35 clubs.
- Tracks multi-spell managers (e.g., David Moyes, Roy Hodgson, Eddie Howe) using bisection time search.
- Computes `NewManager` binary flag (active for 180 days post-appointment) and tenure in days.

---

## Live Data Feeds & Automation

The system integrates real-time automated data collection via `scripts/weekly_refresh.py`:

```bash
# Sync live FPL fixtures, results, and injuries, then update forecasts
python scripts/weekly_refresh.py
```

1. **FPL REST API Ingestion**:
   - `https://fantasy.premierleague.com/api/fixtures/`: Retrieves kickoff times, completed match scores, and gameweek statuses.
   - `https://fantasy.premierleague.com/api/bootstrap-static/`: Extracts live injuries, suspensions, next-game ineligibility (`Status`, `Chance%`, `News`), and return dates across all 20 clubs (`data/raw/injuries_mock.csv`, 80 records), plus active player xGI/minutes data (`data/raw/fpl_players.csv`, 407 players).
2. **`football-data.co.uk` & Odds Ingestion**:
   - Downloads `E0.csv` for detailed matchday statistics (shots, shots on target, xG, corners, fouls, yellow/red cards, and closing odds) and `fixtures.csv` (optionally supplemented by `THE_ODDS_API_KEY`) into `data/raw/upcoming_odds.csv` for 1X2, Over/Under 2.5, and Asian Handicap (`AHh`) market-edge scanning.
3. **Automated Snapshots & Weekly Digest**:
   - Archives weekly trajectories in `output/standings_history.csv` and `output/predictions_history.csv`, and generates `output/weekly_digest.md` via `scripts/generate_weekly_digest.py` (with optional `DISCORD_WEBHOOK_URL` webhook delivery).

---

## Streamlit Dashboard Walkthrough

Launch the web app locally with:

```bash
streamlit run app.py
```

The application provides a 10-tab analytical workspace:

| Tab | Name | Capabilities & Features |
|:---:|:---|:---|
| **1** | **Standings (Live & Projected)** | Toggle between Projected Table, Actual Live Standings, and Live vs. Projected Delta, with one-click CSV export and glassmorphic Title/Top 4/Relegation KPI cards. |
| **2** | **Standing Distributions** | Interactive violin and box plots showing point distributions and 1st–20th position probabilities across 10,000 simulations. |
| **3** | **Match Predictions** | Fixture explorer for all 380 matches with filtered CSV export, `Over/Under 2.5%`, `BTTS%`, Clean Sheet %, Asian Handicap (`AHh`) fair odds, `+EV` Market Value Scanner, and rich driver explanations. |
| **4** | **Club Profile & FDR** | 20-club Fixture Difficulty Rating (FDR) matrix over upcoming Gameweeks plus club deep-dive (Elo trajectory, 10-match rolling `xG` vs `xGA`, active injuries, and Top 4 / survival PPG targets). |
| **5** | **Head-to-Head Simulator** | Custom matchup analyzer. Generates a 6x6 bivariate Poisson scoreline probability heatmap and win/draw/loss distributions for any two clubs. |
| **6** | **FPL Assistant** | Syncs FPL `bootstrap-static` player xGI/minutes shares with team `ExpGoals` and Clean Sheet % to rank next-Gameweek `Proj_xPts`, captaincy picks, and `<10%` TSB differentials. |
| **7** | **Squad Transfers & Signings** | Summer 2026/27 transfer expenditure analysis, net spend rankings, and squad market valuation percentiles. |
| **8** | **Narrative Insights** | Natural language matchday analysis, highlighting title race pressure, over/under-performing teams, and relegation scrap dynamics. |
| **9** | **Model Calibration & Accuracy** | Empirical reliability curves, Brier/log-loss tracking, `TitleWin%`/`Top4%`/`Relegated%` trajectories, Biggest Upsets vs. Model feed, and Per-Club Predictability Leaderboard. |
| **10** | **What-If Sandbox** | Interactive counterfactual sandbox. Adjust positional injuries (`Forward`/`Midfielder`/`Defender`/`Goalkeeper`), managerial appointments, and run real-time Monte Carlo re-simulations. |

---

## Project Directory Structure

```text
EPL-Season-Predictor/
├── .github/
│   └── workflows/
│       ├── ci.yml                     # Continuous integration test runner (Pytest on 3.12 & 3.14)
│       └── weekly_refresh.yml         # Scheduled Tuesday cron for data sync and simulation
├── assets/
│   └── dashboard_preview.png          # Dashboard preview illustration
├── data/
│   ├── processed/
│   │   ├── final_elos.csv             # Computed pre-match and current Elo ratings
│   │   ├── historical_results.csv     # Cleaned 2015–2027 match results database
│   │   ├── matches_with_features.csv  # 4,330 matches with 63 XGBoost features (79 total columns)
│   │   └── unplayed_fixtures.csv      # Remaining 2026/27 fixtures schedule
│   └── raw/
│       ├── historical/                # Historical E0.csv files (2015/16 - 2026/27)
│       ├── fixtures_raw.csv           # 2026/27 fixture schedule and completed results
│       ├── fpl_players.csv            # Active FPL player stats (407 players) for xPts assistant
│       ├── historical_managers.csv    # 234 historical manager spells (2012–2026)
│       ├── injuries_mock.csv          # Live 20-club FPL injuries, suspensions & unavailability (80 records)
│       ├── managers.csv               # Current active 2026/27 manager records
│       ├── premier-league.ics         # Official fixture calendar feed
│       ├── squad_values.csv           # Squad market valuations
│       ├── transfers.csv              # Summer 2026 transfer window net spend & impact
│       └── upcoming_odds.csv          # Live bookmaker 1X2, Over/Under 2.5 & Asian Handicap odds
├── output/
│   ├── calibration_params.json        # Dynamic dc_weight, temperature (T) & StackedMetaLearner weights
│   ├── evaluation_report.csv          # Backtesting evaluation metrics table
│   ├── evaluation_report.md           # Comparative backtesting markdown report
│   ├── final_table_projection.csv     # Monte Carlo 10k final simulated standings & odds
│   ├── predictions.csv                # Calibrated 1X2, O2.5%, BTTS%, CS%, AHh & +EV edges
│   ├── predictions_history.csv        # Historical match predictions archive
│   ├── standings_history.csv          # Weekly league table snapshot history
│   └── weekly_digest.md               # Automated weekly probability movers & value spotlight
├── scripts/
│   ├── generate_weekly_digest.py      # Weekly Markdown & optional Discord webhook digest
│   ├── register_weekly_task.ps1       # Windows Task Scheduler registration script
│   ├── run_weekly_job.ps1             # Local automation runner script
│   └── weekly_refresh.py              # Live FPL/odds data sync, pipeline execution, and snapshot tool
├── src/
│   ├── v2/
│   │   ├── bayesian_form.py           # Autoregressive form-boosting and mean-reversion
│   │   ├── calibration.py             # Temperature scaling, trajectories, upsets & club leaderboard
│   │   ├── config.py                  # Global hyperparameters, paths, and model toggles
│   │   ├── congestion.py              # Rest day calculations and European fixture fatigue
│   │   ├── elo_dynamic.py             # In-season dynamic Elo mathematics
│   │   ├── explain.py                 # Natural language narrative generation
│   │   ├── fpl_assistant.py           # FDR calendar matrix & next-GW FPL xPts projections
│   │   ├── injuries.py                # Positional attack/defense injury xG scaling
│   │   ├── market.py                  # 1X2, Over/Under 2.5 & Asian Handicap odds de-vigging & +EV finder
│   │   └── promoted.py                # Promoted team transition blending
│   ├── data_collection.py             # Data scrapers, FPL API client, odds sync & schedule parsers
│   ├── feature_engineering.py         # Dynamic Elo, venue splits, EWMA, finishing deltas, H2H, SOT & cards
│   ├── models.py                      # Dixon-Coles Poisson (team HFA), XGBoost & StackedMetaLearner
│   ├── pipeline.py                    # Legacy v1 baseline pipeline
│   ├── pipeline_v2.py                 # Orchestration pipeline for v2 training & simulation
│   ├── simulation.py                  # Legacy v1 vectorized Monte Carlo simulation engine
│   └── simulation_state.py            # Vectorized in-simulation rolling, EWMA, split & H2H state tracker
├── tests/
│   ├── test_data_integrity.py         # Validates files, schema types, ranges, and consistency
│   └── test_features_and_models.py    # Unit tests for Dixon-Coles, XGBoost, meta-learner, AH & calibration
├── app.py                             # Interactive 10-tab Streamlit dashboard
├── requirements.txt                   # Production Python package dependencies
└── README.md                          # Comprehensive system documentation
```

---

## Quickstart & Usage

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/EPL-Season-Predictor.git
   cd EPL-Season-Predictor
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux / macOS:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

### Running the Streamlit Dashboard

Launch the dashboard locally:

```bash
streamlit run app.py
```

The web application will open in your browser at `http://localhost:8501`.

---

### Running the Predictive Pipelines

Execute the full end-to-end model training, validation sweep, and 10,000 Monte Carlo simulations:

```bash
# Run complete v2 pipeline (including feature engineering & backtest sweeps)
python -m src.pipeline_v2

# Fast run (skip cross-validation sweeps, execute training & 10k simulations)
python -m src.pipeline_v2 --skip-sweeps
```

To run individual pipeline stages separately:

```bash
# Stage 1: Data Collection & Historical Sync
python src/data_collection.py

# Stage 2: Feature Engineering (Elo, Rolling xG/SOT/Cards, Manager Tenures)
python -m src.feature_engineering
```

---

### Automated Weekly Refresh

To simulate a gameweek transition or synchronize live completed matches and injuries from the official FPL API:

```bash
# Fetch live data from FPL API and run pipeline
python scripts/weekly_refresh.py

# Simulate completing Gameweek 12 with synthetic scores (if offline)
python scripts/weekly_refresh.py --gameweek 12
```

---

### Running the Test Suite

The repository includes a comprehensive 40-test unit and regression suite:

```bash
# Run all tests
pytest -v

# Run data integrity tests only
pytest tests/test_data_integrity.py -v

# Run model and feature engineering tests only
pytest tests/test_features_and_models.py -v
```

---

## CI/CD & Task Scheduling

### GitHub Actions
The repository includes automated CI/CD workflows under `.github/workflows/`:
- **`ci.yml`**: Runs on every `push` and `pull_request` to `main`, validating the full test suite across Python 3.12 and 3.14.
- **`weekly_refresh.yml`**: Runs on a scheduled cron every Tuesday at 06:00 UTC to automatically sync live results, re-calibrate models, and update projected standings.

### Windows Task Scheduler
For local Windows servers or workstations, automated scheduling scripts are provided in `scripts/`:
- **`scripts/run_weekly_job.ps1`**: PowerShell script executing `weekly_refresh.py` and logging outputs to `output/weekly_refresh.log`.
- **`scripts/register_weekly_task.ps1`**: Automatically registers a weekly scheduled task in Windows Task Scheduler:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/register_weekly_task.ps1
  ```

---

## License

This project is licensed under the MIT License.

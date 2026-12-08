import os
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    calculate_elo_ratings,
    calculate_rolling_features,
    calculate_h2h_features,
    identify_promoted_teams,
    add_market_values_and_managers,
    _compute_prior_season_percentiles,
)
from src.simulation import run_season_simulations
from src.models import (
    DixonColesModel,
    XGBoostPredictor,
    blend_predictions,
    apply_temperature_scaling,
    fit_temperature_scaler,
    fit_ensemble_and_temperature,
    rescale_score_matrix,
    extract_secondary_markets,
)
from src.pipeline_v2 import _infer_target_season, fit_dynamic_temperature
from src.v2.config import get_v2_config, load_calibrated_temperature, CALIBRATION_TEMP
from src.v2.injuries import InjuryTracker
from src.v2.market import de_vig_two_way, attach_market_value_edges
from src.v2.calibration import (
    build_prematch_calibration_df,
    compute_calibration_curve,
    compute_snapshot_title_trajectories,
    compute_biggest_upsets,
    compute_club_predictability,
)
from src.v2.fpl_assistant import compute_fdr_matrix, project_next_gw_fpl_players


def _make_synthetic_matches():
    return pd.DataFrame([
        {
            "Season": "2024-2025", "Date": "2024-08-17", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea",
            "FTHG": 2, "FTAG": 0, "FTR": "H", "HS": 14, "AS": 8, "HST": 6, "AST": 2, "HxG": 2.1, "AxG": 0.6,
        },
        {
            "Season": "2024-2025", "Date": "2024-08-24", "HomeTeam": "Arsenal", "AwayTeam": "Brighton",
            "FTHG": 1, "FTAG": 1, "FTR": "D", "HS": 10, "AS": 10, "HST": 4, "AST": 4, "HxG": 1.3, "AxG": 1.1,
        },
        {
            "Season": "2024-2025", "Date": "2024-08-31", "HomeTeam": "Arsenal", "AwayTeam": "Everton",
            "FTHG": 9, "FTAG": 0, "FTR": "H", "HS": 25, "AS": 2, "HST": 12, "AST": 0, "HxG": 6.5, "AxG": 0.2,
        },
        {
            "Season": "2024-2025", "Date": "2024-09-14", "HomeTeam": "Arsenal", "AwayTeam": "Leeds",
            "FTHG": 1, "FTAG": 0, "FTR": "H", "HS": 12, "AS": 6, "HST": 5, "AST": 2, "HxG": 1.4, "AxG": 0.5,
        },
    ])


def test_rolling_features_zero_future_leakage():
    df = _make_synthetic_matches()
    out = calculate_rolling_features(df, rolling_window=10)

    # Match 1 (no history) uses neutral defaults
    assert out.loc[0, "HomeRollingGoalsScored"] == pytest.approx(1.3)
    assert out.loc[0, "HomeRollingXG"] == pytest.approx(1.3)

    # Match 3 (the 9-0 blowup, HxG=6.5) must ONLY see Matches 1-2: avg goals=(2+1)/2=1.5, avg xG=(2.1+1.3)/2=1.7, avg pts=(3+1)/2=2.0
    assert out.loc[2, "HomeRollingGoalsScored"] == pytest.approx(1.5)
    assert out.loc[2, "HomeRollingXG"] == pytest.approx(1.7)
    assert out.loc[2, "HomeRollingPoints"] == pytest.approx(2.0)

    # Match 4 sees Matches 1-3: avg goals=(2+1+9)/3=4.0, avg xG=(2.1+1.3+6.5)/3=3.3
    assert out.loc[3, "HomeRollingGoalsScored"] == pytest.approx(4.0)
    assert out.loc[3, "HomeRollingXG"] == pytest.approx(3.3)


def test_elo_ratings_prematch_order_and_conservation():
    df = _make_synthetic_matches()
    out, final_elos, _ = calculate_elo_ratings(df, k_factor=20, hfa=100)

    # First match starts at 1500 vs 1500
    assert out.loc[0, "HomeElo"] == pytest.approx(1500.0)
    assert out.loc[0, "AwayElo"] == pytest.approx(1500.0)

    # Within a single season, sum of all team Elos stays invariant (zero-sum updates)
    total_elo = sum(final_elos.values())
    assert total_elo == pytest.approx(len(final_elos) * 1500.0, abs=1e-6)


def test_prior_season_percentiles_zero_within_season_leakage():
    df = pd.DataFrame([
        {"Season": "2023-2024", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTR": "H"},
        {"Season": "2023-2024", "HomeTeam": "Chelsea", "AwayTeam": "Everton", "FTR": "H"},
        {"Season": "2024-2025", "HomeTeam": "Arsenal", "AwayTeam": "Everton", "FTR": "A"},
    ])
    pct_before = _compute_prior_season_percentiles(df)

    # Flip 2024-2025 match outcome; 2024-2025 prior-season percentiles must NOT change
    df_flipped = df.copy()
    df_flipped.loc[2, "FTR"] = "H"
    pct_after = _compute_prior_season_percentiles(df_flipped)

    assert pct_before[("2024-2025", "Arsenal")] == pytest.approx(pct_after[("2024-2025", "Arsenal")])
    assert pct_before[("2024-2025", "Everton")] == pytest.approx(pct_after[("2024-2025", "Everton")])
    assert pct_before[("2024-2025", "Arsenal")] > pct_before[("2024-2025", "Everton")]


def test_dixon_coles_probability_sum_and_orientation():
    # Construct model with strong home team vs weak away team so HomeWin must far exceed AwayWin
    dc = DixonColesModel()
    dc.team_indices = {"Strong": 0, "Weak": 1}
    dc.attack_params = np.array([2.0, 0.5])
    dc.defense_params = np.array([0.5, 2.0])
    dc.home_advantage = 1.25
    dc.rho = -0.04

    res = dc.predict_match_probabilities("Strong", "Weak")
    total = res["HomeWin"] + res["Draw"] + res["AwayWin"]
    assert total == pytest.approx(1.0, abs=1e-6)
    assert res["HomeWin"] > 0.80
    assert res["HomeWin"] > res["AwayWin"]

    # Reverse fixture: Weak at home vs Strong away -> AwayWin must exceed HomeWin
    res_rev = dc.predict_match_probabilities("Weak", "Strong")
    assert res_rev["HomeWin"] + res_rev["Draw"] + res_rev["AwayWin"] == pytest.approx(1.0, abs=1e-6)
    assert res_rev["AwayWin"] > res_rev["HomeWin"]


def test_blend_and_temperature_scaling_normalization():
    p_dc = {"HomeWin": 0.55, "Draw": 0.25, "AwayWin": 0.20}
    p_xgb = {"HomeWin": 0.45, "Draw": 0.30, "AwayWin": 0.25}
    blended = blend_predictions(p_dc, p_xgb, dc_weight=0.35)
    assert blended["HomeWin"] + blended["Draw"] + blended["AwayWin"] == pytest.approx(1.0, abs=1e-8)

    arr_1d = np.array([0.20, 0.30, 0.50])
    cal_1d = apply_temperature_scaling(arr_1d, temperature=1.15)
    assert cal_1d.sum() == pytest.approx(1.0, abs=1e-8)
    assert np.argmax(cal_1d) == 2

    arr_2d = np.array([[0.20, 0.30, 0.50], [0.60, 0.25, 0.15]])
    cal_2d = apply_temperature_scaling(arr_2d, temperature=1.2)
    assert np.allclose(cal_2d.sum(axis=1), 1.0, atol=1e-8)


def test_output_predictions_probabilities_sum_to_100():
    preds_path = "output/predictions.csv"
    if not os.path.exists(preds_path):
        pytest.skip("output/predictions.csv not generated")
    preds = pd.read_csv(preds_path)
    totals = preds["HomeWin%"] + preds["Draw%"] + preds["AwayWin%"]
    assert np.allclose(totals, 100.0, atol=0.1)


def test_calibration_utilities_smoke():
    hist = pd.DataFrame([
        {
            "MatchDay": 1, "Date": "2026-08-21", "HomeTeam": "Arsenal", "AwayTeam": "Coventry",
            "HomeWin%": 70.0, "Draw%": 20.0, "AwayWin%": 10.0, "MostLikelyScore": "2-0",
            "SnapshotDate": "2026-08-20 10:00:00", "CompletedMatchesCount": 0, "Status": "Scheduled", "ActualScore": None,
        },
        {
            "MatchDay": 1, "Date": "2026-08-22", "HomeTeam": "Hull", "AwayTeam": "Man United",
            "HomeWin%": 25.0, "Draw%": 25.0, "AwayWin%": 50.0, "MostLikelyScore": "1-2",
            "SnapshotDate": "2026-08-20 10:00:00", "CompletedMatchesCount": 0, "Status": "Scheduled", "ActualScore": None,
        },
    ])
    completed = pd.DataFrame([
        {"Date": "2026-08-21", "HomeTeam": "Arsenal", "AwayTeam": "Coventry", "FTHG": 3, "FTAG": 0, "FTR": "H"},
        {"Date": "2026-08-22", "HomeTeam": "Hull", "AwayTeam": "Man United", "FTHG": 2, "FTAG": 0, "FTR": "H"},
    ])
    calib = build_prematch_calibration_df(hist, completed)
    assert len(calib) == 2
    assert calib.loc[0, "Correct"] == 1
    assert calib.loc[1, "Correct"] == 0
    curve = compute_calibration_curve(calib)
    assert not curve.empty
    traj = compute_snapshot_title_trajectories(hist, completed, num_sims=50)
    assert not traj.empty


def test_fit_temperature_scaler_detects_over_and_under_confidence():
    # Overconfident predictions (extreme confidence despite errors) -> T > 1.0 lowers NLL
    overconf = np.array([
        [0.01, 0.04, 0.95],
        [0.95, 0.04, 0.01],
        [0.02, 0.03, 0.95],
        [0.95, 0.03, 0.02],
        [0.01, 0.04, 0.95],
        [0.95, 0.04, 0.01],
    ])
    y_over = np.array([2, 0, 1, 2, 0, 1])
    t_over = fit_temperature_scaler(overconf, y_over)
    assert t_over > 1.2
    cal_over = apply_temperature_scaling(overconf, t_over)
    nll_before = -np.mean(np.log(overconf[np.arange(len(y_over)), y_over]))
    nll_after = -np.mean(np.log(cal_over[np.arange(len(y_over)), y_over]))
    assert nll_after < nll_before

    # Underconfident predictions (true outcomes consistently match argmax, probabilities overly flat) -> T < 1.0
    underconf = np.array([
        [0.30, 0.30, 0.40],
        [0.42, 0.30, 0.28],
        [0.25, 0.45, 0.30],
        [0.28, 0.31, 0.41],
        [0.44, 0.28, 0.28],
        [0.27, 0.46, 0.27],
    ])
    y_under = np.array([2, 0, 1, 2, 0, 1])
    t_under = fit_temperature_scaler(underconf, y_under)
    assert t_under < 0.85
    cal_under = apply_temperature_scaling(underconf, t_under)
    nll_u_before = -np.mean(np.log(underconf[np.arange(len(y_under)), y_under]))
    nll_u_after = -np.mean(np.log(cal_under[np.arange(len(y_under)), y_under]))
    assert nll_u_after < nll_u_before

    # Uniform predictions should remain at T = 1.0
    uniform = np.full((6, 3), 1.0 / 3.0)
    assert fit_temperature_scaler(uniform, y_over) == pytest.approx(1.0)


def test_dynamic_calibration_config_and_target_season_inference(tmp_path):
    fixtures = pd.DataFrame([
        {"Date": "2026-08-21", "HomeTeam": "Arsenal", "AwayTeam": "Leeds"},
        {"Date": "2027-05-23", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal"},
    ])
    assert _infer_target_season(fixtures) == "2026-2027"

    # When no prior validation season meets min_val_matches, fallback temperature is preserved
    small_hist = _make_synthetic_matches()
    cfg = get_v2_config(use_saved_calibration=False)
    cal = fit_dynamic_temperature(small_hist, cfg, target_season="2025-2026", min_val_matches=50)
    assert cal["validation_season"] is None
    assert cal["calibration_temp"] == pytest.approx(CALIBRATION_TEMP)

    # Reading persisted calibration params JSON works cleanly and ignores invalid files
    cal_file = tmp_path / "cal.json"
    cal_file.write_text('{"calibration_temp": 1.24}', encoding="utf-8")
    assert load_calibrated_temperature(path=str(cal_file)) == pytest.approx(1.24)
    cal_file.write_text('{"calibration_temp": 99.0}', encoding="utf-8")
    assert load_calibrated_temperature(path=str(cal_file)) == pytest.approx(CALIBRATION_TEMP)


def test_rolling_sot_and_red_cards_zero_leakage():
    df = _make_synthetic_matches().copy()
    df["HR"] = [0, 1, 0, 0]
    df["AR"] = [0, 0, 1, 0]
    out = calculate_rolling_features(df, rolling_window=10)

    # Match 1 sees neutral defaults
    assert out.loc[0, "HomeRollingSOTFor"] == pytest.approx(4.4)
    assert out.loc[0, "HomeRollingRedCards"] == pytest.approx(0.06)

    # Match 3 (HST=12) sees only Matches 1-2: SOTFor=(6+4)/2=5.0, SOTAgainst=(2+4)/2=3.0, RedCards=(0+1)/2=0.5
    assert out.loc[2, "HomeRollingSOTFor"] == pytest.approx(5.0)
    assert out.loc[2, "HomeRollingSOTAgainst"] == pytest.approx(3.0)
    assert out.loc[2, "HomeRollingRedCards"] == pytest.approx(0.5)

    # Match 4 sees Matches 1-3: SOTFor=(6+4+12)/3=22/3, RedCards=(0+1+0)/3=1/3
    assert out.loc[3, "HomeRollingSOTFor"] == pytest.approx(22.0 / 3.0)
    assert out.loc[3, "HomeRollingRedCards"] == pytest.approx(1.0 / 3.0)


def test_historical_manager_multi_spell_and_transfer_proxies(tmp_path):
    mgr_csv = tmp_path / "hist_mgr.csv"
    mgr_csv.write_text(
        "Team,Manager,AppointedDate\n"
        "Chelsea,Antonio Conte,2016-07-01\n"
        "Chelsea,Thomas Tuchel,2021-01-26\n",
        encoding="utf-8",
    )
    matches = pd.DataFrame([
        {"Season": "2016-2017", "Date": "2016-08-20", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal", "FTR": "H"},
        {"Season": "2017-2018", "Date": "2018-03-01", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal", "FTR": "D"},
        {"Season": "2020-2021", "Date": "2021-02-15", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal", "FTR": "H"},
    ])
    enriched = add_market_values_and_managers(
        matches,
        squad_values_path=str(tmp_path / "missing_squads.csv"),
        managers_path=str(mgr_csv),
        historical_managers_path=None,
    )
    # 50 days into Conte spell -> 1; >600 days -> 0; 20 days into Tuchel spell -> 1
    assert list(enriched["HomeNewManager"]) == [1, 0, 1]
    assert set(XGBoostPredictor().features).issuperset({
        "HomeTransferImpact", "AwayTransferImpact", "HomeNetSpend", "AwayNetSpend"
    })
    # Season 2017-2018 Chelsea finished ahead of Arsenal in synthetic 2016-2017 -> higher NetSpend proxy
    assert enriched.loc[1, "HomeNetSpend"] > enriched.loc[1, "AwayNetSpend"]


def test_dixon_coles_xg_blend_uses_xg_signal():
    # Three clubs with identical 1-1 integer goals, where TeamA creates high xG vs peers
    rows = []
    for dt in ["2024-08-17", "2024-08-24", "2024-08-31", "2024-09-14", "2024-09-21"]:
        rows.extend([
            {"Date": dt, "HomeTeam": "TeamA", "AwayTeam": "TeamB", "FTHG": 1, "FTAG": 1, "HxG": 3.2, "AxG": 0.3},
            {"Date": dt, "HomeTeam": "TeamC", "AwayTeam": "TeamA", "FTHG": 1, "FTAG": 1, "HxG": 0.3, "AxG": 3.2},
            {"Date": dt, "HomeTeam": "TeamB", "AwayTeam": "TeamC", "FTHG": 1, "FTAG": 1, "HxG": 1.1, "AxG": 1.1},
        ])
    df = pd.DataFrame(rows)

    dc_goals = DixonColesModel(time_decay_phi=0.0, xg_weight=0.0)
    dc_goals.fit(df)
    a_idx, b_idx = dc_goals.team_indices["TeamA"], dc_goals.team_indices["TeamB"]
    assert dc_goals.attack_params[a_idx] == pytest.approx(dc_goals.attack_params[b_idx], abs=1e-2)

    dc_xg = DixonColesModel(time_decay_phi=0.0, xg_weight=0.4)
    dc_xg.fit(df)
    ax, bx = dc_xg.team_indices["TeamA"], dc_xg.team_indices["TeamB"]
    assert dc_xg.attack_params[ax] > dc_xg.attack_params[bx] * 1.5


def test_v1_simulation_post_gw10_state_and_matchday_integrity():
    # Minimal 2-season dataset with H/D/A outcomes and completed + scheduled 2026/27 fixtures
    rows = [
        {"Season": "2025-2026", "Date": "2025-08-16", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea", "FTHG": 2, "FTAG": 0, "FTR": "H", "HS": 15, "AS": 7, "HST": 6, "AST": 2, "HR": 0, "AR": 0},
        {"Season": "2025-2026", "Date": "2025-08-23", "HomeTeam": "Chelsea", "AwayTeam": "Liverpool", "FTHG": 1, "FTAG": 1, "FTR": "D", "HS": 10, "AS": 10, "HST": 4, "AST": 4, "HR": 0, "AR": 0},
        {"Season": "2025-2026", "Date": "2025-08-30", "HomeTeam": "Liverpool", "AwayTeam": "Arsenal", "FTHG": 0, "FTAG": 2, "FTR": "A", "HS": 8, "AS": 14, "HST": 3, "AST": 6, "HR": 0, "AR": 0},
        {"Season": "2026-2027", "Date": "2026-08-22", "HomeTeam": "Arsenal", "AwayTeam": "Coventry", "FTHG": 3, "FTAG": 0, "FTR": "H", "HS": 18, "AS": 4, "HST": 8, "AST": 1, "HR": 0, "AR": 0, "HxG": 2.8, "AxG": 0.4},
        {"Season": "2026-2027", "Date": "2026-08-29", "HomeTeam": "Chelsea", "AwayTeam": "Liverpool", "FTHG": 1, "FTAG": 2, "FTR": "A", "HS": 9, "AS": 13, "HST": 3, "AST": 5, "HR": 0, "AR": 0, "HxG": 0.9, "AxG": 2.1},
    ]
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    df, final_elos, _ = calculate_elo_ratings(df)
    df = calculate_rolling_features(df)
    df = identify_promoted_teams(df)
    df = add_market_values_and_managers(df)

    fixtures = pd.DataFrame([
        {"MatchDay": 1, "Date": "2026-08-22", "HomeTeam": "Arsenal", "AwayTeam": "Coventry", "Summary": "Arsenal - Coventry (3-0)"},
        {"MatchDay": 2, "Date": "2026-08-29", "HomeTeam": "Chelsea", "AwayTeam": "Liverpool", "Summary": "Chelsea - Liverpool (1-2)"},
        {"MatchDay": 11, "Date": "2026-11-21", "HomeTeam": "Coventry", "AwayTeam": "Chelsea", "Summary": "Coventry - Chelsea"},
    ])
    summary = run_season_simulations(fixtures, final_elos, df, num_sims=20, save_outputs=False)
    assert set(summary["Team"]) == {"Arsenal", "Chelsea", "Liverpool", "Coventry"}
    # Arsenal & Liverpool already have 3 guaranteed points from completed GW1/GW2; Chelsea played 2 matches
    pts_map = dict(zip(summary["Team"], summary["ExpectedPoints"]))
    assert pts_map["Arsenal"] == pytest.approx(3.0)
    assert pts_map["Liverpool"] == pytest.approx(3.0)


def test_split_ewma_finishing_corners_and_h2h_zero_leakage():
    rows = pd.DataFrame([
        # Match 0: Arsenal away at Chelsea -> low xG (0.5)
        {"Season": "2024-2025", "Date": "2024-08-17", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal",
         "FTHG": 2, "FTAG": 0, "FTR": "H", "HS": 12, "AS": 6, "HST": 5, "AST": 2, "HxG": 1.8, "AxG": 0.5,
         "HC": 8, "AC": 2, "HF": 10, "AF": 14, "HY": 1, "AY": 3},
        # Match 1: Arsenal home vs Leeds -> high xG (3.0) & high finishing
        {"Season": "2024-2025", "Date": "2024-08-24", "HomeTeam": "Arsenal", "AwayTeam": "Leeds",
         "FTHG": 4, "FTAG": 0, "FTR": "H", "HS": 20, "AS": 5, "HST": 9, "AST": 1, "HxG": 3.0, "AxG": 0.4,
         "HC": 10, "AC": 1, "HF": 8, "AF": 12, "HY": 0, "AY": 2},
        # Match 2: Arsenal home vs Chelsea -> should use ONLY Match 1 for HomeSplitRollingXG (3.0),
        # weighted recent Match 1 > Match 0 for HomeEWMAXG, and Match 0 for H2H (Arsenal lost 0-2 -> 0 pts, -2 GD)
        {"Season": "2024-2025", "Date": "2024-08-31", "HomeTeam": "Arsenal", "AwayTeam": "Chelsea",
         "FTHG": 1, "FTAG": 1, "FTR": "D", "HS": 10, "AS": 10, "HST": 4, "AST": 4, "HxG": 1.2, "AxG": 1.2,
         "HC": 6, "AC": 4, "HF": 11, "AF": 9, "HY": 2, "AY": 1},
    ])
    out = calculate_h2h_features(calculate_rolling_features(rows))

    # HomeSplitRollingXG at Match 2 reflects only Arsenal's prior HOME match (Match 1: 3.0), not overall avg (1.75)
    assert out.loc[2, "HomeSplitRollingXG"] == pytest.approx(3.0)
    assert out.loc[2, "HomeEWMAXG"] > out.loc[2, "HomeRollingXG"]
    assert out.loc[2, "HomeFinishingDelta"] == pytest.approx(
        out.loc[2, "HomeRollingGoalsScored"] - out.loc[2, "HomeRollingXG"]
    )
    assert out.loc[2, "HomeRollingCornersFor"] == pytest.approx((2.0 + 10.0) / 2.0)
    assert out.loc[2, "HomeRollingFouls"] == pytest.approx((14.0 + 8.0) / 2.0)
    assert out.loc[2, "HomeRollingYellowCards"] == pytest.approx((3.0 + 0.0) / 2.0)

    # H2H at Match 2 sees only Match 0 (Chelsea 2-0 Arsenal -> Arsenal had 0 pts, -2 GD)
    assert out.loc[0, "HomeH2HPoints"] == pytest.approx(1.35)
    assert out.loc[0, "HomeH2HGoalDiff"] == pytest.approx(0.0)
    assert out.loc[2, "HomeH2HPoints"] == pytest.approx(0.0)
    assert out.loc[2, "HomeH2HGoalDiff"] == pytest.approx(-2.0)


def test_positional_injury_attack_defense_split(tmp_path):
    csv_path = tmp_path / "inj.csv"
    pd.DataFrame([
        {"Team": "Arsenal", "Player": "Striker", "Position": "Forward", "Importance": 0.15, "StartDate": "2026-10-01", "EndDate": "2026-12-31"},
        {"Team": "Chelsea", "Player": "Keeper", "Position": "Goalkeeper", "Importance": 0.15, "StartDate": "2026-10-01", "EndDate": "2026-12-31"},
    ]).to_csv(csv_path, index=False)

    tracker = InjuryTracker(csv_path=str(csv_path))
    h_ov, h_atk, h_def = tracker.get_positional_availability("Arsenal", "2026-11-15")
    a_ov, a_atk, a_def = tracker.get_positional_availability("Chelsea", "2026-11-15")

    assert h_ov == pytest.approx(0.85)
    assert h_atk < 0.80
    assert h_def == pytest.approx(1.0)
    assert a_atk == pytest.approx(1.0)
    assert a_def < 0.80

    # Arsenal missing Forward lowers Arsenal attack (lambda), while Chelsea missing Keeper raises Arsenal lambda
    lmbda_adj, mu_adj = tracker.adjust_expected_goals(
        1.5, 1.2, h_ov, a_ov,
        home_atk_avail=h_atk, home_def_avail=h_def,
        away_atk_avail=a_atk, away_def_avail=a_def,
    )
    # Away missing Keeper increases mu? No: Arsenal defense is 1.0 and Chelsea attack is 1.0, so mu stays 1.2!
    assert mu_adj == pytest.approx(1.2)
    assert lmbda_adj == pytest.approx(1.5 * (h_atk / a_def))


def test_dixon_coles_team_specific_hfa_and_ensemble_stacking():
    # Synthetic league where FortressFC wins big at home (3-0) & struggles away, while balanced peers draw
    rows = []
    for dt in ["2024-08-17", "2024-08-24", "2024-08-31", "2024-09-14", "2024-09-21", "2024-09-28"]:
        rows.extend([
            {"Date": dt, "HomeTeam": "FortressFC", "AwayTeam": "PeerA", "FTHG": 3, "FTAG": 0},
            {"Date": dt, "HomeTeam": "PeerA", "AwayTeam": "FortressFC", "FTHG": 2, "FTAG": 0},
            {"Date": dt, "HomeTeam": "PeerB", "AwayTeam": "PeerA", "FTHG": 1, "FTAG": 1},
            {"Date": dt, "HomeTeam": "PeerA", "AwayTeam": "PeerB", "FTHG": 1, "FTAG": 1},
        ])
    dc = DixonColesModel(time_decay_phi=0.0, xg_weight=0.0, hfa_reg_lambda=5.0)
    dc.fit(pd.DataFrame(rows))
    assert dc.team_hfa_offsets is not None
    assert np.mean(dc.team_hfa_offsets) == pytest.approx(0.0, abs=1e-6)
    f_idx = dc.team_indices["FortressFC"]
    a_idx = dc.team_indices["PeerA"]
    assert dc.team_hfa_offsets[f_idx] > dc.team_hfa_offsets[a_idx]

    # Joint ensemble weight & temperature fitting prefers strong DC signal over noisy XGB
    y_true = np.array([2, 0, 1, 2, 0, 1, 2, 0])
    dc_good = np.array([
        [0.10, 0.15, 0.75], [0.75, 0.15, 0.10], [0.20, 0.60, 0.20], [0.10, 0.20, 0.70],
        [0.70, 0.20, 0.10], [0.20, 0.60, 0.20], [0.15, 0.15, 0.70], [0.75, 0.15, 0.10],
    ])
    xgb_flat = np.full((8, 3), 1.0 / 3.0)
    w_dc, temp = fit_ensemble_and_temperature(dc_good, xgb_flat, y_true)
    assert w_dc > 0.70
    assert 0.5 <= temp <= 3.0


def test_secondary_markets_and_market_value_edges(tmp_path):
    # Matrix with 60% at 2-1 (Over 2.5 & BTTS & Home Win) and 40% at 0-0 (Draw & both CS)
    mat = np.zeros((4, 4))
    mat[2, 1] = 0.60
    mat[0, 0] = 0.40
    sec = extract_secondary_markets(mat)
    assert sec["Over2.5%"] == pytest.approx(60.0)
    assert sec["Under2.5%"] == pytest.approx(40.0)
    assert sec["BTTS%"] == pytest.approx(60.0)
    assert sec["HomeCleanSheet%"] == pytest.approx(40.0)
    assert sec["AwayCleanSheet%"] == pytest.approx(40.0)
    assert sec["ExpHomeGoals"] == pytest.approx(1.20)
    assert sec["ExpAwayGoals"] == pytest.approx(0.60)

    rescaled = rescale_score_matrix(mat, 0.50, 0.50, 0.0)
    assert rescaled[2, 1] == pytest.approx(0.50)
    assert rescaled[0, 0] == pytest.approx(0.50)

    # Two-way de-vig removes overround cleanly
    p_o, p_u = de_vig_two_way(2.0, 2.0)
    assert p_o == pytest.approx(0.5)
    assert p_u == pytest.approx(0.5)

    odds_csv = tmp_path / "upcoming_odds.csv"
    pd.DataFrame([
        {
            "Div": "E0", "Date": "03/12/2026", "HomeTeam": "Tottenham", "AwayTeam": "Fulham",
            "B365H": 2.20, "B365D": 3.50, "B365A": 3.40,
            "AvgH": 2.15, "AvgD": 3.45, "AvgA": 3.45,
            "MaxH": 2.25, "MaxD": 3.60, "MaxA": 3.50,
            "B365>2.5": 1.85, "B365<2.5": 1.95, "Avg>2.5": 1.82, "Avg<2.5": 1.98, "Max>2.5": 1.90,
        }
    ]).to_csv(odds_csv, index=False)

    preds = pd.DataFrame([
        {"MatchDay": 13, "HomeTeam": "Tottenham", "AwayTeam": "Fulham", "HomeWin%": 58.0, "Draw%": 22.0, "AwayWin%": 20.0, "Over2.5%": 58.0}
    ])
    enriched = attach_market_value_edges(preds, upcoming_odds_path=str(odds_csv), hist_e0_path=str(tmp_path / "missing.csv"))
    assert enriched.loc[0, "FairOddsH"] == pytest.approx(100.0 / 58.0, abs=0.02)
    assert enriched.loc[0, "MarketHomeWin%"] < 58.0
    assert enriched.loc[0, "EdgeHome%"] > 10.0
    assert enriched.loc[0, "MarketDisagreement%"] > 10.0
    assert enriched.loc[0, "DisagreementFlag"] == "Strong Disagreement"
    assert enriched.loc[0, "BestValueEV%"] > 10.0
    assert "Tottenham Win" in str(enriched.loc[0, "BestValuePick"])


def test_fdr_matrix_fpl_assistant_and_calibration_leaderboard(tmp_path):
    preds = pd.DataFrame([
        {
            "MatchDay": 14, "Date": "2026-12-05", "HomeTeam": "Arsenal", "AwayTeam": "Burnley",
            "Status": "Scheduled", "HomeWin%": 75.0, "Draw%": 15.0, "AwayWin%": 10.0,
            "ExpHomeGoals": 2.4, "ExpAwayGoals": 0.6, "HomeCleanSheet%": 52.0, "AwayCleanSheet%": 12.0,
        },
        {
            "MatchDay": 15, "Date": "2026-12-12", "HomeTeam": "Burnley", "AwayTeam": "Man City",
            "Status": "Scheduled", "HomeWin%": 12.0, "Draw%": 18.0, "AwayWin%": 70.0,
            "ExpHomeGoals": 0.7, "ExpAwayGoals": 2.3, "HomeCleanSheet%": 14.0, "AwayCleanSheet%": 50.0,
        },
    ])
    elos = {"Arsenal": 1700.0, "Man City": 1690.0, "Burnley": 1390.0}
    labels_df, scores_df, summary_df = compute_fdr_matrix(preds, elos, num_gws=5)
    assert not summary_df.empty
    # Burnley faces Arsenal away + Man City at home -> hardest AvgFDR > Arsenal's AvgFDR
    avg_map = dict(zip(summary_df["Team"], summary_df["AvgFDR"]))
    assert avg_map["Burnley"] > avg_map["Arsenal"]

    players = pd.DataFrame([
        {
            "Player": "Saka", "Team": "Arsenal", "Position": "Midfielder", "Price": 10.2,
            "TSB%": 45.0, "Minutes": 1000, "xG_per_90": 0.55, "xA_per_90": 0.40, "ChanceOfPlaying": 100.0,
        },
        {
            "Player": "Raya", "Team": "Arsenal", "Position": "Goalkeeper", "Price": 5.6,
            "TSB%": 25.0, "Minutes": 1000, "xG_per_90": 0.0, "xA_per_90": 0.0, "ChanceOfPlaying": 100.0,
        },
        {
            "Player": "StrikerB", "Team": "Burnley", "Position": "Forward", "Price": 5.5,
            "TSB%": 2.0, "Minutes": 900, "xG_per_90": 0.35, "xA_per_90": 0.10, "ChanceOfPlaying": 100.0,
        },
    ])
    fpl_proj = project_next_gw_fpl_players(players, preds, target_gw=14)
    assert len(fpl_proj) == 3
    # Arsenal (ExpG=2.4) midfielder Saka outscores Burnley forward away at Arsenal
    assert fpl_proj.iloc[0]["Player"] == "Saka"
    assert fpl_proj.iloc[0]["Proj_xPts"] > fpl_proj[fpl_proj["Player"] == "StrikerB"]["Proj_xPts"].iloc[0]

    # Calibration upsets & predictability leaderboard
    calib = pd.DataFrame([
        {"MatchDay": 1, "Date": "2026-08-22", "HomeTeam": "Chelsea", "AwayTeam": "Leeds", "FTHG": 1, "FTAG": 4, "FTR": "A", "pH": 0.70, "pD": 0.20, "pA": 0.10, "PredFTR": "H", "Correct": 0, "Brier": 0.45, "LogLoss": 2.30},
        {"MatchDay": 1, "Date": "2026-08-22", "HomeTeam": "Arsenal", "AwayTeam": "Everton", "FTHG": 2, "FTAG": 0, "FTR": "H", "pH": 0.75, "pD": 0.15, "pA": 0.10, "PredFTR": "H", "Correct": 1, "Brier": 0.03, "LogLoss": 0.28},
    ])
    upsets = compute_biggest_upsets(calib, top_n=5)
    assert len(upsets) == 1
    assert upsets.loc[0, "HomeTeam"] == "Chelsea" and upsets.loc[0, "ActualScore"] == "1-4"
    board = compute_club_predictability(calib)
    assert set(board["Team"]) == {"Chelsea", "Leeds", "Arsenal", "Everton"}
    assert board[board["Team"] == "Arsenal"]["Accuracy"].iloc[0] == pytest.approx(100.0)
    assert board[board["Team"] == "Chelsea"]["Accuracy"].iloc[0] == pytest.approx(0.0)


def test_stacked_meta_learner_fit_predict_and_roundtrip():
    from src.models import StackedMetaLearner, extract_meta_features

    rng = np.random.default_rng(7)
    n = 120
    mats = np.full((n, 11, 11), 1.0 / 121.0)
    xgb_p = np.zeros((n, 3))
    elo_d = np.zeros(n)
    labels = np.array([i % 3 for i in range(n)])
    for i, lbl in enumerate(labels):
        if lbl == 2:
            mats[i, 2, 0] += 0.35
            xgb_p[i] = [0.15, 0.25, 0.60]
            elo_d[i] = 180.0
        elif lbl == 0:
            mats[i, 0, 2] += 0.35
            xgb_p[i] = [0.60, 0.25, 0.15]
            elo_d[i] = -180.0
        else:
            mats[i, 1, 1] += 0.35
            xgb_p[i] = [0.25, 0.50, 0.25]
            elo_d[i] = 0.0
        mats[i] /= mats[i].sum()
        xgb_p[i] += rng.uniform(0.0, 0.03, size=3)
        xgb_p[i] /= xgb_p[i].sum()

    meta_X = extract_meta_features(mats, xgb_p, elo_d)
    assert meta_X.shape == (n, 12)

    meta = StackedMetaLearner().fit(meta_X, labels)
    assert meta.is_fitted
    assert meta.cv_logloss is not None and meta.cv_logloss < 1.0

    probs = meta.predict_proba(meta_X)
    assert probs.shape == (n, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)

    payload = meta.to_dict()
    reloaded = StackedMetaLearner.from_dict(payload)
    assert reloaded is not None and reloaded.is_fitted
    assert np.allclose(reloaded.predict_proba(meta_X[0]), probs[0])


def test_asian_handicap_probs_and_market_edges(tmp_path):
    from src.models import compute_asian_handicap_probs
    from src.v2.market import attach_market_value_edges

    # Symmetric 11x11 scoreline grid: AH 0.0 must have exact 50/50 conditional cover
    mat = np.eye(11) * 0.02
    mat[2, 0] = 0.20
    mat[0, 2] = 0.20
    mat[1, 0] = 0.19
    mat[0, 1] = 0.19
    mat /= mat.sum()

    ah0 = compute_asian_handicap_probs(mat, 0.0)
    assert ah0["HomeAHWin%"] == pytest.approx(50.0, abs=0.05)
    assert ah0["AwayAHWin%"] == pytest.approx(50.0, abs=0.05)
    assert ah0["PushAH%"] == pytest.approx(22.0, abs=0.2)

    # Strong home favorite matrix on -0.25 and -0.5 lines
    skew = np.zeros((11, 11))
    skew[2, 0] = 0.50
    skew[1, 1] = 0.30
    skew[0, 1] = 0.20
    ah_q = compute_asian_handicap_probs(skew, -0.25)
    # 0.50 full win + half of 0.30 push + 0.50*0.20 + 0.5*0.30 loss
    assert ah_q["HomeAHWin%"] > 50.0
    assert abs(ah_q["HomeAHWin%"] + ah_q["AwayAHWin%"] - 100.0) < 0.05

    odds_csv = tmp_path / "upcoming.csv"
    pd.DataFrame([{
        "HomeTeam": "Arsenal", "AwayTeam": "Leeds",
        "AvgH": 1.45, "AvgD": 4.60, "AvgA": 7.00,
        "MaxH": 1.50, "MaxD": 4.80, "MaxA": 7.50,
        "Avg>2.5": 1.70, "Avg<2.5": 2.15, "Max>2.5": 1.75,
        "AHh": -1.0, "AvgAHH": 1.85, "AvgAHA": 2.00, "MaxAHH": 1.92, "MaxAHA": 2.06,
    }]).to_csv(odds_csv, index=False)

    preds = pd.DataFrame([{
        "HomeTeam": "Arsenal", "AwayTeam": "Leeds",
        "HomeWin%": 70.0, "Draw%": 18.0, "AwayWin%": 12.0,
        "Over2.5%": 60.0, "BTTS%": 45.0,
        "ExpHomeGoals": 2.3, "ExpAwayGoals": 0.7,
    }])
    enriched = attach_market_value_edges(
        preds, upcoming_odds_path=str(odds_csv), hist_e0_path="", score_matrices={("Arsenal", "Leeds"): skew}
    )
    assert enriched.loc[0, "MarketAHLine"] == pytest.approx(-1.0)
    assert pd.notna(enriched.loc[0, "EdgeAHH%"])
    assert pd.notna(enriched.loc[0, "BestValuePick"])


def test_explain_match_prediction_rich_v2_factors(tmp_path):
    from src.v2.explain import explain_match_prediction

    txt = explain_match_prediction(
        "Arsenal", "Chelsea", "2026-12-05",
        1720.0, 1610.0,
        1100.0, 900.0,
        0.90, 0.85,
        True, False,
        0.58, 0.24, 0.18,
        transfers_path=str(tmp_path / "missing.csv"),
        home_atk_avail=0.98, home_def_avail=0.76,
        away_atk_avail=0.80, away_def_avail=0.95,
        home_finishing_delta=0.45, away_finishing_delta=-0.40,
        home_split_xg=2.25, away_split_xg=1.10,
        home_ewma_xg=2.15, away_ewma_xg=1.25,
        home_hfa_mult=1.28,
        h2h_points=2.40,
    )
    assert "Positional Injury Impact" in txt
    assert "Form & Finishing Regression" in txt
    assert "Head-to-Head Matchup" in txt
    assert "1.28x" in txt








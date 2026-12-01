import bisect
import os
import re
import numpy as np
import pandas as pd
from scipy.special import gammaln

from src.feature_engineering import _load_manager_spell_lookup
from src.models import (
    DixonColesModel, XGBoostPredictor, blend_predictions,
    rescale_score_matrix, extract_secondary_markets
)
from src.pipeline_v2 import _build_xgb_features, _load_transfer_lookup
from src.simulation_state import SimulationFeatureState
from src.v2.market import attach_market_value_edges


def run_season_simulations(
    fixtures_df,
    final_elos,
    df_historical,
    managers_path='data/raw/managers.csv',
    num_sims=10000,
    dc_weight=0.5,
    save_outputs=True,
):
    """
    Run stateful Monte Carlo simulations of the 2026/27 EPL season (v1 baseline ensemble).
    Initializes from post-GW10 live state when 2026-2027 matches exist, tracks dynamic
    rolling buffers (goals, xG/xGA, shots on target, red cards, points) across trajectories,
    and respects explicit MatchDay scheduling.
    """
    print(f"=== INITIALIZING MONTE CARLO SIMULATOR ({num_sims} RUNS) ===")

    df_historical = df_historical.copy()
    df_historical['Date'] = pd.to_datetime(df_historical['Date'], format='mixed', dayfirst=True)

    # 1. Fit Dixon-Coles and XGBoost on full historical + completed 2026/27 data
    dc_model = DixonColesModel()
    dc_model.fit(df_historical)

    xgb_predictor = XGBoostPredictor()
    xgb_predictor.features = _build_xgb_features(
        df_historical,
        {'promoted_handling': True, 'congestion': False, 'injuries': False},
    )
    xgb_predictor.fit(df_historical)
    feature_names = xgb_predictor.features

    # 2. Load club metadata (squad values, historical + current manager spells, transfers)
    squad_df = pd.read_csv('data/raw/squad_values.csv')
    squad_values = dict(zip(squad_df['Team'], squad_df['MarketValue_M_Euros']))
    max_val = max(squad_values.values())
    min_val = min(squad_values.values())

    manager_spells = _load_manager_spell_lookup(managers_path, 'data/raw/historical_managers.csv')
    transfer_impacts, net_spends = _load_transfer_lookup()

    fixtures_df = fixtures_df.copy()
    fixtures_df['Date'] = pd.to_datetime(fixtures_df['Date'])
    fixtures_df = fixtures_df.sort_values('Date').reset_index(drop=True)

    active_teams = sorted(set(fixtures_df['HomeTeam']).union(set(fixtures_df['AwayTeam'])))
    num_teams = len(active_teams)
    team_to_idx = {team: i for i, team in enumerate(active_teams)}

    teams_2526 = set(df_historical[df_historical['Season'] == '2025-2026']['HomeTeam']).union(
        set(df_historical[df_historical['Season'] == '2025-2026']['AwayTeam'])
    )
    relegated_2526 = teams_2526 - set(active_teams)
    promoted_2627 = set(active_teams) - teams_2526

    if relegated_2526:
        promoted_baseline = float(np.mean([final_elos.get(t, 1500.0) for t in relegated_2526]))
    else:
        promoted_baseline = 1420.0

    # Initialize Elo from live post-completed-match state when season is underway
    df_2627 = df_historical[df_historical['Season'] == '2026-2027'].sort_values('Date')
    in_season = not df_2627.empty
    hist_2627_records = {}
    if in_season:
        baseline_elos = {t: float(final_elos.get(t, 1500.0)) for t in active_teams}
        for _, hrow in df_2627.iterrows():
            hist_2627_records[(hrow['HomeTeam'], hrow['AwayTeam'])] = hrow
    else:
        baseline_elos = {
            t: (0.7 * float(final_elos[t]) + 0.3 * 1500.0 if (t in final_elos and t not in promoted_2627) else promoted_baseline)
            for t in active_teams
        }

    elo_sims = np.zeros((num_sims, num_teams), dtype=float)
    for t_idx, team in enumerate(active_teams):
        elo_sims[:, t_idx] = baseline_elos[team]

    # 3. Seed dynamic rolling, EWMA, venue-split, and H2H buffers from df_historical
    sim_state = SimulationFeatureState(active_teams, num_sims)
    sim_state.seed_from_history(df_historical)

    # 4. Chronological vectorized season simulation loop
    max_goals = 10
    num_scores = (max_goals + 1) ** 2
    log_fact = gammaln(np.arange(max_goals + 1) + 1)
    score_to_goals = np.array([(hg, ag) for hg in range(max_goals + 1) for ag in range(max_goals + 1)])
    x_coords, y_coords = np.meshgrid(np.arange(max_goals + 1), np.arange(max_goals + 1), indexing='ij')
    mask_h = x_coords > y_coords
    mask_d = x_coords == y_coords
    mask_a = x_coords < y_coords

    points_sims = np.zeros((num_sims, num_teams), dtype=int)
    gd_sims = np.zeros((num_sims, num_teams), dtype=int)
    gf_sims = np.zeros((num_sims, num_teams), dtype=int)
    ranks_sims = np.zeros((num_sims, num_teams), dtype=int)
    preds_output = []

    def _is_new_mgr(team_name, match_dt):
        spells = manager_spells.get(team_name)
        if spells:
            pos = bisect.bisect_right(spells, match_dt) - 1
            if pos >= 0:
                return 1 if 0 <= (match_dt - spells[pos]).days < 180 else 0
        return 0

    print("Running chronological Monte Carlo simulation...")
    for idx, row in fixtures_df.iterrows():
        home = row['HomeTeam']
        away = row['AwayTeam']
        date = row['Date']
        matchday = int(row['MatchDay']) if 'MatchDay' in row and pd.notna(row['MatchDay']) else (idx // 10 + 1)
        h_idx = team_to_idx[home]
        a_idx = team_to_idx[away]

        h_val_pct = (squad_values.get(home, 100.0) - min_val) / (max_val - min_val) if max_val > min_val else 0.5
        a_val_pct = (squad_values.get(away, 100.0) - min_val) / (max_val - min_val) if max_val > min_val else 0.5
        h_new_mgr = _is_new_mgr(home, date)
        a_new_mgr = _is_new_mgr(away, date)
        h_prom = 1 if home in promoted_2627 else 0
        a_prom = 1 if away in promoted_2627 else 0
        h_t_imp = transfer_impacts.get(home, 1.14)
        a_t_imp = transfer_impacts.get(away, 1.14)
        h_t_ns = net_spends.get(home, 174.0)
        a_t_ns = net_spends.get(away, 174.0)

        lmbda_base, mu_base = dc_model.get_match_rates(home, away)

        summary_str = str(row.get('Summary', ''))
        m_score = re.search(r'\((\d+)-(\d+)\)', summary_str)
        if m_score:
            actual_hg = int(m_score.group(1))
            actual_ag = int(m_score.group(2))
            h_pts = 3 if actual_hg > actual_ag else (1 if actual_hg == actual_ag else 0)
            a_pts = 3 if actual_ag > actual_hg else (1 if actual_hg == actual_ag else 0)
            points_sims[:, h_idx] += h_pts
            points_sims[:, a_idx] += a_pts
            gf_sims[:, h_idx] += actual_hg
            gf_sims[:, a_idx] += actual_ag
            gd_sims[:, h_idx] += actual_hg - actual_ag
            gd_sims[:, a_idx] += actual_ag - actual_hg

            hist_row = hist_2627_records.get((home, away))
            if hist_row is None:
                # Completed in fixtures_df before feature_engineering sync: advance Elo once
                e_h_s = 1.0 / (1.0 + 10.0 ** ((elo_sims[:, a_idx] - elo_sims[:, h_idx] - 100.0) / 400.0))
                s_h_s = 1.0 if actual_hg > actual_ag else (0.5 if actual_hg == actual_ag else 0.0)
                elo_sims[:, h_idx] += 20.0 * (s_h_s - e_h_s)
                elo_sims[:, a_idx] += 20.0 * ((1.0 - s_h_s) - (1.0 - e_h_s))

            if save_outputs:
                if hist_row is not None:
                    feat_1 = {c: float(hist_row[c]) for c in feature_names if c in hist_row and pd.notna(hist_row[c])}
                    feat_1.update({
                        'EloDiff': float(hist_row['HomeElo']) - float(hist_row['AwayElo']),
                        'HomeTransferImpact': float(hist_row.get('HomeTransferImpact', h_t_imp)),
                        'AwayTransferImpact': float(hist_row.get('AwayTransferImpact', a_t_imp)),
                        'HomeNetSpend': float(hist_row.get('HomeNetSpend', h_t_ns)),
                        'AwayNetSpend': float(hist_row.get('AwayNetSpend', a_t_ns)),
                    })
                else:
                    dyn_feats = sim_state.get_match_features(h_idx, a_idx)
                    feat_1 = {c: float(dyn_feats[c].mean()) for c in dyn_feats}
                    feat_1.update({
                        'EloDiff': float(elo_sims[:, h_idx].mean() - elo_sims[:, a_idx].mean()),
                        'HomeTransferImpact': h_t_imp,
                        'AwayTransferImpact': a_t_imp,
                        'HomeNetSpend': h_t_ns,
                        'AwayNetSpend': a_t_ns,
                    })
                feat_1.update({
                    'HomeSquadValPercentile': h_val_pct,
                    'AwaySquadValPercentile': a_val_pct,
                    'HomeNewManager': h_new_mgr,
                    'AwayNewManager': a_new_mgr,
                    'HomePromoted': h_prom,
                    'AwayPromoted': a_prom,
                })
                x_1 = np.array([[feat_1[c] for c in feature_names]], dtype=np.float32)
                xp_1 = xgb_predictor.model.predict_proba(x_1)[0]
                dc_1 = dc_model.predict_match_probabilities(home, away, max_goals=max_goals)
                b_1 = blend_predictions(
                    dc_1,
                    {'HomeWin': float(xp_1[2]), 'Draw': float(xp_1[1]), 'AwayWin': float(xp_1[0])},
                    dc_weight=dc_weight,
                )
                sec_1 = extract_secondary_markets(
                    rescale_score_matrix(dc_1['ScoreMatrix'], b_1['HomeWin'], b_1['Draw'], b_1['AwayWin'])
                )
                preds_output.append({
                    'MatchDay': matchday,
                    'Date': date.strftime('%Y-%m-%d'),
                    'HomeTeam': home,
                    'AwayTeam': away,
                    'Status': 'Completed',
                    'ActualScore': f"{actual_hg}-{actual_ag}",
                    'HomeWin%': round(b_1['HomeWin'] * 100, 2),
                    'Draw%': round(b_1['Draw'] * 100, 2),
                    'AwayWin%': round(b_1['AwayWin'] * 100, 2),
                    'MostLikelyScore': f"{actual_hg}-{actual_ag}",
                    **sec_1,
                })
            if hist_row is None:
                sim_state.advance_after_match(
                    h_idx, a_idx,
                    np.full(num_sims, actual_hg, dtype=int),
                    np.full(num_sims, actual_ag, dtype=int),
                    np.full(num_sims, lmbda_base, dtype=np.float32),
                    np.full(num_sims, mu_base, dtype=np.float32),
                    np.full(num_sims, h_pts, dtype=int),
                    np.full(num_sims, a_pts, dtype=int),
                )
            continue

        # Unplayed future fixture: dynamic per-trajectory features + Elo updates
        h_elos = elo_sims[:, h_idx]
        a_elos = elo_sims[:, a_idx]
        col_map = sim_state.get_match_features(h_idx, a_idx)
        col_map.update({
            'EloDiff': (h_elos - a_elos).astype(np.float32),
            'HomeSquadValPercentile': np.full(num_sims, h_val_pct, dtype=np.float32),
            'AwaySquadValPercentile': np.full(num_sims, a_val_pct, dtype=np.float32),
            'HomeTransferImpact': np.full(num_sims, h_t_imp, dtype=np.float32),
            'AwayTransferImpact': np.full(num_sims, a_t_imp, dtype=np.float32),
            'HomeNetSpend': np.full(num_sims, h_t_ns, dtype=np.float32),
            'AwayNetSpend': np.full(num_sims, a_t_ns, dtype=np.float32),
            'HomeNewManager': np.full(num_sims, h_new_mgr, dtype=np.float32),
            'AwayNewManager': np.full(num_sims, a_new_mgr, dtype=np.float32),
            'HomePromoted': np.full(num_sims, h_prom, dtype=np.float32),
            'AwayPromoted': np.full(num_sims, a_prom, dtype=np.float32),
        })
        X_sim = np.column_stack([col_map[c] for c in feature_names])
        xgb_probs = xgb_predictor.model.predict_proba(X_sim)

        lmbdas = np.clip(lmbda_base * (10.0 ** ((h_elos - baseline_elos[home]) / 400.0)), 1e-6, None)
        mus = np.clip(mu_base * (10.0 ** ((a_elos - baseline_elos[away]) / 400.0)), 1e-6, None)

        p_home = np.exp(-lmbdas[:, None] + np.arange(max_goals + 1)[None, :] * np.log(lmbdas[:, None]) - log_fact[None, :])
        p_away = np.exp(-mus[:, None] + np.arange(max_goals + 1)[None, :] * np.log(mus[:, None]) - log_fact[None, :])
        score_matrices = p_home[:, :, None] * p_away[:, None, :]

        adj_matrices = np.ones((num_sims, max_goals + 1, max_goals + 1))
        adj_matrices[:, 0, 0] = 1.0 - lmbdas * mus * dc_model.rho
        adj_matrices[:, 1, 0] = 1.0 + mus * dc_model.rho
        adj_matrices[:, 0, 1] = 1.0 + lmbdas * dc_model.rho
        adj_matrices[:, 1, 1] = 1.0 - dc_model.rho
        score_matrices *= np.clip(adj_matrices, 0.01, 10.0)
        score_matrices /= score_matrices.sum(axis=(1, 2))[:, None, None]

        dc_h = score_matrices[:, mask_h].sum(axis=1)
        dc_d = score_matrices[:, mask_d].sum(axis=1)
        dc_a = score_matrices[:, mask_a].sum(axis=1)

        blend_a = dc_weight * dc_a + (1.0 - dc_weight) * xgb_probs[:, 0]
        blend_d = dc_weight * dc_d + (1.0 - dc_weight) * xgb_probs[:, 1]
        blend_h = dc_weight * dc_h + (1.0 - dc_weight) * xgb_probs[:, 2]
        tot = blend_a + blend_d + blend_h
        blend_a /= tot
        blend_d /= tot
        blend_h /= tot

        score_matrices[:, mask_h] *= np.where(dc_h > 0, blend_h / dc_h, 0.0)[:, None]
        score_matrices[:, mask_d] *= np.where(dc_d > 0, blend_d / dc_d, 0.0)[:, None]
        score_matrices[:, mask_a] *= np.where(dc_a > 0, blend_a / dc_a, 0.0)[:, None]
        score_matrices /= score_matrices.sum(axis=(1, 2))[:, None, None]

        cum_probs = np.cumsum(score_matrices.reshape(num_sims, num_scores), axis=1)
        r = np.random.rand(num_sims, 1)
        goals = score_to_goals[(r > cum_probs).sum(axis=1)]
        hg = goals[:, 0]
        ag = goals[:, 1]

        h_pts = np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
        a_pts = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
        points_sims[:, h_idx] += h_pts
        points_sims[:, a_idx] += a_pts
        gf_sims[:, h_idx] += hg
        gf_sims[:, a_idx] += ag
        gd_sims[:, h_idx] += hg - ag
        gd_sims[:, a_idx] += ag - hg

        # Update dynamic rolling, EWMA, venue-split, and H2H buffers
        sim_state.advance_after_match(h_idx, a_idx, hg, ag, lmbdas, mus, h_pts, a_pts)

        # In-season Elo update across simulated outcomes
        e_h_sims = 1.0 / (1.0 + 10.0 ** ((a_elos - h_elos - 100.0) / 400.0))
        s_h_sims = np.where(hg > ag, 1.0, np.where(hg == ag, 0.5, 0.0))
        elo_sims[:, h_idx] = h_elos + 20.0 * (s_h_sims - e_h_sims)
        elo_sims[:, a_idx] = a_elos + 20.0 * ((1.0 - s_h_sims) - (1.0 - e_h_sims))

        if save_outputs:
            mean_score_matrix = score_matrices.mean(axis=0)
            max_idx = np.unravel_index(np.argmax(mean_score_matrix), mean_score_matrix.shape)
            sec_sched = extract_secondary_markets(mean_score_matrix)
            preds_output.append({
                'MatchDay': matchday,
                'Date': date.strftime('%Y-%m-%d'),
                'HomeTeam': home,
                'AwayTeam': away,
                'Status': 'Scheduled',
                'ActualScore': None,
                'HomeWin%': round(float(blend_h.mean()) * 100, 2),
                'Draw%': round(float(blend_d.mean()) * 100, 2),
                'AwayWin%': round(float(blend_a.mean()) * 100, 2),
                'MostLikelyScore': f"{max_idx[0]}-{max_idx[1]}",
                **sec_sched,
            })

    if save_outputs:
        preds_df = pd.DataFrame(preds_output)
        preds_df = attach_market_value_edges(preds_df)
        os.makedirs('output', exist_ok=True)
        preds_df.to_csv('output/predictions.csv', index=False)
        print("Saved predictions to output/predictions.csv")

    print("Simulation complete! Processing results...")
    for sim in range(num_sims):
        sort_indices = np.lexsort((gf_sims[sim, :], gd_sims[sim, :], points_sims[sim, :]))[::-1]
        ranks = np.zeros(num_teams, dtype=int)
        for rank_idx, team_idx in enumerate(sort_indices):
            ranks[team_idx] = rank_idx + 1
        ranks_sims[sim, :] = ranks

    summary_stats = []
    for i, team in enumerate(active_teams):
        team_points = points_sims[:, i]
        team_gds = gd_sims[:, i]
        team_rks = ranks_sims[:, i]
        summary_stats.append({
            'Team': team,
            'ExpectedPoints': round(np.median(team_points), 1),
            'PointsRange': f"{int(np.percentile(team_points, 5))}-{int(np.percentile(team_points, 95))}",
            'ExpectedGD': int(np.median(team_gds)),
            'GDRange': f"{int(np.percentile(team_gds, 5))}-{int(np.percentile(team_gds, 95))}",
            'ExpectedRank': int(np.median(team_rks)),
            'RankRange': f"{int(np.percentile(team_rks, 5))}-{int(np.percentile(team_rks, 95))}",
            'TitleWin%': round(np.mean(team_rks == 1) * 100, 2),
            'Top4%': round(np.mean(team_rks <= 4) * 100, 2),
            'Relegated%': round(np.mean(team_rks >= 18) * 100, 2),
        })

    summary_df = pd.DataFrame(summary_stats).sort_values('ExpectedRank').reset_index(drop=True)
    if save_outputs:
        os.makedirs('output', exist_ok=True)
        summary_df.to_csv('output/final_table_projection.csv', index=False)
        print("Saved standings projection to output/final_table_projection.csv")
    print("=== SEASON SIMULATION COMPLETED SUCCESSFULLY ===")

    return summary_df

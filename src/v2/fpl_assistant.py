import numpy as np
import pandas as pd


def compute_fdr_matrix(preds_df, elos_map=None, num_gws=6):
    """
    Compute a 20-club Fixture Difficulty Rating (FDR) matrix over the next `num_gws`
    scheduled gameweeks, combining opponent Elo (with away venue penalty) and
    the model's predicted loss/non-win probability.
    Returns (labels_df, scores_df, summary_df).
    """
    if preds_df is None or preds_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    elos = elos_map or {}
    sched = preds_df[preds_df['Status'] == 'Scheduled'].copy() if 'Status' in preds_df.columns else preds_df.copy()
    if sched.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    sched = sched.sort_values(['MatchDay', 'Date']).reset_index(drop=True)
    teams = sorted(set(sched['HomeTeam']).union(set(sched['AwayTeam'])))
    all_elos = [float(elos.get(t, 1500.0)) for t in teams]
    min_elo = min(all_elos) if all_elos else 1400.0
    max_elo = max(all_elos) if all_elos else 1650.0
    elo_span = max(80.0, max_elo - min_elo)

    labels_rows = []
    scores_rows = []
    summary_rows = []

    gw_cols = [f"Fix +{i + 1}" for i in range(num_gws)]

    for team in teams:
        tm = sched[(sched['HomeTeam'] == team) | (sched['AwayTeam'] == team)].head(num_gws)
        l_row = {'Team': team}
        s_row = {'Team': team}
        scores_list = []

        for idx_g, (_, r) in enumerate(tm.iterrows()):
            col_name = gw_cols[idx_g]
            is_home = r['HomeTeam'] == team
            opp = r['AwayTeam'] if is_home else r['HomeTeam']
            venue = "H" if is_home else "A"
            opp_elo = float(elos.get(opp, 1500.0)) + (0.0 if is_home else 55.0)
            elo_norm = np.clip((opp_elo - min_elo) / elo_span, 0.0, 1.0)

            win_p = float(r['HomeWin%'] if is_home else r['AwayWin%']) / 100.0
            draw_p = float(r['Draw%']) / 100.0
            opp_threat = np.clip(1.0 - (win_p + 0.35 * draw_p), 0.0, 1.0)

            # Map blended threat to standard 1.0 (easiest) .. 5.0 (hardest) FDR scale
            fdr = round(float(1.0 + 4.0 * (0.55 * elo_norm + 0.45 * opp_threat)), 2)
            l_row[col_name] = f"GW{int(r['MatchDay'])} {opp} ({venue}) [{fdr:.1f}]"
            s_row[col_name] = fdr
            scores_list.append(fdr)

        for col_name in gw_cols:
            l_row.setdefault(col_name, "-")
            s_row.setdefault(col_name, np.nan)

        avg_fdr = round(float(np.nanmean(scores_list)), 2) if scores_list else 3.0
        labels_rows.append(l_row)
        scores_rows.append(s_row)
        summary_rows.append({
            'Team': team,
            'AvgFDR': avg_fdr,
            'FixturesCount': len(scores_list),
            'TeamElo': round(float(elos.get(team, 1500.0)), 1),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values('AvgFDR', ascending=True).reset_index(drop=True)
    order = summary_df['Team'].tolist()
    labels_df = pd.DataFrame(labels_rows).set_index('Team').loc[order].reset_index()
    scores_df = pd.DataFrame(scores_rows).set_index('Team').loc[order].reset_index()
    return labels_df, scores_df, summary_df


def project_next_gw_fpl_players(players_df, preds_df, target_gw=None):
    """
    Combine FPL player xGI/minutes/availability profiles with model expected goals
    and clean-sheet odds to project Next-Gameweek expected FPL points (Proj_xPts).
    """
    if players_df is None or players_df.empty or preds_df is None or preds_df.empty:
        return pd.DataFrame()

    sched = preds_df[preds_df['Status'] == 'Scheduled'].copy() if 'Status' in preds_df.columns else preds_df.copy()
    if sched.empty:
        return pd.DataFrame()

    if target_gw is None:
        target_gw = int(sched['MatchDay'].min())

    gw_matches = sched[sched['MatchDay'] == int(target_gw)]
    if gw_matches.empty:
        return pd.DataFrame()

    # Build team -> fixture context
    team_ctx = {}
    for _, r in gw_matches.iterrows():
        ehg = float(r.get('ExpHomeGoals', 1.35)) if pd.notna(r.get('ExpHomeGoals')) else 1.35
        eag = float(r.get('ExpAwayGoals', 1.15)) if pd.notna(r.get('ExpAwayGoals')) else 1.15
        h_cs = float(r.get('HomeCleanSheet%', 28.0)) / 100.0 if pd.notna(r.get('HomeCleanSheet%')) else 0.28
        a_cs = float(r.get('AwayCleanSheet%', 24.0)) / 100.0 if pd.notna(r.get('AwayCleanSheet%')) else 0.24

        team_ctx[r['HomeTeam']] = {
            'Fixture': f"vs {r['AwayTeam']} (H)",
            'TeamExpG': ehg,
            'TeamCS': h_cs,
        }
        team_ctx[r['AwayTeam']] = {
            'Fixture': f"@ {r['HomeTeam']} (A)",
            'TeamExpG': eag,
            'TeamCS': a_cs,
        }

    df = players_df[players_df['Team'].isin(team_ctx)].copy()
    if df.empty:
        return pd.DataFrame()

    # Compute per-club attacking totals to normalize player shares cleanly
    df['xG_per_90'] = pd.to_numeric(df['xG_per_90'], errors='coerce').fillna(0.0)
    df['xA_per_90'] = pd.to_numeric(df['xA_per_90'], errors='coerce').fillna(0.0)
    df['Minutes'] = pd.to_numeric(df['Minutes'], errors='coerce').fillna(0.0)
    df['ChanceOfPlaying'] = pd.to_numeric(df['ChanceOfPlaying'], errors='coerce').fillna(100.0)

    max_mins_by_team = df.groupby('Team')['Minutes'].transform('max').clip(lower=90.0)
    # Weight per-90 rates by recent starter reliability (minutes relative to club regulars)
    df['MinShare'] = np.clip(df['Minutes'] / (0.85 * max_mins_by_team), 0.15, 1.0)
    df['Eff_xG90'] = df['xG_per_90'] * df['MinShare']
    df['Eff_xA90'] = df['xA_per_90'] * df['MinShare']

    team_tot_xg = df.groupby('Team')['Eff_xG90'].transform('sum').clip(lower=0.5)
    team_tot_xa = df.groupby('Team')['Eff_xA90'].transform('sum').clip(lower=0.4)

    goal_pts_map = {'Goalkeeper': 6.0, 'Defender': 6.0, 'Midfielder': 5.0, 'Forward': 4.0}
    cs_pts_map = {'Goalkeeper': 4.0, 'Defender': 4.0, 'Midfielder': 1.0, 'Forward': 0.0}

    rows = []
    for idx, r in df.iterrows():
        ctx = team_ctx[r['Team']]
        play_prob = (float(r['ChanceOfPlaying']) / 100.0) * (0.75 + 0.25 * float(r['MinShare']))
        xg_share = float(r['Eff_xG90'] / team_tot_xg.loc[idx])
        xa_share = float(r['Eff_xA90'] / team_tot_xa.loc[idx])

        # Cap single-player share realistically (talisman capped around ~42% of team goals)
        exp_goals = ctx['TeamExpG'] * min(0.42, xg_share * 1.15)
        exp_assists = ctx['TeamExpG'] * 0.72 * min(0.40, xa_share * 1.15)

        pos = r['Position']
        g_pts = goal_pts_map.get(pos, 5.0)
        cs_pts = cs_pts_map.get(pos, 0.0)

        app_pts = 1.9 * play_prob
        atk_pts = (exp_goals * g_pts + exp_assists * 3.0) * play_prob
        def_pts = (ctx['TeamCS'] * cs_pts) * play_prob
        bonus_pts = np.clip((exp_goals * 1.1 + exp_assists * 0.7 + ctx['TeamCS'] * 0.35), 0.0, 1.8) * play_prob
        proj_xpts = round(float(app_pts + atk_pts + def_pts + bonus_pts), 2)

        rows.append({
            'MatchDay': int(target_gw),
            'Player': r['Player'],
            'Team': r['Team'],
            'Position': pos,
            'Price': float(r['Price']),
            'TSB%': float(r['TSB%']),
            'NextFixture': ctx['Fixture'],
            'TeamExpG': round(ctx['TeamExpG'], 2),
            'TeamCS%': round(ctx['TeamCS'] * 100.0, 1),
            'Proj_xG': round(exp_goals, 2),
            'Proj_xA': round(exp_assists, 2),
            'Chance%': int(round(float(r['ChanceOfPlaying']))),
            'Proj_xPts': proj_xpts,
        })

    out = pd.DataFrame(rows).sort_values('Proj_xPts', ascending=False).reset_index(drop=True)
    return out

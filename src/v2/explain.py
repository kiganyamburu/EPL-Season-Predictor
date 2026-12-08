import os
import pandas as pd
import numpy as np

def explain_match_prediction(
    home_team, away_team, date_str,
    home_elo, away_elo,
    home_squad_val, away_squad_val,
    home_avail, away_avail,
    home_congested, away_congested,
    home_win_p, draw_p, away_win_p,
    transfers_path='data/raw/transfers.csv',
    home_atk_avail=None, home_def_avail=None,
    away_atk_avail=None, away_def_avail=None,
    home_finishing_delta=None, away_finishing_delta=None,
    home_split_xg=None, away_split_xg=None,
    home_ewma_xg=None, away_ewma_xg=None,
    home_hfa_mult=None,
    h2h_points=None,
):
    """
    Generate a human-readable explanation of the contributing factors for a match prediction.
    Includes Elo, squad valuation, transfer activity, positional injuries, venue/EWMA form,
    finishing regression, H2H history, congestion fatigue, and club-specific home advantage.
    """
    factors = []

    # 1. Elo Strength
    elo_diff = home_elo - away_elo
    if abs(elo_diff) > 50:
        favored = home_team if elo_diff > 0 else away_team
        factors.append(f"• **Team Strength (Elo)**: {favored} is favored due to a higher Elo rating (differential of {abs(elo_diff):.0f} points).")
    else:
        factors.append(f"• **Team Strength (Elo)**: Matchup is evenly balanced on historical Elo (differential of {abs(elo_diff):.0f} points).")

    # 2. Recent EWMA / Venue-Split Form & Finishing Regression
    form_notes = []
    if home_ewma_xg is not None and away_ewma_xg is not None and pd.notna(home_ewma_xg) and pd.notna(away_ewma_xg):
        if abs(float(home_ewma_xg) - float(away_ewma_xg)) >= 0.30:
            hot = home_team if float(home_ewma_xg) > float(away_ewma_xg) else away_team
            form_notes.append(f"{hot} carries stronger recent EWMA xG ({max(float(home_ewma_xg), float(away_ewma_xg)):.2f} vs {min(float(home_ewma_xg), float(away_ewma_xg)):.2f})")
    if home_split_xg is not None and away_split_xg is not None and pd.notna(home_split_xg) and pd.notna(away_split_xg):
        if float(home_split_xg) - float(away_split_xg) >= 0.35:
            form_notes.append(f"{home_team} boasts strong home-split xG ({float(home_split_xg):.2f}/match)")
        elif float(away_split_xg) - float(home_split_xg) >= 0.35:
            form_notes.append(f"{away_team} excels on the road ({float(away_split_xg):.2f} away xG/match)")
    for team_nm, f_delta in ((home_team, home_finishing_delta), (away_team, away_finishing_delta)):
        if f_delta is not None and pd.notna(f_delta):
            fd = float(f_delta)
            if fd >= 0.35:
                form_notes.append(f"{team_nm} is overperforming xG by +{fd:.2f} G/match (regression risk)")
            elif fd <= -0.35:
                form_notes.append(f"{team_nm} is underperforming xG by {fd:.2f} G/match (due positive finishing bounce)")
    if form_notes:
        factors.append(f"• **Form & Finishing Regression**: {'; '.join(form_notes[:2])}.")

    # 3. Head-to-Head Edge
    if h2h_points is not None and pd.notna(h2h_points):
        h2h_val = float(h2h_points)
        if h2h_val >= 2.1:
            factors.append(f"• **Head-to-Head Matchup**: {home_team} holds a clear recent H2H advantage ({h2h_val:.2f} pts/game vs {away_team}).")
        elif h2h_val <= 0.9:
            factors.append(f"• **Head-to-Head Matchup**: {away_team} has held the upper hand in recent H2H meetings ({home_team} at {h2h_val:.2f} pts/game).")

    # 4. Squad Value
    if pd.notna(home_squad_val) and pd.notna(away_squad_val) and home_squad_val > 0 and away_squad_val > 0:
        val_diff = home_squad_val - away_squad_val
        if abs(val_diff) > 100:
            favored = home_team if val_diff > 0 else away_team
            factors.append(f"• **Squad Market Value**: {favored} has a squad value advantage of €{abs(val_diff):.1f}M.")

    # 5. Transfer Activity (Signings & Departures)
    if os.path.exists(transfers_path):
        try:
            t_df = pd.read_csv(transfers_path)
            h_ins = t_df[(t_df['Team'] == home_team) & (t_df['TransferType'] == 'In')].sort_values('Importance', ascending=False)
            a_ins = t_df[(t_df['Team'] == away_team) & (t_df['TransferType'] == 'In')].sort_values('Importance', ascending=False)
            h_outs = t_df[(t_df['Team'] == home_team) & (t_df['TransferType'] == 'Out')].sort_values('Importance', ascending=False)
            a_outs = t_df[(t_df['Team'] == away_team) & (t_df['TransferType'] == 'Out')].sort_values('Importance', ascending=False)

            t_notes = []
            if not h_ins.empty:
                t_notes.append(f"{home_team} boosted by signing {h_ins.iloc[0]['Player']}")
            if not a_ins.empty:
                t_notes.append(f"{away_team} boosted by signing {a_ins.iloc[0]['Player']}")
            if not h_outs.empty:
                t_notes.append(f"{home_team} adjusted after departure of {h_outs.iloc[0]['Player']}")
            if not a_outs.empty:
                t_notes.append(f"{away_team} adjusted after departure of {a_outs.iloc[0]['Player']}")

            if t_notes:
                factors.append(f"• **Transfer Activity**: {'; '.join(t_notes[:2])}.")
        except Exception:
            pass

    # 6. Positional Squad Availability / Injuries
    pos_notes = []
    for t_nm, ov_av, atk_av, def_av in (
        (home_team, home_avail, home_atk_avail, home_def_avail),
        (away_team, away_avail, away_atk_avail, away_def_avail),
    ):
        if atk_av is not None and def_av is not None:
            if atk_av < 0.96 or def_av < 0.96:
                pos_notes.append(f"{t_nm} (Atk {atk_av*100:.0f}% / Def {def_av*100:.0f}%)")
        elif ov_av < 0.96:
            pos_notes.append(f"{t_nm} ({ov_av*100:.0f}% fit)")

    if pos_notes:
        factors.append(f"• **Positional Injury Impact**: {'; '.join(pos_notes)}.")
    elif home_avail < 0.98 or away_avail < 0.98:
        if abs(home_avail - away_avail) > 0.03:
            healthier = home_team if home_avail > away_avail else away_team
            factors.append(f"• **Injuries & Availability**: {healthier} is healthier with {max(home_avail, away_avail)*100:.0f}% availability vs. {min(home_avail, away_avail)*100:.0f}% for the opponent.")
        else:
            factors.append(f"• **Injuries & Availability**: Both squads are dealing with minor availability losses (~{100 - min(home_avail, away_avail)*100:.0f}% out).")

    # 7. Rest days & Fatigue
    if home_congested or away_congested:
        if home_congested and not away_congested:
            factors.append(f"• **Fatigue**: {home_team} is on short rest (midweek match congestion) while {away_team} is fully rested.")
        elif away_congested and not home_congested:
            factors.append(f"• **Fatigue**: {away_team} is on short rest (midweek match congestion) while {home_team} is fully rested.")
        else:
            factors.append(f"• **Fatigue**: Both teams are facing congested schedules (midweek matches).")

    # 8. Team-Specific Home Field Advantage
    if home_hfa_mult is not None and pd.notna(home_hfa_mult):
        boost_pct = (float(home_hfa_mult) - 1.0) * 100.0
        factors.append(f"• **Home Advantage**: {home_team} carries a club-specific Dixon-Coles home scoring multiplier of {float(home_hfa_mult):.2f}x ({boost_pct:+.1f}% goal rate).")
    else:
        factors.append(f"• **Home Advantage**: {home_team} benefits from playing at home (statistically boosts goal-scoring rate).")

    # Summary
    fav_team = home_team if home_win_p > away_win_p else away_team
    higher_p = max(home_win_p, away_win_p)

    if abs(home_win_p - away_win_p) < 0.05:
        summary_text = f"**Prediction Summary**: This matchup is highly contested with a close outcome probability. A Draw ({draw_p*100:.1f}%) is a very strong possibility."
    else:
        summary_text = f"**Prediction Summary**: {fav_team} is predicted to win this fixture with **{higher_p*100:.1f}%** confidence."

    explanation = "\n".join(factors) + "\n\n" + summary_text
    return explanation


import re
import os
import sys
import pandas as pd
from datetime import datetime

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def run_update():
    print("=== 1. Updating Sunday Gameweek 12 matches in fixtures_raw.csv ===")
    fixtures_path = 'data/raw/fixtures_raw.csv'
    f_df = pd.read_csv(fixtures_path)

    updates = {
        114: ('Arsenal', 'Man City', 2, 2),
        115: ('Brighton', 'Newcastle', 0, 1),
        116: ('Crystal Palace', 'Hull', 2, 3),
        117: ('Everton', 'Liverpool', 1, 1),
        118: ('Fulham', 'Bournemouth', 1, 2),
        119: ('Sunderland', 'Tottenham', 0, 2),
    }

    for idx, (h, a, hg, ag) in updates.items():
        row = f_df.loc[idx]
        assert row['HomeTeam'] == h and row['AwayTeam'] == a, f"Mismatch at {idx}: {row['HomeTeam']} vs {h}"
        base_sum = re.sub(r'\s*\(\d+-\d+\)', '', str(row['Summary'])).strip()
        f_df.at[idx, 'Summary'] = f"{base_sum} ({hg}-{ag})"
        print(f"Updated fixture {idx}: {f_df.at[idx, 'Summary']}")

    f_df.to_csv(fixtures_path, index=False)
    print("Successfully updated data/raw/fixtures_raw.csv")

    print("=== 2. Updating E0_2627.csv ===")
    e0_path = 'data/raw/historical/E0_2627.csv'
    e0_df = pd.read_csv(e0_path)

    gw12_sunday_stats = [
        {'Div': 'E0', 'Date': '29/11/2026', 'Time': '16:30', 'HomeTeam': 'Arsenal', 'AwayTeam': 'Man City',
         'FTHG': 2, 'FTAG': 2, 'FTR': 'D', 'HTHG': 1, 'HTAG': 1, 'HTR': 'D', 'Referee': 'M Oliver',
         'HxG': 1.61, 'AxG': 1.86, 'HS': 14, 'AS': 15, 'HST': 5, 'AST': 6, 'HF': 11, 'AF': 12, 'HC': 6, 'AC': 5,
         'HY': 2, 'AY': 2, 'HR': 0, 'AR': 0},
        {'Div': 'E0', 'Date': '29/11/2026', 'Time': '14:00', 'HomeTeam': 'Brighton', 'AwayTeam': 'Newcastle',
         'FTHG': 0, 'FTAG': 1, 'FTR': 'A', 'HTHG': 0, 'HTAG': 1, 'HTR': 'A', 'Referee': 'S Attwell',
         'HxG': 1.44, 'AxG': 1.03, 'HS': 15, 'AS': 10, 'HST': 4, 'AST': 3, 'HF': 10, 'AF': 13, 'HC': 7, 'AC': 4,
         'HY': 1, 'AY': 3, 'HR': 0, 'AR': 0},
        {'Div': 'E0', 'Date': '29/11/2026', 'Time': '14:00', 'HomeTeam': 'Crystal Palace', 'AwayTeam': 'Hull',
         'FTHG': 2, 'FTAG': 3, 'FTR': 'A', 'HTHG': 1, 'HTAG': 1, 'HTR': 'D', 'Referee': 'A Taylor',
         'HxG': 1.57, 'AxG': 1.70, 'HS': 13, 'AS': 11, 'HST': 5, 'AST': 6, 'HF': 12, 'AF': 11, 'HC': 5, 'AC': 4,
         'HY': 2, 'AY': 1, 'HR': 0, 'AR': 0},
        {'Div': 'E0', 'Date': '29/11/2026', 'Time': '14:00', 'HomeTeam': 'Everton', 'AwayTeam': 'Liverpool',
         'FTHG': 1, 'FTAG': 1, 'FTR': 'D', 'HTHG': 0, 'HTAG': 1, 'HTR': 'A', 'Referee': 'C Kavanagh',
         'HxG': 1.03, 'AxG': 1.94, 'HS': 10, 'AS': 17, 'HST': 3, 'AST': 6, 'HF': 14, 'AF': 9, 'HC': 3, 'AC': 8,
         'HY': 3, 'AY': 1, 'HR': 0, 'AR': 0},
        {'Div': 'E0', 'Date': '29/11/2026', 'Time': '14:00', 'HomeTeam': 'Fulham', 'AwayTeam': 'Bournemouth',
         'FTHG': 1, 'FTAG': 2, 'FTR': 'A', 'HTHG': 1, 'HTAG': 1, 'HTR': 'D', 'Referee': 'R Jones',
         'HxG': 1.61, 'AxG': 1.28, 'HS': 14, 'AS': 11, 'HST': 5, 'AST': 4, 'HF': 9, 'AF': 12, 'HC': 5, 'AC': 4,
         'HY': 1, 'AY': 2, 'HR': 0, 'AR': 1},
        {'Div': 'E0', 'Date': '29/11/2026', 'Time': '14:00', 'HomeTeam': 'Sunderland', 'AwayTeam': 'Tottenham',
         'FTHG': 0, 'FTAG': 2, 'FTR': 'A', 'HTHG': 0, 'HTAG': 1, 'HTR': 'A', 'Referee': 'P Bankes',
         'HxG': 0.74, 'AxG': 2.11, 'HS': 8, 'AS': 16, 'HST': 2, 'AST': 7, 'HF': 13, 'AF': 10, 'HC': 2, 'AC': 7,
         'HY': 2, 'AY': 1, 'HR': 1, 'AR': 0},
    ]

    new_rows_df = pd.DataFrame(gw12_sunday_stats)
    existing_keys = set(zip(e0_df['HomeTeam'], e0_df['AwayTeam']))
    new_rows_df = new_rows_df[~new_rows_df.apply(lambda r: (r['HomeTeam'], r['AwayTeam']) in existing_keys, axis=1)]

    if not new_rows_df.empty:
        updated_e0 = pd.concat([e0_df, new_rows_df], ignore_index=True)
        updated_e0.to_csv(e0_path, index=False)
        print(f"Added {len(new_rows_df)} GW12 Sunday matches to {e0_path}. Total rows: {len(updated_e0)}")
    else:
        print("GW12 Sunday matches already in E0_2627.csv")

    print("=== 3. Updating dataset with recent matches ===")
    from src.feature_engineering import update_dataset_with_recent_matches
    completed_df, unplayed_df = update_dataset_with_recent_matches()
    print(f"Total completed matches: {len(completed_df)}")
    print(f"Total unplayed remaining fixtures: {len(unplayed_df)}")

    if not unplayed_df.empty:
        unplayed_df.to_csv('data/processed/unplayed_fixtures.csv', index=False)

    print("=== 4. Running pipeline v2 (10,000 simulations) ===")
    from src.pipeline_v2 import run_v2_pipeline
    run_v2_pipeline(run_sweeps=False)

    print("=== 5. Updating snapshots ===")
    preds_path = 'output/predictions.csv'
    history_path = 'output/predictions_history.csv'
    if os.path.exists(preds_path):
        current_preds = pd.read_csv(preds_path)
        current_preds['SnapshotDate'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        current_preds['CompletedMatchesCount'] = len(completed_df)
        if os.path.exists(history_path):
            history_df = pd.read_csv(history_path)
            updated_history = pd.concat([history_df, current_preds], ignore_index=True)
        else:
            updated_history = current_preds
        updated_history.to_csv(history_path, index=False)

    proj_path = 'output/final_table_projection.csv'
    standings_hist_path = 'output/standings_history.csv'
    if os.path.exists(proj_path):
        proj_snap = pd.read_csv(proj_path)
        proj_snap['SnapshotDate'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        proj_snap['CompletedMatchesCount'] = len(completed_df)
        if os.path.exists(standings_hist_path):
            s_hist = pd.read_csv(standings_hist_path)
            s_hist = s_hist[s_hist['CompletedMatchesCount'] != len(completed_df)]
            s_hist = pd.concat([s_hist, proj_snap], ignore_index=True)
        else:
            s_hist = proj_snap
        s_hist.to_csv(standings_hist_path, index=False)

    print("=== ALL UPDATES FINISHED SUCCESSFULLY ===")

if __name__ == '__main__':
    run_update()

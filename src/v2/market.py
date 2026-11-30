import os
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, brier_score_loss

def de_vig_odds(h_odds, d_odds, a_odds):
    """
    Remove the bookmaker's overround (vigorish) by basic normalization.
    Returns implied probabilities for Home Win, Draw, and Away Win.
    """
    if pd.isna(h_odds) or pd.isna(d_odds) or pd.isna(a_odds) or h_odds <= 0 or d_odds <= 0 or a_odds <= 0:
        # Fallback to uniform probabilities if odds are invalid/missing
        return 1/3., 1/3., 1/3.
        
    implied_h = 1.0 / h_odds
    implied_d = 1.0 / d_odds
    implied_a = 1.0 / a_odds
    
    overround = implied_h + implied_d + implied_a
    
    p_h = implied_h / overround
    p_d = implied_d / overround
    p_a = implied_a / overround
    
    return p_h, p_d, p_a


def de_vig_two_way(odds_a, odds_b):
    """Remove bookmaker overround from a two-way market (e.g. Over/Under 2.5)."""
    if pd.isna(odds_a) or pd.isna(odds_b) or odds_a <= 0 or odds_b <= 0:
        return None, None
    imp_a = 1.0 / float(odds_a)
    imp_b = 1.0 / float(odds_b)
    tot = imp_a + imp_b
    return imp_a / tot, imp_b / tot

def _attach_historical_odds_if_missing(df):
    """Load bookmaker closing odds from raw historical E0 CSVs if absent in df."""
    bookmakers = [
        ('AvgH', 'AvgD', 'AvgA'),
        ('BFEH', 'BFED', 'BFEA'),
        ('B365H', 'B365D', 'B365A'),
        ('PSH', 'PSD', 'PSA'),
        ('BWH', 'BWD', 'BWA'),
        ('IWH', 'IWD', 'IWA'),
        ('LBH', 'LBD', 'LBA')
    ]
    if any(all(c in df.columns for c in cols) for cols in bookmakers):
        return df

    raw_dir = 'data/raw/historical'
    if not os.path.exists(raw_dir) or 'Season' not in df.columns:
        return df

    from src.data_collection import clean_team_name
    odds_frames = []
    for season in df['Season'].dropna().unique():
        parts = str(season).split('-')
        if len(parts) != 2:
            continue
        code = f"{parts[0][-2:]}{parts[1][-2:]}"
        path = os.path.join(raw_dir, f"E0_{code}.csv")
        if os.path.exists(path):
            raw_df = pd.read_csv(path, on_bad_lines='skip').dropna(subset=['HomeTeam', 'AwayTeam']).copy()
            raw_df['Season'] = season
            raw_df['HomeTeam'] = raw_df['HomeTeam'].apply(clean_team_name)
            raw_df['AwayTeam'] = raw_df['AwayTeam'].apply(clean_team_name)
            keep = ['Season', 'HomeTeam', 'AwayTeam'] + [
                c for cols in bookmakers for c in cols if c in raw_df.columns
            ]
            odds_frames.append(raw_df[keep])

    if not odds_frames:
        return df

    odds_df = pd.concat(odds_frames, ignore_index=True).drop_duplicates(subset=['Season', 'HomeTeam', 'AwayTeam'])
    return df.merge(odds_df, on=['Season', 'HomeTeam', 'AwayTeam'], how='left')

def extract_market_probs(df):
    """
    Extract and de-vig market probabilities for a matches DataFrame.
    """
    df = _attach_historical_odds_if_missing(df)
    market_probs = []
    
    # Try different bookmakers in order of preference
    bookmakers = [
        ('AvgH', 'AvgD', 'AvgA'),
        ('BFEH', 'BFED', 'BFEA'),
        ('B365H', 'B365D', 'B365A'),
        ('PSH', 'PSD', 'PSA'),
        ('BWH', 'BWD', 'BWA'),
        ('IWH', 'IWD', 'IWA'),
        ('LBH', 'LBD', 'LBA')
    ]
    
    for idx, row in df.iterrows():
        p_h, p_d, p_a = 1/3., 1/3., 1/3.
        for h_col, d_col, a_col in bookmakers:
            if h_col in row and d_col in row and a_col in row:
                if not (pd.isna(row[h_col]) or pd.isna(row[d_col]) or pd.isna(row[a_col])):
                    p_h, p_d, p_a = de_vig_odds(row[h_col], row[d_col], row[a_col])
                    break
        market_probs.append([p_a, p_d, p_h])  # Align classes mapping: 0=A, 1=D, 2=H
        
    return np.array(market_probs)

def evaluate_market_benchmark(true_labels, model_probs, test_df):
    """
    Compare model's log-loss and Brier score vs. the betting market implied probabilities.
    true_labels: array of ints (0=A, 1=D, 2=H)
    model_probs: array of shape (N, 3) (columns: A, D, H)
    test_df: original matches DataFrame
    """
    # 1. Parse betting market probabilities
    market_probs = extract_market_probs(test_df)
    
    # Calculate Log-Loss
    model_loss = log_loss(true_labels, model_probs)
    market_loss = log_loss(true_labels, market_probs)
    
    # Calculate Brier score (Brier score is computed per class and averaged)
    # Convert true labels to one-hot encoding
    N = len(true_labels)
    true_one_hot = np.zeros((N, 3))
    true_one_hot[np.arange(N), true_labels] = 1.0
    
    model_brier = np.mean(np.sum((model_probs - true_one_hot)**2, axis=1)) / 3.0
    market_brier = np.mean(np.sum((market_probs - true_one_hot)**2, axis=1)) / 3.0
    
    # 2. Analyze disagreements
    # Disagreement: Euclidean distance between model & market probability distributions
    disagreements = np.linalg.norm(model_probs - market_probs, axis=1)
    
    # Model error: Euclidean distance between model predictions and true outcome
    model_errors = np.linalg.norm(model_probs - true_one_hot, axis=1)
    
    # Correlation coefficient between disagreement and error
    corr = np.corrcoef(disagreements, model_errors)[0, 1]
    
    print("\n--- BETTING MARKET BENCHMARK ---")
    print(f"Model Log-Loss:  {model_loss:.4f}  |  Market Log-Loss:  {market_loss:.4f}")
    print(f"Model Brier:     {model_brier:.4f}  |  Market Brier:     {market_brier:.4f}")
    print(f"Disagreement vs. Prediction Error Correlation: {corr:.4f}")
    
    return {
        'model_loss': model_loss,
        'market_loss': market_loss,
        'model_brier': model_brier,
        'market_brier': market_brier,
        'disagreement_error_correlation': corr,
        'market_probs': market_probs
    }


def _pick_first_valid(row, cols):
    for c in cols:
        if c in row and pd.notna(row[c]):
            val = float(row[c])
            if val > 1.0:
                return val
    return np.nan


def _load_odds_lookup(upcoming_odds_path='data/raw/upcoming_odds.csv', hist_e0_path='data/raw/historical/E0_2627.csv'):
    """Build (HomeTeam, AwayTeam) -> market odds dict prioritizing upcoming live odds."""
    from src.data_collection import clean_team_name

    odds_map = {}
    for path in (hist_e0_path, upcoming_odds_path):
        if not path or not os.path.exists(path):
            continue
        try:
            odf = pd.read_csv(path, on_bad_lines='skip').dropna(subset=['HomeTeam', 'AwayTeam']).copy()
            odf['HomeTeam'] = odf['HomeTeam'].apply(clean_team_name)
            odf['AwayTeam'] = odf['AwayTeam'].apply(clean_team_name)
            for _, row in odf.iterrows():
                odds_map[(row['HomeTeam'], row['AwayTeam'])] = row
        except Exception as e:
            print(f"Warning: could not parse market odds from {path}: {e}")
    return odds_map


def attach_market_value_edges(
    preds_df,
    upcoming_odds_path='data/raw/upcoming_odds.csv',
    hist_e0_path='data/raw/historical/E0_2627.csv',
    min_ev_threshold=2.0,
):
    """
    Enrich predictions DataFrame with model Implied Fair Odds, de-vigged bookmaker implied
    probabilities, best available decimal odds, model-vs-market edge (%), disagreement flag,
    and best +EV pick.
    """
    out = preds_df.copy()
    odds_map = _load_odds_lookup(upcoming_odds_path, hist_e0_path)

    cols_out = {
        'FairOddsH': [], 'FairOddsD': [], 'FairOddsA': [], 'FairOddsO25': [],
        'MarketHomeWin%': [], 'MarketDraw%': [], 'MarketAwayWin%': [], 'MarketOver2.5%': [],
        'BestOddsH': [], 'BestOddsD': [], 'BestOddsA': [], 'BestOddsO25': [],
        'EdgeHome%': [], 'EdgeDraw%': [], 'EdgeAway%': [], 'EdgeOver2.5%': [],
        'MarketDisagreement%': [], 'DisagreementFlag': [],
        'BestValuePick': [], 'BestValueEV%': [],
    }

    for _, row in out.iterrows():
        mod_h = float(row['HomeWin%'])
        mod_d = float(row['Draw%'])
        mod_a = float(row['AwayWin%'])
        mod_o25 = float(row['Over2.5%']) if ('Over2.5%' in row and pd.notna(row['Over2.5%'])) else np.nan

        cols_out['FairOddsH'].append(round(100.0 / max(0.5, mod_h), 2))
        cols_out['FairOddsD'].append(round(100.0 / max(0.5, mod_d), 2))
        cols_out['FairOddsA'].append(round(100.0 / max(0.5, mod_a), 2))
        cols_out['FairOddsO25'].append(round(100.0 / max(0.5, mod_o25), 2) if pd.notna(mod_o25) else np.nan)

        orow = odds_map.get((row['HomeTeam'], row['AwayTeam']))
        if orow is None:
            for k in cols_out:
                if k.startswith('FairOdds'):
                    continue
                cols_out[k].append(None if k in ('BestValuePick', 'DisagreementFlag') else np.nan)
            continue

        h_imp_odds = _pick_first_valid(orow, ['AvgH', 'BFEH', 'B365H', 'PSH', 'BWH'])
        d_imp_odds = _pick_first_valid(orow, ['AvgD', 'BFED', 'B365D', 'PSD', 'BWD'])
        a_imp_odds = _pick_first_valid(orow, ['AvgA', 'BFEA', 'B365A', 'PSA', 'BWA'])

        if pd.notna(h_imp_odds) and pd.notna(d_imp_odds) and pd.notna(a_imp_odds):
            mh, md, ma = de_vig_odds(h_imp_odds, d_imp_odds, a_imp_odds)
            mh_pct, md_pct, ma_pct = round(mh * 100.0, 2), round(md * 100.0, 2), round(ma * 100.0, 2)
        else:
            mh_pct = md_pct = ma_pct = np.nan

        best_h = _pick_first_valid(orow, ['MaxH', 'B365H', 'AvgH'])
        best_d = _pick_first_valid(orow, ['MaxD', 'B365D', 'AvgD'])
        best_a = _pick_first_valid(orow, ['MaxA', 'B365A', 'AvgA'])

        o25_imp = _pick_first_valid(orow, ['Avg>2.5', 'B365>2.5'])
        u25_imp = _pick_first_valid(orow, ['Avg<2.5', 'B365<2.5'])
        mo25_p, _ = de_vig_two_way(o25_imp, u25_imp)
        mo25_pct = round(mo25_p * 100.0, 2) if mo25_p is not None else np.nan
        best_o25 = _pick_first_valid(orow, ['Max>2.5', 'B365>2.5', 'Avg>2.5'])

        edge_h = round(mod_h - mh_pct, 2) if pd.notna(mh_pct) else np.nan
        edge_d = round(mod_d - md_pct, 2) if pd.notna(md_pct) else np.nan
        edge_a = round(mod_a - ma_pct, 2) if pd.notna(ma_pct) else np.nan
        edge_o25 = round(mod_o25 - mo25_pct, 2) if (pd.notna(mod_o25) and pd.notna(mo25_pct)) else np.nan

        if pd.notna(edge_h) and pd.notna(edge_d) and pd.notna(edge_a):
            max_disagree = round(max(abs(edge_h), abs(edge_d), abs(edge_a)), 2)
            flag = "Strong Disagreement" if max_disagree >= 10.0 else ("Moderate" if max_disagree >= 5.0 else "Aligned")
        else:
            max_disagree = np.nan
            flag = None

        candidates = []
        for label, mod_p, b_odds in (
            (f"{row['HomeTeam']} Win", mod_h, best_h),
            ("Draw", mod_d, best_d),
            (f"{row['AwayTeam']} Win", mod_a, best_a),
            ("Over 2.5 Goals", mod_o25, best_o25),
        ):
            if pd.notna(mod_p) and pd.notna(b_odds) and b_odds > 1.0:
                ev_pct = ((mod_p / 100.0) * float(b_odds) - 1.0) * 100.0
                candidates.append((ev_pct, f"{label} @ {b_odds:.2f} (+{ev_pct:.1f}% EV)"))

        if candidates:
            best_ev, best_str = max(candidates, key=lambda x: x[0])
            cols_out['BestValueEV%'].append(round(best_ev, 2))
            cols_out['BestValuePick'].append(best_str if best_ev >= min_ev_threshold else "No Edge")
        else:
            cols_out['BestValueEV%'].append(np.nan)
            cols_out['BestValuePick'].append(None)

        cols_out['MarketHomeWin%'].append(mh_pct)
        cols_out['MarketDraw%'].append(md_pct)
        cols_out['MarketAwayWin%'].append(ma_pct)
        cols_out['MarketOver2.5%'].append(mo25_pct)
        cols_out['BestOddsH'].append(round(best_h, 2) if pd.notna(best_h) else np.nan)
        cols_out['BestOddsD'].append(round(best_d, 2) if pd.notna(best_d) else np.nan)
        cols_out['BestOddsA'].append(round(best_a, 2) if pd.notna(best_a) else np.nan)
        cols_out['BestOddsO25'].append(round(best_o25, 2) if pd.notna(best_o25) else np.nan)
        cols_out['EdgeHome%'].append(edge_h)
        cols_out['EdgeDraw%'].append(edge_d)
        cols_out['EdgeAway%'].append(edge_a)
        cols_out['EdgeOver2.5%'].append(edge_o25)
        cols_out['MarketDisagreement%'].append(max_disagree)
        cols_out['DisagreementFlag'].append(flag)

    for k, vals in cols_out.items():
        out[k] = vals
    return out

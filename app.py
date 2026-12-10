import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Set page config
st.set_page_config(
    page_title="EPL Season Predictor 2026/27",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Theme with Glowing Accents)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

h1, h2, h3 {
    font-family: 'Outfit', sans-serif;
    font-weight: 800;
}

/* Main title styling with gradient */
.main-title {
    font-size: 3rem;
    background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
    text-shadow: 0 4px 12px rgba(0, 242, 254, 0.15);
}

.subtitle {
    font-size: 1.2rem;
    color: #94a3b8;
    margin-bottom: 2rem;
}

/* Glassmorphism KPI card */
.kpi-card {
    background: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    text-align: center;
    transition: transform 0.3s ease, border-color 0.3s ease;
}

.kpi-card:hover {
    transform: translateY(-5px);
    border-color: rgba(0, 242, 254, 0.3);
}

.kpi-val {
    font-size: 2.5rem;
    font-weight: 800;
    font-family: 'Outfit', sans-serif;
    background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}

.kpi-label {
    font-size: 0.8rem;
    color: #94a3b8;
    text-transform: uppercase;
    font-weight: 700;
    letter-spacing: 1.5px;
}
</style>
""", unsafe_allow_html=True)

# Helper function to load simulated and live data
def load_data():
    preds_path = 'output/predictions.csv'
    standings_path = 'output/final_table_projection.csv'
    squad_path = 'data/raw/squad_values.csv'
    transfers_path = 'data/raw/transfers.csv'
    hist_path = 'data/processed/historical_results.csv'
    
    preds_df = pd.read_csv(preds_path) if os.path.exists(preds_path) else None
    if preds_df is not None and not preds_df.empty:
        from src.v2.market import attach_market_value_edges
        preds_df = attach_market_value_edges(preds_df)
    standings_df = pd.read_csv(standings_path) if os.path.exists(standings_path) else None
    squad_df = pd.read_csv(squad_path) if os.path.exists(squad_path) else None
    transfers_df = pd.read_csv(transfers_path) if os.path.exists(transfers_path) else None
    hist_df = pd.read_csv(hist_path) if os.path.exists(hist_path) else None
    
    # Compute live standings from fixtures_raw.csv (matches played with actual scorelines)
    from src.data_collection import parse_completed_fixtures_from_raw
    completed_df, unplayed_df = parse_completed_fixtures_from_raw('data/raw')
    
    live_df = None
    if not completed_df.empty:
        teams = sorted(list(set(standings_df['Team']) if standings_df is not None else set(completed_df['HomeTeam'])))
        stats = {t: {'Team': t, 'P': 0, 'W': 0, 'D': 0, 'L': 0, 'GF': 0, 'GA': 0, 'GD': 0, 'Pts': 0, 'Form': []} for t in teams}
        
        c_df = completed_df.copy()
        c_df['Date'] = pd.to_datetime(c_df['Date'])
        c_df = c_df.sort_values('Date').reset_index(drop=True)
        
        for _, row in c_df.iterrows():
            h = row['HomeTeam']
            a = row['AwayTeam']
            hg = int(row['FTHG'])
            ag = int(row['FTAG'])
            
            if h in stats and a in stats:
                stats[h]['P'] += 1
                stats[a]['P'] += 1
                stats[h]['GF'] += hg
                stats[h]['GA'] += ag
                stats[a]['GF'] += ag
                stats[a]['GA'] += hg
                stats[h]['GD'] += (hg - ag)
                stats[a]['GD'] += (ag - hg)
                
                if hg > ag:
                    stats[h]['W'] += 1
                    stats[h]['Pts'] += 3
                    stats[h]['Form'].append('W')
                    stats[a]['L'] += 1
                    stats[a]['Form'].append('L')
                elif ag > hg:
                    stats[a]['W'] += 1
                    stats[a]['Pts'] += 3
                    stats[a]['Form'].append('W')
                    stats[h]['L'] += 1
                    stats[h]['Form'].append('L')
                else:
                    stats[h]['D'] += 1
                    stats[h]['Pts'] += 1
                    stats[h]['Form'].append('D')
                    stats[a]['D'] += 1
                    stats[a]['Pts'] += 1
                    stats[a]['Form'].append('D')
                    
        for t in stats:
            recent = stats[t]['Form'][-6:]
            stats[t]['RecentForm'] = " ".join(recent) if recent else "-"
            
        live_df = pd.DataFrame(list(stats.values()))
        live_df = live_df.sort_values(by=['Pts', 'GD', 'GF'], ascending=[False, False, False]).reset_index(drop=True)
        live_df['Rank'] = live_df.index + 1
        
    return preds_df, standings_df, squad_df, transfers_df, hist_df, live_df, completed_df

preds_df, standings_df, squad_df, transfers_df, hist_df, live_df, completed_df = load_data()

# Check if data exists
if standings_df is None or preds_df is None:
    st.error("Error: Simulation outputs not found in `/output/`. Please run the pipeline script first using the terminal command: `python -m src.pipeline_v2`")
    st.stop()

# Header Section
st.markdown('<div class="main-title">EPL Season Predictor 2026/27</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">10,000 Monte Carlo Season Simulations Blending Dixon-Coles Poisson & XGBoost Models</div>', unsafe_allow_html=True)

# Top KPIs
col1, col2, col3 = st.columns(3)

# Find top title winner
title_fav = standings_df.iloc[0]
top4_fav = standings_df.sort_values('Top4%', ascending=False).iloc[0]
relegation_danger = standings_df.sort_values('Relegated%', ascending=False).iloc[0]

with col1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-val">{title_fav['Team']}</div>
        <div class="kpi-label"> Title Favorite ({title_fav['TitleWin%']:.1f}%)</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-val">{top4_fav['Team']}</div>
        <div class="kpi-label"> Top 4 Lock ({top4_fav['Top4%']:.1f}%)</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-val">{relegation_danger['Team']}</div>
        <div class="kpi-label"> Relegation Danger ({relegation_danger['Relegated%']:.1f}%)</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# Tabs Setup
tab1, tab2, tab3, tab_fdr, tab_h2h, tab_fpl, tab_transfers, tab4, tab_calib, tab5 = st.tabs([
    " Standings (Live & Projected)", 
    " Standing Distributions", 
    " Match Predictions", 
    " Club Profile & FDR",
    " Head-to-Head Simulator",
    " FPL Assistant",
    " Squad Transfers & Signings",
    " Narrative Insights",
    " Model Calibration & Accuracy",
    " What-If Sandbox"
])

# ------------------------------------------------------------------------------
# TAB 1: LEAGUE STANDINGS (LIVE, PROJECTED & COMPARISON)
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Premier League Standings")
    
    col_t_mode, col_space = st.columns([3, 1])
    with col_t_mode:
        table_mode = st.radio(
            "Standings View Mode:",
            ["Projected Final Table", "Current Live Standings (Played So Far)", "Side-by-Side (Current vs. Projected)"],
            horizontal=True,
            key="standings_view_mode"
        )
    
    if table_mode == "Projected Final Table":
        st.write("This table shows the median final points, goal difference, and ranks across 10,000 simulations, together with 90% confidence intervals.")
        display_df = standings_df.copy()
        display_df.columns = [
            'Team', 'Exp Points', 'Points Range (90% CI)', 'Exp GD', 
            'GD Range', 'Exp Rank', 'Rank Range', 'Title Win %', 'Top 4 %', 'Relegation %'
        ]
        styler = display_df.style.background_gradient(
            subset=['Title Win %', 'Top 4 %'], cmap='Blues'
        ).background_gradient(
            subset=['Relegation %'], cmap='Reds'
        ).format({
            'Title Win %': '{:.2f}%',
            'Top 4 %': '{:.2f}%',
            'Relegation %': '{:.2f}%'
        })
        st.dataframe(styler, width='stretch', height=730)
        st.download_button(
            "⬇️ Download Projected Standings (CSV)",
            data=standings_df.to_csv(index=False).encode('utf-8'),
            file_name="epl_2627_projected_standings.csv",
            mime="text/csv",
            key="dl_proj_standings"
        )
        
    elif table_mode == "Current Live Standings (Played So Far)":
        if live_df is not None and not live_df.empty:
            matches_count = len(completed_df) if completed_df is not None else 0
            st.write(f"Actual Premier League table based on **{matches_count} completed matches** recorded in the 2026/27 campaign.")
            
            # KPI Cards
            col_k1, col_k2, col_k3, col_k4 = st.columns(4)
            with col_k1:
                st.markdown(f"""
                <div class="kpi-card" style="padding: 16px;">
                    <div style="font-size: 1.8rem; font-weight: 800; color: #00f2fe;">{matches_count} / 380</div>
                    <div class="kpi-label">Matches Completed</div>
                </div>
                """, unsafe_allow_html=True)
            with col_k2:
                leader = live_df.iloc[0]
                st.markdown(f"""
                <div class="kpi-card" style="padding: 16px;">
                    <div style="font-size: 1.8rem; font-weight: 800; color: #10b981;">{leader['Team']}</div>
                    <div class="kpi-label">Current Leader ({leader['Pts']} pts)</div>
                </div>
                """, unsafe_allow_html=True)
            with col_k3:
                top_gf = live_df.sort_values('GF', ascending=False).iloc[0]
                st.markdown(f"""
                <div class="kpi-card" style="padding: 16px;">
                    <div style="font-size: 1.8rem; font-weight: 800; color: #38bdf8;">{top_gf['Team']}</div>
                    <div class="kpi-label">Best Attack ({top_gf['GF']} goals)</div>
                </div>
                """, unsafe_allow_html=True)
            with col_k4:
                top_ga = live_df.sort_values('GA', ascending=True).iloc[0]
                st.markdown(f"""
                <div class="kpi-card" style="padding: 16px;">
                    <div style="font-size: 1.8rem; font-weight: 800; color: #a855f7;">{top_ga['Team']}</div>
                    <div class="kpi-label">Best Defense ({top_ga['GA']} conceded)</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.write("")
            display_live = live_df[['Rank', 'Team', 'P', 'W', 'D', 'L', 'GF', 'GA', 'GD', 'Pts', 'RecentForm']].copy()
            display_live = display_live.rename(columns={'RecentForm': 'Form (Last 6)'})
            
            styler_live = display_live.style.background_gradient(
                subset=['Pts', 'GD'], cmap='Blues'
            )
            st.dataframe(styler_live, width='stretch', height=730, hide_index=True)
            st.download_button(
                "⬇️ Download Live Standings (CSV)",
                data=display_live.to_csv(index=False).encode('utf-8'),
                file_name="epl_2627_live_standings.csv",
                mime="text/csv",
                key="dl_live_standings"
            )
        else:
            st.info("No completed match results recorded in the fixtures feed yet.")
            
    else:  # Side-by-Side (Current vs. Projected)
        if live_df is not None and standings_df is not None:
            st.write("Compare current positions against final projected finishes to identify overperformers and comeback candidates.")
            
            comp = pd.merge(
                live_df[['Rank', 'Team', 'P', 'Pts', 'GD']],
                standings_df[['Team', 'ExpectedRank', 'ExpectedPoints', 'ExpectedGD', 'TitleWin%', 'Top4%', 'Relegated%']],
                on='Team'
            )
            comp = comp.rename(columns={
                'Rank': 'Live Rank',
                'Pts': 'Live Pts',
                'ExpectedRank': 'Proj Rank',
                'ExpectedPoints': 'Proj Pts',
                'ExpectedGD': 'Proj GD'
            })
            comp['Rank Delta'] = comp['Live Rank'] - comp['Proj Rank']
            def format_delta(d):
                if d > 0:
                    return f"▲ +{d} (Climb)"
                elif d < 0:
                    return f"▼ {d} (Fall)"
                return "= (Steady)"
            comp['Trajectory'] = comp['Rank Delta'].apply(format_delta)
            comp['Pts to Add'] = comp['Proj Pts'] - comp['Live Pts']
            comp = comp.sort_values('Live Rank').reset_index(drop=True)
            
            show_cols = ['Live Rank', 'Team', 'P', 'Live Pts', 'Proj Pts', 'Pts to Add', 'Proj Rank', 'Trajectory', 'TitleWin%', 'Top4%', 'Relegated%']
            st.dataframe(
                comp[show_cols].style.background_gradient(
                    subset=['Live Pts', 'Proj Pts'], cmap='Blues'
                ).background_gradient(
                    subset=['TitleWin%', 'Top4%'], cmap='Greens'
                ).background_gradient(
                    subset=['Relegated%'], cmap='Reds'
                ).format({
                    'Live Pts': '{:.0f}',
                    'Proj Pts': '{:.1f}',
                    'Pts to Add': '{:+.1f}',
                    'TitleWin%': '{:.1f}%',
                    'Top4%': '{:.1f}%',
                    'Relegated%': '{:.1f}%'
                }),
                width='stretch',
                height=730,
                hide_index=True
            )
            
            st.write("---")
            st.subheader(" Current Rank vs. Projected Final Position")
            fig_comp = px.scatter(
                comp,
                x='Live Rank',
                y='Proj Rank',
                text='Team',
                size='TitleWin%',
                color='Rank Delta',
                color_continuous_scale='RdYlGn',
                labels={'Live Rank': 'Current Position', 'Proj Rank': 'Projected Final Position'}
            )
            fig_comp.add_shape(
                type="line", line=dict(dash="dash", color="rgba(255,255,255,0.25)"),
                x0=1, y0=1, x1=20, y1=20
            )
            fig_comp.update_traces(textposition='top center')
            fig_comp.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e2e8f0'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', dtick=1, autorange="reversed"),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)', dtick=1, autorange="reversed"),
                height=550,
                margin=dict(l=40, r=40, t=20, b=20)
            )
            st.plotly_chart(fig_comp, width='stretch')

# ------------------------------------------------------------------------------
# TAB 2: STANDING DISTRIBUTIONS (CHARTS)
# ------------------------------------------------------------------------------
with tab2:
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("Expected Points Range per Team")
        
        # Parse points range for error bars
        # points range format: "MIN-MAX"
        pts_min = []
        pts_max = []
        for r in standings_df['PointsRange']:
            mn, mx = map(float, r.split('-'))
            pts_min.append(mn)
            pts_max.append(mx)
            
        standings_df['PointsMin'] = pts_min
        standings_df['PointsMax'] = pts_max
        standings_df['ErrorMinus'] = standings_df['ExpectedPoints'] - standings_df['PointsMin']
        standings_df['ErrorPlus'] = standings_df['PointsMax'] - standings_df['ExpectedPoints']
        
        # Bar chart with error bars
        fig_pts = go.Figure()
        fig_pts.add_trace(go.Bar(
            name='Expected Points',
            x=standings_df['Team'],
            y=standings_df['ExpectedPoints'],
            error_y=dict(
                type='data',
                symmetric=False,
                array=standings_df['ErrorPlus'],
                arrayminus=standings_df['ErrorMinus'],
                color='#ef4444'
            ),
            marker=dict(
                color=standings_df['ExpectedPoints'],
                colorscale='Viridis',
                line=dict(width=1, color='rgba(255,255,255,0.1)')
            )
        ))
        
        fig_pts.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)', tickangle=-45),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title="Points"),
            height=500,
            margin=dict(l=40, r=40, t=20, b=20)
        )
        st.plotly_chart(fig_pts, width='stretch')
        
    with col_chart2:
        st.subheader("Title Win Probability (%)")
        
        title_teams = standings_df[standings_df['TitleWin%'] > 0.1].sort_values('TitleWin%', ascending=True)
        
        fig_title = px.bar(
            title_teams,
            y='Team',
            x='TitleWin%',
            orientation='h',
            color='TitleWin%',
            color_continuous_scale='teal',
            labels={'TitleWin%': 'Title Probability (%)'}
        )
        
        fig_title.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
            coloraxis_showscale=False,
            height=500,
            margin=dict(l=40, r=40, t=20, b=20)
        )
        st.plotly_chart(fig_title, width='stretch')

# ------------------------------------------------------------------------------
# TAB 3: MATCH PREDICTIONS
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Match-by-Match Probabilities")
    st.write("Browse win/draw/loss odds and the most likely scoreline for all 380 upcoming fixtures.")
    
    # Filters
    col_f1, col_f2, col_f3 = st.columns([1, 1, 1.5])
    with col_f1:
        matchday_filter = st.selectbox(
            "Matchday", 
            ["All"] + sorted(list(preds_df['MatchDay'].unique()))
        )
    with col_f2:
        status_options = ["All"]
        if 'Status' in preds_df.columns:
            status_options += sorted(list(preds_df['Status'].dropna().unique()))
        status_filter = st.selectbox("Status", status_options)
    with col_f3:
        team_search = st.text_input("Filter by Team Name").strip()
        
    # Apply filters
    filtered_preds = preds_df.copy()
    if matchday_filter != "All":
        filtered_preds = filtered_preds[filtered_preds['MatchDay'] == matchday_filter]
        
    if status_filter != "All" and 'Status' in filtered_preds.columns:
        filtered_preds = filtered_preds[filtered_preds['Status'] == status_filter]
        
    if team_search:
        filtered_preds = filtered_preds[
            filtered_preds['HomeTeam'].str.contains(team_search, case=False) | 
            filtered_preds['AwayTeam'].str.contains(team_search, case=False)
        ]
        
    # Render table or cards
    if len(filtered_preds) == 0:
        st.info("No matches found matching the criteria.")
    else:
        # Display as a styled table
        display_preds = filtered_preds.copy()
        display_preds = display_preds.rename(columns={
            'MatchDay': 'GW',
            'HomeTeam': 'Home Team',
            'AwayTeam': 'Away Team',
            'ActualScore': 'Actual Score',
            'HomeWin%': 'Home Win %',
            'Draw%': 'Draw %',
            'AwayWin%': 'Away Win %',
            'MostLikelyScore': 'Predicted / Final Score',
            'Over2.5%': 'Over 2.5 %',
            'BTTS%': 'BTTS %',
            'HomeCleanSheet%': 'Home CS %',
            'AwayCleanSheet%': 'Away CS %',
            'DisagreementFlag': 'Market Signal',
            'BestValuePick': 'Market Value Pick',
        })
        
        # Select columns to display
        pref_cols = [
            'GW', 'Date', 'Home Team', 'Away Team', 'Status', 'Actual Score',
            'Home Win %', 'Draw %', 'Away Win %', 'Predicted / Final Score',
            'Over 2.5 %', 'BTTS %', 'Home CS %', 'Away CS %', 'Market Signal', 'Market Value Pick'
        ]
        cols_to_show = [c for c in pref_cols if c in display_preds.columns]
        fmt_map = {
            'Home Win %': '{:.1f}%',
            'Draw %': '{:.1f}%',
            'Away Win %': '{:.1f}%',
            'Over 2.5 %': '{:.1f}%',
            'BTTS %': '{:.1f}%',
            'Home CS %': '{:.1f}%',
            'Away CS %': '{:.1f}%',
            'Actual Score': lambda v: '-' if pd.isna(v) or v is None else str(v),
            'Market Signal': lambda v: '-' if pd.isna(v) or v is None else str(v),
            'Market Value Pick': lambda v: '-' if pd.isna(v) or v is None else str(v),
        }
        fmt_map = {k: v for k, v in fmt_map.items() if k in cols_to_show}
        
        st.dataframe(
            display_preds[cols_to_show].style.format(fmt_map), 
            width='stretch', 
            height=430,
            hide_index=True
        )
        st.download_button(
            "⬇️ Download Filtered Match Predictions & Edges (CSV)",
            data=filtered_preds.to_csv(index=False).encode('utf-8'),
            file_name="epl_2627_filtered_predictions.csv",
            mime="text/csv",
            key="dl_filtered_preds"
        )
        
        # Interactive Match Detail card showing explainability breakdown
        st.write("---")
        st.subheader("🔍 Match Prediction Driver Inspector")
        st.write("Select any match from the filtered list below to view the human-readable explanation, implied fair odds, secondary markets, and bookmaker edge comparison.")
        
        fixture_options = filtered_preds.index.tolist()
        if fixture_options:
            def format_option(i):
                r = filtered_preds.loc[i]
                status_badge = f"[{r['Status']}] " if 'Status' in r and pd.notna(r['Status']) else ""
                score_badge = f" ({r['ActualScore']})" if 'ActualScore' in r and pd.notna(r['ActualScore']) else ""
                return f"{status_badge}GW {r['MatchDay']}: {r['HomeTeam']} vs. {r['AwayTeam']}{score_badge}"
                
            selected_idx = st.selectbox(
                "Select Match to Inspect:", 
                fixture_options,
                format_func=format_option
            )
            
            match_row = filtered_preds.loc[selected_idx]
            
            if 'Status' in match_row and match_row['Status'] == 'Completed':
                st.success(f" **Completed Match** | Score: **{match_row.get('ActualScore', '-')}** | Date: **{match_row['Date']}**")
            
            col_o1, col_o2, col_o3 = st.columns(3)
            with col_o1:
                fh = match_row.get('FairOddsH', round(100.0 / max(0.5, float(match_row['HomeWin%'])), 2))
                st.metric(label=f" {match_row['HomeTeam']} Win % (Fair Odds: {fh:.2f})", value=f"{match_row['HomeWin%']:.1f}%")
            with col_o2:
                fd = match_row.get('FairOddsD', round(100.0 / max(0.5, float(match_row['Draw%'])), 2))
                st.metric(label=f" Draw % (Fair Odds: {fd:.2f})", value=f"{match_row['Draw%']:.1f}%")
            with col_o3:
                fa = match_row.get('FairOddsA', round(100.0 / max(0.5, float(match_row['AwayWin%'])), 2))
                st.metric(label=f" {match_row['AwayTeam']} Win % (Fair Odds: {fa:.2f})", value=f"{match_row['AwayWin%']:.1f}%")

            if 'Over2.5%' in match_row and pd.notna(match_row['Over2.5%']):
                col_s1, col_s2, col_s3, col_s4 = st.columns(4)
                with col_s1:
                    ehg = match_row.get('ExpHomeGoals', np.nan)
                    eag = match_row.get('ExpAwayGoals', np.nan)
                    exp_str = f"{ehg:.2f} - {eag:.2f}" if (pd.notna(ehg) and pd.notna(eag)) else "-"
                    st.metric("Expected Goals (H - A)", exp_str)
                with col_s2:
                    st.metric("Over / Under 2.5 %", f"{match_row['Over2.5%']:.1f}% / {match_row.get('Under2.5%', 100.0 - match_row['Over2.5%']):.1f}%")
                with col_s3:
                    st.metric("BTTS (Yes) %", f"{match_row['BTTS%']:.1f}%")
                with col_s4:
                    h_cs = match_row.get('HomeCleanSheet%', np.nan)
                    a_cs = match_row.get('AwayCleanSheet%', np.nan)
                    cs_str = f"{h_cs:.1f}% / {a_cs:.1f}%" if (pd.notna(h_cs) and pd.notna(a_cs)) else "-"
                    st.metric("Clean Sheet % (H / A)", cs_str)

            if 'MarketHomeWin%' in match_row and pd.notna(match_row['MarketHomeWin%']):
                if match_row.get('DisagreementFlag') == "Strong Disagreement":
                    st.warning(f"⚠️ **Strong Model vs. Market Disagreement** ({match_row['MarketDisagreement%']:.1f}% max probability gap vs. de-vigged bookmaker odds)")
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                with col_m1:
                    st.metric("Mkt Implied Home %", f"{match_row['MarketHomeWin%']:.1f}%", delta=f"{match_row['EdgeHome%']:+.1f}% vs Mkt")
                with col_m2:
                    st.metric("Mkt Implied Draw %", f"{match_row['MarketDraw%']:.1f}%", delta=f"{match_row['EdgeDraw%']:+.1f}% vs Mkt")
                with col_m3:
                    st.metric("Mkt Implied Away %", f"{match_row['MarketAwayWin%']:.1f}%", delta=f"{match_row['EdgeAway%']:+.1f}% vs Mkt")
                with col_m4:
                    pick_val = match_row.get('BestValuePick') or "No Edge"
                    st.metric("Best Market Value", str(pick_val))

                if 'MarketAHLine' in match_row and pd.notna(match_row['MarketAHLine']) and pd.notna(match_row.get('MarketAHHome%')):
                    ah_l = float(match_row['MarketAHLine'])
                    st.caption(
                        f"**Asian Handicap ({match_row['HomeTeam']} {ah_l:+.2g})**: "
                        f"Model Cover `{match_row['HomeAHWin%']:.1f}%` (Fair `{match_row['FairOddsAHH']:.2f}`) vs. "
                        f"Market `{match_row['MarketAHHome%']:.1f}%` (Edge `{match_row['EdgeAHH%']:+.1f}%` | Best Odds `{match_row.get('BestOddsAHH', np.nan):.2f}`)"
                    )
                
            # Render explanation
            explanation_text = match_row.get('Explanation', 'No explanation generated for this match.')
            st.info(f" **Model Factors & Explanations**:\n\n{explanation_text}")

            if os.path.exists('data/raw/injuries_mock.csv') and match_row.get('Status') != 'Completed':
                inj_all = pd.read_csv('data/raw/injuries_mock.csv')
                m_dt = pd.to_datetime(match_row['Date'], errors='coerce')
                if pd.notna(m_dt) and not inj_all.empty:
                    inj_all['StartDate'] = pd.to_datetime(inj_all['StartDate'], errors='coerce')
                    inj_all['EndDate'] = pd.to_datetime(inj_all['EndDate'], errors='coerce')
                    m_abs = inj_all[
                        inj_all['Team'].isin([match_row['HomeTeam'], match_row['AwayTeam']])
                        & (inj_all['StartDate'] <= m_dt)
                        & (inj_all['EndDate'] >= m_dt)
                    ].copy()
                    if not m_abs.empty:
                        m_abs['EndDate'] = m_abs['EndDate'].dt.strftime('%Y-%m-%d')
                        abs_cols = [c for c in ('Team', 'Player', 'Position', 'Status', 'Chance%', 'News', 'EndDate') if c in m_abs.columns]
                        st.markdown("##### 🚑 Players Injured, Suspended, or Doubtful for This Fixture")
                        st.dataframe(m_abs[abs_cols], width='stretch', hide_index=True, height=min(240, 40 + 35 * len(m_abs)))

        # Value Edge Scanner (+EV Finder) & Strongest Disagreement Flags across matches with bookmaker odds
        if 'BestValueEV%' in preds_df.columns and 'Status' in preds_df.columns:
            val_df = preds_df[preds_df['BestValueEV%'].notna()].copy()
            if not val_df.empty:
                st.write("---")
                st.subheader("💎 Model vs. Market Value Edge Scanner (+EV Finder)")
                c_scan1, c_scan2 = st.columns(2)
                with c_scan1:
                    scan_scope = st.radio("Fixtures Scope:", ["Scheduled Only", "All With Bookmaker Odds"], horizontal=True, key="edge_scan_scope")
                with c_scan2:
                    scan_sort = st.radio("Rank By:", ["Highest Expected Value (+EV %)", "Strongest Market Disagreement (%)"], horizontal=True, key="edge_scan_sort")

                if scan_scope == "Scheduled Only":
                    val_df = val_df[val_df['Status'] == 'Scheduled']
                sort_col = 'BestValueEV%' if scan_sort.startswith("Highest") else 'MarketDisagreement%'
                if not val_df.empty:
                    val_df = val_df.sort_values(sort_col, ascending=False)
                    v_cols = [
                        'MatchDay', 'Date', 'HomeTeam', 'AwayTeam', 'Status',
                        'HomeWin%', 'FairOddsH', 'MarketHomeWin%', 'BestOddsH',
                        'Over2.5%', 'MarketOver2.5%', 'MarketAHLine', 'HomeAHWin%', 'MarketAHHome%',
                        'MarketDisagreement%', 'DisagreementFlag',
                        'BestValuePick', 'BestValueEV%'
                    ]
                    v_cols = [c for c in v_cols if c in val_df.columns]
                    v_fmt = {c: '{:.1f}%' for c in v_cols if c.endswith('%')}
                    for oc in ('FairOddsH', 'BestOddsH'):
                        if oc in v_cols:
                            v_fmt[oc] = '{:.2f}'
                    if 'MarketAHLine' in v_cols:
                        v_fmt['MarketAHLine'] = lambda v: '-' if pd.isna(v) else f'{v:+.2g}'
                    if 'BestValueEV%' in v_fmt:
                        v_fmt['BestValueEV%'] = '{:+.2f}%'
                    st.dataframe(val_df[v_cols].style.format(v_fmt), width='stretch', height=320, hide_index=True)
                else:
                    st.info("No scheduled fixtures currently have published bookmaker odds; switch scope to view recent Gameweek closing market benchmarks.")


# ------------------------------------------------------------------------------
# TAB FDR & CLUB PROFILE: FIXTURE DIFFICULTY MATRIX & CLUB DEEP-DIVE
# ------------------------------------------------------------------------------
with tab_fdr:
    st.subheader("📅 Fixture Difficulty Rating (FDR) Matrix & Club Deep-Dive")

    elos_map = {}
    if os.path.exists('data/processed/final_elos.csv'):
        f_elo_df = pd.read_csv('data/processed/final_elos.csv')
        elos_map = dict(zip(f_elo_df['Team'], f_elo_df['Elo']))

    st.markdown("### 🚦 Fixture Difficulty Matrix (Next 5–8 Gameweeks)")
    st.write("Ratings scale from **1.0 (Easiest)** to **5.0 (Hardest)** based on opponent current Elo (adjusted for Home/Away venue) and predicted non-win probability. Clubs are sorted from easiest upcoming run-in to hardest.")
    fdr_gws = st.slider("Upcoming Gameweeks Window", min_value=5, max_value=8, value=6, key="fdr_window_slider")

    from src.v2.fpl_assistant import compute_fdr_matrix
    fdr_labels_df, fdr_scores_df, fdr_summary_df = compute_fdr_matrix(preds_df, elos_map, num_gws=fdr_gws)

    if not fdr_scores_df.empty:
        fix_cols = [c for c in fdr_scores_df.columns if c != 'Team']
        z_fdr = fdr_scores_df[fix_cols].to_numpy(dtype=float)
        text_fdr = fdr_labels_df[fix_cols].to_numpy(dtype=str)
        teams_fdr = fdr_scores_df['Team'].tolist()

        fig_fdr = go.Figure(data=go.Heatmap(
            z=z_fdr,
            x=fix_cols,
            y=teams_fdr,
            text=text_fdr,
            texttemplate="%{text}",
            textfont=dict(size=10, color="white"),
            colorscale="RdYlGn_r",
            zmin=1.0,
            zmax=5.0,
            colorbar=dict(title="FDR (1–5)")
        ))
        fig_fdr.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e2e8f0'),
            yaxis=dict(autorange="reversed"),
            height=680,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_fdr, width='stretch')

    st.write("---")
    st.markdown("### 🏟️ Club Deep-Dive & Team Profile")
    club_list = sorted(list(standings_df['Team'].unique()))
    selected_club = st.selectbox("Select Club to Inspect:", club_list, key="club_profile_selector")

    club_live = live_df[live_df['Team'] == selected_club].iloc[0] if (live_df is not None and (live_df['Team'] == selected_club).any()) else None
    club_proj = standings_df[standings_df['Team'] == selected_club].iloc[0]
    top4_cutoff_pts = float(standings_df.iloc[3]['ExpectedPoints']) if len(standings_df) >= 4 else 65.0
    safety_cutoff_pts = float(standings_df.iloc[16]['ExpectedPoints']) if len(standings_df) >= 17 else 39.0

    sched_club = preds_df[
        (preds_df['Status'] == 'Scheduled') &
        ((preds_df['HomeTeam'] == selected_club) | (preds_df['AwayTeam'] == selected_club))
    ].copy() if (preds_df is not None and 'Status' in preds_df.columns) else pd.DataFrame()
    rem_games = len(sched_club)
    live_pts = int(club_live['Pts']) if club_live is not None else 0
    live_rank_str = f"#{int(club_live['Rank'])} ({live_pts} pts)" if club_live is not None else "N/A"
    club_elo_val = elos_map.get(selected_club, 1500.0)

    top4_need = max(0.0, top4_cutoff_pts - live_pts)
    surv_need = max(0.0, safety_cutoff_pts - live_pts)
    top4_ppg = top4_need / rem_games if rem_games > 0 else 0.0
    surv_ppg = surv_need / rem_games if rem_games > 0 else 0.0

    cp1, cp2, cp3, cp4 = st.columns(4)
    with cp1:
        st.metric("Current Live Standing", live_rank_str)
    with cp2:
        st.metric("Current Elo Rating", f"{club_elo_val:.1f}", delta=f"Proj Pts: {club_proj['ExpectedPoints']:.1f}")
    with cp3:
        st.metric(f"Top 4 Target (~{top4_cutoff_pts:.0f} pts)", f"+{top4_need:.0f} pts needed", delta=f"{top4_ppg:.2f} PPG over {rem_games} gms")
    with cp4:
        st.metric(f"Survival Target (~{safety_cutoff_pts:.0f} pts)", f"+{surv_need:.0f} pts needed", delta=f"{surv_ppg:.2f} PPG over {rem_games} gms")

    if os.path.exists('data/processed/matches_with_features.csv'):
        mwf_cols = ['Season', 'Date', 'HomeTeam', 'AwayTeam', 'HomeElo', 'AwayElo', 'HomeRollingXG', 'HomeRollingXGA', 'AwayRollingXG', 'AwayRollingXGA']
        mwf_avail = pd.read_csv('data/processed/matches_with_features.csv', nrows=0).columns.tolist()
        mwf_df = pd.read_csv('data/processed/matches_with_features.csv', usecols=[c for c in mwf_cols if c in mwf_avail])
        mwf_2627 = mwf_df[(mwf_df['Season'] == '2026-2027') & ((mwf_df['HomeTeam'] == selected_club) | (mwf_df['AwayTeam'] == selected_club))].copy()
        if not mwf_2627.empty:
            mwf_2627['Date'] = pd.to_datetime(mwf_2627['Date'])
            mwf_2627 = mwf_2627.sort_values('Date').reset_index(drop=True)
            mwf_2627['TeamElo'] = np.where(mwf_2627['HomeTeam'] == selected_club, mwf_2627['HomeElo'], mwf_2627['AwayElo'])
            mwf_2627['RollingXG'] = np.where(mwf_2627['HomeTeam'] == selected_club, mwf_2627.get('HomeRollingXG', 1.3), mwf_2627.get('AwayRollingXG', 1.3))
            mwf_2627['RollingXGA'] = np.where(mwf_2627['HomeTeam'] == selected_club, mwf_2627.get('HomeRollingXGA', 1.3), mwf_2627.get('AwayRollingXGA', 1.3))

            c_tr1, c_tr2 = st.columns(2)
            with c_tr1:
                fig_elo = px.line(mwf_2627, x='Date', y='TeamElo', markers=True, title=f"{selected_club} — 2026/27 Elo Trajectory")
                fig_elo.update_traces(line=dict(color='#00f2fe', width=3))
                fig_elo.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=340)
                st.plotly_chart(fig_elo, width='stretch')
            with c_tr2:
                fig_xg = go.Figure()
                fig_xg.add_trace(go.Scatter(x=mwf_2627['Date'], y=mwf_2627['RollingXG'], mode='lines+markers', name='Rolling xG For', line=dict(color='#10b981', width=3)))
                fig_xg.add_trace(go.Scatter(x=mwf_2627['Date'], y=mwf_2627['RollingXGA'], mode='lines+markers', name='Rolling xGA Against', line=dict(color='#ef4444', width=3)))
                fig_xg.update_layout(title=f"{selected_club} — 10-Match Rolling xG vs. xGA", template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=340)
                st.plotly_chart(fig_xg, width='stretch')

    c_inj_col, c_rem_col = st.columns([1, 1.3])
    with c_inj_col:
        st.markdown(f"#### 🏥 Live Injuries & Suspensions ({selected_club})")
        if os.path.exists('data/raw/injuries_mock.csv'):
            inj_df = pd.read_csv('data/raw/injuries_mock.csv')
            inj_cols = [c for c in ('Player', 'Position', 'Status', 'Chance%', 'News', 'Importance', 'StartDate', 'EndDate') if c in inj_df.columns]
            club_inj = inj_df[inj_df['Team'] == selected_club][inj_cols]
            if not club_inj.empty:
                st.dataframe(club_inj, width='stretch', hide_index=True, height=280)
            else:
                st.success(f"No active first-team injuries recorded for {selected_club}.")
    with c_rem_col:
        st.markdown(f"#### 🗓️ Remaining Schedule ({selected_club})")
        if not sched_club.empty:
            rem_rows = []
            for _, r in sched_club.head(10).iterrows():
                is_h = r['HomeTeam'] == selected_club
                win_p = r['HomeWin%'] if is_h else r['AwayWin%']
                exp_pts = (win_p * 3.0 + r['Draw%'] * 1.0) / 100.0
                rem_rows.append({
                    'GW': int(r['MatchDay']),
                    'Date': r['Date'],
                    'Opponent': f"{'vs ' if is_h else '@ '}{r['AwayTeam'] if is_h else r['HomeTeam']}",
                    'Win %': round(float(win_p), 1),
                    'Draw %': round(float(r['Draw%']), 1),
                    'Exp Pts': round(float(exp_pts), 2),
                })
            st.dataframe(pd.DataFrame(rem_rows), width='stretch', hide_index=True, height=280)

# ------------------------------------------------------------------------------
# TAB H2H: HEAD-TO-HEAD SIMULATOR & SCORE HEATMAP
# ------------------------------------------------------------------------------
with tab_h2h:
    st.subheader(" Head-to-Head Matchup Simulator")
    st.write("Simulate any Premier League fixture to analyze score probability heatmaps, derived betting market odds, and historical rivalry records.")
    
    active_teams = sorted(list(standings_df['Team'].unique()))
    
    col_sel1, col_swap, col_sel2 = st.columns([5, 1, 5])
    with col_sel1:
        default_h_idx = active_teams.index('Arsenal') if 'Arsenal' in active_teams else 0
        h2h_home = st.selectbox(" Select Home Team", active_teams, index=default_h_idx, key="h2h_home_team")
    with col_swap:
        st.write("")
        st.write("")
        st.markdown("<div style='text-align: center; font-size: 1.5rem; font-weight: 800; color: #00f2fe; padding-top: 6px;'>VS</div>", unsafe_allow_html=True)
    with col_sel2:
        default_a_idx = active_teams.index('Man City') if 'Man City' in active_teams else 1
        h2h_away = st.selectbox(" Select Away Team", active_teams, index=default_a_idx, key="h2h_away_team")
        
    if h2h_home == h2h_away:
        st.warning(" Please select two different teams to run the head-to-head matchup simulation.")
    else:
        # Load final Elo ratings
        final_elos_map = {}
        if os.path.exists('data/processed/final_elos.csv'):
            f_elo_df = pd.read_csv('data/processed/final_elos.csv')
            final_elos_map = dict(zip(f_elo_df['Team'], f_elo_df['Elo']))
            
        h_elo = final_elos_map.get(h2h_home, 1500.0)
        a_elo = final_elos_map.get(h2h_away, 1500.0)
        elo_diff = h_elo - a_elo
        
        # Check if match is in precomputed schedule
        match_pred = None
        if preds_df is not None:
            matches_found = preds_df[(preds_df['HomeTeam'] == h2h_home) & (preds_df['AwayTeam'] == h2h_away)]
            if not matches_found.empty:
                match_pred = matches_found.iloc[0]
                
        # Expected goals (use simulated ensemble rates when precomputed, else Elo fallback)
        if match_pred is not None and pd.notna(match_pred.get('ExpHomeGoals')) and pd.notna(match_pred.get('ExpAwayGoals')):
            home_exp_g = float(match_pred['ExpHomeGoals'])
            away_exp_g = float(match_pred['ExpAwayGoals'])
        else:
            home_exp_g = max(0.25, 1.35 + elo_diff / 450.0)
            away_exp_g = max(0.20, 1.15 - elo_diff / 450.0)
        
        # Compute joint Poisson distribution with Dixon-Coles low-score correlation
        max_g = 5
        score_matrix = np.zeros((max_g + 1, max_g + 1))
        from scipy.stats import poisson
        rho = -0.015
        for x in range(max_g + 1):
            for y in range(max_g + 1):
                p_x = poisson.pmf(x, home_exp_g)
                p_y = poisson.pmf(y, away_exp_g)
                adj = 1.0
                if x == 0 and y == 0:
                    adj = 1.0 - home_exp_g * away_exp_g * rho
                elif x == 1 and y == 0:
                    adj = 1.0 + away_exp_g * rho
                elif x == 0 and y == 1:
                    adj = 1.0 + home_exp_g * rho
                elif x == 1 and y == 1:
                    adj = 1.0 - rho
                adj = max(0.01, adj)
                score_matrix[x, y] = p_x * p_y * adj
        score_matrix /= score_matrix.sum()
        
        # Calculate outcome probabilities (rows x = home goals, cols y = away goals)
        p_home_win = np.sum(np.tril(score_matrix, -1))
        p_draw = np.sum(np.diag(score_matrix))
        p_away_win = np.sum(np.triu(score_matrix, 1))
        
        # Align with precomputed ensemble predictions if available
        if match_pred is not None:
            p_home_win = match_pred['HomeWin%'] / 100.0
            p_draw = match_pred['Draw%'] / 100.0
            p_away_win = match_pred['AwayWin%'] / 100.0
            from src.models import rescale_score_matrix
            score_matrix = rescale_score_matrix(score_matrix, p_home_win, p_draw, p_away_win)
            
        # Top Probability KPI Cards
        col_res1, col_res2, col_res3 = st.columns(3)
        with col_res1:
            st.markdown(f"""
            <div class="kpi-card" style="padding: 16px; border-color: rgba(16, 185, 129, 0.4);">
                <div style="font-size: 2.2rem; font-weight: 800; color: #10b981;">{p_home_win*100:.1f}%</div>
                <div class="kpi-label"> {h2h_home} Win</div>
                <div style="font-size: 0.85rem; color: #94a3b8; margin-top: 4px;">Fair Odds: <strong>{1/max(0.01, p_home_win):.2f}</strong></div>
            </div>
            """, unsafe_allow_html=True)
        with col_res2:
            st.markdown(f"""
            <div class="kpi-card" style="padding: 16px; border-color: rgba(245, 158, 11, 0.4);">
                <div style="font-size: 2.2rem; font-weight: 800; color: #f59e0b;">{p_draw*100:.1f}%</div>
                <div class="kpi-label"> Draw</div>
                <div style="font-size: 0.85rem; color: #94a3b8; margin-top: 4px;">Fair Odds: <strong>{1/max(0.01, p_draw):.2f}</strong></div>
            </div>
            """, unsafe_allow_html=True)
        with col_res3:
            st.markdown(f"""
            <div class="kpi-card" style="padding: 16px; border-color: rgba(56, 189, 248, 0.4);">
                <div style="font-size: 2.2rem; font-weight: 800; color: #38bdf8;">{p_away_win*100:.1f}%</div>
                <div class="kpi-label">✈️ {h2h_away} Win</div>
                <div style="font-size: 0.85rem; color: #94a3b8; margin-top: 4px;">Fair Odds: <strong>{1/max(0.01, p_away_win):.2f}</strong></div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("")
        
        # Most likely score
        max_idx = np.unravel_index(np.argmax(score_matrix), score_matrix.shape)
        ml_score_str = f"{max_idx[0]} - {max_idx[1]}"
        ml_prob = score_matrix[max_idx] * 100.0
        
        # Columns: Score Heatmap (Left) and Derived Markets (Right)
        col_heat, col_mkts = st.columns([6, 5])
        
        with col_heat:
            st.markdown(f"###  Score Probability Heatmap")
            st.caption(f"Most Likely Score: **{ml_score_str}** ({ml_prob:.1f}% probability) | Exp Goals: **{home_exp_g:.2f}** vs **{away_exp_g:.2f}**")
            
            z_vals = np.round(score_matrix * 100, 1)
            y_labels = [f"{h2h_home}: {i}" for i in range(max_g + 1)]
            x_labels = [f"{h2h_away}: {i}" for i in range(max_g + 1)]
            
            fig_heat = go.Figure(data=go.Heatmap(
                z=z_vals,
                x=x_labels,
                y=y_labels,
                text=np.array([[f"{z_vals[r, c]:.1f}%" for c in range(max_g + 1)] for r in range(max_g + 1)]),
                texttemplate="%{text}",
                textfont=dict(size=12, color="white"),
                colorscale="Viridis",
                showscale=False
            ))
            fig_heat.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e2e8f0'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.05)', title=f"{h2h_away} Goals"),
                yaxis=dict(gridcolor='rgba(255,255,255,0.05)', title=f"{h2h_home} Goals", autorange="reversed"),
                height=420,
                margin=dict(l=40, r=40, t=10, b=10)
            )
            st.plotly_chart(fig_heat, width='stretch')
            
        with col_mkts:
            st.markdown("###  Derived Goal & Betting Markets")
            
            # Goal totals
            goals_sum = np.add.outer(np.arange(max_g + 1), np.arange(max_g + 1))
            p_o15 = np.sum(score_matrix[goals_sum >= 2])
            p_u15 = max(0.001, 1.0 - p_o15)
            p_o25 = np.sum(score_matrix[goals_sum >= 3])
            p_u25 = max(0.001, 1.0 - p_o25)
            p_o35 = np.sum(score_matrix[goals_sum >= 4])
            p_u35 = max(0.001, 1.0 - p_o35)
            
            # Both teams to score
            p_btts_yes = np.sum(score_matrix[1:, 1:])
            p_btts_no = max(0.001, 1.0 - p_btts_yes)
            
            # Clean sheets
            p_cs_home = np.sum(score_matrix[:, 0]) # Away scores 0
            p_cs_away = np.sum(score_matrix[0, :]) # Home scores 0
            
            # Double chance
            p_1x = p_home_win + p_draw
            p_x2 = p_draw + p_away_win
            
            mkt_data = [
                {"Market": "Over 1.5 Goals", "Probability": f"{p_o15*100:.1f}%", "Fair Odds": f"{1/p_o15:.2f}", "Alternative": "Under 1.5", "Alt Prob": f"{p_u15*100:.1f}%", "Alt Odds": f"{1/p_u15:.2f}"},
                {"Market": "Over 2.5 Goals", "Probability": f"{p_o25*100:.1f}%", "Fair Odds": f"{1/p_o25:.2f}", "Alternative": "Under 2.5", "Alt Prob": f"{p_u25*100:.1f}%", "Alt Odds": f"{1/p_u25:.2f}"},
                {"Market": "Over 3.5 Goals", "Probability": f"{p_o35*100:.1f}%", "Fair Odds": f"{1/p_o35:.2f}", "Alternative": "Under 3.5", "Alt Prob": f"{p_u35*100:.1f}%", "Alt Odds": f"{1/p_u35:.2f}"},
                {"Market": "BTTS (Yes)", "Probability": f"{p_btts_yes*100:.1f}%", "Fair Odds": f"{1/p_btts_yes:.2f}", "Alternative": "BTTS (No)", "Alt Prob": f"{p_btts_no*100:.1f}%", "Alt Odds": f"{1/p_btts_no:.2f}"},
                {"Market": f"{h2h_home} Clean Sheet", "Probability": f"{p_cs_home*100:.1f}%", "Fair Odds": f"{1/max(0.001, p_cs_home):.2f}", "Alternative": f"{h2h_away} Clean Sheet", "Alt Prob": f"{p_cs_away*100:.1f}%", "Alt Odds": f"{1/max(0.001, p_cs_away):.2f}"},
                {"Market": "Double Chance (1X)", "Probability": f"{p_1x*100:.1f}%", "Fair Odds": f"{1/p_1x:.2f}", "Alternative": "Double Chance (X2)", "Alt Prob": f"{p_x2*100:.1f}%", "Alt Odds": f"{1/p_x2:.2f}"}
            ]
            st.dataframe(pd.DataFrame(mkt_data), width='stretch', height=270, hide_index=True)
            
            if match_pred is not None and 'Explanation' in match_pred and pd.notna(match_pred['Explanation']):
                st.info(f" **Model Contributing Factors**:\n\n{match_pred['Explanation']}")
                
        # Historical H2H Meetings
        st.write("---")
        st.markdown(f"###  Historical Head-to-Head Record ({h2h_home} vs. {h2h_away})")
        if hist_df is not None and not hist_df.empty:
            h2h_matches = hist_df[
                ((hist_df['HomeTeam'] == h2h_home) & (hist_df['AwayTeam'] == h2h_away)) |
                ((hist_df['HomeTeam'] == h2h_away) & (hist_df['AwayTeam'] == h2h_home))
            ].copy()
            
            if h2h_matches.empty:
                st.write(f"No previous Premier League meetings recorded between {h2h_home} and {h2h_away} in the historical database (2015-2026).")
            else:
                total_m = len(h2h_matches)
                h_wins = len(h2h_matches[((h2h_matches['HomeTeam'] == h2h_home) & (h2h_matches['FTR'] == 'H')) | ((h2h_matches['AwayTeam'] == h2h_home) & (h2h_matches['FTR'] == 'A'))])
                draws = len(h2h_matches[h2h_matches['FTR'] == 'D'])
                a_wins = len(h2h_matches[((h2h_matches['HomeTeam'] == h2h_away) & (h2h_matches['FTR'] == 'H')) | ((h2h_matches['AwayTeam'] == h2h_away) & (h2h_matches['FTR'] == 'A'))])
                
                col_h1, col_h2, col_h3, col_h4 = st.columns(4)
                with col_h1:
                    st.metric("Total Meetings (Since 2015)", total_m)
                with col_h2:
                    st.metric(f"{h2h_home} Wins", f"{h_wins} ({h_wins/total_m*100:.0f}%)")
                with col_h3:
                    st.metric("Draws", f"{draws} ({draws/total_m*100:.0f}%)")
                with col_h4:
                    st.metric(f"{h2h_away} Wins", f"{a_wins} ({a_wins/total_m*100:.0f}%)")
                    
                # Recent encounters table
                h2h_matches['Date'] = pd.to_datetime(h2h_matches['Date'], format='mixed', dayfirst=True)
                recent_h2h = h2h_matches.sort_values('Date', ascending=False).head(8)
                recent_display = []
                for _, r in recent_h2h.iterrows():
                    recent_display.append({
                        'Season': r['Season'],
                        'Date': r['Date'].strftime('%d %b %Y'),
                        'Home': r['HomeTeam'],
                        'Score': f"{int(r['FTHG'])} - {int(r['FTAG'])}",
                        'Away': r['AwayTeam'],
                        'Outcome': f"{r['HomeTeam']} Win" if r['FTR'] == 'H' else (f"{r['AwayTeam']} Win" if r['FTR'] == 'A' else 'Draw')
                    })
                st.dataframe(pd.DataFrame(recent_display), width='stretch', hide_index=True)
        else:
            st.info("Historical match database not loaded.")


# ------------------------------------------------------------------------------
# TAB FPL: FPL PLAYER PROJECTIONS & CAPTAINCY ASSISTANT
# ------------------------------------------------------------------------------
with tab_fpl:
    st.subheader("🎯 FPL Player Projections & Captaincy Assistant")
    st.write("Combines official FPL `bootstrap-static` player xGI/minutes/availability shares with our Monte Carlo expected goals and clean-sheet probabilities to project Next-Gameweek expected FPL points (`Proj_xPts`).")

    fpl_players_path = 'data/raw/fpl_players.csv'
    if not os.path.exists(fpl_players_path):
        st.info("No FPL player dataset found (`data/raw/fpl_players.csv`). Run `scripts/weekly_refresh.py` or `sync_fpl_players()` to populate live player profiles.")
    elif preds_df is not None:
        players_df = pd.read_csv(fpl_players_path)
        sched_gws = sorted(preds_df[preds_df['Status'] == 'Scheduled']['MatchDay'].unique().tolist()) if 'Status' in preds_df.columns else []
        if not sched_gws:
            st.info("No remaining scheduled gameweeks available for FPL projection.")
        else:
            cf1, cf2, cf3, cf4 = st.columns(4)
            with cf1:
                fpl_gw = st.selectbox("Target Gameweek", sched_gws, index=0, key="fpl_target_gw")
            with cf2:
                fpl_pos = st.selectbox("Position", ["All", "Forward", "Midfielder", "Defender", "Goalkeeper"], key="fpl_pos_filter")
            with cf3:
                fpl_max_price = st.slider("Max Price (£M)", min_value=4.0, max_value=16.5, value=16.5, step=0.5, key="fpl_price_filter")
            with cf4:
                fpl_diff_only = st.checkbox("Differentials Only (<10% TSB)", value=False, key="fpl_diff_only")

            from src.v2.fpl_assistant import project_next_gw_fpl_players
            fpl_proj = project_next_gw_fpl_players(players_df, preds_df, target_gw=fpl_gw)

            if not fpl_proj.empty:
                top_cap = fpl_proj.iloc[0]
                diff_sub = fpl_proj[fpl_proj['TSB%'] < 10.0]
                top_diff = diff_sub.iloc[0] if not diff_sub.empty else top_cap
                def_sub = fpl_proj[fpl_proj['Position'].isin(['Defender', 'Goalkeeper'])]
                top_def = def_sub.iloc[0] if not def_sub.empty else top_cap

                fk1, fk2, fk3 = st.columns(3)
                with fk1:
                    st.markdown(f"""
                    <div class="kpi-card" style="padding: 16px;">
                        <div style="font-size: 1.6rem; font-weight: 800; color: #10b981;">{top_cap['Player']} ({top_cap['Proj_xPts']:.2f} xPts)</div>
                        <div class="kpi-label">#1 GW{fpl_gw} Captaincy Pick • {top_cap['Team']} {top_cap['NextFixture']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with fk2:
                    st.markdown(f"""
                    <div class="kpi-card" style="padding: 16px;">
                        <div style="font-size: 1.6rem; font-weight: 800; color: #00f2fe;">{top_diff['Player']} ({top_diff['Proj_xPts']:.2f} xPts)</div>
                        <div class="kpi-label">Top Differential ({top_diff['TSB%']:.1f}% TSB) • {top_diff['Team']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with fk3:
                    st.markdown(f"""
                    <div class="kpi-card" style="padding: 16px;">
                        <div style="font-size: 1.6rem; font-weight: 800; color: #a855f7;">{top_def['Player']} ({top_def['TeamCS%']:.1f}% CS)</div>
                        <div class="kpi-label">Top Defensive Pick ({top_def['Proj_xPts']:.2f} xPts) • {top_def['Team']}</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.write("")
                view_fpl = fpl_proj[fpl_proj['Price'] <= fpl_max_price].copy()
                if fpl_pos != "All":
                    view_fpl = view_fpl[view_fpl['Position'] == fpl_pos]
                if fpl_diff_only:
                    view_fpl = view_fpl[view_fpl['TSB%'] < 10.0]

                c_fpl1, c_fpl2 = st.columns([1.35, 1])
                with c_fpl1:
                    st.dataframe(
                        view_fpl[['Player', 'Team', 'Position', 'Price', 'TSB%', 'NextFixture', 'TeamExpG', 'TeamCS%', 'Proj_xG', 'Proj_xA', 'Chance%', 'Proj_xPts']].head(50).style.format({
                            'Price': '£{:.1f}M',
                            'TSB%': '{:.1f}%',
                            'TeamCS%': '{:.1f}%',
                            'TeamExpG': '{:.2f}',
                            'Proj_xG': '{:.2f}',
                            'Proj_xA': '{:.2f}',
                            'Proj_xPts': '{:.2f}',
                        }).background_gradient(subset=['Proj_xPts'], cmap='Greens'),
                        width='stretch',
                        height=460,
                        hide_index=True
                    )
                with c_fpl2:
                    top_chart = view_fpl.head(15).sort_values('Proj_xPts', ascending=True)
                    if not top_chart.empty:
                        fig_fpl = px.bar(
                            top_chart, x='Proj_xPts', y='Player', color='Position', orientation='h',
                            hover_data=['Team', 'Price', 'TSB%', 'NextFixture'],
                            title=f"Top 15 Projected GW{fpl_gw} Scorers"
                        )
                        fig_fpl.update_layout(template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=460)
                        st.plotly_chart(fig_fpl, width='stretch')

# ------------------------------------------------------------------------------
# TAB TRANSFERS: SQUAD TRANSFERS & SIGNINGS
# ------------------------------------------------------------------------------
with tab_transfers:
    st.subheader(" Premier League Transfer Activity & Squad Updates")
    st.write("Explore all new player arrivals (signings) and departures across the 20 Premier League clubs.")
    
    if transfers_df is None or transfers_df.empty:
        st.info("No transfers data found in data/raw/transfers.csv.")
    else:
        teams_list = sorted(list(transfers_df['Team'].unique()))
        selected_transfer_team = st.selectbox("Select EPL Club to View Squad Activity:", teams_list)
        
        team_transfers = transfers_df[transfers_df['Team'] == selected_transfer_team]
        ins = team_transfers[team_transfers['TransferType'] == 'In']
        outs = team_transfers[team_transfers['TransferType'] == 'Out']
        
        total_in_fee = ins['Fee_M_Euros'].sum()
        total_out_fee = outs['Fee_M_Euros'].sum()
        net_spend = total_in_fee - total_out_fee
        
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric(label=" New Signings", value=len(ins))
        with col_m2:
            st.metric(label=" Players Departed", value=len(outs))
        with col_m3:
            st.metric(label=" Gross Spend", value=f"€{total_in_fee:.1f}M")
        with col_m4:
            st.metric(label=" Net Spend", value=f"€{net_spend:+.1f}M")
            
        st.write("---")
        col_in_list, col_out_list = st.columns(2)
        
        with col_in_list:
            st.markdown(f"### 📥 {selected_transfer_team} New Signings (Arrivals)")
            if ins.empty:
                st.write("No major incoming signings recorded.")
            else:
                for _, row in ins.iterrows():
                    st.markdown(f"""
                    <div style="background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 12px; padding: 14px; margin-bottom: 10px;">
                        <span style="font-weight: 700; font-size: 1.1rem; color: #10b981;"> {row['Player']}</span> ({row['Position']})<br/>
                        <span style="color: #94a3b8; font-size: 0.9rem;">Joined from: <strong>{row['OtherClub']}</strong> | Fee: <strong>€{row['Fee_M_Euros']:.1f}M</strong></span>
                    </div>
                    """, unsafe_allow_html=True)
                    
        with col_out_list:
            st.markdown(f"###  {selected_transfer_team} Departures (Players Left)")
            if outs.empty:
                st.write("No major departures recorded.")
            else:
                for _, row in outs.iterrows():
                    st.markdown(f"""
                    <div style="background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.3); border-radius: 12px; padding: 14px; margin-bottom: 10px;">
                        <span style="font-weight: 700; font-size: 1.1rem; color: #ef4444;">🚪 {row['Player']}</span> ({row['Position']})<br/>
                        <span style="color: #94a3b8; font-size: 0.9rem;">Joined: <strong>{row['OtherClub']}</strong> | Fee Received: <strong>€{row['Fee_M_Euros']:.1f}M</strong></span>
                    </div>
                    """, unsafe_allow_html=True)
                    
        st.write("---")
        st.markdown("###  League-Wide Marquee Transfers")
        top_signings = transfers_df[transfers_df['TransferType'] == 'In'].sort_values('Fee_M_Euros', ascending=False).head(10)
        st.dataframe(
            top_signings[['Team', 'Player', 'Position', 'OtherClub', 'Fee_M_Euros']].rename(columns={
                'OtherClub': 'Former Club',
                'Fee_M_Euros': 'Fee (€M)'
            }),
            width='stretch',
            hide_index=True
        )


# ------------------------------------------------------------------------------
# TAB 4: NARRATIVE INSIGHTS
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("EPL 2026/27 Simulated Season Storylines")
    
    # 1. Title Race Narrative
    st.markdown("###  The Title Race")
    top_3_teams = standings_df.head(3)
    text_title_race = f"The Monte Carlo simulation predicts a highly contested battle at the top of the league. "
    for r_idx, row in top_3_teams.iterrows():
        text_title_race += f"**{row['Team']}** enters the campaign as a major contender with a **{row['TitleWin%']:.1f}%** chance of winning the title (expected points of {int(row['ExpectedPoints'])}). "
    st.write(text_title_race)
    
    # 2. Relegation Battle Narrative
    st.markdown("### Relegation Danger")
    bottom_3_teams = standings_df.tail(3)
    text_relegation = f"At the bottom of the table, survival will be a fierce scrap. The bottom 3 teams with the highest relegation probability are: "
    for r_idx, row in bottom_3_teams.iterrows():
        text_relegation += f"**{row['Team']}** (**{row['Relegated%']:.1f}%** risk, expected rank of {int(row['ExpectedRank'])}), "
    text_relegation = text_relegation.rstrip(', ') + "."
    st.write(text_relegation)
    
    # 3. Surprise Packages & Financial Efficiency
    st.markdown("###  Efficiency & Surprise Packages")
    st.write("We compare the expected final standings against squad market values to find teams performing above or below their financial weight.")
    
    if squad_df is not None:
        # Merge standings and squad values
        merged_squad = pd.merge(standings_df, squad_df, left_on='Team', right_on='Team')
        # Compute squad rank
        merged_squad['SquadValueRank'] = merged_squad['MarketValue_M_Euros'].rank(ascending=False).astype(int)
        merged_squad['Efficiency'] = merged_squad['SquadValueRank'] - merged_squad['ExpectedRank']
        
        # Outperformers (Positive Efficiency)
        outperformers = merged_squad[merged_squad['Efficiency'] > 1].sort_values('Efficiency', ascending=False)
        # Underperformers (Negative Efficiency)
        underperformers = merged_squad[merged_squad['Efficiency'] < -1].sort_values('Efficiency', ascending=True)
        
        col_out, col_under = st.columns(2)
        
        with col_out:
            st.success(" Smart Spending (Projected to Outperform Squad Value Rank)")
            out_list = []
            for _, row in outperformers.head(3).iterrows():
                out_list.append(f"**{row['Team']}**: Squad Rank {row['SquadValueRank']} vs. Projected Standings Rank {row['ExpectedRank']} (+{row['Efficiency']} positions)")
            if out_list:
                st.write("\n\n".join(out_list))
            else:
                st.write("No major outperformers projected.")
                
        with col_under:
            st.error(" Underachievers (Projected to Underperform Squad Value Rank)")
            under_list = []
            for _, row in underperformers.head(3).iterrows():
                under_list.append(f"**{row['Team']}**: Squad Rank {row['SquadValueRank']} vs. Projected Standings Rank {row['ExpectedRank']} ({row['Efficiency']} positions)")
            if under_list:
                st.write("\n\n".join(under_list))
            else:
                st.write("No major underachievers projected.")
    else:
        st.info("Upload/save squad market values to activate financial efficiency metrics.")

# ------------------------------------------------------------------------------
# TAB CALIBRATION: MODEL CALIBRATION & ACCURACY TRACKER
# ------------------------------------------------------------------------------
@st.cache_data
def load_calibration_artifacts(_completed_df):
    from src.v2.calibration import (
        build_prematch_calibration_df,
        compute_calibration_curve,
        compute_snapshot_title_trajectories,
    )

    hist_path = 'output/predictions_history.csv'
    eval_path = 'output/evaluation_report.csv'
    standings_hist_path = 'output/standings_history.csv'

    use_cols = [
        'MatchDay', 'Date', 'HomeTeam', 'AwayTeam', 'HomeWin%', 'Draw%', 'AwayWin%',
        'MostLikelyScore', 'SnapshotDate', 'CompletedMatchesCount', 'Status', 'ActualScore'
    ]
    history_df = None
    if os.path.exists(hist_path):
        avail_cols = pd.read_csv(hist_path, nrows=0).columns.tolist()
        history_df = pd.read_csv(hist_path, usecols=[c for c in use_cols if c in avail_cols])

    calib_df = build_prematch_calibration_df(history_df, _completed_df)
    curve_df = compute_calibration_curve(calib_df)
    traj_df = compute_snapshot_title_trajectories(history_df, _completed_df, num_sims=2000)

    if os.path.exists(standings_hist_path) and not traj_df.empty:
        s_hist = pd.read_csv(standings_hist_path)
        for _, sr in s_hist.iterrows():
            mask = (traj_df['CompletedMatchesCount'] == sr['CompletedMatchesCount']) & (traj_df['Team'] == sr['Team'])
            if mask.any():
                traj_df.loc[mask, 'TitleWin%'] = sr['TitleWin%']
                traj_df.loc[mask, 'ExpectedPoints'] = sr['ExpectedPoints']
                if 'Top4%' in sr:
                    traj_df.loc[mask, 'Top4%'] = sr['Top4%']
                if 'Relegated%' in sr:
                    traj_df.loc[mask, 'Relegated%'] = sr['Relegated%']

    eval_df = pd.read_csv(eval_path) if os.path.exists(eval_path) else None
    return calib_df, curve_df, traj_df, eval_df


with tab_calib:
    st.subheader("Model Calibration, Accuracy & Title Odds Trajectory")
    st.write("Evaluating archived pre-match predictions from `output/predictions_history.csv` against actual 2026/27 Premier League results.")

    calib_df, curve_df, traj_df, eval_df = load_calibration_artifacts(completed_df)

    if calib_df.empty:
        st.info("No archived pre-match snapshots available yet in `output/predictions_history.csv`. Run `scripts/weekly_refresh.py` after gameweeks complete to populate calibration metrics.")
    else:
        n_eval = len(calib_df)
        acc_pct = calib_df['Correct'].mean() * 100.0
        mean_brier = calib_df['Brier'].mean()
        mean_logloss = calib_df['LogLoss'].mean()
        n_snaps = traj_df['CompletedMatchesCount'].nunique() if not traj_df.empty else 0

        ck1, ck2, ck3, ck4 = st.columns(4)
        with ck1:
            st.markdown(f"""
            <div class="kpi-card" style="padding: 16px;">
                <div style="font-size: 1.8rem; font-weight: 800; color: #10b981;">{acc_pct:.1f}%</div>
                <div class="kpi-label">Pre-Match Accuracy ({n_eval} Matches)</div>
            </div>
            """, unsafe_allow_html=True)
        with ck2:
            st.markdown(f"""
            <div class="kpi-card" style="padding: 16px;">
                <div style="font-size: 1.8rem; font-weight: 800; color: #00f2fe;">{mean_brier:.4f}</div>
                <div class="kpi-label">Mean Brier Score (Lower = Better)</div>
            </div>
            """, unsafe_allow_html=True)
        with ck3:
            st.markdown(f"""
            <div class="kpi-card" style="padding: 16px;">
                <div style="font-size: 1.8rem; font-weight: 800; color: #38bdf8;">{mean_logloss:.4f}</div>
                <div class="kpi-label">Mean Log-Loss</div>
            </div>
            """, unsafe_allow_html=True)
        with ck4:
            st.markdown(f"""
            <div class="kpi-card" style="padding: 16px;">
                <div style="font-size: 1.8rem; font-weight: 800; color: #a855f7;">{n_snaps}</div>
                <div class="kpi-label">Archived Season Snapshots</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")
        gw_metrics = (
            calib_df.groupby('MatchDay')
            .agg(
                Matches=('Correct', 'count'),
                Accuracy=('Correct', lambda s: round(s.mean() * 100, 1)),
                Brier=('Brier', lambda s: round(s.mean(), 4)),
                LogLoss=('LogLoss', lambda s: round(s.mean(), 4)),
            )
            .reset_index()
        )

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_brier = go.Figure()
            fig_brier.add_trace(go.Scatter(
                x=gw_metrics['MatchDay'], y=gw_metrics['Brier'],
                mode='lines+markers', name='Brier Score',
                line=dict(color='#00f2fe', width=3)
            ))
            fig_brier.add_hline(y=0.2222, line_dash='dash', line_color='#ef4444', annotation_text='Uniform Baseline (0.2222)')
            fig_brier.update_layout(
                title="Pre-Match Brier Score by Gameweek",
                xaxis_title="Gameweek", yaxis_title="Brier Score",
                template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=380
            )
            st.plotly_chart(fig_brier, width='stretch')

        with col_c2:
            fig_acc = px.bar(
                gw_metrics, x='MatchDay', y='Accuracy',
                text='Accuracy', title="Pre-Match Outcome Accuracy (%) by Gameweek",
                color='Accuracy', color_continuous_scale='Tealgrn'
            )
            fig_acc.add_hline(y=acc_pct, line_dash='dash', line_color='#10b981', annotation_text=f'Season Avg ({acc_pct:.1f}%)')
            fig_acc.update_traces(texttemplate='%{text:.0f}%', textposition='outside')
            fig_acc.update_layout(
                xaxis_title="Gameweek", yaxis_title="Accuracy %", yaxis=dict(range=[0, 100]),
                template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                coloraxis_showscale=False, height=380
            )
            st.plotly_chart(fig_acc, width='stretch')

        st.write("---")
        col_rel, col_traj = st.columns([1, 1.3])
        with col_rel:
            if not curve_df.empty:
                fig_rel = go.Figure()
                fig_rel.add_trace(go.Scatter(
                    x=[0, 100], y=[0, 100], mode='lines',
                    line=dict(dash='dash', color='#94a3b8'), name='Perfect Calibration'
                ))
                fig_rel.add_trace(go.Scatter(
                    x=curve_df['MeanPredictedPct'], y=curve_df['ObservedFreqPct'],
                    mode='lines+markers+text', text=curve_df['Count'],
                    textposition='top center', name='Model Observed',
                    line=dict(color='#38bdf8', width=3), marker=dict(size=10)
                ))
                fig_rel.update_layout(
                    title="Reliability Curve (Predicted % vs. Actual Win Rate)",
                    xaxis_title="Mean Predicted Probability (%)", yaxis_title="Observed Outcome Rate (%)",
                    xaxis=dict(range=[0, 95]), yaxis=dict(range=[0, 105]),
                    template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=420
                )
                st.plotly_chart(fig_rel, width='stretch')

        with col_traj:
            if not traj_df.empty:
                traj_metric = st.selectbox(
                    "Trajectory Metric:",
                    ["TitleWin%", "Top4%", "Relegated%", "ExpectedPoints"],
                    key="calib_traj_metric"
                )
                if traj_metric == "Relegated%":
                    top_defaults = standings_df.sort_values('Relegated%', ascending=False)['Team'].head(5).tolist()
                elif traj_metric == "Top4%":
                    top_defaults = standings_df.sort_values('Top4%', ascending=False)['Team'].head(5).tolist()
                else:
                    top_defaults = standings_df.sort_values('TitleWin%', ascending=False)['Team'].head(5).tolist()

                traj_teams = st.multiselect(
                    "Teams to Track Across Snapshots:",
                    sorted(traj_df['Team'].unique().tolist()),
                    default=top_defaults,
                    key="calib_traj_teams"
                )
                ordered_labels = (
                    traj_df[['CompletedMatchesCount', 'SnapshotLabel']]
                    .drop_duplicates()
                    .sort_values('CompletedMatchesCount')['SnapshotLabel']
                    .tolist()
                )
                if traj_teams:
                    sub_traj = traj_df[traj_df['Team'].isin(traj_teams)].sort_values('CompletedMatchesCount')
                    fig_traj = px.line(
                        sub_traj, x='SnapshotLabel', y=traj_metric, color='Team', markers=True,
                        category_orders={'SnapshotLabel': ordered_labels},
                        title=f"{traj_metric} Trajectory Across Archived Snapshots"
                    )
                    fig_traj.update_layout(
                        xaxis_title="Season Snapshot", yaxis_title=traj_metric,
                        template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=360
                    )
                    st.plotly_chart(fig_traj, width='stretch')

        from src.v2.calibration import compute_biggest_upsets, compute_club_predictability
        upsets_df = compute_biggest_upsets(calib_df, top_n=10)
        club_pred_df = compute_club_predictability(calib_df)

        st.write("---")
        col_up, col_cp = st.columns([1.2, 1])
        with col_up:
            st.markdown("### 💥 Biggest Upsets vs. Model")
            if not upsets_df.empty:
                st.dataframe(upsets_df, width='stretch', height=360, hide_index=True)
            else:
                st.info("No upsets recorded yet.")
        with col_cp:
            st.markdown("### 🏆 Per-Club Predictability Leaderboard")
            if not club_pred_df.empty:
                st.dataframe(
                    club_pred_df.style.format({'Accuracy': '{:.1f}%', 'MeanBrier': '{:.4f}', 'MeanLogLoss': '{:.4f}'}).background_gradient(subset=['Accuracy'], cmap='YlGn'),
                    width='stretch',
                    height=360,
                    hide_index=True
                )

        if eval_df is not None and not eval_df.empty:
            st.write("---")
            st.markdown("### 2024/25 Backtest Ablation vs. Real Market Closing Odds")
            st.dataframe(eval_df, width='stretch', hide_index=True)

# Helper to load historical data and configs for Sandbox
@st.cache_resource
def load_sandbox_data():
    from src.v2.config import get_v2_config
    
    matches_path = 'data/processed/matches_with_features.csv'
    fixtures_path = 'data/raw/fixtures_raw.csv'
    final_elos_path = 'data/processed/final_elos.csv'
    
    if os.path.exists(matches_path) and os.path.exists(fixtures_path) and os.path.exists(final_elos_path):
        df = pd.read_csv(matches_path)
        df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True)
        # Precompute congestion rest days
        from src.v2.congestion import add_congestion_features
        df = add_congestion_features(df)
        
        fixtures_df = pd.read_csv(fixtures_path)
        fixtures_df['Date'] = pd.to_datetime(fixtures_df['Date'])
        
        final_elos_df = pd.read_csv(final_elos_path)
        final_elos = dict(zip(final_elos_df['Team'], final_elos_df['Elo']))
        
        config = get_v2_config()
        
        return df, fixtures_df, final_elos, config
    return None, None, None, None

# ------------------------------------------------------------------------------
# TAB 5: WHAT-IF SANDBOX
# ------------------------------------------------------------------------------
with tab5:
    st.subheader(" Premier League What-If Sandbox")
    st.write("Simulate the entire season in real-time under custom scenarios. Adjust squad injuries or fire managers, and watch the title odds and expected points shift instantly.")
    
    # Load data
    df_hist, fixtures_df_hist, final_elos_map, v2_cfg = load_sandbox_data()
    
    if df_hist is None:
        st.warning("Historical data missing. Please verify features are built.")
    else:
        # Sandbox parameters
        col_s1, col_s2 = st.columns(2)
        active_teams = sorted(set(fixtures_df_hist['HomeTeam']).union(set(fixtures_df_hist['AwayTeam'])))
        
        with col_s1:
            st.markdown("###  Adjust Team Injuries")
            selected_injury_team = st.selectbox("Select Team to Injure", ["None"] + active_teams, key="sandbox_injury_team")
            
            injury_loss = 0.0
            selected_inj_pos = "Mixed"
            if selected_injury_team != "None":
                selected_inj_pos = st.selectbox(
                    "Injured Role / Position Impact",
                    ["Mixed", "Forward", "Midfielder", "Defender", "Goalkeeper"],
                    key="sandbox_injury_pos",
                    help="Forwards primarily penalize attacking expected goals; Defenders/Goalkeepers weaken defensive solidity."
                )
                injury_loss = st.slider(
                    "Injury Impact Factor (Deficit to squad availability)",
                    min_value=0.0,
                    max_value=0.4,
                    value=0.15,
                    step=0.05,
                    help="0.15 represents ~15% drop in team rating (e.g. key player like Haaland/Saka injured)"
                )
                
            st.markdown("###  Manager Changes")
            selected_mgr_team = st.selectbox("Fire & Appoint New Manager for:", ["None"] + active_teams, key="sandbox_mgr_team")
            
        with col_s2:
            st.markdown("###  Active Scenarios Summary")
            scenarios = []
            custom_injured = []
            custom_managers = {}
            
            if selected_injury_team != "None" and injury_loss > 0:
                scenarios.append(f"🚨 **{selected_injury_team}** ({selected_inj_pos}): Key injury active (rating deficit: {int(injury_loss*100)}%)")
                custom_injured.append({'Team': selected_injury_team, 'Importance': injury_loss, 'Position': selected_inj_pos})
                
            if selected_mgr_team != "None":
                today_str = pd.Timestamp.today().normalize().strftime('%Y-%m-%d')
                scenarios.append(f" **{selected_mgr_team}**: Appointed a new manager today ({today_str}, triggers 180-day new manager window)")
                custom_managers[selected_mgr_team] = today_str
                
            if scenarios:
                for sc in scenarios:
                    st.markdown(sc)
            else:
                st.write("No active overlays. The simulator will match the current live baseline projections.")
                
            num_sandbox_sims = st.number_input("Number of Simulations", min_value=100, max_value=2000, value=500, step=100)
            run_sim = st.button(" Run Sandbox Simulation")
            
        if run_sim:
            with st.spinner("Running vectorized Monte Carlo season simulation..."):
                # Run simulations
                from src.pipeline_v2 import run_season_simulations_v2
                
                # Force enable features in config
                sandbox_config = v2_cfg.copy()
                if selected_injury_team != "None":
                    sandbox_config['injuries'] = True
                if selected_mgr_team != "None":
                    # Enable promoted/manager features
                    sandbox_config['promoted_handling'] = True
                    
                # Execute simulation (do not overwrite production /output/ projections)
                res_df = run_season_simulations_v2(
                    fixtures_df=fixtures_df_hist.copy(),
                    final_elos=final_elos_map.copy(),
                    df_historical=df_hist.copy(),
                    config=sandbox_config,
                    num_sims=num_sandbox_sims,
                    dc_weight=sandbox_config.get('dc_weight', 0.35),
                    custom_injured_players=custom_injured,
                    custom_managers=custom_managers,
                    save_outputs=False
                )
                
                # Merge with baseline to show differences
                comparison_df = pd.merge(
                    standings_df[['Team', 'ExpectedPoints', 'TitleWin%', 'Relegated%']],
                    res_df[['Team', 'ExpectedPoints', 'TitleWin%', 'Relegated%']],
                    on='Team',
                    suffixes=('_Baseline', '_WhatIf')
                )
                
                comparison_df['Points Shift'] = comparison_df['ExpectedPoints_WhatIf'] - comparison_df['ExpectedPoints_Baseline']
                comparison_df['Title Chance Shift'] = comparison_df['TitleWin%_WhatIf'] - comparison_df['TitleWin%_Baseline']
                
                # Format comparison table
                comparison_df = comparison_df.sort_values('ExpectedPoints_WhatIf', ascending=False).reset_index(drop=True)
                
                st.success(" Simulation completed! Compare findings below:")
                
                # Display styled differences
                st.dataframe(
                    comparison_df.style.format({
                        'ExpectedPoints_Baseline': '{:.1f}',
                        'ExpectedPoints_WhatIf': '{:.1f}',
                        'Points Shift': '{:+.1f}',
                        'TitleWin%_Baseline': '{:.1f}%',
                        'TitleWin%_WhatIf': '{:.1f}%',
                        'Title Chance Shift': '{:+.1f}%',
                        'Relegated%_Baseline': '{:.1f}%',
                        'Relegated%_WhatIf': '{:.1f}%'
                    }).background_gradient(subset=['Points Shift'], cmap='RdYlGn'),
                    width='stretch',
                    height=600
                )

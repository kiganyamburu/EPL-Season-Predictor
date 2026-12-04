import os
import sys
import pandas as pd
import requests
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def generate_weekly_digest(
    standings_hist_path='output/standings_history.csv',
    preds_path='output/predictions.csv',
    out_md_path='output/weekly_digest.md',
    top_n=5,
):
    """
    Generate a clean Markdown & Discord-compatible weekly digest highlighting
    the biggest Title %, Top 4 %, and Relegation % movers between archived snapshots
    alongside next Gameweek spotlight fixtures and market +EV edges.
    Optionally dispatches to DISCORD_WEBHOOK_URL if set in the environment.
    """
    lines = [
        f"# EPL Season Predictor — Weekly Matchweek Digest ({datetime.now().strftime('%Y-%m-%d')})",
        "",
    ]

    if os.path.exists(standings_hist_path):
        sh = pd.read_csv(standings_hist_path)
        snaps = sorted(sh['CompletedMatchesCount'].dropna().unique().tolist())
        if len(snaps) >= 2:
            prev_cnt, curr_cnt = int(snaps[-2]), int(snaps[-1])
            prev_df = sh[sh['CompletedMatchesCount'] == prev_cnt].set_index('Team')
            curr_df = sh[sh['CompletedMatchesCount'] == curr_cnt].set_index('Team')
            common = prev_df.index.intersection(curr_df.index)

            if not common.empty:
                comp = pd.DataFrame({
                    'Team': common,
                    'Pts_Prev': prev_df.loc[common, 'ExpectedPoints'].values,
                    'Pts_Curr': curr_df.loc[common, 'ExpectedPoints'].values,
                    'Title_Delta': (curr_df.loc[common, 'TitleWin%'] - prev_df.loc[common, 'TitleWin%']).values,
                    'Top4_Delta': (curr_df.loc[common, 'Top4%'] - prev_df.loc[common, 'Top4%']).values,
                    'Rel_Delta': (curr_df.loc[common, 'Relegated%'] - prev_df.loc[common, 'Relegated%']).values,
                })

                lines.append(f"## Biggest Probability Movers ({prev_cnt} -> {curr_cnt} Matches Played)")
                lines.append("")

                lines.append("### Title Race Movers")
                title_movers = comp.reindex(comp['Title_Delta'].abs().sort_values(ascending=False).index).head(top_n)
                for _, r in title_movers.iterrows():
                    if abs(r['Title_Delta']) >= 0.05:
                        lines.append(f"- **{r['Team']}**: {r['Title_Delta']:+.2f}% Title% (Exp Pts: {r['Pts_Curr']:.1f})")
                lines.append("")

                lines.append("### Top 4 Movers")
                top4_movers = comp.reindex(comp['Top4_Delta'].abs().sort_values(ascending=False).index).head(top_n)
                for _, r in top4_movers.iterrows():
                    lines.append(f"- **{r['Team']}**: {r['Top4_Delta']:+.2f}% Top 4% (Exp Pts: {r['Pts_Curr']:.1f})")
                lines.append("")

                lines.append("### Relegation Movers")
                rel_movers = comp.reindex(comp['Rel_Delta'].abs().sort_values(ascending=False).index).head(top_n)
                for _, r in rel_movers.iterrows():
                    lines.append(f"- **{r['Team']}**: {r['Rel_Delta']:+.2f}% Relegated% (Exp Pts: {r['Pts_Curr']:.1f})")
                lines.append("")

    if os.path.exists(preds_path):
        preds = pd.read_csv(preds_path)
        sched = preds[preds['Status'] == 'Scheduled'].copy() if 'Status' in preds.columns else preds.copy()
        if not sched.empty:
            next_gw = int(sched['MatchDay'].min())
            gw_df = sched[sched['MatchDay'] == next_gw].sort_values('Date')
            lines.append(f"## Next Matchweek Spotlight (GW {next_gw})")
            lines.append("")
            for _, r in gw_df.iterrows():
                val_note = f" | Value: **{r['BestValuePick']}**" if ('BestValuePick' in r and pd.notna(r['BestValuePick']) and r['BestValuePick'] != 'No Edge') else ""
                lines.append(
                    f"- `{r['Date']}` **{r['HomeTeam']} vs {r['AwayTeam']}**: "
                    f"{r['HomeWin%']:.1f}% / {r['Draw%']:.1f}% / {r['AwayWin%']:.1f}% "
                    f"(O2.5: {r.get('Over2.5%', 50.0):.1f}%, BTTS: {r.get('BTTS%', 50.0):.1f}%){val_note}"
                )
            lines.append("")

    digest_text = "\n".join(lines).strip() + "\n"
    os.makedirs(os.path.dirname(out_md_path), exist_ok=True)
    with open(out_md_path, 'w', encoding='utf-8') as f:
        f.write(digest_text)
    print(f"Saved weekly matchweek digest to {out_md_path}")

    webhook_url = os.environ.get('DISCORD_WEBHOOK_URL', '').strip()
    if webhook_url:
        try:
            payload = {"content": digest_text[:1950]}
            resp = requests.post(webhook_url, json=payload, timeout=10)
            print(f"Dispatched Discord weekly digest (status {resp.status_code}).")
        except Exception as e:
            print(f"Warning: Discord webhook dispatch failed ({e}).")

    return digest_text


if __name__ == '__main__':
    generate_weekly_digest()

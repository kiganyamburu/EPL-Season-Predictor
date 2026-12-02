import os
import pandas as pd
import numpy as np

# Maps player Position to (attack_weight, defense_weight); weights sum to 1.0
_POSITION_WEIGHTS = {
    'Forward': (1.0, 0.0),
    'Midfielder': (0.65, 0.35),
    'Defender': (0.15, 0.85),
    'Goalkeeper': (0.0, 1.0),
}
_DEFAULT_POS_WEIGHT = (0.5, 0.5)
_POS_LOSS_SCALE = 1.6


class InjuryTracker:
    def __init__(self, csv_path='data/raw/injuries_mock.csv'):
        self.csv_path = csv_path
        self.injuries_df = None
        if os.path.exists(csv_path):
            try:
                self.injuries_df = pd.read_csv(csv_path)
                self.injuries_df['StartDate'] = pd.to_datetime(self.injuries_df['StartDate'])
                self.injuries_df['EndDate'] = pd.to_datetime(self.injuries_df['EndDate'])
            except Exception as e:
                print(f"Error loading injury database: {e}")

    def get_positional_availability(self, team, date, custom_injured_players=None):
        """
        Compute overall, attack, and defense availability scores for a team on a given date.
        Forwards primarily reduce attacking output while defenders/goalkeepers weaken defense.
        Each score is capped in [0.6, 1.0].
        """
        overall_loss = 0.0
        atk_loss = 0.0
        def_loss = 0.0

        def _accumulate(imp, pos):
            nonlocal overall_loss, atk_loss, def_loss
            w_atk, w_def = _POSITION_WEIGHTS.get(str(pos), _DEFAULT_POS_WEIGHT)
            overall_loss += float(imp)
            atk_loss += float(imp) * _POS_LOSS_SCALE * w_atk
            def_loss += float(imp) * _POS_LOSS_SCALE * w_def

        if self.injuries_df is not None and not self.injuries_df.empty:
            dt = pd.to_datetime(date)
            active = self.injuries_df[
                (self.injuries_df['Team'] == team) &
                (self.injuries_df['StartDate'] <= dt) &
                (self.injuries_df['EndDate'] >= dt)
            ]
            has_pos = 'Position' in active.columns
            for _, r in active.iterrows():
                _accumulate(r['Importance'], r['Position'] if has_pos else None)

        if custom_injured_players:
            for player in custom_injured_players:
                if player.get('Team') == team:
                    _accumulate(player.get('Importance', 0.10), player.get('Position'))

        overall_avail = max(0.6, min(1.0, 1.0 - overall_loss))
        atk_avail = max(0.6, min(1.0, 1.0 - atk_loss))
        def_avail = max(0.6, min(1.0, 1.0 - def_loss))
        return overall_avail, atk_avail, def_avail

    def get_availability(self, team, date, custom_injured_players=None):
        """
        Compute availability score for a team on a given date.
        Availability = 1.0 - sum(Importance of active injuries)
        Capped at [0.6, 1.0]
        """
        overall_avail, _, _ = self.get_positional_availability(team, date, custom_injured_players)
        return overall_avail

    def adjust_expected_goals(
        self,
        lmbda,
        mu,
        home_avail,
        away_avail,
        home_atk_avail=None,
        home_def_avail=None,
        away_atk_avail=None,
        away_def_avail=None,
    ):
        """
        Adjust expected goals for a match using positional availability when supplied,
        falling back to scalar overall availability for backwards compatibility.
        """
        h_atk = home_atk_avail if home_atk_avail is not None else home_avail
        h_def = home_def_avail if home_def_avail is not None else home_avail
        a_atk = away_atk_avail if away_atk_avail is not None else away_avail
        a_def = away_def_avail if away_def_avail is not None else away_avail

        lmbda_adj = lmbda * (h_atk / a_def)
        mu_adj = mu * (a_atk / h_def)
        return max(0.01, lmbda_adj), max(0.01, mu_adj)

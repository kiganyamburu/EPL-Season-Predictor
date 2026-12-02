import numpy as np
import pandas as pd

from src.feature_engineering import _estimate_match_xg, _safe_match_stat


class SimulationFeatureState:
    """
    Vectorized dynamic feature tracker across Monte Carlo simulation trajectories.
    Maintains circular buffers for overall 10-match stats, exponentially weighted
    recent form, 6-match home/away venue splits, and 6-match head-to-head histories.
    """

    def __init__(self, active_teams, num_sims, roll_win=10, split_win=6, h2h_win=6, ewma_decay=0.82):
        self.active_teams = list(active_teams)
        self.team_to_idx = {t: i for i, t in enumerate(self.active_teams)}
        self.num_teams = len(self.active_teams)
        self.num_sims = int(num_sims)
        self.roll_win = int(roll_win)
        self.split_win = int(split_win)
        self.h2h_win = int(h2h_win)
        self.ewma_decay = float(ewma_decay)

        shape_r = (self.num_sims, self.num_teams, self.roll_win)
        self.roll_gf = np.zeros(shape_r, dtype=np.float32)
        self.roll_ga = np.zeros(shape_r, dtype=np.float32)
        self.roll_xg = np.zeros(shape_r, dtype=np.float32)
        self.roll_xga = np.zeros(shape_r, dtype=np.float32)
        self.roll_sot_for = np.zeros(shape_r, dtype=np.float32)
        self.roll_sot_against = np.zeros(shape_r, dtype=np.float32)
        self.roll_red = np.zeros(shape_r, dtype=np.float32)
        self.roll_cor_for = np.zeros(shape_r, dtype=np.float32)
        self.roll_cor_against = np.zeros(shape_r, dtype=np.float32)
        self.roll_fouls = np.zeros(shape_r, dtype=np.float32)
        self.roll_yellow = np.zeros(shape_r, dtype=np.float32)
        self.roll_pts = np.zeros(shape_r, dtype=np.float32)
        self.roll_len = np.zeros(self.num_teams, dtype=int)
        self.roll_pos = np.zeros(self.num_teams, dtype=int)

        shape_s = (self.num_sims, self.num_teams, self.split_win)
        self.split_h_xg = np.zeros(shape_s, dtype=np.float32)
        self.split_h_xga = np.zeros(shape_s, dtype=np.float32)
        self.split_h_pts = np.zeros(shape_s, dtype=np.float32)
        self.split_h_len = np.zeros(self.num_teams, dtype=int)
        self.split_h_pos = np.zeros(self.num_teams, dtype=int)

        self.split_a_xg = np.zeros(shape_s, dtype=np.float32)
        self.split_a_xga = np.zeros(shape_s, dtype=np.float32)
        self.split_a_pts = np.zeros(shape_s, dtype=np.float32)
        self.split_a_len = np.zeros(self.num_teams, dtype=int)
        self.split_a_pos = np.zeros(self.num_teams, dtype=int)

        shape_h2h = (self.num_sims, self.num_teams, self.num_teams, self.h2h_win)
        self.h2h_gf = np.zeros(shape_h2h, dtype=np.int8)
        self.h2h_ga = np.zeros(shape_h2h, dtype=np.int8)
        self.h2h_len = np.zeros((self.num_teams, self.num_teams), dtype=np.int8)
        self.h2h_pos = np.zeros((self.num_teams, self.num_teams), dtype=np.int8)

    def seed_from_history(self, df_historical):
        """Seed all rolling, venue-split, and H2H buffers from chronological history."""
        df_sorted = df_historical.sort_values('Date')

        for t_idx, team in enumerate(self.active_teams):
            tm = df_sorted[(df_sorted['HomeTeam'] == team) | (df_sorted['AwayTeam'] == team)]
            if tm.empty:
                continue

            recent = tm.tail(self.roll_win)
            home_recent = tm[tm['HomeTeam'] == team].tail(self.split_win)
            away_recent = tm[tm['AwayTeam'] == team].tail(self.split_win)

            self._seed_overall_team(t_idx, team, recent)
            self._seed_split_team(t_idx, team, home_recent, is_home=True)
            self._seed_split_team(t_idx, team, away_recent, is_home=False)

        # Seed chronological head-to-head pairs among active teams
        pair_mask = df_sorted['HomeTeam'].isin(self.team_to_idx) & df_sorted['AwayTeam'].isin(self.team_to_idx)
        for _, mr in df_sorted[pair_mask].iterrows():
            hi = self.team_to_idx[mr['HomeTeam']]
            ai = self.team_to_idx[mr['AwayTeam']]
            hg = int(mr['FTHG'])
            ag = int(mr['FTAG'])
            pos = int(self.h2h_pos[hi, ai])
            self.h2h_gf[:, hi, ai, pos] = hg
            self.h2h_ga[:, hi, ai, pos] = ag
            self.h2h_gf[:, ai, hi, pos] = ag
            self.h2h_ga[:, ai, hi, pos] = hg
            nxt = (pos + 1) % self.h2h_win
            n_len = min(self.h2h_win, int(self.h2h_len[hi, ai]) + 1)
            self.h2h_pos[hi, ai] = nxt
            self.h2h_pos[ai, hi] = nxt
            self.h2h_len[hi, ai] = n_len
            self.h2h_len[ai, hi] = n_len

    def _extract_team_perspective(self, mr, team):
        h_xg = _estimate_match_xg(mr, 'H')
        a_xg = _estimate_match_xg(mr, 'A')
        h_sot = _safe_match_stat(mr, 'HST', 4.4)
        a_sot = _safe_match_stat(mr, 'AST', 4.4)
        h_red = _safe_match_stat(mr, 'HR', 0.0)
        a_red = _safe_match_stat(mr, 'AR', 0.0)
        h_cor = _safe_match_stat(mr, 'HC', 5.0)
        a_cor = _safe_match_stat(mr, 'AC', 5.0)
        h_foul = _safe_match_stat(mr, 'HF', 11.0)
        a_foul = _safe_match_stat(mr, 'AF', 11.0)
        h_yel = _safe_match_stat(mr, 'HY', 1.8)
        a_yel = _safe_match_stat(mr, 'AY', 1.8)

        if mr['HomeTeam'] == team:
            return {
                'gf': float(mr['FTHG']), 'ga': float(mr['FTAG']),
                'xg': h_xg, 'xga': a_xg,
                'sf': h_sot, 'sa': a_sot, 'rd': h_red,
                'cf': h_cor, 'ca': a_cor, 'fl': h_foul, 'yl': h_yel,
                'pts': 3.0 if mr['FTR'] == 'H' else (1.0 if mr['FTR'] == 'D' else 0.0),
            }
        return {
            'gf': float(mr['FTAG']), 'ga': float(mr['FTHG']),
            'xg': a_xg, 'xga': h_xg,
            'sf': a_sot, 'sa': h_sot, 'rd': a_red,
            'cf': a_cor, 'ca': h_cor, 'fl': a_foul, 'yl': a_yel,
            'pts': 3.0 if mr['FTR'] == 'A' else (1.0 if mr['FTR'] == 'D' else 0.0),
        }

    def _seed_overall_team(self, t_idx, team, recent):
        k = len(recent)
        if k == 0:
            return
        recs = [self._extract_team_perspective(mr, team) for _, mr in recent.iterrows()]
        self.roll_gf[:, t_idx, :k] = np.array([r['gf'] for r in recs], dtype=np.float32)
        self.roll_ga[:, t_idx, :k] = np.array([r['ga'] for r in recs], dtype=np.float32)
        self.roll_xg[:, t_idx, :k] = np.array([r['xg'] for r in recs], dtype=np.float32)
        self.roll_xga[:, t_idx, :k] = np.array([r['xga'] for r in recs], dtype=np.float32)
        self.roll_sot_for[:, t_idx, :k] = np.array([r['sf'] for r in recs], dtype=np.float32)
        self.roll_sot_against[:, t_idx, :k] = np.array([r['sa'] for r in recs], dtype=np.float32)
        self.roll_red[:, t_idx, :k] = np.array([r['rd'] for r in recs], dtype=np.float32)
        self.roll_cor_for[:, t_idx, :k] = np.array([r['cf'] for r in recs], dtype=np.float32)
        self.roll_cor_against[:, t_idx, :k] = np.array([r['ca'] for r in recs], dtype=np.float32)
        self.roll_fouls[:, t_idx, :k] = np.array([r['fl'] for r in recs], dtype=np.float32)
        self.roll_yellow[:, t_idx, :k] = np.array([r['yl'] for r in recs], dtype=np.float32)
        self.roll_pts[:, t_idx, :k] = np.array([r['pts'] for r in recs], dtype=np.float32)
        self.roll_len[t_idx] = k
        self.roll_pos[t_idx] = k % self.roll_win

    def _seed_split_team(self, t_idx, team, split_recent, is_home):
        k = len(split_recent)
        if k == 0:
            return
        recs = [self._extract_team_perspective(mr, team) for _, mr in split_recent.iterrows()]
        xgs = np.array([r['xg'] for r in recs], dtype=np.float32)
        xgas = np.array([r['xga'] for r in recs], dtype=np.float32)
        ptss = np.array([r['pts'] for r in recs], dtype=np.float32)
        if is_home:
            self.split_h_xg[:, t_idx, :k] = xgs
            self.split_h_xga[:, t_idx, :k] = xgas
            self.split_h_pts[:, t_idx, :k] = ptss
            self.split_h_len[t_idx] = k
            self.split_h_pos[t_idx] = k % self.split_win
        else:
            self.split_a_xg[:, t_idx, :k] = xgs
            self.split_a_xga[:, t_idx, :k] = xgas
            self.split_a_pts[:, t_idx, :k] = ptss
            self.split_a_len[t_idx] = k
            self.split_a_pos[t_idx] = k % self.split_win

    def _chrono_order(self, n, pos, win):
        if n < win:
            return np.arange(n)
        return (pos + np.arange(n)) % win

    def _ewma_from_buffer(self, buf, t_idx, n, pos, default_val):
        if n == 0:
            return np.full(self.num_sims, default_val, dtype=np.float32)
        order = self._chrono_order(n, pos, self.roll_win)
        w = np.power(self.ewma_decay, np.arange(n - 1, -1, -1, dtype=np.float32))
        w /= np.sum(w)
        return (buf[:, t_idx, :][:, order] @ w).astype(np.float32)

    def _mean_from_buffer(self, buf, t_idx, n, default_val):
        if n == 0:
            return np.full(self.num_sims, default_val, dtype=np.float32)
        return buf[:, t_idx, :n].mean(axis=1)

    def get_match_features(self, h_idx, a_idx):
        """Return dict of vectorized (num_sims,) rolling, EWMA, split, and H2H features."""
        nh = int(self.roll_len[h_idx])
        na = int(self.roll_len[a_idx])
        ph = int(self.roll_pos[h_idx])
        pa = int(self.roll_pos[a_idx])

        h_gf = self._mean_from_buffer(self.roll_gf, h_idx, nh, 1.3)
        h_ga = self._mean_from_buffer(self.roll_ga, h_idx, nh, 1.3)
        h_xg = self._mean_from_buffer(self.roll_xg, h_idx, nh, 1.3)
        h_xga = self._mean_from_buffer(self.roll_xga, h_idx, nh, 1.3)
        h_pts = self._mean_from_buffer(self.roll_pts, h_idx, nh, 1.1)

        a_gf = self._mean_from_buffer(self.roll_gf, a_idx, na, 1.3)
        a_ga = self._mean_from_buffer(self.roll_ga, a_idx, na, 1.3)
        a_xg = self._mean_from_buffer(self.roll_xg, a_idx, na, 1.3)
        a_xga = self._mean_from_buffer(self.roll_xga, a_idx, na, 1.3)
        a_pts = self._mean_from_buffer(self.roll_pts, a_idx, na, 1.1)

        nsh = int(self.split_h_len[h_idx])
        nsa = int(self.split_a_len[a_idx])

        m_h2h = int(self.h2h_len[h_idx, a_idx])
        if m_h2h > 0:
            gf_pair = self.h2h_gf[:, h_idx, a_idx, :m_h2h].astype(np.float32)
            ga_pair = self.h2h_ga[:, h_idx, a_idx, :m_h2h].astype(np.float32)
            h2h_gd = (gf_pair - ga_pair).mean(axis=1)
            h2h_pts = np.where(gf_pair > ga_pair, 3.0, np.where(gf_pair == ga_pair, 1.0, 0.0)).mean(axis=1).astype(np.float32)
        else:
            h2h_pts = np.full(self.num_sims, 1.35, dtype=np.float32)
            h2h_gd = np.zeros(self.num_sims, dtype=np.float32)

        return {
            'HomeRollingGoalsScored': h_gf,
            'HomeRollingGoalsConceded': h_ga,
            'HomeRollingPoints': h_pts,
            'HomeRollingXG': h_xg,
            'HomeRollingXGA': h_xga,
            'HomeRollingSOTFor': self._mean_from_buffer(self.roll_sot_for, h_idx, nh, 4.4),
            'HomeRollingSOTAgainst': self._mean_from_buffer(self.roll_sot_against, h_idx, nh, 4.4),
            'HomeRollingRedCards': self._mean_from_buffer(self.roll_red, h_idx, nh, 0.06),
            'HomeRollingCornersFor': self._mean_from_buffer(self.roll_cor_for, h_idx, nh, 5.0),
            'HomeRollingCornersAgainst': self._mean_from_buffer(self.roll_cor_against, h_idx, nh, 5.0),
            'HomeRollingFouls': self._mean_from_buffer(self.roll_fouls, h_idx, nh, 11.0),
            'HomeRollingYellowCards': self._mean_from_buffer(self.roll_yellow, h_idx, nh, 1.8),
            'HomeEWMAXG': self._ewma_from_buffer(self.roll_xg, h_idx, nh, ph, 1.3),
            'HomeEWMAXGA': self._ewma_from_buffer(self.roll_xga, h_idx, nh, ph, 1.3),
            'HomeEWMAPoints': self._ewma_from_buffer(self.roll_pts, h_idx, nh, ph, 1.1),
            'HomeFinishingDelta': h_gf - h_xg,
            'HomeDefendingDelta': h_ga - h_xga,
            'HomeSplitRollingXG': self.split_h_xg[:, h_idx, :nsh].mean(axis=1) if nsh > 0 else h_xg,
            'HomeSplitRollingXGA': self.split_h_xga[:, h_idx, :nsh].mean(axis=1) if nsh > 0 else h_xga,
            'HomeSplitRollingPoints': self.split_h_pts[:, h_idx, :nsh].mean(axis=1) if nsh > 0 else h_pts,
            'AwayRollingGoalsScored': a_gf,
            'AwayRollingGoalsConceded': a_ga,
            'AwayRollingPoints': a_pts,
            'AwayRollingXG': a_xg,
            'AwayRollingXGA': a_xga,
            'AwayRollingSOTFor': self._mean_from_buffer(self.roll_sot_for, a_idx, na, 4.4),
            'AwayRollingSOTAgainst': self._mean_from_buffer(self.roll_sot_against, a_idx, na, 4.4),
            'AwayRollingRedCards': self._mean_from_buffer(self.roll_red, a_idx, na, 0.06),
            'AwayRollingCornersFor': self._mean_from_buffer(self.roll_cor_for, a_idx, na, 5.0),
            'AwayRollingCornersAgainst': self._mean_from_buffer(self.roll_cor_against, a_idx, na, 5.0),
            'AwayRollingFouls': self._mean_from_buffer(self.roll_fouls, a_idx, na, 11.0),
            'AwayRollingYellowCards': self._mean_from_buffer(self.roll_yellow, a_idx, na, 1.8),
            'AwayEWMAXG': self._ewma_from_buffer(self.roll_xg, a_idx, na, pa, 1.3),
            'AwayEWMAXGA': self._ewma_from_buffer(self.roll_xga, a_idx, na, pa, 1.3),
            'AwayEWMAPoints': self._ewma_from_buffer(self.roll_pts, a_idx, na, pa, 1.1),
            'AwayFinishingDelta': a_gf - a_xg,
            'AwayDefendingDelta': a_ga - a_xga,
            'AwaySplitRollingXG': self.split_a_xg[:, a_idx, :nsa].mean(axis=1) if nsa > 0 else a_xg,
            'AwaySplitRollingXGA': self.split_a_xga[:, a_idx, :nsa].mean(axis=1) if nsa > 0 else a_xga,
            'AwaySplitRollingPoints': self.split_a_pts[:, a_idx, :nsa].mean(axis=1) if nsa > 0 else a_pts,
            'HomeH2HPoints': h2h_pts,
            'HomeH2HGoalDiff': h2h_gd,
        }

    def advance_after_match(self, h_idx, a_idx, hg, ag, lmbdas, mus, h_pts, a_pts):
        """Advance overall, venue-split, and H2H buffers after a simulated fixture."""
        sim_h_sot = np.clip(1.4 + 1.4 * lmbdas + 0.6 * hg, 1.0, 12.0).astype(np.float32)
        sim_a_sot = np.clip(1.4 + 1.4 * mus + 0.6 * ag, 1.0, 12.0).astype(np.float32)
        sim_h_red = (np.random.rand(self.num_sims) < 0.06).astype(np.float32)
        sim_a_red = (np.random.rand(self.num_sims) < 0.06).astype(np.float32)
        sim_h_cor = np.clip(3.0 + 1.8 * lmbdas, 1.0, 14.0).astype(np.float32)
        sim_a_cor = np.clip(2.6 + 1.8 * mus, 1.0, 14.0).astype(np.float32)
        sim_foul = np.full(self.num_sims, 11.0, dtype=np.float32)
        sim_yel = np.full(self.num_sims, 1.8, dtype=np.float32)

        hp_pos = int(self.roll_pos[h_idx])
        ap_pos = int(self.roll_pos[a_idx])

        self.roll_gf[:, h_idx, hp_pos] = hg.astype(np.float32)
        self.roll_ga[:, h_idx, hp_pos] = ag.astype(np.float32)
        self.roll_xg[:, h_idx, hp_pos] = lmbdas.astype(np.float32)
        self.roll_xga[:, h_idx, hp_pos] = mus.astype(np.float32)
        self.roll_sot_for[:, h_idx, hp_pos] = sim_h_sot
        self.roll_sot_against[:, h_idx, hp_pos] = sim_a_sot
        self.roll_red[:, h_idx, hp_pos] = sim_h_red
        self.roll_cor_for[:, h_idx, hp_pos] = sim_h_cor
        self.roll_cor_against[:, h_idx, hp_pos] = sim_a_cor
        self.roll_fouls[:, h_idx, hp_pos] = sim_foul
        self.roll_yellow[:, h_idx, hp_pos] = sim_yel
        self.roll_pts[:, h_idx, hp_pos] = h_pts.astype(np.float32)
        self.roll_pos[h_idx] = (hp_pos + 1) % self.roll_win
        self.roll_len[h_idx] = min(self.roll_win, int(self.roll_len[h_idx]) + 1)

        self.roll_gf[:, a_idx, ap_pos] = ag.astype(np.float32)
        self.roll_ga[:, a_idx, ap_pos] = hg.astype(np.float32)
        self.roll_xg[:, a_idx, ap_pos] = mus.astype(np.float32)
        self.roll_xga[:, a_idx, ap_pos] = lmbdas.astype(np.float32)
        self.roll_sot_for[:, a_idx, ap_pos] = sim_a_sot
        self.roll_sot_against[:, a_idx, ap_pos] = sim_h_sot
        self.roll_red[:, a_idx, ap_pos] = sim_a_red
        self.roll_cor_for[:, a_idx, ap_pos] = sim_a_cor
        self.roll_cor_against[:, a_idx, ap_pos] = sim_h_cor
        self.roll_fouls[:, a_idx, ap_pos] = sim_foul
        self.roll_yellow[:, a_idx, ap_pos] = sim_yel
        self.roll_pts[:, a_idx, ap_pos] = a_pts.astype(np.float32)
        self.roll_pos[a_idx] = (ap_pos + 1) % self.roll_win
        self.roll_len[a_idx] = min(self.roll_win, int(self.roll_len[a_idx]) + 1)

        sh_pos = int(self.split_h_pos[h_idx])
        self.split_h_xg[:, h_idx, sh_pos] = lmbdas.astype(np.float32)
        self.split_h_xga[:, h_idx, sh_pos] = mus.astype(np.float32)
        self.split_h_pts[:, h_idx, sh_pos] = h_pts.astype(np.float32)
        self.split_h_pos[h_idx] = (sh_pos + 1) % self.split_win
        self.split_h_len[h_idx] = min(self.split_win, int(self.split_h_len[h_idx]) + 1)

        sa_pos = int(self.split_a_pos[a_idx])
        self.split_a_xg[:, a_idx, sa_pos] = mus.astype(np.float32)
        self.split_a_xga[:, a_idx, sa_pos] = lmbdas.astype(np.float32)
        self.split_a_pts[:, a_idx, sa_pos] = a_pts.astype(np.float32)
        self.split_a_pos[a_idx] = (sa_pos + 1) % self.split_win
        self.split_a_len[a_idx] = min(self.split_win, int(self.split_a_len[a_idx]) + 1)

        h2h_p = int(self.h2h_pos[h_idx, a_idx])
        self.h2h_gf[:, h_idx, a_idx, h2h_p] = np.clip(hg, 0, 127).astype(np.int8)
        self.h2h_ga[:, h_idx, a_idx, h2h_p] = np.clip(ag, 0, 127).astype(np.int8)
        self.h2h_gf[:, a_idx, h_idx, h2h_p] = np.clip(ag, 0, 127).astype(np.int8)
        self.h2h_ga[:, a_idx, h_idx, h2h_p] = np.clip(hg, 0, 127).astype(np.int8)
        nxt = (h2h_p + 1) % self.h2h_win
        n_len = min(self.h2h_win, int(self.h2h_len[h_idx, a_idx]) + 1)
        self.h2h_pos[h_idx, a_idx] = nxt
        self.h2h_pos[a_idx, h_idx] = nxt
        self.h2h_len[h_idx, a_idx] = n_len
        self.h2h_len[a_idx, h_idx] = n_len

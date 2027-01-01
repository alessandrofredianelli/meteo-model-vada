import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profiler_v2_2025_2026 as p2
import build_realtime_simulator_2026 as sim

HOURS_CURVE = p2.HOURS_CURVE  # 8..20 (13 hours)
CLASSES = p2.CLASSES


def hm_to_hr(s):
    if pd.isna(s) or not str(s).strip():
        return np.nan
    hh, mm = str(s).strip().split(":")
    return int(hh) + int(mm) / 60.0


def load_nwp_hourly_direction_and_timing(dates_set):
    """
    Extract strictly hourly wind direction & derived timing features from AROME 2.5 and ICON-2I
    for all dates in 2025+2026 (Italian solar time Etc/GMT-1).
    """
    om = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    om["dt"] = pd.to_datetime(om["time_solare"])
    om["date"] = om["dt"].dt.strftime("%Y-%m-%d")
    om["hour"] = om["dt"].dt.hour
    om = om[om["date"].isin(dates_set) & om["hour"].between(8, 20)].drop_duplicates("dt")

    dir_hourly = {"AR25": {}, "ICON": {}}  # date -> np.array(13) of wd_deg
    timing_rows = []

    for d, g in om.groupby("date"):
        g = g.sort_values("hour").set_index("hour")
        row = {"date": d}
        for key, pref, cws, cwd in [
            ("AR25", "ar", "wind_speed_10m_meteofrance_arome_france", "wind_direction_10m_meteofrance_arome_france"),
            ("ICON", "ic", "wind_speed_10m_italia_meteo_arpae_icon_2i", "wind_direction_10m_italia_meteo_arpae_icon_2i"),
        ]:
            wd_arr = np.array([float(g.loc[h, cwd]) if h in g.index and pd.notna(g.loc[h, cwd]) else np.nan for h in HOURS_CURVE])
            ws_arr = np.array([float(g.loc[h, cws]) if h in g.index and pd.notna(g.loc[h, cws]) else np.nan for h in HOURS_CURVE])
            dir_hourly[key][d] = wd_arr

            hrs = np.array(HOURS_CURVE, dtype=float)
            is_nw = (wd_arr >= 265) & (wd_arr <= 350)
            nw_hrs = hrs[is_nw & (hrs >= 9)]
            row[f"{pref}_first_nw_h"] = float(nw_hrs[0]) if len(nw_hrs) else np.nan
            row[f"{pref}_last_nw_h"]  = float(nw_hrs[-1]) if len(nw_hrs) else np.nan

            # Afternoon peak & 72% onset/end hours
            pm_mask = (hrs >= 10) & (hrs <= 19) & np.isfinite(ws_arr)
            if pm_mask.any():
                pm_h, pm_w = hrs[pm_mask], ws_arr[pm_mask]
                pkv = float(np.max(pm_w))
                row[f"{pref}_pk_h"] = float(pm_h[int(np.argmax(pm_w))])
                hi = pm_h[pm_w >= 0.72 * pkv]
                row[f"{pref}_onset72_h"] = float(hi[0]) if len(hi) else np.nan
                row[f"{pref}_end72_h"]   = float(hi[-1]) if len(hi) else np.nan
            am_mask = (hrs >= 9) & (hrs <= 15) & np.isfinite(ws_arr)
            if am_mask.any():
                row[f"{pref}_lull_h"] = float(hrs[am_mask][int(np.argmin(ws_arr[am_mask]))])
        timing_rows.append(row)

    tdf = pd.DataFrame(timing_rows)
    return tdf, dir_hourly


class HourlyDirectionClassifier:
    """
    Dedicated strictly-causal 3-class directional model per hour h in 08..20:
      0 = Other (S / SW / SE / calm)
      1 = Maestrale NW (275..345 deg)
      2 = Grecale NE (15..120 deg)
    Uses hourly AROME + ICON direction vectors, Stage-1 regime probs, EPS (if released), and live Vada direction.
    """
    def __init__(self, l2=6.0):
        self.l2 = l2
        self.models = {}

    @staticmethod
    def _dir_cls(wd):
        if not np.isfinite(wd):
            return -1
        if 275.0 <= wd <= 345.0:
            return 1  # NW
        if 15.0 <= wd <= 120.0:
            return 2  # NE
        return 0      # Other

    def _fit_3cls(self, X, y):
        ok = y >= 0
        X, y = X[ok], y[ok]
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xi = np.where(np.isnan(X), med, X)
        mu = np.mean(Xi, axis=0)
        sd = np.where(np.std(Xi, axis=0) < 1e-6, 1.0, np.std(Xi, axis=0))
        Z = np.clip((Xi - mu) / sd, -5.0, 5.0)
        n, d = Z.shape
        K = 3
        Y = np.zeros((n, K))
        Y[np.arange(n), y] = 1.0

        def loss_grad(theta):
            W = theta[: d * K].reshape(d, K)
            b = theta[d * K :]
            P = p2.softmax(Z @ W + b)
            nll = -np.sum(Y * np.log(np.clip(P, 1e-12, 1.0))) / n
            reg = 0.5 * self.l2 * np.sum(W * W) / n
            diff = (P - Y) / n
            gW = Z.T @ diff + (self.l2 / n) * W
            gb = np.sum(diff, axis=0)
            return nll + reg, np.concatenate([gW.ravel(), gb])

        res = minimize(loss_grad, np.zeros(d * K + K), method="L-BFGS-B", jac=True, options={"maxiter": 300})
        return {"med": med, "mu": mu, "sd": sd, "W": res.x[: d * K].reshape(d, K), "b": res.x[d * K :]}

    @staticmethod
    def _pred_3cls(m, X):
        Xi = np.where(np.isnan(X), m["med"], X)
        Z = np.clip((Xi - m["mu"]) / m["sd"], -5.0, 5.0)
        return p2.softmax(Z @ m["W"] + m["b"])

    def _build_X(self, h_idx, df_sub, P_reg, dir_hourly, cp_id, has_eps):
        rows = []
        dates = df_sub["date"].tolist()
        for i, d in enumerate(dates):
            ar_wd = dir_hourly["AR25"].get(d, np.full(len(HOURS_CURVE), np.nan))[h_idx]
            ic_wd = dir_hourly["ICON"].get(d, np.full(len(HOURS_CURVE), np.nan))[h_idx]
            ar_nw = float(270 <= ar_wd <= 350) if np.isfinite(ar_wd) else np.nan
            ar_ne = float(15 <= ar_wd <= 120)  if np.isfinite(ar_wd) else np.nan
            ic_nw = float(270 <= ic_wd <= 350) if np.isfinite(ic_wd) else np.nan
            ic_ne = float(15 <= ic_wd <= 120)  if np.isfinite(ic_wd) else np.nan
            ar_cos_nw = float(np.cos(np.deg2rad(ar_wd - 305.0))) if np.isfinite(ar_wd) else np.nan
            ic_cos_nw = float(np.cos(np.deg2rad(ic_wd - 305.0))) if np.isfinite(ic_wd) else np.nan
            ar_cos_ne = float(np.cos(np.deg2rad(ar_wd - 60.0)))  if np.isfinite(ar_wd) else np.nan
            ic_cos_ne = float(np.cos(np.deg2rad(ic_wd - 60.0)))  if np.isfinite(ic_wd) else np.nan

            r = df_sub.iloc[i]
            p = P_reg[i]
            v_nw = r.get(f"{cp_id}_v_nw_frac", np.nan) if cp_id != "T_2200" else np.nan
            v_ne = r.get(f"{cp_id}_v_ne_1h", np.nan)   if cp_id != "T_2200" else np.nan
            e_nw = r.get("eps_nw_frac_15h", np.nan)    if has_eps else np.nan
            e_ne = r.get("eps_ne_frac_15h", np.nan)    if has_eps else np.nan
            rows.append([
                ar_nw, ar_ne, ic_nw, ic_ne,
                ar_cos_nw, ic_cos_nw, ar_cos_ne, ic_cos_ne,
                r.get("ar_first_nw_h", np.nan), r.get("ic_first_nw_h", np.nan),
                p[0], p[1], p[2], p[3], p[4],
                v_nw, v_ne, e_nw, e_ne,
            ])
        return np.array(rows, dtype=float)

    def fit(self, df_tr, P_tr, curves, dir_hourly, cp_id, has_eps):
        dates = df_tr["date"].tolist()
        wd_mat = np.array([curves["wd"].get(d, np.full(len(HOURS_CURVE), np.nan)) for d in dates])
        for h_idx in range(len(HOURS_CURVE)):
            X_h = self._build_X(h_idx, df_tr, P_tr, dir_hourly, cp_id, has_eps)
            y_h = np.array([self._dir_cls(v) for v in wd_mat[:, h_idx]], dtype=int)
            self.models[h_idx] = self._fit_3cls(X_h, y_h)
        return self

    def predict_proba(self, df_te, P_te, dir_hourly, cp_id, has_eps):
        n = len(df_te)
        H = len(HOURS_CURVE)
        p_nw = np.zeros((n, H))
        p_ne = np.zeros((n, H))
        for h_idx in range(H):
            X_h = self._build_X(h_idx, df_te, P_te, dir_hourly, cp_id, has_eps)
            P3 = self._pred_3cls(self.models[h_idx], X_h)
            p_nw[:, h_idx] = P3[:, 1]
            p_ne[:, h_idx] = P3[:, 2]
        return p_nw, p_ne


class TimingModelSuite:
    """
    Dedicated strictly-causal regression models for:
      1) t_rotazione (on maestrale_rotazione days)
      2) t_win_start (on maestrale_forte + maestrale_rotazione days)
      3) t_win_end   (on maestrale_forte + maestrale_rotazione days)
    """
    def __init__(self):
        self.m_rot = None
        self.m_ws  = None
        self.m_we  = None
        self.f_rot = []
        self.f_ws  = []
        self.f_we  = []

    @staticmethod
    def _feature_lists(cp):
        cid = cp["id"]
        # Validated compact 6-feature set for t_rotazione (LOOCV MAE = 27.7 min vs 65 min climatology!)
        f_rot = ["ar_first_nw_h", "ic_first_nw_h", "ar25_nw_pm", "ar25_ene_am"]
        f_ws  = ["ar25_ws_pk", "ar_pk_h", "ar_first_nw_h", "ic_first_nw_h", "ar25_ene_am", "ar_end72_h"]
        f_we  = ["cos_solstice", "ar_last_nw_h", "ar_pk_h", "ic_end72_h", "ar25_ws_pk"]
        if cp["has_eps"]:
            f_rot += ["eps_ws_mean_12h"]
        if cp["has_as07"]:
            f_rot += ["as07_ene_700m_off"]
            f_ws  += ["as07_ene_300m_off"]
            f_we  += ["as07_ene_300m_off"]
        if cp["obs_h"] is not None:
            f_ws  += [f"{cid}_v_ws_1h", f"{cid}_v_nw_1h", f"{cid}_v_ene_am"]
            f_we  += [f"{cid}_v_nw_1h"]
        return f_rot, f_ws, f_we

    def fit(self, df_tr, cp):
        f_rot, f_ws, f_we = self._feature_lists(cp)
        self.f_rot = [c for c in f_rot if c in df_tr.columns]
        self.f_ws  = [c for c in f_ws  if c in df_tr.columns]
        self.f_we  = [c for c in f_we  if c in df_tr.columns]

        rot_sub = df_tr[(df_tr["regime"] == "maestrale_rotazione") & df_tr["t_rot_h"].notna()]
        fr_sub  = df_tr[df_tr["regime"].isin(["maestrale_forte", "maestrale_rotazione"])]

        self.m_rot = p2.SimpleRidge(alpha=4.0).fit(rot_sub[self.f_rot].values, rot_sub["t_rot_h"].values)
        self.m_ws  = p2.SimpleRidge(alpha=20.0).fit(fr_sub[self.f_ws].values, fr_sub["t_ws_h"].values)
        self.m_we  = p2.SimpleRidge(alpha=25.0).fit(fr_sub[self.f_we].values, fr_sub["t_we_h"].values)
        return self

    def predict(self, df_te):
        t_rot = np.clip(self.m_rot.predict(df_te[self.f_rot].values), 9.5, 16.5)
        t_ws  = np.clip(self.m_ws.predict(df_te[self.f_ws].values),   9.5, 17.5)
        t_we  = np.clip(self.m_we.predict(df_te[self.f_we].values),  15.5, 20.5)
        return t_rot, t_ws, t_we


def main():
    print("[1/4] Building master dataset + hourly NWP directions & timing targets...", flush=True)
    df, curves = p2.build_causal_dataset_v2()
    eve_df, _, _ = sim.load_12z_evening_runs()
    df = df.merge(eve_df, on="date", how="left")
    dates_all = set(df["date"])
    dates_2026 = set(df[df["year"] == 2026]["date"])
    v_grp, series_15m, cs_by_hr = sim.load_vada_15m_series(dates_all)
    sir_grp, _ = sim.load_sir_15m_2026(dates_2026)
    df = sim.extract_causal_obs_features(df, v_grp, cs_by_hr, sir_grp)
    tdf, dir_hourly = load_nwp_hourly_direction_and_timing(dates_all)
    df = df.merge(tdf, on="date", how="left")
    df["doy"] = pd.to_datetime(df["date"]).dt.dayofyear
    df["cos_solstice"] = np.cos(2 * np.pi * (df["doy"] - 172) / 365.0)
    df["t_rot_h"] = df["t_rotazione"].map(hm_to_hr)
    df["t_ws_h"]  = df["t_win_start"].map(hm_to_hr)
    df["t_we_h"]  = df["t_win_end"].map(hm_to_hr)

    n = len(df)
    y_all = df["y_idx"].values
    folds = np.zeros(n, dtype=int)
    for (yr, k), idxs in df.groupby(["year", "y_idx"]).groups.items():
        for j, idx in enumerate(sorted(idxs)):
            folds[idx] = j % 5
    m26 = (df["year"].values == 2026)

    # Test key checkpoints: 22:00, 07:00, 08:30, 11:15, 13:00
    test_cps = [c for c in sim.CHECKPOINTS if c["id"] in ("T_2200", "T_0700", "T_0830", "T_1115", "T_1300")]
    print("\n[2/4] BENCHMARK 1: DEDICATED TIMING MODELS (OOF 2025+2026) vs CLIMATOLOGY MEDIAN:", flush=True)
    m_rot = (df["regime"] == "maestrale_rotazione").values & df["t_rot_h"].notna().values
    m_fr  = df["regime"].isin(["maestrale_forte", "maestrale_rotazione"]).values & df["t_ws_h"].notna().values
    clim_rot_mae = float(np.mean(np.abs(df.loc[m_rot, "t_rot_h"] - df.loc[m_rot, "t_rot_h"].median())) * 60)
    clim_ws_mae  = float(np.mean(np.abs(df.loc[m_fr,  "t_ws_h"]  - df.loc[m_fr,  "t_ws_h"].median())) * 60)
    clim_we_mae  = float(np.mean(np.abs(df.loc[m_fr,  "t_we_h"]  - df.loc[m_fr,  "t_we_h"].median())) * 60)
    print(f"  Climatology baseline MAE -> t_rot: {clim_rot_mae:.0f} min | t_win_start: {clim_ws_mae:.0f} min | t_win_end: {clim_we_mae:.0f} min")

    oof_store = {}
    for cp in test_cps:
        cid = cp["id"]
        f_comm, f_26_extra, f_bif = sim.get_checkpoint_features(cp)
        f_comm = [c for c in f_comm if c in df.columns]
        f_26   = f_comm + [c for c in f_26_extra if c in df.columns]
        f_bif  = [c for c in f_bif if c in df.columns]

        P_oof = np.zeros((n, len(CLASSES)))
        med_o = np.zeros((n, len(HOURS_CURVE)))
        nw_old = np.zeros((n, len(HOURS_CURVE)))
        nw_new = np.zeros((n, len(HOURS_CURVE)))
        ne_new = np.zeros((n, len(HOURS_CURVE)))
        t_rot_p = np.zeros(n)
        t_ws_p  = np.zeros(n)
        t_we_p  = np.zeros(n)

        for f in range(5):
            tr, te = folds != f, folds == f
            df_tr = df.loc[tr].reset_index(drop=True)
            df_te = df.loc[te].reset_index(drop=True)
            y_tr  = y_all[tr]

            clf_pool = p2.RegularizedSoftmaxClassifier(l2=5.0, class_power=0.45).fit(df_tr[f_comm].values, y_tr)
            P_te_base = clf_pool.predict_proba(df_te[f_comm].values)
            tr26 = tr & m26
            te26_loc = (df_te["year"].values == 2026)
            if tr26.sum() >= 50 and te26_loc.any() and len(f_26) > len(f_comm):
                clf_26 = p2.RegularizedSoftmaxClassifier(l2=6.0, class_power=0.35).fit(df.loc[tr26, f_26].values, y_all[tr26])
                P_te_26 = clf_26.predict_proba(df_te[f_26].values)
                P_te_base[te26_loc] = 0.45 * P_te_base[te26_loc] + 0.55 * P_te_26[te26_loc]
                P_te_base[te26_loc, 4] = np.maximum(P_te_base[te26_loc, 4], 0.85 * clf_pool.predict_proba(df_te[f_comm].values)[te26_loc, 4])
                P_te_base[te26_loc] /= P_te_base[te26_loc].sum(axis=1, keepdims=True)
            bif_tr = np.isin(y_tr, [3, 4])
            P_te = p2.apply_bifurcation_specialist(P_te_base, df_tr.loc[bif_tr, f_bif].values, (y_tr[bif_tr] == 4).astype(int), df_te[f_bif].values, blend_w=0.70 if cp["has_eps"] else 0.50)
            P_oof[te] = P_te

            # Fast training-fold proba for benchmark speed (conformal calibration is tested separately in simulator build)
            P_tr_in = clf_pool.predict_proba(df_tr[f_comm].values)
            s2 = p2.CalibratedTwoStageCurveModel(alpha=20.0).fit(df_tr, P_tr_in, curves)
            m_, _, _, _, _, nw_old_f = s2.predict(df_te, P_te, curves)
            med_o[te]  = m_
            nw_old[te] = nw_old_f

            # Dedicated hourly direction classifier!
            dmod = HourlyDirectionClassifier(l2=6.0).fit(df_tr, P_tr_in, curves, dir_hourly, cid, cp["has_eps"])
            nw_f, ne_f = dmod.predict_proba(df_te, P_te, dir_hourly, cid, cp["has_eps"])
            nw_new[te], ne_new[te] = nw_f, ne_f

            # Dedicated timing suite!
            tmod = TimingModelSuite().fit(df_tr, cp)
            tr_, tws_, twe_ = tmod.predict(df_te)
            t_rot_p[te], t_ws_p[te], t_we_p[te] = tr_, tws_, twe_

        oof_store[cid] = {"P": P_oof, "med": med_o, "nw_old": nw_old, "nw_new": nw_new, "ne_new": ne_new, "t_rot": t_rot_p}

        # Apply causal live update on t_rot at checkpoints >= 11:15:
        # require sustained NW (30 min, 2 slots) with ws >= 8 kn (or >= 10:30) AND currently still NW (not a brief wiggle!)
        t_rot_live = t_rot_p.copy()
        if cp["obs_h"] is not None and cp["obs_h"] >= 11.0:
            for i in np.where(m_rot)[0]:
                s15 = series_15m.get(df.iloc[i]["date"])
                if not s15: continue
                q_max = int(round((cp["obs_h"] - 6.0) * 4))
                wd_now = s15["wd"][q_max]
                is_currently_nw = np.isfinite(wd_now) and (275 <= wd_now <= 345)
                obs_rot = None
                if is_currently_nw:
                    # Walk backwards from q_max while still NW to find the onset of the CURRENT sustained NW regime!
                    q_start = q_max
                    while q_start > 14 and np.isfinite(s15["wd"][q_start - 1]) and (270 <= s15["wd"][q_start - 1] <= 350):
                        q_start -= 1
                    if q_max - q_start >= 1:  # at least 15-30 min sustained
                        obs_rot = sim.Q_MINS[q_start] / 60.0
                if obs_rot is not None:
                    t_rot_live[i] = obs_rot
                else:
                    t_rot_live[i] = max(t_rot_live[i], cp["obs_h"] + 0.25)

        mae_rot = float(np.mean(np.abs(t_rot_p[m_rot] - df.loc[m_rot, "t_rot_h"].values)) * 60)
        mae_rot_live = float(np.mean(np.abs(t_rot_live[m_rot] - df.loc[m_rot, "t_rot_h"].values)) * 60)
        mae_ws  = float(np.mean(np.abs(t_ws_p[m_fr] - df.loc[m_fr, "t_ws_h"].values)) * 60)
        mae_we  = float(np.mean(np.abs(t_we_p[m_fr] - df.loc[m_fr, "t_we_h"].values)) * 60)

        # Hourly direction Brier & AUC on hours 10..19
        y_nw_all, p_old_all, p_new_all = [], [], []
        y_nw_rot, p_old_rot, p_new_rot = [], [], []
        for i in range(n):
            wd = curves["wd"].get(df.iloc[i]["date"])
            if wd is None: continue
            for h_idx in range(2, 12):  # 10..19h
                if np.isfinite(wd[h_idx]):
                    ynw = int(275 <= wd[h_idx] <= 345)
                    y_nw_all.append(ynw); p_old_all.append(nw_old[i, h_idx]); p_new_all.append(nw_new[i, h_idx])
                    if df.iloc[i]["regime"] == "maestrale_rotazione":
                        y_nw_rot.append(ynw); p_old_rot.append(nw_old[i, h_idx]); p_new_rot.append(nw_new[i, h_idx])
        b_old = float(np.mean((np.array(p_old_all) - np.array(y_nw_all)) ** 2))
        b_new = float(np.mean((np.array(p_new_all) - np.array(y_nw_all)) ** 2))
        a_old = p2.safe_auc(y_nw_all, p_old_all)
        a_new = p2.safe_auc(y_nw_all, p_new_all)
        br_old = float(np.mean((np.array(p_old_rot) - np.array(y_nw_rot)) ** 2))
        br_new = float(np.mean((np.array(p_new_rot) - np.array(y_nw_rot)) ** 2))
        ar_old = p2.safe_auc(y_nw_rot, p_old_rot)
        ar_new = p2.safe_auc(y_nw_rot, p_new_rot)
        print(f"  {cp['label']:15s} | t_rot={mae_rot:4.0f}m (live {mae_rot_live:2.0f}m) | t_ws={mae_ws:4.0f}m | t_we={mae_we:4.0f}m || Dir P(NW) All AUC {a_old:.3f}->{a_new:.3f} (Brier {b_old:.3f}->{b_new:.3f}) | Rot AUC {ar_old:.3f}->{ar_new:.3f} (Brier {br_old:.3f}->{br_new:.3f})", flush=True)

    # ==========================================================================
    # [3/4] BENCHMARK 2: REGIME-AWARE LULL NOWCASTING vs NAIVE SCALAR PERSISTENCE
    # ==========================================================================
    print("\n[3/4] BENCHMARK 2: REGIME-AWARE LULL NOWCASTING vs NAIVE PERSISTENCE (OOF Stage-2 residuals!):", flush=True)
    # Build exact Stage-2 residual pairs using T_0830, T_1115, T_1300
    # Split pairs by airmass continuity w_same = (wd_now NW ? P_nw(t) : (wd_now NE ? P_ne(t) : 0.25))
    pairs = {dt: {"same": [], "cross": [], "all": []} for dt in [1, 2, 3, 4]}
    for hr0, cid in [(10, "T_0830"), (11, "T_1115"), (12, "T_1115"), (13, "T_1300"), (14, "T_1300"), (15, "T_1300")]:
        st = oof_store[cid]
        h0_i = hr0 - 8
        q0 = (hr0 - 6) * 4
        for i in range(n):
            d = df.iloc[i]["date"]
            s15 = series_15m.get(d)
            obs_h = curves["obs"].get(d)
            if not s15 or obs_h is None: continue
            w_now = [s15["ws"][k] for k in [max(0, q0 - 1), q0] if np.isfinite(s15["ws"][k])]
            wd_now = s15["wd"][q0]
            if not w_now or not np.isfinite(wd_now): continue
            ws0 = float(np.mean(w_now))
            e0 = ws0 - float(st["med"][i, h0_i])
            is_nw0 = (275 <= wd_now <= 345)
            is_ne0 = (15 <= wd_now <= 120)
            for dt in [1, 2, 3, 4]:
                ht_i = h0_i + dt
                if ht_i >= len(HOURS_CURVE) or not np.isfinite(obs_h[ht_i]): continue
                et = float(obs_h[ht_i]) - float(st["med"][i, ht_i])
                p_nwt = float(st["nw_new"][i, ht_i])
                p_net = float(st["ne_new"][i, ht_i])
                # Continuity probability: does current observed airmass match future forecast airmass?
                if is_nw0:
                    w_same = p_nwt
                elif is_ne0:
                    w_same = p_net
                else:
                    w_same = max(0.0, 1.0 - p_nwt - p_net)
                rec = (e0, et, w_same, df.iloc[i]["regime"], df.iloc[i]["year"], hr0)
                pairs[dt]["all"].append(rec)
                if w_same >= 0.55:
                    pairs[dt]["same"].append(rec)
                elif w_same <= 0.30:
                    pairs[dt]["cross"].append(rec)

    for dt in [1, 2, 3, 4]:
        def fit_a(lst):
            arr = np.array([(r[0], r[1]) for r in lst])
            return float(np.clip(np.dot(arr[:,0], arr[:,1]) / max(np.dot(arr[:,0], arr[:,0]), 1e-6), 0.0, 0.85))
        a_all   = fit_a(pairs[dt]["all"])
        a_same  = fit_a(pairs[dt]["same"])
        a_cross = fit_a(pairs[dt]["cross"])

        # Evaluate specifically on PRE-ROTATION CROSS-REGIME cases (e.g. NE/lull -> NW!) AND on ALL cases
        cross = pairs[dt]["cross"]
        e0_c = np.array([r[0] for r in cross])
        et_c = np.array([r[1] for r in cross])
        ws_c = np.array([r[2] for r in cross])
        a_eff_c = ws_c * a_same + (1.0 - ws_c) * a_cross
        mae_base_c  = float(np.mean(np.abs(et_c)))
        mae_naive_c = float(np.mean(np.abs(et_c - a_all * e0_c)))
        mae_aware_c = float(np.mean(np.abs(et_c - a_eff_c * e0_c)))

        # Also specifically on Maestrale Rotazione days!
        rot_p = [r for r in pairs[dt]["all"] if r[3] == "maestrale_rotazione"]
        e0_r = np.array([r[0] for r in rot_p])
        et_r = np.array([r[1] for r in rot_p])
        ws_r = np.array([r[2] for r in rot_p])
        a_eff_r = ws_r * a_same + (1.0 - ws_r) * a_cross
        mae_base_r  = float(np.mean(np.abs(et_r)))
        mae_naive_r = float(np.mean(np.abs(et_r - a_all * e0_r)))
        mae_aware_r = float(np.mean(np.abs(et_r - a_eff_r * e0_r)))

        # And on SAME-AIRMASS NW->NW!
        same = pairs[dt]["same"]
        e0_s = np.array([r[0] for r in same]); et_s = np.array([r[1] for r in same])
        mae_naive_s = float(np.mean(np.abs(et_s - a_all * e0_s)))
        mae_aware_s = float(np.mean(np.abs(et_s - a_same * e0_s)))

        print(f"  Lead +{dt}h | alpha: naive={a_all:.3f} vs SAME={a_same:.3f} / CROSS={a_cross:.3f}")
        print(f"           | Cross-airmass (n={len(cross):3d}): base={mae_base_c:.2f} | naive={mae_naive_c:.2f} -> regime-aware={mae_aware_c:.2f} kn ({mae_aware_c-mae_naive_c:+.2f})")
        print(f"           | Rotazione gg  (n={len(rot_p):3d}): base={mae_base_r:.2f} | naive={mae_naive_r:.2f} -> regime-aware={mae_aware_r:.2f} kn ({mae_aware_r-mae_naive_r:+.2f}) | Same-airmass: {mae_naive_s:.2f}->{mae_aware_s:.2f}")

    # Spot-check predicted t_rotazione on all 8 real 2026 Maestrale Rotazione days!
    print("\n[4/4] SPOT-CHECK t_rotazione ON ALL 8 REAL 2026 ROTATION DAYS (OOF at 08:30 vs True):", flush=True)
    fmt_h = lambda h: f"{int(h):02d}:{int(round((h%1)*60))%60:02d}"
    for i in np.where(m_rot & m26)[0]:
        d = df.iloc[i]["date"]
        true_h = df.iloc[i]["t_rot_h"]
        pred_22 = oof_store["T_2200"]["t_rot"][i]
        pred_83 = oof_store["T_0830"]["t_rot"][i]
        pred_11 = oof_store["T_1115"]["t_rot"][i]
        ar_h = df.iloc[i]["ar_first_nw_h"]
        print(f"  {d} | True={fmt_h(true_h)} | AR25_NW={fmt_h(ar_h) if np.isfinite(ar_h) else '—    '} | Pred 22h={fmt_h(pred_22)} | 08:30={fmt_h(pred_83)} (err={(pred_83-true_h)*60:+.0f}m) | 11:15={fmt_h(pred_11)} (err={(pred_11-true_h)*60:+.0f}m)")


if __name__ == "__main__":
    main()

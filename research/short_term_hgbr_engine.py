"""
Stage-3 Short-Term Non-Linear Nowcaster Engine (`v6` — Strategic Brain + v5-style HGBR)
======================================================================================
Builds the strictly causal 15-minute daytime panel (`08:00 -> 20:00` Italian solar time
`Etc/GMT-1`) across all 415 days of `2025 + 2026`, trains the hybrid multi-horizon
`HistGradientBoostingRegressor` short-term nowcaster (`+15m, +30m, +60m, +90m, +120m,
+180m, +240m`, fading smoothly to the Strategic Base Curve at `+300m`), and benchmarks:

  0) `Strat_Static`: Strategic Multi-Model Base Curve (no intra-hour live anchor)
  1) `Strat_Persist`: Current Simulator (`Strategic Base + Regime-Aware Analytical Persistence`)
  2) `GitHub_v5`: Reference blind 2026 metrics of production `Nowcaster Stage 2 v5`
  3) `Unified_v6_Blind25`: Unified Strategic + HGBR trained ONLY on 2025, tested blind on 2026
  4) `Unified_v6_OOF`: Unified Strategic + HGBR (Core features, 5-Fold Day-Grouped OOF)
  5) `Unified_v6_SIR_OOF`: Unified Strategic + HGBR (+ Live 15m SIR sentinels & WRF, 5-Fold OOF)
"""
import os
import sys
import time
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR  = os.path.join(BASE_DIR, "research", "output")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profiler_v2_2025_2026 as p2
import build_realtime_simulator_2026 as sim
import unified_strategic_nowcaster_v6 as u6

Q_MINS = sim.Q_MINS          # 360..1200 (57 slots: 06:00..20:00)
Q_HRS  = np.array(sim.Q_HRS) # 6.00..20.00
HOURS_CURVE = np.array(p2.HOURS_CURVE, dtype=float)  # 8.0..20.0 (13 hourly nodes)

HORIZONS_MIN = u6.HORIZONS_MIN      # [15, 30, 60, 90, 120, 180, 240]
SHORT_HORIZONS = u6.SHORT_HORIZONS  # {15, 30, 60}
FADE_END_MIN = u6.FADE_END_MIN      # 300


def active_cp_for_hour(hr_f: float) -> dict:
    """Return the most recent operational checkpoint released at or before `hr_f`."""
    act = sim.CHECKPOINTS[0]
    for cp in sim.CHECKPOINTS:
        if cp["t"] <= hr_f + 1e-6:
            act = cp
    return act


CACHE_CORR15_JOBLIB = os.path.join(OUT_DIR, "nwp15_corr_2025_2026.joblib")


def compute_leakfree_corrector_15m(dates_set: set) -> dict:
    """
    Compute leak-free 15-min interpolated NWP (`ws_AR25, ws_ICON, T_AR25, rad_AR25, cld_AR25`)
    and `MM_HGBR` corrector (`ws_corr`):
      - 5-fold GroupKFold OOF on 2024-2025 (zero in-sample residual leakage on 2025!)
      - Saved `corrector_mm_hgbr_artifacts.joblib` (trained on 2024-2025) on 2026.
    Returns dict: date -> dict of 57-element numpy arrays aligned to `Q_MINS` (06:00..20:00).
    """
    if os.path.exists(CACHE_CORR15_JOBLIB):
        cached = joblib.load(CACHE_CORR15_JOBLIB)
        if dates_set.issubset(cached.keys()):
            return cached
    nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp["dt"] = pd.to_datetime(nwp["time_solare"])
    nwp = nwp.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)

    models_map = {"AR25": "meteofrance_arome_france", "ICON": "italia_meteo_arpae_icon_2i"}
    for tag, suf in models_map.items():
        rr = np.deg2rad(nwp[f"wind_direction_10m_{suf}"])
        nwp[f"ws_{tag}"] = nwp[f"wind_speed_10m_{suf}"]
        nwp[f"u_{tag}"]  = -nwp[f"ws_{tag}"] * np.sin(rr)
        nwp[f"v_{tag}"]  = -nwp[f"ws_{tag}"] * np.cos(rr)
        nwp[f"gust_{tag}"] = nwp[f"wind_gusts_10m_{suf}"]
        nwp[f"T_{tag}"]  = nwp[f"temperature_2m_{suf}"]
        nwp[f"P_{tag}"]  = nwp[f"pressure_msl_{suf}"]
        nwp[f"rad_{tag}"] = nwp[f"shortwave_radiation_{suf}"]
        nwp[f"cld_{tag}"] = nwp[f"cloud_cover_{suf}"]

    nwp["date"] = nwp["dt"].dt.strftime("%Y-%m-%d")
    nwp["year"] = nwp["dt"].dt.year
    nwp["hour"] = nwp["dt"].dt.hour
    doy = nwp["dt"].dt.day_of_year
    nwp["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    nwp["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    gh = nwp.groupby("date")
    for tag in models_map:
        nwp[f"gust_ratio_{tag}"] = nwp[f"gust_{tag}"] / (nwp[f"ws_{tag}"] + 1.0)
        nwp[f"ws_m1_{tag}"] = gh[f"ws_{tag}"].shift(1).fillna(nwp[f"ws_{tag}"])
        nwp[f"ws_p1_{tag}"] = gh[f"ws_{tag}"].shift(-1).fillna(nwp[f"ws_{tag}"])
        nwp[f"dws_m1_{tag}"] = nwp[f"ws_{tag}"] - nwp[f"ws_m1_{tag}"]
        nwp[f"dws_p1_{tag}"] = nwp[f"ws_p1_{tag}"] - nwp[f"ws_{tag}"]
        nwp[f"dP_3h_{tag}"] = gh[f"P_{tag}"].diff(3).fillna(0.0)

    # Load hourly Vada obs for 2024-2025 OOF corrector fit
    obs = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
    obs["dt"] = pd.to_datetime(obs["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    c_ws = next(c for c in obs.columns if "Vento_Media" in c)
    obs["ws_obs"] = pd.to_numeric(obs[c_ws], errors="coerce") * p2.MS_TO_KN
    obs_hr = obs[obs["dt"].dt.minute == 0][["dt", "ws_obs"]].drop_duplicates("dt")
    nwp = nwp.merge(obs_hr, on="dt", how="left")
    nwp = nwp[nwp["ws_AR25"].notna() & nwp["ws_ICON"].notna()].copy().reset_index(drop=True)

    corr_art = joblib.load(os.path.join(BASE_DIR, "src", "corrector_mm_hgbr_artifacts.joblib"))
    mm_feats = corr_art["features"]

    tr_mask = (nwp["year"] < 2026) & nwp["ws_obs"].notna()
    te_mask = ~tr_mask
    tr_idx = nwp.index[tr_mask]
    X_tr, y_tr, grp_tr = nwp.loc[tr_idx, mm_feats].values, nwp.loc[tr_idx, "ws_obs"].values, nwp.loc[tr_idx, "date"].values
    gkf = GroupKFold(n_splits=5)
    for q, cname in [(0.50, "mm_q50"), (0.75, "mm_q75")]:
        arr = np.zeros(len(nwp))
        oof = np.zeros(len(tr_idx))
        for f_tr, f_va in gkf.split(X_tr, y_tr, grp_tr):
            mq = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=220, max_depth=5,
                learning_rate=0.05, min_samples_leaf=40, random_state=42
            )
            mq.fit(X_tr[f_tr], y_tr[f_tr])
            oof[f_va] = np.clip(mq.predict(X_tr[f_va]), 0.0, None)
        arr[tr_idx] = oof
        arr[nwp.index[te_mask]] = np.clip(corr_art["q_models"][q].predict(nwp.loc[te_mask, mm_feats].values), 0.0, None)
        nwp[cname] = arr

    dm = nwp.groupby("date")["mm_q50"].transform("mean").values
    dx = nwp.groupby("date")["mm_q50"].transform("max").values
    wp = np.clip((nwp["mm_q50"].values - dm) / np.maximum(dx - dm, 1.0), 0.0, 1.0)
    alpha_pk = float(corr_art.get("peak_blend_weight", 0.65))
    nwp["ws_corr"] = (1.0 - alpha_pk * wp) * nwp["mm_q50"].values + (alpha_pk * wp) * nwp["mm_q75"].values

    cols = ["ws_corr", "ws_AR25", "ws_ICON", "T_AR25", "rad_AR25", "cld_AR25"]
    nwp15 = nwp.set_index("dt")[cols].resample("15min").interpolate("time", limit=4).reset_index()
    nwp15["date"] = nwp15["dt"].dt.strftime("%Y-%m-%d")
    nwp15["mins"] = nwp15["dt"].dt.hour * 60 + nwp15["dt"].dt.minute
    nwp15 = nwp15[nwp15["date"].isin(dates_set) & nwp15["mins"].between(360, 1200)].copy()

    out = {}
    for d, g in nwp15.groupby("date"):
        gi = g.drop_duplicates("mins").set_index("mins")
        out[d] = {
            c: np.array([float(gi.loc[m, c]) if m in gi.index and np.isfinite(gi.loc[m, c]) else np.nan for m in Q_MINS])
            for c in cols
        }
    joblib.dump(out, CACHE_CORR15_JOBLIB)
    return out


def interp_curve_to_15m(arr13: np.ndarray) -> np.ndarray:
    """Interpolate a 13-element hourly array (`08:00..20:00`) onto the 57-slot `Q_MINS` grid (`06:00..20:00`)."""
    arr13 = np.asarray(arr13, dtype=float)
    valid = np.isfinite(arr13)
    out = np.full(len(Q_MINS), np.nan)
    if valid.sum() < 2:
        return out
    xh = HOURS_CURVE[valid]
    yv = arr13[valid]
    mask = (Q_HRS >= xh[0] - 1e-6) & (Q_HRS <= xh[-1] + 1e-6)
    out[mask] = np.interp(Q_HRS[mask], xh, yv)
    return out


def build_15m_panel(df, folds, curves, wrf12_curves, series_15m, sir_15m, oof_by_cp, nwp15_map):
    """
    Build the complete daytime (`08:00 -> 20:00`, slots `q = 8..56`) 15-minute master structure
    per day so every horizon `h_min` can extract strictly causal `(t0, t_fut)` rows with zero leakage.
    """
    cp_for_q = [active_cp_for_hour(float(hr)) for hr in Q_HRS]

    # Pre-interpolate all checkpoint OOF curves onto the 57-slot grid per day
    n_days = len(df)
    cp_interp = {}
    for cp in sim.CHECKPOINTS:
        cid = cp["id"]
        st = oof_by_cp[cid]
        med57  = np.array([interp_curve_to_15m(st["med"][i])  for i in range(n_days)])
        hw5057 = np.array([interp_curve_to_15m(st["hw50"][i]) for i in range(n_days)])
        hw8057 = np.array([interp_curve_to_15m(st["hw80"][i]) for i in range(n_days)])
        nw57   = np.array([interp_curve_to_15m(st["nw"][i])   for i in range(n_days)])
        ne57   = np.array([interp_curve_to_15m(st["ne"][i])   for i in range(n_days)])
        cp_interp[cid] = {
            "P": st["P"], "med": med57, "hw50": hw5057, "hw80": hw8057,
            "nw": nw57, "ne": ne57, "tr": st["tr"], "tws": st["tws"], "twe": st["twe"],
        }

    day_packs = []
    for i in range(n_days):
        row = df.iloc[i]
        d = row["date"]
        s15 = series_15m.get(d)
        n15 = nwp15_map.get(d)
        if s15 is None or n15 is None:
            continue

        ws  = np.asarray(s15["ws"], dtype=float)
        wg  = np.asarray(s15["wg"], dtype=float)
        wd  = np.asarray(s15["wd"], dtype=float)
        rh  = np.asarray(s15["rh"], dtype=float)
        pr  = np.asarray(s15["p"], dtype=float)
        rad = np.asarray(s15["rad"], dtype=float) / 900.0  # W/m^2 over 15 min
        gsp = wg - ws
        wnw = ws * np.cos(np.deg2rad(wd - 300.0))
        ene = ws * np.cos(np.deg2rad(wd - 60.0))
        is_nw = np.where(np.isfinite(wd), ((wd >= 275.0) & (wd <= 345.0)).astype(float), np.nan)
        is_ne = np.where(np.isfinite(wd), ((wd >= 15.0) & (wd <= 120.0)).astype(float), np.nan)
        is_land = np.where(np.isfinite(wd), ((wd >= 350.0) | (wd <= 130.0)).astype(float), np.nan)

        # Optional 2026 WRF & MOLOCH 15m curves
        mol57 = interp_curve_to_15m(curves["MOLOCH"].get(d, np.full(13, np.nan)))
        wrf00_57 = interp_curve_to_15m(curves["WRF15"].get(d, np.full(13, np.nan)))
        wrf12_57 = interp_curve_to_15m(wrf12_curves.get(d, np.full(13, np.nan)))

        # Optional 2026 SIR 15m live stations
        sir_d = sir_15m.get(d, {})
        def sir_comp(key):
            sd = sir_d.get(key)
            if not sd:
                return np.full(57, np.nan), np.full(57, np.nan), np.full(57, np.nan)
            sws = np.asarray(sd["ws"], dtype=float)
            swd = np.asarray(sd["wd"], dtype=float)
            sp  = np.asarray(sd["p"], dtype=float) if sd.get("p") is not None else np.full(57, np.nan)
            return sws * np.cos(np.deg2rad(swd - 300.0)), sws * np.cos(np.deg2rad(swd - 60.0)), sp

        gorg_nw, _, gorg_p = sir_comp("gorg")
        cec_nw, _, cec_p   = sir_comp("cec")
        _, volt_ene, _     = sir_comp("volt")
        _, mont_ene, _     = sir_comp("mont")
        dp_gc = gorg_p - cec_p

        doy = int(s15["doy"])
        day_packs.append({
            "day_idx": i,
            "date": d,
            "year": int(row["year"]),
            "fold": int(folds[i]),
            "regime": row["regime"],
            "sin_doy": float(np.sin(2 * np.pi * doy / 365.25)),
            "cos_doy": float(np.cos(2 * np.pi * doy / 365.25)),
            "ws": ws, "wg": wg, "wd": wd, "rh": rh, "pr": pr, "rad": rad,
            "gsp": gsp, "wnw": wnw, "ene": ene,
            "is_nw": is_nw, "is_ne": is_ne, "is_land": is_land,
            "n15": n15, "mol57": mol57, "wrf00_57": wrf00_57, "wrf12_57": wrf12_57,
            "gorg_nw": gorg_nw, "cec_nw": cec_nw, "volt_ene": volt_ene, "mont_ene": mont_ene, "dp_gc": dp_gc,
            "eps_nw15": float(row.get("eps_nw_frac_15h", np.nan)),
            "eps_ws15": float(row.get("eps_ws_mean_15h", np.nan)),
            "as07_300": float(row.get("as07_ene_300m_off", np.nan)),
            "as10_300": float(row.get("as10_ene_300m_off", np.nan)),
            "as07_dp":  float(row.get("as07_dp_gorg_vada", np.nan)),
        })

    return day_packs, cp_for_q, cp_interp


CORE_FEATURES = [
    # Live Vada speed, direction, gusts & short-term accelerations (<= t0)
    "ws_t0", "ws_30m", "ws_1h", "gust_t0", "gsp_t0", "gsp_1h",
    "wnw_t0", "ene_t0", "is_nw_t0", "is_ne_t0",
    "dws_15m", "dws_30m", "dws_1h", "dws_2h",
    "dwnw_30m", "dwnw_1h", "dene_1h",
    # Live Vada pressure, humidity, clear-sky solar & daily cumulative regime memory (<= t0)
    "P_t0", "dP_1h", "dP_2h", "RH_t0", "dRH_1h", "dRH_2h",
    "rad_t0", "rad_def_t0", "ws_max_today", "am_ene_obs", "am_land_frac",
    # Live + Strategic Rotation Clock (Regime-Clock)
    "has_turned_nw", "hrs_since_turn_t0", "hrs_since_turn_fut",
    "t_rot_eff", "dt_rot_t0", "dt_rot_fut", "is_post_rot_fut", "cross_rot_front",
    # Strategic Multi-Model Brain (OOF at cp(t0))
    "P_altri", "P_deb", "P_forte", "P_rot", "P_norot", "P_strong",
    "ws_strat_t0", "ws_strat_fut", "ramp_strat", "ws_strat_pk",
    "res_strat_t0", "res_strat_30m", "res_strat_1h",
    "p_nw_t0", "p_ne_t0", "p_nw_fut", "p_ne_fut", "w_same_airmass",
    # Leak-free NWP & Corrector + ASSIM/EPS/MOLOCH context (causal at cp(t0))
    "ws_corr_t0", "ws_corr_fut", "ramp_corr", "res_corr_t0",
    "ws_ar_t0", "ws_ar_fut", "ramp_ar", "ws_ic_fut", "T_ar_fut", "cld_ar_fut",
    "ws_mol_fut", "eps_nw15", "eps_ws15", "as_ene_300", "as_dp_gv",
    # Diurnal & seasonal clock
    "hour_t0", "hour_fut", "sin_doy", "cos_doy",
]

EXTRA_2026_SIR_WRF_FEATURES = [
    "ws_wrf_fut", "gorg_nw_t0", "cec_nw_t0", "volt_ene_t0", "mont_ene_t0", "dp_gc_t0", "ddp_gc_1h",
]


def extract_horizon_dataset(day_packs, cp_for_q, cp_interp, h_min: int):
    """
    Build the tabular dataset for horizon `h_min` across all daytime `t0` (`08:00 <= t0` and `t_fut <= 20:00`).
    Also computes the exact analytical persistence prediction `p_persist` for direct apples-to-apples comparison!
    """
    step_q = h_min // 15
    dt_hr = h_min / 60.0
    rows = []
    meta = []

    for dp in day_packs:
        i = dp["day_idx"]
        ws, wg, wd = dp["ws"], dp["wg"], dp["wd"]
        rh, pr, rad = dp["rh"], dp["pr"], dp["rad"]
        gsp, wnw, ene = dp["gsp"], dp["wnw"], dp["ene"]
        is_nw, is_ne, is_land = dp["is_nw"], dp["is_ne"], dp["is_land"]
        n15 = dp["n15"]

        # Daytime slots: q0 = 8 (08:00) .. 56 - step_q (so q_fut <= 56 = 20:00)
        for q0 in range(8, 57 - step_q):
            qf = q0 + step_q
            ws_t0 = ws[q0]
            ws_fut = ws[qf]
            if not np.isfinite(ws_t0) or not np.isfinite(ws_fut):
                continue

            hr0 = Q_HRS[q0]
            hrf = Q_HRS[qf]
            cp = cp_for_q[q0]
            cid = cp["id"]
            st = cp_interp[cid]

            ws_strat_t0  = st["med"][i, q0]
            ws_strat_fut = st["med"][i, qf]
            if not np.isfinite(ws_strat_t0) or not np.isfinite(ws_strat_fut):
                continue

            P_vec = st["P"][i]
            p_nw_t0, p_ne_t0 = st["nw"][i, q0], st["ne"][i, q0]
            p_nw_fut, p_ne_fut = st["nw"][i, qf], st["ne"][i, qf]
            t_rot_strat = float(st["tr"][i])

            # Causal live rotation detection strictly <= q0 (matches simulator logic!)
            obs_rot_h = None
            if q0 >= 15 and np.isfinite(wd[q0]) and (275.0 <= wd[q0] <= 345.0):
                qs = q0
                while qs > 14 and np.isfinite(wd[qs - 1]) and (270.0 <= wd[qs - 1] <= 350.0):
                    qs -= 1
                if q0 - qs >= 1:
                    obs_rot_h = float(Q_HRS[qs])

            has_turned = 1.0 if obs_rot_h is not None else 0.0
            hrs_since_t0  = (hr0 - obs_rot_h) if obs_rot_h is not None else np.nan
            hrs_since_fut = (hrf - obs_rot_h) if obs_rot_h is not None else np.nan

            p_rot = float(P_vec[3])
            if obs_rot_h is not None:
                t_rot_eff = obs_rot_h
            elif p_rot >= 0.20 and hr0 >= t_rot_strat - 0.15 and hr0 <= 16.5:
                t_rot_eff = min(16.75, hr0 + 0.35)
            else:
                t_rot_eff = t_rot_strat

            dt_rot_t0  = hr0 - t_rot_eff
            dt_rot_fut = hrf - t_rot_eff
            is_post_rot_fut = 1.0 if (p_rot >= 0.20 and hrf >= t_rot_eff) else 0.0
            cross_rot = 1.0 if (p_rot >= 0.20 and obs_rot_h is None and hr0 < t_rot_eff + 0.15 and hrf >= t_rot_eff - 0.15) else 0.0

            # Compatibility of airmass between t0 and t_fut
            if is_nw[q0] == 1.0:
                w_same = float(p_nw_fut)
            elif is_ne[q0] == 1.0:
                w_same = float(p_ne_fut)
            else:
                w_same = float(max(0.0, 1.0 - p_nw_fut - p_ne_fut))

            ws_30m = float(np.nanmean(ws[max(0, q0 - 1) : q0 + 1]))
            ws_1h  = float(np.nanmean(ws[max(0, q0 - 3) : q0 + 1]))
            gsp_1h = float(np.nanmean(gsp[max(0, q0 - 3) : q0 + 1]))
            res_1h = float(np.nanmean(ws[max(8, q0 - 3) : q0 + 1] - st["med"][i, max(8, q0 - 3) : q0 + 1]))

            ws_max_td = float(np.nanmax(ws[8 : q0 + 1]))
            am_end = min(q0, 20)
            am_ene_obs = float(np.nanmean(ene[8 : am_end + 1])) if np.isfinite(ene[8 : am_end + 1]).any() else np.nan
            am_l_end = min(q0, 24)
            am_l_sl = is_land[8 : am_l_end + 1]
            am_land_frac = float(np.nanmean(am_l_sl)) if np.isfinite(am_l_sl).any() else np.nan

            rad_ar_t0 = n15["rad_AR25"][q0]
            rad_def = (rad[q0] - rad_ar_t0) / (rad_ar_t0 + 50.0) if (np.isfinite(rad[q0]) and np.isfinite(rad_ar_t0)) else np.nan

            # Strictly causal NWP / ASSIM / EPS gating by cp
            ws_mol_fut = dp["mol57"][qf] if cp["has_mol"] else np.nan
            eps_nw15   = dp["eps_nw15"]  if cp["has_eps"] else np.nan
            eps_ws15   = dp["eps_ws15"]  if cp["has_eps"] else np.nan
            if cp["has_as10"] and np.isfinite(dp["as10_300"]):
                as_ene_300 = dp["as10_300"]
            elif cp["has_as07"]:
                as_ene_300 = dp["as07_300"]
            else:
                as_ene_300 = np.nan
            as_dp_gv = dp["as07_dp"] if cp["has_as07"] else np.nan

            ws_wrf_fut = dp["wrf00_57"][qf] if (cp["has_00z"] and np.isfinite(dp["wrf00_57"][qf])) else dp["wrf12_57"][qf]

            rows.append([
                # Core 2025+2026 features
                ws_t0, ws_30m, ws_1h, wg[q0], gsp[q0], gsp_1h,
                wnw[q0], ene[q0], is_nw[q0], is_ne[q0],
                ws_t0 - ws[q0 - 1], ws_t0 - ws[q0 - 2], ws_t0 - ws[q0 - 4], ws_t0 - ws[q0 - 8],
                wnw[q0] - wnw[q0 - 2], wnw[q0] - wnw[q0 - 4], ene[q0] - ene[q0 - 4],
                pr[q0], pr[q0] - pr[q0 - 4], pr[q0] - pr[q0 - 8],
                rh[q0], rh[q0] - rh[q0 - 4], rh[q0] - rh[q0 - 8],
                rad[q0], rad_def, ws_max_td, am_ene_obs, am_land_frac,
                has_turned, hrs_since_t0, hrs_since_fut,
                t_rot_eff, dt_rot_t0, dt_rot_fut, is_post_rot_fut, cross_rot,
                float(P_vec[0]), float(P_vec[1]), float(P_vec[2]), p_rot, float(P_vec[4]), float(P_vec[2] + P_vec[3]),
                ws_strat_t0, ws_strat_fut, ws_strat_fut - ws_strat_t0, float(np.nanmax(st["med"][i, 20:53])),
                ws_t0 - ws_strat_t0, ws_30m - ws_strat_t0, res_1h,
                p_nw_t0, p_ne_t0, p_nw_fut, p_ne_fut, w_same,
                n15["ws_corr"][q0], n15["ws_corr"][qf], n15["ws_corr"][qf] - n15["ws_corr"][q0], ws_t0 - n15["ws_corr"][q0],
                n15["ws_AR25"][q0], n15["ws_AR25"][qf], n15["ws_AR25"][qf] - n15["ws_AR25"][q0],
                n15["ws_ICON"][qf], n15["T_AR25"][qf], n15["cld_AR25"][qf],
                ws_mol_fut, eps_nw15, eps_ws15, as_ene_300, as_dp_gv,
                hr0, hrf, dp["sin_doy"], dp["cos_doy"],
                # Extra 2026 SIR/WRF features
                ws_wrf_fut,
                dp["gorg_nw"][q0], dp["cec_nw"][q0], dp["volt_ene"][q0], dp["mont_ene"][q0],
                dp["dp_gc"][q0], dp["dp_gc"][q0] - dp["dp_gc"][q0 - 4],
            ])
            meta.append((
                dp["day_idx"], dp["date"], dp["year"], dp["fold"], dp["regime"],
                q0, qf, hr0, hrf, ws_t0, ws_fut, ws_strat_t0, ws_strat_fut,
                ws_30m - ws_strat_t0, w_same, cross_rot, st["hw50"][i, qf], st["hw80"][i, qf]
            ))

    X = np.asarray(rows, dtype=float)
    meta_df = pd.DataFrame(meta, columns=[
        "day_idx", "date", "year", "fold", "regime",
        "q0", "qf", "hr0", "hrf", "ws_t0", "ws_fut", "ws_strat_t0", "ws_strat_fut",
        "e0_30m", "w_same", "cross_rot", "hw50_base", "hw80_base"
    ])
    return X, meta_df


def fit_simplex_l1_weights(P_cols: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Find convex weights `w >= 0, sum(w) = 1` over `K` candidate prediction columns in `P_cols`
    that minimize Mean Absolute Error `mean(|P_cols @ w - y|)` strictly on inner-OOF predictions.
    """
    K = P_cols.shape[1]
    best_w = np.ones(K) / K
    best_mae = float(np.mean(np.abs(P_cols @ best_w - y)))

    # Coarse grid search over simplex (step 0.05) + Nelder-Mead polish
    if K == 3:
        for i in range(21):
            w0 = i * 0.05
            for j in range(21 - i):
                w1 = j * 0.05
                w2 = 1.0 - w0 - w1
                w = np.array([w0, w1, w2])
                mae = float(np.mean(np.abs(P_cols @ w - y)))
                if mae < best_mae:
                    best_mae = mae
                    best_w = w
    else:
        def obj(z):
            e = np.exp(z - np.max(z))
            w = e / np.sum(e)
            return float(np.mean(np.abs(P_cols @ w - y)))
        res = minimize(obj, np.zeros(K), method="Nelder-Mead")
        e = np.exp(res.x - np.max(res.x))
        best_w = e / np.sum(e)
    return best_w


class HybridShortTermHorizonModel:
    """
    Single-horizon (`h_min`) non-linear nowcaster grafted onto the Strategic Multi-Model Brain:
      - Short (`+15m, +30m, +60m`): `[Delta-Obs HGBR, Strategic-Residual HGBR, Strategic Base]`
      - Medium (`+90m, +120m, +180m, +240m`): `[Strategic-Residual HGBR, Direct-Level HGBR, Strategic Base]`
    Learns separate convex simplex weights for `same-airmass` vs `cross-front / pre-rotation` states
    plus split-conformal band shrink factors `(c50, c80)` strictly via inner 3-fold day-grouped OOF.
    """
    def __init__(self, h_min: int, feat_idx: list[int]):
        self.h_min = h_min
        self.is_short = h_min in SHORT_HORIZONS
        self.feat_idx = feat_idx
        self.m1 = None
        self.m2 = None
        self.w_same_simplex = np.array([0.4, 0.4, 0.2])
        self.w_cross_simplex = np.array([0.2, 0.5, 0.3])
        self.c50 = 1.0
        self.c80 = 1.0

    def _make_pair(self):
        params = u6.HGBR_PARAMS_SHORT if self.is_short else u6.HGBR_PARAMS_MED
        return HistGradientBoostingRegressor(**params), HistGradientBoostingRegressor(**params)

    def _fit_pair_and_predict(self, X_tr, ws_t0_tr, strat_tr, y_tr, X_va, ws_t0_va, strat_va):
        m1, m2 = self._make_pair()
        if self.is_short:
            # Branch 1: Delta from ws_t0; Branch 2: Residual from ws_strat_fut
            m1.fit(X_tr, y_tr - ws_t0_tr)
            m2.fit(X_tr, y_tr - strat_tr)
            p1 = np.clip(ws_t0_va + m1.predict(X_va), 0.0, None)
            p2_ = np.clip(strat_va + m2.predict(X_va), 0.0, None)
        else:
            # Branch 1: Residual from ws_strat_fut; Branch 2: Direct Level
            m1.fit(X_tr, y_tr - strat_tr)
            m2.fit(X_tr, y_tr)
            p1 = np.clip(strat_va + m1.predict(X_va), 0.0, None)
            p2_ = np.clip(m2.predict(X_va), 0.0, None)
        return m1, m2, p1, p2_

    def fit(self, X_all: np.ndarray, meta_df: pd.DataFrame):
        X = X_all[:, self.feat_idx]
        y = meta_df["ws_fut"].values
        ws_t0 = meta_df["ws_t0"].values
        strat_f = meta_df["ws_strat_fut"].values
        groups = meta_df["date"].values
        w_same_arr = meta_df["w_same"].values
        cross_arr = meta_df["cross_rot"].values

        # 1. Inner 3-fold day-grouped OOF for leak-free simplex weights & conformal band calibration
        gkf = GroupKFold(n_splits=3)
        p1_oof = np.zeros(len(y))
        p2_oof = np.zeros(len(y))
        for itr, iva in gkf.split(X, y, groups):
            _, _, p1_v, p2_v = self._fit_pair_and_predict(
                X[itr], ws_t0[itr], strat_f[itr], y[itr],
                X[iva], ws_t0[iva], strat_f[iva]
            )
            p1_oof[iva] = p1_v
            p2_oof[iva] = p2_v

        P_cand = np.column_stack([p1_oof, p2_oof, strat_f])
        same_mask = (w_same_arr >= 0.50) & (cross_arr == 0.0)
        cross_mask = ~same_mask
        if same_mask.sum() >= 100:
            self.w_same_simplex = fit_simplex_l1_weights(P_cand[same_mask], y[same_mask])
        else:
            self.w_same_simplex = fit_simplex_l1_weights(P_cand, y)
        if cross_mask.sum() >= 100:
            self.w_cross_simplex = fit_simplex_l1_weights(P_cand[cross_mask], y[cross_mask])
        else:
            self.w_cross_simplex = self.w_same_simplex.copy()

        # Blend inner-OOF predictions smoothly using `g_same`
        g_same = np.where(cross_arr == 1.0, 0.0, np.clip(w_same_arr, 0.0, 1.0))[:, None]
        w_eff = g_same * self.w_same_simplex[None, :] + (1.0 - g_same) * self.w_cross_simplex[None, :]
        pred_oof = np.sum(P_cand * w_eff, axis=1)

        # Split-conformal calibration of 50% (p25-p75) & 80% (p10-p90) half-widths relative to hw50_base / hw80_base
        res_abs = np.abs(y - pred_oof)
        hw50_b = np.maximum(meta_df["hw50_base"].values, 0.5)
        hw80_b = np.maximum(meta_df["hw80_base"].values, 0.8)
        self.c50 = float(np.clip(np.nanquantile(res_abs / hw50_b, 0.50), 0.25, 1.15))
        self.c80 = float(np.clip(np.nanquantile(res_abs / hw80_b, 0.80), 0.25, 1.15))

        # 2. Fit final pair on full training fold
        self.m1, self.m2 = self._make_pair()
        if self.is_short:
            self.m1.fit(X, y - ws_t0)
            self.m2.fit(X, y - strat_f)
        else:
            self.m1.fit(X, y - strat_f)
            self.m2.fit(X, y)
        return self

    def predict(self, X_all: np.ndarray, meta_df: pd.DataFrame):
        X = X_all[:, self.feat_idx]
        ws_t0 = meta_df["ws_t0"].values
        strat_f = meta_df["ws_strat_fut"].values
        w_same_arr = meta_df["w_same"].values
        cross_arr = meta_df["cross_rot"].values

        if self.is_short:
            p1 = np.clip(ws_t0 + self.m1.predict(X), 0.0, None)
            p2_ = np.clip(strat_f + self.m2.predict(X), 0.0, None)
        else:
            p1 = np.clip(strat_f + self.m1.predict(X), 0.0, None)
            p2_ = np.clip(self.m2.predict(X), 0.0, None)

        P_cand = np.column_stack([p1, p2_, strat_f])
        g_same = np.where(cross_arr == 1.0, 0.0, np.clip(w_same_arr, 0.0, 1.0))[:, None]
        w_eff = g_same * self.w_same_simplex[None, :] + (1.0 - g_same) * self.w_cross_simplex[None, :]
        med = np.sum(P_cand * w_eff, axis=1)
        hw50 = np.maximum(meta_df["hw50_base"].values * self.c50, 0.35)
        hw80 = np.maximum(meta_df["hw80_base"].values * self.c80, hw50 + 0.25)
        return med, hw50, hw80


def interp_alpha(table: dict, dt_hr: float) -> float:
    if dt_hr <= 0:
        return 1.0
    if dt_hr <= 1.0:
        return 1.0 + (table[1] - 1.0) * dt_hr
    if dt_hr >= 6.0:
        return table[6]
    lo = int(np.floor(dt_hr))
    hi = min(6, lo + 1)
    return table[lo] + (table[hi] - table[lo]) * (dt_hr - lo)


def run_benchmark():
    t0_wall = time.time()
    df, folds, curves, ic12_curves, wrf12_curves, series_15m, sir_15m, oof_by_cp = u6.build_or_load_strategic_oof()

    print("[1/4] Calibrating baseline analytical regime-aware persistence parameters...", flush=True)
    alphas_same, alphas_cross, shrinks = sim.calibrate_regime_aware_nowcast(df, curves, series_15m, oof_by_cp)

    print("\n[2/4] Computing leak-free 15-min NWP & OOF MM_HGBR Corrector (2025 OOF + 2026 Blind)...", flush=True)
    nwp15_map = compute_leakfree_corrector_15m(set(df["date"]))
    day_packs, cp_for_q, cp_interp = build_15m_panel(
        df, folds, curves, wrf12_curves, series_15m, sir_15m, oof_by_cp, nwp15_map
    )
    print(f"  Built 15-min master panel for {len(day_packs)} days ({time.time()-t0_wall:.1f}s)", flush=True)

    all_feat_names = CORE_FEATURES + EXTRA_2026_SIR_WRF_FEATURES
    core_idx = list(range(len(CORE_FEATURES)))
    full_idx = list(range(len(all_feat_names)))

    print("\n[3/4] Training & Evaluating Stage-3 Hybrid HGBR across 7 horizons (+15m .. +240m)...", flush=True)
    results_by_h = {}

    for h_min in HORIZONS_MIN:
        th = time.time()
        X, meta = extract_horizon_dataset(day_packs, cp_for_q, cp_interp, h_min)
        dt_hr = h_min / 60.0

        # Baseline 0: Strategic static base curve at cp(t0)
        p_static = meta["ws_strat_fut"].values

        # Baseline 1: Current simulator (Strategic + Regime-Aware Analytical Persistence)
        a_s = interp_alpha(alphas_same, dt_hr)
        a_c = interp_alpha(alphas_cross, dt_hr)
        a_eff = meta["w_same"].values * a_s + (1.0 - meta["w_same"].values) * a_c
        p_persist = np.clip(p_static + a_eff * meta["e0_30m"].values, 0.0, None)

        # Model A: 5-Fold Day-Grouped OOF (Core 2025+2026 features)
        p_v6_oof = np.zeros(len(meta))
        hw50_oof = np.zeros(len(meta))
        hw80_oof = np.zeros(len(meta))

        # Model B: 5-Fold Day-Grouped OOF (Core + Live 2026 SIR/WRF features)
        p_v6_sir = np.zeros(len(meta))

        for f in range(5):
            tr_m = (meta["fold"].values != f)
            te_m = (meta["fold"].values == f)
            mdl_core = HybridShortTermHorizonModel(h_min, core_idx).fit(X[tr_m], meta.loc[tr_m].reset_index(drop=True))
            p_c, h50_c, h80_c = mdl_core.predict(X[te_m], meta.loc[te_m].reset_index(drop=True))
            p_v6_oof[te_m] = p_c
            hw50_oof[te_m] = h50_c
            hw80_oof[te_m] = h80_c

            mdl_sir = HybridShortTermHorizonModel(h_min, full_idx).fit(X[tr_m], meta.loc[tr_m].reset_index(drop=True))
            p_s, _, _ = mdl_sir.predict(X[te_m], meta.loc[te_m].reset_index(drop=True))
            p_v6_sir[te_m] = p_s

        # Model C: Strict Temporal Blind Split (Train ONLY on 2025 -> Test Blind on 2026!)
        tr25 = (meta["year"].values == 2025)
        te26 = (meta["year"].values == 2026)
        mdl_blind25 = HybridShortTermHorizonModel(h_min, core_idx).fit(X[tr25], meta.loc[tr25].reset_index(drop=True))
        p_v6_blind25 = np.full(len(meta), np.nan)
        p_b25, _, _ = mdl_blind25.predict(X[te26], meta.loc[te26].reset_index(drop=True))
        p_v6_blind25[te26] = p_b25

        meta_out = meta.copy()
        meta_out["p_static"]  = p_static
        meta_out["p_persist"] = p_persist
        meta_out["p_v6_blind25"] = p_v6_blind25
        meta_out["p_v6_oof"]  = p_v6_oof
        meta_out["p_v6_sir"]  = p_v6_sir
        meta_out["hw50_oof"]  = hw50_oof
        meta_out["hw80_oof"]  = hw80_oof
        results_by_h[h_min] = meta_out

        # Print immediate 2026 comparison line!
        m26 = meta_out[meta_out["year"] == 2026]
        y26 = m26["ws_fut"].values
        mae_st  = float(np.mean(np.abs(m26["p_static"]  - y26)))
        mae_per = float(np.mean(np.abs(m26["p_persist"] - y26)))
        mae_b25 = float(np.mean(np.abs(m26["p_v6_blind25"] - y26)))
        mae_oof = float(np.mean(np.abs(m26["p_v6_oof"]  - y26)))
        mae_sir = float(np.mean(np.abs(m26["p_v6_sir"]  - y26)))

        cov50 = float(np.mean(np.abs(y26 - m26["p_v6_oof"].values) <= m26["hw50_oof"].values) * 100)
        cov80 = float(np.mean(np.abs(y26 - m26["p_v6_oof"].values) <= m26["hw80_oof"].values) * 100)
        print(
            f"  +{h_min:3d}m | 2026 MAE -> Static:{mae_st:.2f} | Persist:{mae_per:.2f} | "
            f"v6_Blind25:{mae_b25:.2f} | v6_OOF:{mae_oof:.2f} | v6+SIR:{mae_sir:.2f} kn | "
            f"Cov50/80={cov50:.0f}%/{cov80:.0f}% ({time.time()-th:.1f}s)",
            flush=True,
        )

    # ==========================================================================
    # [4/4] DETAILED BREAKDOWN TABLES vs GITHUB NOWCASTER v5 & GEMINI.md BASELINES
    # ==========================================================================
    # Reference GitHub Nowcaster v5 blind 2026 numbers from report_nowcaster_v5_regime_profile.md
    gh_v5_ref = {
        60:  {"All26": 1.68, "Forti": 2.04, "Jun16": 1.66, "8Samp": 1.57},
        120: {"All26": 1.91, "Forti": 2.41, "Jun16": 2.05, "8Samp": 1.84},
        180: {"All26": 1.99, "Forti": 2.63, "Jun16": 2.19, "8Samp": 2.08},
        240: {"All26": 2.01, "Forti": 2.66, "Jun16": 2.21, "8Samp": 2.14},
    }

    summary_rows = []
    for h_min in HORIZONS_MIN:
        m26 = results_by_h[h_min]
        m26 = m26[m26["year"] == 2026].copy()
        y = m26["ws_fut"].values
        strong = y >= 15.0
        is_rot = (m26["regime"].values == "maestrale_rotazione")
        is_cross = is_rot & (m26["cross_rot"].values == 1.0)
        is_june = m26["date"].isin(u6.JUNE_DATES).values
        is_samp = m26["date"].isin(u6.SAMPLE_DAYS).values

        def day_avg_mae(sub_dates, col):
            vals = []
            for d_str in sub_dates:
                sd = m26[m26["date"] == d_str]
                if len(sd):
                    vals.append(float(np.mean(np.abs(sd[col].values - sd["ws_fut"].values))))
            return round(float(np.mean(vals)), 2) if vals else np.nan

        for name, col in [
            ("Strat_Static", "p_static"),
            ("Strat_Persist (attuale)", "p_persist"),
            ("Unified_v6 (Blind 2025)", "p_v6_blind25"),
            ("Unified_v6 (Core OOF)", "p_v6_oof"),
            ("Unified_v6 (+SIR/WRF OOF)", "p_v6_sir"),
        ]:
            ae = np.abs(m26[col].values - y)
            summary_rows.append({
                "Lead": f"+{h_min}m",
                "Modello": name,
                "All26": round(float(np.mean(ae)), 2),
                "Forti>=15": round(float(np.mean(ae[strong])), 2),
                "Rot18_All": round(float(np.mean(ae[is_rot])), 2),
                "Rot_Cross": round(float(np.mean(ae[is_cross])), 2) if is_cross.any() else np.nan,
                "Jun16_Avg": day_avg_mae(u6.JUNE_DATES, col),
                "8Samp_Avg": day_avg_mae(u6.SAMPLE_DAYS, col),
            })
        if h_min in gh_v5_ref:
            r5 = gh_v5_ref[h_min]
            summary_rows.append({
                "Lead": f"+{h_min}m",
                "Modello": "GitHub_Nowcaster_v5 (ref)",
                "All26": r5["All26"],
                "Forti>=15": r5["Forti"],
                "Rot18_All": np.nan,
                "Rot_Cross": np.nan,
                "Jun16_Avg": r5["Jun16"],
                "8Samp_Avg": r5["8Samp"],
            })

    sum_df = pd.DataFrame(summary_rows)
    print("\n================ CONFRONTO COMPLETO 2026 (MAE in nodi kn) ================", flush=True)
    print(sum_df.to_string(index=False), flush=True)

    out_csv = os.path.join(OUT_DIR, "unified_v6_benchmark_2026.csv")
    sum_df.to_csv(out_csv, index=False)
    print(f"\n[OK] Saved benchmark table to {out_csv}", flush=True)
    return results_by_h, sum_df


if __name__ == "__main__":
    run_benchmark()

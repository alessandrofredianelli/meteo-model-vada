"""
Standalone Live Inference Engine for `Unified v6.1` (Cloud Run Production)
==========================================================================
Loads `models/unified_v61_artifacts.joblib` (zero dependency on `research/`!)
and executes all 3 stages causally for any day & current Italian solar time (`Etc/GMT-1`):
  - Stage 1: 5-Regime Softmax + Bifurcation Specialist (gracefully handles missing EPS/WRF/ASSIM)
  - Stage 2: Calibrated Strategic Curve (`08..20h`), 3-class Direction (`NW/NE/Other`), Timing Suite
  - Stage 3: 7-Horizon Hybrid HGBR (`+15m .. +240m`) + 4-anchor simplex + Split-Conformal Bands
"""
import os
import math
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "unified_v61_artifacts.joblib")
_ART = None


def load_artifacts() -> dict:
    global _ART
    if _ART is None:
        _ART = joblib.load(MODEL_PATH)
    return _ART


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))


def _transform(x: np.ndarray, m: dict) -> np.ndarray:
    x_imp = np.where(np.isnan(x), m["med"], x)
    return np.clip((x_imp - m["mu"]) / m["sd"], -5.0, 5.0)


def _pred_softmax(m: dict, x: np.ndarray) -> np.ndarray:
    z = _transform(x, m)
    return _softmax(z @ m["W"] + m["b"])


def _pred_binary(m: dict, x: np.ndarray) -> float:
    z = _transform(x, m)
    return _sigmoid(float(z @ m["w"] + m["b"]))


def _pred_ridge(m: dict, x: np.ndarray) -> float:
    z = _transform(x, m)
    return float(np.clip(m["intercept"] + float(z @ m["coef"]), 0.0, 40.0))


def _interp_13_to_57(arr13: np.ndarray, hours_curve: list[int], q_hrs: np.ndarray) -> np.ndarray:
    arr13 = np.asarray(arr13, dtype=float)
    valid = np.isfinite(arr13)
    out = np.full(len(q_hrs), np.nan)
    if valid.sum() < 2:
        return out
    xh = np.asarray(hours_curve, dtype=float)[valid]
    yv = arr13[valid]
    mask = (q_hrs >= xh[0] - 1e-6) & (q_hrs <= xh[-1] + 1e-6)
    out[mask] = np.interp(q_hrs[mask], xh, yv)
    return out


def _interp_alpha(table: dict, dt_hr: float) -> float:
    if dt_hr <= 0:
        return 1.0
    if dt_hr <= 1.0:
        return 1.0 + (float(table[1]) - 1.0) * dt_hr
    if dt_hr >= 6.0:
        return float(table[6])
    lo = int(math.floor(dt_hr))
    hi = min(6, lo + 1)
    return float(table[lo]) + (float(table[hi]) - float(table[lo])) * (dt_hr - lo)


def _interp_shrink(table: dict, dt_hr: float) -> float:
    if dt_hr <= 0:
        return 0.35
    if dt_hr >= 6.0:
        return float(table[6])
    lo = int(math.floor(dt_hr))
    hi = min(6, lo + 1)
    s0 = 0.35 if lo == 0 else float(table[lo])
    s1 = float(table[hi])
    return s0 + (s1 - s0) * (dt_hr - lo)


def _compute_openmeteo_and_corrector(date_str: str, om_hourly: dict, art: dict) -> tuple[dict, dict, dict, dict]:
    """
    Build Open-Meteo scalar features, hourly curves (`08..20h`), hourly wind directions,
    and 15-min interpolated `MM_HGBR` corrector + NWP arrays (`06:00..20:00`, 57 slots).
    """
    hours_curve = art["hours_curve"]
    q_mins = art["q_mins"]
    q_hrs = np.array([m / 60.0 for m in q_mins], dtype=float)

    scalars = {}
    curves_13 = {"AR25": np.full(13, np.nan), "ICON": np.full(13, np.nan)}
    dir_13 = {"AR25": np.full(13, np.nan), "ICON": np.full(13, np.nan)}
    nwp15 = {c: np.full(57, np.nan) for c in ["ws_corr", "ws_AR25", "ws_ICON", "T_AR25", "rad_AR25", "cld_AR25"]}

    if not om_hourly or "time" not in om_hourly:
        return scalars, curves_13, dir_13, nwp15

    df = pd.DataFrame(om_hourly)
    df["dt"] = pd.to_datetime(df["time"])
    df = df.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    df["hour"] = df["dt"].dt.hour
    doy = int(pd.Timestamp(date_str).dayofyear)
    df["sin_doy"] = float(np.sin(2 * np.pi * doy / 365.25))
    df["cos_doy"] = float(np.cos(2 * np.pi * doy / 365.25))

    for tag, suf in [("AR25", "meteofrance_arome_france"), ("ICON", "italia_meteo_arpae_icon_2i")]:
        c_ws = f"wind_speed_10m_{suf}"
        c_wd = f"wind_direction_10m_{suf}"
        if c_ws not in df.columns:
            continue
        ws = pd.to_numeric(df[c_ws], errors="coerce")
        wd = pd.to_numeric(df[c_wd], errors="coerce") if c_wd in df.columns else pd.Series(np.nan, index=df.index)
        rr = np.deg2rad(wd)
        df[f"ws_{tag}"] = ws
        df[f"wd_{tag}"] = wd
        df[f"u_{tag}"]  = -ws * np.sin(rr)
        df[f"v_{tag}"]  = -ws * np.cos(rr)
        df[f"gust_{tag}"] = pd.to_numeric(df.get(f"wind_gusts_10m_{suf}", ws * 1.25), errors="coerce")
        df[f"T_{tag}"]  = pd.to_numeric(df.get(f"temperature_2m_{suf}", np.nan), errors="coerce")
        df[f"P_{tag}"]  = pd.to_numeric(df.get(f"pressure_msl_{suf}", np.nan), errors="coerce")
        df[f"rad_{tag}"] = pd.to_numeric(df.get(f"shortwave_radiation_{suf}", np.nan), errors="coerce")
        df[f"cld_{tag}"] = pd.to_numeric(df.get(f"cloud_cover_{suf}", np.nan), errors="coerce")
        df[f"gust_ratio_{tag}"] = df[f"gust_{tag}"] / (df[f"ws_{tag}"] + 1.0)
        df[f"ws_m1_{tag}"] = df[f"ws_{tag}"].shift(1).fillna(df[f"ws_{tag}"])
        df[f"ws_p1_{tag}"] = df[f"ws_{tag}"].shift(-1).fillna(df[f"ws_{tag}"])
        df[f"dws_m1_{tag}"] = df[f"ws_{tag}"] - df[f"ws_m1_{tag}"]
        df[f"dws_p1_{tag}"] = df[f"ws_p1_{tag}"] - df[f"ws_{tag}"]
        df[f"dP_3h_{tag}"]  = df[f"P_{tag}"].diff(3).fillna(0.0)

        # Daily scalar features matching profiler_v1/v2 training definitions!
        pref = "ar25" if tag == "AR25" else "icon"
        pm = df[df["hour"].between(12, 18)]
        am = df[df["hour"].between(6, 10)]
        nw_comp = ws * np.cos(np.deg2rad(wd - 300.0))
        ene_comp = ws * np.cos(np.deg2rad(wd - 60.0))
        scalars[f"{pref}_ws_pk"]  = float(pm[f"ws_{tag}"].max()) if len(pm) else np.nan
        scalars[f"{pref}_nw_pm"]  = float(nw_comp.loc[pm.index].mean()) if len(pm) else np.nan
        scalars[f"{pref}_ws_am"]  = float(am[f"ws_{tag}"].mean()) if len(am) else np.nan
        scalars[f"{pref}_rad_am"] = float(am[f"rad_{tag}"].mean()) if len(am) else np.nan
        t14 = df.loc[df["hour"] == 14, f"T_{tag}"].mean()
        t07 = df.loc[df["hour"] == 7, f"T_{tag}"].mean()
        scalars[f"{pref}_dt_diurn"] = float(t14 - t07) if (np.isfinite(t14) and np.isfinite(t07)) else np.nan
        if tag == "AR25":
            scalars["ar25_gust_pk"]    = float(pm["gust_AR25"].max()) if len(pm) else np.nan
            scalars["ar25_gspread_pk"] = float((pm["gust_AR25"] - pm["ws_AR25"]).max()) if len(pm) else np.nan
            scalars["ar25_ene_am"]     = float(ene_comp.loc[am.index].mean()) if len(am) else np.nan
            scalars["ar25_cld_am"]     = float(am["cld_AR25"].mean()) if len(am) else np.nan
            p15 = df.loc[df["hour"] == 15, "P_AR25"].mean()
            p07 = df.loc[df["hour"] == 7, "P_AR25"].mean()
            scalars["ar25_dmslp_07_15"] = float(p15 - p07) if (np.isfinite(p15) and np.isfinite(p07)) else np.nan

        # 08..20h arrays & timing features
        g_idx = df.set_index("hour")
        ws_13 = np.array([float(g_idx.loc[h, f"ws_{tag}"]) if h in g_idx.index else np.nan for h in hours_curve])
        wd_13 = np.array([float(g_idx.loc[h, f"wd_{tag}"]) if h in g_idx.index else np.nan for h in hours_curve])
        curves_13[tag] = ws_13
        dir_13[tag] = wd_13

        hrs = np.array(hours_curve, dtype=float)
        tp = "ar" if tag == "AR25" else "ic"
        is_nw = (wd_13 >= 265) & (wd_13 <= 350)
        nw_hrs = hrs[is_nw & (hrs >= 9)]
        scalars[f"{tp}_first_nw_h"] = float(nw_hrs[0]) if len(nw_hrs) else np.nan
        scalars[f"{tp}_last_nw_h"]  = float(nw_hrs[-1]) if len(nw_hrs) else np.nan
        pm_m = (hrs >= 10) & (hrs <= 19) & np.isfinite(ws_13)
        if pm_m.any():
            pm_h, pm_w = hrs[pm_m], ws_13[pm_m]
            pkv = float(np.max(pm_w))
            scalars[f"{tp}_pk_h"] = float(pm_h[int(np.argmax(pm_w))])
            hi = pm_h[pm_w >= 0.72 * pkv]
            scalars[f"{tp}_onset72_h"] = float(hi[0]) if len(hi) else np.nan
            scalars[f"{tp}_end72_h"]   = float(hi[-1]) if len(hi) else np.nan

    # Run MM_HGBR corrector if both AR25 & ICON exist
    corr_art = art["corrector_mm_hgbr"]
    mm_feats = corr_art["features"]
    if all(c in df.columns for c in mm_feats):
        X_c = df[mm_feats].values.astype(float)
        q50 = np.clip(corr_art["q_models"][0.50].predict(X_c), 0.0, None)
        q75 = np.clip(corr_art["q_models"][0.75].predict(X_c), 0.0, None)
        dm, dx = float(np.nanmean(q50)), float(np.nanmax(q50))
        wp = np.clip((q50 - dm) / max(dx - dm, 1.0), 0.0, 1.0)
        alpha_pk = float(corr_art["peak_blend_weight"])
        df["ws_corr"] = (1.0 - alpha_pk * wp) * q50 + (alpha_pk * wp) * q75
    elif "ws_AR25" in df.columns:
        df["ws_corr"] = df["ws_AR25"]

    # Interpolate hourly NWP & corrector onto 57-slot 15m grid (06:00..20:00)
    cols_15 = ["ws_corr", "ws_AR25", "ws_ICON", "T_AR25", "rad_AR25", "cld_AR25"]
    avail_c = [c for c in cols_15 if c in df.columns]
    if avail_c:
        d15 = df.set_index("dt")[avail_c].resample("15min").interpolate("time", limit=4).reset_index()
        d15["mins"] = d15["dt"].dt.hour * 60 + d15["dt"].dt.minute
        d15 = d15.drop_duplicates("mins").set_index("mins")
        for c in avail_c:
            nwp15[c] = np.array([float(d15.loc[m, c]) if m in d15.index and np.isfinite(d15.loc[m, c]) else np.nan for m in q_mins])

    return scalars, curves_13, dir_13, nwp15


def run_live_inference(date_str: str, day_doc: dict, now_hr_sol: float) -> dict:
    """
    Execute full causal 3-stage `Unified v6.1` inference for `date_str` at Italian solar hour `now_hr_sol`.
    `now_hr_sol < 0` represents the evening before (e.g. `-2.0` = `22:00` D-1).
    Returns a clean JSON-ready forecast payload for the live dashboard and Firestore audit log.
    """
    art = load_artifacts()
    classes = art["classes"]
    hours_curve = art["hours_curve"]
    q_mins = art["q_mins"]
    q_hrs = np.array([m / 60.0 for m in q_mins], dtype=float)

    # 1. Determine active checkpoint <= now_hr_sol
    active_cid = "T_2200"
    for cid in art["checkpoints_order"]:
        cp_t = art["checkpoints"][cid]["meta"]["t"]
        if cp_t <= now_hr_sol + 1e-6:
            active_cid = cid
    cp_pack = art["checkpoints"][active_cid]
    cp_meta = cp_pack["meta"]

    # 2. Extract Open-Meteo + MM_HGBR corrector
    om_hourly = day_doc.get("openmeteo", {})
    mh = day_doc.get("meteohub", {})
    v15 = day_doc.get("v15", {})
    sir = day_doc.get("sir", {})

    scalars, curves_13, dir_13, nwp15 = _compute_openmeteo_and_corrector(date_str, om_hourly, art)
    doy = int(pd.Timestamp(date_str).dayofyear)
    scalars["cos_solstice"] = float(np.cos(2 * np.pi * (doy - 172) / 365.0))

    # Merge MeteoHub scalars into `scalars`
    for k, v in mh.items():
        if isinstance(v, (int, float)) and np.isfinite(v):
            scalars[k] = float(v)

    # 3. Extract strictly causal Vada & SIR observation features up to `obs_h`
    ws_arr = np.array([np.nan if v is None else float(v) for v in v15.get("ws", [None] * 57)], dtype=float)
    wg_arr = np.array([np.nan if v is None else float(v) for v in v15.get("wg", [None] * 57)], dtype=float)
    wd_arr = np.array([np.nan if v is None else float(v) for v in v15.get("wd", [None] * 57)], dtype=float)
    rh_arr = np.array([np.nan if v is None else float(v) for v in v15.get("rh", [None] * 57)], dtype=float)
    pr_arr = np.array([np.nan if v is None else float(v) for v in v15.get("p",  [None] * 57)], dtype=float)
    rad_j  = np.array([np.nan if v is None else float(v) for v in v15.get("rad", [None] * 57)], dtype=float)
    gsp_arr = wg_arr - ws_arr
    ene_arr = ws_arr * np.cos(np.deg2rad(wd_arr - 60.0))
    nw_arr  = ws_arr * np.cos(np.deg2rad(wd_arr - 300.0))
    sw_arr  = np.where((wd_arr >= 135) & (wd_arr <= 260), ws_arr, 0.0)

    # Determine latest valid observation slot q0 <= now_hr_sol
    q0 = -1
    if now_hr_sol >= 6.0:
        max_q = min(56, int(math.floor((now_hr_sol - 6.0) * 4.0 + 1e-6)))
        valid_qs = [q for q in range(0, max_q + 1) if np.isfinite(ws_arr[q])]
        if valid_qs:
            q0 = valid_qs[-1]

    obs_h = cp_meta.get("obs_h")
    if obs_h is not None and q0 >= 0:
        lim_h = min(obs_h, float(q_hrs[q0]))
        m_all = (q_hrs <= lim_h + 1e-6) & np.isfinite(ws_arr)
        m_1h  = (q_hrs > lim_h - 1.0 - 1e-6) & (q_hrs <= lim_h + 1e-6) & np.isfinite(ws_arr)
        m_2h  = (q_hrs > lim_h - 2.0 - 1e-6) & (q_hrs <= lim_h + 1e-6) & np.isfinite(ws_arr)
        if m_1h.any():
            scalars[f"{active_cid}_v_ws_1h"]   = float(np.nanmean(ws_arr[m_1h]))
            scalars[f"{active_cid}_v_ene_1h"]  = float(np.nanmean(ene_arr[m_1h]))
            scalars[f"{active_cid}_v_nw_1h"]   = float(np.nanmean(nw_arr[m_1h]))
            scalars[f"{active_cid}_v_ne_1h"]   = float(np.nanmean((wd_arr[m_1h] >= 20) & (wd_arr[m_1h] <= 110)))
            scalars[f"{active_cid}_v_nw_frac"] = float(np.nanmean((wd_arr[m_1h] >= 280) & (wd_arr[m_1h] <= 345)))
            rh_v = rh_arr[m_1h]
            if np.isfinite(rh_v).any():
                scalars[f"{active_cid}_v_rh_now"] = float(rh_v[np.isfinite(rh_v)][-1])
        if m_all.any():
            scalars[f"{active_cid}_v_sw_am"]   = float(np.nanmean(sw_arr[m_all]))
            m_am = m_all & (q_hrs <= min(lim_h, 10.0) + 1e-6)
            if m_am.any():
                scalars[f"{active_cid}_v_ene_am"] = float(np.nanmean(ene_arr[m_am]))
            scalars[f"{active_cid}_v_ene_max"] = float(np.nanmax(ene_arr[m_all]))
            scalars[f"{active_cid}_v_ws_max"]  = float(np.nanmax(ws_arr[m_all]))
            p0 = pr_arr[m_all & (q_hrs <= 6.5)]
            pn = pr_arr[m_1h] if m_1h.any() else np.array([])
            if np.isfinite(p0).any() and np.isfinite(pn).any():
                scalars[f"{active_cid}_v_dp"] = float(np.nanmean(pn) - np.nanmean(p0))
        if m_2h.any():
            scalars[f"{active_cid}_v_gsp_2h"] = float(np.nanmean(gsp_arr[m_2h]))
        if lim_h >= 8.5:
            ch = min([8.5, 9.0, 9.5, 10.0, 10.5, 11.25, 12.0], key=lambda x: abs(x - min(lim_h, 12.0)))
            cs_val = art["cs_by_hr"].get(ch, {}).get(doy, np.nan)
            r_sl = rad_j[(q_hrs >= 7.0) & (q_hrs <= ch + 1e-6)]
            if np.isfinite(cs_val) and cs_val > 100 and np.isfinite(r_sl).any():
                scalars[f"{active_cid}_v_rad_cs"] = float(np.nansum(r_sl) / cs_val)

        # Causal SIR station features up to lim_h
        if lim_h >= 8.5:
            for skey in ("gorg", "volt", "mont", "cec"):
                sd = sir.get(skey, {})
                sws = np.array([np.nan if v is None else float(v) for v in sd.get("ws", [None] * 57)], dtype=float)
                swd = np.array([np.nan if v is None else float(v) for v in sd.get("wd", [None] * 57)], dtype=float)
                ms = (q_hrs >= lim_h - 1.0 - 1e-6) & (q_hrs <= lim_h + 1e-6) & np.isfinite(sws)
                if ms.any():
                    scalars[f"{active_cid}_s_{skey}_ws"]  = float(np.nanmean(sws[ms]))
                    scalars[f"{active_cid}_s_{skey}_ene"] = float(np.nanmean(sws[ms] * np.cos(np.deg2rad(swd[ms] - 60.0))))
                    scalars[f"{active_cid}_s_{skey}_nw"]  = float(np.nanmean(sws[ms] * np.cos(np.deg2rad(swd[ms] - 300.0))))

    # 4. STAGE 1: 5-Regime Probabilities + Bifurcation Specialist
    x_comm = np.array([scalars.get(c, np.nan) for c in cp_pack["f_comm"]], dtype=float)
    p_pool = _pred_softmax(cp_pack["clf_pool"], x_comm)

    if cp_pack["clf_26"] is not None:
        x_26 = np.array([scalars.get(c, np.nan) for c in cp_pack["f_26"]], dtype=float)
        # Only blend clf_26 if at least 2 extra 2026 features (WRF/SIR/ASSIM) are actually populated!
        extra_n = len(cp_pack["f_26"]) - len(cp_pack["f_comm"])
        n_extra_ok = int(np.isfinite(x_26[-extra_n:]).sum()) if extra_n > 0 else 0
        if n_extra_ok >= 2:
            p_26 = _pred_softmax(cp_pack["clf_26"], x_26)
            p_base = 0.45 * p_pool + 0.55 * p_26
            p_base[4] = max(p_base[4], 0.85 * p_pool[4])
            p_base = p_base / np.sum(p_base)
        else:
            p_base = p_pool.copy()
    else:
        p_base = p_pool.copy()

    # Bifurcation specialist (No Rotazione vs Maestrale Rotazione)
    p_reg = p_base.copy()
    mass_34 = float(p_reg[3] + p_reg[4])
    if mass_34 >= cp_pack["bif_mass_gate"]:
        x_bif = np.array([scalars.get(c, np.nan) for c in cp_pack["f_bif"]], dtype=float)
        p_norot_cond = _pred_binary(cp_pack["clf_bif"], x_bif)
        # If EPS is missing on a live day, use conservative blend weight 0.45 instead of 0.70
        has_eps_live = np.isfinite(scalars.get("eps_nw_frac_15h", np.nan))
        bw = cp_pack["bif_blend_w"] if has_eps_live else min(0.45, cp_pack["bif_blend_w"])
        p_norot_old = p_reg[4] / max(mass_34, 1e-9)
        p_norot_new = (1.0 - bw) * p_norot_old + bw * p_norot_cond
        p_reg[4] = mass_34 * p_norot_new
        p_reg[3] = mass_34 * (1.0 - p_norot_new)

    # 5. STAGE 2: Strategic Curve, 3-class Direction, Timing Suite, Conformal Bands
    s2 = cp_pack["s2"]
    ar_c, ic_c = curves_13["AR25"], curves_13["ICON"]
    ar_pk = float(np.nanmax(ar_c[3:12])) if np.isfinite(ar_c[3:12]).any() else np.nan
    ic_pk = float(np.nanmax(ic_c[3:12])) if np.isfinite(ic_c[3:12]).any() else np.nan
    mol_pk = scalars.get("mol_ws_pk", np.nan)

    med_13 = np.zeros(13)
    for hi in range(13):
        proto_h = sum(p_reg[k] * s2["proto_med"][classes[k]][hi] for k in range(5))
        ar_safe = ar_c[hi] if np.isfinite(ar_c[hi]) else 12.0
        xh = np.array([
            ar_c[hi], ic_c[hi], ar_pk, ic_pk, mol_pk, proto_h,
            p_reg[0], p_reg[1], p_reg[2], p_reg[3], p_reg[4],
            p_reg[2] * ar_safe, p_reg[3] * ar_safe, p_reg[4] * ar_safe,
        ], dtype=float)
        med_13[hi] = _pred_ridge(s2["hour_models"][hi], xh)

    mu_mix = sum(p_reg[k] * s2["proto_med"][classes[k]] for k in range(5))
    within = sum(p_reg[k] * s2["reg_res_iqr"][classes[k]] for k in range(5))
    var_bet = sum(p_reg[k] * ((s2["proto_med"][classes[k]] - mu_mix) ** 2) for k in range(5))
    scale_13 = np.maximum(np.hypot(within, 0.50 * np.sqrt(var_bet)), 0.5)
    hw50_13 = scale_13 * s2["c50"]
    hw80_13 = scale_13 * s2["c80"]

    # Hourly 3-class direction (NW / NE / Other)
    nw_13 = np.zeros(13)
    ne_13 = np.zeros(13)
    v_nw_cur = scalars.get(f"{active_cid}_v_nw_frac", np.nan) if active_cid != "T_2200" else np.nan
    v_ne_cur = scalars.get(f"{active_cid}_v_ne_1h", np.nan)   if active_cid != "T_2200" else np.nan
    e_nw = scalars.get("eps_nw_frac_15h", np.nan) if cp_meta["has_eps"] else np.nan
    e_ne = scalars.get("eps_ne_frac_15h", np.nan) if cp_meta["has_eps"] else np.nan
    for hi in range(13):
        ar_wd, ic_wd = dir_13["AR25"][hi], dir_13["ICON"][hi]
        xd = np.array([
            float(270 <= ar_wd <= 350) if np.isfinite(ar_wd) else np.nan,
            float(15 <= ar_wd <= 120)  if np.isfinite(ar_wd) else np.nan,
            float(270 <= ic_wd <= 350) if np.isfinite(ic_wd) else np.nan,
            float(15 <= ic_wd <= 120)  if np.isfinite(ic_wd) else np.nan,
            float(np.cos(np.deg2rad(ar_wd - 305.0))) if np.isfinite(ar_wd) else np.nan,
            float(np.cos(np.deg2rad(ic_wd - 305.0))) if np.isfinite(ic_wd) else np.nan,
            float(np.cos(np.deg2rad(ar_wd - 60.0)))  if np.isfinite(ar_wd) else np.nan,
            float(np.cos(np.deg2rad(ic_wd - 60.0)))  if np.isfinite(ic_wd) else np.nan,
            scalars.get("ar_first_nw_h", np.nan), scalars.get("ic_first_nw_h", np.nan),
            p_reg[0], p_reg[1], p_reg[2], p_reg[3], p_reg[4],
            v_nw_cur, v_ne_cur, e_nw, e_ne,
        ], dtype=float)
        p3 = _pred_softmax(cp_pack["dir_models"][hi], xd)
        nw_13[hi] = p3[1]
        ne_13[hi] = p3[2]

    # Timing Suite
    tm = cp_pack["timing"]
    t_rot = float(np.clip(_pred_ridge(tm["m_rot"], np.array([scalars.get(c, np.nan) for c in tm["f_rot"]], dtype=float)), 9.5, 16.5))
    t_ws  = float(np.clip(_pred_ridge(tm["m_ws"],  np.array([scalars.get(c, np.nan) for c in tm["f_ws"]], dtype=float)),  9.5, 17.5))
    t_we  = float(np.clip(_pred_ridge(tm["m_we"],  np.array([scalars.get(c, np.nan) for c in tm["f_we"]], dtype=float)), 15.5, 20.5))

    # 6. STAGE 3: Unified v6.1 Hybrid HGBR (+15m .. +240m) when daytime obs q0 >= 10 (08:30+)!
    med_57  = _interp_13_to_57(med_13, hours_curve, q_hrs)
    hw50_57 = _interp_13_to_57(hw50_13, hours_curve, q_hrs)
    hw80_57 = _interp_13_to_57(hw80_13, hours_curve, q_hrs)
    nw_57   = _interp_13_to_57(nw_13, hours_curve, q_hrs)
    ne_57   = _interp_13_to_57(ne_13, hours_curve, q_hrs)

    mol_57 = _interp_13_to_57(np.array([np.nan if v is None else float(v) for v in mh.get("mol_curve", [None] * 13)]), hours_curve, q_hrs)
    wrf00_57 = _interp_13_to_57(np.array([np.nan if v is None else float(v) for v in mh.get("wrf00_curve", [None] * 13)]), hours_curve, q_hrs)
    wrf12_57 = _interp_13_to_57(np.array([np.nan if v is None else float(v) for v in mh.get("wrf12_curve", [None] * 13)]), hours_curve, q_hrs)

    v6_knots = None
    v6_meta = {
        "horizons": art["stage3_horizons"],
        "c50": {str(h): round(float(art["stage3"][h]["c50"]), 3) for h in art["stage3_horizons"]},
        "c80": {str(h): round(float(art["stage3"][h]["c80"]), 3) for h in art["stage3_horizons"]},
    }

    if q0 >= 10 and np.isfinite(ws_arr[q0]) and np.isfinite(med_57[q0]):
        hr0 = float(q_hrs[q0])
        ws_t0 = float(ws_arr[q0])
        is_nw_arr = np.where(np.isfinite(wd_arr), ((wd_arr >= 275.0) & (wd_arr <= 345.0)).astype(float), np.nan)
        is_ne_arr = np.where(np.isfinite(wd_arr), ((wd_arr >= 15.0) & (wd_arr <= 120.0)).astype(float), np.nan)
        is_land_arr = np.where(np.isfinite(wd_arr), ((wd_arr >= 350.0) | (wd_arr <= 130.0)).astype(float), np.nan)

        obs_rot_h = None
        if q0 >= 15 and np.isfinite(wd_arr[q0]) and (275.0 <= wd_arr[q0] <= 345.0):
            qs = q0
            while qs > 14 and np.isfinite(wd_arr[qs - 1]) and (270.0 <= wd_arr[qs - 1] <= 350.0):
                qs -= 1
            if q0 - qs >= 1:
                obs_rot_h = float(q_hrs[qs])
        has_turned = 1.0 if obs_rot_h is not None else 0.0
        t_rot_eff = obs_rot_h if obs_rot_h is not None else (min(16.75, hr0 + 0.35) if (p_reg[3] >= 0.20 and hr0 >= t_rot - 0.15 and hr0 <= 16.5) else t_rot)

        ws_30m = float(np.nanmean(ws_arr[max(0, q0 - 1) : q0 + 1]))
        ws_1h  = float(np.nanmean(ws_arr[max(0, q0 - 3) : q0 + 1]))
        gsp_1h = float(np.nanmean(gsp_arr[max(0, q0 - 3) : q0 + 1]))
        res_1h = float(np.nanmean(ws_arr[max(8, q0 - 3) : q0 + 1] - med_57[max(8, q0 - 3) : q0 + 1]))
        ws_max_td = float(np.nanmax(ws_arr[8 : q0 + 1]))
        am_ene_sl = ene_arr[8 : min(q0, 20) + 1]
        am_ene_obs = float(np.nanmean(am_ene_sl)) if np.isfinite(am_ene_sl).any() else np.nan
        am_l_sl = is_land_arr[8 : min(q0, 24) + 1]
        am_land_frac = float(np.nanmean(am_l_sl)) if np.isfinite(am_l_sl).any() else np.nan
        rad_wm2_t0 = rad_j[q0] / 900.0 if np.isfinite(rad_j[q0]) else np.nan
        rad_ar_t0 = nwp15["rad_AR25"][q0]
        rad_def = (rad_wm2_t0 - rad_ar_t0) / (rad_ar_t0 + 50.0) if (np.isfinite(rad_wm2_t0) and np.isfinite(rad_ar_t0)) else np.nan

        def _sir_val(key, is_nw_comp=True):
            sd = sir.get(key, {})
            sws = sd.get("ws", [None] * 57)[q0]
            swd = sd.get("wd", [None] * 57)[q0]
            if sws is None or swd is None:
                return np.nan
            ang = 300.0 if is_nw_comp else 60.0
            return float(sws) * float(np.cos(np.deg2rad(float(swd) - ang)))

        gorg_nw_t0 = _sir_val("gorg", True)
        cec_nw_t0  = _sir_val("cec", True)
        volt_ene_t0 = _sir_val("volt", False)
        mont_ene_t0 = _sir_val("mont", False)

        as_ene_300 = scalars.get("as10_ene_300m_off", np.nan) if (cp_meta["has_as10"] and np.isfinite(scalars.get("as10_ene_300m_off", np.nan))) else (scalars.get("as07_ene_300m_off", np.nan) if cp_meta["has_as07"] else np.nan)
        as_dp_gv   = scalars.get("as07_dp_gorg_vada", np.nan) if cp_meta["has_as07"] else np.nan
        sin_doy = float(np.sin(2 * np.pi * doy / 365.25))
        cos_doy = float(np.cos(2 * np.pi * doy / 365.25))

        v6_knots = []
        for h_min in art["stage3_horizons"]:
            qf = q0 + (h_min // 15)
            if qf > 56 or not np.isfinite(med_57[qf]):
                v6_knots.append(None)
                continue
            hrf = float(q_hrs[qf])
            ws_strat_fut = float(med_57[qf])
            p_nw_fut, p_ne_fut = float(nw_57[qf]), float(ne_57[qf])
            is_post_rot_fut = 1.0 if (p_reg[3] >= 0.20 and hrf >= t_rot_eff) else 0.0
            cross_rot = 1.0 if (p_reg[3] >= 0.20 and obs_rot_h is None and hr0 < t_rot_eff + 0.15 and hrf >= t_rot_eff - 0.15) else 0.0
            if is_nw_arr[q0] == 1.0:
                w_same = p_nw_fut
            elif is_ne_arr[q0] == 1.0:
                w_same = p_ne_fut
            else:
                w_same = max(0.0, 1.0 - p_nw_fut - p_ne_fut)

            ws_wrf_fut = wrf00_57[qf] if (cp_meta["has_00z"] and np.isfinite(wrf00_57[qf])) else wrf12_57[qf]
            ws_mol_fut = mol_57[qf] if cp_meta["has_mol"] else np.nan
            corr_f = nwp15["ws_corr"][qf] if np.isfinite(nwp15["ws_corr"][qf]) else ws_strat_fut

            x_row = np.array([[
                ws_t0, ws_30m, ws_1h, wg_arr[q0], gsp_arr[q0], gsp_1h,
                nw_arr[q0], ene_arr[q0], is_nw_arr[q0], is_ne_arr[q0],
                ws_t0 - ws_arr[q0 - 1], ws_t0 - ws_arr[q0 - 2], ws_t0 - ws_arr[q0 - 4], ws_t0 - ws_arr[q0 - 8],
                nw_arr[q0] - nw_arr[q0 - 2], nw_arr[q0] - nw_arr[q0 - 4], ene_arr[q0] - ene_arr[q0 - 4],
                pr_arr[q0], pr_arr[q0] - pr_arr[q0 - 4], pr_arr[q0] - pr_arr[q0 - 8],
                rh_arr[q0], rh_arr[q0] - rh_arr[q0 - 4], rh_arr[q0] - rh_arr[q0 - 8],
                rad_wm2_t0, rad_def, ws_max_td, am_ene_obs, am_land_frac,
                has_turned, (hr0 - obs_rot_h) if obs_rot_h is not None else np.nan, (hrf - obs_rot_h) if obs_rot_h is not None else np.nan,
                t_rot_eff, hr0 - t_rot_eff, hrf - t_rot_eff, is_post_rot_fut, cross_rot,
                float(p_reg[0]), float(p_reg[1]), float(p_reg[2]), float(p_reg[3]), float(p_reg[4]), float(p_reg[2] + p_reg[3]),
                float(med_57[q0]), ws_strat_fut, ws_strat_fut - float(med_57[q0]), float(np.nanmax(med_57[20:53])),
                ws_t0 - float(med_57[q0]), ws_30m - float(med_57[q0]), res_1h,
                float(nw_57[q0]), float(ne_57[q0]), p_nw_fut, p_ne_fut, w_same,
                nwp15["ws_corr"][q0], nwp15["ws_corr"][qf], nwp15["ws_corr"][qf] - nwp15["ws_corr"][q0], ws_t0 - nwp15["ws_corr"][q0],
                nwp15["ws_AR25"][q0], nwp15["ws_AR25"][qf], nwp15["ws_AR25"][qf] - nwp15["ws_AR25"][q0],
                nwp15["ws_ICON"][qf], nwp15["T_AR25"][qf], nwp15["cld_AR25"][qf],
                ws_mol_fut, e_nw, scalars.get("eps_ws_mean_15h", np.nan) if cp_meta["has_eps"] else np.nan, as_ene_300, as_dp_gv,
                hr0, hrf, sin_doy, cos_doy,
                ws_wrf_fut, gorg_nw_t0, cec_nw_t0, volt_ene_t0, mont_ene_t0, np.nan, np.nan,
            ]], dtype=float)

            hp = art["stage3"][h_min]
            if hp["is_short"]:
                p1 = float(np.clip(ws_t0 + hp["m1"].predict(x_row)[0], 0.0, None))
                p2 = float(np.clip(ws_strat_fut + hp["m2"].predict(x_row)[0], 0.0, None))
            else:
                p1 = float(np.clip(ws_strat_fut + hp["m1"].predict(x_row)[0], 0.0, None))
                p2 = float(np.clip(hp["m2"].predict(x_row)[0], 0.0, None))

            g_same = 0.0 if cross_rot == 1.0 else float(np.clip(w_same, 0.0, 1.0))
            w_eff = g_same * hp["w_same"] + (1.0 - g_same) * hp["w_cross"]
            pred_val = float(np.dot(np.array([p1, p2, ws_strat_fut, corr_f]), w_eff))
            v6_knots.append(round(max(0.0, pred_val), 1))

    def _r1(arr):
        return [None if (v is None or not np.isfinite(v)) else round(float(v), 1) for v in arr]

    return {
        "checkpoint_id": active_cid,
        "checkpoint_label": cp_meta["label"],
        "now_hr_sol": round(float(now_hr_sol), 2),
        "q0": q0,
        "p": [int(round(float(v) * 100)) for v in p_reg],
        "med": _r1(med_13),
        "h50": _r1(hw50_13),
        "h80": _r1(hw80_13),
        "nw": [int(round(float(v) * 100)) for v in nw_13],
        "ne": [int(round(float(v) * 100)) for v in ne_13],
        "tr": round(t_rot, 2),
        "tws": round(t_ws, 2),
        "twe": round(t_we, 2),
        "v6_knots": v6_knots,
        "v6_meta": v6_meta,
        "alphas_same": {str(k): v for k, v in art["alphas_same"].items()},
        "alphas_cross": {str(k): v for k, v in art["alphas_cross"].items()},
        "shrinks": {str(k): v for k, v in art["shrinks"].items()},
        "nwp": {
            "ar25": _r1(curves_13["AR25"]),
            "icon": _r1(curves_13["ICON"]),
            "ic12": mh.get("ic12_curve", [None] * 13),
            "wrf12": mh.get("wrf12_curve", [None] * 13),
            "wrf": mh.get("wrf00_curve", [None] * 13),
            "mol": mh.get("mol_curve", [None] * 13),
        },
        "meta": {
            "eps_nw": mh.get("eps_nw_frac_15h"),
            "eps_ne": mh.get("eps_ne_frac_15h"),
            "eps_ws": mh.get("eps_ws_mean_15h"),
            "as07_300": mh.get("as07_ene_300m_off"),
            "as07_dp": mh.get("as07_dp_gorg_vada"),
            "as10_300": mh.get("as10_ene_300m_off"),
            "has_eps": bool(mh.get("eps_nw_frac_15h") is not None),
            "has_wrf": bool(mh.get("wrf00_curve") or mh.get("wrf12_curve")),
            "has_mol": bool(mh.get("mol_curve")),
            "has_assim": bool(mh.get("as07_ene_300m_off") is not None or mh.get("as10_ene_300m_off") is not None),
        },
    }

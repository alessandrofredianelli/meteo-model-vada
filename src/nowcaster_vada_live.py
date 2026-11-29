import os
import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nowcaster_vada_artifacts.joblib")


def load_nowcaster_artifacts():
    if not os.path.exists(ARTIFACT_PATH):
        return None
    return joblib.load(ARTIFACT_PATH)


def evaluate_live_nowcaster(
    df_lamma: pd.DataFrame,
    df_om: pd.DataFrame,
    corr_df: pd.DataFrame,
    artifacts: dict,
):
    """
    Calcola in tempo reale (passo 15 min, ora solare Etc/GMT-1) la traiettoria di
    Nowcasting Stage 2 da t0 (ultima misura reale LaMMA) fino a t0 + 4h:
    - Ancoraggio esatto a t0 su ws_obs(t0)
    - Modelli dedicati a +30m, +60m (+1h), +120m (+2h), +180m (+3h)
    - Raccordo continuo sul Correttore AI (MM_HGBR) a +240m (+4h)
    """
    if artifacts is None or df_lamma is None or df_lamma.empty or df_om is None or df_om.empty or corr_df is None or corr_df.empty:
        return {}, pd.DataFrame()

    obs = df_lamma.copy()
    dt_col = "time_solare_dt" if "time_solare_dt" in obs.columns else "time_solare"
    obs["dt"] = pd.to_datetime(obs[dt_col]).dt.floor("15min")
    obs = obs.drop_duplicates(subset=["dt"], keep="last").sort_values("dt").reset_index(drop=True)
    obs["ws_obs"] = pd.to_numeric(obs["ws_kn"], errors="coerce")
    obs = obs[obs["ws_obs"].notna()].copy().reset_index(drop=True)
    if obs.empty:
        return {}, pd.DataFrame()

    obs["P_obs"] = pd.to_numeric(obs["press_hpa"], errors="coerce") if "press_hpa" in obs.columns else np.nan
    obs["RH_obs"] = pd.to_numeric(obs["rh_pct"], errors="coerce") if "rh_pct" in obs.columns else np.nan
    obs["rad_obs"] = pd.to_numeric(obs["rad_wm2"], errors="coerce") if "rad_wm2" in obs.columns else np.nan

    dir_col = (
        "wd_deg" if ("wd_deg" in obs.columns and obs["wd_deg"].notna().any())
        else ("wind_dir" if ("wind_dir" in obs.columns and obs["wind_dir"].notna().any()) else None)
    )
    if dir_col is not None:
        wd = pd.to_numeric(obs[dir_col], errors="coerce")
        rad_l = np.deg2rad(wd)
        obs["u_obs"] = -obs["ws_obs"] * np.sin(rad_l)
        obs["v_obs"] = -obs["ws_obs"] * np.cos(rad_l)
    else:
        obs["u_obs"] = np.nan
        obs["v_obs"] = np.nan

    # Prepara griglia 15m di Open-Meteo (km/h -> kn) + Correttore AI
    om = df_om.copy()
    om["dt"] = pd.to_datetime(om["time_dt"])
    om = om.drop_duplicates("dt").sort_values("dt").set_index("dt")

    ar_suf = "meteofrance_arome_france"
    ic_suf = "italia_meteo_arpae_icon_2i"
    if f"wind_speed_10m_{ar_suf}" not in om.columns or f"wind_speed_10m_{ic_suf}" not in om.columns:
        return {}, pd.DataFrame()

    om["ws_AR25"] = pd.to_numeric(om[f"wind_speed_10m_{ar_suf}"], errors="coerce") / 1.852
    om["ws_ICON"] = pd.to_numeric(om[f"wind_speed_10m_{ic_suf}"], errors="coerce") / 1.852
    if f"wind_direction_10m_{ar_suf}" in om.columns:
        r_ar = np.deg2rad(pd.to_numeric(om[f"wind_direction_10m_{ar_suf}"], errors="coerce"))
        om["u_AR25"] = -om["ws_AR25"] * np.sin(r_ar)
        om["v_AR25"] = -om["ws_AR25"] * np.cos(r_ar)
    else:
        om["u_AR25"] = om["ws_AR25"]
        om["v_AR25"] = 0.0

    om["rad_AR25"] = pd.to_numeric(om[f"shortwave_radiation_{ar_suf}"], errors="coerce") if f"shortwave_radiation_{ar_suf}" in om.columns else np.nan
    om["cld_AR25"] = pd.to_numeric(om[f"cloud_cover_{ar_suf}"], errors="coerce") if f"cloud_cover_{ar_suf}" in om.columns else np.nan

    c_idx = corr_df.drop_duplicates("dt").sort_values("dt").set_index("dt")[["ws_corr_kn", "ws_q10_kn", "ws_q90_kn"]].rename(
        columns={"ws_corr_kn": "ws_corr", "ws_q10_kn": "mm_q10", "ws_q90_kn": "mm_q90"}
    )
    nwp_hr = om[["ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "rad_AR25", "cld_AR25"]].join(c_idx, how="inner")
    if nwp_hr.empty:
        return {}, pd.DataFrame()

    nwp15 = nwp_hr.resample("15min").interpolate("time", limit=4).reset_index()
    nwp15["hour_float"] = nwp15["dt"].dt.hour + nwp15["dt"].dt.minute / 60.0

    # Allinea storico osservato fino a t0 con nwp15
    hist = pd.merge(obs, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
    if hist.empty:
        return {}, pd.DataFrame()

    hist["date"] = hist["dt"].dt.strftime("%Y-%m-%d")
    is_15m = hist["dt"].diff() == pd.Timedelta(minutes=15)
    hist["dws_15m"] = np.where(is_15m, hist["ws_obs"].diff(1), 0.0)
    hist["dws_30m"] = np.where(hist["dt"].diff(2) == pd.Timedelta(minutes=30), hist["ws_obs"].diff(2), np.nan)
    hist["dws_1h"] = np.where(hist["dt"].diff(4) == pd.Timedelta(minutes=60), hist["ws_obs"].diff(4), np.nan)
    hist["dws_2h"] = np.where(hist["dt"].diff(8) == pd.Timedelta(minutes=120), hist["ws_obs"].diff(8), np.nan)
    hist["dP_1h_obs"] = np.where(hist["dt"].diff(4) == pd.Timedelta(minutes=60), hist["P_obs"].diff(4), np.nan)
    hist["dP_3h_obs"] = np.where(hist["dt"].diff(12) == pd.Timedelta(minutes=180), hist["P_obs"].diff(12), np.nan)
    hist["dRH_2h_obs"] = np.where(hist["dt"].diff(8) == pd.Timedelta(minutes=120), hist["RH_obs"].diff(8), np.nan)

    hist["res_corr_t0"] = hist["ws_obs"] - hist["ws_corr"]
    hist["res_corr_1h_mean"] = hist.groupby("date")["res_corr_t0"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    hist["rad_def_t0"] = (hist["rad_obs"] - hist["rad_AR25"]) / (hist["rad_AR25"] + 50.0)

    row_t0 = hist.iloc[-1]
    t0 = row_t0["dt"]
    doy = t0.dayofyear
    sin_doy = float(np.sin(2 * np.pi * doy / 365.25))
    cos_doy = float(np.cos(2 * np.pi * doy / 365.25))

    nwp15_idx = nwp15.set_index("dt")
    horizons_min = artifacts["horizons_min"]
    fade_end_min = int(artifacts.get("fade_end_min", 240))
    feat_order = artifacts["feature_order"]
    fut_base_cols = artifacts["fut_base_cols"]

    # Costruisci nodi chiave: 0m (osservato), +30m, +60m, +120m, +180m (Stage 2), +240m (raccordo Correttore AI)
    knots = [
        {
            "dt": t0,
            "lead_min": 0,
            "ws_now_kn": float(row_t0["ws_obs"]),
            "ws_now_q10_kn": float(row_t0["ws_obs"]),
            "ws_now_q90_kn": float(row_t0["ws_obs"]),
            "ws_ai_kn": float(row_t0["ws_corr"]),
        }
    ]

    for h_min in horizons_min:
        t_fut = t0 + pd.Timedelta(minutes=int(h_min))
        if t_fut not in nwp15_idx.index:
            continue
        r_fut = nwp15_idx.loc[t_fut]
        f_dict = {k: row_t0[k] for k in artifacts["t0_features"]}
        for c in fut_base_cols:
            f_dict[f"{c}_fut"] = r_fut[c]
        f_dict["ramp_corr"] = float(r_fut["ws_corr"] - row_t0["ws_corr"])
        f_dict["hour_float"] = float(row_t0["hour_float"])
        f_dict["sin_doy"] = sin_doy
        f_dict["cos_doy"] = cos_doy

        X_one = np.array([[f_dict[col] for col in feat_order]], dtype=float)
        q_mdls = artifacts["models"][h_min]
        base_c = float(r_fut["ws_corr"])
        p10 = float(np.clip(base_c + q_mdls[0.10].predict(X_one)[0], 0.0, None))
        p50 = float(np.clip(base_c + q_mdls[0.50].predict(X_one)[0], 0.0, None))
        p90 = float(np.clip(base_c + q_mdls[0.90].predict(X_one)[0], 0.0, None))
        p10, p90 = min(p10, p50), max(p90, p50)
        knots.append({
            "dt": t_fut,
            "lead_min": int(h_min),
            "ws_now_kn": p50,
            "ws_now_q10_kn": p10,
            "ws_now_q90_kn": p90,
            "ws_ai_kn": base_c,
        })

    t_end = t0 + pd.Timedelta(minutes=fade_end_min)
    if t_end in nwp15_idx.index and len(knots) > 1:
        r_end = nwp15_idx.loc[t_end]
        knots.append({
            "dt": t_end,
            "lead_min": fade_end_min,
            "ws_now_kn": float(r_end["ws_corr"]),
            "ws_now_q10_kn": float(r_end["mm_q10"]),
            "ws_now_q90_kn": float(r_end["mm_q90"]),
            "ws_ai_kn": float(r_end["ws_corr"]),
        })

    if len(knots) < 2:
        return {}, pd.DataFrame()

    k_df = pd.DataFrame(knots).set_index("dt")
    out = k_df.resample("15min").interpolate("time").reset_index()
    out["lead_min"] = ((out["dt"] - t0).dt.total_seconds() // 60).astype(int)

    for c in ["ws_now_kn", "ws_now_q10_kn", "ws_now_q90_kn", "ws_ai_kn"]:
        out[c.replace("_kn", "_kmh")] = out[c] * 1.852

    by_lead = out.set_index("lead_min")
    summary = {
        "t0_str": t0.strftime("%H:%M"),
        "ws_t0_kn": round(float(row_t0["ws_obs"]), 1),
        "ws_t0_kmh": round(float(row_t0["ws_obs"]) * 1.852, 1),
    }
    for h_m, tag_l in [(60, "1h"), (120, "2h"), (180, "3h")]:
        if h_m in by_lead.index:
            r_l = by_lead.loc[h_m]
            summary[f"ws_{tag_l}_kn"] = round(float(r_l["ws_now_kn"]), 1)
            summary[f"ws_{tag_l}_kmh"] = round(float(r_l["ws_now_kmh"]), 1)
            summary[f"q10_{tag_l}_kn"] = round(float(r_l["ws_now_q10_kn"]), 1)
            summary[f"q90_{tag_l}_kn"] = round(float(r_l["ws_now_q90_kn"]), 1)
            summary[f"q10_{tag_l}_kmh"] = round(float(r_l["ws_now_q10_kmh"]), 1)
            summary[f"q90_{tag_l}_kmh"] = round(float(r_l["ws_now_q90_kmh"]), 1)
            summary[f"delta_ai_{tag_l}_kn"] = round(float(r_l["ws_now_kn"] - r_l["ws_ai_kn"]), 1)
            summary[f"delta_ai_{tag_l}_kmh"] = round(float(r_l["ws_now_kmh"] - r_l["ws_ai_kmh"]), 1)

    return summary, out

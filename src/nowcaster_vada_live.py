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
    df_sesto: pd.DataFrame | None = None,
):
    """
    Calcola in tempo reale (passo 15 min, ora solare Etc/GMT-1) la traiettoria di
    Nowcasting Stage 2 (v1 Solo Vada o v2 Vada + Sesto Fiorentino 2395) da t0 fino a +4h/+5h:
    - Ancoraggio esatto a t0 su ws_obs(t0)
    - Modelli quantili diretti agli orizzonti in `artifacts['horizons_min']`
    - Raccordo continuo sul Correttore AI (MM_HGBR) a `fade_end_min`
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

    # Integrazione opzionale Sesto Fiorentino (2395) a passo 15m
    if df_sesto is not None and not df_sesto.empty:
        st = df_sesto.copy()
        s_dt_col = "time_solare_dt" if "time_solare_dt" in st.columns else "time_solare"
        st["dt"] = pd.to_datetime(st[s_dt_col]).dt.floor("15min")
        st = st.drop_duplicates("dt", keep="last").sort_values("dt")
        st["ws_sesto"] = pd.to_numeric(st["ws_kn"], errors="coerce") if "ws_kn" in st.columns else np.nan
        wd_s = pd.to_numeric(st["wd_deg"], errors="coerce") if "wd_deg" in st.columns else np.nan
        rad_s = np.deg2rad(wd_s)
        st["u_sesto"] = -st["ws_sesto"] * np.sin(rad_s)
        st["v_sesto"] = -st["ws_sesto"] * np.cos(rad_s)
        st["T_sesto"] = pd.to_numeric(st["temp_c"], errors="coerce") if "temp_c" in st.columns else np.nan
        st["P_sesto"] = pd.to_numeric(st["press_hpa"], errors="coerce") if "press_hpa" in st.columns else np.nan
        st["RH_sesto"] = pd.to_numeric(st["rh_pct"], errors="coerce") if "rh_pct" in st.columns else np.nan
        st["rad_sesto"] = pd.to_numeric(st["rad_wm2"], errors="coerce") if "rad_wm2" in st.columns else np.nan
        obs = pd.merge(
            obs,
            st[["dt", "ws_sesto", "u_sesto", "v_sesto", "T_sesto", "P_sesto", "RH_sesto", "rad_sesto"]],
            on="dt",
            how="left",
        )
    else:
        for col_s in ["ws_sesto", "u_sesto", "v_sesto", "T_sesto", "P_sesto", "RH_sesto", "rad_sesto"]:
            obs[col_s] = np.nan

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

    om["T_AR25"] = pd.to_numeric(om[f"temperature_2m_{ar_suf}"], errors="coerce") if f"temperature_2m_{ar_suf}" in om.columns else np.nan
    om["rad_AR25"] = pd.to_numeric(om[f"shortwave_radiation_{ar_suf}"], errors="coerce") if f"shortwave_radiation_{ar_suf}" in om.columns else np.nan
    om["cld_AR25"] = pd.to_numeric(om[f"cloud_cover_{ar_suf}"], errors="coerce") if f"cloud_cover_{ar_suf}" in om.columns else np.nan

    c_idx = corr_df.drop_duplicates("dt").sort_values("dt").set_index("dt")[["ws_corr_kn", "ws_q10_kn", "ws_q90_kn"]].rename(
        columns={"ws_corr_kn": "ws_corr", "ws_q10_kn": "mm_q10", "ws_q90_kn": "mm_q90"}
    )
    nwp_hr = om[["ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25"]].join(c_idx, how="inner")
    if nwp_hr.empty:
        return {}, pd.DataFrame()

    nwp15 = nwp_hr.resample("15min").interpolate("time", limit=4).reset_index()
    nwp15["hour_float"] = nwp15["dt"].dt.hour + nwp15["dt"].dt.minute / 60.0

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

    p_off_sv = float(artifacts.get("p_off_sesto_vada", -6.0))
    hist["dP_sesto_vada"] = (hist["P_sesto"] - p_off_sv) - hist["P_obs"]
    hist["ddP_sesto_vada_2h"] = np.where(hist["dt"].diff(8) == pd.Timedelta(minutes=120), hist["dP_sesto_vada"].diff(8), np.nan)
    hist["dT_sesto_costa"] = hist["T_sesto"] - hist["T_AR25"]
    hist["dT_2h_sesto"] = np.where(hist["dt"].diff(8) == pd.Timedelta(minutes=8 * 15), hist["T_sesto"].diff(8), np.nan)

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
        "has_sesto": bool(pd.notna(row_t0.get("T_sesto")) or pd.notna(row_t0.get("P_sesto"))),
        "dp_sesto_vada_hpa": round(float(row_t0["dP_sesto_vada"]), 1) if pd.notna(row_t0.get("dP_sesto_vada")) else None,
        "dt_sesto_costa_c": round(float(row_t0["dT_sesto_costa"]), 1) if pd.notna(row_t0.get("dT_sesto_costa")) else None,
        "t_sesto_c": round(float(row_t0["T_sesto"]), 1) if pd.notna(row_t0.get("T_sesto")) else None,
    }
    for h_m, tag_l in [(60, "1h"), (120, "2h"), (180, "3h"), (240, "4h")]:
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


ARTIFACT_V3_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nowcaster_vada_v3_artifacts.joblib")


def load_nowcaster_v3_artifacts():
    if not os.path.exists(ARTIFACT_V3_PATH):
        return None
    return joblib.load(ARTIFACT_V3_PATH)


def evaluate_live_nowcaster_v3(
    df_lamma: pd.DataFrame,
    df_om: pd.DataFrame,
    corr_df: pd.DataFrame,
    df_engine_3d: pd.DataFrame,
    artifacts_v3: dict,
):
    """
    Nowcaster Stage 2 v3 (Motore 3D + Persistenza Reale `ws_obs(t0) + delta`):
    - Usa Grecale in quota (`ens_cross30_925`, `ens_wnw925`, `ens_ws925`),
      Instabilità verticale (`ens_lapse_925_850`), Dipoli barici `R4–R6` (`dP_R4_NNW_SSE`,
      `dP_R5_NNW_SSE`, `dP_R6_NW_SE`, `dP_Pull_Follonica_R6`), `dT_R4_E_W` e `ws100_R2_NW`.
    - Sganciato dal crollo di AROME 10m durante i deragliamenti.
    """
    if (
        artifacts_v3 is None or df_lamma is None or df_lamma.empty
        or df_om is None or df_om.empty or corr_df is None or corr_df.empty
        or df_engine_3d is None or df_engine_3d.empty
    ):
        return {}, pd.DataFrame()

    from src.maestrale_engine_live import compute_3d_engine_hourly_features

    obs = df_lamma.copy()
    dt_col = "time_solare_dt" if "time_solare_dt" in obs.columns else "time_solare"
    obs["dt"] = pd.to_datetime(obs[dt_col]).dt.floor("15min")
    obs = obs.drop_duplicates(subset=["dt"], keep="last").sort_values("dt").reset_index(drop=True)
    obs["ws_obs"] = pd.to_numeric(obs["ws_kn"], errors="coerce")
    obs = obs[obs["ws_obs"].notna()].copy().reset_index(drop=True)
    if obs.empty:
        return {}, pd.DataFrame()

    obs["gust_obs"] = pd.to_numeric(obs["gust_kn"], errors="coerce") if "gust_kn" in obs.columns else obs["ws_obs"] * 1.2
    obs["gust_spread_obs"] = obs["gust_obs"] - obs["ws_obs"]
    obs["P_obs"] = pd.to_numeric(obs["press_hpa"], errors="coerce") if "press_hpa" in obs.columns else np.nan
    obs["RH_obs"] = pd.to_numeric(obs["rh_pct"], errors="coerce") if "rh_pct" in obs.columns else np.nan
    obs["rad_obs"] = pd.to_numeric(obs["rad_wm2"], errors="coerce") if "rad_wm2" in obs.columns else np.nan

    dir_col = (
        "wd_deg" if ("wd_deg" in obs.columns and obs["wd_deg"].notna().any())
        else ("wind_dir" if ("wind_dir" in obs.columns and obs["wind_dir"].notna().any()) else None)
    )
    if dir_col is not None:
        rad_l = np.deg2rad(pd.to_numeric(obs[dir_col], errors="coerce"))
        obs["u_obs"] = -obs["ws_obs"] * np.sin(rad_l)
        obs["v_obs"] = -obs["ws_obs"] * np.cos(rad_l)
    else:
        obs["u_obs"] = np.nan
        obs["v_obs"] = np.nan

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

    om["T_AR25"] = pd.to_numeric(om[f"temperature_2m_{ar_suf}"], errors="coerce") if f"temperature_2m_{ar_suf}" in om.columns else np.nan
    om["rad_AR25"] = pd.to_numeric(om[f"shortwave_radiation_{ar_suf}"], errors="coerce") if f"shortwave_radiation_{ar_suf}" in om.columns else np.nan
    om["cld_AR25"] = pd.to_numeric(om[f"cloud_cover_{ar_suf}"], errors="coerce") if f"cloud_cover_{ar_suf}" in om.columns else np.nan

    c_idx = corr_df.drop_duplicates("dt").sort_values("dt").set_index("dt")[["ws_corr_kn", "ws_q10_kn", "ws_q90_kn"]].rename(
        columns={"ws_corr_kn": "ws_corr", "ws_q10_kn": "mm_q10", "ws_q90_kn": "mm_q90"}
    )
    eng3d = compute_3d_engine_hourly_features(df_engine_3d)
    eng_cols = artifacts_v3["engine_3d_cols"]
    e_idx = eng3d.drop_duplicates("dt").sort_values("dt").set_index("dt")[eng_cols]

    nwp_hr = om[["ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25"]].join(c_idx, how="inner").join(e_idx, how="inner")
    if nwp_hr.empty:
        return {}, pd.DataFrame()

    nwp15 = nwp_hr.resample("15min").interpolate("time", limit=4).reset_index()
    nwp15["hour_float"] = nwp15["dt"].dt.hour + nwp15["dt"].dt.minute / 60.0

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
    hist["res_ar25_t0"] = hist["ws_obs"] - hist["ws_AR25"]
    hist["rad_def_t0"] = (hist["rad_obs"] - hist["rad_AR25"]) / (hist["rad_AR25"] + 50.0)

    row_t0 = hist.iloc[-1]
    t0 = row_t0["dt"]
    ws_t0 = float(row_t0["ws_obs"])
    doy = t0.dayofyear
    sin_doy = float(np.sin(2 * np.pi * doy / 365.25))
    cos_doy = float(np.cos(2 * np.pi * doy / 365.25))

    nwp15_idx = nwp15.set_index("dt")
    horizons_min = artifacts_v3["horizons_min"]
    fade_end_min = int(artifacts_v3.get("fade_end_min", 300))
    feat_order = artifacts_v3["feature_order"]
    fut_base_cols = artifacts_v3["fut_base_cols"]

    knots = [{
        "dt": t0, "lead_min": 0,
        "ws_now_kn": ws_t0, "ws_now_q10_kn": ws_t0, "ws_now_q90_kn": ws_t0,
        "ws_ai_kn": float(row_t0["ws_corr"]),
    }]

    for h_min in horizons_min:
        t_fut = t0 + pd.Timedelta(minutes=int(h_min))
        if t_fut not in nwp15_idx.index:
            continue
        r_fut = nwp15_idx.loc[t_fut]
        f_dict = {k: row_t0[k] for k in artifacts_v3["t0_features"]}
        for c in fut_base_cols:
            f_dict[f"{c}_fut"] = r_fut[c]
        f_dict["ramp_corr"] = float(r_fut["ws_corr"] - row_t0["ws_corr"])
        f_dict["ramp_ws100"] = float(r_fut["ws100_R2_NW"] - row_t0["ws100_R2_NW"])
        f_dict["ramp_dP_R4"] = float(r_fut["dP_R4_NNW_SSE"] - row_t0["dP_R4_NNW_SSE"])
        f_dict["hour_float"] = float(row_t0["hour_float"])
        f_dict["sin_doy"] = sin_doy
        f_dict["cos_doy"] = cos_doy

        X_one = np.array([[f_dict[col] for col in feat_order]], dtype=float)
        q_mdls = artifacts_v3["models"][h_min]
        p10 = float(np.clip(ws_t0 + q_mdls[0.10].predict(X_one)[0], 0.0, None))
        p50 = float(np.clip(ws_t0 + q_mdls[0.50].predict(X_one)[0], 0.0, None))
        p90 = float(np.clip(ws_t0 + q_mdls[0.90].predict(X_one)[0], 0.0, None))
        p10, p90 = min(p10, p50), max(p90, p50)
        knots.append({
            "dt": t_fut, "lead_min": int(h_min),
            "ws_now_kn": p50, "ws_now_q10_kn": p10, "ws_now_q90_kn": p90,
            "ws_ai_kn": float(r_fut["ws_corr"]),
        })

    t_end = t0 + pd.Timedelta(minutes=fade_end_min)
    if t_end in nwp15_idx.index and len(knots) > 1:
        r_end = nwp15_idx.loc[t_end]
        knots.append({
            "dt": t_end, "lead_min": fade_end_min,
            "ws_now_kn": float(r_end["ws_corr"]),
            "ws_now_q10_kn": float(r_end["mm_q10"]),
            "ws_now_q90_kn": float(r_end["mm_q90"]),
            "ws_ai_kn": float(r_end["ws_corr"]),
        })

    if len(knots) < 2:
        return {}, pd.DataFrame()

    out = pd.DataFrame(knots).set_index("dt").resample("15min").interpolate("time").reset_index()
    out["lead_min"] = ((out["dt"] - t0).dt.total_seconds() // 60).astype(int)
    for c in ["ws_now_kn", "ws_now_q10_kn", "ws_now_q90_kn", "ws_ai_kn"]:
        out[c.replace("_kn", "_kmh")] = out[c] * 1.852

    by_lead = out.set_index("lead_min")
    summary = {
        "version": "v3_3d_engine",
        "t0_str": t0.strftime("%H:%M"),
        "ws_t0_kn": round(ws_t0, 1),
        "ws_t0_kmh": round(ws_t0 * 1.852, 1),
        "cross30_925_kn": round(float(row_t0["ens_cross30_925"]), 1),
        "lapse_925_850_c": round(float(row_t0["ens_lapse_925_850"]), 1),
        "dp_r4_hpa": round(float(row_t0["dP_R4_NNW_SSE"]), 2),
    }
    for h_m, tag_l in [(60, "1h"), (120, "2h"), (180, "3h"), (240, "4h")]:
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


ARTIFACT_V4_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nowcaster_vada_v4_artifacts.joblib")


def load_nowcaster_v4_artifacts():
    if not os.path.exists(ARTIFACT_V4_PATH):
        return None
    return joblib.load(ARTIFACT_V4_PATH)


def evaluate_live_nowcaster_v4(
    df_lamma: pd.DataFrame,
    df_om: pd.DataFrame,
    corr_df: pd.DataFrame,
    df_engine_3d: pd.DataFrame,
    artifacts_v4: dict,
):
    """
    Nowcaster Stage 2 v4 (Dual-Branch 3D-Decoupled + Gate Fisico Causale + Orizzonte Diretto +5h):
    - Ramo 3D Puro (0% AROME 10m / ICON 10m / Correttore): solo osservazioni reali Vada 15m
      (incluse proiezioni WNW/cross30 e rotazione) + fisica 3D (925/850 hPa, 100m offshore R2/R4,
      rimescolamento verticale, dipoli dP R4-R6, dT R4).
    - Ramo Standard (NWP + 3D).
    - Gate fisico causale w_3d = max(w_min, w_obs, w_div) che passa al Ramo 3D Puro quando
      AROME/Correttore divergono dalle osservazioni a t0 o quando 100m offshore diverge da AROME 10m
      in regime instabile (lapse_925_850 >= 5.0 °C).
    - Nessun raccordo forzato su ws_corr a +5h: tutti gli orizzonti fino a +300m sono diretti.
    """
    if (
        artifacts_v4 is None or df_lamma is None or df_lamma.empty
        or df_om is None or df_om.empty or corr_df is None or corr_df.empty
        or df_engine_3d is None or df_engine_3d.empty
    ):
        return {}, pd.DataFrame()

    from src.maestrale_engine_live import compute_3d_engine_hourly_features

    obs = df_lamma.copy()
    dt_col = "time_solare_dt" if "time_solare_dt" in obs.columns else "time_solare"
    obs["dt"] = pd.to_datetime(obs[dt_col]).dt.floor("15min")
    obs = obs.drop_duplicates(subset=["dt"], keep="last").sort_values("dt").reset_index(drop=True)
    obs["ws_obs"] = pd.to_numeric(obs["ws_kn"], errors="coerce")
    obs = obs[obs["ws_obs"].notna()].copy().reset_index(drop=True)
    if obs.empty:
        return {}, pd.DataFrame()

    obs["gust_obs"] = pd.to_numeric(obs["gust_kn"], errors="coerce") if "gust_kn" in obs.columns else obs["ws_obs"] * 1.25
    obs["gust_spread_obs"] = obs["gust_obs"] - obs["ws_obs"]
    obs["P_obs"] = pd.to_numeric(obs["press_hpa"], errors="coerce") if "press_hpa" in obs.columns else np.nan
    obs["RH_obs"] = pd.to_numeric(obs["rh_pct"], errors="coerce") if "rh_pct" in obs.columns else np.nan
    obs["rad_obs"] = pd.to_numeric(obs["rad_wm2"], errors="coerce") if "rad_wm2" in obs.columns else np.nan

    dir_col = (
        "wd_deg" if ("wd_deg" in obs.columns and obs["wd_deg"].notna().any())
        else ("wind_dir" if ("wind_dir" in obs.columns and obs["wind_dir"].notna().any()) else None)
    )
    if dir_col is not None:
        wd = pd.to_numeric(obs[dir_col], errors="coerce")
        wd = np.where((wd <= 0) | (wd > 360), np.nan, wd)
        rad_l = np.deg2rad(wd)
        obs["u_obs"] = -obs["ws_obs"] * np.sin(rad_l)
        obs["v_obs"] = -obs["ws_obs"] * np.cos(rad_l)
        obs["wnw_obs"] = obs["ws_obs"] * np.cos(np.deg2rad(wd - 300.0))
        obs["cross30_obs"] = obs["ws_obs"] * np.sin(np.deg2rad(wd - 300.0))
        obs["is_nw_obs"] = np.where(np.isfinite(wd), ((wd >= 250.0) & (wd <= 345.0)).astype(float), np.nan)
    else:
        for col_d in ("u_obs", "v_obs", "wnw_obs", "cross30_obs", "is_nw_obs"):
            obs[col_d] = np.nan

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

    om["T_AR25"] = pd.to_numeric(om[f"temperature_2m_{ar_suf}"], errors="coerce") if f"temperature_2m_{ar_suf}" in om.columns else np.nan
    om["rad_AR25"] = pd.to_numeric(om[f"shortwave_radiation_{ar_suf}"], errors="coerce") if f"shortwave_radiation_{ar_suf}" in om.columns else np.nan
    om["cld_AR25"] = pd.to_numeric(om[f"cloud_cover_{ar_suf}"], errors="coerce") if f"cloud_cover_{ar_suf}" in om.columns else np.nan

    c_idx = corr_df.drop_duplicates("dt").sort_values("dt").set_index("dt")[["ws_corr_kn", "ws_q10_kn", "ws_q90_kn"]].rename(
        columns={"ws_corr_kn": "ws_corr", "ws_q10_kn": "mm_q10", "ws_q90_kn": "mm_q90"}
    )
    eng3d = compute_3d_engine_hourly_features(df_engine_3d)
    eng_cols = artifacts_v4["engine_3d_cols"]
    e_idx = eng3d.drop_duplicates("dt").sort_values("dt").set_index("dt")[eng_cols]

    nwp_hr = om[["ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25"]].join(c_idx, how="inner").join(e_idx, how="inner")
    if nwp_hr.empty:
        return {}, pd.DataFrame()

    nwp15 = nwp_hr.resample("15min").interpolate("time", limit=4).reset_index()
    nwp15["hour_float"] = nwp15["dt"].dt.hour + nwp15["dt"].dt.minute / 60.0

    hist = pd.merge(obs, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
    if hist.empty:
        return {}, pd.DataFrame()

    hist["date"] = hist["dt"].dt.strftime("%Y-%m-%d")
    is_15m = hist["dt"].diff() == pd.Timedelta(minutes=15)
    hist["dws_15m"] = np.where(is_15m, hist["ws_obs"].diff(1), 0.0)
    hist["dws_30m"] = np.where(hist["dt"].diff(2) == pd.Timedelta(minutes=30), hist["ws_obs"].diff(2), np.nan)
    hist["dws_1h"] = np.where(hist["dt"].diff(4) == pd.Timedelta(minutes=60), hist["ws_obs"].diff(4), np.nan)
    hist["dws_2h"] = np.where(hist["dt"].diff(8) == pd.Timedelta(minutes=120), hist["ws_obs"].diff(8), np.nan)
    hist["dwnw_1h"] = np.where(hist["dt"].diff(4) == pd.Timedelta(minutes=60), hist["wnw_obs"].diff(4), np.nan)
    hist["dwnw_2h"] = np.where(hist["dt"].diff(8) == pd.Timedelta(minutes=120), hist["wnw_obs"].diff(8), np.nan)
    hist["dP_1h_obs"] = np.where(hist["dt"].diff(4) == pd.Timedelta(minutes=60), hist["P_obs"].diff(4), np.nan)
    hist["dP_3h_obs"] = np.where(hist["dt"].diff(12) == pd.Timedelta(minutes=180), hist["P_obs"].diff(12), np.nan)
    hist["dRH_2h_obs"] = np.where(hist["dt"].diff(8) == pd.Timedelta(minutes=120), hist["RH_obs"].diff(8), np.nan)
    hist["res_corr_t0"] = hist["ws_obs"] - hist["ws_corr"]
    hist["res_corr_1h_mean"] = hist.groupby("date")["res_corr_t0"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    hist["res_ar25_t0"] = hist["ws_obs"] - hist["ws_AR25"]
    hist["rad_def_t0"] = (hist["rad_obs"] - hist["rad_AR25"]) / (hist["rad_AR25"] + 50.0)
    hist["cross30_925_cummax"] = hist.groupby("date")["ens_cross30_925"].cummax()
    hist["ws100_res_t0"] = hist["ws_obs"] - hist["ws100_R2_NW"]

    row_t0 = hist.iloc[-1]
    t0 = row_t0["dt"]
    ws_t0 = float(row_t0["ws_obs"])
    doy = t0.dayofyear
    sin_doy = float(np.sin(2 * np.pi * doy / 365.25))
    cos_doy = float(np.cos(2 * np.pi * doy / 365.25))

    gp = artifacts_v4.get("gate_params", {})
    w_min = float(gp.get("w_min", 0.35))
    obs_lo = float(gp.get("obs_lo", 2.0))
    obs_hi = float(gp.get("obs_hi", 7.0))
    div_lo = float(gp.get("div_lo", 4.0))
    div_hi = float(gp.get("div_hi", 10.0))
    lapse_min = float(gp.get("lapse_min", 5.0))

    d_obs = max(abs(float(row_t0["res_ar25_t0"])), abs(float(row_t0["res_corr_t0"])))
    w_obs = float(np.clip((d_obs - obs_lo) / max(obs_hi - obs_lo, 1e-6), 0.0, 1.0))

    nwp15_idx = nwp15.set_index("dt")
    horizons_min = artifacts_v4["horizons_min"]
    feat_std = artifacts_v4["feature_order_std"]
    feat_3d = artifacts_v4["feature_order_3d"]
    t0_std_cols = artifacts_v4["t0_features_std"]
    fut_std_cols = artifacts_v4["fut_base_cols_std"]
    t0_3d_cols = artifacts_v4["t0_features_3d"]
    fut_3d_cols = artifacts_v4["fut_base_cols_3d"]

    knots = [{
        "dt": t0, "lead_min": 0,
        "ws_now_kn": ws_t0, "ws_now_q10_kn": ws_t0, "ws_now_q90_kn": ws_t0,
        "ws_ai_kn": float(row_t0["ws_corr"]),
        "w_3d": max(w_min, w_obs),
    }]

    for h_min in horizons_min:
        t_fut = t0 + pd.Timedelta(minutes=int(h_min))
        if t_fut not in nwp15_idx.index:
            continue
        r_fut = nwp15_idx.loc[t_fut]

        # Standard branch features
        f_std = {k: row_t0[k] for k in t0_std_cols}
        for c in fut_std_cols:
            f_std[f"{c}_fut"] = r_fut[c]
        f_std["ramp_corr"] = float(r_fut["ws_corr"] - row_t0["ws_corr"])
        f_std["ramp_ws100"] = float(r_fut["ws100_R2_NW"] - row_t0["ws100_R2_NW"])
        f_std["ramp_dP_R4"] = float(r_fut["dP_R4_NNW_SSE"] - row_t0["dP_R4_NNW_SSE"])
        f_std["hour_float"] = float(row_t0["hour_float"])
        f_std["sin_doy"] = sin_doy
        f_std["cos_doy"] = cos_doy
        X_std = np.array([[f_std[col] for col in feat_std]], dtype=float)

        # Pure 3D branch features (ZERO AROME 10m / ICON 10m / ws_corr)
        f_3d = {k: row_t0[k] for k in t0_3d_cols}
        for c in fut_3d_cols:
            f_3d[f"{c}_fut"] = r_fut[c]
        f_3d["ramp_ws100"] = float(r_fut["ws100_R2_NW"] - row_t0["ws100_R2_NW"])
        f_3d["ramp_wnw100"] = float(r_fut["wnw100_R2_NW"] - row_t0["wnw100_R2_NW"])
        f_3d["ramp_ws100_off"] = float(r_fut["ws100_offshore_max"] - row_t0["ws100_offshore_max"])
        f_3d["ramp_dP_R4"] = float(r_fut["dP_R4_NNW_SSE"] - row_t0["dP_R4_NNW_SSE"])
        f_3d["ramp_dP_R6"] = float(r_fut["dP_R6_NW_SE"] - row_t0["dP_R6_NW_SE"])
        f_3d["ramp_dT_R4"] = float(r_fut["dT_R4_E_W"] - row_t0["dT_R4_E_W"])
        f_3d["hour_float"] = float(row_t0["hour_float"])
        f_3d["sin_doy"] = sin_doy
        f_3d["cos_doy"] = cos_doy
        X_3d = np.array([[f_3d[col] for col in feat_3d]], dtype=float)

        # Causal physical gate
        div_3d = (
            max(0.0, float(r_fut["ws100_offshore_max"]) - float(r_fut["ws_AR25"]))
            if float(r_fut["ens_lapse_925_850"]) >= lapse_min
            else 0.0
        )
        w_div = float(np.clip((div_3d - div_lo) / max(div_hi - div_lo, 1e-6), 0.0, 1.0))
        w_3d = max(w_min, w_obs, w_div)

        q_std = artifacts_v4["models_std"][h_min]
        q_3d = artifacts_v4["models_3d"][h_min]
        p_blended = {}
        for q in (0.10, 0.50, 0.90):
            ps = float(np.clip(ws_t0 + q_std[q].predict(X_std)[0], 0.0, None))
            p3 = float(np.clip(ws_t0 + q_3d[q].predict(X_3d)[0], 0.0, None))
            p_blended[q] = (1.0 - w_3d) * ps + w_3d * p3

        p50 = p_blended[0.50]
        p10 = min(p_blended[0.10], p50)
        p90 = max(p_blended[0.90], p50)

        knots.append({
            "dt": t_fut, "lead_min": int(h_min),
            "ws_now_kn": p50, "ws_now_q10_kn": p10, "ws_now_q90_kn": p90,
            "ws_ai_kn": float(r_fut["ws_corr"]),
            "w_3d": w_3d,
        })

    if len(knots) < 2:
        return {}, pd.DataFrame()

    out = pd.DataFrame(knots).set_index("dt").resample("15min").interpolate("time").reset_index()
    out["lead_min"] = ((out["dt"] - t0).dt.total_seconds() // 60).astype(int)
    for c in ["ws_now_kn", "ws_now_q10_kn", "ws_now_q90_kn", "ws_ai_kn"]:
        out[c.replace("_kn", "_kmh")] = out[c] * 1.852

    by_lead = out.set_index("lead_min")
    summary = {
        "version": "v4_dual_branch_3d",
        "t0_str": t0.strftime("%H:%M"),
        "ws_t0_kn": round(ws_t0, 1),
        "ws_t0_kmh": round(ws_t0 * 1.852, 1),
        "cross30_925_kn": round(float(row_t0["ens_cross30_925"]), 1),
        "lapse_925_850_c": round(float(row_t0["ens_lapse_925_850"]), 1),
        "dp_r4_hpa": round(float(row_t0["dP_R4_NNW_SSE"]), 2),
    }
    for h_m, tag_l in [(60, "1h"), (120, "2h"), (180, "3h"), (240, "4h"), (300, "5h")]:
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
            summary[f"w3d_{tag_l}"] = round(float(r_l["w_3d"]), 2)

    return summary, out

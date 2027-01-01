"""
Feature Engineering Fisico-Stagionale & Tassonomia Empirica Regimi R1..R6 (T02)
===============================================================================
Costruisce:
  1. Serie oraria (`data_lake/synoptic_hourly_2025_2026.parquet`) con griglia sinottica
     12 punti NW-Med + feature fisiche/stagionali + osservazioni LaMMA Vada 15m->1h.
  2. Pannello a finestre 3h (`data_lake/synoptic_windows_3h_2025_2026.parquet`, W0..W7)
     con etichette empiriche trasparenti R1..R6, sotto-tag frontali/termici e
     verifica di consistenza oraria (3h rolling).

Tutte le soglie e costanti provengono da `research/synoptic_brain/config.py`
(GEMINI.md Regola 1: Etc/GMT-1; Regola 4: Divieto di Decisioni Silenziose).
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg


def angular_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal circular angular difference in degrees [0, 180]."""
    d = np.abs((a - b + 180.0) % 360.0 - 180.0)
    return d


def wind_uv_from_ws_wd(ws: np.ndarray, wd_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Meteorological wind (FROM direction in degrees) -> (u east, v north)."""
    rad = np.deg2rad(wd_deg)
    u = -ws * np.sin(rad)
    v = -ws * np.cos(rad)
    return u, v


def wind_proj_from_dir(ws: np.ndarray, wd_deg: np.ndarray, ref_from_deg: float) -> np.ndarray:
    """Signed projection of wind speed along meteorological wind FROM `ref_from_deg`."""
    return ws * np.cos(np.deg2rad(wd_deg - ref_from_deg))


def compute_clearsky_ghi_wm2(dt_solare: pd.Series, lat_deg: float = cfg.VADA_LAT, lon_deg: float = cfg.VADA_LON) -> np.ndarray:
    """
    Astronomical clear-sky Global Horizontal Irradiance (W/m^2) at Vada in fixed
    Italian Solar Time (`Etc/GMT-1`, central meridian 15.0 deg E).
    Uses Spencer declination/EoT + Kasten-Ineichen simple clear-sky transmittance.
    """
    doy = dt_solare.dt.day_of_year.values.astype(float)
    # Center hour bin slightly (+0.0h for instantaneous hourly stamp, matches Open-Meteo/LaMMA)
    hr_sol = dt_solare.dt.hour.values + dt_solare.dt.minute.values / 60.0

    gamma = 2.0 * np.pi * (doy - 1.0) / 365.0
    # Solar declination (rad)
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.001480 * np.sin(3 * gamma)
    )
    # Equation of time (minutes)
    eot_min = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    # True Solar Time (hours) relative to Etc/GMT-1 (UTC+1 -> meridian 15 deg E)
    tst_hr = hr_sol + (4.0 * (lon_deg - 15.0) + eot_min) / 60.0
    hour_angle = np.deg2rad(15.0 * (tst_hr - 12.0))
    lat_rad = np.deg2rad(lat_deg)

    cos_z = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(hour_angle)
    cos_z_pos = np.clip(cos_z, 0.0, 1.0)
    # Eccentricity correction
    e0 = 1.00011 + 0.034221 * np.cos(gamma) + 0.00128 * np.sin(gamma) + 0.000719 * np.cos(2 * gamma)
    i0 = 1361.0 * e0
    # Haurwitz-like coastal Mediterranean clear-sky model (calibrated for sea-level)
    ghi_cs = np.where(cos_z_pos > 0.01, i0 * 0.78 * (cos_z_pos ** 1.15), 0.0)
    return ghi_cs


def fit_seasonal_harmonic(doy: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Fit smooth 2-harmonic seasonal baseline (1st + 2nd Fourier mode) for anomalies."""
    valid = np.isfinite(values)
    if valid.sum() < 100:
        return np.full_like(values, np.nan, dtype=float)
    ang = 2.0 * np.pi * doy / 365.25
    X = np.column_stack([
        np.ones_like(ang),
        np.sin(ang), np.cos(ang),
        np.sin(2 * ang), np.cos(2 * ang),
    ])
    coef, _, _, _ = np.linalg.lstsq(X[valid], values[valid], rcond=None)
    return X @ coef


def load_vada_obs_15m() -> pd.DataFrame:
    """
    Load 15-minute Vada LaMMA observations in Etc/GMT-1 for 2025-2026:
      - Primary: `data_lake/VADA_(LAMMA).csv` (2025-01-01 .. 2026-10-20)
      - Supplement: `data/live/vada_lamma_15m.csv` (2026-11-25 .. 2026-12-31)
    """
    arch_path = os.path.join(cfg.DATA_LAKE_DIR, "VADA_(LAMMA).csv")
    obs = pd.read_csv(arch_path, na_values=[-999, "-999", -999.0])
    obs["dt"] = pd.to_datetime(obs["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    c_ws = next(c for c in obs.columns if "Vento_Media" in c)
    c_wg = next(c for c in obs.columns if "Vento_Massima" in c)
    c_wd = next(c for c in obs.columns if "Direzione" in c)
    c_p  = next(c for c in obs.columns if "Pressione" in c)
    c_rh = next(c for c in obs.columns if "Umidit" in c)
    c_r  = next(c for c in obs.columns if "Radiazione" in c)
    c_t  = next(c for c in obs.columns if "Temp" in c)

    df = pd.DataFrame({
        "dt": obs["dt"],
        "ws_kn": pd.to_numeric(obs[c_ws], errors="coerce") * cfg.MS_TO_KN,
        "wg_kn": pd.to_numeric(obs[c_wg], errors="coerce") * cfg.MS_TO_KN,
        "wd_deg": pd.to_numeric(obs[c_wd], errors="coerce"),
        "p_hpa": pd.to_numeric(obs[c_p], errors="coerce"),
        "rh_pct": pd.to_numeric(obs[c_rh], errors="coerce"),
        # Cumulated J/m^2 over 15 minutes (900 s) -> average W/m^2
        "rad_wm2": pd.to_numeric(obs[c_r], errors="coerce") / 900.0,
        "temp_c": pd.to_numeric(obs[c_t], errors="coerce"),
        "obs_source": "lamma_archive",
    })
    df = df[(df["dt"] >= cfg.STUDY_START_DATE) & (df["dt"] <= f"{cfg.STUDY_END_DATE} 23:59:59")].copy()

    # Append live CSV observations after archive end (e.g. Nov-Dec 2026 including Dec 31 front)
    live_path = os.path.join(cfg.LIVE_DATA_DIR, "vada_lamma_15m.csv")
    if os.path.exists(live_path):
        lv = pd.read_csv(live_path)
        lv["dt"] = pd.to_datetime(lv["time_solare"])
        max_arch = df["dt"].max()
        lv = lv[(lv["dt"] > max_arch) & (lv["dt"] <= f"{cfg.STUDY_END_DATE} 23:59:59")].copy()
        if not lv.empty:
            lv_df = pd.DataFrame({
                "dt": lv["dt"],
                "ws_kn": pd.to_numeric(lv["ws_kn"], errors="coerce"),
                "wg_kn": np.nan,
                "wd_deg": pd.to_numeric(lv.get("wd_deg"), errors="coerce"),
                "p_hpa": pd.to_numeric(lv.get("press_hpa"), errors="coerce"),
                "rh_pct": pd.to_numeric(lv.get("rh_pct"), errors="coerce"),
                "rad_wm2": pd.to_numeric(lv.get("rad_wm2"), errors="coerce"),
                "temp_c": pd.to_numeric(lv.get("temp_c"), errors="coerce"),
                "obs_source": "lamma_live",
            })
            df = pd.concat([df, lv_df], ignore_index=True)

    df = df.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    u, v = wind_uv_from_ws_wd(df["ws_kn"].values, df["wd_deg"].values)
    df["u_kn"] = u
    df["v_kn"] = v
    # Unit direction vectors for directional consistency R_vec
    rad = np.deg2rad(df["wd_deg"].values)
    df["ux"] = np.where(np.isfinite(df["wd_deg"]), -np.sin(rad), np.nan)
    df["uy"] = np.where(np.isfinite(df["wd_deg"]), -np.cos(rad), np.nan)
    return df


def build_synoptic_hourly_features() -> pd.DataFrame:
    """Pivot 12-point NW-Med synoptic grid into physically meaningful hourly features."""
    syn_path = os.path.join(cfg.DATA_LAKE_DIR, "synoptic_nw_med_2025_2026.parquet")
    syn = pd.read_parquet(syn_path)
    syn["time_solare"] = pd.to_datetime(syn["time_solare"])

    # Helper to pivot a single variable across all 12 points
    def piv(var_col: str) -> pd.DataFrame:
        return syn.pivot(index="time_solare", columns="point_id", values=var_col).sort_index()

    mslp = piv("mslp_hpa")
    t2m  = piv("t2m_c")
    ws10 = piv("ws10_kn")
    wd10 = piv("wd10_deg")
    wg10 = piv("wg10_kn")
    prec = piv("precip_mm")
    cld  = piv("cloud_pct")
    rad  = piv("rad_wm2")
    cape = piv("cape_jkg")
    ws925 = piv("ws925_kn")
    wd925 = piv("wd925_deg")
    t925  = piv("t925_c")
    ws850 = piv("ws850_kn")
    wd850 = piv("wd850_deg")
    t850  = piv("t850_c")
    z500  = piv("z500_m")

    idx = mslp.index
    out = pd.DataFrame({"time_solare": idx})
    out["date"] = out["time_solare"].dt.strftime("%Y-%m-%d")
    out["year"] = out["time_solare"].dt.year
    out["month"] = out["time_solare"].dt.month
    out["doy"] = out["time_solare"].dt.day_of_year
    out["hour"] = out["time_solare"].dt.hour
    out["block_id"] = out["hour"] // 3
    out["season"] = out["month"].map(cfg.SEASON_MAP)

    # 1. Physical Seasonality & Clear-Sky
    out["sin_doy"] = np.sin(2.0 * np.pi * out["doy"] / 365.25)
    out["cos_doy"] = np.cos(2.0 * np.pi * out["doy"] / 365.25)
    out["sin_hour"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["cos_hour"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)
    out["ghi_clearsky_wm2"] = compute_clearsky_ghi_wm2(out["time_solare"])

    # 2. Local Vada & Land-Sea Thermal Contrast
    out["t2m_vada"] = t2m["VADA"].values
    out["t2m_inland"] = t2m["INLAND_TOS"].values
    out["t2m_gorgona"] = t2m["GORGONA"].values
    out["dT_land_sea"] = (t2m["INLAND_TOS"] - t2m["GORGONA"]).values
    out["dT_vada_sea"] = (t2m["VADA"] - t2m["GORGONA"]).values
    out["rad_vada_nwp"] = rad["VADA"].values
    out["cloud_vada_pct"] = cld["VADA"].values
    out["csi_nwp"] = np.where(
        out["ghi_clearsky_wm2"] >= 80.0,
        np.clip(out["rad_vada_nwp"] / np.maximum(out["ghi_clearsky_wm2"], 1.0), 0.0, 1.3),
        np.nan,
    )

    # 3. Synoptic Baric Gradients (hPa) & Pressure Tendencies (strictly causal)
    out["mslp_vada"] = mslp["VADA"].values
    out["mslp_min_grid"] = mslp.min(axis=1).values
    out["mslp_max_grid"] = mslp.max(axis=1).values
    out["mslp_grad_mag"] = (mslp.max(axis=1) - mslp.min(axis=1)).values
    out["dP_NS_syn"] = (mslp["MILANO"] - mslp["SARDEGNA_N"]).values
    out["dP_NS_lig"] = (mslp["GENOVA"] - mslp["ELBA_S"]).values
    out["dP_EW_syn"] = (mslp["BOLOGNA"] - mslp["MARSIGLIA"]).values
    out["dP_padana_tir"] = (0.5 * (mslp["MILANO"] + mslp["BOLOGNA"]) - mslp["VADA"]).values
    out["dP_nw_se"] = (mslp["MARSIGLIA"] - mslp["ROMA_TIR"]).values

    # Strictly causal temporal pressure changes (t - (t - k))
    out["dp3h_vada_nwp"] = mslp["VADA"].diff(3).values
    out["dp6h_vada_nwp"] = mslp["VADA"].diff(6).values
    out["dp3h_genova"] = mslp["GENOVA"].diff(3).values
    out["dp3h_nizza"] = mslp["NIZZA"].diff(3).values
    out["dp3h_marsiglia"] = mslp["MARSIGLIA"].diff(3).values

    # 4. 925 hPa & 850 hPa Wind + Vertical Thermal Structure
    out["ws10_vada_nwp"] = ws10["VADA"].values
    out["wd10_vada_nwp"] = wd10["VADA"].values
    out["wg10_vada_nwp"] = wg10["VADA"].values
    out["ws10_gorgona_nwp"] = ws10["GORGONA"].values
    out["wd10_gorgona_nwp"] = wd10["GORGONA"].values
    out["ws10_corsica_nwp"] = ws10["CORSICA_N"].values
    out["ws10_elba_nwp"] = ws10["ELBA_S"].values

    for lvl, ws_df, wd_df in [("925", ws925, wd925), ("850", ws850, wd850)]:
        ws_v = ws_df["VADA"].values
        wd_v = wd_df["VADA"].values
        u_v, v_v = wind_uv_from_ws_wd(ws_v, wd_v)
        out[f"ws{lvl}_vada"] = ws_v
        out[f"wd{lvl}_vada"] = wd_v
        out[f"u{lvl}_vada"] = u_v
        out[f"v{lvl}_vada"] = v_v
        out[f"nw{lvl}_vada"] = wind_proj_from_dir(ws_v, wd_v, 305.0)
        out[f"ne{lvl}_vada"] = wind_proj_from_dir(ws_v, wd_v, 55.0)
        out[f"sw{lvl}_vada"] = wind_proj_from_dir(ws_v, wd_v, 235.0)
        out[f"se{lvl}_vada"] = wind_proj_from_dir(ws_v, wd_v, 155.0)

    out["ws925_gorgona"] = ws925["GORGONA"].values
    out["ws925_genova"] = ws925["GENOVA"].values
    out["ws925_marsiglia"] = ws925["MARSIGLIA"].values
    out["ws925_corsica"] = ws925["CORSICA_N"].values

    out["t925_vada"] = t925["VADA"].values
    out["t850_vada"] = t850["VADA"].values
    out["lapse_925_850"] = (t925["VADA"] - t850["VADA"]).values
    out["t850_adv_w"] = (t850["VADA"] - t850["MARSIGLIA"]).values
    out["dT850_6h"] = t850["VADA"].diff(6).values
    t850_clim = fit_seasonal_harmonic(out["doy"].values, out["t850_vada"].values)
    out["t850_anom"] = out["t850_vada"].values - t850_clim

    # 5. 500 hPa Geopotential Structure
    out["z500_vada"] = z500["VADA"].values
    z500_clim = fit_seasonal_harmonic(out["doy"].values, out["z500_vada"].values)
    out["z500_anom"] = out["z500_vada"].values - z500_clim
    out["dz500_NS"] = (z500["MILANO"] - z500["SARDEGNA_N"]).values
    out["dz500_EW"] = (z500["BOLOGNA"] - z500["MARSIGLIA"]).values
    out["z500_trough"] = (z500["VADA"] - 0.5 * (z500["MARSIGLIA"] + z500["BOLOGNA"])).values

    # 6. Perturbed / Frontal Forcing (Precip & CAPE)
    corridor_pts = ["NIZZA", "GENOVA", "GORGONA", "VADA", "CORSICA_N", "INLAND_TOS"]
    out["precip_vada_1h"] = prec["VADA"].values
    out["precip_vada_3h_roll"] = prec["VADA"].rolling(3, min_periods=1).sum().values
    out["precip_nwmed_max_1h"] = prec[corridor_pts].max(axis=1).values
    out["precip_nwmed_3h_roll"] = prec[corridor_pts].rolling(3, min_periods=1).sum().max(axis=1).values
    out["cape_vada"] = cape["VADA"].values
    out["cape_nwmed_max"] = cape[corridor_pts].max(axis=1).values

    return out


def merge_obs_into_hourly(syn_h: pd.DataFrame, obs_15m: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 15-min Vada obs to hourly bins and merge with hourly synoptic features."""
    o = obs_15m.copy()
    o["time_solare"] = o["dt"].dt.floor("h")
    agg = o.groupby("time_solare").agg(
        obs_n15=("ws_kn", lambda s: int(s.notna().sum())),
        ws_obs_mean=("ws_kn", "mean"),
        ws_obs_max=("ws_kn", "max"),
        wg_obs_max=("wg_kn", "max"),
        u_obs=("u_kn", "mean"),
        v_obs=("v_kn", "mean"),
        ux_obs=("ux", "mean"),
        uy_obs=("uy", "mean"),
        p_obs_hpa=("p_hpa", "mean"),
        rh_obs_pct=("rh_pct", "mean"),
        rad_obs_wm2=("rad_wm2", "mean"),
        obs_source=("obs_source", "first"),
    ).reset_index()
    agg["wd_obs_vec"] = np.where(
        np.isfinite(agg["u_obs"]) & np.isfinite(agg["v_obs"]),
        (np.degrees(np.arctan2(-agg["u_obs"], -agg["v_obs"])) + 360.0) % 360.0,
        np.nan,
    )
    agg["wd_obs_consist"] = np.hypot(agg["ux_obs"], agg["uy_obs"])

    m = syn_h.merge(agg, on="time_solare", how="left")
    m["obs_n15"] = m["obs_n15"].fillna(0).astype(int)
    m["obs_source"] = m["obs_source"].fillna("missing")
    m["dp3h_obs"] = m["p_obs_hpa"].diff(3)
    m["dp6h_obs"] = m["p_obs_hpa"].diff(6)
    m["wind_shift_3h_obs"] = angular_diff_deg(m["wd_obs_vec"].values, m["wd_obs_vec"].shift(3).values)
    m["csi_obs"] = np.where(
        (m["ghi_clearsky_wm2"] >= 80.0) & np.isfinite(m["rad_obs_wm2"]),
        np.clip(m["rad_obs_wm2"] / np.maximum(m["ghi_clearsky_wm2"], 1.0), 0.0, 1.3),
        np.nan,
    )
    return m


def classify_window_row(r: pd.Series, thr: dict = cfg.TAXONOMY_THRESHOLDS) -> tuple[str, str, str, str]:
    """
    Assign (regime, r2_triggers, r2_phase, r1_sub) to a 3h window using explicit rules.
    Returns ('MISSING', '', '', '') if Vada wind obs are insufficient.
    """
    ws_mean = r["ws_obs_mean"]
    ws_max = r["ws_obs_max"]
    wd_vec = r["wd_obs_vec"]
    if not (np.isfinite(ws_mean) and np.isfinite(wd_vec)):
        return "MISSING", "", "", ""

    wg_max = r["wg_obs_max"] if np.isfinite(r["wg_obs_max"]) else (ws_max * 1.25)
    p_vada_3h = r["precip_vada_3h"] if np.isfinite(r["precip_vada_3h"]) else 0.0
    p_nwm_3h = r["precip_nwmed_max_3h"] if np.isfinite(r["precip_nwmed_max_3h"]) else 0.0
    cape_max = r["cape_nwmed_max"] if np.isfinite(r["cape_nwmed_max"]) else 0.0
    mslp_v = r["mslp_vada"] if np.isfinite(r["mslp_vada"]) else 1015.0
    mslp_min = r["mslp_min_grid"] if np.isfinite(r["mslp_min_grid"]) else mslp_v
    mslp_grad = r["mslp_grad_mag"] if np.isfinite(r["mslp_grad_mag"]) else 4.0
    cld_v = r["cloud_vada_pct"] if np.isfinite(r["cloud_vada_pct"]) else 0.0
    dt_ls = r["dT_land_sea"] if np.isfinite(r["dT_land_sea"]) else 0.0

    # Use observed pressure tendency if available, else NWP Vada tendency
    dp3 = r["dp3h_obs"] if np.isfinite(r["dp3h_obs"]) else (r["dp3h_vada_nwp"] if np.isfinite(r["dp3h_vada_nwp"]) else 0.0)
    dp6 = r["dp6h_obs"] if np.isfinite(r["dp6h_obs"]) else (r["dp6h_vada_nwp"] if np.isfinite(r["dp6h_vada_nwp"]) else 0.0)
    wshift = r["wind_shift_3h_obs"] if np.isfinite(r["wind_shift_3h_obs"]) else 0.0

    # --- PRIORITY 1: R2 (Perturbato / Fronte Attivo) ---
    triggers = []
    # R2a: Active precipitation
    if (p_vada_3h >= thr["r2_precip_vada_3h_strong_mm"]) or (
        p_vada_3h >= thr["r2_precip_vada_3h_mod_mm"]
        and (
            p_nwm_3h >= thr["r2_precip_nwmed_3h_support_mm"]
            or cape_max >= thr["r2_cape_support_jkg"]
            or ws_mean >= thr["r2_ws_support_kn"]
        )
    ):
        triggers.append("R2a_precip")

    # R2b: Rapid baric tendency + cyclonic/cloudy/wet context
    if (abs(dp3) >= thr["r2_dp3h_obs_hpa"] or abs(dp6) >= thr["r2_dp6h_obs_hpa"]) and (
        mslp_v <= thr["r2_mslp_trough_hpa"]
        or cld_v >= thr["r2_cloud_support_pct"]
        or p_nwm_3h >= thr["r2_precip_nwmed_dp_support_mm"]
    ):
        triggers.append("R2b_baric")

    # R2c: Sharp gusty wind-shift with frontal context (excludes clear-sky R5->R1 sea-breeze rotation)
    if (wshift >= thr["r2_wind_shift_3h_deg"] and wg_max >= thr["r2_gust_max_kn"]) and (
        p_nwm_3h >= thr["r2_precip_nwmed_dp_support_mm"]
        or abs(dp3) >= thr["r2_dp3h_shift_support_hpa"]
        or (cld_v >= thr["r2_cloud_shift_support_pct"] and mslp_v <= thr["r2_mslp_shift_support_hpa"])
    ):
        triggers.append("R2c_shift")

    # R2d: Deep cyclonic low with strong wind and active cloud/precip
    if (mslp_min <= thr["r2_mslp_deep_low_hpa"] and ws_mean >= thr["r2_deep_low_ws_kn"]) and (
        p_nwm_3h >= thr["r2_deep_low_precip_mm"] or cld_v >= thr["r2_deep_low_cloud_pct"]
    ):
        triggers.append("R2d_low")

    if triggers:
        # Frontal sub-phase diagnostic
        if p_vada_3h >= thr["r2_precip_vada_3h_strong_mm"] or wshift >= thr["r2_wind_shift_3h_deg"]:
            phase = "passaggio"
        elif dp3 <= -0.8 and (115.0 <= wd_vec <= 245.0):
            phase = "prefrontale"
        elif dp3 >= 0.8 and (wd_vec >= 245.0 or wd_vec <= 60.0):
            phase = "post_frontale"
        elif dp3 < 0.0:
            phase = "prefrontale"
        else:
            phase = "post_frontale"
        return "R2", "+".join(triggers), phase, ""

    # --- PRIORITY 2: R6 (Alta Pressione / Calma o Brezza Debole) ---
    is_calm = (ws_mean < thr["r6_calm_ws_mean_kn"]) and (ws_max < thr["r6_calm_ws_max_kn"])
    is_hp_weak = (
        (ws_mean < thr["r6_hp_ws_mean_kn"])
        and (ws_max < thr["r6_hp_ws_max_kn"])
        and (mslp_v >= thr["r6_hp_mslp_min_hpa"])
        and (mslp_grad <= thr["r6_hp_grad_max_hpa"])
        and (dt_ls <= thr["r6_hp_dt_land_sea_max_c"])
    )
    if is_calm or is_hp_weak:
        return "R6", "", "", ""

    # --- PRIORITY 3: Directional Regimes (360-deg partition) ---
    if thr["r1_wd_min"] <= wd_vec <= thr["r1_wd_max"]:
        is_warm = (int(r["month"]) in thr["r1_warm_months"]) or (dt_ls >= thr["r1_thermal_dt_min_c"])
        r1_sub = "R1_thermal" if is_warm else "R1_cold_nw"
        return "R1", "", "", r1_sub
    if thr["r3_wd_min"] <= wd_vec < thr["r3_wd_max"]:
        return "R3", "", "", ""
    if thr["r4_wd_min"] <= wd_vec < thr["r4_wd_max"]:
        return "R4", "", "", ""
    return "R5", "", "", ""


def build_3h_window_panel(hourly_df: pd.DataFrame, obs_15m: pd.DataFrame, thr: dict = cfg.TAXONOMY_THRESHOLDS) -> pd.DataFrame:
    """Aggregate hourly synoptic features + 15-min Vada obs into non-overlapping 3h blocks W0..W7."""
    # Aggregate 15-min obs directly by (date, block_id) for exact max/gust/vector mean
    o = obs_15m.copy()
    o["date"] = o["dt"].dt.strftime("%Y-%m-%d")
    o["block_id"] = o["dt"].dt.hour // 3
    o_blk = o.groupby(["date", "block_id"]).agg(
        obs_n15=("ws_kn", lambda s: int(s.notna().sum())),
        ws_obs_mean=("ws_kn", "mean"),
        ws_obs_max=("ws_kn", "max"),
        wg_obs_max=("wg_kn", "max"),
        u_obs=("u_kn", "mean"),
        v_obs=("v_kn", "mean"),
        ux_obs=("ux", "mean"),
        uy_obs=("uy", "mean"),
        p_obs_hpa=("p_hpa", "mean"),
        rh_obs_pct=("rh_pct", "mean"),
        rad_obs_wm2=("rad_wm2", "mean"),
        obs_source=("obs_source", "first"),
    ).reset_index()
    o_blk["wd_obs_vec"] = np.where(
        np.isfinite(o_blk["u_obs"]) & np.isfinite(o_blk["v_obs"]),
        (np.degrees(np.arctan2(-o_blk["u_obs"], -o_blk["v_obs"])) + 360.0) % 360.0,
        np.nan,
    )
    o_blk["wd_obs_consist"] = np.hypot(o_blk["ux_obs"], o_blk["uy_obs"])

    # Aggregate hourly synoptic features by (date, block_id)
    h = hourly_df.copy()
    mean_cols = [
        "sin_doy", "cos_doy", "sin_hour", "cos_hour", "ghi_clearsky_wm2",
        "t2m_vada", "t2m_inland", "t2m_gorgona", "dT_land_sea", "dT_vada_sea",
        "rad_vada_nwp", "cloud_vada_pct", "csi_nwp",
        "mslp_vada", "mslp_min_grid", "mslp_max_grid", "mslp_grad_mag",
        "dP_NS_syn", "dP_NS_lig", "dP_EW_syn", "dP_padana_tir", "dP_nw_se",
        "dp3h_vada_nwp", "dp6h_vada_nwp", "dp3h_genova", "dp3h_nizza", "dp3h_marsiglia",
        "ws10_vada_nwp", "ws10_gorgona_nwp", "ws10_corsica_nwp", "ws10_elba_nwp",
        "ws925_vada", "u925_vada", "v925_vada", "nw925_vada", "ne925_vada", "sw925_vada", "se925_vada",
        "ws925_gorgona", "ws925_genova", "ws925_marsiglia", "ws925_corsica",
        "ws850_vada", "u850_vada", "v850_vada", "nw850_vada", "ne850_vada", "sw850_vada",
        "t925_vada", "t850_vada", "lapse_925_850", "t850_adv_w", "dT850_6h", "t850_anom",
        "z500_vada", "z500_anom", "dz500_NS", "dz500_EW", "z500_trough",
    ]
    agg_dict = {c: "mean" for c in mean_cols}
    agg_dict.update({
        "year": "first",
        "month": "first",
        "doy": "first",
        "season": "first",
        "time_solare": "first",
        "precip_vada_1h": "sum",
        "precip_nwmed_max_1h": "sum",
        "cape_vada": "max",
        "cape_nwmed_max": "max",
    })
    s_blk = h.groupby(["date", "block_id"], as_index=False).agg(agg_dict)
    s_blk = s_blk.rename(columns={
        "time_solare": "window_start_solare",
        "precip_vada_1h": "precip_vada_3h",
        "precip_nwmed_max_1h": "precip_nwmed_max_3h",
    })
    s_blk["wd925_vada"] = (np.degrees(np.arctan2(-s_blk["u925_vada"], -s_blk["v925_vada"])) + 360.0) % 360.0
    s_blk["wd850_vada"] = (np.degrees(np.arctan2(-s_blk["u850_vada"], -s_blk["v850_vada"])) + 360.0) % 360.0

    # Merge synoptic 3h + obs 3h
    w = s_blk.merge(o_blk, on=["date", "block_id"], how="left")
    w = w.sort_values(["date", "block_id"]).reset_index(drop=True)
    w["obs_n15"] = w["obs_n15"].fillna(0).astype(int)
    w["obs_source"] = w["obs_source"].fillna("missing")
    w["block_code"] = w["block_id"].map(lambda b: f"W{int(b)}")
    w["is_daytime"] = w["block_id"].isin(cfg.DAYTIME_BLOCKS)
    w["is_afternoon"] = w["block_id"].isin(cfg.AFTERNOON_BLOCKS)

    # Window-to-window observed tendencies (exact 3h and 6h differences)
    w["dp3h_obs"] = w["p_obs_hpa"].diff(1)
    w["dp6h_obs"] = w["p_obs_hpa"].diff(2)
    w["wind_shift_3h_obs"] = angular_diff_deg(w["wd_obs_vec"].values, w["wd_obs_vec"].shift(1).values)
    w["csi_obs"] = np.where(
        (w["ghi_clearsky_wm2"] >= 80.0) & np.isfinite(w["rad_obs_wm2"]),
        np.clip(w["rad_obs_wm2"] / np.maximum(w["ghi_clearsky_wm2"], 1.0), 0.0, 1.3),
        np.nan,
    )

    # Require >= OBS_COMPLETE_MIN_SLOTS_3H (6 of 12 = 50%) 15-min slots for labeled evaluation
    w["obs_complete"] = w["obs_n15"] >= cfg.OBS_COMPLETE_MIN_SLOTS_3H

    # Classify each 3h window
    labels = [classify_window_row(row, thr=thr) for _, row in w.iterrows()]
    w["regime"] = [x[0] for x in labels]
    w["r2_triggers"] = [x[1] for x in labels]
    w["r2_phase"] = [x[2] for x in labels]
    w["r1_sub"] = [x[3] for x in labels]
    return w


def add_hourly_rolling_regimes(hourly_df: pd.DataFrame, thr: dict = cfg.TAXONOMY_THRESHOLDS) -> pd.DataFrame:
    """
    Assign smoothed hourly (1h) regime labels using a 3-hour centered rolling window
    with the exact same thresholds — used to verify stability between 1h and 3h granularity.
    """
    h = hourly_df.sort_values("time_solare").reset_index(drop=True).copy()
    u_r = h["u_obs"].rolling(3, center=True, min_periods=2).mean()
    v_r = h["v_obs"].rolling(3, center=True, min_periods=2).mean()
    tmp = pd.DataFrame({
        "month": h["month"],
        "ws_obs_mean": h["ws_obs_mean"].rolling(3, center=True, min_periods=2).mean(),
        "ws_obs_max": h["ws_obs_max"].rolling(3, center=True, min_periods=2).max(),
        "wg_obs_max": h["wg_obs_max"].rolling(3, center=True, min_periods=2).max(),
        "wd_obs_vec": (np.degrees(np.arctan2(-u_r, -v_r)) + 360.0) % 360.0,
        "precip_vada_3h": h["precip_vada_1h"].rolling(3, center=True, min_periods=1).sum(),
        "precip_nwmed_max_3h": h["precip_nwmed_max_1h"].rolling(3, center=True, min_periods=1).sum(),
        "cape_nwmed_max": h["cape_nwmed_max"].rolling(3, center=True, min_periods=1).max(),
        "mslp_vada": h["mslp_vada"],
        "mslp_min_grid": h["mslp_min_grid"],
        "mslp_grad_mag": h["mslp_grad_mag"],
        "cloud_vada_pct": h["cloud_vada_pct"].rolling(3, center=True, min_periods=1).mean(),
        "dT_land_sea": h["dT_land_sea"],
        "dp3h_obs": h["dp3h_obs"],
        "dp6h_obs": h["dp6h_obs"],
        "dp3h_vada_nwp": h["dp3h_vada_nwp"],
        "dp6h_vada_nwp": h["dp6h_vada_nwp"],
        "wind_shift_3h_obs": h["wind_shift_3h_obs"],
    })
    labels = [classify_window_row(row, thr=thr) for _, row in tmp.iterrows()]
    h["regime_1h_smooth"] = [x[0] for x in labels]
    return h


def build_all_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[1/3] Loading 15-min Vada LaMMA observations (2025-2026, Etc/GMT-1)...", flush=True)
    obs_15m = load_vada_obs_15m()
    print(f"  Loaded {len(obs_15m):,} 15m rows ({obs_15m['dt'].min()} .. {obs_15m['dt'].max()})", flush=True)

    print("[2/3] Building hourly NW-Med synoptic feature matrix...", flush=True)
    syn_h = build_synoptic_hourly_features()
    hourly = merge_obs_into_hourly(syn_h, obs_15m)
    hourly = add_hourly_rolling_regimes(hourly)
    h_path = os.path.join(cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet")
    hourly.to_parquet(h_path, index=False)
    print(f"  Saved {h_path} ({len(hourly):,} rows x {len(hourly.columns)} cols)", flush=True)

    print("[3/3] Building 3-hour window panel (W0..W7) & assigning R1..R6 labels...", flush=True)
    win3h = build_3h_window_panel(hourly, obs_15m)
    w_path = os.path.join(cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet")
    win3h.to_parquet(w_path, index=False)
    print(f"  Saved {w_path} ({len(win3h):,} rows x {len(win3h.columns)} cols)", flush=True)

    valid = win3h[win3h["obs_complete"] & (win3h["regime"] != "MISSING")]
    print("\n  Overall 3h regime distribution (complete obs windows, n={:,}):".format(len(valid)), flush=True)
    vc = valid["regime"].value_counts().reindex(cfg.REGIME_ORDER, fill_value=0)
    for k, cnt in vc.items():
        print(f"    {k} ({cfg.REGIME_META[k]['name']:38s}): {cnt:4d} ({cnt/len(valid)*100:5.1f}%)", flush=True)
    return hourly, win3h


if __name__ == "__main__":
    build_all_panels()

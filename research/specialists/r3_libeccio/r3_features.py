"""
Pipeline Feature Fisiche Causali — Specialista R3 (Libeccio / Ponente, W-SW)
============================================================================
Riusa direttamente i moduli di `research/synoptic_brain/` (`config.py`,
`features_and_regimes.py`, `sentinel_loader.py`) e costruisce:
  1. Matrice oraria 2025-2026 (`build_r3_hourly_dataset`) con feature sinottiche NW-Med,
     nodi marini sopravvento (`CORSICA_N`, `GORGONA`, `ELBA_S`, `SARDEGNA_N`), NWP alta
     risoluzione Vada (`AROME 2.5`, `ICON-2I`), struttura verticale 925/850 hPa, gust spread
     e indicatori di transizione `R3->R1` (veering) e `R2->R3` (post-frontale).
  2. Snapshots causali ai checkpoint (`attach_causal_obs_to_hourly`) con innovazioni
     `Obs - NWP` calcolate rigorosamente al tempo `cutoff_h` (zero leakage futuro).
  3. Timeline 15-minuti (`build_r3_15m_panel`) per il Nowcaster causale (`+15m..+240m`,
     inclusi `+1h, +2h, +3h`) con Vada LaMMA + CFR Gorgona + CFR Cecina 15m.

Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`).
"""
from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

import r3_config as r3cfg
import config as t02_cfg
import features_and_regimes as far
import sentinel_loader as sload


def circular_mean_deg(wd_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit-vector circular mean (ux, uy, wd_deg) ignoring NaNs."""
    uxs, uys = [], []
    for wd in wd_list:
        rad = np.deg2rad(np.asarray(wd, dtype=float))
        uxs.append(-np.sin(rad))
        uys.append(-np.cos(rad))
    ux_m = np.nanmean(np.column_stack(uxs), axis=1)
    uy_m = np.nanmean(np.column_stack(uys), axis=1)
    wd_m = np.where(
        np.isfinite(ux_m) & np.isfinite(uy_m) & (np.hypot(ux_m, uy_m) > 1e-6),
        (np.degrees(np.arctan2(-ux_m, -uy_m)) + 360.0) % 360.0,
        np.nan,
    )
    return ux_m, uy_m, wd_m


def signed_angular_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed circular difference (a - b) in [-180, 180]."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def build_r3_hourly_dataset(use_cache: bool = True) -> pd.DataFrame:
    """
    Build unified hourly 2025-2026 feature table for R3 Specialist (Etc/GMT-1).
    Purely NWP + seasonality features are aligned at `time_solare`; ground truth
    columns (`ws_obs_mean`, `wg_obs_max`, `wd_obs_vec`, `regime`, etc.) are retained
    strictly as targets/evaluation labels and NEVER used as features.
    """
    cache_path = os.path.join(r3cfg.DATA_LAKE_DIR, "r3_hourly_features_2025_2026.parquet")
    if use_cache and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    syn_raw = pd.read_parquet(os.path.join(r3cfg.DATA_LAKE_DIR, "synoptic_nw_med_2025_2026.parquet"))
    syn_raw["time_solare"] = pd.to_datetime(syn_raw["time_solare"])
    h = pd.read_parquet(os.path.join(r3cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    h["time_solare"] = pd.to_datetime(h["time_solare"])
    w = pd.read_parquet(os.path.join(r3cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    nwp = pd.read_csv(os.path.join(r3cfg.DATA_LAKE_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp["time_solare"] = pd.to_datetime(nwp["time_solare"])

    # Window-level regime and immediate temporal transitions (strictly for labels/evaluation)
    w_s = w.sort_values(["date", "block_id"]).reset_index(drop=True).copy()
    w_s["prev_regime"] = w_s["regime"].shift(1)
    w_s["next_regime"] = w_s["regime"].shift(-1)

    df = h.sort_values("time_solare").reset_index(drop=True).copy()
    df = df.merge(
        w_s[["date", "block_id", "block_code", "regime", "prev_regime", "next_regime", "obs_complete", "r1_sub"]],
        on=["date", "block_id"],
        how="left",
    )
    df = df.merge(nwp, on="time_solare", how="left")

    # Offshore & synoptic corridor marine nodes from ICON-EU 12pt grid
    for pt in ["CORSICA_N", "GORGONA", "ELBA_S", "SARDEGNA_N", "GENOVA", "NIZZA"]:
        sub = syn_raw[syn_raw["point_id"] == pt][
            ["time_solare", "ws10_kn", "wd10_deg", "wg10_kn", "ws925_kn", "wd925_deg", "ws850_kn", "wd850_deg", "mslp_hpa", "t2m_c"]
        ].copy()
        sub.columns = ["time_solare"] + [f"{c}_{pt}" for c in sub.columns[1:]]
        df = df.merge(sub, on="time_solare", how="left")

    # High-res local Vada NWP (already in knots, matching cloud_run_v61/stations_live.py)
    df["ar25_ws"] = pd.to_numeric(df["wind_speed_10m_meteofrance_arome_france"], errors="coerce")
    df["ar25_wd"] = pd.to_numeric(df["wind_direction_10m_meteofrance_arome_france"], errors="coerce")
    df["ar25_wg"] = pd.to_numeric(df["wind_gusts_10m_meteofrance_arome_france"], errors="coerce")
    df["ar25_t2m"] = pd.to_numeric(df["temperature_2m_meteofrance_arome_france"], errors="coerce")
    df["ar25_p"] = pd.to_numeric(df["pressure_msl_meteofrance_arome_france"], errors="coerce")
    df["ar25_rad"] = pd.to_numeric(df["shortwave_radiation_meteofrance_arome_france"], errors="coerce")
    df["ar25_cld"] = pd.to_numeric(df["cloud_cover_meteofrance_arome_france"], errors="coerce")

    df["icon2i_ws"] = pd.to_numeric(df["wind_speed_10m_italia_meteo_arpae_icon_2i"], errors="coerce")
    df["icon2i_wd"] = pd.to_numeric(df["wind_direction_10m_italia_meteo_arpae_icon_2i"], errors="coerce")
    df["icon2i_wg"] = pd.to_numeric(df["wind_gusts_10m_italia_meteo_arpae_icon_2i"], errors="coerce")
    df["icon2i_t2m"] = pd.to_numeric(df["temperature_2m_italia_meteo_arpae_icon_2i"], errors="coerce")
    df["icon2i_p"] = pd.to_numeric(df["pressure_msl_italia_meteo_arpae_icon_2i"], errors="coerce")

    df["arhd_ws"] = pd.to_numeric(df["wind_speed_10m_meteofrance_arome_france_hd"], errors="coerce")
    df["arhd_wd"] = pd.to_numeric(df["wind_direction_10m_meteofrance_arome_france_hd"], errors="coerce")
    df["arhd_wg"] = pd.to_numeric(df["wind_gusts_10m_meteofrance_arome_france_hd"], errors="coerce")

    # Vector projections, unit directions, gust spread & gust ratio (marine turbulence proxy)
    new_cols: dict[str, np.ndarray] = {}
    for pref, wc, dc, gc in [
        ("ar25",   "ar25_ws",            "ar25_wd",            "ar25_wg"),
        ("icon2i", "icon2i_ws",          "icon2i_wd",          "icon2i_wg"),
        ("iconeu", "ws10_vada_nwp",      "wd10_vada_nwp",      "wg10_vada_nwp"),
        ("gorg",   "ws10_kn_GORGONA",    "wd10_deg_GORGONA",   "wg10_kn_GORGONA"),
        ("cors",   "ws10_kn_CORSICA_N",  "wd10_deg_CORSICA_N", "wg10_kn_CORSICA_N"),
        ("elba",   "ws10_kn_ELBA_S",     "wd10_deg_ELBA_S",    "wg10_kn_ELBA_S"),
    ]:
        ws = df[wc].values.astype(float)
        wd = df[dc].values.astype(float)
        wg = df[gc].values.astype(float)
        rad = np.deg2rad(wd)
        u, v = far.wind_uv_from_ws_wd(ws, wd)
        new_cols[f"{pref}_u"] = u
        new_cols[f"{pref}_v"] = v
        new_cols[f"{pref}_ux"] = np.where(np.isfinite(wd), -np.sin(rad), np.nan)
        new_cols[f"{pref}_uy"] = np.where(np.isfinite(wd), -np.cos(rad), np.nan)
        new_cols[f"{pref}_sw235"] = far.wind_proj_from_dir(ws, wd, 235.0)
        new_cols[f"{pref}_w260"] = far.wind_proj_from_dir(ws, wd, 260.0)
        new_cols[f"{pref}_nw305"] = far.wind_proj_from_dir(ws, wd, 305.0)
        new_cols[f"{pref}_gsp"] = np.maximum(0.0, wg - ws)
        new_cols[f"{pref}_gratio"] = wg / (np.maximum(ws, 0.5) + 1.0)

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    # Multimodel consensus & fallback (if AR25/ICON2I missing -> calibrated ICON-EU * 1.25)
    ux_m, uy_m, wd_m = circular_mean_deg([df["ar25_wd"].values, df["icon2i_wd"].values, df["wd10_vada_nwp"].values])
    nwp_ws_mean = pd.Series(np.nanmean(np.column_stack([df["ar25_ws"], df["icon2i_ws"]]), axis=1), index=df.index)
    nwp_ws_mean = nwp_ws_mean.fillna(df["ws10_vada_nwp"] * 1.25)
    ar25_m1 = df["ar25_ws"].shift(1).fillna(df["ar25_ws"])
    ar25_p1 = df["ar25_ws"].shift(-1).fillna(df["ar25_ws"])

    extra_cols = {
        "nwp_ws_mean": nwp_ws_mean.values,
        "nwp_ws_max": np.nanmax(np.column_stack([df["ar25_ws"], df["icon2i_ws"], df["ws10_vada_nwp"]]), axis=1),
        "nwp_ws_spread": np.abs(df["ar25_ws"].values - df["icon2i_ws"].values),
        "nwp_wg_mean": np.nanmean(np.column_stack([df["ar25_wg"], df["icon2i_wg"], df["wg10_vada_nwp"]]), axis=1),
        "nwp_gsp_mean": np.nanmean(np.column_stack([df["ar25_gsp"], df["icon2i_gsp"], df["iconeu_gsp"]]), axis=1),
        "nwp_u_mean": np.nanmean(np.column_stack([df["ar25_u"], df["icon2i_u"], df["iconeu_u"]]), axis=1),
        "nwp_v_mean": np.nanmean(np.column_stack([df["ar25_v"], df["icon2i_v"], df["iconeu_v"]]), axis=1),
        "nwp_ux_mean": ux_m,
        "nwp_uy_mean": uy_m,
        "nwp_wd_mean": wd_m,
        # Vertical shear, Tyrrhenian baric gradients & marine fetch persistence
        "shear_925_10": (df["ws925_vada"] - df["ws10_vada_nwp"]).values,
        "shear_850_925": (df["ws850_vada"] - df["ws925_vada"]).values,
        "fetch_gorg_vada_diff": (df["ws10_kn_GORGONA"] - df["ws10_vada_nwp"]).values,
        "fetch_cors_vada_diff": (df["ws10_kn_CORSICA_N"] - df["ws10_vada_nwp"]).values,
        "dP_cors_gen": (df["mslp_hpa_CORSICA_N"] - df["mslp_hpa_GENOVA"]).values,
        "dP_sard_gen": (df["mslp_hpa_SARDEGNA_N"] - df["mslp_hpa_GENOVA"]).values,
        "sw_persist_3h": df["gorg_sw235"].rolling(3, min_periods=1).mean().values,
        "sw_persist_6h": df["gorg_sw235"].rolling(6, min_periods=1).mean().values,
        "ar25_ws_m1": ar25_m1.values,
        "ar25_ws_p1": ar25_p1.values,
        "ar25_dws_m1": (df["ar25_ws"] - ar25_m1).values,
        "ar25_dws_p1": (ar25_p1 - df["ar25_ws"]).values,
        "veering_nwp_2h": (df["iconeu_nw305"].shift(-2).fillna(df["iconeu_nw305"]) - df["iconeu_nw305"]).values,
        "post_frontal_precip_6h": df["precip_nwmed_max_1h"].rolling(6, min_periods=1).sum().shift(1).fillna(0.0).values,
        "day_max_dT_ls": df.groupby("date")["dT_land_sea"].transform("max").values,
        "day_max_ar25_ws": df.groupby("date")["ar25_ws"].transform("max").values,
        "obs_gsp_max": np.maximum(0.0, df["wg_obs_max"].values - df["ws_obs_mean"].values),
    }
    df = pd.concat([df, pd.DataFrame(extra_cols, index=df.index)], axis=1)

    # Cast float64 -> float32 where safe to keep parquet compact
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype("float32")
    df.to_parquet(cache_path, index=False)
    return df


def attach_causal_obs_to_hourly(
    df_h: pd.DataFrame,
    sent_30m: pd.DataFrame,
    hourly_full: pd.DataFrame,
    cutoff_h: float | None,
) -> pd.DataFrame:
    """
    Attach strictly causal observation snapshot (<= cutoff_h on the same solar day)
    to every target row in `df_h`, plus causal Obs-NWP innovations evaluated at cutoff_h.
    If `cutoff_h is None` (T_2200 or full sensor outage), all causal obs columns are NaN.
    """
    out = df_h.copy()
    if cutoff_h is None or sent_30m.empty:
        for c in r3cfg.STRATEGIC_CAUSAL_OBS_FEATURES:
            out[c] = np.nan
        return out

    # Strictly causal filter: ONLY readings with hour_float <= cutoff_h
    s = sent_30m[sent_30m["hour_float"] <= cutoff_h + 1e-6].copy()
    if s.empty:
        for c in r3cfg.STRATEGIC_CAUSAL_OBS_FEATURES:
            out[c] = np.nan
        return out

    s = s.sort_values(["date", "hour_float"]).groupby("date", as_index=False).last()
    s["obs_vada_gsp_1h"] = np.maximum(0.0, s["obs_vada_wg_1h"] - s["obs_vada_ws_1h"])

    # Match NWP at the exact cutoff hour (floor/nearest integer hour <= cutoff_h) to compute causal innovations!
    cut_hr_int = int(np.floor(cutoff_h))
    nwp_cut = hourly_full[hourly_full["hour"] == cut_hr_int][
        ["date", "nwp_ws_mean", "nwp_wg_mean", "nwp_u_mean", "nwp_v_mean", "ws10_kn_GORGONA"]
    ].drop_duplicates("date").rename(columns={
        "nwp_ws_mean": "_nwp_ws_cut",
        "nwp_wg_mean": "_nwp_wg_cut",
        "nwp_u_mean": "_nwp_u_cut",
        "nwp_v_mean": "_nwp_v_cut",
        "ws10_kn_GORGONA": "_nwp_gorg_cut",
    })
    s = s.merge(nwp_cut, on="date", how="left")
    s["innov_ws_vada_cut"] = s["obs_vada_ws_1h"] - s["_nwp_ws_cut"]
    s["innov_wg_vada_cut"] = s["obs_vada_wg_1h"] - s["_nwp_wg_cut"]
    s["innov_u_vada_cut"] = s["obs_vada_u_1h"] - s["_nwp_u_cut"]
    s["innov_v_vada_cut"] = s["obs_vada_v_1h"] - s["_nwp_v_cut"]
    s["innov_ws_gorg_cut"] = s["obs_gorg_ws_1h"] - s["_nwp_gorg_cut"]

    keep_cols = ["date"] + [c for c in r3cfg.STRATEGIC_CAUSAL_OBS_FEATURES if c != "obs_lead_hours"]
    s_keep = s[keep_cols]
    out = out.drop(columns=[c for c in r3cfg.STRATEGIC_CAUSAL_OBS_FEATURES if c in out.columns], errors="ignore")
    out = out.merge(s_keep, on="date", how="left")
    out["obs_lead_hours"] = out["hour"].astype(float) - float(cutoff_h)
    return out


def build_r3_15m_panel(hourly_df: pd.DataFrame, use_cache: bool = True) -> pd.DataFrame:
    """
    Build strictly causal 15-minute master panel (06:00..20:00 solar time, 2025-2026)
    for the R3 Nowcaster (+15m .. +240m, including +1h, +2h, +3h).
    Combines:
      - Vada LaMMA 15m observations
      - CFR Gorgona (TOS11000107) & CFR Cecina (TOS11000002) 15m observations
      - Interpolated hourly NWP & synoptic fields
    All trailing features at slot `t` use ONLY readings `<= t` (zero future leakage!).
    """
    cache_path = os.path.join(r3cfg.DATA_LAKE_DIR, "r3_nowcast_15m_2025_2026.parquet")
    if use_cache and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    cfr_dir = os.path.join(r3cfg.DATA_LAKE_DIR, "cfr")
    vada_15 = far.load_vada_obs_15m()
    gorg_w = sload._load_cfr_anemo([
        os.path.join(cfr_dir, "gorgona_anemo_2025.csv"),
        os.path.join(cfr_dir, "gorgona_anemo_2026.csv"),
    ], "gorg")
    gorg_t = sload._load_cfr_termo([
        os.path.join(cfr_dir, "gorgona_termo_2025.csv"),
        os.path.join(cfr_dir, "gorgona_termo_2026.csv"),
    ], "gorg_t_c")
    cec_w = sload._load_cfr_anemo([
        os.path.join(cfr_dir, "cecina_anemo_2025.csv"),
        os.path.join(cfr_dir, "cecina_anemo_2026.csv"),
    ], "cec")
    cec_t = sload._load_cfr_termo([
        os.path.join(cfr_dir, "cecina_termo_2025.csv"),
        os.path.join(cfr_dir, "cecina_termo_2026.csv"),
    ], "cec_t_c")
    live_cec = sload._load_live_sentinels_dec2026()
    if not live_cec.empty:
        max_w = cec_w["dt"].max() if not cec_w.empty else pd.Timestamp("2025-01-01")
        cec_w = pd.concat([cec_w, live_cec[live_cec["dt"] > max_w][["dt", "cec_ws_kn", "cec_wd_deg"]]], ignore_index=True).drop_duplicates("dt").sort_values("dt")
        max_t = cec_t["dt"].max() if not cec_t.empty else pd.Timestamp("2025-01-01")
        cec_t = pd.concat([cec_t, live_cec[live_cec["dt"] > max_t][["dt", "cec_t_c"]]], ignore_index=True).drop_duplicates("dt").sort_values("dt")

    # Full 15m grid across 2025-2026 so trailing lags at 06:00-09:00 have real 03:00-06:00 history
    idx_15 = pd.date_range(f"{t02_cfg.STUDY_START_DATE} 00:00:00", f"{t02_cfg.STUDY_END_DATE} 23:45:00", freq="15min")
    m = pd.DataFrame({"dt": idx_15})
    m["date"] = m["dt"].dt.strftime("%Y-%m-%d")
    m["year"] = m["dt"].dt.year
    m["month"] = m["dt"].dt.month
    m["doy"] = m["dt"].dt.day_of_year
    m["hr_float"] = m["dt"].dt.hour + m["dt"].dt.minute / 60.0
    m["sin_doy"] = np.sin(2.0 * np.pi * m["doy"] / 365.25)
    m["cos_doy"] = np.cos(2.0 * np.pi * m["doy"] / 365.25)

    v_sub = vada_15[["dt", "ws_kn", "wg_kn", "wd_deg", "p_hpa", "rh_pct", "rad_wm2", "u_kn", "v_kn", "ux", "uy"]].rename(columns={
        "ws_kn": "obs_ws_t0", "wg_kn": "obs_wg_t0", "wd_deg": "obs_wd_t0",
        "p_hpa": "obs_p_t0", "rh_pct": "obs_rh_t0", "rad_wm2": "obs_rad_t0",
        "u_kn": "obs_u_t0", "v_kn": "obs_v_t0", "ux": "obs_ux_t0", "uy": "obs_uy_t0",
    })
    m = m.merge(v_sub, on="dt", how="left")
    m = m.merge(gorg_w.rename(columns={"gorg_ws_kn": "gorg_ws_t0", "gorg_wd_deg": "gorg_wd_t0"}), on="dt", how="left")
    m = m.merge(gorg_t, on="dt", how="left")
    m = m.merge(cec_w.rename(columns={"cec_ws_kn": "cec_ws_t0", "cec_wd_deg": "cec_wd_t0"}), on="dt", how="left")
    m = m.merge(cec_t, on="dt", how="left")

    # Fallback gust if live CSV has NaN wg
    m["obs_wg_t0"] = m["obs_wg_t0"].fillna(m["obs_ws_t0"] * 1.25)
    m["obs_gsp_t0"] = np.maximum(0.0, m["obs_wg_t0"] - m["obs_ws_t0"])
    m["obs_sw_t0"] = far.wind_proj_from_dir(m["obs_ws_t0"].values, m["obs_wd_t0"].values, 235.0)
    m["obs_w_t0"] = far.wind_proj_from_dir(m["obs_ws_t0"].values, m["obs_wd_t0"].values, 260.0)
    m["obs_nw_t0"] = far.wind_proj_from_dir(m["obs_ws_t0"].values, m["obs_wd_t0"].values, 305.0)

    # Clear-sky index
    ghi_cs = far.compute_clearsky_ghi_wm2(m["dt"])
    m["obs_csi_t0"] = np.where((ghi_cs >= 80.0) & np.isfinite(m["obs_rad_t0"]), np.clip(m["obs_rad_t0"] / np.maximum(ghi_cs, 1.0), 0.0, 1.3), np.nan)

    # Strictly causal trailing means & deltas (right-closed: slot t uses ONLY <= t)
    m["obs_ws_30m"] = m["obs_ws_t0"].rolling(2, min_periods=1).mean()
    m["obs_ws_1h"] = m["obs_ws_t0"].rolling(4, min_periods=1).mean()
    m["obs_ws_3h"] = m["obs_ws_t0"].rolling(12, min_periods=2).mean()
    m["obs_wg_1h"] = m["obs_wg_t0"].rolling(4, min_periods=1).max()
    m["obs_gsp_1h"] = m["obs_gsp_t0"].rolling(4, min_periods=1).mean()

    m["dws_15m"] = m["obs_ws_t0"] - m["obs_ws_t0"].shift(1)
    m["dws_30m"] = m["obs_ws_t0"] - m["obs_ws_t0"].shift(2)
    m["dws_1h"] = m["obs_ws_t0"] - m["obs_ws_t0"].shift(4)
    m["dws_2h"] = m["obs_ws_t0"] - m["obs_ws_t0"].shift(8)
    m["dws_3h"] = m["obs_ws_t0"] - m["obs_ws_t0"].shift(12)
    m["dsw_1h"] = m["obs_sw_t0"] - m["obs_sw_t0"].shift(4)
    m["dnw_1h"] = m["obs_nw_t0"] - m["obs_nw_t0"].shift(4)
    m["obs_dp1h"] = m["obs_p_t0"] - m["obs_p_t0"].shift(4)
    m["obs_dp3h"] = m["obs_p_t0"] - m["obs_p_t0"].shift(12)

    # Gorgona & Cecina 15m projections (strictly causal)
    g_rad = np.deg2rad(m["gorg_wd_t0"].values)
    m["gorg_ux_t0"] = np.where(np.isfinite(m["gorg_wd_t0"]), -np.sin(g_rad), np.nan)
    m["gorg_uy_t0"] = np.where(np.isfinite(m["gorg_wd_t0"]), -np.cos(g_rad), np.nan)
    m["gorg_sw_t0"] = far.wind_proj_from_dir(m["gorg_ws_t0"].values, m["gorg_wd_t0"].values, 235.0)
    m["gorg_w_t0"] = far.wind_proj_from_dir(m["gorg_ws_t0"].values, m["gorg_wd_t0"].values, 260.0)
    m["gorg_nw_t0"] = far.wind_proj_from_dir(m["gorg_ws_t0"].values, m["gorg_wd_t0"].values, 305.0)
    m["gorg_ws_1h"] = m["gorg_ws_t0"].rolling(4, min_periods=1).mean()
    m["gorg_dws_1h"] = m["gorg_ws_t0"] - m["gorg_ws_t0"].shift(4)
    m["gorg_minus_vada_ws"] = m["gorg_ws_t0"] - m["obs_ws_t0"]
    m["gorg_ratio_vada_ws"] = m["gorg_ws_t0"] / (m["obs_ws_t0"].clip(lower=1.0) + 1.0)

    m["cec_sw_t0"] = far.wind_proj_from_dir(m["cec_ws_t0"].values, m["cec_wd_t0"].values, 235.0)
    m["obs_dT_cec_gorg_t0"] = m["cec_t_c"] - m["gorg_t_c"]

    # Interpolate hourly NWP & synoptic fields onto 15m grid
    nwp_cols = [
        "ar25_ws", "ar25_wg", "ar25_ux", "ar25_uy",
        "icon2i_ws", "icon2i_wg", "icon2i_ux", "icon2i_uy",
        "ws10_vada_nwp", "ws10_kn_GORGONA", "ws10_kn_CORSICA_N",
        "ws925_vada", "sw925_vada", "nw925_vada", "ws850_vada",
        "dP_NS_syn", "dP_EW_syn", "dT_land_sea", "lapse_925_850",
        "post_frontal_precip_6h", "veering_nwp_2h",
        "nwp_ws_mean", "nwp_wg_mean", "nwp_ux_mean", "nwp_uy_mean",
    ]
    h_nwp = hourly_df[["time_solare"] + nwp_cols].drop_duplicates("time_solare").set_index("time_solare").sort_index()
    h_15 = h_nwp.resample("15min").interpolate("time", limit=4).reset_index().rename(columns={"time_solare": "dt"})
    m = m.merge(h_15, on="dt", how="left")

    # Attach 3h regime labels (strictly for training weighting & blind evaluation)
    m["block_id"] = m["dt"].dt.hour // 3
    w_reg = hourly_df[["date", "block_id", "regime", "prev_regime", "next_regime"]].drop_duplicates(["date", "block_id"])
    m = m.merge(w_reg, on=["date", "block_id"], how="left")
    h_reg1 = hourly_df[["time_solare", "regime_1h_smooth"]].drop_duplicates("time_solare").rename(columns={"time_solare": "dt"})
    m["dt_floor_h"] = m["dt"].dt.floor("h")
    m = m.merge(h_reg1.rename(columns={"dt": "dt_floor_h"}), on="dt_floor_h", how="left").drop(columns=["dt_floor_h"])

    # Keep only daytime window 06:00..20:00 (57 slots/day) for compact storage & exact Cloud Run parity
    m_day = m[(m["hr_float"] >= 6.0 - 1e-6) & (m["hr_float"] <= 20.0 + 1e-6)].reset_index(drop=True)
    for c in m_day.columns:
        if m_day[c].dtype == np.float64:
            m_day[c] = m_day[c].astype("float32")
    m_day.to_parquet(cache_path, index=False)
    return m_day

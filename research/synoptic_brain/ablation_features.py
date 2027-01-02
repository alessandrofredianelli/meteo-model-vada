"""
Feature Engineering per Ablazione T03b (Punti Esterni ICON-EU + 2o Modello ECMWF IFS)
======================================================================================
Costruisce le feature aggiuntive orarie (`1h`) e per blocco `3h` (`W0..W7`) mantenendo
CONGELATE al 100% le etichette empiriche T02/T03 (`regime`, `regime_1h_smooth`,
`obs_complete`, `is_thermal_day`) e le osservazioni causali (`sentinels_causal_2025_2026`).

Garanzie:
  - Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`).
  - Zero data leakage: nessuna osservazione tocca le feature NWP; tutte le tendenze
    temporali (`dp3h`, `dp6h`) sono strettamente causali.
  - Gestione esplicita della cadenza nativa `ecmwf_ifs025` (1h o 3h): interpolazione
    lineare sui campi continui (u/v vettoriali, MAI angoli grezzi!) lungo il forecast NWP
    (tutti i passi del giorno D sono noti a 22:00 D-1).
  - Nessun drop silenzioso: ogni colonna scartata per copertura insufficiente viene
    loggata nel catalogo restituito.
"""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np
import pandas as pd

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import config as t02_cfg
import features_and_regimes as far
import ablation_config as acfg


def _pivot_grid(df: pd.DataFrame, col: str, time_index: pd.DatetimeIndex) -> pd.DataFrame:
    if col not in df.columns:
        return pd.DataFrame(index=time_index)
    p = df.pivot(index="time_solare", columns="point_id", values=col).reindex(time_index)
    return p


def _interp_continuous_df(p: pd.DataFrame, limit: int = 3) -> pd.DataFrame:
    """Interpolate 3-hourly forecast cadence smoothly to 1h (strictly within forecast grid)."""
    if p.empty:
        return p
    if p.isna().mean().mean() < 1e-4:
        return p
    return p.interpolate(method="linear", limit=limit, limit_direction="both")


def _interp_wind_uv_df(
    ws_p: pd.DataFrame,
    wd_p: pd.DataFrame,
    limit: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Interpolate meteorological wind strictly in (u, v) vector space, never raw angles."""
    if ws_p.empty or wd_p.empty:
        empty = pd.DataFrame(index=ws_p.index)
        return empty, empty, empty, empty
    rad = np.deg2rad(wd_p)
    u = -ws_p * np.sin(rad)
    v = -ws_p * np.cos(rad)
    u_i = _interp_continuous_df(u, limit=limit)
    v_i = _interp_continuous_df(v, limit=limit)
    ws_i = np.hypot(u_i, v_i)
    wd_i = (np.degrees(np.arctan2(-u_i, -v_i)) + 360.0) % 360.0
    return ws_i, wd_i, u_i, v_i


def _wind_proj_from_uv(u: np.ndarray, v: np.ndarray, ref_from_deg: float) -> np.ndarray:
    """Projection of wind vector (u east, v north) onto wind blowing FROM `ref_from_deg`."""
    rad = np.deg2rad(ref_from_deg)
    # Unit vector of wind blowing FROM ref_from_deg has components (-sin(rad), -cos(rad))
    return u * (-np.sin(rad)) + v * (-np.cos(rad))


def build_external_icon_features(
    base_hourly: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Build hourly & 3h physical features for the 5 candidate external ICON-EU points
    (`ANCONA`, `VENEZIA`, `MENORCA`, `CORSICA_W`, `LIONE`).
    """
    b12 = pd.read_parquet(acfg.ICON_BASE12_PARQUET)
    e5 = pd.read_parquet(acfg.ICON_EXT5_PARQUET)
    both = pd.concat([b12, e5], ignore_index=True)
    both["time_solare"] = pd.to_datetime(both["time_solare"])

    idx = pd.to_datetime(base_hourly["time_solare"]).sort_values()
    t_idx = pd.DatetimeIndex(idx)

    mslp = _pivot_grid(both, "mslp_hpa", t_idx)
    ws10 = _pivot_grid(both, "ws10_kn", t_idx)
    ws925 = _pivot_grid(both, "ws925_kn", t_idx)
    wd925 = _pivot_grid(both, "wd925_deg", t_idx)
    t850 = _pivot_grid(both, "t850_c", t_idx)
    z500 = _pivot_grid(both, "z500_m", t_idx)
    prec = _pivot_grid(both, "precip_mm", t_idx)

    h = pd.DataFrame({"time_solare": t_idx})
    h["date"] = h["time_solare"].dt.strftime("%Y-%m-%d")
    h["block_id"] = h["time_solare"].dt.hour // 3

    # --- 1. ANCONA (Medio Adriatico) ---
    h["dP_ancona_vada"] = (mslp["ANCONA"] - mslp["VADA"]).values
    h["dP_ancona_corsica_n"] = (mslp["ANCONA"] - mslp["CORSICA_N"]).values
    h["t850_diff_ancona_vada"] = (t850["ANCONA"] - t850["VADA"]).values
    h["ws925_ancona"] = ws925["ANCONA"].values
    h["ne925_ancona"] = far.wind_proj_from_dir(ws925["ANCONA"].values, wd925["ANCONA"].values, 55.0)
    h["se925_ancona"] = far.wind_proj_from_dir(ws925["ANCONA"].values, wd925["ANCONA"].values, 155.0)
    h["dp3h_ancona"] = mslp["ANCONA"].diff(3).values

    # --- 2. VENEZIA (Alto Adriatico) ---
    h["dP_venezia_vada"] = (mslp["VENEZIA"] - mslp["VADA"]).values
    h["dP_venezia_corsica_n"] = (mslp["VENEZIA"] - mslp["CORSICA_N"]).values
    h["t850_diff_venezia_vada"] = (t850["VENEZIA"] - t850["VADA"]).values
    h["ws925_venezia"] = ws925["VENEZIA"].values
    h["ne925_venezia"] = far.wind_proj_from_dir(ws925["VENEZIA"].values, wd925["VENEZIA"].values, 55.0)
    h["se925_venezia"] = far.wind_proj_from_dir(ws925["VENEZIA"].values, wd925["VENEZIA"].values, 155.0)
    h["dp3h_venezia"] = mslp["VENEZIA"].diff(3).values

    # --- 3. CORSICA_W (Ajaccio / Sopravvento W) ---
    h["dP_corsica_w_vada"] = (mslp["CORSICA_W"] - mslp["VADA"]).values
    h["dP_corsica_w_corsica_n"] = (mslp["CORSICA_W"] - mslp["CORSICA_N"]).values
    h["ws10_corsica_w"] = ws10["CORSICA_W"].values
    h["ws925_corsica_w"] = ws925["CORSICA_W"].values
    h["sw925_corsica_w"] = far.wind_proj_from_dir(ws925["CORSICA_W"].values, wd925["CORSICA_W"].values, 235.0)
    h["nw925_corsica_w"] = far.wind_proj_from_dir(ws925["CORSICA_W"].values, wd925["CORSICA_W"].values, 305.0)
    h["dp3h_corsica_w"] = mslp["CORSICA_W"].diff(3).values
    h["precip_corsica_w_1h"] = prec["CORSICA_W"].values
    h["precip_corsica_w_3h_roll"] = prec["CORSICA_W"].rolling(3, min_periods=1).sum().values

    # --- 4. MENORCA (Baleari / Far-West Med) ---
    h["dP_menorca_vada"] = (mslp["MENORCA"] - mslp["VADA"]).values
    h["dP_roma_menorca"] = (mslp["ROMA_TIR"] - mslp["MENORCA"]).values
    h["dz500_vada_menorca"] = (z500["VADA"] - z500["MENORCA"]).values
    h["ws925_menorca"] = ws925["MENORCA"].values
    h["sw925_menorca"] = far.wind_proj_from_dir(ws925["MENORCA"].values, wd925["MENORCA"].values, 235.0)
    h["dp3h_menorca"] = mslp["MENORCA"].diff(3).values
    h["precip_menorca_1h"] = prec["MENORCA"].values
    h["precip_menorca_3h_roll"] = prec["MENORCA"].rolling(3, min_periods=1).sum().values

    # --- 5. LIONE (Valle del Rodano / NW) ---
    h["dP_lione_vada"] = (mslp["LIONE"] - mslp["VADA"]).values
    h["dP_lione_genova"] = (mslp["LIONE"] - mslp["GENOVA"]).values
    h["t850_adv_lione"] = (t850["VADA"] - t850["LIONE"]).values
    h["dz500_vada_lione"] = (z500["VADA"] - z500["LIONE"]).values
    h["ws925_lione"] = ws925["LIONE"].values
    h["dp3h_lione"] = mslp["LIONE"].diff(3).values

    # --- 6. Cross-grid & extended basin features ---
    base_ids = [p["id"] for p in t02_cfg.SYNOPTIC_GRID]
    ext_anc_ids = base_ids + ["ANCONA", "MENORCA", "CORSICA_W", "LIONE"]
    ext_ven_ids = base_ids + ["VENEZIA", "MENORCA", "CORSICA_W", "LIONE"]
    upstream_ids = ["LIONE", "MENORCA", "CORSICA_W", "MARSIGLIA", "NIZZA", "GENOVA"]

    h["dP_ancona_corsica_w"] = (mslp["ANCONA"] - mslp["CORSICA_W"]).values
    h["dP_venezia_corsica_w"] = (mslp["VENEZIA"] - mslp["CORSICA_W"]).values
    h["mslp_min_ext_ancona"] = mslp[ext_anc_ids].min(axis=1).values
    h["mslp_grad_ext_ancona"] = (mslp[ext_anc_ids].max(axis=1) - mslp[ext_anc_ids].min(axis=1)).values
    h["mslp_min_ext_venezia"] = mslp[ext_ven_ids].min(axis=1).values
    h["mslp_grad_ext_venezia"] = (mslp[ext_ven_ids].max(axis=1) - mslp[ext_ven_ids].min(axis=1)).values
    h["precip_ext_upstream_1h"] = prec[upstream_ids].max(axis=1).values
    h["precip_ext_upstream_3h_roll"] = prec[upstream_ids].rolling(3, min_periods=1).sum().max(axis=1).values

    # Aggregate cleanly to 3h blocks W0..W7 (mean for state/gradients, sum for 1h precip)
    precip_1h_cols = ["precip_corsica_w_1h", "precip_menorca_1h", "precip_ext_upstream_1h"]
    skip_3h = {"time_solare", "date", "block_id", "precip_corsica_w_3h_roll", "precip_menorca_3h_roll", "precip_ext_upstream_3h_roll"} | set(precip_1h_cols)
    mean_cols = [c for c in h.columns if c not in skip_3h]
    agg_dict = {c: "mean" for c in mean_cols}
    agg_dict.update({c: "sum" for c in precip_1h_cols})
    w3 = h.groupby(["date", "block_id"], as_index=False).agg(agg_dict).rename(columns={
        "precip_corsica_w_1h": "precip_corsica_w_3h",
        "precip_menorca_1h": "precip_menorca_3h",
        "precip_ext_upstream_1h": "precip_ext_upstream_3h",
    })

    meta = {
        "n_ext_hourly_cols": len(h.columns) - 3,
        "n_ext_3h_cols": len(w3.columns) - 2,
        "ext_null_pct_max": round(float(w3.drop(columns=["date", "block_id"]).isna().mean().max() * 100.0), 2),
    }
    return h.drop(columns=["date", "block_id"]), w3, meta


def build_ecmwf_and_spread_features(
    base_hourly: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Build hourly & 3h ECMWF IFS 0.25 synoptic features on the SAME 12pt grid as T02/T03,
    plus inter-model spread (`ICON-EU - ECMWF`) and ensemble consensus features.
    Gracefully handles 3-hourly cadence and logs any unavailable upper-air variables.
    """
    icon_raw = pd.read_parquet(acfg.ICON_BASE12_PARQUET)
    icon_raw["time_solare"] = pd.to_datetime(icon_raw["time_solare"])
    ec_raw = pd.read_parquet(acfg.ECMWF_17PT_PARQUET)
    ec_raw["time_solare"] = pd.to_datetime(ec_raw["time_solare"])

    base12_ids = [p["id"] for p in t02_cfg.SYNOPTIC_GRID]
    ec12 = ec_raw[ec_raw["point_id"].isin(base12_ids)].copy()

    idx = pd.to_datetime(base_hourly["time_solare"]).sort_values()
    t_idx = pd.DatetimeIndex(idx)

    # Audit raw non-null coverage of ECMWF variables
    ec_raw_cov = {}
    for col in ec12.columns:
        if col in ("time_solare", "point_id"):
            continue
        ec_raw_cov[col] = round(float(ec12[col].notna().mean() * 100.0), 2)

    def has_var(col: str) -> bool:
        return (col in ec_raw_cov) and (ec_raw_cov[col] >= 25.0)

    # Pivot ICON-EU 12pt (reference for exact spatial spread)
    ic_mslp = _pivot_grid(icon_raw, "mslp_hpa", t_idx)[base12_ids]
    ic_ws10 = _pivot_grid(icon_raw, "ws10_kn", t_idx)[base12_ids]
    ic_wd10 = _pivot_grid(icon_raw, "wd10_deg", t_idx)[base12_ids]
    ic_ws925 = _pivot_grid(icon_raw, "ws925_kn", t_idx)[base12_ids]
    ic_wd925 = _pivot_grid(icon_raw, "wd925_deg", t_idx)[base12_ids]
    ic_ws850 = _pivot_grid(icon_raw, "ws850_kn", t_idx)[base12_ids]
    ic_wd850 = _pivot_grid(icon_raw, "wd850_deg", t_idx)[base12_ids]

    # Pivot & smoothly interpolate ECMWF IFS 12pt
    ec_mslp = _interp_continuous_df(_pivot_grid(ec12, "mslp_hpa", t_idx)[base12_ids]) if has_var("mslp_hpa") else pd.DataFrame(index=t_idx)
    ec_t2m = _interp_continuous_df(_pivot_grid(ec12, "t2m_c", t_idx)[base12_ids]) if has_var("t2m_c") else pd.DataFrame(index=t_idx)
    ec_cld = _interp_continuous_df(_pivot_grid(ec12, "cloud_pct", t_idx)[base12_ids]) if has_var("cloud_pct") else pd.DataFrame(index=t_idx)
    ec_rad = _interp_continuous_df(_pivot_grid(ec12, "rad_wm2", t_idx)[base12_ids]) if has_var("rad_wm2") else pd.DataFrame(index=t_idx)
    ec_cape = _interp_continuous_df(_pivot_grid(ec12, "cape_jkg", t_idx)[base12_ids]) if has_var("cape_jkg") else pd.DataFrame(index=t_idx)
    ec_prec = _pivot_grid(ec12, "precip_mm", t_idx)[base12_ids] if has_var("precip_mm") else pd.DataFrame(index=t_idx)

    ec_ws10, ec_wd10, ec_u10, ec_v10 = (
        _interp_wind_uv_df(_pivot_grid(ec12, "ws10_kn", t_idx)[base12_ids], _pivot_grid(ec12, "wd10_deg", t_idx)[base12_ids])
        if (has_var("ws10_kn") and has_var("wd10_deg"))
        else (pd.DataFrame(index=t_idx),) * 4
    )
    ec_ws925, ec_wd925, ec_u925, ec_v925 = (
        _interp_wind_uv_df(_pivot_grid(ec12, "ws925_kn", t_idx)[base12_ids], _pivot_grid(ec12, "wd925_deg", t_idx)[base12_ids])
        if (has_var("ws925_kn") and has_var("wd925_deg"))
        else (pd.DataFrame(index=t_idx),) * 4
    )
    ec_ws850, ec_wd850, ec_u850, ec_v850 = (
        _interp_wind_uv_df(_pivot_grid(ec12, "ws850_kn", t_idx)[base12_ids], _pivot_grid(ec12, "wd850_deg", t_idx)[base12_ids])
        if (has_var("ws850_kn") and has_var("wd850_deg"))
        else (pd.DataFrame(index=t_idx),) * 4
    )
    ec_t925 = _interp_continuous_df(_pivot_grid(ec12, "t925_c", t_idx)[base12_ids]) if has_var("t925_c") else pd.DataFrame(index=t_idx)
    ec_t850 = _interp_continuous_df(_pivot_grid(ec12, "t850_c", t_idx)[base12_ids]) if has_var("t850_c") else pd.DataFrame(index=t_idx)
    ec_z500 = _interp_continuous_df(_pivot_grid(ec12, "z500_m", t_idx)[base12_ids]) if has_var("z500_m") else pd.DataFrame(index=t_idx)

    # Align base_hourly onto t_idx
    bh = base_hourly.set_index("time_solare").reindex(t_idx)

    h = pd.DataFrame({"time_solare": t_idx})
    h["date"] = h["time_solare"].dt.strftime("%Y-%m-%d")
    h["block_id"] = h["time_solare"].dt.hour // 3

    # --- 1. ECMWF Thermal / Cloud ---
    if not ec_t2m.empty:
        h["ec_dT_land_sea"] = (ec_t2m["INLAND_TOS"] - ec_t2m["GORGONA"]).values
        h["spr_dT_land_sea"] = bh["dT_land_sea"].values - h["ec_dT_land_sea"].values
    if not ec_cld.empty:
        h["ec_cloud_vada_pct"] = ec_cld["VADA"].values
        h["spr_cloud_vada_pct"] = bh["cloud_vada_pct"].values - h["ec_cloud_vada_pct"].values
    if not ec_rad.empty:
        ghi_cs = bh["ghi_clearsky_wm2"].values
        h["ec_csi_nwp"] = np.where(ghi_cs >= 80.0, np.clip(ec_rad["VADA"].values / np.maximum(ghi_cs, 1.0), 0.0, 1.3), np.nan)

    # --- 2. ECMWF Baric Gradients & Spread ---
    if not ec_mslp.empty:
        h["ec_mslp_vada"] = ec_mslp["VADA"].values
        h["ec_mslp_min_grid"] = ec_mslp.min(axis=1).values
        h["ec_mslp_grad_mag"] = (ec_mslp.max(axis=1) - ec_mslp.min(axis=1)).values
        h["ec_dP_NS_syn"] = (ec_mslp["MILANO"] - ec_mslp["SARDEGNA_N"]).values
        h["ec_dP_NS_lig"] = (ec_mslp["GENOVA"] - ec_mslp["ELBA_S"]).values
        h["ec_dP_EW_syn"] = (ec_mslp["BOLOGNA"] - ec_mslp["MARSIGLIA"]).values
        h["ec_dP_padana_tir"] = (0.5 * (ec_mslp["MILANO"] + ec_mslp["BOLOGNA"]) - ec_mslp["VADA"]).values
        h["ec_dP_nw_se"] = (ec_mslp["MARSIGLIA"] - ec_mslp["ROMA_TIR"]).values
        h["ec_dp3h_vada"] = ec_mslp["VADA"].diff(3).values
        h["ec_dp6h_vada"] = ec_mslp["VADA"].diff(6).values

        h["spr_mslp_vada"] = bh["mslp_vada"].values - h["ec_mslp_vada"].values
        h["spr_mslp_min_grid"] = bh["mslp_min_grid"].values - h["ec_mslp_min_grid"].values
        h["spr_dP_NS_syn"] = bh["dP_NS_syn"].values - h["ec_dP_NS_syn"].values
        h["spr_dP_EW_syn"] = bh["dP_EW_syn"].values - h["ec_dP_EW_syn"].values
        h["spr_dP_padana_tir"] = bh["dP_padana_tir"].values - h["ec_dP_padana_tir"].values
        h["spr_dP_nw_se"] = bh["dP_nw_se"].values - h["ec_dP_nw_se"].values
        h["spr_dp3h_vada"] = bh["dp3h_vada_nwp"].values - h["ec_dp3h_vada"].values
        # Spatial RMS difference of MSLP across all 12 points
        diff_mat = (ic_mslp.values - ec_mslp.values)
        h["spr_mslp_rmse_12pt"] = np.sqrt(np.nanmean(diff_mat ** 2, axis=1))

        h["ens_dP_NS_syn"] = 0.5 * (bh["dP_NS_syn"].values + h["ec_dP_NS_syn"].values)
        h["ens_dP_EW_syn"] = 0.5 * (bh["dP_EW_syn"].values + h["ec_dP_EW_syn"].values)
        h["ens_dP_padana_tir"] = 0.5 * (bh["dP_padana_tir"].values + h["ec_dP_padana_tir"].values)
        h["ens_dP_nw_se"] = 0.5 * (bh["dP_nw_se"].values + h["ec_dP_nw_se"].values)

    # --- 3. ECMWF 10m Wind & Spread ---
    if not ec_ws10.empty:
        ic_u10_v, ic_v10_v = far.wind_uv_from_ws_wd(ic_ws10["VADA"].values, ic_wd10["VADA"].values)
        ic_nw10 = _wind_proj_from_uv(ic_u10_v, ic_v10_v, 305.0)
        ic_ne10 = _wind_proj_from_uv(ic_u10_v, ic_v10_v, 55.0)
        ic_sw10 = _wind_proj_from_uv(ic_u10_v, ic_v10_v, 235.0)
        ic_se10 = _wind_proj_from_uv(ic_u10_v, ic_v10_v, 155.0)

        h["ec_ws10_vada"] = ec_ws10["VADA"].values
        h["ec_nw10_vada"] = _wind_proj_from_uv(ec_u10["VADA"].values, ec_v10["VADA"].values, 305.0)
        h["ec_ne10_vada"] = _wind_proj_from_uv(ec_u10["VADA"].values, ec_v10["VADA"].values, 55.0)
        h["ec_sw10_vada"] = _wind_proj_from_uv(ec_u10["VADA"].values, ec_v10["VADA"].values, 235.0)
        h["ec_se10_vada"] = _wind_proj_from_uv(ec_u10["VADA"].values, ec_v10["VADA"].values, 155.0)
        h["ec_ws10_gorgona"] = ec_ws10["GORGONA"].values
        h["ec_ws10_corsica"] = ec_ws10["CORSICA_N"].values
        h["ec_ws10_elba"] = ec_ws10["ELBA_S"].values

        h["spr_ws10_vada"] = ic_ws10["VADA"].values - h["ec_ws10_vada"].values
        h["spr_wd10_vada_abs"] = far.angular_diff_deg(ic_wd10["VADA"].values, ec_wd10["VADA"].values)
        h["spr_ws10_gorgona"] = ic_ws10["GORGONA"].values - h["ec_ws10_gorgona"].values
        h["spr_ws10_corsica"] = ic_ws10["CORSICA_N"].values - h["ec_ws10_corsica"].values

        h["ens_ws10_vada"] = 0.5 * (ic_ws10["VADA"].values + h["ec_ws10_vada"].values)
        h["ens_nw10_vada"] = 0.5 * (ic_nw10 + h["ec_nw10_vada"].values)
        h["ens_ne10_vada"] = 0.5 * (ic_ne10 + h["ec_ne10_vada"].values)
        h["ens_sw10_vada"] = 0.5 * (ic_sw10 + h["ec_sw10_vada"].values)
        h["ens_se10_vada"] = 0.5 * (ic_se10 + h["ec_se10_vada"].values)

    # --- 4. ECMWF 925 hPa & 850 hPa Wind + Thermal ---
    if not ec_ws925.empty:
        h["ec_ws925_vada"] = ec_ws925["VADA"].values
        h["ec_nw925_vada"] = _wind_proj_from_uv(ec_u925["VADA"].values, ec_v925["VADA"].values, 305.0)
        h["ec_ne925_vada"] = _wind_proj_from_uv(ec_u925["VADA"].values, ec_v925["VADA"].values, 55.0)
        h["ec_sw925_vada"] = _wind_proj_from_uv(ec_u925["VADA"].values, ec_v925["VADA"].values, 235.0)
        h["ec_se925_vada"] = _wind_proj_from_uv(ec_u925["VADA"].values, ec_v925["VADA"].values, 155.0)
        h["spr_nw925_vada"] = bh["nw925_vada"].values - h["ec_nw925_vada"].values
        h["spr_ne925_vada"] = bh["ne925_vada"].values - h["ec_ne925_vada"].values
        h["spr_sw925_vada"] = bh["sw925_vada"].values - h["ec_sw925_vada"].values
        h["spr_se925_vada"] = bh["se925_vada"].values - h["ec_se925_vada"].values
        h["spr_wd925_vada_abs"] = far.angular_diff_deg(ic_wd925["VADA"].values, ec_wd925["VADA"].values)

    if not ec_ws850.empty:
        h["ec_ws850_vada"] = ec_ws850["VADA"].values
        h["ec_nw850_vada"] = _wind_proj_from_uv(ec_u850["VADA"].values, ec_v850["VADA"].values, 305.0)
        h["ec_ne850_vada"] = _wind_proj_from_uv(ec_u850["VADA"].values, ec_v850["VADA"].values, 55.0)
        h["ec_sw850_vada"] = _wind_proj_from_uv(ec_u850["VADA"].values, ec_v850["VADA"].values, 235.0)
        h["ec_se850_vada"] = _wind_proj_from_uv(ec_u850["VADA"].values, ec_v850["VADA"].values, 155.0)
        h["spr_ws850_vada"] = bh["ws850_vada"].values - h["ec_ws850_vada"].values
        h["spr_nw850_vada"] = bh["nw850_vada"].values - h["ec_nw850_vada"].values
        h["spr_ne850_vada"] = bh["ne850_vada"].values - h["ec_ne850_vada"].values
        h["spr_sw850_vada"] = bh["sw850_vada"].values - h["ec_sw850_vada"].values
        h["spr_wd850_vada_abs"] = far.angular_diff_deg(ic_wd850["VADA"].values, ec_wd850["VADA"].values)

    if not ec_t850.empty:
        h["ec_t850_vada"] = ec_t850["VADA"].values
        h["spr_t850_vada"] = bh["t850_vada"].values - h["ec_t850_vada"].values
        if not ec_t925.empty:
            h["ec_lapse_925_850"] = (ec_t925["VADA"] - ec_t850["VADA"]).values

    if not ec_z500.empty:
        h["ec_z500_vada"] = ec_z500["VADA"].values
        h["ec_dz500_NS"] = (ec_z500["MILANO"] - ec_z500["SARDEGNA_N"]).values
        h["ec_dz500_EW"] = (ec_z500["BOLOGNA"] - ec_z500["MARSIGLIA"]).values
        h["ec_z500_trough"] = (ec_z500["VADA"] - 0.5 * (ec_z500["MARSIGLIA"] + ec_z500["BOLOGNA"])).values
        h["spr_z500_vada"] = bh["z500_vada"].values - h["ec_z500_vada"].values
        h["spr_z500_trough"] = bh["z500_trough"].values - h["ec_z500_trough"].values

    # --- 5. ECMWF Precip & CAPE (handles both 1h and 3h native cadence cleanly) ---
    corridor_pts = ["NIZZA", "GENOVA", "GORGONA", "VADA", "CORSICA_N", "INLAND_TOS"]
    if not ec_prec.empty:
        p_v_raw = ec_prec["VADA"].fillna(0.0)
        p_c_raw = ec_prec[corridor_pts].fillna(0.0)
        h["ec_precip_vada_step"] = p_v_raw.values
        h["ec_precip_nwmed_step"] = p_c_raw.max(axis=1).values
        # 3h rolling accumulation matches both 1h (sum of 3 hourly slots) and 3h (1 non-zero slot in 3h)
        h["ec_precip_vada_3h_roll"] = p_v_raw.rolling(3, min_periods=1).sum().values
        h["ec_precip_nwmed_max_3h_roll"] = p_c_raw.rolling(3, min_periods=1).sum().max(axis=1).values
        h["spr_precip_vada_3h_roll"] = bh["precip_vada_3h_roll"].values - h["ec_precip_vada_3h_roll"].values
        h["spr_precip_nwmed_3h_roll"] = bh["precip_nwmed_3h_roll"].values - h["ec_precip_nwmed_max_3h_roll"].values
        h["ens_precip_nwmed_3h_mean_roll"] = 0.5 * (bh["precip_nwmed_3h_roll"].values + h["ec_precip_nwmed_max_3h_roll"].values)
        h["ens_precip_nwmed_3h_max_roll"] = np.maximum(bh["precip_nwmed_3h_roll"].values, h["ec_precip_nwmed_max_3h_roll"].values)

    if not ec_cape.empty:
        h["ec_cape_nwmed_max"] = ec_cape[corridor_pts].max(axis=1).values

    # Aggregate to 3h blocks W0..W7
    step_cols = [c for c in ("ec_precip_vada_step", "ec_precip_nwmed_step") if c in h.columns]
    roll_only = {c for c in h.columns if c.endswith("_roll")}
    max_cols = [c for c in ("ec_cape_nwmed_max",) if c in h.columns]
    skip_3h = {"time_solare", "date", "block_id"} | set(step_cols) | roll_only | set(max_cols)
    mean_cols = [c for c in h.columns if c not in skip_3h]

    agg_dict = {c: "mean" for c in mean_cols}
    for c in step_cols:
        agg_dict[c] = "sum"
    for c in max_cols:
        agg_dict[c] = "max"

    w3 = h.groupby(["date", "block_id"], as_index=False).agg(agg_dict).rename(columns={
        "ec_precip_vada_step": "ec_precip_vada_3h",
        "ec_precip_nwmed_step": "ec_precip_nwmed_max_3h",
    })

    # Recompute exact 3h precip spreads & consensus against frozen T02 3h sums
    if "ec_precip_vada_3h" in w3.columns:
        base_p3 = base_hourly.groupby(["date", "block_id"], as_index=False).agg(
            _ic_pv3=("precip_vada_1h", "sum"),
            _ic_pn3=("precip_nwmed_max_1h", "sum"),
        )
        w3 = w3.merge(base_p3, on=["date", "block_id"], how="left")
        w3["spr_precip_vada_3h"] = w3["_ic_pv3"] - w3["ec_precip_vada_3h"]
        w3["spr_precip_nwmed_3h"] = w3["_ic_pn3"] - w3["ec_precip_nwmed_max_3h"]
        w3["ens_precip_nwmed_3h_mean"] = 0.5 * (w3["_ic_pn3"] + w3["ec_precip_nwmed_max_3h"])
        w3["ens_precip_nwmed_3h_max"] = np.maximum(w3["_ic_pn3"], w3["ec_precip_nwmed_max_3h"])
        w3 = w3.drop(columns=["_ic_pv3", "_ic_pn3"])

    # Daily ECMWF NWP context (strictly forecast-only, known at 22:00 D-1)
    day_m = w3["block_id"].isin(t02_cfg.DAYTIME_BLOCKS)
    pm_m = w3["block_id"].isin([4, 5])
    am_m = w3["block_id"].isin([2, 3])

    nw_col = "ec_nw925_vada" if "ec_nw925_vada" in w3.columns else ("ec_nw850_vada" if "ec_nw850_vada" in w3.columns else "ec_nw10_vada")
    sw_col = "ec_sw925_vada" if "ec_sw925_vada" in w3.columns else ("ec_sw850_vada" if "ec_sw850_vada" in w3.columns else "ec_sw10_vada")
    ne_col = "ec_ne925_vada" if "ec_ne925_vada" in w3.columns else ("ec_ne850_vada" if "ec_ne850_vada" in w3.columns else "ec_ne10_vada")

    day_agg_dict = {}
    if "ec_mslp_min_grid" in w3.columns:
        day_agg_dict["ec_day_min_mslp_grid"] = ("ec_mslp_min_grid", "min")
    if "ec_precip_nwmed_max_3h" in w3.columns:
        day_agg_dict["ec_day_max_precip_nwmed_3h"] = ("ec_precip_nwmed_max_3h", "max")
    if day_agg_dict:
        d_agg = w3[day_m].groupby("date", as_index=False).agg(**day_agg_dict)
        w3 = w3.merge(d_agg, on="date", how="left")
        h = h.merge(d_agg, on="date", how="left")

    if nw_col in w3.columns and sw_col in w3.columns:
        pm_agg = w3[pm_m].groupby("date", as_index=False).agg(
            ec_day_pm_nw_vada=(nw_col, "mean"),
            ec_day_pm_sw_vada=(sw_col, "mean"),
        )
        w3 = w3.merge(pm_agg, on="date", how="left")
        h = h.merge(pm_agg, on="date", how="left")
    if ne_col in w3.columns:
        am_agg = w3[am_m].groupby("date", as_index=False).agg(
            ec_day_am_ne_vada=(ne_col, "mean"),
        )
        w3 = w3.merge(am_agg, on="date", how="left")
        h = h.merge(am_agg, on="date", how="left")

    # Drop raw intermediate step cols from hourly
    h_out = h.drop(columns=[c for c in ("date", "block_id", "ec_precip_vada_step", "ec_precip_nwmed_step") if c in h.columns])

    # Explicit coverage audit (never drop silently!)
    cov_3h = {c: round(float(w3[c].notna().mean() * 100.0), 2) for c in w3.columns if c not in ("date", "block_id")}
    dropped_3h = [c for c, pct in cov_3h.items() if pct < 50.0]
    if dropped_3h:
        w3 = w3.drop(columns=dropped_3h)
        h_out = h_out.drop(columns=[c for c in dropped_3h if c in h_out.columns])

    meta = {
        "ecmwf_raw_var_coverage_pct": ec_raw_cov,
        "ecmwf_3h_features_available": sorted([c for c in w3.columns if c not in ("date", "block_id")]),
        "ecmwf_3h_features_dropped_low_cov": dropped_3h,
        "ecmwf_daily_wind_level_used": {"nw": nw_col, "sw": sw_col, "ne": ne_col},
    }
    return h_out, w3, meta


def build_master_ablation_panels() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Merge frozen T02 baseline hourly & 3h panels with Exp A (external ICON-EU) and
    Exp B (ECMWF IFS + spread) features. Ground-truth labels remain 100% untouched.
    """
    base_h = pd.read_parquet(os.path.join(t02_cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    base_w = pd.read_parquet(os.path.join(t02_cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    base_h["time_solare"] = pd.to_datetime(base_h["time_solare"])

    ext_h, ext_w, ext_meta = build_external_icon_features(base_h)
    ec_h, ec_w, ec_meta = build_ecmwf_and_spread_features(base_h)

    master_h = base_h.merge(ext_h, on="time_solare", how="left").merge(ec_h, on="time_solare", how="left")
    master_w = base_w.merge(ext_w, on=["date", "block_id"], how="left").merge(ec_w, on=["date", "block_id"], how="left")

    # Sanity assertion: row counts and labels strictly unchanged!
    assert len(master_h) == len(base_h), "Hourly panel row count changed!"
    assert len(master_w) == len(base_w), "3h panel row count changed!"
    assert (master_w["regime"].values == base_w["regime"].values).all(), "3h labels mutated!"
    assert (master_h["regime_1h_smooth"].values == base_h["regime_1h_smooth"].values).all(), "1h labels mutated!"

    catalog = {
        "external_icon_meta": ext_meta,
        "ecmwf_meta": ec_meta,
        "available_3h_cols": set(master_w.columns),
        "available_1h_cols": set(master_h.columns),
    }
    return master_h, master_w, catalog

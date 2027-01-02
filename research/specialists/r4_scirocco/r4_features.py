"""
Feature Engineering Causale & Fisica R4 (Scirocco / Ostro) — Task T06
=====================================================================
Riusa interamente i pannelli di `research/synoptic_brain/` (`T02`/`T03`) e la griglia
12 punti NW-Med `icon_eu` (0 chiamate API extra) + NWP locali `AROME 2.5km` / `ICON-2I`
+ sentinelle causali Vada LaMMA 3950, CFR Cecina (sopravvento SSE) e CFR Gorgona (offshore).

Garanzie strutturali:
  - Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`).
  - Causalita stretta: ogni snapshot osservativo a `cutoff_h` usa SOLO osservazioni `<= cutoff_h`.
  - Tolleranza NaN: gestione nativa di `ICON-2I`/`AR25` mancanti o blackout sensori live.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any

import numpy as np
import pandas as pd

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

import r4_config as cfg

if cfg.SYNOPTIC_BRAIN_DIR not in sys.path:
    sys.path.insert(0, cfg.SYNOPTIC_BRAIN_DIR)

import features_and_regimes as far
import central_brain_router as cbr


# ---------------------------------------------------------------------------
# 1. Helper Geometrici / Circolari
# ---------------------------------------------------------------------------
def angular_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal unsigned circular angle difference in [0, 180] deg."""
    return np.abs((np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0)


def signed_angle_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed circular difference (a - b) wrapped into [-180, +180) deg."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def uv_to_wd_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Convert meteorological (u east, v north) components -> FROM direction [0, 360)."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return np.where(
        np.isfinite(u) & np.isfinite(v),
        (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0,
        np.nan,
    )


def wind_proj_axis(ws: np.ndarray, wd_deg: np.ndarray, axis_from_deg: float) -> np.ndarray:
    """Signed wind projection along wind FROM `axis_from_deg`."""
    return np.asarray(ws, dtype=float) * np.cos(np.deg2rad(np.asarray(wd_deg, dtype=float) - axis_from_deg))


# ---------------------------------------------------------------------------
# 2. Estrazione Fisica Meridionale R4 dalla Griglia 12pt NW-Med (`icon_eu`)
# ---------------------------------------------------------------------------
def extract_southern_fetch_features(syn_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Extract R4-specific southern fetch, Piombino channel channeling, promontory deflection,
    and Tyrrhenian baric gradient features from the existing 12-point NW-Med `icon_eu` grid.
    Zero extra API calls compared to T02/T03!
    """
    syn = syn_raw.copy()
    syn["time_solare"] = pd.to_datetime(syn["time_solare"])

    def piv(col: str) -> pd.DataFrame:
        return syn.pivot(index="time_solare", columns="point_id", values=col).sort_index()

    mslp = piv("mslp_hpa")
    ws10 = piv("ws10_kn")
    wd10 = piv("wd10_deg")
    wg10 = piv("wg10_kn")
    ws925 = piv("ws925_kn")
    wd925 = piv("wd925_deg")
    prec = piv("precip_mm")

    idx = mslp.index
    out = pd.DataFrame({"time_solare": idx})

    se_ax = cfg.R4_PHYSICS["se_axis_deg"]  # 150 deg
    s_ax = cfg.R4_PHYSICS["s_axis_deg"]    # 180 deg

    # Vada 10m icon_eu components & 1h ramps
    u_v, v_v = far.wind_uv_from_ws_wd(ws10["VADA"].values, wd10["VADA"].values)
    out["u10_vada_nwp"] = u_v
    out["v10_vada_nwp"] = v_v
    out["se10_vada_nwp"] = wind_proj_axis(ws10["VADA"].values, wd10["VADA"].values, se_ax)
    out["s10_vada_nwp"] = wind_proj_axis(ws10["VADA"].values, wd10["VADA"].values, s_ax)
    out["gspread_iconeu"] = np.maximum(0.0, wg10["VADA"].values - ws10["VADA"].values)
    out["dws_m1_iconeu"] = ws10["VADA"].diff(1).fillna(0.0).values
    out["dws_p1_iconeu"] = (ws10["VADA"].shift(-1) - ws10["VADA"]).fillna(0.0).values

    # ELBA_S (Canale di Piombino / Sud Elba — nodo chiave R4)
    u_e, v_e = far.wind_uv_from_ws_wd(ws10["ELBA_S"].values, wd10["ELBA_S"].values)
    out["wg10_elba_nwp"] = wg10["ELBA_S"].values
    out["u10_elba_nwp"] = u_e
    out["v10_elba_nwp"] = v_e
    out["se10_elba_nwp"] = wind_proj_axis(ws10["ELBA_S"].values, wd10["ELBA_S"].values, se_ax)
    out["s10_elba_nwp"] = wind_proj_axis(ws10["ELBA_S"].values, wd10["ELBA_S"].values, s_ax)
    out["ws925_elba_nwp"] = ws925["ELBA_S"].values
    out["se925_elba_nwp"] = wind_proj_axis(ws925["ELBA_S"].values, wd925["ELBA_S"].values, se_ax)
    out["dp3h_elba_nwp"] = mslp["ELBA_S"].diff(3).values
    out["precip_elba_3h"] = prec["ELBA_S"].rolling(3, min_periods=1).sum().values

    # ROMA_TIR (Polo SE Medio Tirreno)
    out["ws10_roma_nwp"] = ws10["ROMA_TIR"].values
    out["se10_roma_nwp"] = wind_proj_axis(ws10["ROMA_TIR"].values, wd10["ROMA_TIR"].values, se_ax)
    out["ws925_roma_nwp"] = ws925["ROMA_TIR"].values
    out["dp3h_roma_nwp"] = mslp["ROMA_TIR"].diff(3).values

    # SARDEGNA_N (Polo S Tirreno — Ostro)
    out["ws10_sard_nwp"] = ws10["SARDEGNA_N"].values
    out["s10_sard_nwp"] = wind_proj_axis(ws10["SARDEGNA_N"].values, wd10["SARDEGNA_N"].values, s_ax)
    out["ws925_sard_nwp"] = ws925["SARDEGNA_N"].values
    out["dp3h_sard_nwp"] = mslp["SARDEGNA_N"].diff(3).values

    # CORSICA_N & GORGONA (fianco occidentale del canale & offshore)
    out["se10_corsica_nwp"] = wind_proj_axis(ws10["CORSICA_N"].values, wd10["CORSICA_N"].values, se_ax)
    out["s10_corsica_nwp"] = wind_proj_axis(ws10["CORSICA_N"].values, wd10["CORSICA_N"].values, s_ax)
    out["se10_gorgona_nwp"] = wind_proj_axis(ws10["GORGONA"].values, wd10["GORGONA"].values, se_ax)
    out["s10_gorgona_nwp"] = wind_proj_axis(ws10["GORGONA"].values, wd10["GORGONA"].values, s_ax)

    # Effetto Canale di Piombino / Promontorio (accelerazione e deflessione angolare)
    out["elba_minus_vada_ws"] = (ws10["ELBA_S"] - ws10["VADA"]).values
    out["piombino_accel_ratio"] = (ws10["ELBA_S"] / (ws10["VADA"] + 1.0)).values
    out["piombino_dir_deflection_deg"] = signed_angle_diff_deg(wd10["ELBA_S"].values, wd10["VADA"].values)
    out["elba_minus_gorg_ws"] = (ws10["ELBA_S"] - ws10["GORGONA"]).values
    out["roma_minus_vada_ws"] = (ws10["ROMA_TIR"] - ws10["VADA"]).values

    # Gradienti barici specifici del corridoio meridionale R4 (hPa)
    out["dP_roma_vada"] = (mslp["ROMA_TIR"] - mslp["VADA"]).values
    out["dP_elba_vada"] = (mslp["ELBA_S"] - mslp["VADA"]).values
    out["dP_sard_vada"] = (mslp["SARDEGNA_N"] - mslp["VADA"]).values
    out["dP_elba_corsica"] = (mslp["ELBA_S"] - mslp["CORSICA_N"]).values
    out["dP_vada_genova"] = (mslp["VADA"] - mslp["GENOVA"]).values

    # Proiezione Ostro (S 180 deg) a 925 hPa su Vada
    out["s925_vada"] = wind_proj_axis(ws925["VADA"].values, wd925["VADA"].values, s_ax)

    return out


# ---------------------------------------------------------------------------
# 3. Fusione Multi-NWP Locale su Vada (AROME 2.5km + ICON-2I + ICON-EU)
# ---------------------------------------------------------------------------
def load_local_nwp_vada(csv_path: str | None = None) -> pd.DataFrame:
    """Load local high-res NWP (`AROME 2.5km`, `ICON-2I 2.2km`) on Vada in knots (Etc/GMT-1)."""
    path = csv_path or os.path.join(cfg.DATA_LAKE_DIR, "NWP_ICON2I_AROME_VADA.csv")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["time_solare"])
    nwp = pd.read_csv(path)
    nwp["time_solare"] = pd.to_datetime(nwp["time_solare"])
    nwp = nwp.drop_duplicates("time_solare").sort_values("time_solare").reset_index(drop=True)

    se_ax = cfg.R4_PHYSICS["se_axis_deg"]
    s_ax = cfg.R4_PHYSICS["s_axis_deg"]

    out = pd.DataFrame({"time_solare": nwp["time_solare"]})
    for tag, suf in [("ar25", "meteofrance_arome_france"), ("icon2i", "italia_meteo_arpae_icon_2i")]:
        c_ws = f"wind_speed_10m_{suf}"
        c_wd = f"wind_direction_10m_{suf}"
        c_wg = f"wind_gusts_10m_{suf}"
        ws = pd.to_numeric(nwp[c_ws], errors="coerce") if c_ws in nwp.columns else pd.Series(np.nan, index=nwp.index)
        wd = pd.to_numeric(nwp[c_wd], errors="coerce") if c_wd in nwp.columns else pd.Series(np.nan, index=nwp.index)
        wg = pd.to_numeric(nwp[c_wg], errors="coerce") if c_wg in nwp.columns else pd.Series(np.nan, index=nwp.index)
        u, v = far.wind_uv_from_ws_wd(ws.values, wd.values)
        out[f"ws_{tag}"] = ws.values
        out[f"wd_{tag}"] = wd.values
        out[f"wg_{tag}"] = wg.values
        out[f"gspread_{tag}"] = np.maximum(0.0, wg.values - ws.values)
        out[f"u_{tag}"] = u
        out[f"v_{tag}"] = v
        out[f"se_{tag}"] = wind_proj_axis(ws.values, wd.values, se_ax)
        out[f"s_{tag}"] = wind_proj_axis(ws.values, wd.values, s_ax)
        if tag == "ar25":
            out["dws_m1_ar25"] = ws.diff(1).fillna(0.0).values
            out["dws_p1_ar25"] = (ws.shift(-1) - ws).fillna(0.0).values
    return out


def compute_nwp_anchors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute NaN-aware multi-NWP physical anchors (`ws_anchor`, `wg_anchor`, `u_anchor`,
    `v_anchor`, `wd_anchor`, inter-model spread) so the specialist works seamlessly
    with all 3 models (AR25 + ICON-2I + ICON-EU) AND degrades cleanly if AR25 or ICON-2I
    is temporarily absent (e.g., Q1 2025 or live API outage).
    """
    d = df.copy()
    w_cfg = cfg.R4_PHYSICS["nwp_anchor_weights"]
    sc_eu = cfg.R4_PHYSICS["icon_eu_ws_scale_r4"]
    sc_2i = cfg.R4_PHYSICS["icon2i_ws_scale_r4"]
    sc_eu_g = cfg.R4_PHYSICS["icon_eu_wg_scale_r4"]

    ws_ar = d["ws_ar25"].values.astype(float)
    ws_2i = d["ws_icon2i"].values.astype(float) * sc_2i
    ws_eu = d["ws10_vada_nwp"].values.astype(float) * sc_eu

    wg_ar = d["wg_ar25"].values.astype(float)
    wg_2i = d["wg_icon2i"].values.astype(float)
    wg_eu = d["wg10_vada_nwp"].values.astype(float) * sc_eu_g

    u_ar, v_ar = d["u_ar25"].values.astype(float), d["v_ar25"].values.astype(float)
    u_2i, v_2i = d["u_icon2i"].values.astype(float) * sc_2i, d["v_icon2i"].values.astype(float) * sc_2i
    u_eu, v_eu = d["u10_vada_nwp"].values.astype(float) * sc_eu, d["v10_vada_nwp"].values.astype(float) * sc_eu

    def _wavg(arrs: list[np.ndarray], weights: list[float]) -> np.ndarray:
        num = np.zeros(len(d), dtype=float)
        den = np.zeros(len(d), dtype=float)
        for arr, wt in zip(arrs, weights):
            ok = np.isfinite(arr)
            num += np.where(ok, arr * wt, 0.0)
            den += np.where(ok, wt, 0.0)
        return np.where(den > 1e-9, num / den, np.nan)

    ws_weights = [w_cfg["ar25"], w_cfg["icon2i"], w_cfg["icon_eu_scaled"]]
    d["ws_anchor"] = _wavg([ws_ar, ws_2i, ws_eu], ws_weights)
    d["wg_anchor"] = np.maximum(d["ws_anchor"].values + 0.5, _wavg([wg_ar, wg_2i, wg_eu], ws_weights))
    d["gspread_anchor"] = np.maximum(0.5, d["wg_anchor"].values - d["ws_anchor"].values)
    d["u_anchor"] = _wavg([u_ar, u_2i, u_eu], ws_weights)
    d["v_anchor"] = _wavg([v_ar, v_2i, v_eu], ws_weights)
    d["wd_anchor"] = uv_to_wd_deg(d["u_anchor"].values, d["v_anchor"].values)
    d["wd_anchor_sin"] = np.sin(np.deg2rad(d["wd_anchor"].values))
    d["wd_anchor_cos"] = np.cos(np.deg2rad(d["wd_anchor"].values))

    # Inter-model spread & availability count (using raw physical speeds)
    raw_ws_mat = np.column_stack([
        d["ws_ar25"].values.astype(float),
        d["ws_icon2i"].values.astype(float),
        d["ws10_vada_nwp"].values.astype(float),
    ])
    d["nwp_n_models"] = np.sum(np.isfinite(raw_ws_mat), axis=1).astype(float)
    with np.errstate(all="ignore"):
        d["nwp_ws_spread"] = np.nanstd(raw_ws_mat, axis=1)
    d["nwp_ws_spread"] = np.where(np.isfinite(d["nwp_ws_spread"]), d["nwp_ws_spread"], 0.0)

    # Directional spread across available NWP models (max pairwise angular disagreement)
    wd_ar = d["wd_ar25"].values.astype(float)
    wd_2i = d["wd_icon2i"].values.astype(float)
    wd_eu = d["wd10_vada_nwp"].values.astype(float)
    diffs = np.column_stack([
        np.where(np.isfinite(wd_ar) & np.isfinite(wd_eu), angular_diff_deg(wd_ar, wd_eu), np.nan),
        np.where(np.isfinite(wd_2i) & np.isfinite(wd_eu), angular_diff_deg(wd_2i, wd_eu), np.nan),
        np.where(np.isfinite(wd_ar) & np.isfinite(wd_2i), angular_diff_deg(wd_ar, wd_2i), np.nan),
    ])
    with np.errstate(all="ignore"):
        d["nwp_wd_spread_deg"] = np.nanmean(diffs, axis=1)
    d["nwp_wd_spread_deg"] = np.where(np.isfinite(d["nwp_wd_spread_deg"]), d["nwp_wd_spread_deg"], 0.0)

    # Simple unweighted raw multi-model mean (used as a benchmark baseline)
    with np.errstate(all="ignore"):
        d["ws_nwp_raw_mean"] = np.nanmean(raw_ws_mat, axis=1)
        raw_wg_mat = np.column_stack([
            d["wg_ar25"].values.astype(float),
            d["wg_icon2i"].values.astype(float),
            d["wg10_vada_nwp"].values.astype(float),
        ])
        d["wg_nwp_raw_mean"] = np.nanmean(raw_wg_mat, axis=1)
        raw_u_mat = np.column_stack([
            d["u_ar25"].values.astype(float),
            d["u_icon2i"].values.astype(float),
            d["u10_vada_nwp"].values.astype(float),
        ])
        raw_v_mat = np.column_stack([
            d["v_ar25"].values.astype(float),
            d["v_icon2i"].values.astype(float),
            d["v10_vada_nwp"].values.astype(float),
        ])
        d["wd_nwp_raw_mean"] = uv_to_wd_deg(np.nanmean(raw_u_mat, axis=1), np.nanmean(raw_v_mat, axis=1))

    return d


# ---------------------------------------------------------------------------
# 4. Pannello Orario Maestro R4 (2025-2026) con Etichette & Transizioni
# ---------------------------------------------------------------------------
def build_r4_hourly_master_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Assemble the complete hourly 2025-2026 panel combining:
      - T02 hourly & 3h panels (`synoptic_hourly_2025_2026.parquet`, `synoptic_windows_3h_2025_2026.parquet`)
      - T03 daily NWP context (`enrich_windows_3h_context`, `enrich_hourly_context`)
      - R4 southern fetch & Piombino channel features from `synoptic_nw_med_2025_2026.parquet`
      - Local high-res NWP (`NWP_ICON2I_AROME_VADA.csv`)
      - Enriched causal sentinels (`sentinels_causal_2025_2026.parquet` + R4 SE/S projections on Cecina/Gorgona)
    Returns `(hourly_r4, win3h_ctx, sent_r4_30m)`.
    """
    syn_raw = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "synoptic_nw_med_2025_2026.parquet"))
    hourly = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    win3h = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    sent = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "sentinels_causal_2025_2026.parquet"))

    win3h_ctx = cbr.enrich_windows_3h_context(win3h)
    hourly_ctx = cbr.enrich_hourly_context(hourly, win3h_ctx)

    # Merge 3h window regime onto each hour (for exact 3h-window R4 evaluation)
    w_reg = win3h_ctx[["date", "block_id", "regime", "r2_phase", "obs_complete"]].rename(
        columns={"regime": "win_regime", "r2_phase": "win_r2_phase", "obs_complete": "win_obs_complete"}
    )
    h = hourly_ctx.merge(w_reg, on=["date", "block_id"], how="left")

    # Merge R4 southern fetch features & local high-res NWP
    south = extract_southern_fetch_features(syn_raw)
    nwp_loc = load_local_nwp_vada()
    h = h.merge(south, on="time_solare", how="left")
    h = h.merge(nwp_loc, on="time_solare", how="left")
    h = compute_nwp_anchors(h)

    # Extra derived vertical & R4 directional-ratio features
    h["se_vs_s_925_ratio"] = h["se925_vada"] / (h["ws925_vada"] + 0.5)
    h["shear_925_10_vada"] = h["ws925_vada"] - h["ws10_vada_nwp"]
    h["dT_vada_925"] = h["t2m_vada"] - h["t925_vada"]
    h["gspread_obs"] = np.where(
        np.isfinite(h["wg_obs_max"]) & np.isfinite(h["ws_obs_mean"]),
        np.maximum(0.0, h["wg_obs_max"] - h["ws_obs_mean"]),
        np.nan,
    )

    # Strictly diagnostic / target labels (NEVER used as features!)
    h = h.sort_values("time_solare").reset_index(drop=True)
    reg = h["regime_1h_smooth"].values
    # Future R2 within next 1..6h (target for Prefrontal R4->R2 classifier)
    r2_next_6h = np.zeros(len(h), dtype=int)
    for lag in range(1, cfg.R4_PHYSICS["prefrontal_horizon_h"] + 1):
        shifted = pd.Series(reg).shift(-lag).values
        r2_next_6h = np.maximum(r2_next_6h, (shifted == "R2").astype(int))
    h["y_r2_next_6h"] = r2_next_6h

    # Transition tags (purely for stratified training weights & evaluation slicing)
    prev_3h = pd.Series(reg).shift(3).values
    next_3h = pd.Series(reg).shift(-3).values
    prev_1h = pd.Series(reg).shift(1).values
    next_1h = pd.Series(reg).shift(-1).values
    prev_2h = pd.Series(reg).shift(2).values
    next_2h = pd.Series(reg).shift(-2).values

    is_r4 = (reg == "R4") | (h["win_regime"].values == "R4")
    near_r4 = (
        (prev_1h == "R4") | (next_1h == "R4")
        | (prev_2h == "R4") | (next_2h == "R4")
        | (prev_3h == "R4") | (next_3h == "R4")
    )
    h["is_r4_hour"] = (reg == "R4")
    h["is_r4_window_hour"] = (h["win_regime"].values == "R4")
    h["is_r4_prefrontal"] = h["is_r4_hour"] & (h["y_r2_next_6h"] == 1)
    h["is_r4_dry_steady"] = h["is_r4_hour"] & (h["y_r2_next_6h"] == 0)
    h["is_trans_r5_to_r4"] = (
        ((reg == "R4") & ((prev_3h == "R5") | (prev_2h == "R5") | (prev_1h == "R5")))
        | ((reg == "R5") & ((next_3h == "R4") | (next_2h == "R4") | (next_1h == "R4")))
    )
    h["is_trans_r4_to_r2"] = (
        ((reg == "R4") & ((next_3h == "R2") | (next_2h == "R2") | (next_1h == "R2")))
        | ((reg == "R2") & ((prev_3h == "R4") | (prev_2h == "R4") | (prev_1h == "R4")))
    )
    h["is_near_r4"] = near_r4

    # Enrich causal 30-min sentinel table with R4-specific SE/S projections on Vada, Cecina & Gorgona
    sent_r4 = enrich_sentinels_r4(sent)
    return h, win3h_ctx, sent_r4


def enrich_sentinels_r4(sent_30m: pd.DataFrame) -> pd.DataFrame:
    """Add R4-specific SE/S projections, causal 1h wind trend, and vector components to T03's sentinel table."""
    s = sent_30m.sort_values("dt").reset_index(drop=True).copy()
    se_ax = cfg.R4_PHYSICS["se_axis_deg"]
    s_ax = cfg.R4_PHYSICS["s_axis_deg"]

    # Causal 1h observed wind trend (2 steps of 30m = 1h strictly trailing!)
    dt_diff_1h = (s["dt"] - s["dt"].shift(2)) == pd.Timedelta(hours=1)
    s["obs_vada_dws_1h"] = np.where(dt_diff_1h, s["obs_vada_ws_1h"] - s["obs_vada_ws_1h"].shift(2), np.nan)

    # Vada gust spread & S projection
    s["obs_vada_gspread_1h"] = np.where(
        np.isfinite(s["obs_vada_wg_1h"]) & np.isfinite(s["obs_vada_ws_1h"]),
        np.maximum(0.0, s["obs_vada_wg_1h"] - s["obs_vada_ws_1h"]),
        np.nan,
    )
    s["obs_vada_s_1h"] = wind_proj_axis(s["obs_vada_ws_1h"].values, s["obs_vada_wd_1h"].values, s_ax)

    # Cecina (10 km SSE upwind) vector & SE/S projections
    cu, cv = far.wind_uv_from_ws_wd(s["obs_cec_ws_1h"].values, s["obs_cec_wd_1h"].values)
    s["obs_cec_u_1h"] = cu
    s["obs_cec_v_1h"] = cv
    s["obs_cec_se_1h"] = wind_proj_axis(s["obs_cec_ws_1h"].values, s["obs_cec_wd_1h"].values, se_ax)
    s["obs_cec_s_1h"] = wind_proj_axis(s["obs_cec_ws_1h"].values, s["obs_cec_wd_1h"].values, s_ax)
    s["obs_vada_minus_cec_ws"] = s["obs_vada_ws_1h"] - s["obs_cec_ws_1h"]

    # Gorgona (45 km WNW offshore) vector & S projection + speed gradient
    gu, gv = far.wind_uv_from_ws_wd(s["obs_gorg_ws_1h"].values, s["obs_gorg_wd_1h"].values)
    s["obs_gorg_u_1h"] = gu
    s["obs_gorg_v_1h"] = gv
    s["obs_gorg_s_1h"] = wind_proj_axis(s["obs_gorg_ws_1h"].values, s["obs_gorg_wd_1h"].values, s_ax)
    s["obs_gorg_minus_vada_ws"] = s["obs_gorg_ws_1h"] - s["obs_vada_ws_1h"]

    # Optional southern METAR hooks (NaN on historical 2025-2026; populated in live T08)
    for col in ("metar_south_ws_kn", "metar_south_se_kn", "metar_south_dp3h"):
        if col not in s.columns:
            s[col] = np.nan
    return s


# ---------------------------------------------------------------------------
# 5. Merge Strettamente Causale delle Osservazioni Live (Checkpoint & Rolling)
# ---------------------------------------------------------------------------
_RAW_OBS_MERGE_COLS = [
    "obs_vada_ws_1h", "obs_vada_dws_1h", "obs_vada_wg_1h", "obs_vada_gspread_1h",
    "obs_vada_u_1h", "obs_vada_v_1h", "obs_vada_se_1h", "obs_vada_s_1h",
    "obs_vada_ne_1h", "obs_vada_sw_1h",
    "obs_vada_p_1h", "obs_vada_dp3h", "obs_vada_dp6h",
    "obs_vada_rh_1h", "obs_vada_csi_1h", "obs_vada_wshift_3h",
    "obs_cec_ws_1h", "obs_cec_u_1h", "obs_cec_v_1h", "obs_cec_se_1h", "obs_cec_s_1h",
    "obs_cec_dp3h", "obs_dT_cec_gorg_1h", "obs_vada_minus_cec_ws",
    "obs_gorg_ws_1h", "obs_gorg_u_1h", "obs_gorg_v_1h", "obs_gorg_se_1h", "obs_gorg_s_1h",
    "obs_gorg_sw_1h", "obs_gorg_wshift_3h", "obs_gorg_minus_vada_ws",
    "metar_south_ws_kn", "metar_south_se_kn", "metar_south_dp3h",
]


def attach_causal_obs_r4_checkpoint(
    hourly_df: pd.DataFrame,
    sent_r4_30m: pd.DataFrame | None,
    hourly_nwp_ref: pd.DataFrame,
    cutoff_h: float | None,
    external_metar_south: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Strictly causal merge of sentinel snapshot at fixed solar hour `cutoff_h`
    (e.g. None for T_2200/outage, 7.0, 8.5, 11.0, or any live hour `t_now`).
    Expects `hourly_nwp_ref` to include `prior_ws_r4`, `prior_u_r4`, `prior_v_r4`, `prior_gspread_r4`
    when available so exact Stage A causal innovations at `cutoff_h` are computed!
    NEVER touches observations with timestamp > cutoff_h!
    """
    df = hourly_df.copy()
    if cutoff_h is None or sent_r4_30m is None or sent_r4_30m.empty:
        df["obs_lead_hours"] = 12.0
        df["obs_is_past_or_now"] = 0.0
        for c in cfg.CAUSAL_OBS_R4_FEATURES:
            if c not in ("obs_lead_hours", "obs_is_past_or_now"):
                df[c] = np.nan
        return df

    # Select latest available causal snapshot <= cutoff_h on each date
    snap = sent_r4_30m[sent_r4_30m["hour_float"] <= float(cutoff_h) + 1e-6].copy()
    snap = snap.sort_values(["date", "hour_float"]).groupby("date", as_index=False).last()

    # Reference NWP & Stage A Prior values at floor(cutoff_h) for strictly causal innovations & ramps
    hr_ref = int(math.floor(float(cutoff_h)))
    ref_cols = ["date", "ws_anchor", "u_anchor", "v_anchor", "mslp_vada", "csi_nwp"]
    has_prior_ref = all(c in hourly_nwp_ref.columns for c in ("prior_ws_r4", "prior_u_r4", "prior_v_r4", "prior_gspread_r4"))
    if has_prior_ref:
        ref_cols += ["prior_ws_r4", "prior_u_r4", "prior_v_r4", "prior_gspread_r4"]

    nwp_cut = hourly_nwp_ref[hourly_nwp_ref["hour"] == hr_ref][ref_cols].rename(columns={
        "ws_anchor": "_nwp_ws_cut",
        "u_anchor": "_nwp_u_cut",
        "v_anchor": "_nwp_v_cut",
        "mslp_vada": "_nwp_p_cut",
        "csi_nwp": "_nwp_csi_cut",
        "prior_ws_r4": "_pr_ws_cut",
        "prior_u_r4": "_pr_u_cut",
        "prior_v_r4": "_pr_v_cut",
        "prior_gspread_r4": "_pr_gsp_cut",
    })
    snap = snap.merge(nwp_cut, on="date", how="left")

    if external_metar_south:
        for mk, mv in external_metar_south.items():
            if mk in snap.columns:
                snap[mk] = float(mv) if mv is not None else np.nan

    snap["innov_ws_anchor"] = snap["obs_vada_ws_1h"] - snap["_nwp_ws_cut"]
    snap["innov_u_anchor"] = snap["obs_vada_u_1h"] - snap["_nwp_u_cut"]
    snap["innov_v_anchor"] = snap["obs_vada_v_1h"] - snap["_nwp_v_cut"]
    snap["innov_p_vada"] = snap["obs_vada_p_1h"] - snap["_nwp_p_cut"]
    snap["innov_csi_vada"] = snap["obs_vada_csi_1h"] - snap["_nwp_csi_cut"]

    if has_prior_ref:
        snap["innov_prior_ws"] = snap["obs_vada_ws_1h"] - snap["_pr_ws_cut"]
        snap["innov_prior_u"] = snap["obs_vada_u_1h"] - snap["_pr_u_cut"]
        snap["innov_prior_v"] = snap["obs_vada_v_1h"] - snap["_pr_v_cut"]
        snap["innov_prior_gsp"] = snap["obs_vada_gspread_1h"] - snap["_pr_gsp_cut"]
    else:
        snap["_pr_ws_cut"] = snap["_nwp_ws_cut"]
        snap["_pr_u_cut"] = snap["_nwp_u_cut"]
        snap["_pr_v_cut"] = snap["_nwp_v_cut"]
        snap["_pr_gsp_cut"] = np.nan
        snap["innov_prior_ws"] = snap["innov_ws_anchor"]
        snap["innov_prior_u"] = snap["innov_u_anchor"]
        snap["innov_prior_v"] = snap["innov_v_anchor"]
        snap["innov_prior_gsp"] = np.nan

    keep = [
        "date", "_pr_ws_cut", "_pr_u_cut", "_pr_v_cut", "_pr_gsp_cut",
        "innov_prior_ws", "innov_prior_u", "innov_prior_v", "innov_prior_gsp",
        "innov_ws_anchor", "innov_u_anchor", "innov_v_anchor", "innov_p_vada", "innov_csi_vada",
    ] + _RAW_OBS_MERGE_COLS
    df = df.merge(snap[keep], on="date", how="left")

    df["prior_ramp_ws_from_cut"] = df["prior_ws_r4"] - df["_pr_ws_cut"]
    df["prior_ramp_u_from_cut"] = df["prior_u_r4"] - df["_pr_u_cut"]
    df["prior_ramp_v_from_cut"] = df["prior_v_r4"] - df["_pr_v_cut"]
    df["prior_ramp_gsp_from_cut"] = df["prior_gspread_r4"] - df["_pr_gsp_cut"]
    df["obs_lead_hours"] = df["hour"].astype(float) - float(cutoff_h)
    df["obs_is_past_or_now"] = (float(cutoff_h) >= df["hour"].astype(float)).astype(float)
    df = df.drop(columns=["_pr_ws_cut", "_pr_u_cut", "_pr_v_cut", "_pr_gsp_cut"])
    return df


def attach_causal_obs_r4_rolling_lead(
    hourly_df: pd.DataFrame,
    sent_r4_30m: pd.DataFrame | None,
    hourly_nwp_ref: pd.DataFrame,
    lead_h: int,
) -> pd.DataFrame:
    """
    Strictly causal rolling nowcast merge for lead `lead_h` hours (`+1h, +2h, +3h`):
    for each target timestamp `time_solare`, attaches observations taken at
    `obs_time = time_solare - lead_h hours` (exact zero future leakage!).
    """
    df = hourly_df.copy()
    if sent_r4_30m is None or sent_r4_30m.empty:
        return attach_causal_obs_r4_checkpoint(df, None, hourly_nwp_ref, cutoff_h=None)

    df["_obs_dt"] = pd.to_datetime(df["time_solare"]) - pd.Timedelta(hours=int(lead_h))

    snap = sent_r4_30m[sent_r4_30m["dt"].dt.minute == 0].copy()
    snap = snap.rename(columns={"dt": "_obs_dt"})

    ref_cols = ["time_solare", "ws_anchor", "u_anchor", "v_anchor", "mslp_vada", "csi_nwp"]
    has_prior_ref = all(c in hourly_nwp_ref.columns for c in ("prior_ws_r4", "prior_u_r4", "prior_v_r4", "prior_gspread_r4"))
    if has_prior_ref:
        ref_cols += ["prior_ws_r4", "prior_u_r4", "prior_v_r4", "prior_gspread_r4"]

    nwp_cut = hourly_nwp_ref[ref_cols].rename(columns={
        "time_solare": "_obs_dt",
        "ws_anchor": "_nwp_ws_cut",
        "u_anchor": "_nwp_u_cut",
        "v_anchor": "_nwp_v_cut",
        "mslp_vada": "_nwp_p_cut",
        "csi_nwp": "_nwp_csi_cut",
        "prior_ws_r4": "_pr_ws_cut",
        "prior_u_r4": "_pr_u_cut",
        "prior_v_r4": "_pr_v_cut",
        "prior_gspread_r4": "_pr_gsp_cut",
    })
    snap = snap.merge(nwp_cut, on="_obs_dt", how="left")
    snap["innov_ws_anchor"] = snap["obs_vada_ws_1h"] - snap["_nwp_ws_cut"]
    snap["innov_u_anchor"] = snap["obs_vada_u_1h"] - snap["_nwp_u_cut"]
    snap["innov_v_anchor"] = snap["obs_vada_v_1h"] - snap["_nwp_v_cut"]
    snap["innov_p_vada"] = snap["obs_vada_p_1h"] - snap["_nwp_p_cut"]
    snap["innov_csi_vada"] = snap["obs_vada_csi_1h"] - snap["_nwp_csi_cut"]

    if has_prior_ref:
        snap["innov_prior_ws"] = snap["obs_vada_ws_1h"] - snap["_pr_ws_cut"]
        snap["innov_prior_u"] = snap["obs_vada_u_1h"] - snap["_pr_u_cut"]
        snap["innov_prior_v"] = snap["obs_vada_v_1h"] - snap["_pr_v_cut"]
        snap["innov_prior_gsp"] = snap["obs_vada_gspread_1h"] - snap["_pr_gsp_cut"]
    else:
        snap["_pr_ws_cut"] = snap["_nwp_ws_cut"]
        snap["_pr_u_cut"] = snap["_nwp_u_cut"]
        snap["_pr_v_cut"] = snap["_nwp_v_cut"]
        snap["_pr_gsp_cut"] = np.nan
        snap["innov_prior_ws"] = snap["innov_ws_anchor"]
        snap["innov_prior_u"] = snap["innov_u_anchor"]
        snap["innov_prior_v"] = snap["innov_v_anchor"]
        snap["innov_prior_gsp"] = np.nan

    keep = [
        "_obs_dt", "_pr_ws_cut", "_pr_u_cut", "_pr_v_cut", "_pr_gsp_cut",
        "innov_prior_ws", "innov_prior_u", "innov_prior_v", "innov_prior_gsp",
        "innov_ws_anchor", "innov_u_anchor", "innov_v_anchor", "innov_p_vada", "innov_csi_vada",
    ] + _RAW_OBS_MERGE_COLS
    df = df.merge(snap[keep], on="_obs_dt", how="left")

    df["prior_ramp_ws_from_cut"] = df["prior_ws_r4"] - df["_pr_ws_cut"]
    df["prior_ramp_u_from_cut"] = df["prior_u_r4"] - df["_pr_u_cut"]
    df["prior_ramp_v_from_cut"] = df["prior_v_r4"] - df["_pr_v_cut"]
    df["prior_ramp_gsp_from_cut"] = df["prior_gspread_r4"] - df["_pr_gsp_cut"]
    df["obs_lead_hours"] = float(lead_h)
    df["obs_is_past_or_now"] = 0.0
    df = df.drop(columns=["_obs_dt", "_pr_ws_cut", "_pr_u_cut", "_pr_v_cut", "_pr_gsp_cut"])
    return df


# ---------------------------------------------------------------------------
# 6. Selezione Pool di Training R4 & Pesi (strettamente 2025)
# ---------------------------------------------------------------------------
def compute_r4_train_weights(df_2025: pd.DataFrame) -> np.ndarray:
    """
    Assign explicit importance weights to 2025 training hours:
      - 3.0: pure R4 hours / R4 3h windows
      - 2.0: direct transitions involving R4 (R5->R4, R4->R2, ±3h around R4)
      - 1.5: prefrontal R2 hours with actual SE-S wind [105, 215] deg
      - 0.5: broader southern-fetch NWP hours (wd_anchor in [100, 220] or se925 >= 3 kn)
      - 0.0: excluded (pure NW Maestrale / pure cold NE Grecale)
    """
    w = np.zeros(len(df_2025), dtype=float)
    tw = cfg.TRAIN_POOL_WEIGHTS

    # Broad southern fetch
    wd_nwp = df_2025["wd_anchor"].values
    se925 = df_2025["se925_vada"].values
    m_soft = (
        (np.isfinite(wd_nwp) & (wd_nwp >= 100.0) & (wd_nwp <= 220.0))
        | (np.isfinite(se925) & (se925 >= 3.0))
    )
    w = np.where(m_soft, tw["southern_fetch_soft"], w)

    # Prefrontal R2 with SE-S wind
    wd_obs = df_2025["wd_obs_vec"].values
    m_r2_se = (df_2025["regime_1h_smooth"].values == "R2") & np.isfinite(wd_obs) & (wd_obs >= 105.0) & (wd_obs <= 215.0)
    w = np.where(m_r2_se, tw["prefrontal_se_r2"], w)

    # Direct transitions around R4
    m_trans = df_2025["is_near_r4"].values | df_2025["is_trans_r5_to_r4"].values | df_2025["is_trans_r4_to_r2"].values
    w = np.where(m_trans, tw["transition_r4"], w)

    # Pure R4
    m_r4 = df_2025["is_r4_hour"].values | df_2025["is_r4_window_hour"].values
    w = np.where(m_r4, tw["pure_r4"], w)

    # Exclude missing targets
    valid = (
        (df_2025["obs_n15"].values >= 3)
        & np.isfinite(df_2025["ws_obs_mean"].values)
        & np.isfinite(df_2025["u_obs"].values)
        & np.isfinite(df_2025["v_obs"].values)
        & np.isfinite(df_2025["ws_anchor"].values)
    )
    w = np.where(valid, w, 0.0)
    return w

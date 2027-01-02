"""
Pipeline Feature Fisiche Causali — Specialista Vento R2 (Fronte / Perturbato, T04b)
===================================================================================
Riusa i dataset di `research/synoptic_brain/` (griglia 12pt NW-Med `icon_eu`,
finestre 3h `R1..R6`, sentinelle causali Vada LaMMA + CFR Gorgona + CFR Cecina)
e `data_lake/NWP_ICON2I_AROME_VADA.csv` (più eventuale integrazione fine-2026).

Feature fisiche specifiche del regime R2 (Perturbato / Fronte Attivo):
  1. Ancora fisica Multi-NWP NaN-aware (`AROME 2.5`, `ICON-2I`, `ICON-EU`) per
     vento `ws`, componenti vettoriali `(u, v)`, direzione continua e raffiche `wg`,
     con spread inter-modello (velocità + divergenza angolare).
  2. Dinamica di passaggio frontale (strettamente da NWP orario):
     - Tendenze locali `ws`, `u`, `v`, `mslp` (`-3h/-1h -> 0 -> +1h/+3h`),
       rotazione prevista `wd_shift_2h/3h` (identifica il momento del wind-shift!).
     - Onda precipitativa frontale: `precip_vada`, `precip_prev_3h`, `precip_next_3h`,
       `precip_upwind_max` (`MARSIGLIA`, `NIZZA`, `GENOVA`, `GORGONA`, `CORSICA_N`),
       contrasto `precip_next - precip_prev` (distingue prefrontale / passaggio / post-frontale).
  3. Corridoio barico e anemometrico sopravvento NW-Med:
     - Gradienti `dP_EW_syn`, `dP_NS_syn`, `dP_NS_lig`, `dP_padana_tir`, `dP_nw_se`,
       `dP_gen_vada`, `dP_niz_vada`, `dP_gorg_vada`, `dP_cors_vada`, `dP_elba_vada`.
     - Vento e raffiche sui nodi sopravvento (`GORGONA`, `CORSICA_N`, `ELBA_S`, `GENOVA`, `NIZZA`).
  4. Struttura verticale e instabilità convettiva (motore delle raffiche frontali):
     - `ws/u/v` a `925` e `850 hPa` (Vada + Gorgona + Corsica), shear verticale
       `ws925 - ws10`, `ws850 - ws925`, `lapse_925_850`, raffreddamento `dT850_6h`,
       `z500_anom`, `z500_trough`, `CAPE` Vada & NW-Med.
  5. Hook live di time-warping T04 (`apply_t04_warping_to_hourly_nwp`):
     - Quando Radar+Sat sono attivi, shifta ciascun modello NWP di `+dt_m` e lo
       pesa con `trust_weight_m` prima di calcolare l'ancora fisica e il residuo!

Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`).
"""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np
import pandas as pd

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(MODULE_DIR))
SYN_DIR = os.path.join(BASE_DIR, "research", "synoptic_brain")
for p in (MODULE_DIR, SYN_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import r2_wind_config as cfg
import features_and_regimes as far
import sentinel_loader as sload


def signed_angular_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed minimal circular difference (a - b) in [-180, 180]."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def circular_abs_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Unsigned minimal circular difference |a - b| in [0, 180]."""
    return np.abs(signed_angular_diff_deg(a, b))


def uv_to_ws_wd(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ws = np.hypot(u, v)
    wd = np.where(
        np.isfinite(u) & np.isfinite(v) & (ws > 1e-6),
        (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0,
        np.nan,
    )
    return ws, wd


def compute_multi_nwp_anchor(
    ar25_ws: np.ndarray,
    ar25_wd: np.ndarray,
    ar25_wg: np.ndarray,
    icon2i_ws: np.ndarray,
    icon2i_wd: np.ndarray,
    icon2i_wg: np.ndarray,
    iconeu_ws: np.ndarray,
    iconeu_wd: np.ndarray,
    iconeu_wg: np.ndarray,
    weights_override: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """
    Calcola l'ancora fisica Multi-NWP NaN-aware per vento `ws`, componenti `(u, v)`,
    direzione `wd` e raffiche `wg`. Rinormalizza automaticamente i pesi se uno o
    due modelli mancano (outage resiliente).
    """
    w_map = weights_override if weights_override is not None else cfg.ANCHOR_WEIGHTS
    w_ar = float(w_map.get("ar25", 0.48))
    w_i2 = float(w_map.get("icon2i", 0.37))
    w_eu = float(w_map.get("iconeu", 0.15))

    ws_ar = np.asarray(ar25_ws, dtype=float)
    ws_i2 = np.asarray(icon2i_ws, dtype=float)
    ws_eu = np.asarray(iconeu_ws, dtype=float) * cfg.ICONEU_WS_SCALE

    wg_ar = np.asarray(ar25_wg, dtype=float)
    wg_i2 = np.asarray(icon2i_wg, dtype=float)
    wg_eu = np.asarray(iconeu_wg, dtype=float) * cfg.ICONEU_WG_SCALE

    u_ar, v_ar = far.wind_uv_from_ws_wd(ws_ar, np.asarray(ar25_wd, dtype=float))
    u_i2, v_i2 = far.wind_uv_from_ws_wd(ws_i2, np.asarray(icon2i_wd, dtype=float))
    u_eu, v_eu = far.wind_uv_from_ws_wd(ws_eu, np.asarray(iconeu_wd, dtype=float))

    def _wmean(arrs: list[np.ndarray], ws: list[float]) -> np.ndarray:
        num = np.zeros_like(arrs[0], dtype=float)
        den = np.zeros_like(arrs[0], dtype=float)
        for a, w in zip(arrs, ws):
            ok = np.isfinite(a)
            num = np.where(ok, num + w * a, num)
            den = np.where(ok, den + w, den)
        return np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)

    ws_anc = _wmean([ws_ar, ws_i2, ws_eu], [w_ar, w_i2, w_eu])
    u_anc = _wmean([u_ar, u_i2, u_eu], [w_ar, w_i2, w_eu])
    v_anc = _wmean([v_ar, v_i2, v_eu], [w_ar, w_i2, w_eu])
    _, wd_anc = uv_to_ws_wd(u_anc, v_anc)
    wg_anc = _wmean([wg_ar, wg_i2, wg_eu], [w_ar, w_i2, w_eu])
    wg_anc = np.where(np.isfinite(wg_anc), np.maximum(wg_anc, ws_anc + cfg.GUST_MIN_SPREAD_KN), ws_anc * 1.35)

    return {
        "anchor_ws": ws_anc,
        "anchor_u": u_anc,
        "anchor_v": v_anc,
        "anchor_wd": wd_anc,
        "anchor_wg": wg_anc,
        "anchor_gsp": np.maximum(cfg.GUST_MIN_SPREAD_KN, wg_anc - ws_anc),
    }


def build_r2_hourly_dataset(use_cache: bool = True) -> pd.DataFrame:
    """
    Costruisce la tabella oraria unificata 2025-2026 (Etc/GMT-1) per lo Specialista
    Vento R2, integrando:
      - griglia sinottica 12pt NW-Med (`icon_eu`)
      - NWP alta risoluzione Vada (`AROME 2.5`, `ICON-2I`, più eventuale tail/ECMWF)
      - etichette empiriche `R1..R6` e sub-fasi `r2_sub` (`prefrontale/passaggio/post_frontale`)
      - target osservati Vada LaMMA 3950 (`ws_obs_mean`, `wg_obs_max`, `wd_obs_vec`, `u_obs`, `v_obs`)
        mantenuti ESCLUSIVAMENTE come target/valutazione (mai come feature NWP!).
    """
    cache_path = os.path.join(cfg.DATA_LAKE_DIR, "r2_hourly_features_2025_2026.parquet")
    if use_cache and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    syn_raw = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "synoptic_nw_med_2025_2026.parquet"))
    syn_raw["time_solare"] = pd.to_datetime(syn_raw["time_solare"])
    h = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    h["time_solare"] = pd.to_datetime(h["time_solare"])
    w = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    nwp = pd.read_csv(os.path.join(cfg.DATA_LAKE_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp["time_solare"] = pd.to_datetime(nwp["time_solare"])

    # Finestra 3h: etichetta regime + transizioni adiacenti + r2_sub
    w_s = w.sort_values(["date", "block_id"]).reset_index(drop=True).copy()
    w_s["prev_regime"] = w_s["regime"].shift(1)
    w_s["next_regime"] = w_s["regime"].shift(-1)
    w_cols = ["date", "block_id", "block_code", "regime", "prev_regime", "next_regime", "obs_complete", "r1_sub"]
    if "r2_sub" in w_s.columns:
        w_cols.append("r2_sub")

    df = h.sort_values("time_solare").reset_index(drop=True).copy()
    df = df.merge(w_s[w_cols], on=["date", "block_id"], how="left")
    df = df.merge(nwp, on="time_solare", how="left")

    # Integra eventuale extra NWP (ECMWF IFS + fine-2026) se scaricato in data_lake/
    extra_p = os.path.join(cfg.DATA_LAKE_DIR, "nwp_vada_extra_2025_2026.parquet")
    if os.path.exists(extra_p):
        ex = pd.read_parquet(extra_p)
        ex["time_solare"] = pd.to_datetime(ex["time_solare"])
        df = df.merge(ex, on="time_solare", how="left", suffixes=("", "_ex"))
        for col in list(ex.columns):
            if col == "time_solare":
                continue
            c_ex = f"{col}_ex"
            if c_ex in df.columns:
                df[col] = df[col].fillna(df[c_ex])
                df.drop(columns=[c_ex], inplace=True)

    # Nodi sopravvento e sinottici dalla griglia 12pt NW-Med (`icon_eu`)
    for pt in ["GORGONA", "CORSICA_N", "ELBA_S", "GENOVA", "NIZZA", "MARSIGLIA", "SARDEGNA_N", "ROMA_TIR"]:
        sub = syn_raw[syn_raw["point_id"] == pt][
            ["time_solare", "ws10_kn", "wd10_deg", "wg10_kn", "mslp_hpa", "precip_mm", "ws925_kn", "wd925_deg", "cape_jkg"]
        ].copy()
        sub.columns = ["time_solare"] + [f"{c}_{pt}" for c in sub.columns[1:]]
        df = df.merge(sub, on="time_solare", how="left")

    # NWP alta risoluzione su Vada (in nodi, parita live cloud_run_v61)
    df["ar25_ws"] = pd.to_numeric(df.get("wind_speed_10m_meteofrance_arome_france"), errors="coerce")
    df["ar25_wd"] = pd.to_numeric(df.get("wind_direction_10m_meteofrance_arome_france"), errors="coerce")
    df["ar25_wg"] = pd.to_numeric(df.get("wind_gusts_10m_meteofrance_arome_france"), errors="coerce")
    df["ar25_p"] = pd.to_numeric(df.get("pressure_msl_meteofrance_arome_france"), errors="coerce")
    df["ar25_t2m"] = pd.to_numeric(df.get("temperature_2m_meteofrance_arome_france"), errors="coerce")
    df["ar25_cld"] = pd.to_numeric(df.get("cloud_cover_meteofrance_arome_france"), errors="coerce")

    df["icon2i_ws"] = pd.to_numeric(df.get("wind_speed_10m_italia_meteo_arpae_icon_2i"), errors="coerce")
    df["icon2i_wd"] = pd.to_numeric(df.get("wind_direction_10m_italia_meteo_arpae_icon_2i"), errors="coerce")
    df["icon2i_wg"] = pd.to_numeric(df.get("wind_gusts_10m_italia_meteo_arpae_icon_2i"), errors="coerce")
    df["icon2i_p"] = pd.to_numeric(df.get("pressure_msl_italia_meteo_arpae_icon_2i"), errors="coerce")

    df["iconeu_ws"] = pd.to_numeric(df["ws10_vada_nwp"], errors="coerce")
    df["iconeu_wd"] = pd.to_numeric(df["wd10_vada_nwp"], errors="coerce")
    df["iconeu_wg"] = pd.to_numeric(df["wg10_vada_nwp"], errors="coerce")

    # Componenti vettoriali & gust spread per modelli Vada e nodi marini chiave
    new_cols: dict[str, np.ndarray] = {}
    for pref, wc, dc, gc in [
        ("ar25",   "ar25_ws",            "ar25_wd",            "ar25_wg"),
        ("icon2i", "icon2i_ws",          "icon2i_wd",          "icon2i_wg"),
        ("iconeu", "iconeu_ws",          "iconeu_wd",          "iconeu_wg"),
        ("gorg",   "ws10_kn_GORGONA",    "wd10_deg_GORGONA",   "wg10_kn_GORGONA"),
        ("cors",   "ws10_kn_CORSICA_N",  "wd10_deg_CORSICA_N", "wg10_kn_CORSICA_N"),
        ("elba",   "ws10_kn_ELBA_S",     "wd10_deg_ELBA_S",    "wg10_kn_ELBA_S"),
        ("gen",    "ws10_kn_GENOVA",     "wd10_deg_GENOVA",    "wg10_kn_GENOVA"),
        ("niz",    "ws10_kn_NIZZA",      "wd10_deg_NIZZA",     "wg10_kn_NIZZA"),
    ]:
        ws = df[wc].values.astype(float)
        wd = df[dc].values.astype(float)
        wg = df[gc].values.astype(float)
        u, v = far.wind_uv_from_ws_wd(ws, wd)
        new_cols[f"{pref}_u"] = u
        new_cols[f"{pref}_v"] = v
        new_cols[f"{pref}_gsp"] = np.maximum(0.0, wg - ws)

    # Ancora fisica Multi-NWP
    anc = compute_multi_nwp_anchor(
        df["ar25_ws"].values, df["ar25_wd"].values, df["ar25_wg"].values,
        df["icon2i_ws"].values, df["icon2i_wd"].values, df["icon2i_wg"].values,
        df["iconeu_ws"].values, df["iconeu_wd"].values, df["iconeu_wg"].values,
    )
    new_cols.update(anc)

    # Spread inter-modello (indicatore chiave di incertezza timing/intensita frontale)
    ar_ws = df["ar25_ws"].values.astype(float)
    i2_ws = df["icon2i_ws"].values.astype(float)
    eu_ws = df["iconeu_ws"].values.astype(float) * cfg.ICONEU_WS_SCALE
    stack_ws = np.column_stack([ar_ws, i2_ws, eu_ws])
    new_cols["nwp_ws_spread"] = np.nanstd(stack_ws, axis=1)
    new_cols["nwp_ws_max"] = np.nanmax(stack_ws, axis=1)
    new_cols["nwp_ar_minus_i2_ws"] = ar_ws - i2_ws
    new_cols["nwp_ar_i2_wd_diff"] = circular_abs_diff_deg(df["ar25_wd"].values, df["icon2i_wd"].values)
    new_cols["nwp_ar_eu_wd_diff"] = circular_abs_diff_deg(df["ar25_wd"].values, df["iconeu_wd"].values)

    # Dinamica temporale prevista del fronte (t-2h, t-1h, t+1h, t+2h su NWP: nota a T_2200!)
    anc_ws_s = pd.Series(anc["anchor_ws"], index=df.index)
    anc_u_s = pd.Series(anc["anchor_u"], index=df.index)
    anc_v_s = pd.Series(anc["anchor_v"], index=df.index)
    anc_wd_s = pd.Series(anc["anchor_wd"], index=df.index)

    new_cols["anc_dws_m1"] = (anc_ws_s - anc_ws_s.shift(1)).values
    new_cols["anc_dws_p1"] = (anc_ws_s.shift(-1) - anc_ws_s).values
    new_cols["anc_dws_m3"] = (anc_ws_s - anc_ws_s.shift(3)).values
    new_cols["anc_dws_p3"] = (anc_ws_s.shift(-3) - anc_ws_s).values
    new_cols["anc_du_m2"] = (anc_u_s - anc_u_s.shift(2)).values
    new_cols["anc_dv_m2"] = (anc_v_s - anc_v_s.shift(2)).values
    new_cols["anc_du_p2"] = (anc_u_s.shift(-2) - anc_u_s).values
    new_cols["anc_dv_p2"] = (anc_v_s.shift(-2) - anc_v_s).values
    new_cols["anc_wd_shift_m2"] = signed_angular_diff_deg(anc_wd_s.values, anc_wd_s.shift(2).values)
    new_cols["anc_wd_shift_p2"] = signed_angular_diff_deg(anc_wd_s.shift(-2).values, anc_wd_s.values)
    new_cols["anc_abs_shift_3h"] = np.maximum(
        circular_abs_diff_deg(anc_wd_s.values, anc_wd_s.shift(3).values),
        circular_abs_diff_deg(anc_wd_s.shift(-3).values, anc_wd_s.values),
    )

    # Onda precipitativa e barica frontale (prefrontale vs passaggio vs post-frontale)
    p_vada = df["precip_vada_1h"].values.astype(float) if "precip_vada_1h" in df.columns else np.zeros(len(df))
    p_vada_s = pd.Series(p_vada, index=df.index)
    p_prev3 = p_vada_s.rolling(3, min_periods=1).sum().values
    p_next3 = p_vada_s.iloc[::-1].rolling(3, min_periods=1).sum().iloc[::-1].values
    new_cols["precip_vada_prev3"] = p_prev3
    new_cols["precip_vada_next3"] = p_next3
    new_cols["precip_vada_asym"] = p_next3 - p_prev3  # >0 prefrontale, <0 post-frontale

    p_upwind = np.nanmax(
        np.column_stack([
            df["precip_mm_MARSIGLIA"].values,
            df["precip_mm_NIZZA"].values,
            df["precip_mm_GENOVA"].values,
            df["precip_mm_GORGONA"].values,
            df["precip_mm_CORSICA_N"].values,
        ]),
        axis=1,
    )
    new_cols["precip_upwind_max"] = p_upwind
    new_cols["precip_upwind_3h"] = pd.Series(p_upwind, index=df.index).rolling(3, min_periods=1).sum().values
    new_cols["cape_upwind_max"] = np.nanmax(
        np.column_stack([
            df["cape_jkg_GORGONA"].values,
            df["cape_jkg_CORSICA_N"].values,
            df["cape_jkg_ELBA_S"].values,
            df["cape_jkg_GENOVA"].values,
        ]),
        axis=1,
    )

    # Gradienti barici frontali locali e regionali
    new_cols["dP_gen_vada"] = df["mslp_hpa_GENOVA"].values - df["mslp_vada"].values
    new_cols["dP_niz_vada"] = df["mslp_hpa_NIZZA"].values - df["mslp_vada"].values
    new_cols["dP_gorg_vada"] = df["mslp_hpa_GORGONA"].values - df["mslp_vada"].values
    new_cols["dP_cors_vada"] = df["mslp_hpa_CORSICA_N"].values - df["mslp_vada"].values
    new_cols["dP_elba_vada"] = df["mslp_hpa_ELBA_S"].values - df["mslp_vada"].values
    new_cols["dp3h_vada_next"] = df["mslp_vada"].shift(-3).values - df["mslp_vada"].values
    new_cols["dp3h_gorg"] = df["mslp_hpa_GORGONA"].diff(3).values
    new_cols["dp3h_cors"] = df["mslp_hpa_CORSICA_N"].diff(3).values

    # Differenze di vento sopravvento (fetch mare aperto vs costa Vada)
    new_cols["gorg_minus_vada_ws"] = df["ws10_kn_GORGONA"].values - anc["anchor_ws"]
    new_cols["cors_minus_vada_ws"] = df["ws10_kn_CORSICA_N"].values - anc["anchor_ws"]
    new_cols["elba_minus_vada_ws"] = df["ws10_kn_ELBA_S"].values - anc["anchor_ws"]

    # Struttura verticale 925/850 hPa (shear, cold advection)
    if "ws925_vada" in df.columns:
        new_cols["shear_925_10"] = df["ws925_vada"].values - anc["anchor_ws"]
    if "ws850_vada" in df.columns and "ws925_vada" in df.columns:
        new_cols["shear_850_925"] = df["ws850_vada"].values - df["ws925_vada"].values
    if "t850_vada" in df.columns:
        if "dT850_6h" not in df.columns:
            new_cols["dT850_6h"] = df["t850_vada"].diff(6).values
        new_cols["dT850_next6h"] = df["t850_vada"].shift(-6).values - df["t850_vada"].values
    if "ws925_kn_GORGONA" in df.columns and "wd925_deg_GORGONA" in df.columns:
        u925g, v925g = far.wind_uv_from_ws_wd(df["ws925_kn_GORGONA"].values, df["wd925_deg_GORGONA"].values)
        new_cols["gorg_u925"] = u925g
        new_cols["gorg_v925"] = v925g

    # Target vettoriali osservati (SOLO per training/valutazione!)
    if "u_obs" not in df.columns or "v_obs" not in df.columns:
        u_obs, v_obs = far.wind_uv_from_ws_wd(df["ws_obs_mean"].values, df["wd_obs_vec"].values)
        new_cols["u_obs"] = u_obs
        new_cols["v_obs"] = v_obs
    new_cols["gsp_obs"] = np.where(
        np.isfinite(df["wg_obs_max"].values) & np.isfinite(df["ws_obs_mean"].values),
        np.maximum(0.0, df["wg_obs_max"].values - df["ws_obs_mean"].values),
        np.nan,
    )

    # Evita collisioni di nomi colonna con df esistente
    new_cols = {k: v for k, v in new_cols.items() if k not in df.columns}
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    os.makedirs(cfg.DATA_LAKE_DIR, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


# Lista esplicita delle feature Stage A (strettamente NWP + stagionalita, 0 osservazioni live)
STAGE_A_FEATURES: list[str] = [
    # Stagionalita / ciclo diurno
    "sin_doy", "cos_doy", "sin_hour", "cos_hour", "ghi_clearsky_wm2", "csi_nwp",
    "t2m_vada", "dT_land_sea", "dT_vada_sea", "cloud_vada_pct",
    # Ancora Multi-NWP & modelli locali Vada
    "anchor_ws", "anchor_u", "anchor_v", "anchor_wg", "anchor_gsp",
    "ar25_ws", "ar25_u", "ar25_v", "ar25_wg", "ar25_gsp",
    "icon2i_ws", "icon2i_u", "icon2i_v", "icon2i_wg", "icon2i_gsp",
    "iconeu_ws", "iconeu_u", "iconeu_v", "iconeu_wg", "iconeu_gsp",
    "nwp_ws_spread", "nwp_ws_max", "nwp_ar_minus_i2_ws", "nwp_ar_i2_wd_diff", "nwp_ar_eu_wd_diff",
    # Dinamica temporale frontale & wind-shift NWP
    "anc_dws_m1", "anc_dws_p1", "anc_dws_m3", "anc_dws_p3",
    "anc_du_m2", "anc_dv_m2", "anc_du_p2", "anc_dv_p2",
    "anc_wd_shift_m2", "anc_wd_shift_p2", "anc_abs_shift_3h",
    # Onda precipitativa & instabilita convettiva
    "precip_vada_1h", "precip_vada_prev3", "precip_vada_next3", "precip_vada_asym",
    "precip_upwind_max", "precip_upwind_3h", "precip_nwmed_3h_roll",
    "cape_vada", "cape_nwmed_max", "cape_upwind_max",
    # Barica sinottica e gradienti frontali
    "mslp_vada", "mslp_min_grid", "mslp_grad_mag",
    "dP_NS_syn", "dP_NS_lig", "dP_EW_syn", "dP_padana_tir", "dP_nw_se",
    "dP_gen_vada", "dP_niz_vada", "dP_gorg_vada", "dP_cors_vada", "dP_elba_vada",
    "dp3h_vada_nwp", "dp6h_vada_nwp", "dp3h_vada_next",
    "dp3h_genova", "dp3h_nizza", "dp3h_marsiglia", "dp3h_gorg", "dp3h_cors",
    # Corridoio anemometrico sopravvento (mare aperto / Mar Ligure / Tirreno)
    "ws10_kn_GORGONA", "gorg_u", "gorg_v", "wg10_kn_GORGONA", "gorg_gsp", "gorg_minus_vada_ws",
    "ws10_kn_CORSICA_N", "cors_u", "cors_v", "wg10_kn_CORSICA_N", "cors_minus_vada_ws",
    "ws10_kn_ELBA_S", "elba_u", "elba_v", "wg10_kn_ELBA_S", "elba_minus_vada_ws",
    "ws10_kn_GENOVA", "gen_u", "gen_v",
    "ws10_kn_NIZZA", "niz_u", "niz_v",
    # Struttura verticale 925 / 850 / 500 hPa
    "ws925_vada", "ws850_vada", "ws925_kn_GORGONA", "gorg_u925", "gorg_v925",
    "ws925_kn_CORSICA_N", "shear_925_10", "shear_850_925",
    "lapse_925_850", "t850_anom", "z500_anom", "z500_trough",
    "dT850_6h", "dT850_next6h",
]


def get_available_stage_a_features(df: pd.DataFrame) -> list[str]:
    return [c for c in STAGE_A_FEATURES if c in df.columns]


def load_causal_sentinels() -> pd.DataFrame:
    """Carica la tabella causale 15m/1h Vada + CFR Gorgona + CFR Cecina (Etc/GMT-1)."""
    return sload.build_causal_sentinels_15m_and_hourly(force=False)

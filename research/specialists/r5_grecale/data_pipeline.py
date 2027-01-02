"""
Pipeline Dati & Feature Engineering Fisico-Causale per Specialista R5 (T07)
===========================================================================
Costruisce la matrice oraria 2025-2026 (Ora Solare Italiana `Etc/GMT-1`) unificando:
  1. Griglia sinottica 12pt NW-Med (`icon_eu`, 0% nulli):
     - Gradienti trans-appenninici (`dP_padana_tir`, `dP_bologna_vada`, `dP_milano_vada`,
       `dP_bologna_elba`, `dP_padana_roma`, `sqrt_dP_*`, tendenze `ddP_*_3h`)
     - Sbarramento aria fredda 850 hPa e contrasto terra-mare (`t850_anom`, `dT_land_sea`,
       `dT2m_bologna_vada`, `dT850_bologna_vada`, `lapse_925_850`, `lapse_sfc_925`)
     - Flusso NE/N/E 925/850 hPa, shear verticale e indice di caduta appenninica (`downslope_index_r5`)
  2. NWP ad alta risoluzione su Vada (`AROME 2.5 km` + `ICON-2I 2.2 km`, NaN-safe) + consenso/spread
  3. Sentinelle osservative strettamente causali (`t_obs <= cutoff_h`, passo 15m -> snapshot 30m):
     - Vada LaMMA 3950 (`ws`, `wg`, `gspread`, `ws_std_3h`, `u/v`, `ne/n/e`, `p`, `dp3h/6h`, `rh`, `csi`)
     - CFR Quercianella `TOS11000513` (244 m s.l.m., Colline Livornesi N di Vada: flusso collinare
       sopravvento + inversione verticale `dT_querc_cec` e gradiente mare `dT_querc_gorg`)
     - CFR Cecina `TOS11000002` + CFR Gorgona `TOS11000107`
  4. Prior sinottici Layer 0 (`prior_P_R1..R6`): calcolati OOF cronologico sul 2025 (zero leakage)
     e da `central_brain_layer0_v1.joblib` sul 2026 blind.

Nota sulla causalita stretta:
  - Ogni snapshot osservativo al tempo `t_cut` utilizza esclusivamente letture 15m con `dt <= t_cut`.
  - Le armoniche stagionali (`t850_anom`, `z500_anom`) sono ricalcolate sui soli coefficienti 2025
    per piena parita live senza leakage sul 2026.
"""
from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import r5_config as r5cfg
if r5cfg.SYNOPTIC_BRAIN_DIR not in sys.path:
    sys.path.insert(0, r5cfg.SYNOPTIC_BRAIN_DIR)

import config as t02_cfg
import features_and_regimes as far
import router_config as t03_cfg
import central_brain_router as cbr


def angular_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal circular angular error in [0, 180] degrees."""
    return np.abs((np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0)


def wind_uv(ws: np.ndarray, wd_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Meteorological wind (FROM wd_deg) -> (u east, v north) in knots."""
    rad = np.deg2rad(wd_deg)
    return -ws * np.sin(rad), -ws * np.cos(rad)


def wind_dir_from_uv(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vector (u east, v north) -> meteorological FROM direction in [0, 360)."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return np.where(
        np.isfinite(u) & np.isfinite(v),
        (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0,
        np.nan,
    )


def wind_proj(ws: np.ndarray, wd_deg: np.ndarray, ref_from_deg: float) -> np.ndarray:
    """Signed projection along wind FROM `ref_from_deg`."""
    return ws * np.cos(np.deg2rad(wd_deg - ref_from_deg))


def is_r5_direction(wd_deg: np.ndarray) -> np.ndarray:
    """True when direction lies in T02 R5 sector: (345, 360] U [0, 115)."""
    wd = np.asarray(wd_deg, dtype=float)
    return np.isfinite(wd) & ((wd > r5cfg.R5_WD_MIN_WRAP) | (wd < r5cfg.R5_WD_MAX))


def _load_cfr_anemo(paths: list[str], prefix: str) -> pd.DataFrame:
    frames = []
    for p in paths:
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, sep=";")
        dt = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        raw = df.iloc[:, 1].astype(str).str.strip()
        parts = raw.str.split("/", n=1, expand=True)
        ws_ms = pd.to_numeric(parts[0].str.replace(",", ".", regex=False), errors="coerce")
        wd_deg = pd.to_numeric(parts[1].str.replace(",", ".", regex=False), errors="coerce") if parts.shape[1] > 1 else np.nan
        out = pd.DataFrame({
            "dt": dt,
            f"{prefix}_ws_kn": ws_ms * r5cfg.MS_TO_KN,
            f"{prefix}_wd_deg": wd_deg.where((wd_deg >= 0) & (wd_deg <= 360)),
        }).dropna(subset=["dt"])
        frames.append(out)
    if not frames:
        return pd.DataFrame(columns=["dt", f"{prefix}_ws_kn", f"{prefix}_wd_deg"])
    res = pd.concat(frames, ignore_index=True).drop_duplicates("dt").sort_values("dt")
    return res[(res["dt"] >= "2025-01-01") & (res["dt"] <= "2026-12-31 23:59:59")].reset_index(drop=True)


def _load_cfr_termo(paths: list[str], col_name: str) -> pd.DataFrame:
    frames = []
    for p in paths:
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, sep=";")
        dt = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        val = pd.to_numeric(df.iloc[:, 1].astype(str).str.replace(",", ".", regex=False), errors="coerce")
        frames.append(pd.DataFrame({"dt": dt, col_name: val}).dropna(subset=["dt"]))
    if not frames:
        return pd.DataFrame(columns=["dt", col_name])
    res = pd.concat(frames, ignore_index=True).drop_duplicates("dt").sort_values("dt")
    return res[(res["dt"] >= "2025-01-01") & (res["dt"] <= "2026-12-31 23:59:59")].reset_index(drop=True)


def build_r5_causal_sentinels_30m(force: bool = False) -> pd.DataFrame:
    """
    Build strictly causal 30-minute sentinel snapshots (2025-2026, Etc/GMT-1) including:
      - Vada LaMMA 3950 (ws, wg, gspread, gratio, ws_std_3h, u/v, ne/n/e, dws, p, dp3h/6h, rh, csi)
      - CFR Quercianella TOS11000513 (244m Colline Livornesi, full 2025-2026)
      - CFR Cecina TOS11000002 (full 2025-2026 + Dec 2026 live)
      - CFR Gorgona TOS11000107 (full 2025-2026)
    Every rolling window is right-closed so row at timestamp `dt` uses ONLY readings <= `dt`.
    """
    out_path = os.path.join(r5cfg.DATA_LAKE_DIR, "r5_sentinels_causal_30m_2025_2026.parquet")
    if os.path.exists(out_path) and not force:
        return pd.read_parquet(out_path)

    cfr_dir = os.path.join(r5cfg.DATA_LAKE_DIR, "cfr")
    vada_15 = far.load_vada_obs_15m()

    querc_dir = os.path.join(cfr_dir, "TOS11000513")
    querc_w = _load_cfr_anemo([
        os.path.join(querc_dir, "anemo2.csv"),  # 2025
        os.path.join(querc_dir, "anemo1.csv"),  # 2026
    ], "querc")
    querc_t = _load_cfr_termo([
        os.path.join(querc_dir, "termo2.csv"),  # 2025
        os.path.join(querc_dir, "termo1.csv"),  # 2026
    ], "querc_t_c")

    gorg_w = _load_cfr_anemo([
        os.path.join(cfr_dir, "gorgona_anemo_2025.csv"),
        os.path.join(cfr_dir, "gorgona_anemo_2026.csv"),
    ], "gorg")
    gorg_t = _load_cfr_termo([
        os.path.join(cfr_dir, "gorgona_termo_2025.csv"),
        os.path.join(cfr_dir, "gorgona_termo_2026.csv"),
    ], "gorg_t_c")

    cec_w = _load_cfr_anemo([
        os.path.join(cfr_dir, "cecina_anemo_2025.csv"),
        os.path.join(cfr_dir, "cecina_anemo_2026.csv"),
    ], "cec")
    cec_t = _load_cfr_termo([
        os.path.join(cfr_dir, "cecina_termo_2025.csv"),
        os.path.join(cfr_dir, "cecina_termo_2026.csv"),
    ], "cec_t_c")

    # Supplement Dec 2026 Cecina from tracked live sentinels
    live_p = os.path.join(r5cfg.LIVE_DATA_DIR, "sentinels_15m.csv")
    if os.path.exists(live_p):
        lv = pd.read_csv(live_p)
        lv["dt"] = pd.to_datetime(lv["time_solare"], errors="coerce")
        lv_cec = lv[(lv["code"] == "TOS11000002") & (lv["dt"] >= "2026-12-01") & (lv["dt"] <= "2026-12-31 23:59:59")]
        if not lv_cec.empty:
            max_cw = cec_w["dt"].max() if not cec_w.empty else pd.Timestamp("2025-01-01")
            add_w = pd.DataFrame({
                "dt": lv_cec["dt"],
                "cec_ws_kn": pd.to_numeric(lv_cec["ws_kn"], errors="coerce"),
                "cec_wd_deg": pd.to_numeric(lv_cec["wd_deg"], errors="coerce"),
            })
            cec_w = pd.concat([cec_w, add_w[add_w["dt"] > max_cw]], ignore_index=True).drop_duplicates("dt").sort_values("dt")
            max_ct = cec_t["dt"].max() if not cec_t.empty else pd.Timestamp("2025-01-01")
            add_t = pd.DataFrame({"dt": lv_cec["dt"], "cec_t_c": pd.to_numeric(lv_cec["temp_c"], errors="coerce")})
            cec_t = pd.concat([cec_t, add_t[add_t["dt"] > max_ct]], ignore_index=True).drop_duplicates("dt").sort_values("dt")

    idx_15 = pd.date_range("2025-01-01 00:00:00", "2026-12-31 23:45:00", freq="15min")
    m15 = pd.DataFrame({"dt": idx_15})

    v_sub = vada_15[["dt", "ws_kn", "wg_kn", "wd_deg", "p_hpa", "rh_pct", "rad_wm2", "u_kn", "v_kn"]].rename(columns={
        "ws_kn": "vada_ws_kn", "wg_kn": "vada_wg_kn", "wd_deg": "vada_wd_deg",
        "p_hpa": "vada_p_hpa", "rh_pct": "vada_rh_pct", "rad_wm2": "vada_rad_wm2",
        "u_kn": "vada_u_kn", "v_kn": "vada_v_kn",
    })
    m15 = (
        m15.merge(v_sub, on="dt", how="left")
        .merge(querc_w, on="dt", how="left")
        .merge(querc_t, on="dt", how="left")
        .merge(gorg_w, on="dt", how="left")
        .merge(gorg_t, on="dt", how="left")
        .merge(cec_w, on="dt", how="left")
        .merge(cec_t, on="dt", how="left")
    )

    # Components & projections on 15m grid (strictly point-in-time)
    for pref, ws_c, wd_c in [
        ("vada", "vada_ws_kn", "vada_wd_deg"),
        ("querc", "querc_ws_kn", "querc_wd_deg"),
        ("gorg", "gorg_ws_kn", "gorg_wd_deg"),
        ("cec", "cec_ws_kn", "cec_wd_deg"),
    ]:
        ws = m15[ws_c].values
        wd = m15[wd_c].values
        m15[f"{pref}_ne"] = wind_proj(ws, wd, 55.0)
        m15[f"{pref}_n"] = wind_proj(ws, wd, 0.0)
        m15[f"{pref}_e"] = wind_proj(ws, wd, 90.0)
        if pref != "vada":
            u, v = wind_uv(ws, wd)
            m15[f"{pref}_u_kn"] = u
            m15[f"{pref}_v_kn"] = v

    m15["vada_gspread_kn"] = (m15["vada_wg_kn"] - m15["vada_ws_kn"]).clip(lower=0.0)

    out = pd.DataFrame({"dt": m15["dt"]})
    out["date"] = out["dt"].dt.strftime("%Y-%m-%d")
    out["hour_float"] = out["dt"].dt.hour + out["dt"].dt.minute / 60.0

    # Vada strictly causal trailing features (4 slots = 1h, 12 slots = 3h)
    out["obs_vada_ws_1h"] = m15["vada_ws_kn"].rolling(4, min_periods=1).mean()
    out["obs_vada_ws_3h"] = m15["vada_ws_kn"].rolling(12, min_periods=2).mean()
    out["obs_vada_ws_std_3h"] = m15["vada_ws_kn"].rolling(12, min_periods=3).std()
    out["obs_vada_wg_1h"] = m15["vada_wg_kn"].rolling(4, min_periods=1).max()
    # Keep gspread strictly observed (NaN if live CSV lacks wg)
    out["obs_vada_gspread_1h"] = m15["vada_gspread_kn"].rolling(4, min_periods=1).mean()
    out["obs_vada_gspread_3h"] = m15["vada_gspread_kn"].rolling(12, min_periods=2).mean()
    out["obs_vada_gratio_1h"] = out["obs_vada_wg_1h"] / np.maximum(out["obs_vada_ws_1h"], 1.0)
    out["obs_vada_u_1h"] = m15["vada_u_kn"].rolling(4, min_periods=1).mean()
    out["obs_vada_v_1h"] = m15["vada_v_kn"].rolling(4, min_periods=1).mean()
    out["obs_vada_ne_1h"] = m15["vada_ne"].rolling(4, min_periods=1).mean()
    out["obs_vada_n_1h"] = m15["vada_n"].rolling(4, min_periods=1).mean()
    out["obs_vada_e_1h"] = m15["vada_e"].rolling(4, min_periods=1).mean()
    out["obs_vada_dws_1h"] = out["obs_vada_ws_1h"] - out["obs_vada_ws_1h"].shift(4)
    out["obs_vada_dws_3h"] = out["obs_vada_ws_1h"] - out["obs_vada_ws_1h"].shift(12)
    out["obs_vada_p_1h"] = m15["vada_p_hpa"].rolling(4, min_periods=1).mean()
    out["obs_vada_dp3h"] = out["obs_vada_p_1h"] - out["obs_vada_p_1h"].shift(12)
    out["obs_vada_dp6h"] = out["obs_vada_p_1h"] - out["obs_vada_p_1h"].shift(24)
    out["obs_vada_rh_1h"] = m15["vada_rh_pct"].rolling(4, min_periods=1).mean()
    rad_1h = m15["vada_rad_wm2"].rolling(4, min_periods=1).mean()
    ghi_cs = far.compute_clearsky_ghi_wm2(out["dt"])
    out["obs_vada_csi_1h"] = np.where(
        (ghi_cs >= 80.0) & np.isfinite(rad_1h),
        np.clip(rad_1h / np.maximum(ghi_cs, 1.0), 0.0, 1.3),
        np.nan,
    )

    # Quercianella (244m Colline Livornesi N)
    out["obs_querc_ws_1h"] = m15["querc_ws_kn"].rolling(4, min_periods=1).mean()
    out["obs_querc_u_1h"] = m15["querc_u_kn"].rolling(4, min_periods=1).mean()
    out["obs_querc_v_1h"] = m15["querc_v_kn"].rolling(4, min_periods=1).mean()
    out["obs_querc_ne_1h"] = m15["querc_ne"].rolling(4, min_periods=1).mean()
    out["obs_querc_n_1h"] = m15["querc_n"].rolling(4, min_periods=1).mean()
    out["obs_querc_t_1h"] = m15["querc_t_c"].rolling(4, min_periods=1).mean()

    # Cecina
    out["obs_cec_ws_1h"] = m15["cec_ws_kn"].rolling(4, min_periods=1).mean()
    out["obs_cec_ne_1h"] = m15["cec_ne"].rolling(4, min_periods=1).mean()
    out["obs_cec_t_1h"] = m15["cec_t_c"].rolling(4, min_periods=1).mean()

    # Gorgona
    out["obs_gorg_ws_1h"] = m15["gorg_ws_kn"].rolling(4, min_periods=1).mean()
    out["obs_gorg_u_1h"] = m15["gorg_u_kn"].rolling(4, min_periods=1).mean()
    out["obs_gorg_v_1h"] = m15["gorg_v_kn"].rolling(4, min_periods=1).mean()
    out["obs_gorg_ne_1h"] = m15["gorg_ne"].rolling(4, min_periods=1).mean()
    out["obs_gorg_t_1h"] = m15["gorg_t_c"].rolling(4, min_periods=1).mean()

    # Cross-station physical R5 gradients (strictly causal)
    out["obs_dT_querc_gorg_1h"] = out["obs_querc_t_1h"] - out["obs_gorg_t_1h"]
    out["obs_dT_querc_cec_1h"] = out["obs_querc_t_1h"] - out["obs_cec_t_1h"]
    out["obs_dT_cec_gorg_1h"] = out["obs_cec_t_1h"] - out["obs_gorg_t_1h"]
    out["obs_ws_diff_querc_vada_1h"] = out["obs_querc_ws_1h"] - out["obs_vada_ws_1h"]
    out["obs_ws_diff_gorg_vada_1h"] = out["obs_gorg_ws_1h"] - out["obs_vada_ws_1h"]

    # Keep exact 30-min timestamps (covers all integer hours 00..23 + 08:30!)
    out_30m = out[out["dt"].dt.minute.isin([0, 30])].reset_index(drop=True)
    for c in out_30m.columns:
        if out_30m[c].dtype == np.float64:
            out_30m[c] = out_30m[c].astype("float32")
    out_30m.to_parquet(out_path, index=False)
    return out_30m


def load_local_nwp_ar25_icon2i() -> pd.DataFrame:
    """
    Load local Vada NWP (`AROME 2.5 km` + `ICON-2I 2.2 km`) in knots (`Etc/GMT-1`)
    merging the historical archive (`2025-01-01..2026-10-20`) with the late-2026 Open-Meteo tail.
    """
    nwp_csv = os.path.join(r5cfg.DATA_LAKE_DIR, "NWP_ICON2I_AROME_VADA.csv")
    df = pd.read_csv(nwp_csv)
    df["time_solare"] = pd.to_datetime(df["time_solare"])
    tail_p = os.path.join(r5cfg.DATA_LAKE_DIR, "nwp_vada_tail_20261021_20261231.parquet")
    if os.path.exists(tail_p):
        tdf = pd.read_parquet(tail_p)
        tdf["time_solare"] = pd.to_datetime(tdf["time_solare"])
        df = pd.concat([df, tdf], ignore_index=True).drop_duplicates("time_solare").sort_values("time_solare")

    df = df[(df["time_solare"] >= "2025-01-01") & (df["time_solare"] <= "2026-12-31 23:00:00")].reset_index(drop=True)

    out = pd.DataFrame({"time_solare": df["time_solare"]})
    for tag, suf in [("ar25", "meteofrance_arome_france"), ("icon2i", "italia_meteo_arpae_icon_2i")]:
        ws = pd.to_numeric(df.get(f"wind_speed_10m_{suf}"), errors="coerce").values
        wd = pd.to_numeric(df.get(f"wind_direction_10m_{suf}"), errors="coerce").values
        wg = pd.to_numeric(df.get(f"wind_gusts_10m_{suf}"), errors="coerce").values
        u, v = wind_uv(ws, wd)
        out[f"ws_{tag}"] = ws
        out[f"wd_{tag}"] = wd
        out[f"wg_{tag}"] = wg
        out[f"u_{tag}"] = u
        out[f"v_{tag}"] = v
        out[f"ne_{tag}"] = wind_proj(ws, wd, 55.0)
        out[f"n_{tag}"] = wind_proj(ws, wd, 0.0)
        out[f"e_{tag}"] = wind_proj(ws, wd, 90.0)
        out[f"gspread_{tag}"] = np.where(np.isfinite(wg) & np.isfinite(ws), np.maximum(0.0, wg - ws), np.nan)
        out[f"gratio_{tag}"] = np.where(np.isfinite(wg) & np.isfinite(ws), wg / np.maximum(ws, 1.0), np.nan)
    return out


def compute_oof_and_blind_layer0_priors(
    win3h: pd.DataFrame,
    hourly: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute strictly leak-free Layer 0 synoptic priors `prior_P_R1..R6` (0 obs, known at 22:00 D-1):
      - On 2025: 6-fold chronological bimonthly OOF predictions of T03 `model_syn_3h` (zero in-sample leakage!)
      - On 2026: predictions from the frozen T03 artifact `central_brain_layer0_v1.joblib` (trained only on 2025).
    Interpolated smoothly from 3h block centers to hourly stamps via T03's `interpolate_3h_priors_to_hourly`.
    """
    l0_art = joblib.load(t03_cfg.ARTIFACT_PATH)
    syn_feats = l0_art["syn_3h_features"]
    cal_syn = l0_art["cal_syn_3h"]

    win3h_ctx = cbr.enrich_windows_3h_context(win3h)
    w_all = win3h_ctx.copy()

    # 2025 chronological OOF
    m25 = (w_all["year"] == 2025).values
    w25 = w_all[m25].copy().reset_index(drop=True)
    oof_25 = np.full((len(w25), len(cbr.CLASSES)), np.nan, dtype=float)
    valid25 = (w25["obs_complete"] & w25["regime"].isin(cbr.CLASSES)).values
    y25 = w25["regime"].map(cbr.CLASS_TO_IDX).fillna(-1).astype(int).values

    for fold_months in r5cfg.OOF_CV_2025_FOLDS:
        va_m = w25["month"].isin(fold_months).values
        tr_m = (~va_m) & valid25
        clf = HistGradientBoostingClassifier(**t03_cfg.HGBR_SYNOPTIC_PARAMS)
        clf.fit(w25.loc[tr_m, syn_feats], y25[tr_m])
        raw_va = clf.predict_proba(w25.loc[va_m, syn_feats])
        oof_25[va_m] = cbr.apply_calibrator(raw_va, cal_syn)

    # 2026 blind from frozen T03 artifact
    m26 = (w_all["year"] == 2026).values
    raw_26 = l0_art["model_syn_3h"].predict_proba(w_all.loc[m26, syn_feats])
    cal_26 = cbr.apply_calibrator(raw_26, cal_syn)

    priors = np.zeros((len(w_all), len(cbr.CLASSES)), dtype=float)
    priors[m25] = oof_25
    priors[m26] = cal_26
    for k, cname in enumerate(cbr.CLASSES):
        w_all[f"prior_P_{cname}"] = priors[:, k]

    # Interpolate 3h block priors smoothly onto hourly timestamps
    h_with_p = cbr.interpolate_3h_priors_to_hourly(w_all, hourly[["time_solare", "date", "hour"]].copy())
    return h_with_p[["time_solare"] + [f"prior_P_{c}" for c in cbr.CLASSES]], win3h_ctx


def build_r5_hourly_master_panel(force: bool = False) -> pd.DataFrame:
    """
    Build the complete 2025-2026 hourly master panel for R5 specialist training & blind 2026 evaluation.
    Includes all trans-Apennine synoptic features, 925/850 hPa downslope physics, multi-model NWP,
    T02 regime ground truth, T03 leak-free synoptic priors, and observed Vada targets (`ws`, `wg`, `gspread`, `wd`, `u`, `v`).
    """
    out_path = os.path.join(r5cfg.DATA_LAKE_DIR, "r5_hourly_master_2025_2026.parquet")
    if os.path.exists(out_path) and not force:
        return pd.read_parquet(out_path)

    syn_raw = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "synoptic_nw_med_2025_2026.parquet"))
    syn_raw["time_solare"] = pd.to_datetime(syn_raw["time_solare"])
    hourly_t02 = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    hourly_t02["time_solare"] = pd.to_datetime(hourly_t02["time_solare"])
    win3h_t02 = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))

    # Pivot extra R5-specific synoptic grid variables from 12pt NW-Med (`icon_eu`)
    def piv(col: str) -> pd.DataFrame:
        return syn_raw.pivot(index="time_solare", columns="point_id", values=col).sort_index()

    mslp = piv("mslp_hpa")
    t2m = piv("t2m_c")
    t850 = piv("t850_c")
    ws10 = piv("ws10_kn")
    wd10 = piv("wd10_deg")
    wg10 = piv("wg10_kn")
    ws925 = piv("ws925_kn")
    wd925 = piv("wd925_deg")
    ws850 = piv("ws850_kn")
    wd850 = piv("wd850_deg")

    idx = mslp.index
    ex = pd.DataFrame({"time_solare": idx})

    # 1. Trans-Apennine pressure gradients & Bernoulli downslope scale
    dp_pad = (0.5 * (mslp["MILANO"] + mslp["BOLOGNA"]) - mslp["VADA"]).values
    dp_bol = (mslp["BOLOGNA"] - mslp["VADA"]).values
    ex["dP_bologna_vada"] = dp_bol
    ex["dP_milano_vada"] = (mslp["MILANO"] - mslp["VADA"]).values
    ex["dP_bologna_elba"] = (mslp["BOLOGNA"] - mslp["ELBA_S"]).values
    ex["dP_padana_roma"] = (0.5 * (mslp["MILANO"] + mslp["BOLOGNA"]) - mslp["ROMA_TIR"]).values
    ex["sqrt_dP_padana"] = np.sqrt(np.maximum(0.0, dp_pad))
    ex["sqrt_dP_bologna"] = np.sqrt(np.maximum(0.0, dp_bol))
    ex["ddP_padana_3h"] = pd.Series(dp_pad).diff(3).values
    ex["ddP_bologna_3h"] = pd.Series(dp_bol).diff(3).values
    ex["dp3h_bologna"] = mslp["BOLOGNA"].diff(3).values

    # 2. Cold-air damming across Apennines & vertical thermal structure
    ex["dT2m_bologna_vada"] = (t2m["BOLOGNA"] - t2m["VADA"]).values
    ex["dT850_bologna_vada"] = (t850["BOLOGNA"] - t850["VADA"]).values

    # 3. Directional projections (N=0, NE=55, E=90) at 10m, 925, 850 hPa across Vada, Bologna, Inland, Gorgona
    u10_v, v10_v = wind_uv(ws10["VADA"].values, wd10["VADA"].values)
    ex["u10_vada_nwp"] = u10_v
    ex["v10_vada_nwp"] = v10_v
    ex["ne10_vada_nwp"] = wind_proj(ws10["VADA"].values, wd10["VADA"].values, 55.0)
    ex["n10_vada_nwp"] = wind_proj(ws10["VADA"].values, wd10["VADA"].values, 0.0)
    ex["e10_vada_nwp"] = wind_proj(ws10["VADA"].values, wd10["VADA"].values, 90.0)
    ex["gspread_iconeu_vada"] = np.maximum(0.0, wg10["VADA"].values - ws10["VADA"].values)
    ex["gratio_iconeu_vada"] = wg10["VADA"].values / np.maximum(ws10["VADA"].values, 1.0)

    ex["n925_vada"] = wind_proj(ws925["VADA"].values, wd925["VADA"].values, 0.0)
    ex["e925_vada"] = wind_proj(ws925["VADA"].values, wd925["VADA"].values, 90.0)
    ex["n850_vada"] = wind_proj(ws850["VADA"].values, wd850["VADA"].values, 0.0)
    ex["e850_vada"] = wind_proj(ws850["VADA"].values, wd850["VADA"].values, 90.0)

    ex["ws925_bologna"] = ws925["BOLOGNA"].values
    ex["ne925_bologna"] = wind_proj(ws925["BOLOGNA"].values, wd925["BOLOGNA"].values, 55.0)
    ex["ws925_inland"] = ws925["INLAND_TOS"].values
    ex["ne925_inland"] = wind_proj(ws925["INLAND_TOS"].values, wd925["INLAND_TOS"].values, 55.0)
    ex["ws10_bologna_nwp"] = ws10["BOLOGNA"].values
    ex["ne10_bologna_nwp"] = wind_proj(ws10["BOLOGNA"].values, wd10["BOLOGNA"].values, 55.0)
    ex["ws10_inland_nwp"] = ws10["INLAND_TOS"].values
    ex["ne10_inland_nwp"] = wind_proj(ws10["INLAND_TOS"].values, wd10["INLAND_TOS"].values, 55.0)
    ex["wg10_inland_nwp"] = wg10["INLAND_TOS"].values
    ex["ne10_gorgona_nwp"] = wind_proj(ws10["GORGONA"].values, wd10["GORGONA"].values, 55.0)

    # Merge onto T02 hourly panel + window regime labels + local NWP + leak-free T03 priors
    df = hourly_t02.merge(ex, on="time_solare", how="left")
    df = df.merge(
        win3h_t02[["date", "block_id", "regime", "obs_complete", "r1_sub"]],
        on=["date", "block_id"],
        how="left",
    )

    # Recompute strictly causal 2025-fitted seasonal harmonics for t850_anom & z500_anom (zero 2026 leakage)
    m25 = (df["year"] == 2025).values
    c_t850 = cbr.fit_harmonic_coefs(df.loc[m25, "doy"].values, df.loc[m25, "t850_vada"].values)
    c_z500 = cbr.fit_harmonic_coefs(df.loc[m25, "doy"].values, df.loc[m25, "z500_vada"].values)
    ang = 2.0 * np.pi * df["doy"].values / 365.25
    X_h = np.column_stack([np.ones_like(ang), np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)])
    df["t850_anom"] = df["t850_vada"].values - (X_h @ np.asarray(c_t850))
    df["z500_anom"] = df["z500_vada"].values - (X_h @ np.asarray(c_z500))

    # Downslope & vertical mixing proxies
    df["lapse_sfc_925"] = df["t2m_vada"] - df["t925_vada"]
    df["shear_925_10_vada"] = df["ws925_vada"] - df["ws10_vada_nwp"]
    df["shear_850_10_vada"] = df["ws850_vada"] - df["ws10_vada_nwp"]
    df["shear_ne_925_10_vada"] = df["ne925_vada"] - df["ne10_vada_nwp"]
    # Composite physical downslope index: trans-Apennine pressure drive * 925 hPa NE flow * cold drainage boost
    df["downslope_index_r5"] = (
        np.maximum(0.0, df["dP_padana_tir"])
        * np.maximum(0.0, df["ne925_vada"])
        * (1.0 + 0.05 * np.clip(-df["t850_anom"], -6.0, 12.0))
    )

    # Merge local high-res NWP (AROME 2.5 km + ICON-2I 2.2 km)
    nwp_loc = load_local_nwp_ar25_icon2i()
    df = df.merge(nwp_loc, on="time_solare", how="left")

    # Multi-model NWP consensus & spread (handles missing ICON-2I in Jan-Mar 2025 seamlessly)
    ws_stack = np.column_stack([df["ws10_vada_nwp"].values, df["ws_ar25"].values, df["ws_icon2i"].values])
    wg_stack = np.column_stack([df["wg10_vada_nwp"].values, df["wg_ar25"].values, df["wg_icon2i"].values])
    gsp_stack = np.column_stack([df["gspread_iconeu_vada"].values, df["gspread_ar25"].values, df["gspread_icon2i"].values])
    u_stack = np.column_stack([df["u10_vada_nwp"].values, df["u_ar25"].values, df["u_icon2i"].values])
    v_stack = np.column_stack([df["v10_vada_nwp"].values, df["v_ar25"].values, df["v_icon2i"].values])
    ne_stack = np.column_stack([df["ne10_vada_nwp"].values, df["ne_ar25"].values, df["ne_icon2i"].values])

    df["nwp_ws_mean"] = np.nanmean(ws_stack, axis=1)
    df["nwp_ws_std"] = np.nanstd(ws_stack, axis=1)
    df["nwp_wg_mean"] = np.nanmean(wg_stack, axis=1)
    df["nwp_gspread_mean"] = np.nanmean(gsp_stack, axis=1)
    df["nwp_u_mean"] = np.nanmean(u_stack, axis=1)
    df["nwp_v_mean"] = np.nanmean(v_stack, axis=1)
    df["nwp_ne_mean"] = np.nanmean(ne_stack, axis=1)
    df["nwp_wd_mean"] = wind_dir_from_uv(df["nwp_u_mean"].values, df["nwp_v_mean"].values)
    df["nwp_ws_ar25_minus_eu"] = df["ws_ar25"] - df["ws10_vada_nwp"]
    df["nwp_ws_ic2i_minus_ar25"] = df["ws_icon2i"] - df["ws_ar25"]

    # Adjacent-hour NWP trajectory (100% forecast, known at T_2200)
    df["nwp_ws_prev1h"] = df["nwp_ws_mean"].shift(1).fillna(df["nwp_ws_mean"])
    df["nwp_ws_next1h"] = df["nwp_ws_mean"].shift(-1).fillna(df["nwp_ws_mean"])
    df["nwp_ws_d1h_fwd"] = df["nwp_ws_next1h"] - df["nwp_ws_mean"]

    # Daily daytime NWP summaries (100% forecast, known at T_2200)
    day_m = df["hour"].between(6, 20)
    d_agg = df[day_m].groupby("date", as_index=False).agg(
        day_mean_dP_padana_tir=("dP_padana_tir", "mean"),
        day_max_dP_padana_tir=("dP_padana_tir", "max"),
        day_max_dT_land_sea=("dT_land_sea", "max"),
        day_min_t850_anom=("t850_anom", "min"),
        day_max_ne925_vada=("ne925_vada", "max"),
    )
    df = df.merge(d_agg, on="date", how="left")
    df["is_thermal_day"] = (
        df["month"].isin(t03_cfg.THERMAL_REGIME_CONFIG["warm_months"])
        | (df["day_max_dT_land_sea"] >= t03_cfg.THERMAL_REGIME_CONFIG["max_day_dt_land_sea_min_c"])
    )
    df["is_thermal_day_num"] = df["is_thermal_day"].astype(float)

    # Leak-free Layer 0 synoptic priors (OOF on 2025, frozen artifact on 2026)
    priors_h, _ = compute_oof_and_blind_layer0_priors(win3h_t02, df)
    df = df.merge(priors_h, on="time_solare", how="left")

    # Observed targets for R5 evaluation
    df["gspread_obs"] = np.where(
        np.isfinite(df["wg_obs_max"]) & np.isfinite(df["ws_obs_mean"]),
        np.maximum(0.0, df["wg_obs_max"] - df["ws_obs_mean"]),
        np.nan,
    )

    df.to_parquet(out_path, index=False)
    return df


def attach_causal_obs_r5(
    target_df: pd.DataFrame,
    sent_30m: pd.DataFrame,
    master_hourly: pd.DataFrame,
    cutoff_h: float | None = None,
    rolling_live: bool = False,
    lead_hours_live: float = 0.0,
) -> pd.DataFrame:
    """
    Attach strictly causal sentinel observations & model-obs innovations to `target_df`:
      - If `cutoff_h is None` and not `rolling_live` (e.g. `T_2200` or sensor outage):
        all causal obs features are NaN.
      - If `cutoff_h` is given (e.g. `7.0`, `8.5`, `11.0`):
        attaches sentinel snapshot at `(date, hour_float == cutoff_h)` (uses ONLY readings <= cutoff_h!).
      - If `rolling_live=True`:
        for each target row at `(date, hour)`, attaches snapshot at `hour - lead_hours_live`
        (default `lead_hours_live=1.0` for strict causal +1h ahead nowcast, or `0.0` for live T0 update
        using observations ending at `hour:00` — note `obs_ws_1h` at `H:00` uses `(H-1h, H]`, whereas
        target hour `H` averages `[H:00, H:45]`, so `lead_hours_live=1.0` guarantees ZERO overlap!).
    """
    df = target_df.copy().reset_index(drop=True)
    obs_cols = [c for c in r5cfg.CAUSAL_OBS_R5_FEATURES if c not in ("obs_lead_hours", "obs_is_past_or_now")]
    raw_sent_cols = [c for c in obs_cols if c in sent_30m.columns]

    if not rolling_live and cutoff_h is None:
        df["obs_lead_hours"] = np.nan
        df["obs_is_past_or_now"] = 0.0
        for c in obs_cols:
            df[c] = np.nan
        return df

    # Build NWP lookup at cutoff time for exact causal innovations (Obs - NWP at cutoff_h!)
    nwp_lu = master_hourly[["date", "hour", "nwp_ws_mean", "nwp_wg_mean", "nwp_gspread_mean", "nwp_u_mean", "nwp_v_mean", "mslp_vada"]].copy()

    if rolling_live:
        # Strict causal lag: snapshot timestamp is `time_solare - lead_hours_live`
        # Wait: target bin `H` contains 15m slots H:00, H:15, H:30, H:45.
        # Snapshot at `H:00` uses (H-1h, H:00] which touches H:00!
        # To guarantee ZERO timestamp overlap with target bin H, use `snap_dt = time_solare - max(lead_hours_live, 0.5)h`
        # when lead_hours_live == 0 we use `H - 0.5h` (which ends at H-30m, strictly BEFORE H:00!).
        eff_lag = max(float(lead_hours_live), 0.5)
        df["_snap_dt"] = pd.to_datetime(df["time_solare"]) - pd.to_timedelta(eff_lag, unit="h")
        df["_snap_hr_nwp"] = df["_snap_dt"].dt.floor("h")
        snap = sent_30m[["dt"] + raw_sent_cols].rename(columns={"dt": "_snap_dt"})
        df = df.merge(snap, on="_snap_dt", how="left")

        nwp_snap = master_hourly[["time_solare", "nwp_ws_mean", "nwp_wg_mean", "nwp_gspread_mean", "nwp_u_mean", "nwp_v_mean", "mslp_vada"]].rename(
            columns={
                "time_solare": "_snap_hr_nwp",
                "nwp_ws_mean": "_nwp_ws_cut",
                "nwp_wg_mean": "_nwp_wg_cut",
                "nwp_gspread_mean": "_nwp_gsp_cut",
                "nwp_u_mean": "_nwp_u_cut",
                "nwp_v_mean": "_nwp_v_cut",
                "mslp_vada": "_nwp_p_cut",
            }
        )
        df = df.merge(nwp_snap, on="_snap_hr_nwp", how="left")
        df["obs_lead_hours"] = float(eff_lag)
        df["obs_is_past_or_now"] = 0.0
        df = df.drop(columns=["_snap_dt", "_snap_hr_nwp"])
    else:
        # Fixed daily checkpoint cutoff (e.g. 07:00, 08:30, 11:00)
        # Strict causality: for target hours < cutoff_h, we still only know obs <= cutoff_h
        # (and for evaluation we compute metrics strictly on forecast hours >= ceil(cutoff_h) as well as full daytime!)
        snap = sent_30m[np.isclose(sent_30m["hour_float"].values, float(cutoff_h), atol=1e-3)][["date"] + raw_sent_cols].drop_duplicates("date")
        df = df.merge(snap, on="date", how="left")

        cut_hr_int = int(np.floor(float(cutoff_h)))
        nwp_cut = nwp_lu[nwp_lu["hour"] == cut_hr_int].drop(columns=["hour"]).drop_duplicates("date").rename(columns={
            "nwp_ws_mean": "_nwp_ws_cut",
            "nwp_wg_mean": "_nwp_wg_cut",
            "nwp_gspread_mean": "_nwp_gsp_cut",
            "nwp_u_mean": "_nwp_u_cut",
            "nwp_v_mean": "_nwp_v_cut",
            "mslp_vada": "_nwp_p_cut",
        })
        df = df.merge(nwp_cut, on="date", how="left")
        df["obs_lead_hours"] = df["hour"].astype(float) - float(cutoff_h)
        df["obs_is_past_or_now"] = (df["hour"].astype(float) <= float(cutoff_h)).astype(float)

    # Causal innovations at cutoff time
    df["innov_ws_vada"] = df["obs_vada_ws_1h"] - df["_nwp_ws_cut"]
    df["innov_wg_vada"] = df["obs_vada_wg_1h"] - df["_nwp_wg_cut"]
    df["innov_gspread_vada"] = df["obs_vada_gspread_1h"] - df["_nwp_gsp_cut"]
    df["innov_u_vada"] = df["obs_vada_u_1h"] - df["_nwp_u_cut"]
    df["innov_v_vada"] = df["obs_vada_v_1h"] - df["_nwp_v_cut"]
    df["innov_p_vada"] = df["obs_vada_p_1h"] - df["_nwp_p_cut"]
    df = df.drop(columns=["_nwp_ws_cut", "_nwp_wg_cut", "_nwp_gsp_cut", "_nwp_u_cut", "_nwp_v_cut", "_nwp_p_cut"])
    return df


if __name__ == "__main__":
    sent = build_r5_causal_sentinels_30m(force="--force" in sys.argv)
    master = build_r5_hourly_master_panel(force="--force" in sys.argv)
    print(f"[OK] R5 causal sentinels 30m: {len(sent):,} rows x {len(sent.columns)} cols")
    for yr in [2025, 2026]:
        s = sent[sent["dt"].dt.year == yr]
        print(f"  Sentinels {yr}: vada_ws={s['obs_vada_ws_1h'].notna().mean()*100:.1f}%, "
              f"querc_ws={s['obs_querc_ws_1h'].notna().mean()*100:.1f}%, "
              f"querc_t={s['obs_querc_t_1h'].notna().mean()*100:.1f}%, "
              f"cec_ws={s['obs_cec_ws_1h'].notna().mean()*100:.1f}%, "
              f"gorg_ws={s['obs_gorg_ws_1h'].notna().mean()*100:.1f}%")
    print(f"[OK] R5 hourly master panel: {len(master):,} rows x {len(master.columns)} cols")
    # Quick 2025-only Quercianella physics check on R5
    m25 = master[(master["year"] == 2025) & (master["hour"].between(6, 20)) & (master["obs_n15"] >= 3) & (master["regime"] == "R5")]
    m25_live = attach_causal_obs_r5(m25, sent, master, rolling_live=True, lead_hours_live=1.0)
    print("  2025 R5 +1h causal sentinel correlations with ws_obs_mean / gspread_obs:")
    for c in ["obs_vada_ws_1h", "obs_vada_gspread_1h", "obs_querc_ws_1h", "obs_querc_ne_1h", "obs_dT_querc_cec_1h", "obs_dT_querc_gorg_1h", "obs_cec_ws_1h", "obs_gorg_ws_1h"]:
        print(f"    {c:24s}: r(ws)={m25_live['ws_obs_mean'].corr(m25_live[c]):+.3f} | r(gspread)={m25_live['gspread_obs'].corr(m25_live[c]):+.3f}")

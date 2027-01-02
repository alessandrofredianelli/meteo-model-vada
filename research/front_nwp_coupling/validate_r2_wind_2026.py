"""
Validazione Rigorosa T04b — Specialista Vento R2 (Fronte / Perturbato) + Verifica 31/12/2026
=============================================================================================
Chiude il Gate 2 di `docs/TASKS.md`:
  1. Verifica diretta sul fronte `2026-12-31` (`09:30-14:30` solare):
     - `T04 warped_vada_forecast` vs `ICON-2I`, `AROME 2.5`, `ICON-EU`, `ECMWF IFS` grezzi,
       `Unified v6.1`, `Specialista R2` base e `Specialista R2 + T04 Warping` contro
       Vada 3950 15m (`MAE vento kn`, `MAE direzione °`, `MAE raffiche kn`, `timing rotazione min`).
  2. Benchmark multi-evento su tutte le finestre/giorni `R2` del `2026` blind
     (`Train 2025 -> Test 2026`, incluso `2026-10-08` e tutte e 4 le stagioni):
     - Confronto 1:1 contro `ICON-EU`, `ICON-2I`, `AROME 2.5`, `NWP Raw Mean` e `Unified v6.1`
       su `MAE/RMSE/Bias vento`, `MAE direzione`, `MAE raffiche`, `copertura Conformal 50/80%`
       e `errore timing rotazione frontale (min)`.
  3. Verifica Zero Regressione su `R1` (`GEMINI.md`):
     - 16 giornate Maestrale Giugno 2026 + 8 giorni campione via Layer 0 (`T03`).
  4. Profiling RAM/Latenza per Cloud Run `1Gi` + Cruscotto diagnostico 4 pannelli.

Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`).
"""
from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
import tracemalloc
import warnings
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(MODULE_DIR))
SYN_DIR = os.path.join(BASE_DIR, "research", "synoptic_brain")
V61_DIR = os.path.join(BASE_DIR, "cloud_run_v61")

for p in (MODULE_DIR, SYN_DIR, V61_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import r2_wind_config as cfg
import r2_wind_features as r2f
import r2_wind_specialist as r2s
import config as t02_cfg
import features_and_regimes as far
import sentinel_loader as sload
import central_brain_router as cbr
import routing_rules as rrules
import inference_v61 as v61


# ---------------------------------------------------------------------------
# 1. Helper Metriche
# ---------------------------------------------------------------------------
def eval_metrics(
    y_ws: np.ndarray,
    p_ws: np.ndarray,
    y_wd: np.ndarray | None = None,
    p_wd: np.ndarray | None = None,
    y_wg: np.ndarray | None = None,
    p_wg: np.ndarray | None = None,
    hw50: np.ndarray | None = None,
    hw80: np.ndarray | None = None,
) -> dict[str, Any]:
    yw = np.asarray(y_ws, dtype=float)
    pw = np.asarray(p_ws, dtype=float)
    ok = np.isfinite(yw) & np.isfinite(pw)
    if ok.sum() == 0:
        return {"n": 0}
    err = pw[ok] - yw[ok]
    res: dict[str, Any] = {
        "n": int(ok.sum()),
        "ws_mae": round(float(np.mean(np.abs(err))), 3),
        "ws_rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "ws_bias": round(float(np.mean(err)), 3),
    }
    if y_wd is not None and p_wd is not None:
        yd, pd_ = np.asarray(y_wd, dtype=float), np.asarray(p_wd, dtype=float)
        okd = ok & np.isfinite(yd) & np.isfinite(pd_)
        if okd.sum() > 0:
            res["wd_mae_deg"] = round(float(np.mean(r2f.circular_abs_diff_deg(pd_[okd], yd[okd]))), 1)
            res["wd_bias_deg"] = round(float(np.mean(r2f.signed_angular_diff_deg(pd_[okd], yd[okd]))), 1)
    if y_wg is not None and p_wg is not None:
        yg, pg = np.asarray(y_wg, dtype=float), np.asarray(p_wg, dtype=float)
        okg = ok & np.isfinite(yg) & np.isfinite(pg)
        if okg.sum() > 0:
            eg = pg[okg] - yg[okg]
            res["wg_mae"] = round(float(np.mean(np.abs(eg))), 3)
            res["wg_bias"] = round(float(np.mean(eg)), 3)
    if hw50 is not None and hw80 is not None:
        h5, h8 = np.asarray(hw50, dtype=float), np.asarray(hw80, dtype=float)
        okc = ok & np.isfinite(h5) & np.isfinite(h8)
        if okc.sum() > 0:
            ae = np.abs(pw[okc] - yw[okc])
            res["cov50_pct"] = round(float(np.mean(ae <= h5[okc]) * 100.0), 1)
            res["cov80_pct"] = round(float(np.mean(ae <= h8[okc]) * 100.0), 1)
            res["hw50_mean"] = round(float(np.mean(h5[okc])), 2)
            res["hw80_mean"] = round(float(np.mean(h8[okc])), 2)
    return res


def _crossing_time_min(hours: np.ndarray, wd_deg: np.ndarray, target_deg: float = 220.0) -> float | None:
    """
    Trova il primo istante (minuti da mezzanotte solare) in cui la direzione del vento
    attraversa `target_deg` in senso orario (da S/SE < target_deg verso SW/W >= target_deg),
    con interpolazione lineare tra nodi adiacenti.
    """
    for i in range(len(hours) - 1):
        d0, d1 = wd_deg[i], wd_deg[i + 1]
        if not (np.isfinite(d0) and np.isfinite(d1)):
            continue
        if 110.0 <= d0 < target_deg <= d1 <= 330.0:
            frac = (target_deg - d0) / max(d1 - d0, 1e-6)
            return float((hours[i] + frac * (hours[i + 1] - hours[i])) * 60.0)
    return None


def _fmt_min_hm(m: float | None) -> str:
    if m is None or not np.isfinite(m):
        return "-"
    mi = int(round(m))
    return f"{mi // 60:02d}:{mi % 60:02d}"


# ---------------------------------------------------------------------------
# 2. Parte 1 — Verifica Diretta sul Fronte 31/12/2026 (09:30–14:30 solare)
# ---------------------------------------------------------------------------
def evaluate_front_2026_12_31(
    spec: r2s.R2FrontWindSpecialist,
    df_all: pd.DataFrame,
    sent_lookup: dict[pd.Timestamp, dict[str, float]],
    t04_json_path: str = "/tmp/t04_31dec_validation.json",
    nwp_live_path: str | None = None,
) -> dict[str, Any]:
    """
    Confronto diretto sul fronte del 31/12/2026:
      - `warped_vada_forecast` (T04) vs `ICON-2I`, `AROME 2.5`, `ICON-EU`, `ECMWF IFS` grezzi
      - `Unified v6.1` (da Cloud Run /api/day)
      - `Specialista R2` (base & con hook Time-Warping T04)
      contro Vada 3950 15m (`11:45-12:30` passaggio frontale reale) e timing rotazione
      reale `11:45` solare (confermato da Vada 3950 + CFR Cecina + CFR Gorgona).
    """
    if nwp_live_path is None:
        nwp_live_path = os.path.join(cfg.DATA_LAKE_DIR, "nwp_vada_2026_12_31_live.parquet")
    om = pd.read_parquet(nwp_live_path)
    om["dt"] = pd.to_datetime(om["time"])
    om["hour"] = om["dt"].dt.hour + om["dt"].dt.minute / 60.0

    with open(t04_json_path, "r", encoding="utf-8") as f:
        t04_data = json.load(f)
    frames = t04_data["front_2026_12_31"]
    agg_t04 = t04_data["aggregate_front_model_stats"]

    # Osservazioni Vada 3950 15m sul 31/12/2026
    v_csv = pd.read_csv(os.path.join(cfg.LIVE_DATA_DIR, "vada_lamma_15m.csv"))
    v_csv["dt"] = pd.to_datetime(v_csv["time_solare"])
    v31 = v_csv[v_csv["dt"].dt.strftime("%Y-%m-%d") == "2026-12-31"].sort_values("dt").copy()
    v31["hr"] = v31["dt"].dt.hour + v31["dt"].dt.minute / 60.0
    v31["wg_proxy"] = v31["ws_kn"] * 1.25  # nota: LaMMA PNG live espone solo ws medio 15m
    v31_front = v31[v31["hr"].between(11.5, 13.0)].copy()  # 11:45, 12:00, 12:15, 12:30 (passaggio esatto)

    # Timing reale rotazione frontale (S/SE < 205 -> SW/W >= 220):
    # Vada 3950 salta a 270 deg alle 11:45 (poi 225 deg 12:00-12:30);
    # CFR Cecina (5 km E) salta da 195 deg (11:30) -> 237 deg (11:45) -> 260 deg (12:00) con -1.6 C!
    obs_rot_min = 11 * 60 + 45  # 11:45 solare (705 min)

    # Prepara DataFrame giornata 31/12 con NWP live (AR25 + ICON-2I + ICON-EU) per Specialista R2
    d31 = df_all[df_all["date"] == "2026-12-31"].copy().reset_index(drop=True)
    om_m = om.set_index("dt")
    for pref, suf in [("ar25", "meteofrance_arome_france"), ("icon2i", "italia_meteo_arpae_icon_2i"), ("iconeu", "icon_eu")]:
        ws_v = d31["time_solare"].map(om_m[f"wind_speed_10m_{suf}"]).values.astype(float)
        wd_v = d31["time_solare"].map(om_m[f"wind_direction_10m_{suf}"]).values.astype(float)
        wg_v = d31["time_solare"].map(om_m[f"wind_gusts_10m_{suf}"]).values.astype(float)
        u_v, v_v = far.wind_uv_from_ws_wd(ws_v, wd_v)
        d31[f"{pref}_ws"] = ws_v
        d31[f"{pref}_wd"] = wd_v
        d31[f"{pref}_wg"] = wg_v
        d31[f"{pref}_u"] = u_v
        d31[f"{pref}_v"] = v_v
        d31[f"{pref}_gsp"] = np.maximum(0.0, wg_v - ws_v)
    anc31 = r2f.compute_multi_nwp_anchor(
        d31["ar25_ws"].values, d31["ar25_wd"].values, d31["ar25_wg"].values,
        d31["icon2i_ws"].values, d31["icon2i_wd"].values, d31["icon2i_wg"].values,
        d31["iconeu_ws"].values, d31["iconeu_wd"].values, d31["iconeu_wg"].values,
    )
    for k, v in anc31.items():
        d31[k] = v

    # Frame T04 pre-frontale rappresentativo alle 10:30 solare (1h15m prima del passaggio su Vada!)
    fr_1030 = next(fr for fr in frames if fr["meta"]["t0_solare"].endswith("10:30"))
    # Calcola previsioni Specialista R2 (base T_0830 e + T04 Warping @ 10:30)
    pred_r2_base = spec.predict_causal(d31, sent_lookup, mode="checkpoint", cutoff_h=8.5)
    pred_r2_warp = spec.predict_with_t04_warping(d31, fr_1030, sent_lookup=sent_lookup, cutoff_h=10.5)

    # Helper per interpolare una serie oraria (0..23h) sugli istanti 15m di Vada 31/12
    hrs24 = d31["hour"].values.astype(float)
    eval_hrs = v31_front["hr"].values.astype(float)
    y_ws = v31_front["ws_kn"].values.astype(float)
    y_wd = v31_front["wd_deg"].values.astype(float)
    y_wg_proxy = v31_front["wg_proxy"].values.astype(float)

    def _interp_wind(ws_h: np.ndarray, wd_h: np.ndarray, wg_h: np.ndarray | None, dt_shift_min: float = 0.0):
        u_h, v_h = far.wind_uv_from_ws_wd(ws_h, wd_h)
        q_hrs = eval_hrs + dt_shift_min / 60.0
        ws_i = np.interp(q_hrs, hrs24, ws_h)
        u_i = np.interp(q_hrs, hrs24, u_h)
        v_i = np.interp(q_hrs, hrs24, v_h)
        _, wd_i = r2f.uv_to_ws_wd(u_i, v_i)
        wg_i = np.interp(q_hrs, hrs24, wg_h) if wg_h is not None else None
        # Crossing rotation time (hours 8..16)
        sl = (hrs24 >= 8) & (hrs24 <= 16)
        rot_raw = _crossing_time_min(hrs24[sl], wd_h[sl], target_deg=220.0)
        rot_m = (rot_raw - dt_shift_min) if rot_raw is not None else None
        return ws_i, wd_i, wg_i, rot_m

    rows_31 = {}
    for label, suf, t04_k in [
        ("AROME 2.5 raw", "meteofrance_arome_france", "arome_25"),
        ("ICON-2I raw", "italia_meteo_arpae_icon_2i", "icon_2i"),
        ("ICON-EU raw", "icon_eu", "icon_eu"),
        ("ECMWF IFS raw", "ecmwf_ifs025", "ecmwf_ifs"),
    ]:
        ws_h = om[f"wind_speed_10m_{suf}"].values.astype(float)
        wd_h = om[f"wind_direction_10m_{suf}"].values.astype(float)
        wg_h = om[f"wind_gusts_10m_{suf}"].values.astype(float)
        ws_i, wd_i, wg_i, rot_m = _interp_wind(ws_h, wd_h, wg_h, 0.0)
        m_raw = eval_metrics(y_ws, ws_i, y_wd, wd_i, y_wg_proxy, wg_i)
        m_raw["rot_solare"] = _fmt_min_hm(rot_m)
        m_raw["rot_err_min"] = round(rot_m - obs_rot_min, 1) if rot_m is not None else None
        rows_31[label] = m_raw

        # Versione single-model warped con Δt_m medio di T04 (per isolare l'effetto del solo time-warping!)
        dt_m = float(agg_t04[t04_k]["dt_mean_min"])
        ws_w, wd_w, wg_w, rot_w = _interp_wind(ws_h, wd_h, wg_h, dt_m)
        m_w = eval_metrics(y_ws, ws_w, y_wd, wd_w, y_wg_proxy, wg_w)
        m_w["dt_applied_min"] = dt_m
        m_w["rot_solare"] = _fmt_min_hm(rot_w)
        m_w["rot_err_min"] = round(rot_w - obs_rot_min, 1) if rot_w is not None else None
        rows_31[f"{label.replace(' raw', '')} + T04 warp ({dt_m:+.0f}m)"] = m_w

    # T04 warped_vada_forecast (raw_ensemble vs warped_weighted_ensemble dai frame T04 09:30..12:30!)
    raw_ens_pairs, warp_ens_pairs = [], []
    for fr in frames:
        t0_str = fr["meta"]["t0_solare"]
        t0_dt = pd.Timestamp(t0_str)
        for fc in fr["warped_vada_forecast"]:
            tf_dt = pd.Timestamp(fc["time_solare"])
            if tf_dt in set(v31_front["dt"]):
                row_obs = v31_front[v31_front["dt"] == tf_dt].iloc[0]
                raw_ens_pairs.append((row_obs["ws_kn"], fc["raw_ensemble"]["ws10_kn"], row_obs["wd_deg"], fc["raw_ensemble"]["wd10_deg"], fc["horizon_min"]))
                warp_ens_pairs.append((row_obs["ws_kn"], fc["warped_weighted_ensemble"]["ws10_kn"], row_obs["wd_deg"], fc["warped_weighted_ensemble"]["wd10_deg"], fc["horizon_min"]))

    if raw_ens_pairs:
        arr_r = np.array(raw_ens_pairs, dtype=float)
        arr_w = np.array(warp_ens_pairs, dtype=float)
        m_t04_raw = eval_metrics(arr_r[:, 0], arr_r[:, 1], arr_r[:, 2], arr_r[:, 3])
        m_t04_warp = eval_metrics(arr_w[:, 0], arr_w[:, 1], arr_w[:, 2], arr_w[:, 3])
        # Timing rotazione dai frame T04 (serie t0 + 0m..+180m emessa alle 09:30/10:30)
        f_hrs = np.array([pd.Timestamp(fc["time_solare"]).hour + pd.Timestamp(fc["time_solare"]).minute / 60.0 for fc in fr_1030["warped_vada_forecast"]])
        f_wd_r = np.array([fc["raw_ensemble"]["wd10_deg"] for fc in fr_1030["warped_vada_forecast"]], dtype=float)
        f_wd_w = np.array([fc["warped_weighted_ensemble"]["wd10_deg"] for fc in fr_1030["warped_vada_forecast"]], dtype=float)
        rot_tr = _crossing_time_min(f_hrs, f_wd_r, 220.0)
        rot_tw = _crossing_time_min(f_hrs, f_wd_w, 220.0)
        m_t04_raw["rot_solare"] = _fmt_min_hm(rot_tr)
        m_t04_raw["rot_err_min"] = round(rot_tr - obs_rot_min, 1) if rot_tr is not None else None
        m_t04_warp["rot_solare"] = _fmt_min_hm(rot_tw)
        m_t04_warp["rot_err_min"] = round(rot_tw - obs_rot_min, 1) if rot_tw is not None else None
        rows_31["T04 Raw Ensemble (4-mod box)"] = m_t04_raw
        rows_31["T04 Warped Ensemble (4-mod box)"] = m_t04_warp

    # Unified v6.1 sul 31/12 (da /tmp/cloudrun_2026_12_31.json se presente)
    cr_path = "/tmp/cloudrun_2026_12_31.json"
    if os.path.exists(cr_path):
        with open(cr_path, "r", encoding="utf-8") as f:
            cr = json.load(f)
        med13 = np.array([np.nan if v is None else float(v) for v in cr["forecast"]["med"]], dtype=float)
        v61_ws_i = np.interp(eval_hrs, np.array(cfg.HOURS_CURVE, dtype=float), med13)
        rows_31["Unified v6.1 (Cloud Run live)"] = eval_metrics(y_ws, v61_ws_i)

    # Specialista R2 (base T_0830) e Specialista R2 + T04 Warping (@ 10:30)
    for lbl, pr_dict in [
        ("Specialista R2 (base T_0830)", pred_r2_base),
        ("Specialista R2 + T04 Warping (10:30)", pred_r2_warp),
    ]:
        ws_i, wd_i, wg_i, rot_m = _interp_wind(pr_dict["ws_kn"], pr_dict["wd_deg"], pr_dict["wg_kn"], 0.0)
        m_s = eval_metrics(y_ws, ws_i, y_wd, wd_i, y_wg_proxy, wg_i)
        m_s["rot_solare"] = _fmt_min_hm(rot_m)
        m_s["rot_err_min"] = round(rot_m - obs_rot_min, 1) if rot_m is not None else None
        rows_31[lbl] = m_s

    return {
        "date": "2026-12-31",
        "obs_vada_front_slots": v31_front[["time_solare", "ws_kn", "wd_deg", "press_hpa"]].to_dict(orient="records"),
        "obs_rotation_solare": "11:45",
        "note_gust_31dec": "LaMMA PNG live 31/12 espone solo vento medio 15m (outage da 12:30); wg_proxy = 1.25*ws usato solo a fini diagnostici sul 31/12; sul benchmark blind 2026 R2 le raffiche sono 100% misurate (Vento_Massima).",
        "metrics_by_model": rows_31,
        "series_plot": {
            "hours": [int(h) for h in hrs24[8:17]],
            "ar25_ws": [round(float(x), 2) for x in om["wind_speed_10m_meteofrance_arome_france"].values[8:17]],
            "icon2i_ws": [round(float(x), 2) for x in om["wind_speed_10m_italia_meteo_arpae_icon_2i"].values[8:17]],
            "iconeu_ws": [round(float(x), 2) for x in om["wind_speed_10m_icon_eu"].values[8:17]],
            "ecmwf_ws": [round(float(x), 2) for x in om["wind_speed_10m_ecmwf_ifs025"].values[8:17]],
            "r2_base_ws": [round(float(x), 2) for x in pred_r2_base["ws_kn"][8:17]],
            "r2_warp_ws": [round(float(x), 2) for x in pred_r2_warp["ws_kn"][8:17]],
            "r2_base_wd": [round(float(x), 1) for x in pred_r2_base["wd_deg"][8:17]],
            "r2_warp_wd": [round(float(x), 1) for x in pred_r2_warp["wd_deg"][8:17]],
            "icon2i_wd": [round(float(x), 1) for x in om["wind_direction_10m_italia_meteo_arpae_icon_2i"].values[8:17]],
            "ar25_wd": [round(float(x), 1) for x in om["wind_direction_10m_meteofrance_arome_france"].values[8:17]],
        },
    }


# ---------------------------------------------------------------------------
# 3. Pre-calcolo `Unified v6.1` standalone & Layer 0 (`T03`) su Blind 2026
# ---------------------------------------------------------------------------
def compute_v61_and_layer0_2026(
    df26: pd.DataFrame,
    obs_15m: pd.DataFrame,
    nwp_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calcola in sola lettura le previsioni `Unified v6.1` (`T_2200`, `T_0830`, `NOW +1h`)
    e i pesi Layer 0 (`T03` @ `T_0830`) su tutte le date del 2026 blind con dati NWP.
    Salva cache leggera in `data_lake/t04b_v61_l0_2026_cache.parquet`.
    """
    cache_p = os.path.join(cfg.DATA_LAKE_DIR, "t04b_v61_l0_2026_cache.parquet")
    if os.path.exists(cache_p):
        cached = pd.read_parquet(cache_p)
        cached["time_solare"] = pd.to_datetime(cached["time_solare"])
        return cached, cached

    nwp26 = nwp_raw[nwp_raw["time_solare"].dt.year == 2026].copy()
    nwp26["date"] = nwp26["time_solare"].dt.strftime("%Y-%m-%d")
    nwp_by_d = {d: g for d, g in nwp26.groupby("date")}

    o26 = obs_15m[obs_15m["dt"].dt.year == 2026].copy()
    o26["date"] = o26["dt"].dt.strftime("%Y-%m-%d")
    obs_by_d = {d: g for d, g in o26.groupby("date")}

    cfr_dir = os.path.join(cfg.DATA_LAKE_DIR, "cfr")
    gorg_w = sload._load_cfr_anemo([os.path.join(cfr_dir, "gorgona_anemo_2026.csv")], "gorg")
    cec_w = sload._load_cfr_anemo([os.path.join(cfr_dir, "cecina_anemo_2026.csv")], "cec")
    gorg_w["date"] = gorg_w["dt"].dt.strftime("%Y-%m-%d")
    cec_w["date"] = cec_w["dt"].dt.strftime("%Y-%m-%d")
    gorg_by_d = {d: g for d, g in gorg_w.groupby("date")}
    cec_by_d = {d: g for d, g in cec_w.groupby("date")}

    # 1. Layer 0 (T03) router weights @ T_0830 su tutte le date 2026 (vettorizzato, ~2s)
    router = cbr.CentralBrainRouter.load(os.path.join(SYN_DIR, "output", "central_brain_layer0_v1.joblib"))
    w_raw = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    h_raw = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    sent_all = sload.build_causal_sentinels_15m_and_hourly(force=False)
    w_ctx = cbr.enrich_windows_3h_context(w_raw)
    h_ctx = cbr.enrich_hourly_context(h_raw, w_ctx)

    w26 = w_ctx[(w_ctx["year"] == 2026) & w_ctx["is_daytime"]].copy().reset_index(drop=True)
    h26 = h_ctx[(h_ctx["year"] == 2026) & (h_ctx["hour"].isin(cfg.HOURS_CURVE))].copy().reset_index(drop=True)

    p3 = router.predict_causal_3h(w26, sent_all, h_ctx, cutoff_h=8.5)
    p1 = router.predict_hourly_1h(w26, h26, sent_all, cutoff_h=8.5, rolling_live=False)
    for k, c in enumerate(cbr.CLASSES):
        w26[f"P_{c}"] = p3[:, k]
        h26[f"P1_{c}"] = p1[:, k]

    gate_by_d = {}
    for d, g in w26.groupby("date"):
        m_val = int(g["month"].iloc[0])
        max_dt = float(g["day_max_dT_land_sea"].iloc[0])
        wp = {r["block_code"]: {c: float(r[f"P_{c}"]) for c in cbr.CLASSES} for _, r in g.iterrows()}
        gate_by_d[d] = rrules.compute_day_routing_gate(wp, month=m_val, max_day_dt_land_sea=max_dt, thr=router.routing_thr)

    l0_rows = []
    for _, r in h26.iterrows():
        d = str(r["date"])
        gate = gate_by_d.get(d)
        if gate is None:
            continue
        probs_h = {c: float(r[f"P1_{c}"]) for c in cbr.CLASSES}
        rt = rrules.compute_window_routing_weights(
            probs_h,
            thermal_day=gate["is_thermal_day"],
            route_v61_day=gate["route_unified_v61"],
            thr=router.routing_thr,
        )
        hr = int(r["hour"])
        l0_rows.append({
            "time_solare": pd.Timestamp(f"{d} {hr:02d}:00:00"),
            "l0_w_v61": float(rt["weights"].get("unified_v61", 0.0)),
            "l0_w_r2": float(rt["weights"].get("front_specialist_R2", 0.0)),
            "l0_p_r2": float(probs_h.get("R2", 0.0)),
            "l0_active_engine": rt.get("active_engine", ""),
        })

    l0_df = pd.DataFrame(l0_rows)
    l0_r2_dates = set(l0_df[l0_df["l0_w_r2"] > 0.0]["time_solare"].dt.strftime("%Y-%m-%d").unique()) if not l0_df.empty else set()
    r2_obs_dates = set(df26[df26["regime"] == "R2"]["date"].unique())
    june16_dates = {d for d, _ in t02_cfg.JUNE_2026_MAESTRALE_16}
    sample8_dates = set(t02_cfg.SAMPLE_DAYS_8)
    eval_dates = sorted((r2_obs_dates | l0_r2_dates | june16_dates | sample8_dates) & set(nwp_by_d.keys()))
    print(f"  Running Unified v6.1 on {len(eval_dates)} target 2026 dates (R2 + L0_R2 + June16 + Sample8)...", flush=True)

    # Pre-mappa ore R2 per velocizzare NOW +1h (eseguito solo sulle ore target R2)
    r2_hours_by_d = (
        df26[(df26["regime"] == "R2") & df26["hour"].isin(cfg.HOURS_CURVE)]
        .groupby("date")["hour"]
        .apply(set)
        .to_dict()
    )

    v61_rows = []
    for d in eval_dates:
        sub_n = nwp_by_d[d]
        if len(sub_n) < 12:
            continue
        om_h = {"time": sub_n["time_solare"].dt.strftime("%Y-%m-%dT%H:%M").tolist()}
        for c in sub_n.columns:
            if c not in ("time_solare", "date"):
                om_h[c] = [None if pd.isna(x) else float(x) for x in sub_n[c].values]

        v15 = {k: [None] * 57 for k in ("ws", "wg", "wd", "rh", "p", "rad")}
        if d in obs_by_d:
            od = obs_by_d[d]
            for _, r in od.iterrows():
                m = int(r["dt"].hour * 60 + r["dt"].minute)
                if 360 <= m <= 1200 and (m - 360) % 15 == 0:
                    qi = (m - 360) // 15
                    if pd.notna(r["ws_kn"]):
                        v15["ws"][qi] = float(r["ws_kn"])
                    if pd.notna(r["wg_kn"]):
                        v15["wg"][qi] = float(r["wg_kn"])
                    if pd.notna(r["wd_deg"]):
                        v15["wd"][qi] = float(r["wd_deg"])
                    if pd.notna(r["rh_pct"]):
                        v15["rh"][qi] = float(r["rh_pct"])
                    if pd.notna(r["p_hpa"]):
                        v15["p"][qi] = float(r["p_hpa"])
                    if pd.notna(r["rad_wm2"]):
                        v15["rad"][qi] = float(r["rad_wm2"]) * 900.0

        sir = {}
        for skey, sdict, col_ws, col_wd in [
            ("gorg", gorg_by_d, "gorg_ws_kn", "gorg_wd_deg"),
            ("cec", cec_by_d, "cec_ws_kn", "cec_wd_deg"),
        ]:
            ws_a, wd_a = [None] * 57, [None] * 57
            if d in sdict:
                for _, r in sdict[d].iterrows():
                    m = int(r["dt"].hour * 60 + r["dt"].minute)
                    if 360 <= m <= 1200 and (m - 360) % 15 == 0:
                        qi = (m - 360) // 15
                        if pd.notna(r[col_ws]):
                            ws_a[qi] = float(r[col_ws])
                        if pd.notna(r[col_wd]):
                            wd_a[qi] = float(r[col_wd])
            sir[skey] = {"ws": ws_a, "wd": wd_a}

        day_doc = {"openmeteo": om_h, "meteohub": {}, "v15": v15, "sir": sir}
        res_22 = v61.run_live_inference(d, day_doc, -2.0)
        res_08 = v61.run_live_inference(d, day_doc, 8.5)

        # Rolling +1h nowcast solo sulle ore R2 (emesso a h-1 per ora h in 10..20)
        nc1_map: dict[int, float] = {}
        for h_t in sorted(r2_hours_by_d.get(d, set())):
            h_iss = h_t - 1
            if 9 <= h_iss <= 19:
                r_nc = v61.run_live_inference(d, day_doc, float(h_iss))
                vk = r_nc.get("v6_knots")
                if vk is not None and len(vk) >= 3 and vk[2] is not None:
                    nc1_map[h_t] = float(vk[2])

        for hi, hr in enumerate(cfg.HOURS_CURVE):
            ts = pd.Timestamp(f"{d} {hr:02d}:00:00")
            v61_rows.append({
                "time_solare": ts,
                "v61_T2200_ws": res_22["med"][hi],
                "v61_T0830_ws": res_08["med"][hi],
                "v61_T0830_hw50": res_08["h50"][hi],
                "v61_T0830_hw80": res_08["h80"][hi],
                "v61_NOW1h_ws": nc1_map.get(hr, np.nan),
            })

    v61_df = pd.DataFrame(v61_rows)
    merged = v61_df.merge(l0_df, on="time_solare", how="outer").sort_values("time_solare").reset_index(drop=True)
    merged.to_parquet(cache_p, index=False)
    return merged, merged


# ---------------------------------------------------------------------------
# 4. Valutazione Timing Rotazione Frontale su Tutti gli Eventi R2 Blind 2026
# ---------------------------------------------------------------------------
def evaluate_frontal_rotation_timing_2026(
    df26: pd.DataFrame,
    preds_by_model: dict[str, np.ndarray],
) -> dict[str, Any]:
    """
    Identifica tutti gli eventi di rotazione frontale R2 nel 2026 blind:
      - Giorno con almeno 1 finestra diurna R2 (`W2..W6`)
      - Cambio direzione osservata `|wd(h) - wd(h-2)| >= 45 deg` (o `h-3`) con
        vento medio `>= 8 kn` prima o dopo la rotazione (scegliendo il picco
        di rotazione frontale del giorno in `07..20h`).
    Confronta l'ora di rotazione prevista da ciascun modello (primo/massimo
    shift `>= 30 deg` entro ±4h dall'evento osservato): Detection Rate, MAE (min) e Bias (min).
    """
    min_shift = float(cfg.ROTATION_EVAL_PARAMS["min_shift_deg"])
    min_ws = float(cfg.ROTATION_EVAL_PARAMS["min_wind_kn"])
    win_h = int(cfg.ROTATION_EVAL_PARAMS["max_match_window_h"])
    det_th = float(cfg.ROTATION_EVAL_PARAMS["model_shift_detect_deg"])

    r2_days = sorted(df26[(df26["regime"] == "R2") & df26["hour"].isin(cfg.DAYTIME_HOURS)]["date"].unique())
    events = []
    for d in r2_days:
        sub = df26[df26["date"] == d].sort_values("hour")
        if len(sub) < 16:
            continue
        hrs = sub["hour"].values.astype(int)
        ws = sub["ws_obs_mean"].values.astype(float)
        wd = sub["wd_obs_vec"].values.astype(float)
        reg = sub["regime"].values

        best_h, best_sh = None, 0.0
        for i in range(3, len(hrs)):
            if not (7 <= hrs[i] <= 20):
                continue
            if reg[i] != "R2" and reg[max(0, i - 1)] != "R2":
                continue
            if not (np.isfinite(wd[i]) and np.isfinite(wd[i - 2])):
                continue
            if max(ws[i], ws[i - 2]) < min_ws:
                continue
            sh = float(r2f.circular_abs_diff_deg(wd[i], wd[i - 2]))
            if sh >= min_shift and sh > best_sh:
                best_sh = sh
                best_h = int(hrs[i])
        if best_h is not None:
            events.append({"date": d, "obs_shift_h": best_h, "obs_shift_deg": round(best_sh, 1)})

    stats = {}
    for mname, wd_pred_all in preds_by_model.items():
        errs_min = []
        detected = 0
        for ev in events:
            m_d = (df26["date"] == ev["date"]).values
            sub_h = df26.loc[m_d, "hour"].values.astype(int)
            sub_wd = wd_pred_all[m_d]
            # Calcola shift 2h del modello per ogni ora
            cand_h, cand_sh = [], []
            for i in range(2, len(sub_h)):
                if abs(sub_h[i] - ev["obs_shift_h"]) <= win_h:
                    if np.isfinite(sub_wd[i]) and np.isfinite(sub_wd[i - 2]):
                        sh = float(r2f.circular_abs_diff_deg(sub_wd[i], sub_wd[i - 2]))
                        if sh >= det_th:
                            cand_h.append(int(sub_h[i]))
                            cand_sh.append(sh)
            if cand_h:
                detected += 1
                # Prendi l'ora del picco di rotazione previsto nella finestra ±4h
                pred_h = cand_h[int(np.argmax(cand_sh))]
                errs_min.append((pred_h - ev["obs_shift_h"]) * 60.0)
        stats[mname] = {
            "n_events": len(events),
            "detected": detected,
            "detection_rate_pct": round(100.0 * detected / max(len(events), 1), 1),
            "timing_mae_min": round(float(np.mean(np.abs(errs_min))), 1) if errs_min else None,
            "timing_bias_min": round(float(np.mean(errs_min)), 1) if errs_min else None,
        }
    return {"n_frontal_shift_events_2026": len(events), "models": stats}


# ---------------------------------------------------------------------------
# 5. Cruscotto Diagnostico 4 Pannelli (PNG)
# ---------------------------------------------------------------------------
def build_diagnostic_plot(
    res31: dict[str, Any],
    summary: dict[str, Any],
    df26: pd.DataFrame,
    pred_0830: dict[str, np.ndarray],
    v61_l0: pd.DataFrame,
    out_png: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=130)
    fig.suptitle("T04b — Specialista Vento R2 (Fronte / Perturbato): Verifica 31/12/2026 & Blind 2026", fontsize=13, fontweight="bold")

    # Panel A: 31/12/2026 Front Passage (Wind Speed & Direction)
    ax = axes[0, 0]
    sp = res31["series_plot"]
    hrs = np.array(sp["hours"], dtype=float)
    ax.plot(hrs, sp["ar25_ws"], "--", color="#d62728", alpha=0.75, label="AROME 2.5 raw")
    ax.plot(hrs, sp["icon2i_ws"], "--", color="#ff7f0e", alpha=0.75, label="ICON-2I raw")
    ax.plot(hrs, sp["iconeu_ws"], ":", color="#9467bd", alpha=0.75, label="ICON-EU raw")
    ax.plot(hrs, sp["ecmwf_ws"], ":", color="#8c564b", alpha=0.75, label="ECMWF IFS raw")
    ax.plot(hrs, sp["r2_base_ws"], "-", color="#1f77b4", lw=2.0, label="R2 Spec (base)")
    ax.plot(hrs, sp["r2_warp_ws"], "-", color="#2ca02c", lw=2.6, label="R2 Spec + T04 Warp")
    obs_pts = res31["obs_vada_front_slots"]
    ox = [pd.Timestamp(r["time_solare"]).hour + pd.Timestamp(r["time_solare"]).minute / 60.0 for r in obs_pts]
    oy = [r["ws_kn"] for r in obs_pts]
    ax.scatter(ox, oy, color="black", s=55, zorder=6, label="Vada 3950 15m (obs)")
    ax.axvline(11.75, color="black", ls="-.", alpha=0.45, label="Rotazione reale 11:45")
    ax.set_title("A. Fronte 31/12/2026 (08–16 solare) — Vento Vada (kn)")
    ax.set_xlabel("Ora Solare (Etc/GMT-1)")
    ax.set_ylabel("Vento medio (kn)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="lower right")

    # Panel B: Blind 2026 R2 4-Season Benchmark (MAE kn)
    ax = axes[0, 1]
    seasons = ["DJF", "MAM", "JJA", "SON"]
    x = np.arange(len(seasons))
    w = 0.18
    sb = summary["blind_2026_r2_by_season"]
    vals_eu = [sb[s]["ICON-EU raw"]["ws_mae"] for s in seasons]
    vals_ar = [sb[s]["AROME 2.5 raw"]["ws_mae"] for s in seasons]
    vals_v6 = [sb[s]["Unified v6.1 T_0830"]["ws_mae"] for s in seasons]
    vals_r2 = [sb[s]["R2 Spec T_0830"]["ws_mae"] for s in seasons]
    ax.bar(x - 1.5 * w, vals_eu, w, label="ICON-EU raw", color="#9467bd", alpha=0.8)
    ax.bar(x - 0.5 * w, vals_ar, w, label="AROME 2.5 raw", color="#d62728", alpha=0.8)
    ax.bar(x + 0.5 * w, vals_v6, w, label="Unified v6.1 T_0830", color="#ff7f0e", alpha=0.85)
    ax.bar(x + 1.5 * w, vals_r2, w, label="Specialista R2 T_0830", color="#2ca02c", alpha=0.9)
    for i in range(len(seasons)):
        ax.text(x[i] + 1.5 * w, vals_r2[i] + 0.08, f"{vals_r2[i]:.2f}", ha="center", fontsize=8, fontweight="bold", color="#1b5e20")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(n={sb[s]['R2 Spec T_0830']['n']})" for s in seasons])
    ax.set_title("B. Benchmark 4-Stagioni Blind 2026 R2 (MAE vento kn, 08–20h)")
    ax.set_ylabel("MAE Vento (kn)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Case Study 2026-10-08 (Sample Day GEMINI.md — Fronte Attivo R2)
    ax = axes[1, 0]
    m08 = (df26["date"] == "2026-10-08") & df26["hour"].isin(cfg.HOURS_CURVE)
    d08 = df26[m08].copy()
    h08 = d08["hour"].values
    p08_ws = pred_0830["ws_kn"][m08.values]
    p08_h80 = pred_0830["hw80_kn"][m08.values]
    ax.fill_between(h08, np.maximum(0, p08_ws - p08_h80), p08_ws + p08_h80, color="#2ca02c", alpha=0.16, label="R2 Banda 80%")
    ax.plot(h08, d08["ws_obs_mean"].values, "ko-", lw=2.2, label="Vada 3950 Obs")
    ax.plot(h08, d08["ar25_ws"].values, "--", color="#d62728", alpha=0.75, label="AROME 2.5 raw")
    ax.plot(h08, d08["icon2i_ws"].values, "--", color="#ff7f0e", alpha=0.75, label="ICON-2I raw")
    ax.plot(h08, d08["v61_T0830_ws"].values, "-.", color="#7f7f7f", lw=1.8, label="Unified v6.1 T_0830")
    ax.plot(h08, p08_ws, "-", color="#2ca02c", lw=2.5, label="Specialista R2 T_0830")
    ax.set_title("C. Giorno Campione GEMINI.md 2026-10-08 (Fronte R2)")
    ax.set_xlabel("Ora Solare (Etc/GMT-1)")
    ax.set_ylabel("Vento medio (kn)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel D: Summary Multi-Metric Comparison (WS, WG, WD, Rotation Timing)
    ax = axes[1, 1]
    main = summary["blind_2026_r2_main_08_20"]
    models_bar = ["ICON-EU raw", "ICON-2I raw", "AROME 2.5 raw", "Unified v6.1 T_0830", "R2 Spec T_2200", "R2 Spec T_0830", "R2 Spec NOW +1h"]
    labels_bar = ["ICON-EU", "ICON-2I", "AR25", "v6.1\nT0830", "R2\nT2200", "R2\nT0830", "R2\nNOW+1h"]
    ws_v = [main[k]["ws_mae"] for k in models_bar]
    wg_v = [main[k].get("wg_mae", np.nan) for k in models_bar]
    xi = np.arange(len(models_bar))
    ax.bar(xi - 0.18, ws_v, 0.35, label="WS MAE (kn)", color="#1f77b4", alpha=0.88)
    ax.bar(xi + 0.18, [0 if pd.isna(v) else v for v in wg_v], 0.35, label="Gust MAE (kn)", color="#ff7f0e", alpha=0.82)
    for i, v in enumerate(ws_v):
        ax.text(xi[i] - 0.18, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.5, fontweight="bold")
    for i, v in enumerate(wg_v):
        if pd.notna(v):
            ax.text(xi[i] + 0.18, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xi)
    ax.set_xticklabels(labels_bar, fontsize=8)
    ax.set_title("D. Blind 2026 R2 (08–20h): MAE Vento & Raffiche (kn)")
    ax.set_ylabel("MAE (kn)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Runner Principale Validazione T04b
# ---------------------------------------------------------------------------
def run_full_validation() -> dict[str, Any]:
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    art_path = os.path.join(cfg.OUT_DIR, "specialist_r2_front_wind_v1.joblib")

    print("[1/6] Loading 2025-2026 R2 dataset & causal sentinels...")
    df_all = r2f.build_r2_hourly_dataset(use_cache=True)
    sent_df = r2f.load_causal_sentinels()
    sent_lookup = r2s._build_sentinel_lookup(sent_df)

    print("[2/6] Training R2 Wind Specialist strictly on 2025 (6 bimestrial CV folds)...")
    art, oof_2025 = r2s.train_r2_wind_specialist(df_all, sent_df, save_path=art_path)
    spec = r2s.R2FrontWindSpecialist(art)
    print("  2025 OOF:", json.dumps(oof_2025))

    print("[3/6] Direct verification on 2026-12-31 front (T04 warped vs raw NWP vs Vada 3950)...")
    res_31dec = evaluate_front_2026_12_31(spec, df_all, sent_lookup)
    for k, v in res_31dec["metrics_by_model"].items():
        print(f"  31/12 {k:<38}: WS={v.get('ws_mae')} kn | WD={v.get('wd_mae_deg')}° | WG*={v.get('wg_mae')} | Rot={v.get('rot_solare')} ({v.get('rot_err_min')}m)")

    print("[4/6] Running read-only Unified v6.1 & Layer 0 (T03) baseline on blind 2026...")
    df26 = df_all[df_all["year"] == 2026].copy().reset_index(drop=True)
    obs_15m = far.load_vada_obs_15m()
    nwp_raw = pd.read_csv(os.path.join(cfg.DATA_LAKE_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp_raw["time_solare"] = pd.to_datetime(nwp_raw["time_solare"])
    v61_l0, _ = compute_v61_and_layer0_2026(df26, obs_15m, nwp_raw)
    df26 = df26.merge(v61_l0, on="time_solare", how="left")

    print("[5/6] Evaluating R2 Wind Specialist on blind 2026 (all R2, 4 seasons, 08/10, timing, zero-reg R1)...")
    pred_2200 = spec.predict_stage_a(df26)
    pred_0700 = spec.predict_causal(df26, sent_lookup, mode="checkpoint", cutoff_h=7.0)
    pred_0830 = spec.predict_causal(df26, sent_lookup, mode="checkpoint", cutoff_h=8.5)
    pred_1100 = spec.predict_causal(df26, sent_lookup, mode="checkpoint", cutoff_h=11.0)
    pred_now1 = spec.predict_causal(df26, sent_lookup, mode="rolling", lead_h_fixed=1)
    pred_now2 = spec.predict_causal(df26, sent_lookup, mode="rolling", lead_h_fixed=2)
    pred_now3 = spec.predict_causal(df26, sent_lookup, mode="rolling", lead_h_fixed=3)
    pred_outage = spec.predict_causal(df26, {}, mode="checkpoint", cutoff_h=8.5)

    # Test ICON-EU only (outage AR25 + ICON-2I)
    df26_eu = df26.copy()
    for c in [c for c in df26_eu.columns if c.startswith("ar25_") or c.startswith("icon2i_")]:
        df26_eu[c] = np.nan
    anc_eu = r2f.compute_multi_nwp_anchor(
        df26_eu["ar25_ws"].values, df26_eu["ar25_wd"].values, df26_eu["ar25_wg"].values,
        df26_eu["icon2i_ws"].values, df26_eu["icon2i_wd"].values, df26_eu["icon2i_wg"].values,
        df26_eu["iconeu_ws"].values, df26_eu["iconeu_wd"].values, df26_eu["iconeu_wg"].values,
    )
    for k, v in anc_eu.items():
        df26_eu[k] = v
    pred_eu_only = spec.predict_causal(df26_eu, sent_lookup, mode="checkpoint", cutoff_h=8.5)

    # Maschera principale 1:1 con Unified v6.1 (08:00..20:00 solare, regime == R2, v6.1 & obs presenti)
    m_r2_main = (
        (df26["regime"] == "R2")
        & df26["hour"].isin(cfg.HOURS_CURVE)
        & df26["ws_obs_mean"].notna()
        & df26["v61_T0830_ws"].notna()
    ).values

    # NWP Raw Mean (3 modelli)
    nwp_raw_ws = np.nanmean(np.column_stack([df26["ar25_ws"], df26["icon2i_ws"], df26["iconeu_ws"]]), axis=1)
    nwp_raw_wg = np.nanmean(np.column_stack([df26["ar25_wg"], df26["icon2i_wg"], df26["iconeu_wg"]]), axis=1)
    _, nwp_raw_wd = r2f.uv_to_ws_wd(
        np.nanmean(np.column_stack([df26["ar25_u"], df26["icon2i_u"], df26["iconeu_u"]]), axis=1),
        np.nanmean(np.column_stack([df26["ar25_v"], df26["icon2i_v"], df26["iconeu_v"]]), axis=1),
    )

    # Layer 0 (T03) Blend su R2 vs v6.1
    w_r2 = df26["l0_w_r2"].fillna(0.0).values
    w_v61 = df26["l0_w_v61"].fillna(0.0).values
    v61_ws = df26["v61_T0830_ws"].values.astype(float)
    denom_l0 = np.where((w_r2 + w_v61) > 1e-6, w_r2 + w_v61, 1.0)
    blend_l0_ws = np.where(
        (w_r2 + w_v61) > 1e-6,
        (w_r2 * pred_0830["ws_kn"] + w_v61 * v61_ws) / denom_l0,
        v61_ws,
    )

    def _eval_mask(mask: np.ndarray) -> dict[str, Any]:
        yw = df26["ws_obs_mean"].values[mask]
        yd = df26["wd_obs_vec"].values[mask]
        yg = df26["wg_obs_max"].values[mask]
        return {
            "ICON-EU raw": eval_metrics(yw, df26["iconeu_ws"].values[mask], yd, df26["iconeu_wd"].values[mask], yg, df26["iconeu_wg"].values[mask]),
            "ICON-2I raw": eval_metrics(yw, df26["icon2i_ws"].values[mask], yd, df26["icon2i_wd"].values[mask], yg, df26["icon2i_wg"].values[mask]),
            "AROME 2.5 raw": eval_metrics(yw, df26["ar25_ws"].values[mask], yd, df26["ar25_wd"].values[mask], yg, df26["ar25_wg"].values[mask]),
            "NWP Raw Mean": eval_metrics(yw, nwp_raw_ws[mask], yd, nwp_raw_wd[mask], yg, nwp_raw_wg[mask]),
            "Unified v6.1 T_2200": eval_metrics(yw, df26["v61_T2200_ws"].values[mask]),
            "Unified v6.1 T_0830": eval_metrics(yw, df26["v61_T0830_ws"].values[mask], hw50=df26["v61_T0830_hw50"].values[mask], hw80=df26["v61_T0830_hw80"].values[mask]),
            "Unified v6.1 NOW +1h": eval_metrics(yw, df26["v61_NOW1h_ws"].values[mask]),
            "R2 Spec T_2200": eval_metrics(yw, pred_2200["ws_kn"][mask], yd, pred_2200["wd_deg"][mask], yg, pred_2200["wg_kn"][mask], pred_2200["hw50_kn"][mask], pred_2200["hw80_kn"][mask]),
            "R2 Spec T_0700": eval_metrics(yw, pred_0700["ws_kn"][mask], yd, pred_0700["wd_deg"][mask], yg, pred_0700["wg_kn"][mask], pred_0700["hw50_kn"][mask], pred_0700["hw80_kn"][mask]),
            "R2 Spec T_0830": eval_metrics(yw, pred_0830["ws_kn"][mask], yd, pred_0830["wd_deg"][mask], yg, pred_0830["wg_kn"][mask], pred_0830["hw50_kn"][mask], pred_0830["hw80_kn"][mask]),
            "R2 Spec T_1100": eval_metrics(yw, pred_1100["ws_kn"][mask], yd, pred_1100["wd_deg"][mask], yg, pred_1100["wg_kn"][mask], pred_1100["hw50_kn"][mask], pred_1100["hw80_kn"][mask]),
            "R2 Spec NOW +1h": eval_metrics(yw, pred_now1["ws_kn"][mask], yd, pred_now1["wd_deg"][mask], yg, pred_now1["wg_kn"][mask], pred_now1["hw50_kn"][mask], pred_now1["hw80_kn"][mask]),
            "R2 Spec NOW +2h": eval_metrics(yw, pred_now2["ws_kn"][mask], yd, pred_now2["wd_deg"][mask], yg, pred_now2["wg_kn"][mask], pred_now2["hw50_kn"][mask], pred_now2["hw80_kn"][mask]),
            "R2 Spec NOW +3h": eval_metrics(yw, pred_now3["ws_kn"][mask], yd, pred_now3["wd_deg"][mask], yg, pred_now3["wg_kn"][mask], pred_now3["hw50_kn"][mask], pred_now3["hw80_kn"][mask]),
            "Layer 0 (T03) + R2 Blend": eval_metrics(yw, blend_l0_ws[mask]),
            "R2 Spec OUTAGE (0 sens)": eval_metrics(yw, pred_outage["ws_kn"][mask], yd, pred_outage["wd_deg"][mask], yg, pred_outage["wg_kn"][mask]),
            "R2 Spec ICON-EU only": eval_metrics(yw, pred_eu_only["ws_kn"][mask], yd, pred_eu_only["wd_deg"][mask], yg, pred_eu_only["wg_kn"][mask]),
        }

    main_metrics = _eval_mask(m_r2_main)
    # Solo ore strettamente future rispetto a T_0830 (h >= 9)
    m_r2_fut = m_r2_main & (df26["hour"].values >= 9)
    fut_metrics = {
        "AROME 2.5 raw": eval_metrics(df26["ws_obs_mean"].values[m_r2_fut], df26["ar25_ws"].values[m_r2_fut]),
        "Unified v6.1 T_0830": eval_metrics(df26["ws_obs_mean"].values[m_r2_fut], df26["v61_T0830_ws"].values[m_r2_fut]),
        "R2 Spec T_0830": eval_metrics(df26["ws_obs_mean"].values[m_r2_fut], pred_0830["ws_kn"][m_r2_fut], df26["wd_obs_vec"].values[m_r2_fut], pred_0830["wd_deg"][m_r2_fut], df26["wg_obs_max"].values[m_r2_fut], pred_0830["wg_kn"][m_r2_fut]),
    }

    # Breakdown 4 stagioni
    by_season = {}
    for s in ["DJF", "MAM", "JJA", "SON"]:
        ms = m_r2_main & (df26["season"] == s).values
        by_season[s] = _eval_mask(ms)

    # Breakdown Layer 0 active R2 (w_r2 > 0) e 2026-10-08
    m_l0_r2 = (df26["l0_w_r2"].fillna(0.0) >= 0.30).values & df26["hour"].isin(cfg.HOURS_CURVE).values & df26["ws_obs_mean"].notna().values & df26["v61_T0830_ws"].notna().values
    l0_r2_metrics = _eval_mask(m_l0_r2)

    m_oct08 = (df26["date"] == "2026-10-08").values & df26["hour"].isin(cfg.HOURS_CURVE).values & df26["ws_obs_mean"].notna().values
    oct08_metrics = _eval_mask(m_oct08)

    # Timing rotazione frontale su tutti gli eventi R2 blind 2026
    rot_timing = evaluate_frontal_rotation_timing_2026(
        df26,
        {
            "ICON-EU raw": df26["iconeu_wd"].values,
            "ICON-2I raw": df26["icon2i_wd"].values,
            "AROME 2.5 raw": df26["ar25_wd"].values,
            "R2 Spec T_2200": pred_2200["wd_deg"],
            "R2 Spec T_0830": pred_0830["wd_deg"],
            "R2 Spec NOW +1h": pred_now1["wd_deg"],
        },
    )

    # Zero-regression su R1 (16 giornate Giugno 2026 + 8 giorni campione GEMINI.md)
    june16_dates = [d for d, _ in t02_cfg.JUNE_2026_MAESTRALE_16]
    m_j16 = df26["date"].isin(june16_dates).values & df26["hour"].isin(cfg.HOURS_CURVE).values & df26["ws_obs_mean"].notna().values & df26["v61_T0830_ws"].notna().values
    j16_v61 = eval_metrics(df26["ws_obs_mean"].values[m_j16], df26["v61_T0830_ws"].values[m_j16])
    j16_blend = eval_metrics(df26["ws_obs_mean"].values[m_j16], blend_l0_ws[m_j16])
    j16_max_diff = float(np.nanmax(np.abs(blend_l0_ws[m_j16] - df26["v61_T0830_ws"].values[m_j16])))

    sample8_audit = {}
    for sd in t02_cfg.SAMPLE_DAYS_8:
        msd = (df26["date"] == sd).values & df26["hour"].isin(cfg.HOURS_CURVE).values & df26["ws_obs_mean"].notna().values & df26["v61_T0830_ws"].notna().values
        v_m = eval_metrics(df26["ws_obs_mean"].values[msd], df26["v61_T0830_ws"].values[msd])
        b_m = eval_metrics(df26["ws_obs_mean"].values[msd], blend_l0_ws[msd])
        r2_m = eval_metrics(df26["ws_obs_mean"].values[msd], pred_0830["ws_kn"][msd])
        sample8_audit[sd] = {
            "v61_mae": v_m.get("ws_mae"),
            "l0_blend_mae": b_m.get("ws_mae"),
            "delta_blend_vs_v61": round(b_m["ws_mae"] - v_m["ws_mae"], 4) if (b_m.get("ws_mae") is not None and v_m.get("ws_mae") is not None) else None,
            "r2_spec_mae": r2_m.get("ws_mae"),
            "max_w_r2": round(float(np.nanmax(w_r2[msd])), 3) if msd.any() else 0.0,
        }

    # [6/6] Profiling RAM / Latenza per Cloud Run 1Gi
    print("[6/6] Profiling RAM/latency & generating 4-panel diagnostic PNG...")
    d_sample = df26[df26["date"] == "2026-10-08"].copy().reset_index(drop=True)
    tracemalloc.start()
    spec_fresh = r2s.R2FrontWindSpecialist.load(art_path)
    _, load_peak = tracemalloc.get_traced_memory()
    latencies = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = spec_fresh.predict_causal(d_sample, sent_lookup, mode="checkpoint", cutoff_h=8.5)
        for lh in cfg.NOWCAST_HORIZONS_H:
            _ = spec_fresh.predict_causal(d_sample, sent_lookup, mode="rolling", lead_h_fixed=lh)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    _, infer_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    profiling = {
        "artifact_size_mb": round(os.path.getsize(art_path) / (1024.0 * 1024.0), 2),
        "load_peak_mb": round(load_peak / (1024.0 * 1024.0), 2),
        "infer_peak_mb": round(infer_peak / (1024.0 * 1024.0), 2),
        "process_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "day_infer_mean_ms": round(float(np.mean(latencies)), 1),
        "day_infer_p95_ms": round(float(np.percentile(latencies, 95)), 1),
    }

    summary = {
        "version": art["version"],
        "timezone": cfg.TZ_SOLARE_STR,
        "train_2025_oof": oof_2025,
        "front_2026_12_31": res_31dec,
        "blind_2026_r2_main_08_20": main_metrics,
        "blind_2026_r2_future_ge09": fut_metrics,
        "blind_2026_r2_by_season": by_season,
        "blind_2026_l0_active_r2": l0_r2_metrics,
        "blind_2026_sample_oct08": oct08_metrics,
        "blind_2026_rotation_timing": rot_timing,
        "zero_regression_r1": {
            "june_16_days": {
                "v61_mae": j16_v61["ws_mae"],
                "l0_blend_mae": j16_blend["ws_mae"],
                "max_abs_diff_kn": round(j16_max_diff, 5),
            },
            "sample_8_days": sample8_audit,
        },
        "profiling_cloud_run_1gi": profiling,
    }

    out_json = os.path.join(cfg.OUT_DIR, "t04b_validation_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    out_png = os.path.join(cfg.OUT_DIR, "t04b_r2_wind_validation_2026.png")
    build_diagnostic_plot(res_31dec, summary, df26, pred_0830, v61_l0, out_png)

    print("\n================ RIEPILOGO BLIND 2026 R2 (08-20h) ================")
    for k, v in main_metrics.items():
        print(
            f"  {k:<26}: n={v.get('n'):>3} | WS={v.get('ws_mae'):>5} (bias {v.get('ws_bias'):+6}) | "
            f"WD={str(v.get('wd_mae_deg','-')):>5}° | WG={str(v.get('wg_mae','-')):>5} | "
            f"C50/80={v.get('cov50_pct','-')}/{v.get('cov80_pct','-')}"
        )
    print("\n================ 4 STAGIONI BLIND 2026 R2 (WS MAE kn) ================")
    for s in ["DJF", "MAM", "JJA", "SON"]:
        b = by_season[s]
        print(
            f"  {s} (n={b['R2 Spec T_0830']['n']:>3}): "
            f"ICEU={b['ICON-EU raw']['ws_mae']:.2f} | IC2I={b['ICON-2I raw']['ws_mae']:.2f} | "
            f"AR25={b['AROME 2.5 raw']['ws_mae']:.2f} | v6.1={b['Unified v6.1 T_0830']['ws_mae']:.2f} | "
            f"R2_T0830={b['R2 Spec T_0830']['ws_mae']:.2f} | R2_NOW1h={b['R2 Spec NOW +1h']['ws_mae']:.2f}"
        )
    print("\n================ TIMING ROTAZIONE FRONTALE 2026 R2 ================")
    for mk, tv in rot_timing["models"].items():
        print(f"  {mk:<18}: det={tv['detected']}/{tv['n_events']} ({tv['detection_rate_pct']}%) | MAE={tv['timing_mae_min']} min | Bias={tv['timing_bias_min']} min")
    print("\n================ ZERO REGRESSIONE R1 (GEMINI.md) ================")
    print("  16 gg Giugno 2026:", summary["zero_regression_r1"]["june_16_days"])
    for sd, sv in sample8_audit.items():
        print(f"  {sd}: v6.1={sv['v61_mae']} | L0+R2={sv['l0_blend_mae']} (delta={sv['delta_blend_vs_v61']}) | R2_only={sv['r2_spec_mae']} | max_w_r2={sv['max_w_r2']}")
    print("\n  Profiling:", json.dumps(profiling))
    print(f"\n[OK] Saved {out_json} and {out_png}")
    return summary


if __name__ == "__main__":
    run_full_validation()

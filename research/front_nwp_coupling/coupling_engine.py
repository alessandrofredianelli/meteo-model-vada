"""
Motore di accoppiamento Specialista R2 (T04):
Confronta in tempo reale l'output osservativo del Front Dynamics Tracker
(griglia 191x267, vmi_smooth_t0, ir_smooth_t0, leading_edge, v_normal,
vada_eta, ΔP(E-W)) con i campi 2D NWP rimappati nella finestra [t0-3h, t0+3h].

Convenzioni di segno esplicite (GEMINI.md Regola 4):
1. Δt_m (minuti) = t_match - t0:
   - Δt_m > 0 : modello IN RITARDO (mostra a t0+Δt_m la posizione reale di t0).
                Time-warping: leggere il modello a (t + Δt_m) per anticiparlo.
   - Δt_m < 0 : modello IN ANTICIPO (ha già mostrato a t0-|Δt_m| la posizione di t0).
                Time-warping: leggere il modello a (t + Δt_m) per ritardarlo.
2. (Δx_m, Δy_m) [km] = pos_model(t0) - pos_obs(t0):
   - Δx_m > 0 : banda modello spostata troppo a EST rispetto al radar/satellite.
   - Δy_m > 0 : banda modello spostata troppo a NORD rispetto al radar/satellite.
   - Δq_normal_km = proiezione di (Δx_m, Δy_m) sulla normale di avanzamento n_advance:
     se Δt_m > 0 (modello in ritardo), ci si attende Δq_normal_km < 0 (banda indietro).
3. ΔETA_m (minuti) = ETA_modello - ETA_reale su Vada (coerente con il segno di Δt_m).
4. trust_weight_m: pesi normalizzati (somma = 1.0). In assenza di fronte attivo
   (es. calma / alta pressione) l'accoppiamento resta INATTIVO con pesi neutri 1/M.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from scipy import ndimage

from research.front_tracker.config import FRONT_PARAMS, TZ_SOLARE, VADA_LAT, VADA_LON
from research.front_tracker.data_sources import dt_utc_to_solare_str
from research.front_tracker.front_engine import run_front_dynamics_analysis

from .config import COUPLING_PARAMS, NWP_MODELS
from .nwp_grid import (
    fetch_nwp_2d_window,
    interpolate_model_fields_at_epoch,
    remap_nwp_to_common_grid,
)


# ---------------------------------------------------------------------------
# Utilità metriche spaziali e bariche
# ---------------------------------------------------------------------------
def _masked_pearson(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Correlazione di Pearson su pixel validi della maschera."""
    va = a[mask]
    vb = b[mask]
    if va.size < 50:
        return 0.0
    sa = float(np.std(va))
    sb = float(np.std(vb))
    if sa < 1e-5 or sb < 1e-5:
        return 0.0
    da = va - float(np.mean(va))
    db = vb - float(np.mean(vb))
    r = float(np.mean(da * db) / (sa * sb))
    return float(np.clip(r, -1.0, 1.0))


def _soft_iou(obs_mask: np.ndarray, mod_mask: np.ndarray, valid: np.ndarray) -> float:
    """Intersection-over-Union binaria della banda frontale sui pixel validi."""
    o = obs_mask & valid
    m = mod_mask & valid
    inter = int(np.sum(o & m))
    union = int(np.sum(o | m))
    if union < 10:
        return 0.0
    return float(inter) / float(union)


def _compute_model_dp_ew(mslp_2d: np.ndarray, grid: dict[str, Any], valid: np.ndarray) -> float | None:
    """
    Replica il gradiente barico ΔP(E-W) del Front Dynamics Tracker (front_engine.py):
    media MSLP (lon >= 10.5°) - media MSLP (lon < 9.5°) nella fascia 41.5°-45.5°N.
    """
    lat_band = (grid["lat2d"] >= 41.5) & (grid["lat2d"] <= 45.5) & valid & np.isfinite(mslp_2d)
    w_mask = lat_band & (grid["lon2d"] < 9.5)
    e_mask = lat_band & (grid["lon2d"] >= 10.5)
    if np.sum(w_mask) < 20 or np.sum(e_mask) < 20:
        return None
    return round(float(np.mean(mslp_2d[e_mask]) - np.mean(mslp_2d[w_mask])), 2)


def _prepare_obs_precip_proxy(vmi_smooth_t0: np.ndarray) -> np.ndarray:
    """Normalizza VMI smussato (dBZ) in [0, 1] sopra la soglia di rumore."""
    floor = float(COUPLING_PARAMS["obs_vmi_floor_dbz"])
    return np.clip((np.nan_to_num(vmi_smooth_t0, nan=0.0) - floor) / 40.0, 0.0, 1.0).astype(np.float32)


def _prepare_obs_ir_proxy(ir_smooth_t0: np.ndarray) -> np.ndarray:
    """Normalizza canale IR10.8 (cime fredde) in [0, 1]."""
    return np.clip((np.nan_to_num(ir_smooth_t0, nan=0.0) - 80.0) / 140.0, 0.0, 1.0).astype(np.float32)


def _prepare_nwp_precip_proxy(precip_mmh: np.ndarray) -> np.ndarray:
    """
    Trasforma precipitazione NWP (mm/h) in proxy logaritmico smussato coerente
    con la riflettività radar VMI (scala log1p(p / 0.25)).
    """
    scale = float(COUPLING_PARAMS["nwp_precip_log_scale_mmh"])
    sigma = float(COUPLING_PARAMS["nwp_precip_smooth_sigma_px"])
    valid = np.isfinite(precip_mmh)
    clean = np.where(valid, np.clip(precip_mmh, 0.0, 80.0), 0.0).astype(np.float32)
    logged = np.log1p(clean / scale)
    if sigma > 0:
        num = ndimage.gaussian_filter(logged, sigma=sigma, mode="nearest")
        den = ndimage.gaussian_filter(valid.astype(np.float32), sigma=sigma, mode="nearest")
        sm = np.where(den > 0.25, num / np.maximum(den, 1e-6), np.nan)
    else:
        sm = np.where(valid, logged, np.nan)
    # Normalizza indicativamente rispetto a ~10 mm/h (log1p(40) ~ 3.71)
    return np.clip(sm / 3.7, 0.0, 1.5).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Stima offset spaziale 2D (Δx_m, Δy_m) via FFT Cross-Correlation
# ---------------------------------------------------------------------------
def _estimate_spatial_offset_fft(
    obs_field: np.ndarray,
    mod_field: np.ndarray,
    valid_mask: np.ndarray,
    grid: dict[str, Any],
    max_shift_km: float,
) -> dict[str, Any]:
    """
    Calcola lo spostamento 2D (Δx_km Est, Δy_km Nord) = pos_model(t0) - pos_obs(t0)
    che massimizza la cross-correlazione normalizzata tra obs_field e mod_field
    entro ±max_shift_km.
    """
    h, w = obs_field.shape
    if np.mean(valid_mask) < float(COUPLING_PARAMS["min_valid_overlap_frac"]):
        return {"dx_km": 0.0, "dy_km": 0.0, "dist_km": 0.0, "peak_corr": 0.0, "valid": False}

    # Centra a media zero sui pixel validi e azzera fuori maschera
    o_vals = obs_field[valid_mask]
    m_vals = mod_field[valid_mask]
    so = float(np.std(o_vals))
    sm = float(np.std(m_vals))
    if so < 1e-4 or sm < 1e-4:
        return {"dx_km": 0.0, "dy_km": 0.0, "dist_km": 0.0, "peak_corr": 0.0, "valid": False}

    o_zero = np.zeros((h, w), dtype=np.float64)
    m_zero = np.zeros((h, w), dtype=np.float64)
    o_zero[valid_mask] = (o_vals - float(np.mean(o_vals))) / so
    m_zero[valid_mask] = (m_vals - float(np.mean(m_vals))) / sm

    # Zero-padding per evitare wrap-around circolare
    pad_h = 1 << (2 * h - 1).bit_length()
    pad_w = 1 << (2 * w - 1).bit_length()

    fo = np.fft.rfft2(o_zero, s=(pad_h, pad_w))
    fm = np.fft.rfft2(m_zero, s=(pad_h, pad_w))
    # C[dr, dc] = sum_{r,c} m_zero[r + dr, c + dc] * o_zero[r, c]
    # Picco a (dr, dc) significa che la feature del modello si trova a (+dr, +dc) rispetto all'osservato!
    cc = np.fft.irfft2(fm * np.conj(fo), s=(pad_h, pad_w)) / float(np.sum(valid_mask))

    max_dx_px = max(1, int(round(max_shift_km / grid["dx_km"])))
    max_dy_px = max(1, int(round(max_shift_km / grid["dy_km"])))

    # Estrai finestra centrata su (0, 0) in [-max_dy_px..+max_dy_px, -max_dx_px..+max_dx_px]
    r_idx = np.arange(-max_dy_px, max_dy_px + 1)
    c_idx = np.arange(-max_dx_px, max_dx_px + 1)
    sub = cc[np.ix_(r_idx % pad_h, c_idx % pad_w)]

    best_flat = int(np.argmax(sub))
    br, bc = divmod(best_flat, sub.shape[1])
    peak_val = float(sub[br, bc])

    # Raffinamento sub-pixel parabolico 1D se interno alla finestra
    dr_px = float(r_idx[br])
    dc_px = float(c_idx[bc])
    if 0 < br < sub.shape[0] - 1:
        y0, y1, y2 = sub[br - 1, bc], sub[br, bc], sub[br + 1, bc]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            dr_px += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    if 0 < bc < sub.shape[1] - 1:
        x0, x1, x2 = sub[br, bc - 1], sub[br, bc], sub[br, bc + 1]
        denom = x0 - 2.0 * x1 + x2
        if abs(denom) > 1e-9:
            dc_px += float(np.clip(0.5 * (x0 - x2) / denom, -0.5, 0.5))

    # Row cresce verso Sud -> +dy_km (Nord) = -dr_px * dy_km
    # Col cresce verso Est -> +dx_km (Est) = +dc_px * dx_km
    dx_km = dc_px * grid["dx_km"]
    dy_km = -dr_px * grid["dy_km"]
    dist_km = math.hypot(dx_km, dy_km)

    return {
        "dx_km": round(float(dx_km), 1),
        "dy_km": round(float(dy_km), 1),
        "dist_km": round(float(dist_km), 1),
        "peak_corr": round(float(np.clip(peak_val, -1.0, 1.0)), 3),
        "valid": True,
    }


# ---------------------------------------------------------------------------
# 2. Stima phase-shift temporale Δt_m (min) su [-180, +180] min
# ---------------------------------------------------------------------------
def _estimate_phase_shift_min(
    model_cube: dict[str, Any],
    epochs_utc: np.ndarray,
    t0_utc: datetime,
    obs_precip: np.ndarray,
    obs_precip_mask: np.ndarray,
    obs_ir: np.ndarray,
    obs_dp_ew: float | None,
    cov_t0: np.ndarray,
    grid: dict[str, Any],
    is_wet_front: bool,
) -> dict[str, Any]:
    """
    Valuta il modello agli istanti (t0 + tau) per tau in [-180..+180] min (passo 15m)
    contro il campo osservato a t0 e determina Δt_m = tau*.
    """
    step_m = int(COUPLING_PARAMS["lag_step_min"])
    max_m = int(COUPLING_PARAMS["max_lag_min"])
    lags = list(range(-max_m, max_m + 1, step_m))

    valid_model = model_cube["valid_mask"]
    valid_radar = valid_model & cov_t0
    t0_ep = float(t0_utc.timestamp())

    p_band_th = float(COUPLING_PARAMS["nwp_precip_band_mmh"])
    w_corr = float(COUPLING_PARAMS["precip_corr_weight"])
    w_iou = float(COUPLING_PARAMS["precip_iou_weight"])
    dp_scale = float(COUPLING_PARAMS["baric_error_scale_hpa"])
    reg_coeff = float(COUPLING_PARAMS["phase_zero_lag_reg"])

    scores = []
    details_by_lag = []

    for tau in lags:
        f_tau = interpolate_model_fields_at_epoch(model_cube, epochs_utc, t0_ep + tau * 60.0)
        mod_p = _prepare_nwp_precip_proxy(f_tau["precip_mmh"])
        mod_c = np.clip(f_tau["cloud_pct"] / 100.0, 0.0, 1.0)
        dp_mod = _compute_model_dp_ew(f_tau["mslp_hpa"], grid, valid_model)

        # Score precipitazione
        r_p = _masked_pearson(obs_precip, mod_p, valid_radar)
        iou_p = _soft_iou(obs_precip_mask, f_tau["precip_mmh"] >= p_band_th, valid_radar)
        s_precip = w_corr * max(r_p, 0.0) + w_iou * iou_p

        # Score nuvolosità / IR
        r_c = _masked_pearson(obs_ir, mod_c, valid_model)
        s_cloud = max(r_c, 0.0)

        # Score gradiente barico ΔP(E-W)
        if obs_dp_ew is not None and dp_mod is not None:
            s_baric = math.exp(-abs(dp_mod - obs_dp_ew) / dp_scale)
        else:
            s_baric = 0.5

        if is_wet_front:
            raw_score = (
                float(COUPLING_PARAMS["phase_w_precip_wet"]) * s_precip
                + float(COUPLING_PARAMS["phase_w_cloud_wet"]) * s_cloud
                + float(COUPLING_PARAMS["phase_w_baric_wet"]) * s_baric
            )
        else:
            raw_score = (
                float(COUPLING_PARAMS["phase_w_cloud_dry"]) * s_cloud
                + float(COUPLING_PARAMS["phase_w_baric_dry"]) * s_baric
            )

        penalized = raw_score - reg_coeff * ((tau / float(max_m)) ** 2)
        scores.append(penalized)
        details_by_lag.append({
            "tau_min": tau,
            "score_total": round(raw_score, 4),
            "r_precip": round(r_p, 3),
            "iou_precip": round(iou_p, 3),
            "r_cloud": round(r_c, 3),
            "dp_ew_hpa": dp_mod,
            "s_baric": round(s_baric, 3),
        })

    arr_s = np.array(scores, dtype=np.float64)
    best_idx = int(np.argmax(arr_s))
    zero_idx = lags.index(0)
    tau_best = float(lags[best_idx])

    # Raffinamento parabolico 3 punti se picco interno
    if 0 < best_idx < len(lags) - 1:
        y0, y1, y2 = arr_s[best_idx - 1], arr_s[best_idx], arr_s[best_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-9:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            tau_best += delta * step_m

    tau_best = float(np.clip(tau_best, -max_m, max_m))
    best_det = details_by_lag[best_idx]
    zero_det = details_by_lag[zero_idx]

    return {
        "dt_min": round(tau_best, 1),
        "best_score": best_det["score_total"],
        "zero_lag_score": zero_det["score_total"],
        "score_gain_from_shift": round(best_det["score_total"] - zero_det["score_total"], 4),
        "r_precip_at_t0": zero_det["r_precip"],
        "r_precip_at_best": best_det["r_precip"],
        "iou_precip_at_t0": zero_det["iou_precip"],
        "iou_precip_at_best": best_det["iou_precip"],
        "r_cloud_at_t0": zero_det["r_cloud"],
        "r_cloud_at_best": best_det["r_cloud"],
        "dp_ew_mod_t0_hpa": zero_det["dp_ew_hpa"],
        "dp_ew_mod_best_hpa": best_det["dp_ew_hpa"],
    }


# ---------------------------------------------------------------------------
# 3. ETA Modello su Vada (locale nella finestra [t0-3h, t0+3h] + phase-implied)
# ---------------------------------------------------------------------------
def _estimate_model_vada_eta(
    model_cube: dict[str, Any],
    epochs_utc: np.ndarray,
    t0_utc: datetime,
    grid: dict[str, Any],
    dt_min: float,
    real_eta: dict[str, Any],
) -> dict[str, Any]:
    """
    Estrae la serie temporale locale intorno a Vada (±0.15°) per il modello in
    [t0 - 3h, t0 + 3h] (passo 15 min) e stima l'ETA del passaggio frontale del modello.
    """
    half_deg = float(COUPLING_PARAMS["vada_box_half_deg"])
    vada_box = (
        (np.abs(grid["lat2d"] - VADA_LAT) <= half_deg)
        & (np.abs(grid["lon2d"] - VADA_LON) <= half_deg)
        & model_cube["valid_mask"]
    )
    if not np.any(vada_box):
        return {"status": "fuori_dominio", "eta_model_solare": None, "delta_eta_min": None}

    step_m = int(COUPLING_PARAMS["lag_step_min"])
    max_m = int(COUPLING_PARAMS["max_lag_min"])
    lags = list(range(-max_m, max_m + 1, step_m))
    t0_ep = float(t0_utc.timestamp())

    p_max_series = []
    p_mean_series = []
    ws_series = []
    wd_series = []
    mslp_series = []

    for tau in lags:
        f = interpolate_model_fields_at_epoch(model_cube, epochs_utc, t0_ep + tau * 60.0)
        p_vals = f["precip_mmh"][vada_box]
        p_max_series.append(float(np.nanmax(p_vals)))
        p_mean_series.append(float(np.nanmean(p_vals)))
        ws_series.append(float(np.nanmean(f["ws10_kn"][vada_box])))
        u_m = float(np.nanmean(f["u10_kn"][vada_box]))
        v_m = float(np.nanmean(f["v10_kn"][vada_box]))
        wd_series.append(float((math.degrees(math.atan2(-u_m, -v_m)) + 360.0) % 360.0))
        mslp_series.append(float(np.nanmean(f["mslp_hpa"][vada_box])))

    p_arr = np.array(p_max_series, dtype=np.float64)
    onset_th = float(COUPLING_PARAMS["nwp_vada_precip_onset_mmh"])
    peak_idx = int(np.argmax(p_arr))
    peak_val = float(p_arr[peak_idx])
    peak_tau = lags[peak_idx]
    zero_idx = lags.index(0)

    # Trova primo superamento soglia precipitazione (arrivo leading edge su Vada)
    above = np.where(p_arr >= onset_th)[0]
    onset_before_window = False
    if len(above) == 0:
        local_status = "nessuna_precip_su_vada_in_finestra"
        onset_tau = None
        onset_sol = None
    else:
        first_idx = int(above[0])
        if first_idx == 0:
            onset_before_window = True
            onset_tau = None
            onset_sol = None
        else:
            onset_tau = int(lags[first_idx])
            onset_sol = dt_utc_to_solare_str(t0_utc + timedelta(minutes=onset_tau))
        if p_arr[zero_idx] >= onset_th:
            local_status = "su_vada_ora"
        elif onset_tau is not None and onset_tau > 0:
            local_status = "in_avvicinamento"
        else:
            local_status = "gia_transitato"

    peak_sol = dt_utc_to_solare_str(t0_utc + timedelta(minutes=peak_tau)) if peak_val >= onset_th else None

    # Confronto diretto ETA modello vs ETA reale
    real_eta_min = real_eta.get("eta_min")
    # ETA phase-implied del modello: ETA_reale + Δt_m
    phase_implied_eta_min = round(float(real_eta_min) + dt_min, 1) if real_eta_min is not None else None
    phase_implied_sol = (
        dt_utc_to_solare_str(t0_utc + timedelta(minutes=phase_implied_eta_min))
        if phase_implied_eta_min is not None
        else None
    )

    # ΔETA locale (onset modello - ETA reale) quando entrambi disponibili
    delta_eta_local_min = None
    if real_eta_min is not None and onset_tau is not None:
        delta_eta_local_min = round(float(onset_tau - real_eta_min), 1)

    return {
        "local_status": local_status,
        "onset_before_window": onset_before_window,
        "vada_precip_t0_mmh": round(float(p_arr[zero_idx]), 2),
        "vada_precip_peak_mmh": round(peak_val, 2),
        "vada_precip_onset_tau_min": onset_tau,
        "vada_precip_onset_solare": onset_sol,
        "vada_precip_peak_tau_min": int(peak_tau) if peak_val >= onset_th else None,
        "vada_precip_peak_solare": peak_sol,
        "vada_ws10_t0_kn": round(ws_series[zero_idx], 1),
        "vada_wd10_t0_deg": round(wd_series[zero_idx], 0),
        "vada_mslp_t0_hpa": round(mslp_series[zero_idx], 1),
        "phase_implied_eta_min": phase_implied_eta_min,
        "phase_implied_eta_solare": phase_implied_sol,
        "delta_eta_local_min": delta_eta_local_min,
        "delta_eta_phase_min": round(dt_min, 1),
        # Serie oraria sintetica [0, +1h, +2h, +3h] per time-warping / blending
        "_series_15m": {
            "lags_min": lags,
            "precip_mmh": p_mean_series,
            "ws10_kn": ws_series,
            "wd10_deg": wd_series,
            "mslp_hpa": mslp_series,
        },
    }


# ---------------------------------------------------------------------------
# 4. Calcolo trust_weight_m normalizzato + Time-Warped Vada Forecast
# ---------------------------------------------------------------------------
def _compute_trust_weights(
    model_results: dict[str, dict[str, Any]],
    coupling_active: bool,
) -> dict[str, float]:
    """
    Calcola pesi normalizzati trust_weight_m (somma = 1.0).
    In assenza di fronte attivo restituisce pesi strettamente neutri (1/M).
    """
    mkeys = list(model_results.keys())
    n_m = len(mkeys)
    if n_m == 0:
        return {}
    if not coupling_active:
        w_neutral = round(1.0 / n_m, 4)
        weights = {mk: w_neutral for mk in mkeys}
        # Garantisce somma esatta 1.0
        weights[mkeys[0]] = round(1.0 - sum(v for k, v in weights.items() if k != mkeys[0]), 4)
        return weights

    s_t = float(COUPLING_PARAMS["trust_scale_time_min"])
    s_x = float(COUPLING_PARAMS["trust_scale_space_km"])
    s_p = float(COUPLING_PARAMS["trust_scale_baric_hpa"])
    wt = float(COUPLING_PARAMS["trust_w_time"])
    wx = float(COUPLING_PARAMS["trust_w_space"])
    ws = float(COUPLING_PARAMS["trust_w_skill"])
    wp = float(COUPLING_PARAMS["trust_w_baric"])
    temp = float(COUPLING_PARAMS["trust_temperature"])

    energies = {}
    for mk, res in model_results.items():
        e_time = (abs(float(res["dt_min"])) / s_t) ** 2
        e_space = (float(res["spatial_offset"]["dist_km"]) / s_x) ** 2
        e_skill = (1.0 - max(float(res["phase_diag"]["best_score"]), 0.0)) ** 2
        dp_err = res.get("dp_ew_error_t0_hpa")
        e_baric = (abs(float(dp_err)) / s_p) ** 2 if dp_err is not None else 0.0

        energies[mk] = wt * e_time + wx * e_space + ws * e_skill + wp * e_baric

    e_min = min(energies.values())
    raw = {mk: math.exp(-(energies[mk] - e_min) / max(temp, 1e-4)) for mk in mkeys}
    tot = sum(raw.values())
    weights = {mk: round(raw[mk] / tot, 4) for mk in mkeys}
    # Correzione arrotondamento sul modello con peso massimo
    top_mk = max(weights, key=lambda k: weights[k])
    weights[top_mk] = round(1.0 - sum(v for k, v in weights.items() if k != top_mk), 4)
    return weights


def _build_warped_vada_forecast(
    model_results: dict[str, dict[str, Any]],
    nwp_remapped: dict[str, Any],
    t0_utc: datetime,
    grid: dict[str, Any],
    coupling_active: bool,
) -> list[dict[str, Any]]:
    """
    Costruisce una previsione ensemble su Vada per t0, t0+1h, t0+2h, t0+3h:
    - Raw mean: media uniforme non shiftata dei modelli.
    - Warped & weighted: ogni modello m viene letto a (t + Δt_m) e pesato con trust_weight_m.
    """
    half_deg = float(COUPLING_PARAMS["vada_box_half_deg"])
    t0_ep = float(t0_utc.timestamp())
    epochs_utc = nwp_remapped["epochs_utc"]
    horizons_min = [0, 60, 120, 180]
    out = []

    for h_min in horizons_min:
        t_eval_ep = t0_ep + h_min * 60.0
        raw_p, raw_ws, raw_u, raw_v, raw_mslp = [], [], [], [], []
        w_p = w_u = w_v = w_mslp = w_tot = 0.0

        for mk, mres in model_results.items():
            mcube = nwp_remapped["models"][mk]
            vada_box = (
                (np.abs(grid["lat2d"] - VADA_LAT) <= half_deg)
                & (np.abs(grid["lon2d"] - VADA_LON) <= half_deg)
                & mcube["valid_mask"]
            )
            if not np.any(vada_box):
                continue

            # Raw (no shift)
            f_raw = interpolate_model_fields_at_epoch(mcube, epochs_utc, t_eval_ep)
            raw_p.append(float(np.nanmean(f_raw["precip_mmh"][vada_box])))
            raw_u.append(float(np.nanmean(f_raw["u10_kn"][vada_box])))
            raw_v.append(float(np.nanmean(f_raw["v10_kn"][vada_box])))
            raw_ws.append(float(np.nanmean(f_raw["ws10_kn"][vada_box])))
            raw_mslp.append(float(np.nanmean(f_raw["mslp_hpa"][vada_box])))

            # Warped (letto a t + Δt_m) e pesato con trust_weight_m
            dt_shift = float(mres["dt_min"]) if coupling_active else 0.0
            t_warp_ep = np.clip(t_eval_ep + dt_shift * 60.0, float(epochs_utc[0]), float(epochs_utc[-1]))
            f_warp = interpolate_model_fields_at_epoch(mcube, epochs_utc, float(t_warp_ep))
            w = float(mres["trust_weight"])
            w_p += w * float(np.nanmean(f_warp["precip_mmh"][vada_box]))
            w_u += w * float(np.nanmean(f_warp["u10_kn"][vada_box]))
            w_v += w * float(np.nanmean(f_warp["v10_kn"][vada_box]))
            w_mslp += w * float(np.nanmean(f_warp["mslp_hpa"][vada_box]))
            w_tot += w

        if w_tot <= 0:
            continue
        w_u /= w_tot
        w_v /= w_tot
        w_ws = math.hypot(w_u, w_v)
        w_wd = (math.degrees(math.atan2(-w_u, -w_v)) + 360.0) % 360.0
        ru = float(np.mean(raw_u))
        rv = float(np.mean(raw_v))
        r_wd = (math.degrees(math.atan2(-ru, -rv)) + 360.0) % 360.0

        out.append({
            "horizon_min": h_min,
            "time_solare": dt_utc_to_solare_str(t0_utc + timedelta(minutes=h_min)),
            "raw_ensemble": {
                "precip_mmh": round(float(np.mean(raw_p)), 2),
                "ws10_kn": round(float(np.mean(raw_ws)), 1),
                "wd10_deg": round(r_wd, 0),
                "mslp_hpa": round(float(np.mean(raw_mslp)), 1),
            },
            "warped_weighted_ensemble": {
                "precip_mmh": round(w_p / w_tot, 2),
                "ws10_kn": round(w_ws, 1),
                "wd10_deg": round(w_wd, 0),
                "mslp_hpa": round(w_mslp / w_tot, 1),
            },
        })

    return out


# ---------------------------------------------------------------------------
# Pipeline principale T04: Front Dynamics Tracker <-> Campi 2D NWP
# ---------------------------------------------------------------------------
def run_front_nwp_coupling(
    target_epoch_ms_utc: int | None = None,
    tracker_result: dict[str, Any] | None = None,
    nwp_coarse: dict[str, Any] | None = None,
    models: list[str] | None = None,
    cache_dir: str = "/tmp/ft_cache_t04",
    nwp_cache_dir: str = "/tmp/ft_nwp_cache",
    metar_pool: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Esegue l'accoppiamento completo Front Dynamics Tracker <-> Campi 2D NWP
    per l'istante target (Ora Solare Italiana Etc/GMT-1).
    """
    # 1. Output osservativo Front Dynamics Tracker
    if tracker_result is None:
        tracker_result = run_front_dynamics_analysis(
            target_epoch_ms_utc=target_epoch_ms_utc,
            cache_dir=cache_dir,
            metar_pool=metar_pool,
        )

    meta = tracker_result["meta"]
    t0_ms = int(meta["t0_epoch_ms_utc"])
    t0_utc = datetime.fromtimestamp(t0_ms / 1000.0, tz=timezone.utc)
    regime = meta["regime"]
    fields = tracker_result["_fields"]
    grid = fields["grid"]

    # Ricostruisci ir_smooth_t0 con lo stesso sigma di front_engine.py
    ir_smooth_t0 = ndimage.gaussian_filter(
        fields["ir_frames"][0], sigma=FRONT_PARAMS["ir_smooth_sigma_px"]
    ).astype(np.float32)
    vmi_smooth_t0 = fields["vmi_smooth_t0"]
    cov_t0 = fields["cov_t0"]

    obs_dp_ew = tracker_result["metar_summary"].get("mslp_east_minus_west_hpa")
    radar_bands = tracker_result["radar_bands"]
    sat_bands = tracker_result["satellite_bands"]
    radar_area_km2 = float(tracker_result["radar_summary"]["active_area_km2"])
    cold_tops_pct = float(tracker_result["satellite_summary"]["cold_tops_pct"])

    # 2. Active-Front Gating (anti-falso-allarme su giorni calmi / velature)
    is_wet_front = (
        regime in ("FRONTE_ATTIVO_PRECIPITATIVO", "BANDA_PRECIPITATIVA_MESOSCALA")
        and len(radar_bands) > 0
        and radar_area_km2 >= float(COUPLING_PARAMS["min_radar_area_km2"])
    )
    m_sum = tracker_result.get("metar_summary") or {}
    s_sum = tracker_result.get("mesoscale_summary") or {}
    has_strong_baric_grad = (
        obs_dp_ew is not None
        and abs(float(obs_dp_ew)) >= float(COUPLING_PARAMS["dry_front_min_abs_dp_ew_hpa"])
    )
    has_strong_synoptic_shift = (
        int(m_sum.get("n_dp_drop", 0)) >= int(COUPLING_PARAMS["dry_front_min_dp_drop_stations"])
        and (int(m_sum.get("n_wind_shift", 0)) + int(s_sum.get("n_wind_shift", 0)))
        >= int(COUPLING_PARAMS["dry_front_min_wind_shift_stations"])
    )
    is_dry_front = (
        regime == "FRONTE_ASCIUTTO_O_PREFRONTALE_NUVOLOSO"
        and len(sat_bands) > 0
        and cold_tops_pct >= float(COUPLING_PARAMS["min_sat_cold_pct"])
        and has_strong_baric_grad
        and (has_strong_synoptic_shift or cold_tops_pct >= 25.0)
    )
    coupling_active = bool(is_wet_front or is_dry_front)
    coupling_mode = "wet_front" if is_wet_front else ("dry_front" if is_dry_front else "inactive_neutral")

    primary_band = (
        radar_bands[0] if is_wet_front else (sat_bands[0] if is_dry_front else (radar_bands[0] if radar_bands else None))
    )
    real_eta = primary_band["vada_eta"] if primary_band else {"status": "nessun_fronte", "eta_min": None, "eta_solare": None}

    # Versori frontali osservati per scomposizione (Δq_normal, Δs_parallel)
    n_advance = None
    e_axis = None
    v_normal_obs = None
    if primary_band is not None:
        adv_rad = math.radians(float(primary_band["advance_heading_deg"]))
        ax_rad = math.radians(float(primary_band["axis_orientation_deg"]))
        n_advance = np.array([math.sin(adv_rad), math.cos(adv_rad)], dtype=np.float64)
        e_axis = np.array([math.sin(ax_rad), math.cos(ax_rad)], dtype=np.float64)
        v_normal_obs = float(primary_band["v_normal_effective_kmh"])

    # 3. Fetch & Remap campi 2D NWP sulla griglia 191x267 nella finestra [t0-3h, t0+3h]
    model_keys = list(models) if models else list(NWP_MODELS.keys())
    if nwp_coarse is None:
        nwp_coarse = fetch_nwp_2d_window(t0_utc, models=model_keys, cache_dir=nwp_cache_dir)

    nwp_remapped = remap_nwp_to_common_grid(nwp_coarse, grid, t0_utc)
    epochs_utc = nwp_remapped["epochs_utc"]

    obs_precip_proxy = _prepare_obs_precip_proxy(vmi_smooth_t0)
    obs_precip_mask = (np.nan_to_num(vmi_smooth_t0, nan=0.0) >= float(COUPLING_PARAMS["obs_vmi_band_dbz"])) & cov_t0
    obs_ir_proxy = _prepare_obs_ir_proxy(ir_smooth_t0)

    # 4. Calcolo metriche per ciascun modello NWP
    model_results: dict[str, dict[str, Any]] = {}
    t0_ep = float(t0_utc.timestamp())

    for mk in model_keys:
        mcube = nwp_remapped["models"][mk]
        f_t0 = interpolate_model_fields_at_epoch(mcube, epochs_utc, t0_ep)
        dp_mod_t0 = _compute_model_dp_ew(f_t0["mslp_hpa"], grid, mcube["valid_mask"])
        dp_err_t0 = round(dp_mod_t0 - obs_dp_ew, 2) if (dp_mod_t0 is not None and obs_dp_ew is not None) else None

        if not coupling_active:
            # Modalità neutra (giorno calmo / nessun fronte): zero falsi allarmi
            eta_mod = _estimate_model_vada_eta(mcube, epochs_utc, t0_utc, grid, 0.0, real_eta)
            eta_mod.pop("_series_15m", None)
            model_results[mk] = {
                "label": NWP_MODELS[mk]["label"],
                "coverage_pct": mcube["coverage_pct"],
                "dt_min": 0.0,
                "phase_label": "neutro_no_fronte",
                "spatial_offset": {
                    "dx_km": 0.0,
                    "dy_km": 0.0,
                    "dist_km": 0.0,
                    "dq_normal_km": None,
                    "ds_parallel_km": None,
                    "peak_corr": None,
                    "valid": False,
                },
                "phase_diag": {
                    "best_score": None,
                    "zero_lag_score": None,
                    "score_gain_from_shift": 0.0,
                    "r_precip_at_t0": None,
                    "r_precip_at_best": None,
                    "iou_precip_at_t0": None,
                    "iou_precip_at_best": None,
                    "r_cloud_at_t0": None,
                    "r_cloud_at_best": None,
                },
                "dp_ew_mod_t0_hpa": dp_mod_t0,
                "dp_ew_error_t0_hpa": dp_err_t0,
                "vada_eta_model": eta_mod,
                "trust_weight": 0.0,  # popolato sotto con 1/M
            }
            continue

        # 4A. Stima Δt_m (minuti)
        phase_diag = _estimate_phase_shift_min(
            model_cube=mcube,
            epochs_utc=epochs_utc,
            t0_utc=t0_utc,
            obs_precip=obs_precip_proxy,
            obs_precip_mask=obs_precip_mask,
            obs_ir=obs_ir_proxy,
            obs_dp_ew=obs_dp_ew,
            cov_t0=cov_t0,
            grid=grid,
            is_wet_front=is_wet_front,
        )
        dt_m = float(phase_diag["dt_min"])
        if dt_m > 10.0:
            phase_label = f"ritardo +{dt_m:.0f}m"
        elif dt_m < -10.0:
            phase_label = f"anticipo {dt_m:.0f}m"
        else:
            phase_label = "in_fase"

        # 4B. Stima offset spaziale 2D (Δx_m, Δy_m) a t0
        if is_wet_front:
            mod_spatial = _prepare_nwp_precip_proxy(f_t0["precip_mmh"])
            sp_off = _estimate_spatial_offset_fft(
                obs_precip_proxy,
                mod_spatial,
                mcube["valid_mask"] & cov_t0,
                grid,
                float(COUPLING_PARAMS["max_spatial_shift_km"]),
            )
        else:
            mod_spatial = np.clip(f_t0["cloud_pct"] / 100.0, 0.0, 1.0)
            sp_off = _estimate_spatial_offset_fft(
                obs_ir_proxy,
                mod_spatial,
                mcube["valid_mask"],
                grid,
                float(COUPLING_PARAMS["max_spatial_shift_km"]),
            )

        # Scomposizione lungo normale n_advance e asse frontale e_axis
        if n_advance is not None and e_axis is not None and sp_off["valid"]:
            sp_off["dq_normal_km"] = round(float(sp_off["dx_km"] * n_advance[0] + sp_off["dy_km"] * n_advance[1]), 1)
            sp_off["ds_parallel_km"] = round(float(sp_off["dx_km"] * e_axis[0] + sp_off["dy_km"] * e_axis[1]), 1)
        else:
            sp_off["dq_normal_km"] = None
            sp_off["ds_parallel_km"] = None

        # 4C. ETA Modello su Vada
        eta_mod = _estimate_model_vada_eta(mcube, epochs_utc, t0_utc, grid, dt_m, real_eta)
        eta_mod.pop("_series_15m", None)

        model_results[mk] = {
            "label": NWP_MODELS[mk]["label"],
            "coverage_pct": mcube["coverage_pct"],
            "dt_min": dt_m,
            "phase_label": phase_label,
            "spatial_offset": sp_off,
            "phase_diag": phase_diag,
            "dp_ew_mod_t0_hpa": dp_mod_t0,
            "dp_ew_error_t0_hpa": dp_err_t0,
            "vada_eta_model": eta_mod,
            "trust_weight": 0.0,
        }

    # 5. Calcolo trust_weight_m normalizzato
    weights = _compute_trust_weights(model_results, coupling_active)
    for mk, w in weights.items():
        model_results[mk]["trust_weight"] = w

    # 6. Ensemble Vada time-warped & weighted (t0..t0+3h)
    warped_forecast = _build_warped_vada_forecast(model_results, nwp_remapped, t0_utc, grid, coupling_active)

    return {
        "meta": {
            "t0_epoch_ms_utc": t0_ms,
            "t0_solare": meta["t0_solare"],
            "timezone": "Etc/GMT-1 (Ora Solare Italiana)",
            "grid_shape": list(grid["shape"]),
            "regime_tracker": regime,
            "coupling_active": coupling_active,
            "coupling_mode": coupling_mode,
            "false_alarm_guard": "neutral_weights" if not coupling_active else "active_front_verified",
        },
        "observed_front": {
            "radar_area_km2": radar_area_km2,
            "radar_max_vmi_dbz": tracker_result["radar_summary"]["max_vmi_dbz"],
            "sat_cloud_cover_pct": tracker_result["satellite_summary"]["cloud_cover_pct"],
            "sat_cold_tops_pct": cold_tops_pct,
            "metar_dp_ew_hpa": obs_dp_ew,
            "vada_obs_vmi_dbz": tracker_result["vada_point"].get("vmi_dbz"),
            "vada_obs_ws_kn": tracker_result["vada_point"].get("ws_kn"),
            "vada_obs_wd_deg": tracker_result["vada_point"].get("wd_deg"),
            "primary_band_id": primary_band["id"] if primary_band else None,
            "primary_morphology": primary_band["morphology"] if primary_band else None,
            "v_normal_kmh": v_normal_obs,
            "advance_card": primary_band["advance_card"] if primary_band else None,
            "leading_edge_n_pts": len(primary_band["leading_edge"]) if primary_band else 0,
            "vada_eta_real": real_eta,
        },
        "models": model_results,
        "warped_vada_forecast": warped_forecast,
    }

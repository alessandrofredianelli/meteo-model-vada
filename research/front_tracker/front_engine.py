"""
Motore di tracciamento della dinamica reale dei fronti (Prototipo Standalone).
Fonde 4 canali osservativi reali sulla griglia mesoscala centrata sul corridoio
sopravvento di Vada (43.35°N, 10.45°E):
  1. Radar-DPC v2 (VMI/SRI/ETM ogni 5m): bande frontali, optical flow, leading edge.
  2. Satellite EUMETView (msg_fes:ir108 + clm ogni 15m): bordo nuvoloso, fronti asciutti, ΔIR.
  3. Campo Termico DPC (TEMP 1h): gradiente |∇T|, Hewson Thermal Front Parameter (TFP), ΔT_2h.
  4. Rete METAR sopravvento (26 stazioni NW Med / Italia): ΔP_3h, wind-shift, ΔTd, wx.

Distinzione fisica chiave:
  Separa la velocità di avvezione delle singole celle lungo il fronte (v_parallel)
  dalla velocità reale di avanzamento normale dell'asse frontale (v_normal),
  calcolata sia per proiezione del flusso ottico sia per spostamento diretto del
  bordo d'attacco (leading edge) sui frame t-90m -> t-60m -> t-30m -> t0.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from .config import (
    FRONT_PARAMS,
    TZ_SOLARE,
    VADA_LAT,
    VADA_LON,
)
from .data_sources import (
    DPCClient,
    EUMETViewClient,
    build_common_grid,
    dt_utc_to_solare_str,
    epoch_ms_to_solare_str,
    fetch_metar_window,
    load_mesoscale_sentinels_window,
)


# ---------------------------------------------------------------------------
# Utilità geometriche e fisiche
# ---------------------------------------------------------------------------
def latlon_to_local_km(lat: np.ndarray | float, lon: np.ndarray | float, ref_lat: float = VADA_LAT, ref_lon: float = VADA_LON):
    """Coordinate locali cartesiane (x_km Est, y_km Nord) rispetto a (ref_lat, ref_lon)."""
    cos_lat = math.cos(math.radians(ref_lat))
    x_km = (np.asarray(lon) - ref_lon) * 111.320 * cos_lat
    y_km = (np.asarray(lat) - ref_lat) * 111.132
    return x_km, y_km


def local_km_to_latlon(x_km: np.ndarray | float, y_km: np.ndarray | float, ref_lat: float = VADA_LAT, ref_lon: float = VADA_LON):
    cos_lat = math.cos(math.radians(ref_lat))
    lat = ref_lat + np.asarray(y_km) / 111.132
    lon = ref_lon + np.asarray(x_km) / (111.320 * cos_lat)
    return lat, lon


def heading_deg_from_uv(u: float, v: float) -> float:
    """Direzione verso cui si muove il vettore (0°=N, 90°=E, 180°=S, 270°=W)."""
    return float((math.degrees(math.atan2(u, v)) + 360.0) % 360.0)


def deg_to_card16(deg: float) -> str:
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((deg + 11.25) // 22.5) % 16]


def nan_gaussian_filter(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Filtro gaussiano normalizzato che ignora correttamente i NaN (es. mare su DPC TEMP)."""
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.full_like(arr, np.nan, dtype=np.float32)
    filled = np.where(valid, arr, 0.0).astype(np.float32)
    weights = valid.astype(np.float32)
    num = ndimage.gaussian_filter(filled, sigma=sigma, mode="nearest")
    den = ndimage.gaussian_filter(weights, sigma=sigma, mode="nearest")
    out = np.where(den > 0.15, num / np.maximum(den, 1e-6), np.nan)
    return out.astype(np.float32)


def circular_diff_deg(new_deg: float, old_deg: float) -> float:
    """Differenza angolare firmata in (-180, +180]: positivo = rotazione oraria (veering)."""
    d = (new_deg - old_deg + 180.0) % 360.0 - 180.0
    return float(d)


# ---------------------------------------------------------------------------
# Optical Flow denso multi-frame (Farneback)
# ---------------------------------------------------------------------------
def compute_optical_flow_kmh(
    prev_field: np.ndarray,
    curr_field: np.ndarray,
    dt_minutes: float,
    grid: dict[str, Any],
    vmin: float,
    vmax: float,
    sigma: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcola campo di velocità (u_kmh Est, v_kmh Nord) tra due frame con Farneback piramidale.
    """
    a = np.nan_to_num(prev_field, nan=vmin)
    b = np.nan_to_num(curr_field, nan=vmin)
    if sigma > 0:
        a = ndimage.gaussian_filter(a, sigma=sigma)
        b = ndimage.gaussian_filter(b, sigma=sigma)

    a_u8 = np.clip((a - vmin) / max(vmax - vmin, 1e-3) * 255.0, 0, 255).astype(np.uint8)
    b_u8 = np.clip((b - vmin) / max(vmax - vmin, 1e-3) * 255.0, 0, 255).astype(np.uint8)

    flow = cv2.calcOpticalFlowFarneback(
        a_u8,
        b_u8,
        None,
        pyr_scale=0.5,
        levels=5,
        winsize=21,
        iterations=5,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    )
    dt_h = max(dt_minutes / 60.0, 1e-3)
    # flow[...,0] = dx pixel (+Est), flow[...,1] = dy pixel (+Sud -> invertiamo per +Nord)
    u_kmh = (flow[:, :, 0] * grid["dx_km"]) / dt_h
    v_kmh = (-flow[:, :, 1] * grid["dy_km"]) / dt_h
    # Clip fisico anti-outlier
    spd = np.hypot(u_kmh, v_kmh)
    max_s = FRONT_PARAMS["max_front_speed_kmh"] * 1.4
    scale = np.where(spd > max_s, max_s / np.maximum(spd, 1e-6), 1.0)
    return (u_kmh * scale).astype(np.float32), (v_kmh * scale).astype(np.float32)


# ---------------------------------------------------------------------------
# Estrazione bande frontali, asse principale e bordo d'attacco (Leading Edge)
# ---------------------------------------------------------------------------
def _extract_leading_edge_polyline(
    mask: np.ndarray,
    weights: np.ndarray,
    grid: dict[str, Any],
    center_xy: tuple[float, float],
    e_axis: np.ndarray,
    n_advance: np.ndarray,
    n_bins: int = 16,
) -> list[dict[str, float]]:
    """
    Estrae la polilinea del bordo d'attacco (leading edge) della banda frontale
    dividendo la banda in strisce lungo l'asse principale e_axis e prendendo il
    90° percentile lungo la normale di avanzamento n_advance.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) < 12:
        return []
    px_x, px_y = latlon_to_local_km(grid["lat2d"][ys, xs], grid["lon2d"][ys, xs])
    dx = px_x - center_xy[0]
    dy = px_y - center_xy[1]

    # Coordinate ruotate: s lungo l'asse del fronte, q lungo la normale di avanzamento
    s = dx * e_axis[0] + dy * e_axis[1]
    q = dx * n_advance[0] + dy * n_advance[1]
    w = weights[ys, xs]

    s_lo, s_hi = np.percentile(s, [4, 96])
    if s_hi - s_lo < 15.0:
        return []

    edges = np.linspace(s_lo, s_hi, n_bins + 1)
    pts_s, pts_q = [], []
    for i in range(n_bins):
        in_bin = (s >= edges[i]) & (s <= edges[i + 1])
        if np.sum(in_bin) < 3:
            continue
        s_mid = 0.5 * (edges[i] + edges[i + 1])
        # Bordo avanzato: 88° percentile lungo la normale di avanzamento
        q_lead = float(np.percentile(q[in_bin], 88))
        pts_s.append(s_mid)
        pts_q.append(q_lead)

    if len(pts_s) < 3:
        return []

    # Leggero smoothing 1D lungo il fronte per linea pulita
    q_arr = np.array(pts_q, dtype=np.float64)
    if len(q_arr) >= 5:
        q_arr = ndimage.uniform_filter1d(q_arr, size=3, mode="nearest")

    poly = []
    for sv, qv in zip(pts_s, q_arr):
        lx = center_xy[0] + sv * e_axis[0] + qv * n_advance[0]
        ly = center_xy[1] + sv * e_axis[1] + qv * n_advance[1]
        lat_p, lon_p = local_km_to_latlon(lx, ly)
        poly.append({"lat": round(float(lat_p), 4), "lon": round(float(lon_p), 4), "x_km": round(float(lx), 1), "y_km": round(float(ly), 1)})
    return poly


def _measure_edge_progression_along_normal(
    masks_by_offset: dict[int, np.ndarray],
    grid: dict[str, Any],
    center_xy: tuple[float, float],
    e_axis: np.ndarray,
    n_advance: np.ndarray,
    band_half_len_km: float,
) -> dict[str, Any]:
    """
    Misura lo spostamento REALE (in km) del bordo d'attacco lungo la normale n_advance
    nei frame passati (es. t-90m, t-60m, t-30m, t-15m, t0) dentro il corridoio trasversale
    centrato sul fronte attuale.
    Restituisce velocità normale reale (km/h), accelerazione e posizioni q(t).
    """
    x2d, y2d = latlon_to_local_km(grid["lat2d"], grid["lon2d"])
    s2d = (x2d - center_xy[0]) * e_axis[0] + (y2d - center_xy[1]) * e_axis[1]
    q2d = (x2d - center_xy[0]) * n_advance[0] + (y2d - center_xy[1]) * n_advance[1]

    # Corridoio lungo l'asse del fronte attuale (±80% della semilunghezza, almeno ±50 km)
    s_lim = max(band_half_len_km * 0.85, 50.0)
    corridor = (np.abs(s2d) <= s_lim) & (q2d >= -160.0) & (q2d <= 120.0)

    samples = []
    for offset_min in sorted(masks_by_offset.keys(), reverse=True):
        m = masks_by_offset[offset_min] & corridor
        if np.sum(m) < 15:
            continue
        q_vals = q2d[m]
        q_lead = float(np.percentile(q_vals, 85))
        q_med = float(np.median(q_vals))
        samples.append({
            "offset_min": int(offset_min),
            "t_rel_h": -offset_min / 60.0,
            "q_lead_km": round(q_lead, 2),
            "q_med_km": round(q_med, 2),
            "px_count": int(np.sum(m)),
        })

    if len(samples) < 2:
        return {"v_normal_edge_kmh": None, "accel_kmh_per_h": None, "samples": samples}

    ts = np.array([s["t_rel_h"] for s in samples], dtype=np.float64)
    qs = np.array([s["q_lead_km"] for s in samples], dtype=np.float64)
    # Regressione lineare robusta (pendenza = velocità avanzamento normale del bordo in km/h)
    slope, _ = np.polyfit(ts, qs, 1)

    accel = None
    if len(samples) >= 3:
        # Confronta velocità prima metà vs seconda metà
        v_early = (qs[1] - qs[0]) / max(ts[1] - ts[0], 1e-3)
        v_late = (qs[-1] - qs[-2]) / max(ts[-1] - ts[-2], 1e-3)
        dt_mid = 0.5 * ((ts[-1] + ts[-2]) - (ts[1] + ts[0]))
        if dt_mid > 0.15:
            accel = float((v_late - v_early) / dt_mid)

    return {
        "v_normal_edge_kmh": round(float(slope), 1),
        "accel_kmh_per_h": round(accel, 1) if accel is not None else None,
        "samples": samples,
    }


def _compute_vada_eta(
    polyline: list[dict[str, float]],
    center_xy: tuple[float, float],
    n_advance: np.ndarray,
    v_normal_kmh: float,
    t0_utc: datetime,
) -> dict[str, Any]:
    """
    Calcola distanza da Vada (0,0 in coordinate locali) e ETA del fronte su Vada
    in Ora Solare Italiana (Etc/GMT-1).
    """
    if not polyline:
        return {"status": "non_determinabile"}

    xs = np.array([p["x_km"] for p in polyline], dtype=np.float64)
    ys = np.array([p["y_km"] for p in polyline], dtype=np.float64)
    dists = np.hypot(xs, ys)
    min_idx = int(np.argmin(dists))
    min_dist_km = float(dists[min_idx])

    # Distanza firmata di Vada (0,0) davanti al punto più vicino del leading edge lungo n_advance:
    # > 0 significa che Vada è DAVANTI al fronte (fronte in avvicinamento)
    # < 0 significa che il fronte ha già superato Vada lungo la normale
    near_x, near_y = xs[min_idx], ys[min_idx]
    signed_ahead_km = float((-near_x) * n_advance[0] + (-near_y) * n_advance[1])

    # Controlla anche l'allineamento laterale (Vada cade dentro il fronte o lateralmente?)
    # Vettore dal baricentro fronte a Vada proiettato ortogonalmente a n_advance
    e_perp = np.array([-n_advance[1], n_advance[0]])
    lateral_offset_km = abs(float((-center_xy[0]) * e_perp[0] + (-center_xy[1]) * e_perp[1]))
    front_span_km = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))

    if min_dist_km < 15.0 or (-15.0 <= signed_ahead_km <= 8.0 and lateral_offset_km <= max(front_span_km * 0.75, 110.0)):
        return {
            "status": "su_vada_ora",
            "min_dist_km": round(min_dist_km, 1),
            "signed_ahead_km": round(signed_ahead_km, 1),
            "eta_min": 0,
            "eta_solare": dt_utc_to_solare_str(t0_utc),
            "lateral_offset_km": round(lateral_offset_km, 1),
        }

    if signed_ahead_km <= 0.0:
        return {
            "status": "gia_transitato",
            "min_dist_km": round(min_dist_km, 1),
            "signed_ahead_km": round(signed_ahead_km, 1),
            "eta_min": None,
            "eta_solare": None,
            "lateral_offset_km": round(lateral_offset_km, 1),
        }

    if v_normal_kmh < FRONT_PARAMS["min_front_speed_kmh"]:
        return {
            "status": "stazionario_o_allontanamento",
            "min_dist_km": round(min_dist_km, 1),
            "signed_ahead_km": round(signed_ahead_km, 1),
            "eta_min": None,
            "eta_solare": None,
            "lateral_offset_km": round(lateral_offset_km, 1),
        }

    # Se il fronte è molto spostato lateralmente rispetto a Vada (es. solo Alpi/Veneto)
    on_collision_course = lateral_offset_km <= max(front_span_km * 0.75, 95.0)
    eta_h = signed_ahead_km / v_normal_kmh
    eta_min = int(round(eta_h * 60.0))
    if eta_min > 480:
        return {
            "status": "distante_oltre_8h",
            "min_dist_km": round(min_dist_km, 1),
            "signed_ahead_km": round(signed_ahead_km, 1),
            "eta_min": None,
            "eta_solare": None,
            "lateral_offset_km": round(lateral_offset_km, 1),
        }
    eta_dt_utc = t0_utc + timedelta(minutes=eta_min)

    return {
        "status": "in_avvicinamento" if on_collision_course else "passaggio_laterale",
        "min_dist_km": round(min_dist_km, 1),
        "signed_ahead_km": round(signed_ahead_km, 1),
        "eta_min": eta_min,
        "eta_solare": dt_utc_to_solare_str(eta_dt_utc),
        "eta_min_fast": int(round(eta_min * 0.80)),
        "eta_min_slow": int(round(eta_min * 1.25)),
        "lateral_offset_km": round(lateral_offset_km, 1),
    }


def extract_band_objects(
    field_t0: np.ndarray,
    masks_by_offset: dict[int, np.ndarray],
    u_flow: np.ndarray,
    v_flow: np.ndarray,
    grid: dict[str, Any],
    thresh: float,
    min_area_km2: float,
    t0_utc: datetime,
    source_kind: str,
    max_objects: int = 3,
) -> list[dict[str, Any]]:
    """
    Segmenta le bande frontali/nuvolose principali dal campo smussato a t0,
    calcola orientamento PCA, velocità delle celle vs velocità normale del fronte,
    polilinea del bordo d'attacco e ETA su Vada.
    """
    px_area_km2 = grid["dx_km"] * grid["dy_km"]
    mask0 = masks_by_offset[0]
    labeled, n_feat = ndimage.label(mask0)
    if n_feat == 0:
        return []

    candidates = []
    for lbl in range(1, n_feat + 1):
        comp = labeled == lbl
        n_px = int(np.sum(comp))
        area_km2 = n_px * px_area_km2
        if area_km2 < min_area_km2:
            continue
        vals = np.nan_to_num(field_t0[comp], nan=0.0)
        score = float(area_km2 * np.mean(vals))
        candidates.append((score, lbl, comp, area_km2))

    candidates.sort(key=lambda x: x[0], reverse=True)
    results = []

    for rank, (_, lbl, comp, area_km2) in enumerate(candidates[:max_objects], start=1):
        ys, xs = np.nonzero(comp)
        w = np.clip(np.nan_to_num(field_t0[ys, xs], nan=0.0) - thresh * 0.5, 0.5, None)
        px_x, px_y = latlon_to_local_km(grid["lat2d"][ys, xs], grid["lon2d"][ys, xs])

        cx = float(np.average(px_x, weights=w))
        cy = float(np.average(px_y, weights=w))
        clat, clon = local_km_to_latlon(cx, cy)

        # PCA ponderata in km per asse del fronte (e_axis) e normale (n_vec)
        dx = px_x - cx
        dy = px_y - cy
        w_norm = w / np.sum(w)
        cov = np.array([
            [np.sum(w_norm * dx * dx), np.sum(w_norm * dx * dy)],
            [np.sum(w_norm * dx * dy), np.sum(w_norm * dy * dy)],
        ])
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 1.0)
        eigvecs = eigvecs[:, order]
        e_axis = eigvecs[:, 0]  # lungo la banda frontale
        n_vec = eigvecs[:, 1]   # ortogonale alla banda frontale

        length_km = float(3.5 * math.sqrt(eigvals[0]))
        width_km = float(3.5 * math.sqrt(eigvals[1]))
        elongation = float(math.sqrt(eigvals[0] / eigvals[1]))

        # Vettore di flusso medio ponderato dentro la banda
        u_mean = float(np.average(u_flow[ys, xs], weights=w))
        v_mean = float(np.average(v_flow[ys, xs], weights=w))
        flow_speed = float(math.hypot(u_mean, v_mean))
        flow_heading = heading_deg_from_uv(u_mean, v_mean)

        # Orienta la normale n_advance nella direzione di moto del fronte
        if (u_mean * n_vec[0] + v_mean * n_vec[1]) < 0:
            n_advance = -n_vec
        else:
            n_advance = n_vec

        # Proiezioni del flusso: v_normal (avanzamento fronte) e v_parallel (scorrimento lungo l'asse)
        v_normal_flow = float(u_mean * n_advance[0] + v_mean * n_advance[1])
        v_parallel_flow = float(u_mean * e_axis[0] + v_mean * e_axis[1])

        # Estrae bordo d'attacco reale a t0
        polyline = _extract_leading_edge_polyline(comp, np.nan_to_num(field_t0, nan=0.0), grid, (cx, cy), e_axis, n_advance)

        # Traccia lo spostamento diretto del bordo d'attacco nei frame passati
        prog = _measure_edge_progression_along_normal(
            masks_by_offset, grid, (cx, cy), e_axis, n_advance, band_half_len_km=0.5 * length_km
        )

        # Combina v_normal da spostamento diretto del bordo (se coerente) e da optical flow
        v_edge = prog["v_normal_edge_kmh"]
        if v_edge is not None and -40.0 <= v_edge <= FRONT_PARAMS["max_front_speed_kmh"]:
            v_normal_eff = 0.60 * v_edge + 0.40 * v_normal_flow
        else:
            v_normal_eff = v_normal_flow

        # Orientamento asse del fronte in gradi (0..180, es. 45° = NE-SW)
        axis_az = float(heading_deg_from_uv(e_axis[0], e_axis[1]) % 180.0)
        advance_heading = heading_deg_from_uv(n_advance[0], n_advance[1])

        # Classificazione morfologica
        if source_kind == "radar":
            if elongation >= 1.9 and length_km >= 75.0:
                morph = "Banda Frontale Lineare"
            elif area_km2 >= 3500.0:
                morph = "Sistema Frontale / Mesoscala"
            else:
                morph = "Nucleo / Banda Locale"
        else:
            morph = "Scudo Nuvoloso Frontale" if elongation >= 1.6 else "Ammasso Nuvoloso Sinottico"

        # Rischio rigenerazione/stazionarietà (training): celle corrono lungo il fronte più veloci del fronte stesso
        training_ratio = abs(v_parallel_flow) / max(abs(v_normal_eff), 2.0)

        eta = _compute_vada_eta(polyline, (cx, cy), n_advance, v_normal_eff, t0_utc)

        results.append({
            "id": f"{source_kind}_{rank}",
            "source": source_kind,
            "morphology": morph,
            "area_km2": round(area_km2, 0),
            "length_km": round(length_km, 1),
            "width_km": round(width_km, 1),
            "elongation": round(elongation, 2),
            "centroid": {"lat": round(float(clat), 3), "lon": round(float(clon), 3), "x_km": round(cx, 1), "y_km": round(cy, 1)},
            "intensity_mean": round(float(np.nanmean(field_t0[ys, xs])), 1),
            "intensity_max": round(float(np.nanmax(field_t0[ys, xs])), 1),
            "axis_orientation_deg": round(axis_az, 1),
            "advance_heading_deg": round(advance_heading, 1),
            "advance_card": deg_to_card16(advance_heading),
            "cell_flow_kmh": round(flow_speed, 1),
            "cell_flow_heading_deg": round(flow_heading, 1),
            "cell_flow_card": deg_to_card16(flow_heading),
            "u_flow_kmh": round(u_mean, 1),
            "v_flow_kmh": round(v_mean, 1),
            "v_normal_flow_kmh": round(v_normal_flow, 1),
            "v_normal_edge_kmh": v_edge,
            "v_normal_effective_kmh": round(v_normal_eff, 1),
            "v_parallel_kmh": round(v_parallel_flow, 1),
            "training_ratio": round(training_ratio, 2),
            "accel_kmh_per_h": prog["accel_kmh_per_h"],
            "progression_samples": prog["samples"],
            "leading_edge": polyline,
            "vada_eta": eta,
        })

    return results


# ---------------------------------------------------------------------------
# Diagnostica Termica Frontale (DPC TEMP 1h: |∇T|, Hewson TFP, ΔT_2h)
# ---------------------------------------------------------------------------
def analyze_thermal_field(
    temp_t0: np.ndarray,
    temp_prev: np.ndarray | None,
    grid: dict[str, Any],
) -> dict[str, Any]:
    """
    Calcola gradiente termico orizzontale |∇T| (°C / 100 km), Thermal Front Parameter (TFP)
    di Hewson e variazione termica ΔT_2h sulla terraferma italiana.
    """
    t_sm = nan_gaussian_filter(temp_t0, sigma=FRONT_PARAMS["temp_smooth_sigma_px"])
    # Derivate spaziali in °C / km (asse y = Nord, quindi -dy per row crescente verso Sud)
    dT_dy_row, dT_dx_col = np.gradient(t_sm, grid["dy_km"], grid["dx_km"])
    dT_dx = dT_dx_col
    dT_dy = -dT_dy_row
    grad_mag_per_100km = np.hypot(dT_dx, dT_dy) * 100.0

    # Hewson TFP = -∇|∇T| · (∇T / |∇T|) in °C / (100 km)^2
    g_sm = nan_gaussian_filter(grad_mag_per_100km, sigma=2.0)
    dg_dy_row, dg_dx_col = np.gradient(g_sm, grid["dy_km"], grid["dx_km"])
    dg_dx = dg_dx_col * 100.0
    dg_dy = -dg_dy_row * 100.0
    norm = np.maximum(np.hypot(dT_dx, dT_dy), 1e-5)
    tfp = -(dg_dx * (dT_dx / norm) + dg_dy * (dT_dy / norm))

    dt_field = None
    dt_stats = {}
    if temp_prev is not None:
        dt_field = (t_sm - nan_gaussian_filter(temp_prev, sigma=FRONT_PARAMS["temp_smooth_sigma_px"])).astype(np.float32)
        valid_dt = dt_field[np.isfinite(dt_field)]
        if len(valid_dt) > 50:
            dt_stats = {
                "p10_c": round(float(np.percentile(valid_dt, 10)), 2),
                "median_c": round(float(np.median(valid_dt)), 2),
                "p90_c": round(float(np.percentile(valid_dt, 90)), 2),
            }

    valid_g = grad_mag_per_100km[np.isfinite(grad_mag_per_100km)]
    strong_px = int(np.sum(valid_g >= FRONT_PARAMS["temp_grad_thresh_c_per_100km"]))
    return {
        "temp_smooth": t_sm,
        "grad_c_per_100km": grad_mag_per_100km.astype(np.float32),
        "tfp": tfp.astype(np.float32),
        "dt_2h": dt_field,
        "summary": {
            "valid_pct": round(float(np.isfinite(temp_t0).mean() * 100.0), 1),
            "temp_min_c": round(float(np.nanmin(temp_t0)), 1) if np.any(np.isfinite(temp_t0)) else None,
            "temp_max_c": round(float(np.nanmax(temp_t0)), 1) if np.any(np.isfinite(temp_t0)) else None,
            "grad_p90_c_100km": round(float(np.percentile(valid_g, 90)), 2) if len(valid_g) > 20 else None,
            "grad_max_c_100km": round(float(np.max(valid_g)), 2) if len(valid_g) > 20 else None,
            "strong_gradient_px": strong_px,
            "dt_2h_stats": dt_stats,
        },
    }


# ---------------------------------------------------------------------------
# Diagnostica Rete METAR sopravvento (ΔP_3h, Wind-Shift, ΔTd, Wx)
# ---------------------------------------------------------------------------
def analyze_metar_network(records: list[dict[str, Any]], t0_utc: datetime) -> dict[str, Any]:
    """
    Aggrega i METAR per stazione e calcola le firme frontali al suolo:
    - ΔP_3h (caduta barica prefrontale / risalita post-frontale)
    - Wind-shift Δdir_2h (rotazione vento ≥ 35° con vento ≥ 6 kn)
    - ΔT_2h e ΔTd_2h
    - Meteo attivo (RA/TS/SH)
    """
    by_icao: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if rec.get("icao"):
            by_icao.setdefault(rec["icao"], []).append(rec)

    stations_out = []
    n_dp_drop = 0
    n_dp_rise = 0
    n_wind_shift = 0
    n_precip = 0

    for icao, rows in sorted(by_icao.items()):
        rows.sort(key=lambda r: r["obs_epoch"])
        latest = rows[-1]
        t_lat = latest["obs_epoch"]

        # Trova osservazione più vicina a -3h (tra -2h e -4h) e -2h (tra -1h e -3h)
        def find_near(hours_ago: float, min_h: float, max_h: float):
            best_r = None
            best_err = 1e9
            for r in rows[:-1]:
                age_h = (t_lat - r["obs_epoch"]) / 3600.0
                if min_h <= age_h <= max_h:
                    err = abs(age_h - hours_ago)
                    if err < best_err:
                        best_err = err
                        best_r = r
            return best_r

        r_3h = find_near(3.0, 1.8, 4.2)
        r_2h = find_near(2.0, 1.0, 3.2)

        dp_3h = None
        if r_3h and latest["altim_hpa"] is not None and r_3h["altim_hpa"] is not None:
            dt_h = max((t_lat - r_3h["obs_epoch"]) / 3600.0, 0.5)
            dp_3h = round((latest["altim_hpa"] - r_3h["altim_hpa"]) * (3.0 / dt_h), 2)

        d_dir = None
        if (
            r_2h
            and latest["wdir_deg"] is not None
            and r_2h["wdir_deg"] is not None
            and (latest["wspd_kn"] or 0.0) >= FRONT_PARAMS["metar_min_wind_kn"]
            and (r_2h["wspd_kn"] or 0.0) >= 3.0
        ):
            d_dir = round(circular_diff_deg(latest["wdir_deg"], r_2h["wdir_deg"]), 0)

        d_temp = None
        if r_2h and latest["temp_c"] is not None and r_2h["temp_c"] is not None:
            d_temp = round(float(latest["temp_c"]) - float(r_2h["temp_c"]), 1)

        d_dewp = None
        if r_2h and latest["dewp_c"] is not None and r_2h["dewp_c"] is not None:
            d_dewp = round(float(latest["dewp_c"]) - float(r_2h["dewp_c"]), 1)

        flags = []
        if dp_3h is not None and dp_3h <= FRONT_PARAMS["metar_dp3h_drop_hpa"]:
            flags.append("caduta_barica")
            n_dp_drop += 1
        if dp_3h is not None and dp_3h >= FRONT_PARAMS["metar_dp3h_rise_hpa"]:
            flags.append("risalita_barica")
            n_dp_rise += 1
        if d_dir is not None and abs(d_dir) >= FRONT_PARAMS["metar_wind_shift_deg"]:
            flags.append("wind_shift")
            n_wind_shift += 1
        wx = latest["wx"] or ""
        if any(tok in wx for tok in ("RA", "TS", "SH", "SN", "GR", "DZ")):
            flags.append("precip_attiva")
            n_precip += 1

        stations_out.append({
            "icao": icao,
            "name": latest["name"],
            "lat": latest["lat"],
            "lon": latest["lon"],
            "time_solare": latest["time_solare"],
            "temp_c": latest["temp_c"],
            "dewp_c": latest["dewp_c"],
            "wdir_deg": latest["wdir_deg"],
            "wspd_kn": latest["wspd_kn"],
            "wgst_kn": latest["wgst_kn"],
            "altim_hpa": latest["altim_hpa"],
            "wx": wx,
            "cover": latest["cover"],
            "dp_3h_hpa": dp_3h,
            "ddir_2h_deg": d_dir,
            "dtemp_2h_c": d_temp,
            "ddewp_2h_c": d_dewp,
            "flags": flags,
        })

    # Gradiente barico ovest->est (Provenza/Corsica vs Toscana/Lazio)
    w_press = [s["altim_hpa"] for s in stations_out if s["altim_hpa"] and s["lon"] is not None and s["lon"] < 9.5]
    e_press = [s["altim_hpa"] for s in stations_out if s["altim_hpa"] and s["lon"] is not None and s["lon"] >= 10.5]
    grad_w_e = round(float(np.mean(e_press) - np.mean(w_press)), 2) if (w_press and e_press) else None

    return {
        "stations": stations_out,
        "summary": {
            "n_stations": len(stations_out),
            "n_dp_drop": n_dp_drop,
            "n_dp_rise": n_dp_rise,
            "n_wind_shift": n_wind_shift,
            "n_precip": n_precip,
            "mslp_east_minus_west_hpa": grad_w_e,
        },
    }


# ---------------------------------------------------------------------------
# Diagnostica Anello Interno Mesoscala (MeteoNetwork + CFR Toscana + LaMMA)
# ---------------------------------------------------------------------------
def analyze_mesoscale_sentinels(
    records: list[dict[str, Any]],
    t0_utc: datetime,
    source_meta: dict[str, Any],
) -> dict[str, Any]:
    """
    Aggrega le stazioni dell'anello interno (passo 15 min) e calcola firme mesoscala:
    - wind_shift su 1h (>= 35 deg con vento >= 6 kn)
    - caduta/risalita barica ΔP_1h
    - raffiche forti (>= 18 kn) e variazione termica ΔT_1h
    """
    t0_ep = int(t0_utc.timestamp())
    by_code: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if rec.get("code"):
            by_code.setdefault(rec["code"], []).append(rec)

    out_stations = []
    n_shift = 0
    n_gust = 0
    n_dp_drop = 0

    for code, rows in sorted(by_code.items()):
        rows.sort(key=lambda r: r["obs_epoch"])
        latest = rows[-1]
        age_min = (t0_ep - latest["obs_epoch"]) / 60.0
        # Scarta letture troppo vecchie (> 120 min rispetto a t0)
        if age_min > 120.0:
            continue

        t_lat = latest["obs_epoch"]
        r_1h = None
        best_err = 1e9
        for r in rows[:-1]:
            dt_m = (t_lat - r["obs_epoch"]) / 60.0
            if 30.0 <= dt_m <= 120.0:
                err = abs(dt_m - 60.0)
                if err < best_err:
                    best_err = err
                    r_1h = r

        dp_1h = None
        if r_1h and latest.get("press_hpa") is not None and r_1h.get("press_hpa") is not None:
            dt_h = max((t_lat - r_1h["obs_epoch"]) / 3600.0, 0.4)
            dp_1h = round((latest["press_hpa"] - r_1h["press_hpa"]) / dt_h, 2)

        ddir_1h = None
        if (
            r_1h
            and latest.get("wd_deg") is not None
            and r_1h.get("wd_deg") is not None
            and (latest.get("ws_kn") or 0.0) >= FRONT_PARAMS["metar_min_wind_kn"]
            and (r_1h.get("ws_kn") or 0.0) >= 3.0
        ):
            ddir_1h = round(circular_diff_deg(latest["wd_deg"], r_1h["wd_deg"]), 0)

        dtemp_1h = None
        if r_1h and latest.get("temp_c") is not None and r_1h.get("temp_c") is not None:
            dtemp_1h = round(latest["temp_c"] - r_1h["temp_c"], 1)

        flags = []
        if ddir_1h is not None and abs(ddir_1h) >= FRONT_PARAMS["sentinel_wind_shift_deg"]:
            flags.append("wind_shift")
            n_shift += 1
        if dp_1h is not None and dp_1h <= FRONT_PARAMS["sentinel_dp1h_drop_hpa"]:
            flags.append("caduta_barica")
            n_dp_drop += 1
        if (latest.get("gust_kn") or latest.get("ws_kn") or 0.0) >= 18.0:
            flags.append("raffica_forte")
            n_gust += 1

        out_stations.append({
            "code": code,
            "name": latest["name"],
            "source": latest["source"],
            "role": latest["role"],
            "lat": latest["lat"],
            "lon": latest["lon"],
            "time_solare": latest["time_solare"],
            "age_min": round(max(age_min, 0.0), 0),
            "ws_kn": latest.get("ws_kn"),
            "gust_kn": latest.get("gust_kn"),
            "wd_deg": latest.get("wd_deg"),
            "temp_c": latest.get("temp_c"),
            "rh_pct": latest.get("rh_pct"),
            "press_hpa": latest.get("press_hpa"),
            "rad_wm2": latest.get("rad_wm2"),
            "dp_1h_hpa": dp_1h,
            "ddir_1h_deg": ddir_1h,
            "dtemp_1h_c": dtemp_1h,
            "flags": flags,
        })

    return {
        "stations": out_stations,
        "summary": {
            "n_stations": len(out_stations),
            "n_mnw": sum(1 for s in out_stations if s["source"] == "meteonetwork"),
            "n_cfr": sum(1 for s in out_stations if s["source"] == "cfr"),
            "n_lamma": sum(1 for s in out_stations if s["source"] == "lamma"),
            "n_wind_shift": n_shift,
            "n_dp_drop": n_dp_drop,
            "n_strong_gust": n_gust,
            "cfr_live": source_meta.get("cfr_live", False),
            "mnw_mode": source_meta.get("mnw_mode", "unknown"),
        },
    }


# ---------------------------------------------------------------------------
# Pipeline completa di analisi a un istante target (Live o Storico DPC 14gg)
# ---------------------------------------------------------------------------
def run_front_dynamics_analysis(
    target_epoch_ms_utc: int | None = None,
    cache_dir: str = "/tmp/ft_cache",
    metar_pool: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Esegue l'analisi multi-sorgente completa della dinamica reale dei fronti
    all'istante `target_epoch_ms_utc` (cadenza nativa 15 min; se None usa live DPC).
    """
    grid = build_common_grid()
    dpc = DPCClient(cache_dir=cache_dir)
    eum = EUMETViewClient(cache_dir=cache_dir)

    if target_epoch_ms_utc is None:
        last_vmi = dpc.find_last_product("VMI")
        t0_ms = int(last_vmi["time"]) - 5 * 60 * 1000
    else:
        t0_ms = (int(target_epoch_ms_utc) // 300000) * 300000

    t0_utc = datetime.fromtimestamp(t0_ms / 1000.0, tz=timezone.utc)
    offsets = FRONT_PARAMS["history_offsets_min"]  # [60, 45, 30, 15, 0]

    # 1. Radar-DPC VMI (multi-frame 15m per optical flow e tracking bordo d'attacco) + SRI a t0
    vmi_frames: dict[int, np.ndarray] = {}
    vmi_smooth_frames: dict[int, np.ndarray] = {}
    vmi_masks: dict[int, np.ndarray] = {}
    cov_t0 = None

    for off in offsets:
        t_ms = t0_ms - off * 60 * 1000
        try:
            vmi, cov = dpc.fetch_radar_on_grid("VMI", t_ms, grid)
        except Exception:
            vmi, cov = dpc.fetch_radar_on_grid("VMI", t_ms - 300000, grid)
        vmi_frames[off] = vmi
        if off == 0:
            cov_t0 = cov
        sm = ndimage.gaussian_filter(np.nan_to_num(vmi, nan=0.0), sigma=FRONT_PARAMS["radar_smooth_sigma_px"])
        vmi_smooth_frames[off] = sm
        vmi_masks[off] = (sm >= FRONT_PARAMS["vmi_band_thresh_dbz"]) & cov

    try:
        sri_t0, _ = dpc.fetch_radar_on_grid("SRI", t0_ms, grid)
    except Exception:
        sri_t0 = np.full(grid["shape"], np.nan, dtype=np.float32)

    # Optical Flow Radar 15m+30m blend per massima fluidità e stabilità
    u_r15, v_r15 = compute_optical_flow_kmh(vmi_frames[15], vmi_frames[0], 15.0, grid, 0.0, 55.0, sigma=2.0)
    u_r30, v_r30 = compute_optical_flow_kmh(vmi_frames[30], vmi_frames[0], 30.0, grid, 0.0, 55.0, sigma=2.0)
    u_r60, v_r60 = compute_optical_flow_kmh(vmi_frames[60], vmi_frames[30], 30.0, grid, 0.0, 55.0, sigma=2.0)
    u_radar = 0.45 * u_r15 + 0.35 * u_r30 + 0.20 * u_r60
    v_radar = 0.45 * v_r15 + 0.35 * v_r30 + 0.20 * v_r60

    radar_bands = extract_band_objects(
        field_t0=vmi_smooth_frames[0],
        masks_by_offset=vmi_masks,
        u_flow=u_radar,
        v_flow=v_radar,
        grid=grid,
        thresh=FRONT_PARAMS["vmi_band_thresh_dbz"],
        min_area_km2=FRONT_PARAMS["min_radar_band_area_km2"],
        t0_utc=t0_utc,
        source_kind="radar",
        max_objects=3,
    )

    px_area = grid["dx_km"] * grid["dy_km"]
    area_r_t0 = float(np.sum(vmi_masks[0]) * px_area)
    area_r_m60 = float(np.sum(vmi_masks[60]) * px_area)
    radar_area_trend_pct = round(((area_r_t0 - area_r_m60) / max(area_r_m60, 100.0)) * 100.0, 1) if area_r_m60 > 100 else None

    # Radar direttamente attorno a Vada (±0.12° ~ 12 km)
    near_vada = (np.abs(grid["lat2d"] - VADA_LAT) <= 0.12) & (np.abs(grid["lon2d"] - VADA_LON) <= 0.12)
    vada_vmi = round(float(np.nanmax(vmi_frames[0][near_vada])), 1) if np.any(np.isfinite(vmi_frames[0][near_vada])) else 0.0
    vada_sri = round(float(np.nanmax(sri_t0[near_vada])), 1) if np.any(np.isfinite(sri_t0[near_vada])) else 0.0

    # 2. Satellite EUMETView (msg_fes:ir108 e clm ogni 15m: t-60m, t-45m, t-30m, t-15m, t0)
    sat_offsets = [60, 45, 30, 15, 0]
    ir_frames: dict[int, np.ndarray] = {}
    ir_smooth_frames: dict[int, np.ndarray] = {}
    ir_masks: dict[int, np.ndarray] = {}
    clm_t0 = None

    for off in sat_offsets:
        dt_q = t0_utc - timedelta(minutes=off)
        ir = eum.fetch_ir108_on_grid(dt_q, grid)
        ir_frames[off] = ir
        sm = ndimage.gaussian_filter(ir, sigma=FRONT_PARAMS["ir_smooth_sigma_px"])
        ir_smooth_frames[off] = sm
        ir_masks[off] = sm >= FRONT_PARAMS["ir_cold_band_thresh"]
        if off == 0:
            clm_t0 = eum.fetch_clm_on_grid(dt_q, grid)
            ir_masks[0] = ir_masks[0] & clm_t0

    dir_30m = (ir_smooth_frames[0] - ir_smooth_frames[30]).astype(np.float32)

    u_s1, v_s1 = compute_optical_flow_kmh(ir_frames[30], ir_frames[0], 30.0, grid, 20.0, 235.0, sigma=2.0)
    u_s2, v_s2 = compute_optical_flow_kmh(ir_frames[60], ir_frames[30], 30.0, grid, 20.0, 235.0, sigma=2.0)
    u_sat = 0.65 * u_s1 + 0.35 * u_s2
    v_sat = 0.65 * v_s1 + 0.35 * v_s2

    sat_bands = extract_band_objects(
        field_t0=ir_smooth_frames[0],
        masks_by_offset=ir_masks,
        u_flow=u_sat,
        v_flow=v_sat,
        grid=grid,
        thresh=FRONT_PARAMS["ir_cold_band_thresh"],
        min_area_km2=FRONT_PARAMS["min_ir_band_area_km2"],
        t0_utc=t0_utc,
        source_kind="satellite_ir",
        max_objects=2,
    )

    for sb in sat_bands:
        cold_mask = ir_masks[0]
        sb["mean_dIR_30m"] = round(float(np.mean(dir_30m[cold_mask])), 1) if np.any(cold_mask) else 0.0
        sb["cooling_px_pct"] = round(float(np.mean(dir_30m[cold_mask] > 8.0) * 100.0), 1) if np.any(cold_mask) else 0.0

    # 3. Campo Termico DPC TEMP (1h, slot orario <= t0, ΔT_3h orography-free)
    t_temp_ms = (t0_ms // 3600000) * 3600000
    temp_t0 = None
    temp_prev = None
    temp_slot_ms = None
    for back_h in (0, 1, 2):
        cand_ms = t_temp_ms - back_h * 3600000
        try:
            temp_t0 = dpc.fetch_temp_on_grid(cand_ms, grid)
            temp_slot_ms = cand_ms
            break
        except Exception:
            continue
    if temp_slot_ms is not None:
        try:
            temp_prev = dpc.fetch_temp_on_grid(temp_slot_ms - 3 * 3600000, grid)
        except Exception:
            temp_prev = None

    thermal = (
        analyze_thermal_field(temp_t0, temp_prev, grid)
        if temp_t0 is not None
        else {"temp_smooth": None, "grad_c_per_100km": None, "tfp": None, "dt_2h": None, "summary": {"valid_pct": 0.0}}
    )

    # 4A. Rete METAR sopravvento (anello sinottico esterno, finestra 6h fino a t0)
    try:
        if metar_pool is not None:
            t_end_s = int(t0_utc.timestamp()) + 120
            t_start_s = t_end_s - 6 * 3600
            metar_raw = [r for r in metar_pool if t_start_s <= r["obs_epoch"] <= t_end_s]
        else:
            metar_raw = fetch_metar_window(t0_utc, hours_back=6)
        metar_diag = analyze_metar_network(metar_raw, t0_utc)
    except Exception as exc:
        metar_diag = {"stations": [], "summary": {"n_stations": 0, "error": str(exc)}}

    # 4B. Rete Mesoscala Interna (MeteoNetwork + CFR Toscana + LaMMA Vada/Sesto, passo 15m)
    try:
        sent_rows, sent_meta = load_mesoscale_sentinels_window(t0_utc, hours_back=3.0)
        meso_diag = analyze_mesoscale_sentinels(sent_rows, t0_utc, sent_meta)
    except Exception as exc:
        meso_diag = {"stations": [], "summary": {"n_stations": 0, "error": str(exc)}}

    # Estrai punto Vada (stazione 3950 o proxy costiero più vicino Cecina/Rosignano/Livorno)
    by_code = {s["code"]: s for s in meso_diag["stations"]}
    vada_st = by_code.get("3950") or by_code.get("tsc275") or by_code.get("TOS11000002") or {}
    vada_point = {
        "vmi_dbz": vada_vmi,
        "sri_mmh": vada_sri,
        "ws_kn": vada_st.get("ws_kn"),
        "gust_kn": vada_st.get("gust_kn"),
        "wd_deg": vada_st.get("wd_deg"),
        "press_hpa": vada_st.get("press_hpa") or (by_code.get("tsc265") or {}).get("press_hpa"),
        "rad_wm2": vada_st.get("rad_wm2"),
        "source_station": vada_st.get("name"),
    }

    # 5. Sintesi sinottico-mesoscala dello stato frontale reale
    has_radar_front = len(radar_bands) > 0 and radar_bands[0]["area_km2"] >= 1200.0
    cold_pct = float(ir_masks[0].mean() * 100.0)
    cloud_pct = float(clm_t0.mean() * 100.0)
    has_sat_shield = len(sat_bands) > 0 and (cold_pct >= 12.0 or cloud_pct >= 45.0)
    m_sum = metar_diag["summary"]
    s_sum = meso_diag["summary"]
    has_baric_drop = m_sum.get("n_dp_drop", 0) >= 3
    has_baric_rise = m_sum.get("n_dp_rise", 0) >= 3
    has_wind_shift = (m_sum.get("n_wind_shift", 0) + s_sum.get("n_wind_shift", 0)) >= 3
    dt_stats = thermal["summary"].get("dt_2h_stats") or {}
    has_thermal_plunge = (dt_stats.get("p10_c") or 0.0) <= -2.0

    if has_radar_front and has_sat_shield:
        regime = "FRONTE_ATTIVO_PRECIPITATIVO"
    elif has_radar_front:
        regime = "BANDA_PRECIPITATIVA_MESOSCALA"
    elif has_sat_shield and (has_baric_drop or has_wind_shift or has_thermal_plunge):
        regime = "FRONTE_ASCIUTTO_O_PREFRONTALE_NUVOLOSO"
    elif has_sat_shield:
        regime = "COPERTURA_NUVOLOSA_SENZA_PRECIPITAZIONI"
    elif has_baric_rise and cloud_pct < 40.0:
        regime = "POST_FRONTALE_IN_MIGLIORAMENTO"
    else:
        regime = "NESSUN_FRONTE_ATTIVO"

    return {
        "meta": {
            "t0_epoch_ms_utc": t0_ms,
            "t0_utc": t0_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "t0_solare": epoch_ms_to_solare_str(t0_ms),
            "temp_slot_solare": epoch_ms_to_solare_str(temp_slot_ms) if temp_slot_ms else None,
            "timezone": "Etc/GMT-1 (Ora Solare Italiana)",
            "cadence_min": FRONT_PARAMS["cadence_min"],
            "target": {"name": "Vada (LaMMA 3950)", "lat": VADA_LAT, "lon": VADA_LON},
            "regime": regime,
            "params": FRONT_PARAMS,
        },
        "vada_point": vada_point,
        "radar_summary": {
            "coverage_pct": round(float(cov_t0.mean() * 100.0), 1),
            "active_area_km2": round(area_r_t0, 0),
            "area_trend_60m_pct": radar_area_trend_pct,
            "max_vmi_dbz": round(float(np.nanmax(vmi_frames[0])), 1) if np.any(np.isfinite(vmi_frames[0])) else 0.0,
            "max_sri_mmh": round(float(np.nanmax(sri_t0)), 1) if np.any(np.isfinite(sri_t0)) else 0.0,
            "n_bands": len(radar_bands),
        },
        "radar_bands": radar_bands,
        "satellite_summary": {
            "cloud_cover_pct": round(float(clm_t0.mean() * 100.0), 1),
            "cold_tops_pct": round(float(ir_masks[0].mean() * 100.0), 1),
            "n_bands": len(sat_bands),
        },
        "satellite_bands": sat_bands,
        "thermal_summary": thermal["summary"],
        "metar_summary": metar_diag["summary"],
        "metar_stations": metar_diag["stations"],
        "mesoscale_summary": meso_diag["summary"],
        "mesoscale_sentinels": meso_diag["stations"],
        "_fields": {
            "grid": grid,
            "vmi_frames": vmi_frames,
            "vmi_smooth_t0": vmi_smooth_frames[0],
            "sri_t0": sri_t0,
            "cov_t0": cov_t0,
            "u_radar": u_radar,
            "v_radar": v_radar,
            "ir_frames": ir_frames,
            "clm_t0": clm_t0,
            "dir_30m": dir_30m,
            "u_sat": u_sat,
            "v_sat": v_sat,
            "temp_smooth": thermal["temp_smooth"],
            "temp_grad": thermal["grad_c_per_100km"],
            "temp_tfp": thermal["tfp"],
            "temp_dt2h": thermal["dt_2h"],
        },
    }

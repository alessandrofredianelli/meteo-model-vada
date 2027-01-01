"""
Rendering stilizzato e ad alta fluidità dei layer 2D (Radar VMI con isolinee,
Satellite IR10.8/CLM, DPC TEMP ΔT 3h, griglia vettoriale compatta 24x34 per
streamline particellari a 60 FPS) + payload JSON compatto per l'UI.
"""
from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from .config import FRONT_PARAMS


def _rgba_to_b64_png(rgba: np.ndarray) -> str:
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _rgb_img_to_b64_jpg(img: Image.Image, quality: int = 84) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_radar_vmi_rgba(vmi: np.ndarray) -> np.ndarray:
    """
    Rendering stilizzato Radar VMI:
    - Leggero smoothing anti-speckle (σ=0.9 px) per forme morbide e leggibili
    - Palette moderna traslucida (ciano -> blu elettrico -> smeraldo -> ambra -> corallo -> magenta)
    - Sottili isolinee di contorno a 16 dBZ e 30 dBZ per effetto vettoriale pulito
    """
    h, w = vmi.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    v_raw = np.nan_to_num(vmi, nan=0.0)
    v = ndimage.gaussian_filter(v_raw, sigma=0.9)

    stops = [
        (7.0,    56, 189, 248,  32),
        (13.0,   14, 165, 233, 105),
        (20.0,   16, 185, 129, 155),
        (28.0,  250, 204,  21, 195),
        (36.0,  249, 115,  22, 220),
        (44.0,  239,  68,  68, 238),
        (54.0,  217,  70, 239, 248),
    ]
    mask = v >= stops[0][0]
    if not np.any(mask):
        return rgba

    xs = np.array([s[0] for s in stops], dtype=np.float32)
    for ch, idx in enumerate([1, 2, 3, 4]):
        ys = np.array([s[idx] for s in stops], dtype=np.float32)
        rgba[mask, ch] = np.clip(np.interp(v[mask], xs, ys), 0, 255).astype(np.uint8)

    # Sottili isolinee stilizzate (16 dBZ bordo banda, 30 dBZ nucleo)
    for thr, col in [(16.0, (186, 230, 253, 165)), (30.0, (254, 240, 138, 215))]:
        m = v >= thr
        edge = m ^ ndimage.binary_erosion(m)
        if np.any(edge):
            rgba[edge, 0] = col[0]
            rgba[edge, 1] = col[1]
            rgba[edge, 2] = col[2]
            rgba[edge, 3] = np.maximum(rgba[edge, 3], col[3])

    return rgba


def render_satellite_ir_rgba(ir108: np.ndarray, clm: np.ndarray) -> np.ndarray:
    """Velo nuvoloso satellitare stilizzato (IR 10.8 + Cloud Mask, traslucido e morbido)."""
    h, w = ir108.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    v = ndimage.gaussian_filter(np.nan_to_num(ir108, nan=0.0), sigma=1.1)
    cloud_soft = ndimage.gaussian_filter(clm.astype(np.float32), sigma=1.0)
    mask = (cloud_soft > 0.25) | (v >= 125.0)
    if not np.any(mask):
        return rgba

    stops = [
        (55.0,  148, 163, 184,  28),
        (115.0, 203, 213, 225,  72),
        (145.0, 186, 230, 253, 118),
        (175.0, 125, 211, 252, 155),
        (205.0, 167, 139, 250, 185),
        (235.0, 244, 114, 182, 205),
    ]
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    for ch, idx in enumerate([1, 2, 3, 4]):
        ys = np.array([s[idx] for s in stops], dtype=np.float32)
        rgba[mask, ch] = np.clip(np.interp(v[mask], xs, ys), 0, 255).astype(np.uint8)
    return rgba


def render_thermal_dt_rgba(dt_field: np.ndarray | None) -> np.ndarray:
    """Variazione termica reale al suolo ΔT_3h (blu aria fredda vs ambra settore caldo)."""
    if dt_field is None:
        return np.zeros((1, 1, 4), dtype=np.uint8)
    h, w = dt_field.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = np.isfinite(dt_field)
    if not np.any(valid):
        return rgba

    cool = valid & (dt_field <= -0.45)
    if np.any(cool):
        mag = np.clip(-dt_field[cool], 0.45, 4.5)
        xs = np.array([0.45, 1.2, 2.5, 4.5], dtype=np.float32)
        rgba[cool, 0] = np.interp(mag, xs, [ 56,  14,  37,  79]).astype(np.uint8)
        rgba[cool, 1] = np.interp(mag, xs, [189, 165,  99,  70]).astype(np.uint8)
        rgba[cool, 2] = np.interp(mag, xs, [248, 233, 235, 229]).astype(np.uint8)
        rgba[cool, 3] = np.interp(mag, xs, [ 45, 110, 165, 205]).astype(np.uint8)

    warm = valid & (dt_field >= 0.45)
    if np.any(warm):
        mag = np.clip(dt_field[warm], 0.45, 4.5)
        xs = np.array([0.45, 1.2, 2.5, 4.5], dtype=np.float32)
        rgba[warm, 0] = np.interp(mag, xs, [251, 249, 239, 190]).astype(np.uint8)
        rgba[warm, 1] = np.interp(mag, xs, [191, 115,  68,  18]).astype(np.uint8)
        rgba[warm, 2] = np.interp(mag, xs, [ 36,  22,  68,  60]).astype(np.uint8)
        rgba[warm, 3] = np.interp(mag, xs, [ 42, 105, 155, 195]).astype(np.uint8)
    return rgba


def encode_blended_flow_grid(
    u_radar: np.ndarray,
    v_radar: np.ndarray,
    vmi_smooth: np.ndarray,
    u_sat: np.ndarray,
    v_sat: np.ndarray,
    ir_t0: np.ndarray,
    clm_t0: np.ndarray,
) -> dict[str, Any]:
    """
    Fonde il campo Optical Flow Radar (nelle bande piovose) con il Cloud Motion Vector
    satellitare (nello scudo nuvoloso) su una griglia compatta 24x34 per alimentare
    le streamline particellari animate a 60 FPS nel client Canvas.
    """
    rows = FRONT_PARAMS["flow_grid_rows"]
    cols = FRONT_PARAMS["flow_grid_cols"]

    vmi_clean = np.nan_to_num(vmi_smooth, nan=0.0)
    # Peso continuo radar 0..1 tra 6 e 16 dBZ
    w_rad = np.clip((vmi_clean - 6.0) / 10.0, 0.0, 1.0)
    sat_active = clm_t0.astype(np.float32) * np.clip((ir_t0 - 80.0) / 80.0, 0.25, 1.0)

    u_blend = w_rad * u_radar + (1.0 - w_rad) * (sat_active * u_sat)
    v_blend = w_rad * v_radar + (1.0 - w_rad) * (sat_active * v_sat)
    # Intensità visiva (0..10): più alta dove c'è pioggia/fronte attivo
    energy = np.clip(np.maximum(w_rad * 1.0, sat_active * 0.55), 0.0, 1.0)

    # Smoothing spaziale per linee di flusso eleganti e coerenti
    u_sm = ndimage.gaussian_filter(u_blend.astype(np.float32), sigma=3.5)
    v_sm = ndimage.gaussian_filter(v_blend.astype(np.float32), sigma=3.5)
    e_sm = ndimage.gaussian_filter(energy.astype(np.float32), sigma=2.5)

    h, w = u_sm.shape
    ry = np.linspace(0, h - 1, rows).astype(np.int32)
    cx = np.linspace(0, w - 1, cols).astype(np.int32)

    u_q = np.clip(np.rint(u_sm[np.ix_(ry, cx)]), -120, 120).astype(int).flatten().tolist()
    v_q = np.clip(np.rint(v_sm[np.ix_(ry, cx)]), -120, 120).astype(int).flatten().tolist()
    e_q = np.clip(np.rint(e_sm[np.ix_(ry, cx)] * 10.0), 0, 10).astype(int).flatten().tolist()

    return {"rows": rows, "cols": cols, "u": u_q, "v": v_q, "e": e_q}


def build_frame_payload(res: dict[str, Any]) -> dict[str, Any]:
    """Converte il risultato di `run_front_dynamics_analysis` in un frame JSON compatto e fluido."""
    f = res["_fields"]
    radar_png = _rgba_to_b64_png(render_radar_vmi_rgba(f["vmi_frames"][0]))
    sat_png = _rgba_to_b64_png(render_satellite_ir_rgba(f["ir_frames"][0], f["clm_t0"]))
    therm_png = _rgba_to_b64_png(render_thermal_dt_rgba(f["temp_dt2h"]))

    flow_grid = encode_blended_flow_grid(
        f["u_radar"], f["v_radar"], f["vmi_smooth_t0"],
        f["u_sat"], f["v_sat"], f["ir_frames"][0], f["clm_t0"],
    )

    return {
        "meta": res["meta"],
        "vada_point": res["vada_point"],
        "radar_summary": res["radar_summary"],
        "radar_bands": res["radar_bands"],
        "satellite_summary": res["satellite_summary"],
        "satellite_bands": res["satellite_bands"],
        "thermal_summary": res["thermal_summary"],
        "metar_summary": res["metar_summary"],
        "metar_stations": res["metar_stations"],
        "mesoscale_summary": res["mesoscale_summary"],
        "mesoscale_sentinels": res["mesoscale_sentinels"],
        "layers": {
            "radar_vmi": radar_png,
            "sat_ir": sat_png,
            "temp_grad": therm_png,
        },
        "flow_grid": flow_grid,
    }

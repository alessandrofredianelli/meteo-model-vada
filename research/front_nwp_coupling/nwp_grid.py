"""
Fetcher e remapper 2D NWP sulla griglia comune 191x267 del Front Dynamics Tracker.

Architettura Cloud-Run friendly (RAM < 50 MB):
1. Scarica da Open-Meteo (batch da 50 punti, 6 richieste totali) una griglia
   regolare 15x20 (300 nodi) su 40.50°-46.20°N x 6.50°-14.50°E in Ora Solare
   Italiana (Etc/GMT-1) per i 4 modelli NWP (AROME 2.5 km, ICON-2I, ICON-EU,
   ECMWF IFS 0.25°).
2. Salva una cache compressa `.npz` per (start_date, end_date) in `cache_dir`
   + cache in-memory per evitare chiamate ripetute durante replay/nowcast 15m.
3. Rimappa i campi 2D (`precipitation`, `cloud_cover`, `pressure_msl`,
   `u10_kn`, `v10_kn`) sulla griglia esatta 191x267 tramite interpolazione
   bilineare vettorizzata NaN-aware, con supporto a interpolazione temporale
   lineare a passo 15 minuti nella finestra [t0 - 3h, t0 + 3h].
"""
from __future__ import annotations

import hashlib
import math
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import requests
from scipy.interpolate import RegularGridInterpolator

from .config import (
    COUPLING_PARAMS,
    DOMAIN_LAT_MAX,
    DOMAIN_LAT_MIN,
    DOMAIN_LON_MAX,
    DOMAIN_LON_MIN,
    KMH_TO_KN,
    NWP_HOURLY_VARS,
    NWP_MODELS,
    OPEN_METEO_FORECAST_URL,
    OPEN_METEO_HIST_URL,
    TZ_SOLARE,
)

# Cache in memoria per riuso immediato nei replay multi-frame
_COARSE_MEM_CACHE: dict[str, dict[str, Any]] = {}


def build_nwp_coarse_axes() -> tuple[np.ndarray, np.ndarray]:
    """
    Restituisce gli assi (lats_desc, lons_asc) della griglia NWP 15x20.
    lats_desc è decrescente da Nord a Sud come build_common_grid().
    """
    nlat = int(COUPLING_PARAMS["nwp_coarse_nlat"])
    nlon = int(COUPLING_PARAMS["nwp_coarse_nlon"])
    lats_desc = np.linspace(DOMAIN_LAT_MAX, DOMAIN_LAT_MIN, nlat, dtype=np.float64)
    lons_asc = np.linspace(DOMAIN_LON_MIN, DOMAIN_LON_MAX, nlon, dtype=np.float64)
    return lats_desc, lons_asc


def _select_open_meteo_url(start_date_str: str) -> str:
    """Usa /v1/forecast per date recenti (<= 5 gg), altrimenti historical-forecast."""
    d_req = datetime.strptime(start_date_str, "%Y-%m-%d").replace(tzinfo=TZ_SOLARE)
    now_sol = datetime.now(TZ_SOLARE)
    if (now_sol - d_req).days > 5:
        return OPEN_METEO_HIST_URL
    return OPEN_METEO_FORECAST_URL


def _fetch_batch_open_meteo(
    url: str,
    lats: list[float],
    lons: list[float],
    models_om: list[str],
    start_date: str,
    end_date: str,
    max_attempts: int = 4,
) -> list[dict[str, Any]]:
    params = {
        "latitude": ",".join(f"{x:.4f}" for x in lats),
        "longitude": ",".join(f"{x:.4f}" for x in lons),
        "hourly": ",".join(NWP_HOURLY_VARS),
        "models": ",".join(models_om),
        "timezone": "Etc/GMT-1",
        "start_date": start_date,
        "end_date": end_date,
    }
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            r = requests.get(
                url,
                params=params,
                headers={"User-Agent": "meteo-model-vada/front-nwp-coupling-t04"},
                timeout=45,
            )
            if r.status_code == 429 or r.status_code >= 500:
                last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:180]}")
                wait_s = 12.0 * (attempt + 1) if r.status_code == 429 else 4.0 * (attempt + 1)
                time.sleep(wait_s)
                continue
            r.raise_for_status()
            payload = r.json()
            return payload if isinstance(payload, list) else [payload]
        except Exception as exc:
            last_err = exc
            time.sleep(4.0 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo batch fetch fallito dopo {max_attempts} tentativi: {last_err}")


def _wind_speed_dir_to_uv(ws_kn: np.ndarray, wd_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Converte velocità (kn) e direzione meteorologica (provenienza, deg) in (u, v) kn."""
    rad = np.deg2rad(wd_deg)
    u = -ws_kn * np.sin(rad)
    v = -ws_kn * np.cos(rad)
    return u.astype(np.float32), v.astype(np.float32)


def fetch_nwp_2d_window(
    t0_utc: datetime,
    half_window_hours: int | None = None,
    models: list[str] | None = None,
    cache_dir: str = "/tmp/ft_nwp_cache",
) -> dict[str, Any]:
    """
    Scarica (o carica da cache) i campi orari 2D sulla griglia coarse 15x20
    per tutte le date solari (Etc/GMT-1) che coprono [t0 - half_window, t0 + half_window].
    """
    hw = int(half_window_hours if half_window_hours is not None else COUPLING_PARAMS["window_half_hours"])
    model_keys = list(models) if models else list(NWP_MODELS.keys())

    t0_sol = t0_utc.astimezone(TZ_SOLARE)
    t_start_sol = t0_sol - timedelta(hours=hw + 1)
    t_end_sol = t0_sol + timedelta(hours=hw + 1)
    start_date = t_start_sol.strftime("%Y-%m-%d")
    end_date = t_end_sol.strftime("%Y-%m-%d")

    lats_desc, lons_asc = build_nwp_coarse_axes()
    nlat, nlon = len(lats_desc), len(lons_asc)

    cache_key = f"{start_date}_{end_date}_{nlat}x{nlon}_{'_'.join(sorted(model_keys))}"
    if cache_key in _COARSE_MEM_CACHE:
        return _COARSE_MEM_CACHE[cache_key]

    os.makedirs(cache_dir, exist_ok=True)
    hkey = hashlib.md5(cache_key.encode("utf-8")).hexdigest()[:10]
    npz_path = os.path.join(cache_dir, f"nwp_2d_{start_date}_{end_date}_{hkey}.npz")

    if os.path.exists(npz_path):
        z = np.load(npz_path, allow_pickle=False)
        epochs_utc = z["epochs_utc"].astype(np.int64)
        out_models: dict[str, dict[str, np.ndarray]] = {}
        for mk in model_keys:
            out_models[mk] = {
                "precip_mmh": z[f"{mk}__precip_mmh"].astype(np.float32),
                "cloud_pct": z[f"{mk}__cloud_pct"].astype(np.float32),
                "mslp_hpa": z[f"{mk}__mslp_hpa"].astype(np.float32),
                "u10_kn": z[f"{mk}__u10_kn"].astype(np.float32),
                "v10_kn": z[f"{mk}__v10_kn"].astype(np.float32),
            }
        bundle = {
            "lats_desc": lats_desc,
            "lons_asc": lons_asc,
            "epochs_utc": epochs_utc,
            "start_date_solare": start_date,
            "end_date_solare": end_date,
            "models": out_models,
            "from_cache": True,
        }
        _COARSE_MEM_CACHE[cache_key] = bundle
        return bundle

    # Lista piatta dei 300 nodi (row-major: lat_idx * nlon + lon_idx)
    pts_lat: list[float] = []
    pts_lon: list[float] = []
    for lat in lats_desc:
        for lon in lons_asc:
            pts_lat.append(float(lat))
            pts_lon.append(float(lon))

    models_om = [NWP_MODELS[mk]["open_meteo_id"] for mk in model_keys]
    url = _select_open_meteo_url(start_date)
    batch_sz = int(COUPLING_PARAMS["open_meteo_batch_size"])

    all_nodes: list[dict[str, Any]] = []
    for i in range(0, len(pts_lat), batch_sz):
        batch = _fetch_batch_open_meteo(
            url=url,
            lats=pts_lat[i : i + batch_sz],
            lons=pts_lon[i : i + batch_sz],
            models_om=models_om,
            start_date=start_date,
            end_date=end_date,
        )
        all_nodes.extend(batch)
        if i + batch_sz < len(pts_lat):
            time.sleep(0.15)

    # Estrai asse temporale (stringhe locali Etc/GMT-1 -> epoch UTC secondi)
    times_str = all_nodes[0]["hourly"]["time"]
    epochs_utc = np.array(
        [
            int(datetime.strptime(ts[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=TZ_SOLARE).astimezone(timezone.utc).timestamp())
            for ts in times_str
        ],
        dtype=np.int64,
    )
    nt = len(epochs_utc)

    # Costruisci cubi (nt, nlat, nlon) in float32 per ciascun modello
    out_models = {}
    npz_save: dict[str, np.ndarray] = {"epochs_utc": epochs_utc}
    single_model = len(model_keys) == 1

    for mk in model_keys:
        om_id = NWP_MODELS[mk]["open_meteo_id"]
        suf = "" if single_model else f"_{om_id}"

        precip = np.full((nt, nlat, nlon), np.nan, dtype=np.float32)
        cloud = np.full((nt, nlat, nlon), np.nan, dtype=np.float32)
        mslp = np.full((nt, nlat, nlon), np.nan, dtype=np.float32)
        ws_arr = np.full((nt, nlat, nlon), np.nan, dtype=np.float32)
        wd_arr = np.full((nt, nlat, nlon), np.nan, dtype=np.float32)

        for idx, node in enumerate(all_nodes):
            r_i = idx // nlon
            c_i = idx % nlon
            h = node.get("hourly", {})
            for var_base, target_arr in (
                ("precipitation", precip),
                ("cloud_cover", cloud),
                ("pressure_msl", mslp),
                ("wind_speed_10m", ws_arr),
                ("wind_direction_10m", wd_arr),
            ):
                raw = h.get(f"{var_base}{suf}")
                if raw is None:
                    continue
                vals = np.array([np.nan if v is None else float(v) for v in raw], dtype=np.float32)
                if len(vals) == nt:
                    target_arr[:, r_i, c_i] = vals

        ws_kn = ws_arr * float(KMH_TO_KN)
        u10_kn, v10_kn = _wind_speed_dir_to_uv(ws_kn, wd_arr)

        out_models[mk] = {
            "precip_mmh": precip,
            "cloud_pct": cloud,
            "mslp_hpa": mslp,
            "u10_kn": u10_kn,
            "v10_kn": v10_kn,
        }
        npz_save[f"{mk}__precip_mmh"] = precip
        npz_save[f"{mk}__cloud_pct"] = cloud
        npz_save[f"{mk}__mslp_hpa"] = mslp
        npz_save[f"{mk}__u10_kn"] = u10_kn
        npz_save[f"{mk}__v10_kn"] = v10_kn

    np.savez_compressed(npz_path, **npz_save)

    bundle = {
        "lats_desc": lats_desc,
        "lons_asc": lons_asc,
        "epochs_utc": epochs_utc,
        "start_date_solare": start_date,
        "end_date_solare": end_date,
        "models": out_models,
        "from_cache": False,
    }
    _COARSE_MEM_CACHE[cache_key] = bundle
    return bundle


def _bilinear_remap_cube(
    cube_coarse: np.ndarray,
    lats_desc: np.ndarray,
    lons_asc: np.ndarray,
    target_lat2d: np.ndarray,
    target_lon2d: np.ndarray,
) -> np.ndarray:
    """
    Rimappa un cubo (T, nlat_c, nlon_c) sulla griglia target (H, W) tramite
    interpolazione bilineare su assi regolari, preservando NaN fuori copertura
    senza corrompere i pixel validi interni.
    """
    # RegularGridInterpolator richiede assi strettamente crescenti
    lats_asc = lats_desc[::-1]
    cube_asc = cube_coarse[:, ::-1, :]

    nt = cube_asc.shape[0]
    h, w = target_lat2d.shape
    pts = np.stack([target_lat2d.ravel(), target_lon2d.ravel()], axis=-1)

    out = np.full((nt, h, w), np.nan, dtype=np.float32)
    for t_i in range(nt):
        sl = cube_asc[t_i]
        if not np.any(np.isfinite(sl)):
            continue
        interp = RegularGridInterpolator(
            (lats_asc, lons_asc),
            sl.astype(np.float64),
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        out[t_i] = interp(pts).reshape(h, w).astype(np.float32)
    return out


def remap_nwp_to_common_grid(
    nwp_coarse: dict[str, Any],
    common_grid: dict[str, Any],
    t0_utc: datetime,
    half_window_hours: int | None = None,
) -> dict[str, Any]:
    """
    Seleziona gli slot orari che coprono [t0 - half_window, t0 + half_window]
    e rimappa tutti i campi 2D sulla griglia 191x267 del Front Dynamics Tracker.
    """
    hw = int(half_window_hours if half_window_hours is not None else COUPLING_PARAMS["window_half_hours"])
    t0_ep = int(t0_utc.timestamp())
    # Margine +1h agli estremi per garantire interpolazione sub-oraria esatta su [-3h, +3h]
    ep_lo = t0_ep - (hw + 1) * 3600
    ep_hi = t0_ep + (hw + 1) * 3600

    epochs_all = nwp_coarse["epochs_utc"]
    keep = np.where((epochs_all >= ep_lo) & (epochs_all <= ep_hi))[0]
    if len(keep) < 2:
        raise ValueError("Finestra temporale NWP insufficiente rispetto a t0_utc")

    epochs_win = epochs_all[keep]
    lats_desc = nwp_coarse["lats_desc"]
    lons_asc = nwp_coarse["lons_asc"]
    lat2d = common_grid["lat2d"]
    lon2d = common_grid["lon2d"]

    remapped_models: dict[str, dict[str, Any]] = {}
    for mk, fields in nwp_coarse["models"].items():
        precip = _bilinear_remap_cube(fields["precip_mmh"][keep], lats_desc, lons_asc, lat2d, lon2d)
        precip = np.where(np.isfinite(precip), np.clip(precip, 0.0, None), np.nan).astype(np.float32)

        cloud = _bilinear_remap_cube(fields["cloud_pct"][keep], lats_desc, lons_asc, lat2d, lon2d)
        cloud = np.where(np.isfinite(cloud), np.clip(cloud, 0.0, 100.0), np.nan).astype(np.float32)

        mslp = _bilinear_remap_cube(fields["mslp_hpa"][keep], lats_desc, lons_asc, lat2d, lon2d)
        u10 = _bilinear_remap_cube(fields["u10_kn"][keep], lats_desc, lons_asc, lat2d, lon2d)
        v10 = _bilinear_remap_cube(fields["v10_kn"][keep], lats_desc, lons_asc, lat2d, lon2d)

        # Maschera di copertura spaziale valida del modello sul dominio 191x267
        valid_mask = np.isfinite(precip[0]) & np.isfinite(mslp[0])
        coverage_pct = round(float(valid_mask.mean() * 100.0), 1)

        remapped_models[mk] = {
            "precip_mmh": precip,
            "cloud_pct": cloud,
            "mslp_hpa": mslp,
            "u10_kn": u10,
            "v10_kn": v10,
            "valid_mask": valid_mask,
            "coverage_pct": coverage_pct,
        }

    return {
        "epochs_utc": epochs_win,
        "grid_shape": common_grid["shape"],
        "models": remapped_models,
    }


def interpolate_model_fields_at_epoch(
    model_cube: dict[str, Any],
    epochs_utc: np.ndarray,
    target_epoch_s: float,
) -> dict[str, np.ndarray]:
    """
    Interpola linearmente nel tempo i campi 2D 191x267 di un modello all'istante
    `target_epoch_s` (epoch UTC in secondi), per passi sub-orari (es. 15 min).
    """
    if target_epoch_s <= epochs_utc[0]:
        idx0, idx1, alpha = 0, 0, 0.0
    elif target_epoch_s >= epochs_utc[-1]:
        idx0, idx1, alpha = len(epochs_utc) - 1, len(epochs_utc) - 1, 0.0
    else:
        idx1 = int(np.searchsorted(epochs_utc, target_epoch_s, side="right"))
        idx0 = max(0, idx1 - 1)
        idx1 = min(len(epochs_utc) - 1, idx1)
        dt = float(epochs_utc[idx1] - epochs_utc[idx0])
        alpha = (target_epoch_s - float(epochs_utc[idx0])) / dt if dt > 0 else 0.0

    out: dict[str, np.ndarray] = {}
    for k in ("precip_mmh", "cloud_pct", "mslp_hpa", "u10_kn", "v10_kn"):
        arr = model_cube[k]
        if idx0 == idx1 or alpha <= 1e-6:
            out[k] = arr[idx0]
        elif alpha >= 1.0 - 1e-6:
            out[k] = arr[idx1]
        else:
            out[k] = ((1.0 - alpha) * arr[idx0] + alpha * arr[idx1]).astype(np.float32)

    out["ws10_kn"] = np.hypot(out["u10_kn"], out["v10_kn"]).astype(np.float32)
    out["wd10_deg"] = ((np.degrees(np.arctan2(-out["u10_kn"], -out["v10_kn"])) + 360.0) % 360.0).astype(np.float32)
    return out

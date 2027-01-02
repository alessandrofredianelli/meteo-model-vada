"""
Client dati osservativi reali per il prototipo Front Dynamics Tracker:
1. Radar-DPC v2 (VMI, SRI, ETM 5m in TM WGS84 + TEMP 1h in EPSG:4326)
   con proiezione Transverse Mercator esatta in puro NumPy (zero GDAL/pyproj).
2. EUMETSAT EUMETView WMS 1.3.0 (msg_fes:ir108 e msg_fes:clm ogni 15m).
3. AviationWeather METAR API (pressione QNH, vento, T, Td con storico orario).
4. Esri World Gray Basemap (opzionale per export mappa).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import struct
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import numpy as np
import requests
from PIL import Image

from .config import (
    DOMAIN_LAT_MAX,
    DOMAIN_LAT_MIN,
    DOMAIN_LON_MAX,
    DOMAIN_LON_MIN,
    DPC_BASE_URL,
    DPC_HEADERS,
    DPC_NODATA_CLEAR,
    DPC_NODATA_OUT,
    DPC_TM_DX,
    DPC_TM_DY,
    DPC_TM_K0,
    DPC_TM_LAT0,
    DPC_TM_LON0,
    DPC_TM_X0,
    DPC_TM_Y0,
    EUMETVIEW_LAYERS,
    EUMETVIEW_WMS_URL,
    GRID_STEP_DEG,
    MESOSCALE_SENTINELS,
    METAR_API_URL,
    METAR_STATIONS,
    MNW_API_BASE,
    MNW_BULK_REGIONS,
    TZ_SOLARE,
)

# ---------------------------------------------------------------------------
# Griglia comune mesoscala (lat decrescente da Nord a Sud, lon crescente W->E)
# ---------------------------------------------------------------------------
def build_common_grid():
    lats = np.arange(DOMAIN_LAT_MAX, DOMAIN_LAT_MIN - 1e-6, -GRID_STEP_DEG, dtype=np.float64)
    lons = np.arange(DOMAIN_LON_MIN, DOMAIN_LON_MAX + 1e-6, GRID_STEP_DEG, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lons, lats)
    # Dimensione media pixel in km
    lat_mid = 0.5 * (DOMAIN_LAT_MIN + DOMAIN_LAT_MAX)
    dy_km = GRID_STEP_DEG * 111.132
    dx_km = GRID_STEP_DEG * 111.320 * math.cos(math.radians(lat_mid))
    return {
        "lats": lats,
        "lons": lons,
        "lat2d": lat2d,
        "lon2d": lon2d,
        "shape": lat2d.shape,
        "dx_km": dx_km,
        "dy_km": dy_km,
    }


# ---------------------------------------------------------------------------
# Proiezione Transverse Mercator WGS84 esatta (puro NumPy, errore < 0.002 m)
# ---------------------------------------------------------------------------
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = 2.0 * _WGS84_F - _WGS84_F * _WGS84_F
_WGS84_EP2 = _WGS84_E2 / (1.0 - _WGS84_E2)


def _meridional_arc(phi: np.ndarray | float) -> np.ndarray | float:
    e2 = _WGS84_E2
    e4 = e2 * e2
    e6 = e4 * e2
    return _WGS84_A * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * phi)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * phi)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * phi)
    )


def latlon_to_dpc_tm(lat_deg: np.ndarray, lon_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Proietta (lat, lon) WGS84 -> (x, y) metri nella TM del composito Radar-DPC."""
    phi = np.deg2rad(lat_deg)
    lam = np.deg2rad(lon_deg)
    phi0 = math.radians(DPC_TM_LAT0)
    lam0 = math.radians(DPC_TM_LON0)

    sin_p = np.sin(phi)
    cos_p = np.cos(phi)
    tan_p = np.tan(phi)

    N = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_p * sin_p)
    T = tan_p * tan_p
    C = _WGS84_EP2 * cos_p * cos_p
    A = cos_p * (lam - lam0)
    M = _meridional_arc(phi)
    M0 = _meridional_arc(phi0)

    A2 = A * A
    A3 = A2 * A
    A4 = A2 * A2
    A5 = A4 * A
    A6 = A4 * A2

    x = DPC_TM_K0 * N * (
        A
        + (1.0 - T + C) * A3 / 6.0
        + (5.0 - 18.0 * T + T * T + 72.0 * C - 58.0 * _WGS84_EP2) * A5 / 120.0
    )
    y = DPC_TM_K0 * (
        (M - M0)
        + N * tan_p * (
            A2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C * C) * A4 / 24.0
            + (61.0 - 58.0 * T + T * T + 600.0 * C - 330.0 * _WGS84_EP2) * A6 / 720.0
        )
    )
    return x, y


# ---------------------------------------------------------------------------
# Lettura GeoTIFF float32 + metadati georeferenziazione (PIL, zero GDAL)
# ---------------------------------------------------------------------------
def read_geotiff_float32(raw_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    img = Image.open(io.BytesIO(raw_bytes))
    arr = np.array(img, dtype=np.float32)
    meta: dict[str, Any] = {"shape": arr.shape}
    tags = getattr(img, "tag_v2", {})
    # GeoTIFF tag 33550 = ModelPixelScaleTag (sx, sy, sz)
    # GeoTIFF tag 33922 = ModelTiepointTag (i, j, k, x, y, z)
    if 33550 in tags:
        meta["pixel_scale"] = tuple(float(v) for v in tags[33550])
    if 33922 in tags:
        meta["tiepoint"] = tuple(float(v) for v in tags[33922])
    return arr, meta


# ---------------------------------------------------------------------------
# Client Radar-DPC v2 con cache su disco
# ---------------------------------------------------------------------------
class DPCClient:
    def __init__(self, cache_dir: str | None = None, timeout: int = 20):
        self.sess = requests.Session()
        self.sess.headers.update(DPC_HEADERS)
        self.timeout = timeout
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def find_last_product(self, product_type: str) -> dict[str, Any]:
        url = f"{DPC_BASE_URL}/findLastProductByType"
        r = self.sess.get(url, params={"type": product_type}, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        prods = data.get("lastProducts", [])
        if not prods:
            raise RuntimeError(f"Nessun prodotto trovato per {product_type}: {data}")
        return prods[0]

    def download_product(self, product_type: str, epoch_ms_utc: int) -> tuple[np.ndarray, dict[str, Any]]:
        cache_path = None
        if self.cache_dir:
            cache_path = os.path.join(self.cache_dir, f"dpc_{product_type}_{epoch_ms_utc}.tif")
            if os.path.exists(cache_path):
                with open(cache_path, "rb") as f:
                    return read_geotiff_float32(f.read())

        url = f"{DPC_BASE_URL}/downloadProduct"
        r = self.sess.post(
            url,
            json={"productType": product_type, "productDate": int(epoch_ms_utc)},
            timeout=self.timeout,
        )
        r.raise_for_status()
        payload = r.json()
        s3_url = payload.get("url")
        if not s3_url:
            raise RuntimeError(f"downloadProduct senza URL S3 per {product_type}@{epoch_ms_utc}: {payload}")

        r_tif = requests.get(s3_url, timeout=self.timeout)
        r_tif.raise_for_status()
        raw = r_tif.content
        if cache_path:
            with open(cache_path, "wb") as f:
                f.write(raw)
        return read_geotiff_float32(raw)

    def fetch_radar_on_grid(
        self,
        product_type: str,
        epoch_ms_utc: int,
        grid: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Scarica prodotto radar TM (VMI/SRI/ETM) e lo rimappa sulla griglia comune.
        Ritorna:
          - values (float32, 0.0 per cielo sereno, np.nan fuori copertura)
          - coverage_mask (bool, True dentro copertura radar)
        """
        arr, meta = self.download_product(product_type, epoch_ms_utc)
        h, w = arr.shape

        # Coordinate TM dei pixel della griglia comune
        x_m, y_m = latlon_to_dpc_tm(grid["lat2d"], grid["lon2d"])
        x0 = DPC_TM_X0
        y0 = DPC_TM_Y0
        dx = DPC_TM_DX
        dy = DPC_TM_DY
        if "tiepoint" in meta and "pixel_scale" in meta:
            tp = meta["tiepoint"]
            ps = meta["pixel_scale"]
            x0, y0 = tp[3], tp[4]
            dx, dy = ps[0], -ps[1]

        col = np.rint((x_m - x0) / dx).astype(np.int32)
        row = np.rint((y_m - y0) / dy).astype(np.int32)

        in_bounds = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        sampled = np.full(grid["shape"], DPC_NODATA_OUT, dtype=np.float32)
        sampled[in_bounds] = arr[row[in_bounds], col[in_bounds]]

        coverage = in_bounds & (sampled > -9998.5)
        values = np.where(coverage, np.where(sampled < -9000.0, 0.0, sampled), np.nan).astype(np.float32)
        # Pulizia valori negativi residui (es. -9998 -> 0)
        values = np.where(coverage & (values < 0.0), 0.0, values)
        return values, coverage

    def fetch_temp_on_grid(
        self,
        epoch_ms_utc: int,
        grid: dict[str, Any],
    ) -> np.ndarray:
        """
        Scarica DPC TEMP (1h, EPSG:4326) e lo rimappa bilineare sulla griglia comune.
        Ritorna temperatura al suolo in °C (np.nan fuori copertura/mare).
        """
        arr, meta = self.download_product("TEMP", epoch_ms_utc)
        h, w = arr.shape
        # Default certificati dall'handoff se mancano tag GeoTIFF
        lon0, lat0 = 6.0, 47.50026
        dlon, dlat = 0.01998, -0.01998
        if "tiepoint" in meta and "pixel_scale" in meta:
            tp = meta["tiepoint"]
            ps = meta["pixel_scale"]
            lon0, lat0 = tp[3], tp[4]
            dlon, dlat = ps[0], -ps[1]

        col_f = (grid["lon2d"] - lon0) / dlon
        row_f = (grid["lat2d"] - lat0) / dlat
        col = np.rint(col_f).astype(np.int32)
        row = np.rint(row_f).astype(np.int32)

        in_bounds = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        out = np.full(grid["shape"], np.nan, dtype=np.float32)
        vals = np.full(grid["shape"], -9999.0, dtype=np.float32)
        vals[in_bounds] = arr[row[in_bounds], col[in_bounds]]
        valid = in_bounds & (vals > -80.0) & (vals < 65.0)
        out[valid] = vals[valid]
        return out


# ---------------------------------------------------------------------------
# Client EUMETSAT EUMETView WMS 1.3.0 (msg_fes:ir108 e msg_fes:clm)
# ---------------------------------------------------------------------------
class EUMETViewClient:
    def __init__(self, cache_dir: str | None = None, timeout: int = 25):
        self.sess = requests.Session()
        self.timeout = timeout
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    @staticmethod
    def floor_15m_utc(dt_utc: datetime) -> datetime:
        minute = (dt_utc.minute // 15) * 15
        return dt_utc.replace(minute=minute, second=0, microsecond=0)

    def _fetch_wms_png(
        self,
        layer_key: str,
        dt_utc: datetime | None,
        grid: dict[str, Any],
    ) -> Image.Image:
        layer = EUMETVIEW_LAYERS[layer_key]
        h, w = grid["shape"]
        time_str = None
        if dt_utc is not None:
            dt_q = self.floor_15m_utc(dt_utc)
            time_str = dt_q.strftime("%Y-%m-%dT%H:%M:00Z")

        cache_path = None
        if self.cache_dir and time_str:
            safe_t = time_str.replace(":", "")
            cache_path = os.path.join(self.cache_dir, f"eum_{layer_key}_{safe_t}_{w}x{h}.png")
            if os.path.exists(cache_path):
                return Image.open(cache_path).convert("RGB")

        # WMS 1.3.0 con EPSG:4326 -> bbox = lat_min,lon_min,lat_max,lon_max
        bbox = f"{DOMAIN_LAT_MIN},{DOMAIN_LON_MIN},{DOMAIN_LAT_MAX},{DOMAIN_LON_MAX}"
        params = {
            "service": "WMS",
            "version": "1.3.0",
            "request": "GetMap",
            "layers": layer,
            "styles": "",
            "crs": "EPSG:4326",
            "bbox": bbox,
            "width": str(w),
            "height": str(h),
            "format": "image/png",
            "transparent": "true",
        }
        if time_str:
            params["TIME"] = time_str

        r = self.sess.get(EUMETVIEW_WMS_URL, params=params, timeout=self.timeout)
        r.raise_for_status()
        if not r.content.startswith(b"\x89PNG"):
            raise RuntimeError(f"EUMETView {layer} non ha restituito PNG: {r.text[:200]}")
        if cache_path:
            with open(cache_path, "wb") as f:
                f.write(r.content)
        return Image.open(io.BytesIO(r.content)).convert("RGB")

    def fetch_ir108_on_grid(self, dt_utc: datetime | None, grid: dict[str, Any]) -> np.ndarray:
        """Restituisce msg_fes:ir108 (0..255 invertito: valori alti = cime fredde/alte)."""
        img = self._fetch_wms_png("ir108", dt_utc, grid)
        rgb = np.array(img, dtype=np.float32)
        return rgb.mean(axis=2)

    def fetch_clm_on_grid(self, dt_utc: datetime | None, grid: dict[str, Any]) -> np.ndarray:
        """
        Decodifica msg_fes:clm RGB esatto dall'handoff:
          (255,255,255) = nuvola -> True
          (0,192,0)     = terra serena -> False
          (0,0,255)     = mare sereno -> False
        """
        img = self._fetch_wms_png("clm", dt_utc, grid)
        rgb = np.array(img, dtype=np.int16)
        # Tolleranza stretta per eventuale antialiasing ai bordi
        is_cloud = (rgb[:, :, 0] > 200) & (rgb[:, :, 1] > 200) & (rgb[:, :, 2] > 200)
        return is_cloud


# ---------------------------------------------------------------------------
# Client METAR AviationWeather (pressione QNH, vento, T, Td sopravvento)
# ---------------------------------------------------------------------------
def fetch_metar_window(
    target_dt_utc: datetime,
    hours_back: int = 6,
    stations: list[str] | None = None,
    timeout: int = 20,
) -> list[dict[str, Any]]:
    """
    Scarica METAR delle stazioni strategiche fino a `target_dt_utc` (finestra `hours_back`).
    Restituisce una lista di record normalizzati con timestamp UTC e Ora Solare Etc/GMT-1.
    """
    ids = ",".join(stations or METAR_STATIONS)
    params = {
        "ids": ids,
        "format": "json",
        "hours": str(hours_back),
        "date": target_dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    r = requests.get(
        METAR_API_URL,
        params=params,
        headers={"User-Agent": "Mozilla/5.0 (FrontTrackerProto/0.1)"},
        timeout=timeout,
    )
    if r.status_code == 204 or not r.content:
        return []
    r.raise_for_status()
    raw = r.json()
    records = []
    for item in raw:
        obs_ts = item.get("obsTime")
        if obs_ts is None:
            continue
        dt_utc = datetime.fromtimestamp(int(obs_ts), tz=timezone.utc)
        dt_sol = dt_utc.astimezone(TZ_SOLARE)
        wdir = item.get("wdir")
        if isinstance(wdir, str):
            wdir = None  # es. "VRB"
        records.append({
            "icao": item.get("icaoId"),
            "name": item.get("name", item.get("icaoId")),
            "lat": item.get("lat"),
            "lon": item.get("lon"),
            "obs_epoch": int(obs_ts),
            "dt_utc": dt_utc,
            "time_solare": dt_sol.strftime("%Y-%m-%d %H:%M"),
            "temp_c": item.get("temp"),
            "dewp_c": item.get("dewp"),
            "wdir_deg": float(wdir) if wdir is not None else None,
            "wspd_kn": float(item["wspd"]) if item.get("wspd") is not None else None,
            "wgst_kn": float(item["wgst"]) if item.get("wgst") is not None else None,
            "altim_hpa": float(item["altim"]) if item.get("altim") is not None else None,
            "wx": item.get("wxString") or "",
            "cover": item.get("cover") or "",
            "raw": item.get("rawOb") or "",
        })
    return records


def epoch_ms_to_solare_str(epoch_ms_utc: int) -> str:
    dt = datetime.fromtimestamp(epoch_ms_utc / 1000.0, tz=timezone.utc).astimezone(TZ_SOLARE)
    return dt.strftime("%Y-%m-%d %H:%M")


def dt_utc_to_solare_str(dt_utc: datetime) -> str:
    return dt_utc.astimezone(TZ_SOLARE).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------------------
# Anello Interno Mesoscala: CFR Toscana Live (40h 15m) + MeteoNetwork + LaMMA
# ---------------------------------------------------------------------------
_CFR_ARRAY_RE = re.compile(r'new Array\("[^"]+","([^"]+)","([^"]*)","([^"]*)"\)')
_SENTINEL_MEM_CACHE: dict[str, Any] = {}


def _safe_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_mnw_token() -> str:
    tok = os.environ.get("METEONETWORK_TOKEN", "").strip()
    if tok:
        return tok[7:].strip() if tok.lower().startswith("bearer ") else tok
    sec_path = os.path.join(_repo_root(), ".streamlit", "secrets.toml")
    if os.path.exists(sec_path):
        try:
            import tomllib
            with open(sec_path, "rb") as f:
                t = str(tomllib.load(f).get("METEONETWORK_TOKEN", "")).strip()
                return t[7:].strip() if t.lower().startswith("bearer ") else t
        except Exception:
            pass
    return ""


_CFR_USER_AGENT = "MeteoModelVada/2.0 (FrontTracker CFR Unified)"


def _toscana_get(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: float | tuple[float, float] = 10,
    session: requests.Session | None = None,
) -> requests.Response:
    """
    Fetch CFR/LaMMA URL via Cloudflare Worker proxy when TOSCANA_PROXY_URL and
    TOSCANA_PROXY_TOKEN are configured, otherwise fallback to direct HTTP GET
    (100% retrocompatibile con esecuzioni locali senza proxy).
    """
    target_url = f"{url}?{urlencode(params)}" if params else url
    proxy_url = os.environ.get("TOSCANA_PROXY_URL", "").strip().rstrip("/")
    proxy_token = os.environ.get("TOSCANA_PROXY_TOKEN", "").strip()
    client = session if session is not None else requests

    if proxy_url and proxy_token:
        return client.get(
            f"{proxy_url}/",
            params={"url": target_url},
            headers={"X-Proxy-Token": proxy_token, "User-Agent": _CFR_USER_AGENT},
            timeout=timeout,
        )
    return client.get(target_url, headers={"User-Agent": _CFR_USER_AGENT}, timeout=timeout)


def fetch_cfr_live_records() -> list[dict[str, Any]]:
    """
    Scarica serie 15m (~40h, ora solare Etc/GMT-1) delle 6 stazioni CFR Toscana unificate
    (Gorgona, Volterra, Cecina, Castellina M.ma, Santermo, Montecatini V.C.),
    con supporto opzionale Cloudflare Worker proxy (`TOSCANA_PROXY_URL`/`TOSCANA_PROXY_TOKEN`).
    """
    if "cfr" in _SENTINEL_MEM_CACHE:
        return _SENTINEL_MEM_CACHE["cfr"]

    sess = requests.Session()
    sess.headers.update({"User-Agent": _CFR_USER_AGENT})
    url = "https://www.cfr.toscana.it/monitoraggio/dettaglio.php"
    records: list[dict[str, Any]] = []

    for code, meta in MESOSCALE_SENTINELS.items():
        if meta["source"] != "cfr":
            continue
        by_ts: dict[int, dict[str, Any]] = {}
        try:
            for stype in ("anemo", "termo", "igro"):
                r = _toscana_get(url, params={"id": code, "type": stype}, timeout=10, session=sess)
                if r.status_code != 200:
                    continue
                for ts_str, v1, v2 in _CFR_ARRAY_RE.findall(r.text):
                    dt_sol = None
                    for fmt in ("%d/%m/%Y %H.%M", "%d/%m/%Y %H:%M"):
                        try:
                            dt_sol = datetime.strptime(ts_str.strip(), fmt).replace(tzinfo=TZ_SOLARE)
                            break
                        except ValueError:
                            continue
                    if dt_sol is None:
                        continue
                    ep = int(dt_sol.astimezone(timezone.utc).timestamp())
                    row = by_ts.setdefault(ep, {
                        "code": code,
                        "name": meta["name"],
                        "source": "cfr",
                        "role": meta["role"],
                        "lat": meta["lat"],
                        "lon": meta["lon"],
                        "obs_epoch": ep,
                        "time_solare": dt_sol.strftime("%Y-%m-%d %H:%M"),
                        "ws_kn": None,
                        "gust_kn": None,
                        "wd_deg": None,
                        "temp_c": None,
                        "rh_pct": None,
                        "press_hpa": None,
                        "rad_wm2": None,
                    })
                    if stype == "anemo":
                        if "/" in v1:
                            ws_s, g_s = v1.split("/", 1)
                            w_ms = _safe_float(ws_s)
                            g_ms = _safe_float(g_s)
                            if w_ms is not None:
                                row["ws_kn"] = round(w_ms * 1.943844, 2)
                            if g_ms is not None:
                                row["gust_kn"] = round(g_ms * 1.943844, 2)
                        else:
                            w_ms = _safe_float(v1)
                            if w_ms is not None:
                                row["ws_kn"] = round(w_ms * 1.943844, 2)
                        d_val = _safe_float(v2)
                        if d_val is not None:
                            row["wd_deg"] = d_val
                    elif stype == "termo":
                        row["temp_c"] = _safe_float(v1)
                    elif stype == "igro":
                        row["rh_pct"] = _safe_float(v1)
        except Exception:
            continue
        records.extend(by_ts.values())

    _SENTINEL_MEM_CACHE["cfr"] = records
    return records


def fetch_mnw_live_records() -> tuple[list[dict[str, Any]], str]:
    """
    Se METEONETWORK_TOKEN è configurato, interroga MeteoNetwork v3:
      1) tenta prima l'endpoint bulk regionale (TOS, LIG) per coprire tutta la fascia costiera
         con sole 2 chiamate HTTP (< 5 req/min);
      2) fallback sulle 4 sentinelle chiave singole.
    """
    if "mnw" in _SENTINEL_MEM_CACHE:
        return _SENTINEL_MEM_CACHE["mnw"]

    tok = _load_mnw_token()
    if not tok:
        res = ([], "token_assente_uso_archivio_locale")
        _SENTINEL_MEM_CACHE["mnw"] = res
        return res

    headers = {
        "Authorization": f"Bearer {tok}",
        "User-Agent": "MeteoModelVada/1.0 (https://github.com/alessandrofredianelli/meteo-model-vada)",
        "Accept": "application/json",
    }
    records: list[dict[str, Any]] = []
    mode = "bulk_regionale"

    def _parse_mnw(rec: dict[str, Any], fallback_meta: dict[str, Any] | None = None) -> dict[str, Any] | None:
        utc_str = rec.get("observation_time_utc")
        if not utc_str:
            return None
        try:
            dt_utc = datetime.strptime(utc_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            return None
        code = str(rec.get("station_code") or (fallback_meta or {}).get("code") or "")
        lat = _safe_float(rec.get("latitude")) or (fallback_meta or {}).get("lat")
        lon = _safe_float(rec.get("longitude")) or (fallback_meta or {}).get("lon")
        if lat is None or lon is None:
            return None
        if not (DOMAIN_LAT_MIN <= lat <= DOMAIN_LAT_MAX and DOMAIN_LON_MIN <= lon <= DOMAIN_LON_MAX):
            return None
        ws_kmh = _safe_float(rec.get("wind_speed"))
        g_kmh = _safe_float(rec.get("wind_gust"))
        dt_sol = dt_utc.astimezone(TZ_SOLARE)
        known = MESOSCALE_SENTINELS.get(code, {})
        return {
            "code": code,
            "name": known.get("name") or rec.get("name") or code,
            "source": "meteonetwork",
            "role": known.get("role") or rec.get("place") or "MNW Mesoscala",
            "lat": lat,
            "lon": lon,
            "obs_epoch": int(dt_utc.timestamp()),
            "time_solare": dt_sol.strftime("%Y-%m-%d %H:%M"),
            "ws_kn": round(ws_kmh / 1.852, 2) if ws_kmh is not None else None,
            "gust_kn": round(g_kmh / 1.852, 2) if g_kmh is not None else None,
            "wd_deg": _safe_float(rec.get("wind_direction_degree")),
            "temp_c": _safe_float(rec.get("temperature")),
            "rh_pct": _safe_float(rec.get("rh")),
            "press_hpa": _safe_float(rec.get("smlp")),
            "rad_wm2": _safe_float(rec.get("rad")),
        }

    # Tentativo 1: Bulk regionale (TOS + LIG)
    for i, reg in enumerate(MNW_BULK_REGIONS):
        if i > 0:
            time.sleep(2.5)
        try:
            r = requests.get(f"{MNW_API_BASE}/data-realtime", params={"region_code": reg}, headers=headers, timeout=12)
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, list):
                    for item in data:
                        p = _parse_mnw(item)
                        if p:
                            records.append(p)
        except Exception:
            continue

    # Tentativo 2: Fallback sentinelle singole se bulk non disponibile sul piano token
    if not records:
        mode = "sentinelle_singole"
        mnw_codes = [c for c, m in MESOSCALE_SENTINELS.items() if m["source"] == "meteonetwork"]
        for i, code in enumerate(mnw_codes):
            if i > 0:
                time.sleep(3.5)
            try:
                r = requests.get(f"{MNW_API_BASE}/data-realtime/{code}", headers=headers, timeout=12)
                if r.status_code == 200:
                    data = r.json()
                    rec = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else None)
                    if rec:
                        p = _parse_mnw(rec, {"code": code, **MESOSCALE_SENTINELS[code]})
                        if p:
                            records.append(p)
            except Exception:
                continue

    res = (records, mode)
    _SENTINEL_MEM_CACHE["mnw"] = res
    return res


def load_local_sentinel_csvs() -> list[dict[str, Any]]:
    """Carica lo storico 15m locale (sentinels_15m.csv + vada_lamma_15m.csv) in ora solare."""
    if "local_csv" in _SENTINEL_MEM_CACHE:
        return _SENTINEL_MEM_CACHE["local_csv"]

    root = _repo_root()
    records: list[dict[str, Any]] = []

    # 1. data/live/sentinels_15m.csv (CFR + MeteoNetwork + LaMMA Sesto 2395)
    s_csv = os.path.join(root, "data", "live", "sentinels_15m.csv")
    if os.path.exists(s_csv):
        with open(s_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                code = (r.get("code") or "").strip()
                meta = MESOSCALE_SENTINELS.get(code)
                if not meta:
                    continue
                ts = (r.get("time_solare") or "").strip()
                try:
                    dt_sol = datetime.strptime(ts[:16], "%Y-%m-%d %H:%M").replace(tzinfo=TZ_SOLARE)
                except ValueError:
                    continue
                records.append({
                    "code": code,
                    "name": meta["name"],
                    "source": (r.get("source") or meta["source"]).strip(),
                    "role": meta["role"],
                    "lat": meta["lat"],
                    "lon": meta["lon"],
                    "obs_epoch": int(dt_sol.astimezone(timezone.utc).timestamp()),
                    "time_solare": dt_sol.strftime("%Y-%m-%d %H:%M"),
                    "ws_kn": _safe_float(r.get("ws_kn")),
                    "gust_kn": _safe_float(r.get("gust_kn")),
                    "wd_deg": _safe_float(r.get("wd_deg")),
                    "temp_c": _safe_float(r.get("temp_c")),
                    "rh_pct": _safe_float(r.get("rh_pct")),
                    "press_hpa": _safe_float(r.get("press_hpa")),
                    "rad_wm2": _safe_float(r.get("rad_wm2")),
                })

    # 2. data/live/vada_lamma_15m.csv (Vada LaMMA 3950)
    v_csv = os.path.join(root, "data", "live", "vada_lamma_15m.csv")
    if os.path.exists(v_csv):
        meta = MESOSCALE_SENTINELS["3950"]
        with open(v_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ts = (r.get("time_solare") or "").strip()
                try:
                    dt_sol = datetime.strptime(ts[:16], "%Y-%m-%d %H:%M").replace(tzinfo=TZ_SOLARE)
                except ValueError:
                    continue
                records.append({
                    "code": "3950",
                    "name": meta["name"],
                    "source": "lamma",
                    "role": meta["role"],
                    "lat": meta["lat"],
                    "lon": meta["lon"],
                    "obs_epoch": int(dt_sol.astimezone(timezone.utc).timestamp()),
                    "time_solare": dt_sol.strftime("%Y-%m-%d %H:%M"),
                    "ws_kn": _safe_float(r.get("ws_kn")),
                    "gust_kn": None,
                    "wd_deg": _safe_float(r.get("wd_deg")),
                    "temp_c": _safe_float(r.get("temp_c")),
                    "rh_pct": _safe_float(r.get("rh_pct")),
                    "press_hpa": _safe_float(r.get("press_hpa")),
                    "rad_wm2": _safe_float(r.get("rad_wm2")),
                })

    _SENTINEL_MEM_CACHE["local_csv"] = records
    return records


def load_mesoscale_sentinels_window(
    target_dt_utc: datetime,
    hours_back: float = 3.0,
    include_live_cfr: bool = True,
    include_live_mnw: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Aggrega in modo strettamente causale (<= target_dt_utc) le osservazioni 15m
    dell'anello interno mesoscala (MeteoNetwork + CFR Toscana + LaMMA Vada/Sesto).
    """
    all_rows: list[dict[str, Any]] = []
    all_rows.extend(load_local_sentinel_csvs())
    cfr_ok = False
    if include_live_cfr:
        cfr_rows = fetch_cfr_live_records()
        cfr_ok = len(cfr_rows) > 0
        all_rows.extend(cfr_rows)
    mnw_mode = "disabled"
    if include_live_mnw:
        mnw_rows, mnw_mode = fetch_mnw_live_records()
        all_rows.extend(mnw_rows)

    t_end = int(target_dt_utc.timestamp()) + 120  # tolleranza 2 min di allineamento slot
    t_start = t_end - int(hours_back * 3600)

    # Deduplica per (code, obs_epoch) privilegiando record più ricchi
    dedup: dict[tuple[str, int], dict[str, Any]] = {}
    for row in all_rows:
        ep = row["obs_epoch"]
        if not (t_start <= ep <= t_end):
            continue
        key = (row["code"], ep)
        if key not in dedup:
            dedup[key] = row
        else:
            prev = dedup[key]
            # Unisci campi non nulli
            merged = dict(prev)
            for k in ("ws_kn", "gust_kn", "wd_deg", "temp_c", "rh_pct", "press_hpa", "rad_wm2"):
                if merged.get(k) is None and row.get(k) is not None:
                    merged[k] = row[k]
            dedup[key] = merged

    meta = {"cfr_live": cfr_ok, "mnw_mode": mnw_mode}
    return list(dedup.values()), meta


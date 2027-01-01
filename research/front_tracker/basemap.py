"""
Basemap Esri World Gray (Light/Dark) rimappata esattamente sulla griglia EPSG:4326
del Front Dynamics Tracker (ordine Esri {z}/{y}/{x}, zero API key, zero watermark).
"""
from __future__ import annotations

import io
import math
import os
from typing import Any

import numpy as np
import requests
from PIL import Image

from .config import (
    DOMAIN_LAT_MAX,
    DOMAIN_LAT_MIN,
    DOMAIN_LON_MAX,
    DOMAIN_LON_MIN,
    ESRI_DARK_BASE,
    ESRI_DARK_REF,
    ESRI_LIGHT_BASE,
    ESRI_LIGHT_REF,
)


def _latlon_to_tile_xy(lat_deg: float, lon_deg: float, z: int) -> tuple[float, float]:
    n = 2.0 ** z
    x = (lon_deg + 180.0) / 360.0 * n
    lat_r = math.radians(lat_deg)
    y = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n
    return x, y


def _fetch_tile(url_tmpl: str, z: int, x: int, y: int, cache_dir: str | None, tag: str) -> Image.Image:
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"esri_{tag}_{z}_{y}_{x}.png")
        if os.path.exists(cache_path):
            return Image.open(cache_path).convert("RGBA")

    url = url_tmpl.format(z=z, y=y, x=x)
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    r.raise_for_status()
    img = Image.open(io.BytesIO(r.content)).convert("RGBA")
    if cache_path:
        img.save(cache_path)
    return img


def build_esri_basemap_for_domain(
    out_w: int = 800,
    out_h: int = 572,
    zoom: int = 7,
    theme: str = "dark",
    cache_dir: str = "/tmp/ft_cache",
) -> Image.Image:
    """
    Scarica e cuce i tile Esri World Gray (Base + Reference) e li rimappa esattamente
    su griglia equirettangolare [DOMAIN_LAT_MIN..MAX] x [DOMAIN_LON_MIN..MAX]
    (allineamento pixel-esatto con Radar, Satellite, TEMP e METAR).
    """
    base_url = ESRI_DARK_BASE if theme == "dark" else ESRI_LIGHT_BASE
    ref_url = ESRI_DARK_REF if theme == "dark" else ESRI_LIGHT_REF

    x_min_f, y_min_f = _latlon_to_tile_xy(DOMAIN_LAT_MAX, DOMAIN_LON_MIN, zoom)
    x_max_f, y_max_f = _latlon_to_tile_xy(DOMAIN_LAT_MIN, DOMAIN_LON_MAX, zoom)
    tx0, tx1 = int(math.floor(x_min_f)), int(math.floor(x_max_f))
    ty0, ty1 = int(math.floor(y_min_f)), int(math.floor(y_max_f))

    cols = tx1 - tx0 + 1
    rows = ty1 - ty0 + 1
    canvas = Image.new("RGBA", (cols * 256, rows * 256))

    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            base_t = _fetch_tile(base_url, zoom, tx, ty, cache_dir, f"{theme}_base")
            try:
                ref_t = _fetch_tile(ref_url, zoom, tx, ty, cache_dir, f"{theme}_ref")
                tile = Image.alpha_composite(base_t, ref_t)
            except Exception:
                tile = base_t
            canvas.paste(tile, ((tx - tx0) * 256, (ty - ty0) * 256))

    arr_src = np.array(canvas.convert("RGB"), dtype=np.uint8)
    src_h, src_w, _ = arr_src.shape

    # Rimappatura esatta da Mercator -> griglia lineare lat/lon del dominio
    lats = np.linspace(DOMAIN_LAT_MAX, DOMAIN_LAT_MIN, out_h, dtype=np.float64)
    lons = np.linspace(DOMAIN_LON_MIN, DOMAIN_LON_MAX, out_w, dtype=np.float64)
    n = 2.0 ** zoom
    px_x = ((lons + 180.0) / 360.0 * n - tx0) * 256.0
    lat_r = np.deg2rad(lats)
    px_y = ((1.0 - np.log(np.tan(lat_r) + 1.0 / np.cos(lat_r)) / math.pi) / 2.0 * n - ty0) * 256.0

    ix = np.clip(np.rint(px_x).astype(np.int32), 0, src_w - 1)
    iy = np.clip(np.rint(px_y).astype(np.int32), 0, src_h - 1)
    out_arr = arr_src[iy[:, None], ix[None, :]]
    return Image.fromarray(out_arr, mode="RGB")

"""
Live 15-minute stations & Open-Meteo NWP fetcher for Cloud Run (`Unified v6.1`).
Timezone: strictly Italian solar time (`Etc/GMT-1`, UTC+1, never CEST).
"""
import os
import re
import logging
from datetime import datetime, timedelta, timezone
from io import BytesIO
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
from PIL import Image

logger = logging.getLogger("meteo_vada.stations")

VADA_LAT = 43.35
VADA_LON = 10.45
STATION_ID = "3950"
MS_TO_KN = 1.9438444924406
Q_MINS = list(range(6 * 60, 20 * 60 + 1, 15))  # 06:00..20:00 (57 slots)
HOURS_CURVE = list(range(8, 21))               # 08:00..20:00 (13 hourly nodes)

# Verified live CFR Toscana / SIR station IDs (exact 15-min solar feed, zero auth)
CFR_SENTINELS = {
    "gorg": ("TOS11000107", "Gorgona"),
    "volt": ("TOS03001665", "Volterra"),
    "mont": ("TOS01002131", "Montecatini Val di Cecina"),
    "cec":  ("TOS11000002", "Cecina"),
}
CFR_DETAIL_URL = "https://www.cfr.toscana.it/monitoraggio/dettaglio.php"
_CFR_ARRAY_RE = re.compile(r'new Array\("[^"]+","([^"]+)","([^"]*)","([^"]*)"\)')
USER_AGENT = "MeteoModelVada/2.0 (CloudRun Unified v6.1)"


def _toscana_get(
    url: str,
    params: dict | None = None,
    timeout: float | tuple[float, float] = (5, 10),
    session: requests.Session | None = None,
) -> requests.Response:
    """Fetch LaMMA/CFR URL via Cloudflare Worker proxy when TOSCANA_PROXY_URL is configured."""
    target_url = f"{url}?{urlencode(params)}" if params else url
    proxy_url = os.environ.get("TOSCANA_PROXY_URL", "").strip().rstrip("/")
    proxy_token = os.environ.get("TOSCANA_PROXY_TOKEN", "").strip()
    client = session if session is not None else requests

    if proxy_url and proxy_token:
        return client.get(
            f"{proxy_url}/",
            params={"url": target_url},
            headers={"X-Proxy-Token": proxy_token, "User-Agent": USER_AGENT},
            timeout=timeout,
        )
    return client.get(target_url, headers={"User-Agent": USER_AGENT}, timeout=timeout)

DEFAULT_SUFFIX = {
    "ws_kmh": "vdmk",
    "temp_c": "temp",
    "rh_pct": "umid",
    "press_hpa": "pres",
    "rad_wm2": "rdgl",
}
WIND_DIR_COLORS = [
    ((0, 0, 255), 0.0),      # N
    ((0, 128, 128), 45.0),   # NE
    ((0, 200, 0), 90.0),     # E
    ((200, 128, 0), 135.0),  # SE
    ((255, 0, 0), 180.0),    # S
    ((200, 0, 100), 225.0),  # SO
    ((128, 0, 128), 270.0),  # O
    ((128, 0, 255), 315.0),  # NO
]
AXIS_DEFAULTS = {
    "ws_kmh": (0.0, 72.0),
    "press_hpa": (995.0, 1025.0),
    "rh_pct": (0.0, 100.0),
    "rad_wm2": (0.0, 1200.0),
    "temp_c": (-6.0, 30.0),
}
_Y_SCALE_CACHE: dict[tuple, tuple[float, float]] = {}


def now_solare_naive() -> datetime:
    """Current Italian solar time (`Etc/GMT-1`, always UTC+1, never CEST)."""
    return (datetime.now(timezone.utc) + timedelta(hours=1)).replace(tzinfo=None)


def _parse_header_solar_time(header_text: str) -> datetime | None:
    m = re.search(r"(\d{2}-\d{2}-\d{4})\s+\d{2}:\d{2}\s*-\s*(\d{2}:\d{2})", header_text)
    if not m:
        return None
    date_str, end_hm = m.group(1), m.group(2)
    if end_hm == "24:00":
        return datetime.strptime(date_str, "%d-%m-%Y") + timedelta(days=1)
    return datetime.strptime(f"{date_str} {end_hm}", "%d-%m-%Y %H:%M")


def _ocr_header_time(img: Image.Image) -> datetime | None:
    try:
        import pytesseract
        w, h = img.size
        hdr_crop = img.crop((0, 0, int(w * 0.72), int(h * 0.14)))
        hdr_txt = pytesseract.image_to_string(hdr_crop, config="--psm 6").strip()
        return _parse_header_solar_time(hdr_txt)
    except Exception:
        return None


def _color_to_wind_dir(rgb: tuple[int, int, int]) -> float | None:
    r, g, b = rgb
    if r < 40 and g < 40 and b < 40:
        return None
    best_deg, best_dist = None, 1e9
    for ref_rgb, deg in WIND_DIR_COLORS:
        d = (r - ref_rgb[0]) ** 2 + (g - ref_rgb[1]) ** 2 + (b - ref_rgb[2]) ** 2
        if d < best_dist:
            best_dist = d
            best_deg = deg
    return best_deg if best_dist < 8000 else None


def _solve_calibrated_y_bounds(arr: np.ndarray, var_key: str) -> tuple[float, float]:
    if var_key == "rh_pct":
        return 0.0, 100.0
    if var_key == "rad_wm2":
        return 0.0, 1200.0

    axis_sig = (var_key, arr[32:218, 12:56].tobytes())
    if axis_sig in _Y_SCALE_CACHE:
        return _Y_SCALE_CACHE[axis_sig]

    d_min, d_max = AXIS_DEFAULTS[var_key]
    top_val: float | None = None
    try:
        import pytesseract
        patch = np.pad(arr[32:49, 12:56], ((8, 8), (8, 8), (0, 0)), constant_values=255)
        t_im = Image.fromarray(patch).resize((patch.shape[1] * 3, patch.shape[0] * 3), Image.BILINEAR)
        t_txt = pytesseract.image_to_string(t_im, config="--psm 7 -c tessedit_char_whitelist=0123456789.-").strip()
        vals = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", t_txt)]
        if vals:
            top_val = vals[0]
    except Exception:
        pass

    if var_key == "ws_kmh":
        cands = [36.0, 72.0, 108.0, 144.0]
        best_ymax = min(cands, key=lambda c: abs(c - top_val)) if top_val is not None else d_max
        res = (0.0, best_ymax)
    elif var_key == "temp_c":
        if top_val is not None:
            if top_val == 9.0:
                best_ymax = 39.0
            elif top_val == 6.0:
                best_ymax = 36.0
            else:
                best_ymax = round(top_val / 3.0) * 3.0
            res = (best_ymax - 36.0, best_ymax) if (12.0 <= best_ymax <= 51.0) else (d_min, d_max)
        else:
            res = (d_min, d_max)
    elif var_key == "press_hpa":
        if top_val is not None and 980.0 <= top_val <= 1060.0:
            best_ymax = float(round(top_val))
            res = (best_ymax - 30.0, best_ymax)
        else:
            res = (d_min, d_max)
    else:
        res = (d_min, d_max)

    _Y_SCALE_CACHE[axis_sig] = res
    return res


def fetch_vada_lamma_15m(date_str: str) -> dict:
    """
    Fetch & digitize Vada LaMMA 3950 15-min series for `date_str` (06:00..20:00 solar).
    Returns dict aligned to `Q_MINS` (57 slots): ws, wg, wd, rh, p, rad (J/m2 over 15m), last_slot_hm.
    """
    day_dt = datetime.strptime(date_str, "%Y-%m-%d")
    today_sol = now_solare_naive().date()
    force_full = day_dt.date() < today_sol

    from concurrent.futures import ThreadPoolExecutor

    def _get_png(item):
        var_key, suffix = item
        url = f"https://www.lamma.toscana.it/dbmeteo/{STATION_ID}/{day_dt.year}/{STATION_ID}_{date_str}_{suffix}.png"
        try:
            resp = _toscana_get(url, timeout=(5, 10))
            if resp.status_code == 200 and len(resp.content) >= 800:
                return var_key, Image.open(BytesIO(resp.content)).convert("RGB")
        except Exception as exc:
            logger.warning("LaMMA PNG fetch failed for %s: %s", var_key, exc)
        return var_key, None

    images_by_var = {}
    with ThreadPoolExecutor(max_workers=5) as ex:
        for vk, im in ex.map(_get_png, DEFAULT_SUFFIX.items()):
            if im is not None:
                images_by_var[vk] = im

    out_empty = {
        "ws": [None] * len(Q_MINS),
        "wg": [None] * len(Q_MINS),
        "wd": [None] * len(Q_MINS),
        "rh": [None] * len(Q_MINS),
        "p":  [None] * len(Q_MINS),
        "rad": [None] * len(Q_MINS),
        "last_slot_hm": None,
        "last_q_idx": -1,
    }
    if not images_by_var:
        # Automatic fallback: read latest tracked Vada LaMMA 3950 15m CSV from GitHub raw
        try:
            gh_url = "https://raw.githubusercontent.com/alessandrofredianelli/meteo-model-vada/main/data/live/vada_lamma_15m.csv"
            r_gh = requests.get(gh_url, headers={"User-Agent": USER_AGENT}, timeout=10)
            if r_gh.status_code == 200 and len(r_gh.text) > 50:
                from io import StringIO
                df_gh = pd.read_csv(StringIO(r_gh.text))
                df_gh["dt"] = pd.to_datetime(df_gh["time_solare"], errors="coerce")
                sub = df_gh[df_gh["dt"].dt.strftime("%Y-%m-%d") == date_str].drop_duplicates("dt").sort_values("dt")
                if not sub.empty:
                    out_fb = dict(out_empty)
                    last_q = -1
                    for _, row in sub.iterrows():
                        mins = int(row["dt"].hour * 60 + row["dt"].minute)
                        if mins < 360 or mins > 1200 or (mins - 360) % 15 != 0:
                            continue
                        qi = (mins - 360) // 15
                        ws_v = pd.to_numeric(row.get("ws_kn"), errors="coerce")
                        if pd.notna(ws_v):
                            out_fb["ws"][qi] = round(float(ws_v), 1)
                            out_fb["wg"][qi] = round(float(ws_v) * 1.25, 1)
                            last_q = max(last_q, qi)
                        for src_c, dst_k, is_int in [("wd_deg", "wd", True), ("rh_pct", "rh", True), ("press_hpa", "p", False), ("rad_wm2", "rad", False)]:
                            val = pd.to_numeric(row.get(src_c), errors="coerce")
                            if pd.notna(val):
                                if dst_k == "rad":
                                    out_fb[dst_k][qi] = round(float(val) * 900.0, 1)
                                else:
                                    out_fb[dst_k][qi] = int(round(float(val))) if is_int else round(float(val), 1)
                    out_fb["last_q_idx"] = last_q
                    if last_q >= 0:
                        mm = Q_MINS[last_q]
                        out_fb["last_slot_hm"] = f"{mm // 60:02d}:{mm % 60:02d}"
                        out_fb["source"] = "github_lamma_csv"
                    return out_fb
        except Exception as exc:
            logger.warning("GitHub LaMMA fallback failed: %s", exc)
        return out_empty

    day_start = day_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    x0, x_right, y_top, y_bot = 67, 560, 40, 211
    bg = np.array([255, 255, 210])
    slots_data: dict[int, dict] = {}
    day_n_slots: int | None = 96 if force_full else None

    for var_key in ["ws_kmh", "press_hpa", "temp_c", "rh_pct", "rad_wm2"]:
        if var_key not in images_by_var:
            continue
        img = images_by_var[var_key]
        arr = np.array(img)
        center_box = arr[75:185, 210:410]
        if ((center_box[:, :, 0] > 230) & (center_box[:, :, 1] > 230) & (center_box[:, :, 2] < 130)).mean() > 0.08:
            continue

        if day_n_slots is None:
            hdr_dt = _ocr_header_time(img)
            if hdr_dt is not None:
                diff_min = int((hdr_dt - day_start).total_seconds() // 60)
                day_n_slots = max(0, min(96, diff_min // 15))
            else:
                # Fallback to current solar clock if OCR fails
                now_s = now_solare_naive()
                if now_s.date() == day_dt.date():
                    day_n_slots = max(0, min(96, (now_s.hour * 60 + now_s.minute) // 15))

        n_slots = day_n_slots if day_n_slots is not None else 96
        if n_slots == 0:
            continue

        px_ys: list[float | None] = [None] * n_slots
        wdirs: list[float | None] = [None] * n_slots
        for i in range(n_slots):
            if var_key == "ws_kmh":
                cx = int(round(x0 + (i + 0.5) * (x_right - x0) / 96.0))
                col_bar = arr[y_top:y_bot, cx]
                is_bar = (np.abs(col_bar.astype(int) - bg).sum(axis=1) > 40) & (col_bar.min(axis=1) < 185)
                ys = np.where(is_bar)[0]
                if len(ys):
                    px_ys[i] = y_top + float(ys.min()) - 0.5
                    wdirs[i] = _color_to_wind_dir(tuple(int(c) for c in col_bar[int(np.median(ys))]))
                else:
                    px_ys[i] = float(y_bot)
            else:
                cx_exact = x0 + (i + 1) * (x_right - x0) / 96.0
                for cx in (int(round(cx_exact)), max(x0 + 1, int(round(cx_exact)) - 1), min(x_right - 1, int(round(cx_exact)) + 1)):
                    if cx <= x0 or cx >= x_right:
                        continue
                    end_y = y_bot + 1 if var_key == "press_hpa" else y_bot
                    col = arr[y_top:end_y, cx]
                    if var_key == "press_hpa":
                        is_line = (col[:, 2] > 180) & (col[:, 0] < 90) & (col[:, 1] < 90)
                    else:
                        is_line = (col[:, 0] < 55) & (col[:, 1] < 55) & (col[:, 2] < 55)
                    ys = np.where(is_line)[0]
                    if len(ys):
                        px_ys[i] = y_top + float(ys.mean())
                        break
                if px_ys[i] is None and var_key in ("rad_wm2", "rh_pct"):
                    px_ys[i] = float(y_bot)

        valid_ys = [y for y in px_ys if y is not None]
        if not valid_ys:
            continue
        y_min, y_max = _solve_calibrated_y_bounds(arr, var_key)
        span = (y_max - y_min) / (y_bot - y_top)

        for i in range(n_slots):
            slot_dt = day_start + timedelta(minutes=15 * (i + 1))
            mins = slot_dt.hour * 60 + slot_dt.minute
            if slot_dt.date() != day_dt.date() or mins < 360 or mins > 1200:
                continue
            rec = slots_data.setdefault(mins, {})
            if px_ys[i] is not None:
                val = y_min + (y_bot - px_ys[i]) * span
                if var_key in ("ws_kmh", "rad_wm2", "rh_pct"):
                    val = max(0.0, val)
                val_r = round(float(val), 1)
            else:
                val_r = None
            if var_key == "ws_kmh":
                ws_kn = round(val_r / 1.852, 1) if val_r is not None else None
                rec["ws"] = ws_kn
                # LaMMA PNG exposes mean 15m wind; keep conservative gust estimate only for diagnostic display
                rec["wg"] = round(ws_kn * 1.25, 1) if ws_kn is not None else None
                rec["wd"] = int(round(wdirs[i])) if wdirs[i] is not None else None
            elif var_key == "rh_pct":
                rec["rh"] = int(round(val_r)) if val_r is not None else None
            elif var_key == "press_hpa":
                rec["p"] = val_r
            elif var_key == "rad_wm2":
                # Convert W/m2 -> J/m2 over 15 min (900s) to match training archive scale!
                rec["rad"] = round(val_r * 900.0, 1) if val_r is not None else None

    out = dict(out_empty)
    last_q = -1
    for qi, m in enumerate(Q_MINS):
        rec = slots_data.get(m)
        if not rec:
            continue
        for k in ("ws", "wg", "wd", "rh", "p", "rad"):
            if k in rec and rec[k] is not None:
                out[k][qi] = rec[k]
        if rec.get("ws") is not None:
            last_q = qi
    out["last_q_idx"] = last_q
    if last_q >= 0:
        mm = Q_MINS[last_q]
        out["last_slot_hm"] = f"{mm // 60:02d}:{mm % 60:02d}"
    return out


def fetch_cfr_sentinels_15m(date_str: str) -> dict:
    """
    Fetch exact 15-min series (`06:00..20:00` solar) for the 4 CFR Toscana / SIR sentinels:
    Gorgona, Volterra, Montecatini V.C., Cecina.
    """
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    result = {}

    for key, (sid, name) in CFR_SENTINELS.items():
        ws_arr = [None] * len(Q_MINS)
        wd_arr = [None] * len(Q_MINS)
        try:
            r = _toscana_get(CFR_DETAIL_URL, params={"id": sid, "type": "anemo"}, timeout=(6, 12), session=sess)
            r.raise_for_status()
            for ts_str, v_str, dir_str in _CFR_ARRAY_RE.findall(r.text):
                try:
                    dt_sol = datetime.strptime(ts_str, "%d/%m/%Y %H.%M")
                except ValueError:
                    continue
                if dt_sol.strftime("%Y-%m-%d") != date_str:
                    continue
                mins = dt_sol.hour * 60 + dt_sol.minute
                if mins < 360 or mins > 1200 or (mins - 360) % 15 != 0:
                    continue
                qi = (mins - 360) // 15
                if "/" in v_str:
                    try:
                        ws_ms = float(v_str.split("/", 1)[0])
                        ws_arr[qi] = round(ws_ms * MS_TO_KN, 1)
                    except ValueError:
                        pass
                try:
                    wd_v = float(dir_str)
                    if 0 <= wd_v <= 360:
                        wd_arr[qi] = int(round(wd_v))
                except ValueError:
                    pass
        except Exception as exc:
            logger.warning("CFR fetch failed for %s (%s): %s", name, sid, exc)
        result[key] = {"ws": ws_arr, "wd": wd_arr}
    return result


def fetch_openmeteo_hourly(date_str: str) -> dict:
    """
    Fetch AROME 2.5 km + ICON-2I 2.2 km hourly (00:00..23:00 Italian solar Etc/GMT-1, knots)
    on Vada (43.35, 10.45) from Open-Meteo Forecast (or Historical Forecast if >2 days past).
    """
    today_sol = now_solare_naive().date()
    req_d = datetime.strptime(date_str, "%Y-%m-%d").date()
    base_url = (
        "https://historical-forecast-api.open-meteo.com/v1/forecast"
        if req_d < (today_sol - timedelta(days=2))
        else "https://api.open-meteo.com/v1/forecast"
    )
    vars_list = (
        "wind_speed_10m,wind_direction_10m,wind_gusts_10m,"
        "pressure_msl,temperature_2m,relative_humidity_2m,"
        "shortwave_radiation,cloud_cover"
    )
    params = {
        "latitude": VADA_LAT,
        "longitude": VADA_LON,
        "start_date": date_str,
        "end_date": date_str,
        "hourly": vars_list,
        "models": "meteofrance_arome_france,italia_meteo_arpae_icon_2i",
        "timezone": "Etc/GMT-1",
        "wind_speed_unit": "kn",
    }
    last_exc = None
    for attempt in range(2):
        try:
            r = requests.get(base_url, params=params, timeout=(8, 20))
            r.raise_for_status()
            hourly = r.json().get("hourly", {})
            return hourly if (hourly and "time" in hourly) else {}
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                continue
    raise last_exc

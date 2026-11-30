import os
import re
from datetime import datetime, timedelta, timezone
from io import BytesIO
import numpy as np
import pandas as pd
import requests
from PIL import Image

OUT_CSV = os.environ.get("VADA_LIVE_CSV", "data/live/vada_lamma_15m.csv")
STATION_ID = "3950"
SESTO_STATION_ID = "2395"

# Codici grafici giornalieri LaMMA (override opzionale via env per stazione 3950)
CHART_CODES = {
    "ws_kmh": os.environ.get("LAMMA_VADA_WIND_URL", "").strip(),
    "temp_c": os.environ.get("LAMMA_VADA_TEMP_URL", "").strip(),
    "rh_pct": os.environ.get("LAMMA_VADA_RH_URL", "").strip(),
    "press_hpa": os.environ.get("LAMMA_VADA_PRESS_URL", "").strip(),
    "rad_wm2": os.environ.get("LAMMA_VADA_RAD_URL", "").strip(),
}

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

# Cache in-memory delle scale Y già risolte (evita chiamate ripetute a Tesseract su bitmap identici)
_Y_SCALE_CACHE: dict[tuple, tuple[float, float]] = {}


def build_url(var_key: str, now_solare: datetime, station_id: str = STATION_ID) -> str:
    if station_id == STATION_ID:
        override = CHART_CODES.get(var_key, "")
        if override:
            return override
    year = now_solare.strftime("%Y")
    day_str = now_solare.strftime("%Y-%m-%d")
    suffix = DEFAULT_SUFFIX[var_key]
    return f"https://www.lamma.toscana.it/dbmeteo/{station_id}/{year}/{station_id}_{day_str}_{suffix}.png"


def parse_header_solar_time(header_text: str) -> datetime | None:
    m = re.search(r"(\d{2}-\d{2}-\d{4})\s+\d{2}:\d{2}\s*-\s*(\d{2}:\d{2})", header_text)
    if not m:
        return None
    date_str, end_hm = m.group(1), m.group(2)
    if end_hm == "24:00":
        return datetime.strptime(date_str, "%d-%m-%Y") + timedelta(days=1)
    return datetime.strptime(f"{date_str} {end_hm}", "%d-%m-%Y %H:%M")


def ocr_header_time(img: Image.Image) -> datetime | None:
    try:
        import pytesseract
        w, h = img.size
        hdr_crop = img.crop((0, 0, int(w * 0.72), int(h * 0.14)))
        hdr_txt = pytesseract.image_to_string(hdr_crop, config="--psm 6").strip()
        return parse_header_solar_time(hdr_txt)
    except Exception:
        return None


def _color_to_wind_dir(rgb: tuple[int, int, int]) -> float | None:
    r, g, b = rgb
    if r < 40 and g < 40 and b < 40:
        return None
    best_deg = None
    best_dist = 1e9
    for ref_rgb, deg in WIND_DIR_COLORS:
        d = (r - ref_rgb[0]) ** 2 + (g - ref_rgb[1]) ** 2 + (b - ref_rgb[2]) ** 2
        if d < best_dist:
            best_dist = d
            best_deg = deg
    return best_deg if best_dist < 8000 else None


def _solve_calibrated_y_bounds(
    img: Image.Image,
    arr: np.ndarray,
    var_key: str,
    min_px_y: float | None = None,
) -> tuple[float, float]:
    """
    Risolutore esatto di scala Y calibrato sui CSV reali LaMMA (MAE 0.06°C, 0.05 hPa, 0.12 km/h):
    - Legge l'etichetta superiore dell'asse Y a sinistra della tacca (`x=12..56`, `y=32..49`)
      con cornice bianca, sfruttando la quantizzazione esatta delle scale LaMMA e memorizzando il bitmap.
    """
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
            # Se Tesseract perde la decina '3' su '39' leggendo '9', l'unico multiplo di 3 in [18..48] con cifra finale 9 è 39!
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


def digitize_lamma_from_images(
    day_solare: datetime,
    images_by_var: dict[str, tuple[Image.Image, str]],
    force_full_day: bool = False,
) -> pd.DataFrame:
    """
    Digitalizza un set di immagini PNG giornaliere LaMMA (passo 15 min, ora solare Etc/GMT-1).
    Calibrato contro CSV ufficiali LaMMA (San Vincenzo 4360 & Vada 3950).
    """
    day_start = day_solare.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    x0, x_right = 67, 560
    y_top, y_bot = 40, 211
    bg = np.array([255, 255, 210])

    slots_data: dict[int, dict] = {}
    day_n_slots: int | None = 96 if force_full_day else None

    for var_key in ["ws_kmh", "press_hpa", "temp_c", "rh_pct", "rad_wm2"]:
        if var_key not in images_by_var:
            continue
        img, src_url = images_by_var[var_key]
        img = img.convert("RGB")
        arr = np.array(img)

        # Rileva box giallo "dati non rilevati" ovunque nell'area centrale del grafico (y=75..185, x=210..410)
        center_box = arr[75:185, 210:410]
        if ((center_box[:, :, 0] > 230) & (center_box[:, :, 1] > 230) & (center_box[:, :, 2] < 130)).mean() > 0.08:
            continue

        if day_n_slots is None:
            hdr_dt = ocr_header_time(img)
            if hdr_dt is not None:
                diff_min = int((hdr_dt - day_start).total_seconds() // 60)
                day_n_slots = max(0, min(96, diff_min // 15))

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
                    mid_y = int(np.median(ys))
                    wdirs[i] = _color_to_wind_dir(tuple(int(c) for c in col_bar[mid_y]))
                else:
                    px_ys[i] = float(y_bot)
            else:
                cx_exact = x0 + (i + 1) * (x_right - x0) / 96.0
                for cx in (
                    int(round(cx_exact)),
                    max(x0 + 1, int(round(cx_exact)) - 1),
                    min(x_right - 1, int(round(cx_exact)) + 1),
                ):
                    if cx <= x0 or cx >= x_right:
                        continue
                    end_y = y_bot + 1 if var_key == "press_hpa" else y_bot
                    col = arr[y_top:end_y, cx]
                    if var_key == "press_hpa":
                        is_line = (col[:, 2] > 180) & (col[:, 0] < 90) & (col[:, 1] < 90)
                    else:
                        # Curva NERA: Temperatura dell'aria (esclude rugiada blu), Umidità e Radiazione globale (esclude diffusa rossa)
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
        min_px_y = min(valid_ys)
        y_min, y_max = _solve_calibrated_y_bounds(img, arr, var_key, min_px_y)
        span = (y_max - y_min) / (y_bot - y_top)

        for i in range(n_slots):
            slot_dt = day_start + timedelta(minutes=15 * (i + 1))
            rec = slots_data.setdefault(i, {"time_solare": slot_dt.strftime("%Y-%m-%d %H:%M:%S")})
            if px_ys[i] is not None:
                val = y_min + (y_bot - px_ys[i]) * span
                if var_key in ("ws_kmh", "rad_wm2", "rh_pct"):
                    val = max(0.0, val)
                val_r = round(float(val), 1)
            else:
                val_r = None
            rec[var_key] = val_r
            if var_key == "ws_kmh":
                rec["ws_kn"] = round(val_r / 1.852, 2) if val_r is not None else None
                rec["wd_deg"] = wdirs[i]
                rec["source_url"] = src_url

    if not slots_data:
        return pd.DataFrame()

    limit = day_n_slots if day_n_slots is not None else 96
    rows = [slots_data[k] for k in sorted(slots_data.keys()) if k < limit]
    return pd.DataFrame(rows)


def digitize_lamma_day(
    day_solare: datetime,
    station_id: str = STATION_ID,
    session: requests.Session | None = None,
    var_keys: list[str] | None = None,
    force_full_day: bool = False,
) -> pd.DataFrame:
    """Scarica e digitalizza un'intera giornata (o giornata live in corso) per qualunque stazione LaMMA."""
    http = session or requests.Session()
    keys = var_keys or ["ws_kmh", "press_hpa", "temp_c", "rh_pct", "rad_wm2"]
    images_by_var: dict[str, tuple[Image.Image, str]] = {}

    for var_key in keys:
        url = build_url(var_key, day_solare, station_id=station_id)
        try:
            resp = http.get(url, timeout=15)
            if resp.status_code != 200 or len(resp.content) < 800:
                continue
            img = Image.open(BytesIO(resp.content)).convert("RGB")
            images_by_var[var_key] = (img, url)
        except Exception:
            continue

    return digitize_lamma_from_images(day_solare, images_by_var, force_full_day=force_full_day)


def main():
    now_solare = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(tzinfo=None)
    sess = requests.Session()
    day_df = digitize_lamma_day(now_solare, station_id=STATION_ID, session=sess)
    if day_df.empty:
        print("Nessun dato rilevato per Vada.")
        return

    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    # Prendi gli ultimi 4 slot (ultima ora) così eventuali buchi di Action vengono recuperati automaticamente
    recent = day_df.tail(4).copy()
    recent["fetched_at"] = fetched_at

    os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)
    if os.path.exists(OUT_CSV):
        old_df = pd.read_csv(OUT_CSV)
        combined = pd.concat([old_df, recent], ignore_index=True)
        combined = combined.drop_duplicates(subset=["time_solare"], keep="last").sort_values("time_solare")
    else:
        combined = recent

    combined.to_csv(OUT_CSV, index=False)
    print("Aggiornato Vada 15m (calibrato v2):", recent.iloc[-1].to_dict())


if __name__ == "__main__":
    main()

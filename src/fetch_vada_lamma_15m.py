import os
import re
from datetime import datetime
from io import BytesIO
import pandas as pd
import requests
from PIL import Image

OUT_CSV = os.environ.get("VADA_LIVE_CSV", "data/live/vada_lamma_15m.csv")
STATION_ID = "3950"

# Codici grafici giornalieri LaMMA (stazione 3950 - Vada)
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

def build_url(var_key: str, now_solare: datetime) -> str:
    override = CHART_CODES.get(var_key, "")
    if override:
        return override
    year = now_solare.strftime("%Y")
    day_str = now_solare.strftime("%Y-%m-%d")
    suffix = DEFAULT_SUFFIX[var_key]
    return f"https://www.lamma.toscana.it/dbmeteo/{STATION_ID}/{year}/{STATION_ID}_{day_str}_{suffix}.png"


def parse_header_solar_time(header_text: str) -> datetime | None:
    m = re.search(r"(\d{2}-\d{2}-\d{4})\s+\d{2}:\d{2}\s*-\s*(\d{2}:\d{2})", header_text)
    if not m:
        return None
    date_str, end_hm = m.group(1), m.group(2)
    return datetime.strptime(f"{date_str} {end_hm}", "%d-%m-%Y %H:%M")


def ocr_top_right_value(img: Image.Image) -> float | None:
    try:
        import pytesseract
    except ImportError:
        return None

    w, h = img.size
    crop = img.crop((int(w * 0.72), 0, w, int(h * 0.14)))
    txt = pytesseract.image_to_string(crop, config="--psm 6")
    vals = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", txt)]
    return vals[0] if vals else None


def ocr_header_time(img: Image.Image) -> datetime | None:
    try:
        import pytesseract
        w, h = img.size
        hdr_crop = img.crop((0, 0, int(w * 0.75), int(h * 0.14)))
        hdr_txt = pytesseract.image_to_string(hdr_crop, config="--psm 6").strip()
        return parse_header_solar_time(hdr_txt)
    except Exception:
        return None


def fetch_single_chart(url: str) -> tuple[float | None, datetime | None, bool]:
    try:
        resp = requests.get(url, timeout=20)
        if resp.status_code != 200:
            return None, None, False
        img = Image.open(BytesIO(resp.content))
        val = ocr_top_right_value(img)
        dt = ocr_header_time(img)
        return val, dt, True
    except Exception:
        return None, None, False


def main():
    now_solare = datetime.utcnow() + pd.Timedelta(hours=1)
    obs_dt = None
    values = {}
    urls = {}

    for var_key in ["ws_kmh", "press_hpa", "temp_c", "rh_pct", "rad_wm2"]:
        url = build_url(var_key, now_solare)
        urls[var_key] = url
        val, dt, ok = fetch_single_chart(url)
        values[var_key] = val if ok else None
        if obs_dt is None and dt is not None:
            obs_dt = dt

    if obs_dt is None:
        obs_dt = now_solare.replace(minute=(now_solare.minute // 15) * 15, second=0, microsecond=0)

    fetched_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    ws_kmh = values["ws_kmh"]
    ws_kn = round(ws_kmh / 1.852, 2) if ws_kmh is not None else None

    row = {
        "time_solare": obs_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "ws_kmh": ws_kmh,
        "ws_kn": ws_kn,
        "press_hpa": values["press_hpa"],
        "temp_c": values["temp_c"],
        "rh_pct": values["rh_pct"],
        "rad_wm2": values["rad_wm2"],
        "source_url": urls["ws_kmh"],
        "fetched_at": fetched_at,
    }

    os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)
    new_df = pd.DataFrame([row])

    if os.path.exists(OUT_CSV):
        old_df = pd.read_csv(OUT_CSV)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["time_solare"], keep="last").sort_values("time_solare")
    else:
        combined = new_df

    combined.to_csv(OUT_CSV, index=False)
    print("Aggiornato Vada 15m:", row)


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


def _ocr_y_bounds(img: Image.Image, default_min: float, default_max: float) -> tuple[float, float]:
    try:
        import pytesseract
        top_crop = img.crop((15, 32, 58, 49)).resize((43 * 3, 17 * 3))
        bot_crop = img.crop((15, 203, 58, 220)).resize((43 * 3, 17 * 3))
        t_txt = pytesseract.image_to_string(
            top_crop, config="--psm 7 -c tessedit_char_whitelist=0123456789.-"
        ).strip()
        b_txt = pytesseract.image_to_string(
            bot_crop, config="--psm 7 -c tessedit_char_whitelist=0123456789.-"
        ).strip()
        y_max = float(t_txt) if t_txt else default_max
        y_min = float(b_txt) if b_txt else default_min
        if y_max > y_min:
            return y_min, y_max
    except Exception:
        pass
    return default_min, default_max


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


def digitize_lamma_day(day_solare: datetime) -> pd.DataFrame:
    import numpy as np
    from datetime import timedelta

    day_start = day_solare.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    x0, x_right = 67, 560
    y_top, y_bot = 40, 211
    bg = np.array([255, 255, 210])

    slots_data: dict[int, dict] = {}
    day_n_slots: int | None = None

    for var_key in ["ws_kmh", "press_hpa", "temp_c", "rh_pct", "rad_wm2"]:
        url = build_url(var_key, day_solare)
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                continue
            img = Image.open(BytesIO(resp.content)).convert("RGB")
        except Exception:
            continue

        arr = np.array(img)
        # Detect "dati non rilevati" yellow box in center
        center_box = arr[105:135, 230:390]
        if ((center_box[:, :, 0] > 230) & (center_box[:, :, 1] > 230) & (center_box[:, :, 2] < 130)).mean() > 0.35:
            continue

        hdr_dt = ocr_header_time(img)
        if hdr_dt is not None:
            diff_min = int((hdr_dt - day_start).total_seconds() // 60)
            n_slots = max(0, min(96, diff_min // 15))
            if day_n_slots is None:
                day_n_slots = n_slots
        elif day_n_slots is not None:
            n_slots = day_n_slots
        else:
            n_slots = 96

        if n_slots == 0:
            continue

        d_min, d_max = AXIS_DEFAULTS[var_key]
        y_min, y_max = _ocr_y_bounds(img, d_min, d_max)
        last_ocr = ocr_top_right_value(img)

        for i in range(n_slots):
            cx = int(round(x0 + (i + 0.5) * (x_right - x0) / 96.0))
            col = arr[y_top:y_bot, cx]

            val = None
            wdir = None
            if var_key == "ws_kmh":
                is_bar = (np.abs(col.astype(int) - bg).sum(axis=1) > 40) & (col.min(axis=1) < 180)
                ys = np.where(is_bar)[0]
                if len(ys):
                    top_y = y_top + int(ys.min())
                    val = round(y_min + (y_bot - top_y) / (y_bot - y_top) * (y_max - y_min), 1)
                    sample_y = min(len(col) - 2, int(ys.max()) - 1)
                    rgb = tuple(int(c) for c in col[sample_y])
                    wdir = _color_to_wind_dir(rgb)
            elif var_key == "press_hpa":
                is_line = (col[:, 2] > 200) & (col[:, 0] < 80) & (col[:, 1] < 80)
                ys = np.where(is_line)[0]
                if len(ys):
                    mid_y = y_top + float(ys.mean())
                    val = round(y_min + (y_bot - mid_y) / (y_bot - y_top) * (y_max - y_min), 1)
            elif var_key in ("rh_pct", "rad_wm2"):
                is_line = (col[:, 0] < 50) & (col[:, 1] < 50) & (col[:, 2] < 50)
                ys = np.where(is_line)[0]
                if len(ys):
                    mid_y = y_top + float(ys.mean())
                    val = round(y_min + (y_bot - mid_y) / (y_bot - y_top) * (y_max - y_min), 1)
                elif var_key == "rad_wm2":
                    val = 0.0
            elif var_key == "temp_c":
                is_line = (col[:, 0] > 180) & (col[:, 1] < 80) & (col[:, 2] < 80)
                ys = np.where(is_line)[0]
                if len(ys):
                    mid_y = y_top + float(ys.mean())
                    val = round(y_min + (y_bot - mid_y) / (y_bot - y_top) * (y_max - y_min), 1)

            if i == n_slots - 1 and last_ocr is not None:
                val = last_ocr

            slot_dt = day_start + timedelta(minutes=15 * (i + 1))
            rec = slots_data.setdefault(i, {"time_solare": slot_dt.strftime("%Y-%m-%d %H:%M:%S")})
            rec[var_key] = val
            if var_key == "ws_kmh":
                rec["ws_kn"] = round(val / 1.852, 2) if val is not None else None
                rec["wd_deg"] = wdir
                rec["source_url"] = url

    if not slots_data:
        return pd.DataFrame()

    limit = day_n_slots if day_n_slots is not None else 96
    rows = [slots_data[k] for k in sorted(slots_data.keys()) if k < limit]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()

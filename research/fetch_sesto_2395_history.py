import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from io import BytesIO
import pandas as pd
import requests
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.fetch_vada_lamma_15m import build_url, digitize_lamma_from_images

OUT_CSV = os.path.join(BASE_DIR, "data_lake", "LAMMA", "SESTO_2395_(LAMMA).csv")
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

STATION_ID = "2395"
START_DATE = datetime(2025, 1, 1)
END_DATE = datetime(2026, 10, 20)
VAR_KEYS = ["ws_kmh", "press_hpa", "temp_c", "rh_pct", "rad_wm2"]

_tls = threading.local()
_ocr_lock = threading.Lock()


def _get_session() -> requests.Session:
    if not hasattr(_tls, "sess"):
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=2)
        s.mount("https://", adapter)
        s.headers.update({
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/124.0 Safari/537.36",
            "Connection": "keep-alive",
        })
        _tls.sess = s
    return _tls.sess


def fetch_and_digitize_one_day(day_dt: datetime) -> pd.DataFrame:
    sess = _get_session()
    imgs = {}
    for vk in VAR_KEYS:
        url = build_url(vk, day_dt, station_id=STATION_ID)
        for att in range(3):
            try:
                r = sess.get(url, timeout=15)
                if r.status_code == 200 and len(r.content) > 800:
                    imgs[vk] = (Image.open(BytesIO(r.content)).convert("RGB"), url)
                break
            except Exception:
                time.sleep(1.5 * (att + 1))
        time.sleep(0.03)
    if not imgs:
        return pd.DataFrame()
    # Thread-safe digitization (protects _Y_SCALE_CACHE during initial ~8 Tesseract calls)
    with _ocr_lock:
        df_day = digitize_lamma_from_images(day_dt, imgs, force_full_day=True)
    return df_day


def main():
    done_dates = set()
    existing_df = pd.DataFrame()
    if os.path.exists(OUT_CSV):
        existing_df = pd.read_csv(OUT_CSV)
        if not existing_df.empty and "time_solare" in existing_df.columns:
            # Mark day done if it has >= 90 rows (note 24:00 belongs to next date string, so check shifted -15m date)
            dts = pd.to_datetime(existing_df["time_solare"]) - pd.Timedelta(minutes=15)
            vc = dts.dt.strftime("%Y-%m-%d").value_counts()
            done_dates = set(vc[vc >= 90].index.tolist())

    all_days = []
    cur = START_DATE
    while cur <= END_DATE:
        if cur.strftime("%Y-%m-%d") not in done_dates:
            all_days.append(cur)
        cur += timedelta(days=1)

    print(f"[Sesto 2395] Giorni da scaricare/digitalizzare: {len(all_days)} (già presenti: {len(done_dates)})", flush=True)
    if not all_days:
        print(f"[OK] Archivio già completo in {OUT_CSV} ({len(existing_df)} righe)")
        return

    t_start = time.time()
    chunks = [existing_df] if not existing_df.empty else []
    batch = []

    # Use 2 persistent HTTP Keep-Alive workers -> polite to server, zero SYN burst!
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(fetch_and_digitize_one_day, d): d for d in all_days}
        for idx, fut in enumerate(as_completed(futs), 1):
            d_df = fut.result()
            if not d_df.empty:
                if "source_url" in d_df.columns:
                    d_df = d_df.drop(columns=["source_url"])
                batch.append(d_df)
            if idx % 100 == 0 or idx == len(all_days):
                elapsed = time.time() - t_start
                rate = idx / max(elapsed, 0.1)
                rem = (len(all_days) - idx) / max(rate, 0.01)
                print(f"  [{idx}/{len(all_days)}] {rate:.1f} gg/s (ETA {rem:.0f}s)", flush=True)
                if batch:
                    chunks.extend(batch)
                    batch = []
                    merged = pd.concat(chunks, ignore_index=True)
                    merged = merged.drop_duplicates("time_solare", keep="last").sort_values("time_solare")
                    merged.to_csv(OUT_CSV, index=False)
                    chunks = [merged]

    print(f"[OK] Completato recupero storico Sesto Fiorentino (2395) in {OUT_CSV} ({len(chunks[0])} righe totali)!", flush=True)


if __name__ == "__main__":
    main()

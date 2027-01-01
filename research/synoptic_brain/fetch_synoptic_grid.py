"""
Fetcher Riproducibile Griglia Sinottica NW-Med (12 punti fissi, Open-Meteo `icon_eu`, 0 EUR)
===========================================================================================
Scarica la serie oraria completa 2025-01-01 .. 2026-12-31 in ora solare italiana (`Etc/GMT-1`)
tramite `historical-forecast-api.open-meteo.com/v1/forecast` (stesso modello e schema del live
`api.open-meteo.com/v1/forecast` per T03/T08).

Output (escluso da Git tramite `.gitignore`):
  - `data_lake/synoptic_nw_med_2025_2026.parquet` (formato long: time_solare, point_id, variabili con unita esplicite)
"""
import os
import sys
import time
import requests
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

QUARTER_CHUNKS = [
    ("2025-01-01", "2025-03-31"),
    ("2025-04-01", "2025-06-30"),
    ("2025-07-01", "2025-09-30"),
    ("2025-10-01", "2025-12-31"),
    ("2026-01-01", "2026-03-31"),
    ("2026-04-01", "2026-06-30"),
    ("2026-07-01", "2026-09-30"),
    ("2026-10-01", "2026-12-31"),
]

RENAME_MAP = {
    "pressure_msl": "mslp_hpa",
    "temperature_2m": "t2m_c",
    "wind_speed_10m": "ws10_kn",
    "wind_direction_10m": "wd10_deg",
    "wind_gusts_10m": "wg10_kn",
    "precipitation": "precip_mm",
    "cloud_cover": "cloud_pct",
    "shortwave_radiation": "rad_wm2",
    "cape": "cape_jkg",
    "wind_speed_925hPa": "ws925_kn",
    "wind_direction_925hPa": "wd925_deg",
    "temperature_925hPa": "t925_c",
    "wind_speed_850hPa": "ws850_kn",
    "wind_direction_850hPa": "wd850_deg",
    "temperature_850hPa": "t850_c",
    "geopotential_height_500hPa": "z500_m",
}

WIND_SPEED_VARS = {"wind_speed_10m", "wind_gusts_10m", "wind_speed_925hPa", "wind_speed_850hPa"}


def fetch_chunk(session: requests.Session, start_date: str, end_date: str, max_retries: int = 5) -> pd.DataFrame:
    lats = ",".join(f"{p['lat']:.2f}" for p in cfg.SYNOPTIC_GRID)
    lons = ",".join(f"{p['lon']:.2f}" for p in cfg.SYNOPTIC_GRID)
    params = {
        "latitude": lats,
        "longitude": lons,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(cfg.OPENMETEO_HOURLY_VARS),
        "models": cfg.OPENMETEO_MODEL,
        "timezone": cfg.TZ_SOLARE_STR,
    }

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(cfg.OPENMETEO_HIST_URL, params=params, timeout=60)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(f"Open-Meteo API error: {payload.get('reason')}")
            if not isinstance(payload, list) or len(payload) != len(cfg.SYNOPTIC_GRID):
                raise RuntimeError(f"Unexpected batch payload length: {type(payload)} / {len(payload) if isinstance(payload, list) else 'n/a'}")
            frames = []
            for pt, item in zip(cfg.SYNOPTIC_GRID, payload):
                h = item["hourly"]
                df = pd.DataFrame({"time_solare": pd.to_datetime(h["time"])})
                df["point_id"] = pt["id"]
                for raw_var, col_name in RENAME_MAP.items():
                    vals = pd.to_numeric(pd.Series(h.get(raw_var, [np.nan] * len(df))), errors="coerce")
                    if raw_var in WIND_SPEED_VARS:
                        vals = vals * cfg.KMH_TO_KN
                    df[col_name] = vals.astype("float32")
                frames.append(df)
            return pd.concat(frames, ignore_index=True)
        except Exception as exc:
            last_err = exc
            wait_s = min(30, 3 * attempt)
            print(f"  [WARN] chunk {start_date}..{end_date} attempt {attempt}/{max_retries} failed ({exc}); retry in {wait_s}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed chunk {start_date}..{end_date} after {max_retries} retries: {last_err}")


def fetch_all_2025_2026(force: bool = False) -> str:
    os.makedirs(cfg.DATA_LAKE_DIR, exist_ok=True)
    out_path = os.path.join(cfg.DATA_LAKE_DIR, "synoptic_nw_med_2025_2026.parquet")
    chunk_dir = os.path.join(cfg.DATA_LAKE_DIR, "synoptic_chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    if os.path.exists(out_path) and not force:
        existing = pd.read_parquet(out_path)
        print(f"[SKIP] {out_path} already exists ({len(existing):,} rows, {existing['point_id'].nunique()} pts).", flush=True)
        return out_path

    session = requests.Session()
    all_chunks = []
    t0 = time.time()
    for start_d, end_d in QUARTER_CHUNKS:
        c_path = os.path.join(chunk_dir, f"icon_eu_{start_d}_{end_d}.parquet")
        if os.path.exists(c_path) and not force:
            cdf = pd.read_parquet(c_path)
            print(f"  [CACHE] {start_d}..{end_d}: {len(cdf):,} rows", flush=True)
        else:
            tc = time.time()
            cdf = fetch_chunk(session, start_d, end_d)
            cdf.to_parquet(c_path, index=False)
            print(f"  [FETCH] {start_d}..{end_d}: {len(cdf):,} rows in {time.time() - tc:.1f}s", flush=True)
            time.sleep(1.0)
        all_chunks.append(cdf)

    full = pd.concat(all_chunks, ignore_index=True)
    full = full.drop_duplicates(["time_solare", "point_id"]).sort_values(["time_solare", "point_id"]).reset_index(drop=True)
    full.to_parquet(out_path, index=False)

    # Quality audit
    n_pts = full["point_id"].nunique()
    n_hrs = full["time_solare"].nunique()
    null_pct = (full.isna().mean() * 100.0).round(2).to_dict()
    non_zero_nulls = {k: v for k, v in null_pct.items() if v > 0}
    print(f"\n[DONE] Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
    print(f"  Grid points: {n_pts} | Unique hours: {n_hrs:,} ({full['time_solare'].min()} .. {full['time_solare'].max()})", flush=True)
    print(f"  Non-zero null %: {non_zero_nulls}", flush=True)
    return out_path


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    fetch_all_2025_2026(force=force_flag)

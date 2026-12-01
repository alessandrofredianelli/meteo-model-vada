import os
import math
import time
import json
import urllib.request
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
CACHE_DIR = os.path.join(DATA_DIR, "om_49_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ==============================================================================
# PARAMETRI ESPLICITI (GEMINI.md: Divieto di decisioni silenziose)
# ==============================================================================
LAT0, LON0 = 43.3550, 10.4280
RADII_KM = [1.5, 3.0, 6.0, 12.0, 24.0, 48.0]
ANGLES_DEG = [0, 45, 90, 135, 180, 225, 270, 315]
DIR_NAMES = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

MODEL = "meteofrance_arome_france"
TIMEZONE = "Etc/GMT-1"

VARS_RING = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "shortwave_radiation",
    "cloud_cover",
    "cape",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "wind_speed_100m",
    "wind_direction_100m",
]

VARS_UPPER = [
    "wind_speed_950hPa", "wind_direction_950hPa", "temperature_950hPa",
    "wind_speed_925hPa", "wind_direction_925hPa", "temperature_925hPa", "geopotential_height_925hPa",
    "wind_speed_850hPa", "wind_direction_850hPa", "temperature_850hPa", "geopotential_height_850hPa",
    "wind_speed_700hPa", "wind_direction_700hPa", "temperature_700hPa",
]

def build_49_grid():
    pts = [{
        "node_id": "R0_0km_C",
        "ring_idx": 0,
        "radius_km": 0.0,
        "angle_deg": -1,
        "dir_name": "C",
        "lat": LAT0,
        "lon": LON0,
    }]
    for r_idx, r_km in enumerate(RADII_KM, 1):
        for ang, dname in zip(ANGLES_DEG, DIR_NAMES):
            rad = math.radians(ang)
            dlat = (r_km * math.cos(rad)) / 111.32
            dlon = (r_km * math.sin(rad)) / (111.32 * math.cos(math.radians(LAT0)))
            pts.append({
                "node_id": f"R{r_idx}_{r_km:g}km_{dname}",
                "ring_idx": r_idx,
                "radius_km": r_km,
                "angle_deg": ang,
                "dir_name": dname,
                "lat": round(LAT0 + dlat, 4),
                "lon": round(LON0 + dlon, 4),
            })
    return pd.DataFrame(pts)

def fetch_batch(lats, lons, start_date, end_date, var_list):
    lat_str = ",".join(map(str, lats))
    lon_str = ",".join(map(str, lons))
    v_str = ",".join(var_list)
    url = (
        f"https://historical-forecast-api.open-meteo.com/v1/forecast"
        f"?latitude={lat_str}&longitude={lon_str}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly={v_str}&models={MODEL}"
        f"&timezone=Etc%2FGMT-1&wind_speed_unit=kn"
    )
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=90) as resp:
                data = json.loads(resp.read().decode())
                if isinstance(data, dict):
                    data = [data]
                return data
        except Exception as e:
            wait_s = 12 * (attempt + 1)
            print(f"  [WARN] Tentativo {attempt+1} fallito ({e}), attendo {wait_s}s per reset rate-limit...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Impossibile scaricare {start_date}..{end_date}")

def main():
    grid_df = build_49_grid()
    grid_path = os.path.join(DATA_DIR, "grid_49_vada_metadata.csv")
    grid_df.to_csv(grid_path, index=False)

    periods = [
        ("2024-04-01", "2024-07-15"),
        ("2024-07-16", "2024-10-31"),
        ("2025-04-01", "2025-07-15"),
        ("2025-07-16", "2025-10-31"),
        ("2026-04-01", "2026-07-15"),
        ("2026-07-16", "2026-10-20"),
    ]

    all_lats = grid_df["lat"].tolist()
    all_lons = grid_df["lon"].tolist()
    node_ids = grid_df["node_id"].tolist()

    # Livelli di pressione: Centro R0 + R3 (6km) + R5 (24km) + R6 (48km) -> ma facciamo Centro R0 + R4 (12km) + R6 (48km) = 17 punti
    upper_mask = grid_df["ring_idx"].isin([0, 4, 6])
    up_lats = grid_df.loc[upper_mask, "lat"].tolist()
    up_lons = grid_df.loc[upper_mask, "lon"].tolist()
    up_ids = grid_df.loc[upper_mask, "node_id"].tolist()

    frames = []
    print(f"[1/2] Download con cache per blocco ({len(periods)} blocchi)...", flush=True)
    for idx, (s_dt, e_dt) in enumerate(periods, 1):
        cache_pq = os.path.join(CACHE_DIR, f"block_{s_dt}_{e_dt}.parquet")
        if os.path.exists(cache_pq):
            df_block = pd.read_parquet(cache_pq)
            print(f"  [CACHE] Blocco {idx}/{len(periods)} ({s_dt}..{e_dt}): {len(df_block)} ore già presenti.", flush=True)
            frames.append(df_block)
            continue

        t0 = time.time()
        data_surf = fetch_batch(all_lats, all_lons, s_dt, e_dt, VARS_RING)
        time.sleep(8.0)  # Pausa tra chiamate pesanti per rispettare il bucket al minuto di Open-Meteo
        data_up = fetch_batch(up_lats, up_lons, s_dt, e_dt, VARS_UPPER)

        times = data_surf[0]["hourly"]["time"]
        df_p = pd.DataFrame({"time_solare": times})
        col_dict = {}

        suf = f"_{MODEL}"
        for loc_obj, nid in zip(data_surf, node_ids):
            hr = loc_obj["hourly"]
            for v in VARS_RING:
                k = f"{v}{suf}" if f"{v}{suf}" in hr else v
                short_v = (
                    v.replace("temperature_2m", "t2m")
                     .replace("relative_humidity_2m", "rh2m")
                     .replace("pressure_msl", "pmsl")
                     .replace("shortwave_radiation", "rad")
                     .replace("cloud_cover", "cld")
                     .replace("wind_speed_10m", "ws10")
                     .replace("wind_direction_10m", "wd10")
                     .replace("wind_gusts_10m", "gust10")
                     .replace("wind_speed_100m", "ws100")
                     .replace("wind_direction_100m", "wd100")
                )
                col_dict[f"{short_v}__{nid}"] = np.array(hr[k], dtype=np.float32)

        for loc_obj, nid in zip(data_up, up_ids):
            hr = loc_obj["hourly"]
            for v in VARS_UPPER:
                k = f"{v}{suf}" if f"{v}{suf}" in hr else v
                short_v = (
                    v.replace("wind_speed_", "ws_")
                     .replace("wind_direction_", "wd_")
                     .replace("temperature_", "t_")
                     .replace("geopotential_height_", "z_")
                )
                col_dict[f"{short_v}__{nid}"] = np.array(hr[k], dtype=np.float32)

        df_block = pd.concat([df_p, pd.DataFrame(col_dict)], axis=1)
        df_block.to_parquet(cache_pq, index=False)
        frames.append(df_block)
        print(f"  [OK] Blocco {idx}/{len(periods)} ({s_dt} -> {e_dt}): {len(df_block)} ore x {len(df_block.columns)} col in {time.time()-t0:.1f}s", flush=True)
        if idx < len(periods):
            time.sleep(10.0)

    full_df = pd.concat(frames, ignore_index=True)
    out_pq = os.path.join(DATA_DIR, "openmeteo_49pts_vada_2024_2026.parquet")
    full_df.to_parquet(out_pq, index=False)
    print(f"\n[2/2] Salvato dataset completo 49 punti ({len(full_df)} ore, {len(full_df.columns)} variabili): {out_pq}", flush=True)

if __name__ == "__main__":
    main()

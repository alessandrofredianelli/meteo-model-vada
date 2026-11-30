import os
import sys
import math
import time
import json
import argparse
import urllib.request
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
os.makedirs(DATA_DIR, exist_ok=True)

# ==============================================================================
# PARAMETRI ESPLICITI (GEMINI.md: Divieto di decisioni silenziose)
# ==============================================================================
LAT0, LON0 = 43.3550, 10.4280
TIMEZONE = "Etc/GMT-1"  # Ora solare italiana

# 7 Circonferenze concentriche (R1..R3: 8 punti ogni 45°; R4..R7: 16 punti ogni 22.5°) + Centro R0 = 89 punti
RING_SPECS = [
    (1,   2.0,  8),
    (2,   5.0,  8),
    (3,  10.0,  8),
    (4,  20.0, 16),
    (5,  40.0, 16),
    (6,  70.0, 16),
    (7, 110.0, 16),
]

DIR8  = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
DIR16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

# I 4 angoli esatti della griglia ERA5 (queue_era5.py: area [43.5, 10.25, 43.25, 10.5])
ERA5_CORNERS = [
    ("ERA5_NW_mare",  43.50, 10.25),
    ("ERA5_NE_terra", 43.50, 10.50),
    ("ERA5_SW_mare",  43.25, 10.25),
    ("ERA5_SE_vada",  43.25, 10.50),
]

BLOCKS = {
    "2024_H1": ("2024-04-01", "2024-07-15"),
    "2024_H2": ("2024-07-16", "2024-10-31"),
    "2025_H1": ("2025-04-01", "2025-07-15"),
    "2025_H2": ("2025-07-16", "2025-10-31"),
    "2026_H1": ("2026-04-01", "2026-07-15"),
    "2026_H2": ("2026-07-16", "2026-10-20"),
}

VARS_SURF = [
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

VARS_ERA5_ARCHIVE = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "surface_pressure",
    "shortwave_radiation",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "wind_speed_100m",
    "wind_direction_100m",
    "boundary_layer_height",
]

def build_concentric_grid():
    pts = [{
        "node_id": "R0_0km_C",
        "group": "concentric",
        "ring_idx": 0,
        "radius_km": 0.0,
        "angle_deg": -1.0,
        "dir_name": "C",
        "lat": LAT0,
        "lon": LON0,
    }]
    for r_idx, r_km, n_pts in RING_SPECS:
        dirs = DIR8 if n_pts == 8 else DIR16
        step_deg = 360.0 / n_pts
        for k in range(n_pts):
            ang = k * step_deg
            dname = dirs[k]
            rad = math.radians(ang)
            dlat = (r_km * math.cos(rad)) / 111.32
            dlon = (r_km * math.sin(rad)) / (111.32 * math.cos(math.radians(LAT0)))
            pts.append({
                "node_id": f"R{r_idx}_{r_km:g}km_{dname}",
                "group": "concentric",
                "ring_idx": r_idx,
                "radius_km": r_km,
                "angle_deg": ang,
                "dir_name": dname,
                "lat": round(LAT0 + dlat, 4),
                "lon": round(LON0 + dlon, 4),
            })
    for nid, lat, lon in ERA5_CORNERS:
        pts.append({
            "node_id": nid,
            "group": "era5_corner",
            "ring_idx": 99,
            "radius_km": round(math.hypot((lat - LAT0) * 111.32, (lon - LON0) * 111.32 * math.cos(math.radians(LAT0))), 1),
            "angle_deg": round((math.degrees(math.atan2((lon - LON0) * math.cos(math.radians(LAT0)), lat - LAT0)) + 360.0) % 360.0, 1),
            "dir_name": nid.split("_")[1],
            "lat": lat,
            "lon": lon,
        })
    return pd.DataFrame(pts)

def fetch_json(url):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=90) as resp:
                data = json.loads(resp.read().decode())
                if isinstance(data, dict):
                    data = [data]
                return data
        except Exception as e:
            wait_s = 10 * (attempt + 1)
            print(f"  [WARN] Tentativo {attempt+1} fallito ({e}), attendo {wait_s}s...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Download fallito per URL: {url[:120]}...")

def short_var_name(v):
    return (
        v.replace("temperature_2m", "t2m")
         .replace("relative_humidity_2m", "rh2m")
         .replace("pressure_msl", "pmsl")
         .replace("surface_pressure", "sp")
         .replace("shortwave_radiation", "rad")
         .replace("cloud_cover", "cld")
         .replace("boundary_layer_height", "blh")
         .replace("wind_speed_10m", "ws10")
         .replace("wind_direction_10m", "wd10")
         .replace("wind_gusts_10m", "gust10")
         .replace("wind_speed_100m", "ws100")
         .replace("wind_direction_100m", "wd100")
         .replace("wind_speed_", "ws_")
         .replace("wind_direction_", "wd_")
         .replace("temperature_", "t_")
         .replace("geopotential_height_", "z_")
    )

def run_nwp_concentric_block(block_key, out_dir):
    s_dt, e_dt = BLOCKS[block_key]
    grid_df = build_concentric_grid()
    grid_df.to_csv(os.path.join(out_dir, "grid_93_vada_metadata.csv"), index=False)

    all_lats = grid_df["lat"].tolist()
    all_lons = grid_df["lon"].tolist()
    all_ids  = grid_df["node_id"].tolist()

    # Dividiamo i 93 punti in 2 chunk da ~47 punti per richiesta leggera
    print(f"[NWP {block_key}] Scarico superficie + 100m su {len(grid_df)} punti (89 concentrici + 4 angoli ERA5) per {s_dt}..{e_dt}...", flush=True)
    model_ar = "meteofrance_arome_france"
    suf_ar = f"_{model_ar}"

    data_surf = []
    for c_start in range(0, len(all_lats), 47):
        c_lats = ",".join(map(str, all_lats[c_start:c_start+47]))
        c_lons = ",".join(map(str, all_lons[c_start:c_start+47]))
        v_str = ",".join(VARS_SURF)
        url = (
            f"https://historical-forecast-api.open-meteo.com/v1/forecast"
            f"?latitude={c_lats}&longitude={c_lons}"
            f"&start_date={s_dt}&end_date={e_dt}"
            f"&hourly={v_str}&models={model_ar}"
            f"&timezone=Etc%2FGMT-1&wind_speed_unit=kn"
        )
        data_surf.extend(fetch_json(url))
        time.sleep(3.0)

    # Livelli di pressione in quota (950, 925, 850, 700 hPa) su:
    # - Centro R0
    # - 8 direzioni cardinali (ogni 45°) sugli anelli R4 (20km), R5 (40km), R6 (70km), R7 (110km)
    # - I 4 angoli esatti ERA5
    up_mask = (
        (grid_df["ring_idx"] == 0) |
        (grid_df["ring_idx"] == 99) |
        (grid_df["ring_idx"].isin([4, 5, 6, 7]) & (grid_df["angle_deg"] % 45.0 == 0))
    )
    up_sub = grid_df[up_mask].reset_index(drop=True)
    print(f"[NWP {block_key}] Scarico livelli 950/925/850/700 hPa su {len(up_sub)} punti chiave (inclusi i 4 angoli ERA5)...", flush=True)

    u_lats = ",".join(map(str, up_sub["lat"].tolist()))
    u_lons = ",".join(map(str, up_sub["lon"].tolist()))
    v_up_str = ",".join(VARS_UPPER)
    url_up = (
        f"https://historical-forecast-api.open-meteo.com/v1/forecast"
        f"?latitude={u_lats}&longitude={u_lons}"
        f"&start_date={s_dt}&end_date={e_dt}"
        f"&hourly={v_up_str}&models={model_ar}"
        f"&timezone=Etc%2FGMT-1&wind_speed_unit=kn"
    )
    data_up = fetch_json(url_up)

    times = data_surf[0]["hourly"]["time"]
    col_dict = {}
    for loc_obj, nid in zip(data_surf, all_ids):
        hr = loc_obj["hourly"]
        for v in VARS_SURF:
            k = f"{v}{suf_ar}" if f"{v}{suf_ar}" in hr else v
            col_dict[f"{short_var_name(v)}__{nid}"] = np.array(hr[k], dtype=np.float32)

    for loc_obj, nid in zip(data_up, up_sub["node_id"].tolist()):
        hr = loc_obj["hourly"]
        for v in VARS_UPPER:
            k = f"{v}{suf_ar}" if f"{v}{suf_ar}" in hr else v
            col_dict[f"{short_var_name(v)}__{nid}"] = np.array(hr[k], dtype=np.float32)

    out_df = pd.concat([pd.DataFrame({"time_solare": times}), pd.DataFrame(col_dict)], axis=1)
    out_pq = os.path.join(out_dir, f"om_concentric_{block_key}.parquet")
    out_df.to_parquet(out_pq, index=False)
    print(f"[OK] Salvato {out_pq} ({len(out_df)} ore x {len(out_df.columns)} colonne)", flush=True)

def run_era5_corners_worker(out_dir):
    """
    Worker dedicato ai 4 angoli ERA5 + Centro Vada (5 punti totali):
    Scarica per tutto 2024-2026:
      1. NWP AROME (meteofrance_arome_france) superficie + 100m + 950/925/850/700 hPa
      2. NWP ICON-2I (italia_meteo_arpae_icon_2i) superficie + 925/850/700 hPa
      3. Rianalisi ERA5 / Archive (archive-api.open-meteo.com/v1/era5) superficie + 100m + BLH
    """
    pts = [("R0_0km_C", LAT0, LON0)] + ERA5_CORNERS
    lats_str = ",".join(str(p[1]) for p in pts)
    lons_str = ",".join(str(p[2]) for p in pts)
    nids = [p[0] for p in pts]

    nwp_vars = VARS_SURF + VARS_UPPER
    nwp_models = "meteofrance_arome_france,italia_meteo_arpae_icon_2i"

    nwp_frames = []
    era_frames = []

    for b_key, (s_dt, e_dt) in BLOCKS.items():
        print(f"[ERA5_CORNERS {b_key}] Scarico NWP (AROME + ICON-2I) sui 4 angoli ERA5 + Vada ({s_dt}..{e_dt})...", flush=True)
        url_nwp = (
            f"https://historical-forecast-api.open-meteo.com/v1/forecast"
            f"?latitude={lats_str}&longitude={lons_str}"
            f"&start_date={s_dt}&end_date={e_dt}"
            f"&hourly={','.join(nwp_vars)}&models={nwp_models}"
            f"&timezone=Etc%2FGMT-1&wind_speed_unit=kn"
        )
        d_nwp = fetch_json(url_nwp)
        times = d_nwp[0]["hourly"]["time"]
        c_dict = {}
        for loc_obj, nid in zip(d_nwp, nids):
            hr = loc_obj["hourly"]
            for m_tag, m_suf in [("AR25", "meteofrance_arome_france"), ("ICON", "italia_meteo_arpae_icon_2i")]:
                for v in nwp_vars:
                    k = f"{v}_{m_suf}"
                    if k in hr:
                        arr = pd.to_numeric(pd.Series(hr[k]), errors="coerce").values.astype(np.float32)
                        c_dict[f"{m_tag}_{short_var_name(v)}__{nid}"] = arr
        nwp_frames.append(pd.concat([pd.DataFrame({"time_solare": times}), pd.DataFrame(c_dict)], axis=1))
        time.sleep(2.0)

        print(f"[ERA5_CORNERS {b_key}] Scarico Rianalisi ERA5 (archive-api) sui 4 angoli ERA5 + Vada ({s_dt}..{e_dt})...", flush=True)
        url_era = (
            f"https://archive-api.open-meteo.com/v1/era5"
            f"?latitude={lats_str}&longitude={lons_str}"
            f"&start_date={s_dt}&end_date={e_dt}"
            f"&hourly={','.join(VARS_ERA5_ARCHIVE)}"
            f"&timezone=Etc%2FGMT-1&wind_speed_unit=kn"
        )
        d_era = fetch_json(url_era)
        t_era = d_era[0]["hourly"]["time"]
        e_dict = {}
        for loc_obj, nid in zip(d_era, nids):
            hr = loc_obj["hourly"]
            for v in VARS_ERA5_ARCHIVE:
                if v in hr:
                    arr = pd.to_numeric(pd.Series(hr[v]), errors="coerce").values.astype(np.float32)
                    e_dict[f"ERA5_{short_var_name(v)}__{nid}"] = arr
        era_frames.append(pd.concat([pd.DataFrame({"time_solare": t_era}), pd.DataFrame(e_dict)], axis=1))
        time.sleep(2.0)

    df_nwp_all = pd.concat(nwp_frames, ignore_index=True)
    df_era_all = pd.concat(era_frames, ignore_index=True)
    df_merged = pd.merge(df_nwp_all, df_era_all, on="time_solare", how="outer").sort_values("time_solare").reset_index(drop=True)

    out_pq = os.path.join(out_dir, "om_era5_corners_comparison_2024_2026.parquet")
    df_merged.to_parquet(out_pq, index=False)
    print(f"[OK] Salvato confronto 4 angoli ERA5 vs NWP ({len(df_merged)} ore x {len(df_merged.columns)} col): {out_pq}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help="2024_H1..2026_H2 oppure ERA5_CORNERS")
    parser.add_argument("--out-dir", default=DATA_DIR)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.task == "ERA5_CORNERS":
        run_era5_corners_worker(args.out_dir)
    elif args.task in BLOCKS:
        run_nwp_concentric_block(args.task, args.out_dir)
    else:
        raise ValueError(f"Task sconosciuto: {args.task}")

#!/usr/bin/env python3
"""
Scarica una griglia 3D ad alta risoluzione (ICON-2I 2.2 km) sulla fascia costiera toscana
Pisa -> Follonica (~20 km mare + ~40 km entroterra) da Open-Meteo Historical Forecast
per una singola giornata in ora solare italiana (Etc/GMT-1).

Zero dipendenze esterne (solo libreria standard Python) per esecuzione rapida su PC o GitHub Actions.
"""
import argparse
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request

# ==============================================================================
# PARAMETRI ESPLICITI (GEMINI.md: Divieto di decisioni silenziose)
# ==============================================================================
DEFAULT_DATE = "2026-06-22"
DEFAULT_MODEL = "italia_meteo_arpae_icon_2i"
TIMEZONE = "Etc/GMT-1"  # Ora solare italiana (MAI UTC o CEST)
HOUR_START = 6
HOUR_END = 20

# Fascia costiera Pisa -> Follonica (~20 km mare + ~40 km entroterra)
LAT_MIN = 42.90
LAT_MAX = 43.75
LON_MIN = 10.10
LON_MAX = 11.00
N_LAT = 14  # passo ~0.065 deg (~7.2 km N-S)
N_LON = 15  # passo ~0.064 deg (~5.2 km E-W) -> 210 punti totali

BATCH_SIZE = 35  # 6 richieste totali (leggere per Open-Meteo)

PRESSURE_LEVELS = [975, 950, 925, 850, 700]

SURF_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "wind_speed_100m",
    "wind_direction_100m",
    "wind_speed_80m",
    "wind_direction_80m",
]


def build_hourly_vars():
    v = list(SURF_VARS)
    for p in PRESSURE_LEVELS:
        v.extend([
            f"temperature_{p}hPa",
            f"wind_speed_{p}hPa",
            f"wind_direction_{p}hPa",
            f"geopotential_height_{p}hPa",
        ])
    return v


def linspace(a, b, n):
    if n <= 1:
        return [round(a, 4)]
    step = (b - a) / (n - 1)
    return [round(a + i * step, 4) for i in range(n)]


def fetch_json_with_retry(url, max_attempts=6):
    for attempt in range(max_attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "meteo-model-vada/3d-viewer"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, list) else [data]
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "ignore")[:250]
            except Exception:
                pass
            wait_s = 8 * (attempt + 1)
            print(f"  [WARN] HTTP {e.code} tentativo {attempt+1}/{max_attempts}: {body} -> attendo {wait_s}s", flush=True)
            time.sleep(wait_s)
        except Exception as e:
            wait_s = 8 * (attempt + 1)
            print(f"  [WARN] Errore tentativo {attempt+1}/{max_attempts}: {e} -> attendo {wait_s}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Download fallito dopo {max_attempts} tentativi: {url[:140]}...")


def round_or_none(val, ndigits=2):
    if val is None:
        return None
    try:
        fv = float(val)
        if math.isnan(fv) or math.isinf(fv):
            return None
        return round(fv, ndigits)
    except Exception:
        return None


def get_series(hourly_dict, var_name, model_name):
    if var_name in hourly_dict:
        return hourly_dict[var_name]
    suffixed = f"{var_name}_{model_name}"
    if suffixed in hourly_dict:
        return hourly_dict[suffixed]
    return None


def main():
    parser = argparse.ArgumentParser(description="Fetch ICON-2I 3D grid (Pisa -> Follonica) from Open-Meteo")
    parser.add_argument("--date", default=DEFAULT_DATE, help="Data YYYY-MM-DD (default: 2026-06-22)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Modello Open-Meteo (default: italia_meteo_arpae_icon_2i)")
    parser.add_argument("--out-dir", default="data_lake/toscana_3d", help="Cartella di output")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    lats = linspace(LAT_MIN, LAT_MAX, N_LAT)
    lons = linspace(LON_MIN, LON_MAX, N_LON)

    # Griglia row-major: lat crescente (Sud -> Nord), lon crescente (Ovest -> Est)
    grid_pts = [(lat, lon) for lat in lats for lon in lons]
    hourly_vars = build_hourly_vars()
    vars_param = ",".join(hourly_vars)
    tz_encoded = urllib.parse.quote(TIMEZONE, safe="")

    print(
        f"[ICON-2I 3D] Scarico {args.model} per {args.date} ({HOUR_START:02d}:00-{HOUR_END:02d}:00 {TIMEZONE}) "
        f"su {N_LAT}x{N_LON} = {len(grid_pts)} punti...",
        flush=True,
    )

    raw_locations = []
    for start in range(0, len(grid_pts), BATCH_SIZE):
        chunk = grid_pts[start : start + BATCH_SIZE]
        lat_str = ",".join(str(p[0]) for p in chunk)
        lon_str = ",".join(str(p[1]) for p in chunk)
        url = (
            "https://historical-forecast-api.open-meteo.com/v1/forecast"
            f"?latitude={lat_str}&longitude={lon_str}"
            f"&start_date={args.date}&end_date={args.date}"
            f"&hourly={vars_param}&models={args.model}"
            f"&timezone={tz_encoded}&wind_speed_unit=kn"
        )
        batch_idx = start // BATCH_SIZE + 1
        n_batches = (len(grid_pts) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"  Batch {batch_idx}/{n_batches} ({len(chunk)} punti)...", flush=True)
        raw_locations.extend(fetch_json_with_retry(url))
        if batch_idx < n_batches:
            time.sleep(1.5)

    if len(raw_locations) != len(grid_pts):
        raise RuntimeError(f"Attesi {len(grid_pts)} punti, ricevuti {len(raw_locations)}")

    all_times = raw_locations[0]["hourly"]["time"]
    keep_idx = []
    keep_times = []
    for idx, ts in enumerate(all_times):
        hh = int(ts[11:13])
        if HOUR_START <= hh <= HOUR_END:
            keep_idx.append(idx)
            keep_times.append(ts)

    elevations = [round_or_none(loc.get("elevation"), 1) for loc in raw_locations]

    # Controlla quali variabili hanno valori validi
    def extract_grid(var_name, ndigits=2):
        # shape: [n_times][n_points]
        out = [[] for _ in keep_idx]
        valid_count = 0
        for loc in raw_locations:
            hr = loc["hourly"]
            s = get_series(hr, var_name, args.model)
            for t_pos, src_i in enumerate(keep_idx):
                v = round_or_none(s[src_i], ndigits) if (s is not None and src_i < len(s)) else None
                if v is not None:
                    valid_count += 1
                out[t_pos].append(v)
        return out, valid_count

    layers = []

    # Layer 0: Suolo (2m T / 10m Vento)
    t2m, c_t2m = extract_grid("temperature_2m", 2)
    ws10, c_ws10 = extract_grid("wind_speed_10m", 1)
    wd10, _ = extract_grid("wind_direction_10m", 0)
    gust10, _ = extract_grid("wind_gusts_10m", 1)
    pmsl, _ = extract_grid("pressure_msl", 2)
    rh2m, _ = extract_grid("relative_humidity_2m", 0)
    cld, _ = extract_grid("cloud_cover", 0)
    print(f"  Suolo 2m/10m: T2m={c_t2m}, WS10m={c_ws10} valori validi", flush=True)
    layers.append({
        "id": "surface",
        "label": "Suolo (2m / 10m)",
        "alt_m": 10,
        "p_hpa": 1013,
        "t": t2m,
        "ws": ws10,
        "wd": wd10,
        "gust": gust10,
        "pmsl": pmsl,
        "rh": rh2m,
        "cld": cld,
    })

    # Layer basso strato limite: 100m oppure 80m (se disponibile)
    ws_low, c_ws100 = extract_grid("wind_speed_100m", 1)
    wd_low, _ = extract_grid("wind_direction_100m", 0)
    low_alt = 100
    if c_ws100 == 0:
        ws_low, c_ws80 = extract_grid("wind_speed_80m", 1)
        wd_low, _ = extract_grid("wind_direction_80m", 0)
        if c_ws80 > 0:
            low_alt = 80
            c_ws100 = c_ws80
    print(f"  Strato limite {low_alt}m: WS={c_ws100} valori validi", flush=True)

    # Livelli isobarici
    pressure_layers = []
    for p in PRESSURE_LEVELS:
        tp, ct = extract_grid(f"temperature_{p}hPa", 2)
        wsp, cw = extract_grid(f"wind_speed_{p}hPa", 1)
        wdp, _ = extract_grid(f"wind_direction_{p}hPa", 0)
        zp, cz = extract_grid(f"geopotential_height_{p}hPa", 0)
        print(f"  {p} hPa: T={ct}, WS={cw}, Z={cz} valori validi", flush=True)
        if ct > 0 or cw > 0:
            # Stima quota media del livello
            z_vals = [v for row in zp for v in row if v is not None]
            alt_est = int(round(sum(z_vals) / len(z_vals))) if z_vals else {
                975: 320, 950: 550, 925: 800, 850: 1520, 700: 3120
            }[p]
            pressure_layers.append({
                "id": f"{p}hPa",
                "label": f"{p} hPa (~{alt_est} m)",
                "alt_m": alt_est,
                "p_hpa": p,
                "t": tp,
                "ws": wsp,
                "wd": wdp,
                "z": zp if cz > 0 else None,
            })

    # Se abbiamo vento a 80/100m, aggiungiamo il layer basso con T interpolata linearmente tra suolo e primo livello isobarico
    if c_ws100 > 0 and pressure_layers:
        first_p = pressure_layers[0]
        frac = min(0.5, low_alt / max(first_p["alt_m"], 200))
        t_low = []
        for ti in range(len(keep_times)):
            row = []
            for pi in range(len(grid_pts)):
                t0 = t2m[ti][pi]
                t1 = first_p["t"][ti][pi]
                if t0 is not None and t1 is not None:
                    row.append(round(t0 + frac * (t1 - t0), 2))
                else:
                    row.append(t0)
            t_low.append(row)
        layers.append({
            "id": f"{low_alt}m",
            "label": f"{low_alt} m (PBL basso)",
            "alt_m": low_alt,
            "p_hpa": round(1013 - low_alt * 0.115),
            "t": t_low,
            "t_interpolated": True,
            "ws": ws_low,
            "wd": wd_low,
        })

    layers.extend(pressure_layers)

    payload = {
        "meta": {
            "date": args.date,
            "model": args.model,
            "timezone": TIMEZONE,
            "lat_min": LAT_MIN,
            "lat_max": LAT_MAX,
            "lon_min": LON_MIN,
            "lon_max": LON_MAX,
            "n_lat": N_LAT,
            "n_lon": N_LON,
            "lats": lats,
            "lons": lons,
            "elevations_m": elevations,
            "times": keep_times,
        },
        "layers": layers,
    }

    out_path = os.path.join(args.out_dir, f"icon2i_toscana_3d_{args.date}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"[OK] Salvato {out_path} ({size_kb:.1f} KB, {len(layers)} livelli, {len(keep_times)} ore)", flush=True)


if __name__ == "__main__":
    main()

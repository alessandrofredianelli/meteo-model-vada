import json
import os
import tempfile
import time
from datetime import datetime, timedelta
import pandas as pd
import requests

API_BASE_URL = "https://api.meteonetwork.it/v3"
USER_AGENT = "MeteoModelVada/1.0 (https://github.com/alessandrofredianelli/meteo-model-vada)"
CACHE_FILE = os.path.join(tempfile.gettempdir(), "vada_mnw_sentinels_cache.json")
CACHE_TTL_SEC = 840       # 14 minuti: protegge il limite 5 req/min anche su riavvii multi-tab
STALE_FALLBACK_SEC = 3600 # Mantiene l'ultima lettura valida fino a 60 min in caso di 429

# ==============================================================================
# SENTINELLE MESOSCALA ESPLICITE (4 chiamate ogni 15 min -> < 5 req/min STANDARD)
# ==============================================================================
SENTINEL_STATIONS = [
    {
        "code": "tsc275",
        "role": "Costa Locale (5.8 km NNE)",
        "short": "Rosignano Solvay",
    },
    {
        "code": "tsc265",
        "role": "Sentinella NW/NE (13.9 km NNW)",
        "short": "Livorno Calignaia",
    },
    {
        "code": "tsc026",
        "role": "Polo Termico Interno (33.7 km NNE)",
        "short": "Ponsacco (Valdera)",
    },
    {
        "code": "tsc201",
        "role": "Sentinella Mare Aperto (62.7 km WSW)",
        "short": "Isola di Capraia",
    },
]


def _to_float(val):
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _load_disk_cache() -> dict:
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_disk_cache(cache_obj: dict) -> None:
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump(cache_obj, f)
    except Exception:
        pass


def _parse_station_record(rec: dict, meta: dict) -> dict:
    # Regola GEMINI.md: sempre ora solare italiana Etc/GMT-1 (UTC + 1h), mai CEST
    utc_str = rec.get("observation_time_utc")
    dt_solare_iso = None
    ora_solare_str = "N/D"
    if utc_str:
        try:
            dt_utc = datetime.strptime(utc_str, "%Y-%m-%d %H:%M:%S")
            dt_solare = dt_utc + timedelta(hours=1)
            dt_solare_iso = dt_solare.strftime("%Y-%m-%d %H:%M:%S")
            ora_solare_str = dt_solare.strftime("%H:%M")
        except ValueError:
            pass

    ws_kmh = _to_float(rec.get("wind_speed"))
    gust_kmh = _to_float(rec.get("wind_gust"))
    ws_kn = round(ws_kmh / 1.852, 2) if ws_kmh is not None else None
    gust_kn = round(gust_kmh / 1.852, 2) if gust_kmh is not None else None

    return {
        "code": meta["code"],
        "Stazione": meta["short"],
        "Ruolo": meta["role"],
        "time_solare_iso": dt_solare_iso,
        "Ora Solare": ora_solare_str,
        "ws_kmh": ws_kmh,
        "ws_kn": ws_kn,
        "gust_kmh": gust_kmh,
        "gust_kn": gust_kn,
        "wd_deg": _to_float(rec.get("wind_direction_degree")),
        "wd_card": rec.get("wind_direction") or "N/D",
        "temp_c": _to_float(rec.get("temperature")),
        "rh_pct": _to_float(rec.get("rh")),
        "smlp_hpa": _to_float(rec.get("smlp")),
        "rad_wm2": _to_float(rec.get("rad")),
    }


def fetch_meteonetwork_sentinels(token: str, stations: list[dict] | None = None) -> tuple[pd.DataFrame, str | None]:
    """
    Interroga sequenzialmente (<= 1 req/s, max 4 stazioni) l'endpoint ufficiale
    GET /v3/data-realtime/{station_code} di MeteoNetwork con protezione cache su disco.
    Converte rigorosamente `observation_time_utc` in ora solare italiana `Etc/GMT-1` (UTC + 1h).
    """
    clean_tok = (token or "").strip()
    if clean_tok.lower().startswith("bearer "):
        clean_tok = clean_tok[7:].strip()
    if not clean_tok:
        return pd.DataFrame(), None

    st_list = stations or SENTINEL_STATIONS
    now_ts = time.time()
    disk_cache = _load_disk_cache()
    cached_by_code = disk_cache.get("stations", {})

    headers = {
        "Authorization": f"Bearer {clean_tok}",
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }

    rows = []
    warn_msg = None
    made_http_call = False
    hit_429 = False

    for meta in st_list:
        code = meta["code"]
        entry = cached_by_code.get(code)
        if entry and (now_ts - entry.get("fetched_ts", 0)) < CACHE_TTL_SEC:
            rows.append(entry["row"])
            continue

        if hit_429:
            if entry and (now_ts - entry.get("fetched_ts", 0)) < STALE_FALLBACK_SEC:
                rows.append(entry["row"])
            continue

        if made_http_call:
            time.sleep(3.5)  # Policy MeteoNetwork: < 5 req/min senza burst
        made_http_call = True

        resp = None
        for attempt in range(2):
            try:
                resp = requests.get(
                    f"{API_BASE_URL}/data-realtime/{code}",
                    headers=headers,
                    timeout=12,
                )
            except Exception as exc:
                warn_msg = f"Errore connessione MeteoNetwork ({code}): {exc}"
                resp = None
                break

            if resp.status_code == 429 and attempt == 0:
                retry_after = min(25.0, max(16.0, float(resp.headers.get("Retry-After", 16) or 16)))
                time.sleep(retry_after)
                continue
            break

        if resp is None:
            if entry and (now_ts - entry.get("fetched_ts", 0)) < STALE_FALLBACK_SEC:
                rows.append(entry["row"])
            continue

        if resp.status_code == 429:
            hit_429 = True
            warn_msg = "Limite richieste MeteoNetwork (5 req/min) temporaneamente attivo: usate letture in cache ove presenti."
            if entry and (now_ts - entry.get("fetched_ts", 0)) < STALE_FALLBACK_SEC:
                rows.append(entry["row"])
            continue

        if resp.status_code != 200 or not resp.text.strip():
            if entry and (now_ts - entry.get("fetched_ts", 0)) < STALE_FALLBACK_SEC:
                rows.append(entry["row"])
            continue

        payload = resp.json()
        rec = None
        if isinstance(payload, list) and len(payload) > 0 and isinstance(payload[0], dict):
            rec = payload[0]
        elif isinstance(payload, dict) and payload.get("station_code"):
            rec = payload
        if not rec:
            continue

        parsed = _parse_station_record(rec, meta)
        cached_by_code[code] = {"fetched_ts": time.time(), "row": parsed}
        rows.append(parsed)

    if made_http_call:
        _save_disk_cache({"stations": cached_by_code})

    out_df = pd.DataFrame(rows)
    if not out_df.empty and "time_solare_iso" in out_df.columns:
        out_df["time_solare_dt"] = pd.to_datetime(out_df["time_solare_iso"], errors="coerce")
    return out_df, warn_msg


def compute_mesoscale_diagnostics(df_mnw: pd.DataFrame) -> dict:
    """
    Calcola gli indicatori fisici mesoscala in tempo reale dalle sentinelle MeteoNetwork:
    - ΔT Terra-Mare (°C): Ponsacco Valdera (tsc026) - Capraia/Costa (tsc201 o tsc275)
    - ΔP Interno-Costa (hPa): P_MSL Ponsacco (tsc026) - P_MSL Costa (tsc265 o tsc275)
    """
    if df_mnw is None or df_mnw.empty:
        return {}

    by_code = {r["code"]: r for _, r in df_mnw.iterrows()}
    out = {}

    if "tsc275" in by_code and pd.notna(by_code["tsc275"].get("temp_c")):
        out["local_temp_c"] = float(by_code["tsc275"]["temp_c"])

    t_inland = by_code.get("tsc026", {}).get("temp_c")
    t_sea = by_code.get("tsc201", {}).get("temp_c")
    sea_ref = "Capraia"
    if pd.isna(t_sea):
        t_sea = by_code.get("tsc275", {}).get("temp_c")
        sea_ref = "Rosignano"
    if pd.notna(t_inland) and pd.notna(t_sea):
        dt_val = round(float(t_inland) - float(t_sea), 1)
        out["delta_t_c"] = dt_val
        out["delta_t_ref"] = f"Valdera − {sea_ref}"
        if dt_val >= 3.5:
            out["delta_t_regime"] = "Forte richiamo termico (brezza attiva)"
        elif dt_val >= 1.5:
            out["delta_t_regime"] = "Gradiente termico moderato"
        else:
            out["delta_t_regime"] = "Assenza pompaggio termico"

    p_inland = by_code.get("tsc026", {}).get("smlp_hpa")
    p_coast = by_code.get("tsc265", {}).get("smlp_hpa")
    coast_ref = "Livorno"
    if pd.isna(p_coast):
        p_coast = by_code.get("tsc275", {}).get("smlp_hpa")
        coast_ref = "Rosignano"
    if pd.notna(p_inland) and pd.notna(p_coast):
        dp_val = round(float(p_inland) - float(p_coast), 1)
        out["delta_p_hpa"] = dp_val
        out["delta_p_ref"] = f"Valdera − {coast_ref}"
        if dp_val >= 1.0:
            out["delta_p_regime"] = "Spinta da terra (Tramontana / Grecale)"
        elif dp_val <= -0.8:
            out["delta_p_regime"] = "Cavo termico interno (richiamo dal mare)"
        else:
            out["delta_p_regime"] = "Gradiente barico neutro"

    return out

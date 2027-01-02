"""
Fetcher Riproducibile & Audit Open-Meteo per Ablazione T03b (ICON-EU 17pt + ECMWF IFS 0.25)
===========================================================================================
Funzionalita:
  1. Pre-flight probe a basso costo (<5 weighted calls) su `historical-forecast-api.open-meteo.com`
     (2025 e 2026) e `api.open-meteo.com/v1/forecast` (live) per verificare:
     - variabili non-null di `ecmwf_ifs025` (es. disponibilita 925/850/500 hPa, CAPE, radiazione);
     - passo temporale nativo (1h vs 3h) di `ecmwf_ifs025`;
     - supporto batch multi-modello (`models=icon_eu,ecmwf_ifs025`) in 1 chiamata HTTP;
     - quota residua reale `X-RateLimit-Remaining`.
  2. Download ottimizzato con caching per trimestre in `data_lake/ablation_chunks/`:
     - Pass 1 (`icon_eu` 17pt = 12 base + 5 esterni): genera sia
       `data_lake/synoptic_nw_med_2025_2026.parquet` (12pt esatto per T02/T03) sia
       `data_lake/synoptic_ext5_icon_eu_2025_2026.parquet` (5pt esterni) in 1 solo pass!
     - Pass 2 (`ecmwf_ifs025` 17pt, solo variabili non-null confermate dal probe): genera
       `data_lake/synoptic_ecmwf_ifs025_17pt_2025_2026.parquet`.
  3. Benchmark live latenza, payload KB e costo weighted API calls su `api.open-meteo.com/v1/forecast`
     per tutte le configurazioni (12pt ICON, 16pt ICON, 12pt ICON+ECMWF, 16pt ICON+ECMWF).

Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`).
"""
from __future__ import annotations

import os
import sys
import json
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import config as t02_cfg
import fetch_synoptic_grid as base_fetch
import ablation_config as acfg

BASE12_IDS = {p["id"] for p in t02_cfg.SYNOPTIC_GRID}
EXT5_IDS = {p["id"] for p in acfg.EXTERNAL_CANDIDATE_POINTS}


def check_openmeteo_rate_limit(session: requests.Session | None = None) -> dict[str, Any]:
    """Check current Open-Meteo API availability & rate limit headers with 1 minimal call."""
    s = session or requests.Session()
    url = t02_cfg.OPENMETEO_LIVE_URL
    params = {
        "latitude": 43.35, "longitude": 10.45,
        "hourly": "pressure_msl", "forecast_days": 1,
        "models": "icon_eu", "timezone": t02_cfg.TZ_SOLARE_STR,
    }
    r = s.get(url, params=params, timeout=20)
    return {
        "status_code": r.status_code,
        "limit": r.headers.get("X-RateLimit-Limit"),
        "remaining": r.headers.get("X-RateLimit-Remaining"),
        "reset_epoch": r.headers.get("X-RateLimit-Reset"),
        "retry_after_s": r.headers.get("Retry-After"),
        "ok": r.status_code == 200,
    }


def probe_ecmwf_availability(session: requests.Session) -> dict[str, Any]:
    """
    Audit exact non-null variable availability, temporal cadence, and live parity
    for `ecmwf_ifs025` on Open-Meteo (historical 2025, historical 2026, live forecast).
    """
    vars_list = acfg.ECMWF_CANDIDATE_VARS
    probes = [
        ("hist_2025_jan", t02_cfg.OPENMETEO_HIST_URL,
         {"start_date": "2025-01-15", "end_date": "2025-01-17", "models": acfg.ECMWF_MODEL}),
        ("hist_2025_jul", t02_cfg.OPENMETEO_HIST_URL,
         {"start_date": "2025-07-15", "end_date": "2025-07-17", "models": acfg.ECMWF_MODEL}),
        ("hist_2026_jun", t02_cfg.OPENMETEO_HIST_URL,
         {"start_date": "2026-06-20", "end_date": "2026-06-22", "models": acfg.ECMWF_MODEL}),
        ("hist_2026_dec", t02_cfg.OPENMETEO_HIST_URL,
         {"start_date": "2026-12-29", "end_date": "2026-12-31", "models": acfg.ECMWF_MODEL}),
        ("live_forecast", t02_cfg.OPENMETEO_LIVE_URL,
         {"forecast_days": 2, "models": acfg.ECMWF_MODEL}),
    ]
    report: dict[str, Any] = {"model": acfg.ECMWF_MODEL, "probes": {}}
    non_null_intersection = set(vars_list)

    for tag, url, extra in probes:
        params = {
            "latitude": 43.35, "longitude": 10.45,
            "hourly": ",".join(vars_list),
            "timezone": t02_cfg.TZ_SOLARE_STR,
            **extra,
        }
        t0 = time.perf_counter()
        r = session.get(url, params=params, timeout=30)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if r.status_code != 200:
            raise RuntimeError(f"Probe {tag} failed HTTP {r.status_code}: {r.text[:200]}")
        j = r.json()
        h = j["hourly"]
        n = len(h["time"])
        var_cov = {}
        for v in vars_list:
            arr = h.get(v, [])
            nn = sum(x is not None for x in arr)
            cov = round(nn / max(n, 1) * 100.0, 1)
            # Detect 3-hourly cadence vs native 1h by inspecting non-null index stride
            nn_idx = [i for i, x in enumerate(arr) if x is not None]
            diffs = sorted(set(np.diff(nn_idx).tolist())) if len(nn_idx) >= 2 else []
            var_cov[v] = {"non_null_pct": cov, "nn": nn, "n": n, "strides": diffs[:4]}
            if cov < 25.0:
                non_null_intersection.discard(v)
        report["probes"][tag] = {
            "latency_ms": ms,
            "n_hours": n,
            "rate_remaining": r.headers.get("X-RateLimit-Remaining"),
            "var_coverage": var_cov,
        }
        time.sleep(0.3)

    # Preserve canonical variable order
    available_vars = [v for v in vars_list if v in non_null_intersection]
    dropped_vars = [v for v in vars_list if v not in non_null_intersection]
    report["available_vars_all_periods"] = available_vars
    report["dropped_vars"] = dropped_vars
    return report


def _fetch_grid_chunk(
    session: requests.Session,
    grid_points: list[dict[str, Any]],
    model: str,
    hourly_vars: list[str],
    start_date: str,
    end_date: str,
    max_retries: int = 5,
) -> pd.DataFrame:
    lats = ",".join(f"{p['lat']:.2f}" for p in grid_points)
    lons = ",".join(f"{p['lon']:.2f}" for p in grid_points)
    params = {
        "latitude": lats,
        "longitude": lons,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(hourly_vars),
        "models": model,
        "timezone": t02_cfg.TZ_SOLARE_STR,
    }
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(t02_cfg.OPENMETEO_HIST_URL, params=params, timeout=90)
            if resp.status_code == 429:
                ra_raw = resp.headers.get("Retry-After", "30")
                txt = resp.text[:160]
                if "Daily API" in txt:
                    raise RuntimeError(f"HTTP 429 Daily Limit (Retry-After={ra_raw}s): {txt}")
                wait_s = min(75, max(5, int(float(ra_raw)) + 2))
                print(f"  [RATE] {model} {start_date}..{end_date} minutely limit (Retry-After={ra_raw}s); sleeping {wait_s}s", flush=True)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(f"Open-Meteo API error: {payload.get('reason')}")
            if not isinstance(payload, list) or len(payload) != len(grid_points):
                raise RuntimeError(f"Unexpected batch payload length for {model}: {type(payload)}")

            frames = []
            for pt, item in zip(grid_points, payload):
                h = item["hourly"]
                df = pd.DataFrame({"time_solare": pd.to_datetime(h["time"])})
                df["point_id"] = pt["id"]
                for raw_var in hourly_vars:
                    col_name = base_fetch.RENAME_MAP[raw_var]
                    vals = pd.to_numeric(pd.Series(h.get(raw_var, [np.nan] * len(df))), errors="coerce")
                    if raw_var in base_fetch.WIND_SPEED_VARS:
                        vals = vals * t02_cfg.KMH_TO_KN
                    df[col_name] = vals.astype("float32")
                frames.append(df)
            return pd.concat(frames, ignore_index=True)
        except Exception as exc:
            last_err = exc
            if "Daily Limit" in str(exc):
                raise
            wait_s = min(30, 3 * attempt)
            print(f"  [WARN] {model} {start_date}..{end_date} attempt {attempt}/{max_retries}: {exc}; retry {wait_s}s", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed {model} {start_date}..{end_date}: {last_err}")


def fetch_icon_eu_17pt(session: requests.Session, force: bool = False) -> tuple[str, str]:
    """
    Fetch ICON-EU 2025-2026 across all 17 points (12 base + 5 external candidates).
    If base 12pt already exists, fetches ONLY the 5 external points to save API quota!
    """
    os.makedirs(acfg.DATA_LAKE_DIR, exist_ok=True)
    chunk_dir = os.path.join(acfg.DATA_LAKE_DIR, "ablation_chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    has_base12 = os.path.exists(acfg.ICON_BASE12_PARQUET) and not force
    has_ext5 = os.path.exists(acfg.ICON_EXT5_PARQUET) and not force

    if has_base12 and has_ext5:
        print(f"[SKIP] ICON-EU 12pt and ext5 parquets already present.", flush=True)
        return acfg.ICON_BASE12_PARQUET, acfg.ICON_EXT5_PARQUET

    target_grid = acfg.EXTERNAL_CANDIDATE_POINTS if has_base12 else acfg.ALL_17_GRID
    tag = "icon_eu_ext5" if has_base12 else "icon_eu_17pt"
    print(f"[FETCH ICON-EU] Downloading {len(target_grid)} points ({tag}) in 8 quarterly chunks...", flush=True)

    chunks = []
    for sd, ed in base_fetch.QUARTER_CHUNKS:
        cp = os.path.join(chunk_dir, f"{tag}_{sd}_{ed}.parquet")
        if os.path.exists(cp) and not force:
            cdf = pd.read_parquet(cp)
            print(f"  [CACHE] {tag} {sd}..{ed}: {len(cdf):,} rows", flush=True)
        else:
            tc = time.time()
            cdf = _fetch_grid_chunk(session, target_grid, t02_cfg.OPENMETEO_MODEL, t02_cfg.OPENMETEO_HOURLY_VARS, sd, ed)
            cdf.to_parquet(cp, index=False)
            print(f"  [FETCH] {tag} {sd}..{ed}: {len(cdf):,} rows in {time.time()-tc:.1f}s", flush=True)
            time.sleep(0.8)
        chunks.append(cdf)

    full = pd.concat(chunks, ignore_index=True)
    full = full.drop_duplicates(["time_solare", "point_id"]).sort_values(["time_solare", "point_id"]).reset_index(drop=True)

    if not has_base12:
        b12 = full[full["point_id"].isin(BASE12_IDS)].reset_index(drop=True)
        b12.to_parquet(acfg.ICON_BASE12_PARQUET, index=False)
        print(f"  [SAVED] {acfg.ICON_BASE12_PARQUET} ({len(b12):,} rows, {b12['point_id'].nunique()} pts)", flush=True)

    e5 = full[full["point_id"].isin(EXT5_IDS)].reset_index(drop=True)
    e5.to_parquet(acfg.ICON_EXT5_PARQUET, index=False)
    nulls = {k: round(float(v), 2) for k, v in (e5.isna().mean() * 100).items() if v > 0}
    print(f"  [SAVED] {acfg.ICON_EXT5_PARQUET} ({len(e5):,} rows, {e5['point_id'].nunique()} pts, nulls={nulls})", flush=True)
    return acfg.ICON_BASE12_PARQUET, acfg.ICON_EXT5_PARQUET


def fetch_ecmwf_17pt(session: requests.Session, available_vars: list[str], force: bool = False) -> str:
    """Fetch ECMWF IFS 0.25 2025-2026 across all 17 points (covers both 12pt Exp B and 16pt Exp AB)."""
    os.makedirs(acfg.DATA_LAKE_DIR, exist_ok=True)
    chunk_dir = os.path.join(acfg.DATA_LAKE_DIR, "ablation_chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    if os.path.exists(acfg.ECMWF_17PT_PARQUET) and not force:
        ex = pd.read_parquet(acfg.ECMWF_17PT_PARQUET)
        print(f"[SKIP] {acfg.ECMWF_17PT_PARQUET} already exists ({len(ex):,} rows, {ex['point_id'].nunique()} pts).", flush=True)
        return acfg.ECMWF_17PT_PARQUET

    print(f"[FETCH ECMWF IFS] Downloading 17 points x {len(available_vars)} verified vars in 8 quarterly chunks...", flush=True)
    chunks = []
    for sd, ed in base_fetch.QUARTER_CHUNKS:
        cp = os.path.join(chunk_dir, f"ecmwf_ifs025_17pt_{sd}_{ed}.parquet")
        if os.path.exists(cp) and not force:
            cdf = pd.read_parquet(cp)
            print(f"  [CACHE] ecmwf_17pt {sd}..{ed}: {len(cdf):,} rows", flush=True)
        else:
            tc = time.time()
            cdf = _fetch_grid_chunk(session, acfg.ALL_17_GRID, acfg.ECMWF_MODEL, available_vars, sd, ed)
            cdf.to_parquet(cp, index=False)
            print(f"  [FETCH] ecmwf_17pt {sd}..{ed}: {len(cdf):,} rows in {time.time()-tc:.1f}s", flush=True)
            time.sleep(0.8)
        chunks.append(cdf)

    full = pd.concat(chunks, ignore_index=True)
    full = full.drop_duplicates(["time_solare", "point_id"]).sort_values(["time_solare", "point_id"]).reset_index(drop=True)
    full.to_parquet(acfg.ECMWF_17PT_PARQUET, index=False)
    nulls = {k: round(float(v), 2) for k, v in (full.isna().mean() * 100).items() if v > 0}
    print(f"  [SAVED] {acfg.ECMWF_17PT_PARQUET} ({os.path.getsize(acfg.ECMWF_17PT_PARQUET)/1e6:.2f} MB, {len(full):,} rows, nulls={nulls})", flush=True)
    return acfg.ECMWF_17PT_PARQUET


def benchmark_live_openmeteo(session: requests.Session, ec_vars: list[str], n_reps: int = 3) -> dict[str, Any]:
    """
    Measure real live Open-Meteo `api.open-meteo.com/v1/forecast` latency, payload size (KB),
    and actual `X-RateLimit-Remaining` weighted call cost across ablation configurations
    (forecast_days=2, matching Cloud Run NWP cron jobs).
    """
    grid_12 = t02_cfg.SYNOPTIC_GRID
    grid_16_anc = t02_cfg.SYNOPTIC_GRID + [p for p in acfg.EXTERNAL_CANDIDATE_POINTS if p["id"] != "VENEZIA"]

    configs = [
        ("BASE_12pt_ICON", grid_12, ["icon_eu"], t02_cfg.OPENMETEO_HOURLY_VARS, False),
        ("EXP_A_16pt_ICON", grid_16_anc, ["icon_eu"], t02_cfg.OPENMETEO_HOURLY_VARS, False),
        ("EXP_B_12pt_ICON_plus_ECMWF_1call", grid_12, ["icon_eu", acfg.ECMWF_MODEL], ec_vars, True),
        ("EXP_B_12pt_ICON_plus_ECMWF_2calls", grid_12, ["icon_eu", acfg.ECMWF_MODEL], None, False),
        ("EXP_AB_16pt_ICON_plus_12pt_ECMWF_2calls", (grid_16_anc, grid_12), ["icon_eu", acfg.ECMWF_MODEL], None, False),
        ("EXP_AB_16pt_BOTH_2calls", grid_16_anc, ["icon_eu", acfg.ECMWF_MODEL], None, False),
    ]

    results = {}
    for name, grids, models, shared_vars, single_call in configs:
        lat_list = []
        kb_list = []
        cost_deltas = []
        http_calls = 1 if (len(models) == 1 or single_call) else 2
        ok = True
        err_msg = None

        for _ in range(n_reps):
            try:
                t0 = time.perf_counter()
                tot_bytes = 0
                rem_before = None
                rem_after = None

                if len(models) == 1 or single_call:
                    g = grids
                    lats = ",".join(f"{p['lat']:.2f}" for p in g)
                    lons = ",".join(f"{p['lon']:.2f}" for p in g)
                    vlist = shared_vars if shared_vars is not None else t02_cfg.OPENMETEO_HOURLY_VARS
                    params = {
                        "latitude": lats, "longitude": lons,
                        "hourly": ",".join(vlist),
                        "models": ",".join(models),
                        "forecast_days": acfg.CLOUD_RUN_FORECAST_DAYS,
                        "timezone": t02_cfg.TZ_SOLARE_STR,
                    }
                    r = session.get(t02_cfg.OPENMETEO_LIVE_URL, params=params, timeout=30)
                    r.raise_for_status()
                    tot_bytes += len(r.content)
                    rem_after = r.headers.get("X-RateLimit-Remaining")
                else:
                    # 2 separate sequential calls (as in Cloud Run without extra async pool)
                    g_icon, g_ec = grids if isinstance(grids, tuple) else (grids, grids)
                    for g, mod, vlist in [
                        (g_icon, "icon_eu", t02_cfg.OPENMETEO_HOURLY_VARS),
                        (g_ec, acfg.ECMWF_MODEL, ec_vars),
                    ]:
                        lats = ",".join(f"{p['lat']:.2f}" for p in g)
                        lons = ",".join(f"{p['lon']:.2f}" for p in g)
                        params = {
                            "latitude": lats, "longitude": lons,
                            "hourly": ",".join(vlist),
                            "models": mod,
                            "forecast_days": acfg.CLOUD_RUN_FORECAST_DAYS,
                            "timezone": t02_cfg.TZ_SOLARE_STR,
                        }
                        r = session.get(t02_cfg.OPENMETEO_LIVE_URL, params=params, timeout=30)
                        r.raise_for_status()
                        tot_bytes += len(r.content)
                        if rem_before is None:
                            rem_before = r.headers.get("X-RateLimit-Remaining")
                        rem_after = r.headers.get("X-RateLimit-Remaining")

                lat_list.append((time.perf_counter() - t0) * 1000.0)
                kb_list.append(tot_bytes / 1024.0)
                if rem_after is not None:
                    cost_deltas.append(float(rem_after))
                time.sleep(0.35)
            except Exception as exc:
                ok = False
                err_msg = str(exc)
                break

        # Theoretical weighted API call cost per NWP run & per day (4 runs/day)
        if name == "BASE_12pt_ICON":
            w_run = acfg.estimate_openmeteo_weighted_calls(12, acfg.CLOUD_RUN_FORECAST_DAYS, len(t02_cfg.OPENMETEO_HOURLY_VARS), 1)
        elif name == "EXP_A_16pt_ICON":
            w_run = acfg.estimate_openmeteo_weighted_calls(16, acfg.CLOUD_RUN_FORECAST_DAYS, len(t02_cfg.OPENMETEO_HOURLY_VARS), 1)
        elif name.startswith("EXP_B_12pt"):
            w_run = round(
                acfg.estimate_openmeteo_weighted_calls(12, acfg.CLOUD_RUN_FORECAST_DAYS, len(t02_cfg.OPENMETEO_HOURLY_VARS), 1)
                + acfg.estimate_openmeteo_weighted_calls(12, acfg.CLOUD_RUN_FORECAST_DAYS, len(ec_vars), 1), 2
            )
        elif name == "EXP_AB_16pt_ICON_plus_12pt_ECMWF_2calls":
            w_run = round(
                acfg.estimate_openmeteo_weighted_calls(16, acfg.CLOUD_RUN_FORECAST_DAYS, len(t02_cfg.OPENMETEO_HOURLY_VARS), 1)
                + acfg.estimate_openmeteo_weighted_calls(12, acfg.CLOUD_RUN_FORECAST_DAYS, len(ec_vars), 1), 2
            )
        else:
            w_run = round(
                acfg.estimate_openmeteo_weighted_calls(16, acfg.CLOUD_RUN_FORECAST_DAYS, len(t02_cfg.OPENMETEO_HOURLY_VARS), 1)
                + acfg.estimate_openmeteo_weighted_calls(16, acfg.CLOUD_RUN_FORECAST_DAYS, len(ec_vars), 1), 2
            )

        # Empirical weighted call delta from consecutive X-RateLimit-Remaining measurements
        emp_cost = None
        if len(cost_deltas) >= 2:
            diffs = [cost_deltas[i - 1] - cost_deltas[i] for i in range(1, len(cost_deltas)) if cost_deltas[i - 1] >= cost_deltas[i]]
            if diffs:
                emp_cost = round(float(np.median(diffs)), 2)

        results[name] = {
            "ok": ok,
            "error": err_msg,
            "http_requests_per_nwp_run": http_calls,
            "latency_mean_ms": round(float(np.mean(lat_list)), 1) if lat_list else None,
            "latency_p95_ms": round(float(np.percentile(lat_list, 95)), 1) if lat_list else None,
            "payload_kb_mean": round(float(np.mean(kb_list)), 1) if kb_list else None,
            "weighted_calls_per_run_est": w_run,
            "weighted_calls_per_run_empirical": emp_cost,
            "weighted_calls_per_day_4runs": round((emp_cost or w_run) * acfg.CLOUD_RUN_NWP_RUNS_PER_DAY, 1),
            "pct_of_free_daily_limit": round(((emp_cost or w_run) * acfg.CLOUD_RUN_NWP_RUNS_PER_DAY) / acfg.OPENMETEO_FREE_DAILY_LIMIT * 100.0, 2),
        }
    return results


def main():
    os.makedirs(acfg.OUT_DIR, exist_ok=True)
    force = "--force" in sys.argv
    session = requests.Session()

    rl = check_openmeteo_rate_limit(session)
    print(f"[RATE LIMIT CHECK] {rl}", flush=True)
    if not rl["ok"]:
        raise SystemExit(
            f"Open-Meteo API unavailable (HTTP {rl['status_code']}, retry_after={rl['retry_after_s']}s). "
            f"Wait until reset epoch {rl['reset_epoch']} and re-run."
        )

    print("\n[1/4] Probing ECMWF IFS 0.25 variable coverage & cadence (2025, 2026, live)...", flush=True)
    probe = probe_ecmwf_availability(session)
    ec_vars = probe["available_vars_all_periods"]
    print(f"  Available ECMWF vars ({len(ec_vars)}/{len(acfg.ECMWF_CANDIDATE_VARS)}): {ec_vars}", flush=True)
    if probe["dropped_vars"]:
        print(f"  Dropped ECMWF vars (null/unavailable): {probe['dropped_vars']}", flush=True)

    print("\n[2/4] Fetching ICON-EU 2025-2026 (base 12pt + 5 external candidates)...", flush=True)
    fetch_icon_eu_17pt(session, force=force)

    print("\n[3/4] Fetching ECMWF IFS 0.25 2025-2026 (17pt, verified vars)...", flush=True)
    fetch_ecmwf_17pt(session, available_vars=ec_vars, force=force)

    print("\n[4/4] Benchmarking live Open-Meteo latency & weighted API call costs...", flush=True)
    bench = benchmark_live_openmeteo(session, ec_vars=ec_vars, n_reps=3)
    for k, v in bench.items():
        print(f"  {k:42s} | ok={v['ok']} | req={v['http_requests_per_nwp_run']} | "
              f"lat={v['latency_mean_ms']}ms | KB={v['payload_kb_mean']} | "
              f"calls/run(emp/est)={v['weighted_calls_per_run_empirical']}/{v['weighted_calls_per_run_est']} | "
              f"day(4x)={v['weighted_calls_per_day_4runs']} ({v['pct_of_free_daily_limit']}%)", flush=True)

    audit = {
        "rate_limit_start": rl,
        "ecmwf_probe": probe,
        "live_latency_and_cost_benchmark": bench,
    }
    with open(acfg.PROBE_AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved Open-Meteo audit to {acfg.PROBE_AUDIT_JSON}", flush=True)


if __name__ == "__main__":
    main()

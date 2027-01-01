"""
Single-day live MeteoHub GRIB2 fetcher for Cloud Run (`Unified v6.1`).
Credentials are read ONLY from Cloud Secret Manager env vars (`METEOHUB_EMAIL`, `METEOHUB_PASSWORD`).
Extracts only compact scalar/hourly features (< 25 KB/day) needed by Unified v6.1.
"""
import os
import time
import tempfile
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import eccodes as ec

logger = logging.getLogger("meteo_vada.meteohub")

BASE_URL = "https://meteohub.agenziaitaliameteo.it"
MS_TO_KN = 1.9438444924406
HOURS_CURVE = list(range(8, 21))

POINTS = {
    "vada":       (43.350, 10.450),
    "off_10w":    (43.350, 10.325),
    "off_25nw":   (43.480, 10.180),
    "inland_12e": (43.350, 10.600),
    "gorgona":    (43.430,  9.900),
}
PARAM_NAMES = {
    (0, 0, 0):  "t",
    (0, 1, 1):  "rh",
    (0, 2, 2):  "u",
    (0, 2, 3):  "v",
    (0, 2, 22): "gust",
    (0, 3, 1):  "mslp",
    (0, 3, 18): "hpbl",
    (0, 4, 7):  "swdown",
    (10, 3, 0): "sst",
}


def _uv_to_ws_wd(u, v):
    ws = np.hypot(u, v) * MS_TO_KN
    wd = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return ws, wd


def _login() -> str:
    email = os.environ.get("METEOHUB_EMAIL", "").strip()
    pw = os.environ.get("METEOHUB_PASSWORD", "").strip()
    if not email or not pw:
        raise RuntimeError("METEOHUB_EMAIL / METEOHUB_PASSWORD secrets not configured")
    r = requests.post(f"{BASE_URL}/auth/login", json={"username": email, "password": pw}, timeout=25)
    r.raise_for_status()
    return r.json()


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _get_items(token: str, dataset: str, dt_from: str, dt_to: str) -> dict:
    q = f"reftime:>={dt_from.replace('T', ' ').replace('Z', '')},<={dt_to.replace('T', ' ').replace('Z', '')}"
    r = requests.get(f"{BASE_URL}/api/fields", params={"datasets": dataset, "q": q}, headers=_headers(token), timeout=35)
    r.raise_for_status()
    return r.json().get("items", {})


def _select_products(items: dict, triples: list[tuple[int, int, int]]) -> list[dict]:
    wanted = set(triples)
    return [p for p in items.get("product", []) if (p.get("discipline"), p.get("category"), p.get("number")) in wanted]


def _select_levels(items: dict, predicates) -> list[dict]:
    return [lv for lv in items.get("level", []) if any(pred(lv) for pred in predicates)]


def _select_runs(items: dict, minutes: list[int]) -> list[dict]:
    s = set(minutes)
    return [x for x in items.get("run", []) if x.get("value") in s]


def _select_timeranges_inst(items: dict, hours: list[int]) -> list[dict]:
    target_mins = set(h * 60 for h in hours)
    out = []
    for tr in items.get("timerange", []):
        if tr.get("stat_type") != 254:
            continue
        slen, sunit = tr.get("step_len"), tr.get("step_unit")
        if slen is None:
            continue
        mins = 0 if slen == 0 else (slen if sunit == 0 else (slen * 60 if sunit == 1 else (slen // 60 if sunit == 13 else -1)))
        if mins in target_mins:
            out.append(tr)
    return out


def _download_and_parse(token: str, job_name: str, dataset: str, dt_from: str, dt_to: str, filters: dict, include_member: bool = False, max_wait_s: int = 210) -> pd.DataFrame:
    clean_filters = {k: v for k, v in filters.items() if v}
    if not clean_filters.get("product"):
        logger.warning("[%s] No matching products in MeteoHub for %s..%s", job_name, dt_from, dt_to)
        return pd.DataFrame()

    payload = {
        "request_name": job_name,
        "dataset_names": [dataset],
        "reftime": {"from": dt_from, "to": dt_to},
        "filters": clean_filters,
    }
    r = requests.post(f"{BASE_URL}/api/data", json=payload, headers=_headers(token), timeout=40)
    if r.status_code not in (200, 201, 202):
        raise RuntimeError(f"[{job_name}] POST /api/data HTTP {r.status_code}: {r.text[:250]}")
    req_id = r.json().get("request_id")
    logger.info("[%s] queued req_id=%s", job_name, req_id)

    t0 = time.time()
    filename = None
    while time.time() - t0 < max_wait_s:
        rr = requests.get(f"{BASE_URL}/api/requests", headers=_headers(token), timeout=25)
        if rr.status_code == 401:
            token = _login()
            continue
        rr.raise_for_status()
        matches = [x for x in rr.json() if x.get("id") == req_id]
        if matches:
            st = str(matches[0].get("status", "")).upper()
            if st in ("DONE", "COMPLETED", "SUCCESS"):
                filename = matches[0].get("fileoutput") or matches[0].get("output") or matches[0].get("filename")
                break
            if st in ("ERROR", "FAILED", "FAILURE", "ABORTED"):
                raise RuntimeError(f"[{job_name}] MeteoHub job failed: {st}")
        time.sleep(6)

    if not filename:
        raise TimeoutError(f"[{job_name}] MeteoHub timeout after {max_wait_s}s")

    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=True) as tmp:
        with requests.get(f"{BASE_URL}/api/data/{filename}", headers=_headers(token), stream=True, timeout=180) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_content(chunk_size=512 * 1024):
                if chunk:
                    tmp.write(chunk)
        tmp.flush()
        return _parse_grib_points(tmp.name, include_member=include_member)


def _parse_grib_points(grib_path: str, include_member: bool = False) -> pd.DataFrame:
    rows = []
    idx_cache = {}
    with open(grib_path, "rb") as f:
        while True:
            try:
                gid = ec.codes_grib_new_from_file(f)
            except Exception:
                break
            if gid is None:
                break
            try:
                gsig = (
                    ec.codes_get(gid, "gridType"),
                    ec.codes_get(gid, "Ni"),
                    ec.codes_get(gid, "Nj"),
                    round(float(ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees")), 4),
                    round(float(ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees")), 4),
                )
                if gsig not in idx_cache:
                    idx_cache[gsig] = {
                        pname: int(ec.codes_grib_find_nearest(gid, plat, plon)[0].index)
                        for pname, (plat, plon) in POINTS.items()
                    }
                vals = ec.codes_get_values(gid)
                reftime = pd.Timestamp(f"{ec.codes_get(gid, 'dataDate'):08d}{ec.codes_get(gid, 'dataTime'):04d}", tz="UTC")
                ucode = ec.codes_get(gid, "indicatorOfUnitOfTimeRange") if ec.codes_is_defined(gid, "indicatorOfUnitOfTimeRange") else 1
                sval = ec.codes_get(gid, "forecastTime") if ec.codes_is_defined(gid, "forecastTime") else ec.codes_get(gid, "step")
                step_min = int(sval) if ucode == 0 else (int(sval) * 60 if ucode == 1 else (int(sval) // 60 if ucode == 13 else int(ec.codes_get(gid, "endStep")) * 60))
                valid_sol = (reftime + pd.Timedelta(minutes=step_min) + pd.Timedelta(hours=1)).tz_localize(None)
                param = PARAM_NAMES.get((ec.codes_get(gid, "discipline"), ec.codes_get(gid, "parameterCategory"), ec.codes_get(gid, "parameterNumber")))
                if not param:
                    continue
                lvl = int(ec.codes_get(gid, "level"))
                member = int(ec.codes_get(gid, "perturbationNumber")) if (include_member and ec.codes_is_defined(gid, "perturbationNumber")) else 0
                for pname, gidx in idx_cache[gsig].items():
                    v = float(vals[gidx])
                    if abs(v) <= 1e15:
                        rows.append((valid_sol.strftime("%Y-%m-%d"), valid_sol.hour, member, param, lvl, pname, v))
            finally:
                ec.codes_release(gid)
    return pd.DataFrame(rows, columns=["date", "hour", "member", "param", "level_val", "point", "value"])


def fetch_meteohub_window(target_date: str, window: str) -> tuple[dict, list[dict]]:
    """
    Fetch compact MeteoHub features for `target_date` (`YYYY-MM-DD`).
    `window`: 'evening_12z' | 'morning_07' | 'morning_0830' | 'morning_1115'
    Returns `(patch_dict, diary_events_list)`.
    """
    token = _login()
    d_target = datetime.strptime(target_date, "%Y-%m-%d")
    d_prev = (d_target - timedelta(days=1)).strftime("%Y-%m-%d")
    ts_tag = datetime.utcnow().strftime("%H%M")

    lv_surf = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 1 and (lv.get("value") in (0, None))
    lv_msl  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 101 and (lv.get("value") in (0, None))
    lv_2m   = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 103 and lv.get("value") == 2
    lv_10m  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 103 and lv.get("value") == 10
    lv_850  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 100 and lv.get("value") == 85000
    lv_ml_d = lambda v1: (lambda lv: lv.get("style") == "GRIB2D" and lv.get("l1") == 150 and lv.get("value1") == v1)

    patch: dict = {}
    events: list[dict] = []

    if window == "evening_12z":
        # 1. WRF 1.5 km D-1 12Z (steps +24,+26,+28h -> 13,15,17 sol)
        try:
            d0, d1 = f"{d_prev}T11:00:00Z", f"{d_prev}T13:00:00Z"
            it = _get_items(token, "WRF", d0, d1)
            df = _download_and_parse(token, f"live_wrf12_{target_date}_{ts_tag}", "WRF", d0, d1, {
                "run": _select_runs(it, [720]),
                "product": _select_products(it, [(0, 2, 2), (0, 2, 3)]),
                "level": _select_levels(it, [lv_10m]),
                "timerange": _select_timeranges_inst(it, [20, 22, 24, 26, 28, 30]),
            })
            if not df.empty:
                uv = df[(df["date"] == target_date) & (df["point"] == "vada")].pivot_table(index="hour", columns="param", values="value", aggfunc="mean")
                if "u" in uv and "v" in uv:
                    ws, wd = _uv_to_ws_wd(uv["u"].values, uv["v"].values)
                    nw = ws * np.cos(np.deg2rad(wd - 300.0))
                    s_ws = dict(zip(uv.index, ws))
                    patch["wrf12_curve"] = [round(float(s_ws[h]), 1) if h in s_ws else None for h in HOURS_CURVE]
                    patch["wrf12z_ws_pk"] = round(float(np.nanmax(ws)), 2)
                    patch["wrf12z_nw_mean"] = round(float(np.nanmean(nw)), 2)
                    events.append({"time": "22:05", "tag": "WRF 12Z", "txt": f"WRF 1.5 km serale acquisito: picco {patch['wrf12z_ws_pk']:.0f} kn."})
        except Exception as exc:
            logger.warning("WRF 12Z live fetch failed: %s", exc)

        # 2. ICON-2I D-1 12Z
        try:
            d0, d1 = f"{d_prev}T11:00:00Z", f"{d_prev}T13:00:00Z"
            it = _get_items(token, "ICON_2I_SURFACE_PRESSURE_LEVELS", d0, d1)
            df = _download_and_parse(token, f"live_ic12_{target_date}_{ts_tag}", "ICON_2I_SURFACE_PRESSURE_LEVELS", d0, d1, {
                "run": _select_runs(it, [720]),
                "product": _select_products(it, [(0, 2, 2), (0, 2, 3), (0, 3, 1)]),
                "level": _select_levels(it, [lv_10m, lv_msl]),
                "timerange": _select_timeranges_inst(it, [19, 21, 24, 26, 28, 30]),
            })
            if not df.empty:
                uv = df[(df["date"] == target_date) & (df["point"] == "vada") & (df["param"].isin(["u", "v"]))].pivot_table(index="hour", columns="param", values="value", aggfunc="mean")
                if "u" in uv and "v" in uv:
                    ws, wd = _uv_to_ws_wd(uv["u"].values, uv["v"].values)
                    nw = ws * np.cos(np.deg2rad(wd - 300.0))
                    ene = ws * np.cos(np.deg2rad(wd - 60.0))
                    s_ws = dict(zip(uv.index, ws))
                    patch["ic12_curve"] = [round(float(s_ws[h]), 1) if h in s_ws else None for h in HOURS_CURVE]
                    pm_m = (uv.index >= 11) & (uv.index <= 18)
                    am_m = (uv.index >= 7) & (uv.index <= 10)
                    if pm_m.any():
                        patch["ic12z_ws_pk"] = round(float(np.nanmax(ws[pm_m])), 2)
                        patch["ic12z_nw_pm"] = round(float(np.nanmean(nw[pm_m])), 2)
                    if am_m.any():
                        patch["ic12z_ene_am"] = round(float(np.nanmean(ene[am_m])), 2)
                mslp = df[(df["date"] == target_date) & (df["param"] == "mslp") & (df["hour"] == 13)].pivot_table(index="hour", columns="point", values="value", aggfunc="mean") / 100.0
                if "gorgona" in mslp.columns and "vada" in mslp.columns:
                    patch["ic12z_dp_13h"] = round(float(mslp["gorgona"].iloc[0] - mslp["vada"].iloc[0]), 2)
                events.append({"time": "22:05", "tag": "ICON 12Z", "txt": f"ICON-2I 12Z serale acquisito (picco {patch.get('ic12z_ws_pk', '—')} kn)."})
        except Exception as exc:
            logger.warning("ICON 12Z live fetch failed: %s", exc)

    elif window == "morning_07":
        # 1. ICON-2I-EPS 21Z D-1 (20 members + ctrl at +14h=12sol and +17h=15sol)
        try:
            d0, d1 = f"{d_prev}T20:00:00Z", f"{d_prev}T22:00:00Z"
            it = _get_items(token, "ICON_2I_EPS", d0, d1)
            df = _download_and_parse(token, f"live_eps_{target_date}_{ts_tag}", "ICON_2I_EPS", d0, d1, {
                "run": _select_runs(it, [1260]),
                "product": _select_products(it, [(0, 2, 2), (0, 2, 3), (0, 3, 1)]),
                "level": _select_levels(it, [lv_10m, lv_msl]),
                "timerange": _select_timeranges_inst(it, [14, 17]),
            }, include_member=True)
            if not df.empty:
                uv = df[(df["date"] == target_date) & (df["point"] == "vada") & (df["param"].isin(["u", "v"]))].pivot_table(
                    index=["hour", "member"], columns="param", values="value", aggfunc="mean"
                ).reset_index()
                if "u" in uv and "v" in uv:
                    uv["ws"], uv["wd"] = _uv_to_ws_wd(uv["u"].values, uv["v"].values)
                    uv["ene"] = uv["ws"] * np.cos(np.deg2rad(uv["wd"] - 60.0))
                    for hr, tag in [(12, "12h"), (15, "15h")]:
                        g = uv[uv["hour"] == hr]
                        if len(g) >= 5:
                            is_nw = g["wd"].between(265, 345).mean()
                            is_ne = g["wd"].between(10, 120).mean()
                            patch[f"eps_ws_mean_{tag}"] = round(float(g["ws"].mean()), 2)
                            patch[f"eps_spread_{tag}"]  = round(float(g["ws"].quantile(0.90) - g["ws"].quantile(0.10)), 2)
                            patch[f"eps_ene_mean_{tag}"] = round(float(g["ene"].mean()), 2)
                            patch[f"eps_nw_frac_{tag}"] = round(float(is_nw), 3)
                            patch[f"eps_ne_frac_{tag}"] = round(float(is_ne), 3)
                            patch[f"eps_bimodal_{tag}"] = round(float(min(is_nw, is_ne) * 2.0), 3)
                    nw_m = int(round(patch.get("eps_nw_frac_15h", 0) * 20))
                    ne_m = int(round(patch.get("eps_ne_frac_15h", 0) * 20))
                    events.append({"time": "07:10", "tag": "EPS 20m", "txt": f"ICON-2I-EPS 21Z: {nw_m}/20 NW · {ne_m}/20 NE alle 15h (media {patch.get('eps_ws_mean_15h', '—')} kn)."})
        except Exception as exc:
            logger.warning("EPS 21Z live fetch failed: %s", exc)

        # 2. WRF 1.5 km 00Z (10m wind curve + 13h physics)
        try:
            d0, d1 = f"{target_date}T00:00:00Z", f"{target_date}T01:00:00Z"
            it = _get_items(token, "WRF", d0, d1)
            df = _download_and_parse(token, f"live_wrf00_{target_date}_{ts_tag}", "WRF", d0, d1, {
                "run": _select_runs(it, [0]),
                "product": _select_products(it, [(0, 2, 2), (0, 2, 3), (0, 3, 18), (10, 3, 0), (0, 3, 1), (0, 4, 7), (0, 0, 0)]),
                "level": _select_levels(it, [lv_surf, lv_msl, lv_2m, lv_10m]),
                "timerange": _select_timeranges_inst(it, [8, 10, 12, 14, 16, 18]),
            })
            if not df.empty:
                uv = df[(df["date"] == target_date) & (df["point"] == "vada") & (df["param"].isin(["u", "v"]))].pivot_table(index="hour", columns="param", values="value", aggfunc="mean")
                if "u" in uv and "v" in uv:
                    ws, wd = _uv_to_ws_wd(uv["u"].values, uv["v"].values)
                    s_ws = dict(zip(uv.index, ws))
                    patch["wrf00_curve"] = [round(float(s_ws[h]), 1) if h in s_ws else None for h in HOURS_CURVE]
                    patch["pk_WRF15"] = round(float(np.nanmax(ws)), 2)
                sub13 = df[(df["date"] == target_date) & (df["hour"] == 13)]
                hpbl = sub13[(sub13["param"] == "hpbl") & (sub13["point"] == "inland_12e")]["value"]
                if len(hpbl):
                    patch["wrf_hpbl_inl_13h"] = round(float(hpbl.mean()), 1)
                swd = sub13[(sub13["param"] == "swdown") & (sub13["point"] == "vada")]["value"]
                if len(swd):
                    patch["wrf_swdown_vada_13h"] = round(float(swd.mean()), 1)
                t_inl = sub13[(sub13["param"] == "t") & (sub13["point"] == "inland_12e")]["value"]
                sst_off = sub13[(sub13["param"] == "sst") & (sub13["point"] == "off_10w")]["value"]
                if len(t_inl) and len(sst_off):
                    patch["wrf_dt_inl_sst_13h"] = round(float(t_inl.mean() - sst_off.mean()), 2)
                p_g = sub13[(sub13["param"] == "mslp") & (sub13["point"] == "gorgona")]["value"]
                p_v = sub13[(sub13["param"] == "mslp") & (sub13["point"] == "vada")]["value"]
                if len(p_g) and len(p_v):
                    patch["wrf_dp_gorg_vada_13h"] = round(float((p_g.mean() - p_v.mean()) / 100.0), 2)
                events.append({"time": "07:10", "tag": "WRF 00Z", "txt": f"WRF 1.5 km 00Z acquisito (picco {patch.get('pk_WRF15', '—')} kn, PBL {patch.get('wrf_hpbl_inl_13h', '—')} m)."})
        except Exception as exc:
            logger.warning("WRF 00Z live fetch failed: %s", exc)

    elif window == "morning_0830":
        # 1. MOLOCH 1.2 km 03Z
        try:
            d0, d1 = f"{target_date}T02:00:00Z", f"{target_date}T04:00:00Z"
            it = _get_items(token, "MOLOCH", d0, d1)
            df = _download_and_parse(token, f"live_mol_{target_date}_{ts_tag}", "MOLOCH", d0, d1, {
                "product": _select_products(it, [(0, 2, 2), (0, 2, 3)]),
                "level": _select_levels(it, [lv_10m]),
                "timerange": _select_timeranges_inst(it, [6, 8, 10, 12, 14]),
            })
            if not df.empty:
                uv = df[(df["date"] == target_date) & (df["point"] == "vada")].pivot_table(index="hour", columns="param", values="value", aggfunc="mean")
                if "u" in uv and "v" in uv:
                    ws, wd = _uv_to_ws_wd(uv["u"].values, uv["v"].values)
                    nw = ws * np.cos(np.deg2rad(wd - 300.0))
                    s_ws = dict(zip(uv.index, ws))
                    patch["mol_curve"] = [round(float(s_ws[h]), 1) if h in s_ws else None for h in HOURS_CURVE]
                    patch["mol_ws_pk"] = round(float(np.nanmax(ws)), 2)
                    patch["mol_nw_pm"] = round(float(np.nanmean(nw)), 2)
                    events.append({"time": "08:25", "tag": "MOLOCH", "txt": f"MOLOCH 1.2 km 03Z acquisito: picco {patch['mol_ws_pk']:.0f} kn."})
        except Exception as exc:
            logger.warning("MOLOCH live fetch failed: %s", exc)

        # 2. ICON-2I-ASSIM 07h solar (run 05Z=300 +1h -> 06Z=07:00 sol): ML + SURF
        try:
            d0, d1 = f"{target_date}T04:00:00Z", f"{target_date}T06:00:00Z"
            it_ml = _get_items(token, "ICON_2I_ASSIM_MODEL_LEVELS", d0, d1)
            df_ml = _download_and_parse(token, f"live_as07ml_{target_date}_{ts_tag}", "ICON_2I_ASSIM_MODEL_LEVELS", d0, d1, {
                "run": _select_runs(it_ml, [300]),
                "product": _select_products(it_ml, [(0, 2, 2), (0, 2, 3), (0, 0, 0)]),
                "level": _select_levels(it_ml, [lv_ml_d(65), lv_ml_d(62), lv_ml_d(59), lv_ml_d(55)]),
                "timerange": _select_timeranges_inst(it_ml, [1]),
            })
            if not df_ml.empty:
                for lvl, tag in [(59, "300m"), (55, "700m")]:
                    sub = df_ml[(df_ml["level_val"] == lvl) & (df_ml["point"] == "off_10w") & (df_ml["param"].isin(["u", "v"]))].pivot_table(index="point", columns="param", values="value", aggfunc="mean")
                    if "u" in sub and "v" in sub:
                        ws, wd = _uv_to_ws_wd(sub["u"].values[0], sub["v"].values[0])
                        patch[f"as07_ws_{tag}_off"] = round(float(ws), 2)
                        patch[f"as07_ene_{tag}_off"] = round(float(ws * np.cos(np.deg2rad(wd - 60.0))), 2)
                g10 = df_ml[(df_ml["level_val"] == 65) & (df_ml["point"] == "gorgona") & (df_ml["param"].isin(["u", "v"]))].pivot_table(index="point", columns="param", values="value", aggfunc="mean")
                if "u" in g10 and "v" in g10:
                    ws_g, _ = _uv_to_ws_wd(g10["u"].values[0], g10["v"].values[0])
                    patch["as07_ws_10m_gorg"] = round(float(ws_g), 2)
                t65 = df_ml[(df_ml["level_val"] == 65) & (df_ml["point"] == "vada") & (df_ml["param"] == "t")]["value"]
                t59 = df_ml[(df_ml["level_val"] == 59) & (df_ml["point"] == "vada") & (df_ml["param"] == "t")]["value"]
                if len(t65) and len(t59):
                    patch["as07_inv300_vada"] = round(float(t59.mean() - t65.mean()), 2)

            it_sf = _get_items(token, "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", d0, d1)
            df_sf = _download_and_parse(token, f"live_as07sf_{target_date}_{ts_tag}", "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", d0, d1, {
                "run": _select_runs(it_sf, [300]),
                "product": _select_products(it_sf, [(0, 3, 1), (0, 0, 0), (0, 2, 2), (0, 2, 3)]),
                "level": _select_levels(it_sf, [lv_msl, lv_2m, lv_850]),
                "timerange": _select_timeranges_inst(it_sf, [1]),
            })
            if not df_sf.empty:
                pg = df_sf[(df_sf["param"] == "mslp") & (df_sf["point"] == "gorgona")]["value"]
                pv = df_sf[(df_sf["param"] == "mslp") & (df_sf["point"] == "vada")]["value"]
                if len(pg) and len(pv):
                    patch["as07_dp_gorg_vada"] = round(float((pg.mean() - pv.mean()) / 100.0), 2)
                t2 = df_sf[(df_sf["param"] == "t") & (df_sf["level_val"] == 2) & (df_sf["point"] == "vada")]["value"]
                t8 = df_sf[(df_sf["param"] == "t") & (df_sf["level_val"] == 850) & (df_sf["point"] == "vada")]["value"]
                if len(t2) and len(t8):
                    patch["as07_lapse_2m_850"] = round(float(t2.mean() - t8.mean()), 2)
                uv8 = df_sf[(df_sf["level_val"] == 850) & (df_sf["point"] == "off_10w") & (df_sf["param"].isin(["u", "v"]))].pivot_table(index="point", columns="param", values="value", aggfunc="mean")
                if "u" in uv8 and "v" in uv8:
                    ws8, wd8 = _uv_to_ws_wd(uv8["u"].values[0], uv8["v"].values[0])
                    patch["as07_ene_850"] = round(float(ws8 * np.cos(np.deg2rad(wd8 - 60.0))), 2)
            events.append({"time": "08:25", "tag": "3D 07h", "txt": f"Analisi 3D 07h: ENE 300m {patch.get('as07_ene_300m_off', '—')} kn, ΔP Gorg–Vada {patch.get('as07_dp_gorg_vada', '—')} hPa."})
        except Exception as exc:
            logger.warning("ASSIM 07h live fetch failed: %s", exc)

    elif window == "morning_1115":
        # ICON-2I-ASSIM 10h solar (run 08Z=480 +1h -> 09Z=10:00 sol)
        try:
            d0, d1 = f"{target_date}T07:00:00Z", f"{target_date}T09:00:00Z"
            it_ml = _get_items(token, "ICON_2I_ASSIM_MODEL_LEVELS", d0, d1)
            df_ml = _download_and_parse(token, f"live_as10ml_{target_date}_{ts_tag}", "ICON_2I_ASSIM_MODEL_LEVELS", d0, d1, {
                "run": _select_runs(it_ml, [480]),
                "product": _select_products(it_ml, [(0, 2, 2), (0, 2, 3), (0, 0, 0)]),
                "level": _select_levels(it_ml, [lv_ml_d(65), lv_ml_d(62), lv_ml_d(59), lv_ml_d(55)]),
                "timerange": _select_timeranges_inst(it_ml, [1]),
            })
            if not df_ml.empty:
                sub3 = df_ml[(df_ml["level_val"] == 59) & (df_ml["point"] == "off_10w") & (df_ml["param"].isin(["u", "v"]))].pivot_table(index="point", columns="param", values="value", aggfunc="mean")
                if "u" in sub3 and "v" in sub3:
                    ws3, wd3 = _uv_to_ws_wd(sub3["u"].values[0], sub3["v"].values[0])
                    patch["as10_ws_300m_off"] = round(float(ws3), 2)
                    patch["as10_ene_300m_off"] = round(float(ws3 * np.cos(np.deg2rad(wd3 - 60.0))), 2)
                sub10 = df_ml[(df_ml["level_val"] == 65) & (df_ml["point"] == "vada") & (df_ml["param"].isin(["u", "v"]))].pivot_table(index="point", columns="param", values="value", aggfunc="mean")
                if "u" in sub10 and "v" in sub10:
                    ws10, wd10 = _uv_to_ws_wd(sub10["u"].values[0], sub10["v"].values[0])
                    patch["as10_ene_10m_vada"] = round(float(ws10 * np.cos(np.deg2rad(wd10 - 60.0))), 2)
                    patch["as10_nw_10m_vada"]  = round(float(ws10 * np.cos(np.deg2rad(wd10 - 300.0))), 2)
                t_inl = df_ml[(df_ml["level_val"] == 65) & (df_ml["point"] == "inland_12e") & (df_ml["param"] == "t")]["value"]
                t_off = df_ml[(df_ml["level_val"] == 65) & (df_ml["point"] == "off_10w") & (df_ml["param"] == "t")]["value"]
                if len(t_inl) and len(t_off):
                    patch["as10_dt_land_sea"] = round(float(t_inl.mean() - t_off.mean()), 2)
                events.append({"time": "11:25", "tag": "3D 10h", "txt": f"Analisi 3D 10h: ENE 300m {patch.get('as10_ene_300m_off', '—')} kn, ΔT terra-mare {patch.get('as10_dt_land_sea', '—')}°C."})
        except Exception as exc:
            logger.warning("ASSIM 10h live fetch failed: %s", exc)

    return patch, events

import os
import sys
import time
import json
import math
import urllib.parse
import requests
import numpy as np
import pandas as pd
import eccodes as ec

BASE_URL = "https://meteohub.agenziaitaliameteo.it"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_lake", "meteohub_mj2026")
os.makedirs(OUT_DIR, exist_ok=True)

POINTS = {
    "vada":       (43.350, 10.450),
    "off_10w":    (43.350, 10.325),
    "off_25nw":   (43.480, 10.180),
    "inland_12e": (43.350, 10.600),
    "gorgona":    (43.430,  9.900),
}


def login(email: str, password: str) -> str:
    r = requests.post(f"{BASE_URL}/auth/login", json={"username": email, "password": password}, timeout=20)
    r.raise_for_status()
    return r.json()


def get_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def get_items(token: str, dataset: str, sample_q: str) -> dict:
    url = f"{BASE_URL}/api/fields"
    r = requests.get(url, params={"datasets": dataset, "q": sample_q}, headers=get_headers(token), timeout=40)
    r.raise_for_status()
    return r.json().get("items", {})


def select_products(items: dict, triples: list[tuple[int, int, int]]) -> list[dict]:
    out = []
    for p in items.get("product", []):
        t = (p.get("discipline"), p.get("category"), p.get("number"))
        if t in triples:
            out.append(p)
    return out


def select_levels(items: dict, predicates) -> list[dict]:
    out = []
    for lv in items.get("level", []):
        if any(pred(lv) for pred in predicates):
            out.append(lv)
    return out


def select_runs(items: dict, minutes: list[int]) -> list[dict]:
    return [x for x in items.get("run", []) if x.get("value") in minutes]


def select_timeranges_inst(items: dict, hours: list[int]) -> list[dict]:
    target_mins = set(h * 60 for h in hours)
    out = []
    for tr in items.get("timerange", []):
        if tr.get("stat_type") != 254:
            continue
        slen = tr.get("step_len")
        sunit = tr.get("step_unit")
        if slen == 0:
            mins = 0
        elif sunit == 0:  # minute
            mins = slen
        elif sunit == 1:  # hour
            mins = slen * 60
        elif sunit == 13:  # second
            mins = slen // 60
        else:
            continue
        if mins in target_mins:
            out.append(tr)
    return out


def clean_remote_requests(token: str):
    r = requests.get(f"{BASE_URL}/api/requests", headers=get_headers(token), timeout=30)
    if r.status_code != 200:
        return
    for req in r.json():
        rid = req.get("uuid") or req.get("id")
        if rid:
            requests.delete(f"{BASE_URL}/api/requests/{rid}", headers=get_headers(token), timeout=20)


def submit_and_download(token: str, job_name: str, dataset: str, dt_from: str, dt_to: str, filters: dict, grib_path: str):
    # Check if already queued/done on server
    rr0 = requests.get(f"{BASE_URL}/api/requests", headers=get_headers(token), timeout=30)
    rr0.raise_for_status()
    existing = [x for x in rr0.json() if x.get("name") == job_name and str(x.get("status", "")).upper() not in ("ERROR", "FAILED", "ABORTED")]
    if existing:
        existing.sort(key=lambda x: x.get("id", 0), reverse=True)
        req_id = existing[0]["id"]
        print(f"  [{job_name}] resuming existing request_id={req_id} (status={existing[0].get('status')})", flush=True)
    else:
        payload = {
            "request_name": job_name,
            "dataset_names": [dataset],
            "reftime": {"from": dt_from, "to": dt_to},
            "filters": filters,
        }
        r = requests.post(f"{BASE_URL}/api/data", json=payload, headers=get_headers(token), timeout=40)
        if r.status_code not in (200, 201, 202):
            raise RuntimeError(f"POST /api/data failed ({r.status_code}): {r.text[:500]}")
        resp_j = r.json()
        req_id = resp_j.get("request_id")
        print(f"  [{job_name}] queued ({r.status_code}): request_id={req_id}", flush=True)

    filename = None
    t0 = time.time()
    while time.time() - t0 < 1200:
        rr = requests.get(f"{BASE_URL}/api/requests", headers=get_headers(token), timeout=30)
        rr.raise_for_status()
        matches = [x for x in rr.json() if x.get("id") == req_id]
        if not matches:
            time.sleep(5)
            continue
        cur = matches[0]
        st = str(cur.get("status", "")).upper()
        if st in ("DONE", "COMPLETED", "SUCCESS"):
            meta_clean = {k: v for k, v in cur.items() if k != "args"}
            print(f"  [{job_name}] DONE in {time.time()-t0:.1f}s | meta={json.dumps(meta_clean)}", flush=True)
            # Extract filename from whatever key MeteoHub provides
            filename = (
                cur.get("fileoutput")
                or cur.get("output")
                or cur.get("output_filename")
                or cur.get("filename")
                or cur.get("result")
            )
            if isinstance(filename, dict):
                filename = filename.get("filename") or filename.get("name")
            elif isinstance(filename, list) and filename:
                filename = filename[0]
            break
        elif st in ("ERROR", "FAILED", "ABORTED"):
            raise RuntimeError(f"Request {job_name} (id={req_id}) FAILED: {json.dumps({k:v for k,v in cur.items() if k!='args'})[:500]}")
        else:
            if int(time.time() - t0) % 20 < 5:
                print(f"  [{job_name}] status={st} ({time.time()-t0:.0f}s)...", flush=True)
        time.sleep(5)

    if not filename:
        raise TimeoutError(f"Timeout or missing filename for {job_name} (id={req_id})")

    # Stream download
    t_dl = time.time()
    with requests.get(f"{BASE_URL}/api/data/{filename}", headers=get_headers(token), stream=True, timeout=600) as resp:
        resp.raise_for_status()
        tot = 0
        with open(grib_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    tot += len(chunk)
    print(f"  [{job_name}] downloaded {tot/(1024*1024):.1f} MB in {time.time()-t_dl:.1f}s", flush=True)
    return req_id


def parse_grib_points(grib_path: str, model_tag: str) -> pd.DataFrame:
    rows = []
    # Cache nearest grid index per grid signature (Ni, Nj, gridType)
    idx_cache = {}
    t0 = time.time()
    msg_count = 0

    with open(grib_path, "rb") as f:
        while True:
            try:
                gid = ec.codes_grib_new_from_file(f)
            except Exception as e:
                print(f"    [WARN] GRIB read stopped at msg {msg_count} ({type(e).__name__}: {e}) — keeping {len(rows)} rows", flush=True)
                break
            if gid is None:
                break
            msg_count += 1
            try:
                grid_type = ec.codes_get(gid, "gridType")
                ni = ec.codes_get(gid, "Ni")
                nj = ec.codes_get(gid, "Nj")
                first_lat = round(float(ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees")), 4)
                first_lon = round(float(ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees")), 4)
                gsig = (grid_type, ni, nj, first_lat, first_lon)

                if gsig not in idx_cache:
                    # Use codes_grib_find_nearest for exact geodetic match (handles rotated/lambert!)
                    pt_map = {}
                    for pname, (plat, plon) in POINTS.items():
                        nn = ec.codes_grib_find_nearest(gid, plat, plon)[0]
                        pt_map[pname] = (int(nn.index), float(nn.lat), float(nn.lon))
                    idx_cache[gsig] = pt_map
                    uv_rel = ec.codes_get(gid, "uvRelativeToGrid") if ec.codes_is_defined(gid, "uvRelativeToGrid") else -1
                    proj_info = {}
                    for pk in ["LoVInDegrees", "Latin1InDegrees", "Latin2InDegrees", "latitudeOfSouthernPoleInDegrees", "longitudeOfSouthernPoleInDegrees", "angleOfRotationInDegrees"]:
                        if ec.codes_is_defined(gid, pk):
                            proj_info[pk] = round(float(ec.codes_get(gid, pk)), 4)
                    print(f"    grid {gsig} uvRelativeToGrid={uv_rel} proj={proj_info} -> vada_idx={pt_map['vada']}", flush=True)

                pt_map = idx_cache[gsig]
                vals = ec.codes_get_values(gid)

                # Metadata
                data_date = ec.codes_get(gid, "dataDate")
                data_time = ec.codes_get(gid, "dataTime")
                reftime = pd.Timestamp(f"{data_date:08d}{data_time:04d}", tz="UTC")

                # Step in minutes (use integer indicatorOfUnitOfTimeRange: 0=min, 1=hour, 13=sec)
                unit_code = ec.codes_get(gid, "indicatorOfUnitOfTimeRange") if ec.codes_is_defined(gid, "indicatorOfUnitOfTimeRange") else 1
                step_val = ec.codes_get(gid, "forecastTime") if ec.codes_is_defined(gid, "forecastTime") else ec.codes_get(gid, "step")
                if unit_code == 0:
                    step_min = int(step_val)
                elif unit_code == 1:
                    step_min = int(step_val) * 60
                elif unit_code == 13:
                    step_min = int(step_val) // 60
                else:
                    step_min = int(ec.codes_get(gid, "endStep")) * 60

                valid_utc = reftime + pd.Timedelta(minutes=step_min)

                disc = ec.codes_get(gid, "discipline")
                pcat = ec.codes_get(gid, "parameterCategory")
                pnum = ec.codes_get(gid, "parameterNumber")
                if (disc, pcat, pnum) == (0, 2, 2):
                    param = "u"
                elif (disc, pcat, pnum) == (0, 2, 3):
                    param = "v"
                elif (disc, pcat, pnum) == (0, 0, 0):
                    param = "t"
                elif (disc, pcat, pnum) == (0, 2, 22):
                    param = "gust"
                elif (disc, pcat, pnum) == (0, 3, 1):
                    param = "mslp"
                else:
                    param = f"p_{disc}_{pcat}_{pnum}"

                ltype = ec.codes_get(gid, "typeOfLevel")
                lvl = int(ec.codes_get(gid, "level"))
                uv_rel = int(ec.codes_get(gid, "uvRelativeToGrid")) if ec.codes_is_defined(gid, "uvRelativeToGrid") else 0

                for pname, (gidx, glat, glon) in pt_map.items():
                    rows.append((
                        model_tag,
                        reftime.strftime("%Y-%m-%d %H:%M:%S"),
                        step_min,
                        valid_utc.strftime("%Y-%m-%d %H:%M:%S"),
                        param,
                        ltype,
                        lvl,
                        uv_rel,
                        pname,
                        glat,
                        glon,
                        float(vals[gidx]),
                    ))
            finally:
                ec.codes_release(gid)

    df = pd.DataFrame(rows, columns=[
        "model", "reftime_utc", "step_min", "valid_utc", "param",
        "level_type", "level_val", "uv_rel_grid", "point", "lat_grid", "lon_grid", "value"
    ])
    print(f"    parsed {msg_count} GRIB messages -> {len(df)} rows in {time.time()-t0:.1f}s", flush=True)
    return df


def build_jobs(token: str) -> list[dict]:
    rt_from_mj = "2026-05-01T00:00:00Z"
    rt_to_mj   = "2026-06-30T23:59:59Z"
    rt_from_m  = "2026-05-01T00:00:00Z"
    rt_to_m    = "2026-05-31T23:59:59Z"
    rt_from_j  = "2026-06-01T00:00:00Z"
    rt_to_j    = "2026-06-30T23:59:59Z"
    sample_q = "reftime:>=2026-06-15 00:00:00,<=2026-06-15 23:59:59"

    U_V = [(0, 2, 2), (0, 2, 3)]
    U_V_T = [(0, 2, 2), (0, 2, 3), (0, 0, 0)]

    lv_10m = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 103 and lv.get("value") == 10
    lv_2m  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 103 and lv.get("value") == 2
    lv_925 = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 100 and lv.get("value") == 92500
    lv_ml  = lambda v1: (lambda lv: lv.get("style") == "GRIB2D" and lv.get("l1") == 150 and lv.get("value1") == v1)

    jobs = []

    # 1. ICON_2I_RUC 06z daytime curve (0,2,4,6,8,10,12h) -> 07,09,11,13,15,17,19 solare
    it_ruc = get_items(token, "ICON_2I_RUC", sample_q)
    jobs.append({
        "name": "01_icon_ruc_06z_mj26",
        "model": "ICON_RUC_06Z",
        "dataset": "ICON_2I_RUC",
        "from": rt_from_mj, "to": rt_to_mj,
        "filters": {
            "run": select_runs(it_ruc, [360]),
            "product": select_products(it_ruc, U_V),
            "level": select_levels(it_ruc, [lv_10m]),
            "timerange": select_timeranges_inst(it_ruc, [0, 2, 4, 6, 8, 10, 12]),
        },
    })

    # 2. ICON_2I_RUC t0 across 6 runs (03,06,09,12,15,18 UTC) -> 04,07,10,13,16,19 solare
    jobs.append({
        "name": "02_icon_ruc_t0_6runs_mj26",
        "model": "ICON_RUC_T0",
        "dataset": "ICON_2I_RUC",
        "from": rt_from_mj, "to": rt_to_mj,
        "filters": {
            "run": select_runs(it_ruc, [180, 360, 540, 720, 900, 1080]),
            "product": select_products(it_ruc, U_V),
            "level": select_levels(it_ruc, [lv_10m]),
            "timerange": select_timeranges_inst(it_ruc, [0]),
        },
    })

    # 3. ICON_2I_SURFACE_PRESSURE_LEVELS 00z full run (0,8,10,12,14,16,18h) -> 01,09,11,13,15,17,19 solare
    it_ic = get_items(token, "ICON_2I_SURFACE_PRESSURE_LEVELS", sample_q)
    jobs.append({
        "name": "03_icon_2i_00z_mj26",
        "model": "ICON_2I_00Z",
        "dataset": "ICON_2I_SURFACE_PRESSURE_LEVELS",
        "from": rt_from_mj, "to": rt_to_mj,
        "filters": {
            "run": select_runs(it_ic, [0]),
            "product": select_products(it_ic, U_V),
            "level": select_levels(it_ic, [lv_10m]),
            "timerange": select_timeranges_inst(it_ic, [0, 8, 10, 12, 14, 16, 18]),
        },
    })

    # 4. WRF_DA_ITA 2.5km + radar (00z hourly daytime + 925 hPa)
    it_wda = get_items(token, "WRF_DA_ITA", sample_q)
    jobs.append({
        "name": "04_wrf_da_ita_00z_mj26",
        "model": "WRF_DA_ITA_00Z",
        "dataset": "WRF_DA_ITA",
        "from": rt_from_mj, "to": rt_to_mj,
        "filters": {
            "run": select_runs(it_wda, [0]),
            "product": select_products(it_wda, U_V_T),
            "level": select_levels(it_wda, [lv_10m, lv_2m, lv_925]),
            "timerange": select_timeranges_inst(it_wda, [0, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]),
        },
    })

    # 5 & 6. WRF 1.5km (ItaliaMeteo-CIMA-LaMMA) 00z MAY & JUN
    it_wrf = get_items(token, "WRF", sample_q)
    wrf_filters = {
        "run": select_runs(it_wrf, [0]),
        "product": select_products(it_wrf, U_V),
        "level": select_levels(it_wrf, [lv_10m]),
        "timerange": select_timeranges_inst(it_wrf, [0, 7, 9, 11, 13, 15, 17, 19]),
    }
    jobs.append({"name": "05_wrf_15km_00z_may26", "model": "WRF_15KM_00Z", "dataset": "WRF", "from": rt_from_m, "to": rt_to_m, "filters": wrf_filters})
    jobs.append({"name": "06_wrf_15km_00z_jun26", "model": "WRF_15KM_00Z", "dataset": "WRF", "from": rt_from_j, "to": rt_to_j, "filters": wrf_filters})

    # 7 & 8. MOLOCH 1.2km (ISAC-CNR) 03z MAY & JUN
    it_mol = get_items(token, "MOLOCH", sample_q)
    mol_filters = {
        "product": select_products(it_mol, U_V),
        "level": select_levels(it_mol, [lv_10m]),
        "timerange": select_timeranges_inst(it_mol, [0, 6, 8, 10, 12, 14]),
    }
    jobs.append({"name": "07_moloch_12km_03z_may26", "model": "MOLOCH_12KM_03Z", "dataset": "MOLOCH", "from": rt_from_m, "to": rt_to_m, "filters": mol_filters})
    jobs.append({"name": "08_moloch_12km_03z_jun26", "model": "MOLOCH_12KM_03Z", "dataset": "MOLOCH", "from": rt_from_j, "to": rt_to_j, "filters": mol_filters})

    # 9. ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS (05z & 11z +60m -> valid 06z=07:00 sol & 12z=13:00 sol)
    it_as = get_items(token, "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", sample_q)
    jobs.append({
        "name": "09_icon_assim_surf_06_12z_mj26",
        "model": "ICON_ASSIM_SURF",
        "dataset": "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS",
        "from": rt_from_mj, "to": rt_to_mj,
        "filters": {
            "run": select_runs(it_as, [300, 660]),
            "product": select_products(it_as, U_V_T),
            "level": select_levels(it_as, [lv_10m, lv_2m, lv_925]),
            "timerange": select_timeranges_inst(it_as, [1]),
        },
    })

    # 10. ICON_2I_ASSIM_MODEL_LEVELS (05z +60m -> valid 06z=07:00 sol morning t0 profile, 4 low levels: 65,62,59,55)
    it_aml = get_items(token, "ICON_2I_ASSIM_MODEL_LEVELS", sample_q)
    jobs.append({
        "name": "10_icon_assim_ml_06z_mj26",
        "model": "ICON_ASSIM_ML",
        "dataset": "ICON_2I_ASSIM_MODEL_LEVELS",
        "from": rt_from_mj, "to": rt_to_mj,
        "filters": {
            "run": select_runs(it_aml, [300]),
            "product": select_products(it_aml, U_V_T),
            "level": select_levels(it_aml, [lv_ml(65), lv_ml(62), lv_ml(59), lv_ml(55)]),
            "timerange": select_timeranges_inst(it_aml, [1]),
        },
    })

    return jobs


def main():
    email = os.environ["METEOHUB_EMAIL"]
    pw = os.environ["METEOHUB_PASSWORD"]
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None

    token = login(email, pw)
    print("Login MeteoHub OK.", flush=True)
    jobs = build_jobs(token)

    for j in jobs:
        if only and j["name"] not in only:
            continue
        out_pq = os.path.join(OUT_DIR, f"{j['name']}.parquet")
        if os.path.exists(out_pq):
            print(f"[SKIP] {j['name']} already exists ({out_pq})", flush=True)
            continue

        print(f"\n>>> Running job: {j['name']} ({j['dataset']})", flush=True)
        for k, v in j["filters"].items():
            print(f"    filter {k}: {len(v)} items", flush=True)
            if len(v) == 0:
                raise ValueError(f"Empty filter {k} for {j['name']}!")

        grib_path = f"/tmp/{j['name']}.grib"
        req_id = None
        try:
            # Refresh token before each job
            token = login(email, pw)
            req_id = submit_and_download(token, j["name"], j["dataset"], j["from"], j["to"], j["filters"], grib_path)
            df = parse_grib_points(grib_path, j["model"])
            df.to_parquet(out_pq, index=False)
            print(f"  [SAVED] {out_pq} ({len(df)} rows)", flush=True)
        finally:
            if os.path.exists(grib_path):
                os.remove(grib_path)
            if req_id:
                try:
                    requests.delete(f"{BASE_URL}/api/requests/{req_id}", headers=get_headers(token), timeout=20)
                    print(f"  [CLEANED] remote request {req_id} deleted", flush=True)
                except Exception as e:
                    print(f"  [WARN] failed deleting {req_id}: {e}", flush=True)


if __name__ == "__main__":
    main()

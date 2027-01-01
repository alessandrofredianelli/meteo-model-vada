import os
import sys
import time
import json
import requests
import numpy as np
import pandas as pd
import eccodes as ec

BASE_URL = "https://meteohub.agenziaitaliameteo.it"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "data_lake", "meteohub_nwp_full")
os.makedirs(OUT_DIR, exist_ok=True)

POINTS = {
    "vada":       (43.350, 10.450),
    "off_10w":    (43.350, 10.325),
    "off_25nw":   (43.480, 10.180),
    "inland_12e": (43.350, 10.600),
    "gorgona":    (43.430,  9.900),
}

# WMO GRIB2 parameter triplet -> clean name
PARAM_NAMES = {
    (0, 0, 0):   "t",
    (0, 0, 6):   "td",
    (0, 0, 10):  "lhf",
    (0, 0, 11):  "shf",
    (0, 1, 1):   "rh",
    (0, 2, 2):   "u",
    (0, 2, 3):   "v",
    (0, 2, 22):  "gust",
    (0, 3, 1):   "mslp",
    (0, 3, 18):  "hpbl",
    (0, 4, 7):   "swdown",
    (0, 4, 9):   "sw_net",
    (0, 4, 198): "sw_dir",
    (0, 4, 199): "sw_diff",
    (0, 6, 1):   "cld_tot",
    (10, 3, 0):  "sst",
}


def login(email: str, password: str) -> str:
    r = requests.post(f"{BASE_URL}/auth/login", json={"username": email, "password": password}, timeout=25)
    r.raise_for_status()
    return r.json()


def get_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def get_items(token: str, dataset: str, sample_q: str) -> dict:
    r = requests.get(
        f"{BASE_URL}/api/fields",
        params={"datasets": dataset, "q": sample_q},
        headers=get_headers(token),
        timeout=45,
    )
    r.raise_for_status()
    return r.json().get("items", {})


def select_products(items: dict, triples: list[tuple[int, int, int]]) -> list[dict]:
    wanted = set(triples)
    return [p for p in items.get("product", []) if (p.get("discipline"), p.get("category"), p.get("number")) in wanted]


def select_levels(items: dict, predicates) -> list[dict]:
    return [lv for lv in items.get("level", []) if any(pred(lv) for pred in predicates)]


def select_runs(items: dict, minutes: list[int]) -> list[dict]:
    s = set(minutes)
    return [x for x in items.get("run", []) if x.get("value") in s]


def select_timeranges_inst(items: dict, hours: list[int], include_max_gust: bool = False) -> list[dict]:
    target_mins = set(h * 60 for h in hours)
    out = []
    for tr in items.get("timerange", []):
        st = tr.get("stat_type")
        if st != 254 and not (include_max_gust and st == 2):
            continue
        slen = tr.get("step_len")
        sunit = tr.get("step_unit")
        if slen is None:
            continue
        if slen == 0:
            mins = 0
        elif sunit == 0:
            mins = slen
        elif sunit == 1:
            mins = slen * 60
        elif sunit == 13:
            mins = slen // 60
        else:
            continue
        if mins in target_mins:
            out.append(tr)
    return out


def submit_and_download(email: str, pw: str, job_name: str, dataset: str, dt_from: str, dt_to: str, filters: dict, grib_path: str) -> int:
    token = login(email, pw)
    h = get_headers(token)

    rr0 = requests.get(f"{BASE_URL}/api/requests", headers=h, timeout=30)
    rr0.raise_for_status()
    existing = [
        x for x in rr0.json()
        if x.get("name") == job_name and str(x.get("status", "")).upper() not in ("ERROR", "FAILED", "FAILURE", "ABORTED")
    ]
    if existing:
        existing.sort(key=lambda x: x.get("id", 0), reverse=True)
        req_id = existing[0]["id"]
        print(f"  [{job_name}] resuming request_id={req_id} (status={existing[0].get('status')})", flush=True)
    else:
        # Remove empty filter lists cleanly
        clean_filters = {k: v for k, v in filters.items() if v}
        payload = {
            "request_name": job_name,
            "dataset_names": [dataset],
            "reftime": {"from": dt_from, "to": dt_to},
            "filters": clean_filters,
        }
        while True:
            token = login(email, pw)
            h = get_headers(token)
            r = requests.post(f"{BASE_URL}/api/data", json=payload, headers=h, timeout=45)
            if r.status_code == 429 or (r.status_code in (400, 403, 429) and any(w in r.text.lower() for w in ("quota", "limit", "hour", "too many", "rate"))):
                print(f"  [{job_name}] rate-limit/quota ({r.status_code}): {r.text[:200]} — sleeping 300s...", flush=True)
                time.sleep(300)
                continue
            if r.status_code not in (200, 201, 202):
                raise RuntimeError(f"POST /api/data failed ({r.status_code}): {r.text[:500]}")
            req_id = r.json().get("request_id")
            print(f"  [{job_name}] queued ({r.status_code}): request_id={req_id}", flush=True)
            break

    filename = None
    t0 = time.time()
    last_log = -999
    while time.time() - t0 < 2400:
        if time.time() - t0 > 600 and int(time.time() - t0) % 600 < 15:
            token = login(email, pw)
            h = get_headers(token)
        rr = requests.get(f"{BASE_URL}/api/requests", headers=h, timeout=30)
        if rr.status_code == 401:
            token = login(email, pw)
            h = get_headers(token)
            continue
        rr.raise_for_status()
        matches = [x for x in rr.json() if x.get("id") == req_id]
        if not matches:
            time.sleep(8)
            continue
        cur = matches[0]
        st = str(cur.get("status", "")).upper()
        if st in ("DONE", "COMPLETED", "SUCCESS"):
            filename = cur.get("fileoutput") or cur.get("output") or cur.get("filename")
            print(f"  [{job_name}] DONE in {time.time()-t0:.1f}s | file={filename}", flush=True)
            break
        elif st in ("ERROR", "FAILED", "FAILURE", "ABORTED"):
            raise RuntimeError(f"Request {job_name} (id={req_id}) FAILED: {json.dumps({k:v for k,v in cur.items() if k!='args'})[:400]}")
        else:
            if time.time() - last_log >= 60:
                print(f"  [{job_name}] status={st} ({time.time()-t0:.0f}s)...", flush=True)
                last_log = time.time()
        time.sleep(8)

    if not filename:
        raise TimeoutError(f"Timeout for {job_name} (id={req_id})")

    t_dl = time.time()
    token = login(email, pw)
    h = get_headers(token)
    with requests.get(f"{BASE_URL}/api/data/{filename}", headers=h, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        tot = 0
        with open(grib_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    tot += len(chunk)
    print(f"  [{job_name}] downloaded {tot/(1024*1024):.1f} MB in {time.time()-t_dl:.1f}s", flush=True)
    return req_id


def parse_grib_points(grib_path: str, model_tag: str, include_member: bool = False) -> pd.DataFrame:
    rows = []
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
                    pt_map = {}
                    for pname, (plat, plon) in POINTS.items():
                        nn = ec.codes_grib_find_nearest(gid, plat, plon)[0]
                        pt_map[pname] = (int(nn.index), float(nn.lat), float(nn.lon))
                    idx_cache[gsig] = pt_map

                pt_map = idx_cache[gsig]
                vals = ec.codes_get_values(gid)

                data_date = ec.codes_get(gid, "dataDate")
                data_time = ec.codes_get(gid, "dataTime")
                reftime = pd.Timestamp(f"{data_date:08d}{data_time:04d}", tz="UTC")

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
                valid_sol = (valid_utc + pd.Timedelta(hours=1)).tz_localize(None)

                disc = ec.codes_get(gid, "discipline")
                pcat = ec.codes_get(gid, "parameterCategory")
                pnum = ec.codes_get(gid, "parameterNumber")
                param = PARAM_NAMES.get((disc, pcat, pnum), f"p_{disc}_{pcat}_{pnum}")

                ltype = ec.codes_get(gid, "typeOfLevel")
                lvl = int(ec.codes_get(gid, "level"))
                member = int(ec.codes_get(gid, "perturbationNumber")) if (include_member and ec.codes_is_defined(gid, "perturbationNumber")) else 0

                for pname, (gidx, glat, glon) in pt_map.items():
                    v = float(vals[gidx])
                    if abs(v) > 1e15:
                        v = np.nan
                    rows.append((
                        model_tag,
                        reftime.strftime("%Y-%m-%d %H:%M:%S"),
                        step_min,
                        valid_sol.strftime("%Y-%m-%d %H:%M:%S"),
                        member,
                        param,
                        ltype,
                        lvl,
                        pname,
                        v,
                    ))
            finally:
                ec.codes_release(gid)

    df = pd.DataFrame(rows, columns=[
        "model", "reftime_utc", "step_min", "dt_solare", "member",
        "param", "level_type", "level_val", "point", "value"
    ])
    print(f"    parsed {msg_count} GRIB msgs -> {len(df)} rows in {time.time()-t0:.1f}s", flush=True)
    return df


def build_lot_jobs(token: str, lot: str) -> list[dict]:
    sample_q26 = "reftime:>=2026-06-15 00:00:00,<=2026-06-15 23:59:59"
    sample_q25 = "reftime:>=2025-07-15 00:00:00,<=2025-07-15 23:59:59"

    lv_surf = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 1 and (lv.get("value") in (0, None))
    lv_msl  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 101 and (lv.get("value") in (0, None))
    lv_2m   = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 103 and lv.get("value") == 2
    lv_10m  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 103 and lv.get("value") == 10
    lv_100m = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 103 and lv.get("value") == 100
    lv_950  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 100 and lv.get("value") == 95000
    lv_925  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 100 and lv.get("value") == 92500
    lv_850  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 100 and lv.get("value") == 85000
    lv_ml_d = lambda v1: (lambda lv: lv.get("style") == "GRIB2D" and lv.get("l1") == 150 and lv.get("value1") == v1)
    lv_ml_s = lambda v1: (lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 150 and lv.get("value") == v1)

    # Verified per-msg sizes: ICON ~1.1 MB, WRF ~1.45 MB, MOLOCH ~1.39 MB. Keep every request <= 750 MB!
    P26_4 = [
        ("p1_aprmay", "2026-04-01T00:00:00Z", "2026-05-20T23:59:59Z"),  # 50d
        ("p2_mayjul", "2026-05-21T00:00:00Z", "2026-07-09T23:59:59Z"),  # 50d
        ("p3_julaug", "2026-07-10T00:00:00Z", "2026-08-29T23:59:59Z"),  # 51d
        ("p4_sepoct", "2026-08-30T00:00:00Z", "2026-10-19T23:59:59Z"),  # 51d
    ]
    P26_5 = [
        ("c1_apr",   "2026-04-01T00:00:00Z", "2026-05-10T23:59:59Z"),  # 40d
        ("c2_may",   "2026-05-11T00:00:00Z", "2026-06-19T23:59:59Z"),  # 40d
        ("c3_jun",   "2026-06-20T00:00:00Z", "2026-07-29T23:59:59Z"),  # 40d
        ("c4_aug",   "2026-07-30T00:00:00Z", "2026-09-07T23:59:59Z"),  # 40d
        ("c5_sepoct","2026-09-08T00:00:00Z", "2026-10-19T23:59:59Z"),  # 42d
    ]

    jobs = []

    if lot == "lotto2":
        # 2A: ICON-2I-ASSIM MODEL LEVELS at 10:00 solar (run 08Z=480 +60m -> 09Z=10:00 sol; 07:00 sol already downloaded!)
        # 4 levels (65,62,59,55) x 3 vars (u,v,t) = 12 msgs/day x 50d = 600 msgs (~660 MB/req)
        it_aml = get_items(token, "ICON_2I_ASSIM_MODEL_LEVELS", sample_q26)
        f_aml = {
            "run": select_runs(it_aml, [480]),
            "product": select_products(it_aml, [(0, 2, 2), (0, 2, 3), (0, 0, 0)]),
            "level": select_levels(it_aml, [lv_ml_d(65), lv_ml_d(62), lv_ml_d(59), lv_ml_d(55)]),
            "timerange": select_timeranges_inst(it_aml, [1]),
        }
        for tag, d0, d1 in P26_4:
            jobs.append({"name": f"l2_assim_ml10h_{tag}", "model": "ICON_ASSIM_ML_10H", "dataset": "ICON_2I_ASSIM_MODEL_LEVELS", "from": d0, "to": d1, "filters": f_aml})

        # 2B: ICON-2I-ASSIM SURF/PRESS at 07:00 & 13:00 solar (runs 05Z=300, 11Z=660 +60m):
        # MSLP (1) + RH2m (1) + T2m (1) + u/v/T 850hPa (3) = 6 msgs/run x 2 runs = 12 msgs/day x 50d = 600 msgs (~670 MB/req)
        it_as = get_items(token, "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", sample_q26)
        f_as = {
            "run": select_runs(it_as, [300, 660]),
            "product": select_products(it_as, [(0, 3, 1), (0, 1, 1), (0, 0, 0), (0, 2, 2), (0, 2, 3)]),
            "level": select_levels(it_as, [lv_msl, lv_2m, lv_850]),
            "timerange": select_timeranges_inst(it_as, [1]),
        }
        for tag, d0, d1 in P26_4:
            jobs.append({"name": f"l2_assim_sf_mslp850_{tag}", "model": "ICON_ASSIM_SF_EXT", "dataset": "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", "from": d0, "to": d1, "filters": f_as})

    elif lot == "lotto3":
        # 3A: WRF 1.5 km physics (00Z at +6h=07sol and +12h=13sol): HPBL, SST, MSLP, SWDOWN, T2m, RH2m, gust -> ~14 msgs/day x 40d = 560 msgs (~810 MB -> use 7 vars = 12-14 msgs/day)
        it_wrf = get_items(token, "WRF", sample_q26)
        f_wrf_phys = {
            "run": select_runs(it_wrf, [0]),
            "product": select_products(it_wrf, [(0, 3, 18), (10, 3, 0), (0, 3, 1), (0, 4, 7), (0, 0, 0), (0, 1, 1), (0, 2, 22)]),
            "level": select_levels(it_wrf, [lv_surf, lv_msl, lv_2m, lv_10m]),
            "timerange": select_timeranges_inst(it_wrf, [6, 12]),
        }
        for tag, d0, d1 in P26_5:
            jobs.append({"name": f"l3_wrf15_phys_{tag}", "model": "WRF15_PHYS", "dataset": "WRF", "from": d0, "to": d1, "filters": f_wrf_phys})

        # 3B: WRF 1.5 km D-1 12Z run (steps +24,+26,+28h = 13,15,17 sol next day) u/v 10m -> 6 msgs/day x 67d = 402 msgs (~580 MB)
        f_wrf_12z = {
            "run": select_runs(it_wrf, [720]),
            "product": select_products(it_wrf, [(0, 2, 2), (0, 2, 3)]),
            "level": select_levels(it_wrf, [lv_10m]),
            "timerange": select_timeranges_inst(it_wrf, [24, 26, 28]),
        }
        for tag, d0, d1 in [
            ("aprmay", "2026-03-31T12:00:00Z", "2026-06-05T23:59:59Z"),
            ("junaug", "2026-06-06T00:00:00Z", "2026-08-15T23:59:59Z"),
            ("sepoct", "2026-08-16T00:00:00Z", "2026-10-19T23:59:59Z"),
        ]:
            jobs.append({"name": f"l3_wrf15_12z_{tag}", "model": "WRF15_12Z", "dataset": "WRF", "from": d0, "to": d1, "filters": f_wrf_12z})

        # 3C: MOLOCH-ISAC 1.2 km (03Z) on missing Apr + Jul-Oct 2026: u/v 10m + 100m + MSLP at +8,+10,+12h (12,14,16 sol) -> 15 msgs/day x 35d = 525 msgs (~730 MB)
        it_mol = get_items(token, "MOLOCH", sample_q26)
        f_mol = {
            "product": select_products(it_mol, [(0, 2, 2), (0, 2, 3), (0, 3, 1)]),
            "level": select_levels(it_mol, [lv_msl, lv_10m, lv_100m]),
            "timerange": select_timeranges_inst(it_mol, [8, 10, 12]),
        }
        for tag, d0, d1 in [
            ("apr26",    "2026-04-01T00:00:00Z", "2026-04-30T23:59:59Z"),
            ("jul26",    "2026-07-01T00:00:00Z", "2026-07-31T23:59:59Z"),
            ("aug26",    "2026-08-01T00:00:00Z", "2026-08-31T23:59:59Z"),
            ("sepoct26", "2026-09-01T00:00:00Z", "2026-10-19T23:59:59Z"),
        ]:
            jobs.append({"name": f"l3_moloch12_{tag}", "model": "MOLOCH12_EXT", "dataset": "MOLOCH", "from": d0, "to": d1, "filters": f_mol})

    elif lot == "lotto4":
        # 4A: ICON-2I multi-run (00Z +12h & 12Z +24h = 13:00 solar) MODEL LEVELS (65,59,55 = 10/300/700m, u/v/t)
        # 2 runs x 9 msgs = 18 msgs/day x 40d = 720 msgs (~790 MB) -> use 35-day chunks (~690 MB)
        it_iml = get_items(token, "ICON_2I_MODEL_LEVELS", sample_q26)
        f_iml = {
            "run": select_runs(it_iml, [0, 720]),
            "product": select_products(it_iml, [(0, 2, 2), (0, 2, 3), (0, 0, 0)]),
            "level": select_levels(it_iml, [lv_ml_s(65), lv_ml_s(59), lv_ml_s(55)]),
            "timerange": select_timeranges_inst(it_iml, [12, 24]),
        }
        for tag, d0, d1 in P26_5:
            jobs.append({"name": f"l4_icon2i_ml_mr_{tag}", "model": "ICON2I_ML_MR", "dataset": "ICON_2I_MODEL_LEVELS", "from": d0, "to": d1, "filters": f_iml})

        # 4B: ICON-2I D-1 12Z run 10m wind + MSLP (steps +24,+26,+28h = 13,15,17 sol) -> 9 msgs/day x 67d = 603 msgs (~680 MB)
        it_ic = get_items(token, "ICON_2I_SURFACE_PRESSURE_LEVELS", sample_q26)
        f_ic12 = {
            "run": select_runs(it_ic, [720]),
            "product": select_products(it_ic, [(0, 2, 2), (0, 2, 3), (0, 3, 1)]),
            "level": select_levels(it_ic, [lv_10m, lv_msl]),
            "timerange": select_timeranges_inst(it_ic, [24, 26, 28]),
        }
        for tag, d0, d1 in [
            ("aprmay", "2026-03-31T12:00:00Z", "2026-06-05T23:59:59Z"),
            ("junaug", "2026-06-06T00:00:00Z", "2026-08-15T23:59:59Z"),
            ("sepoct", "2026-08-16T00:00:00Z", "2026-10-19T23:59:59Z"),
        ]:
            jobs.append({"name": f"l4_icon2i_12z_{tag}", "model": "ICON2I_12Z", "dataset": "ICON_2I_SURFACE_PRESSURE_LEVELS", "from": d0, "to": d1, "filters": f_ic12})

        # 4C: ICON-2I-EPS Option B (20 members + ctrl = 21, run 21Z, u/v 10m + MSLP at +14,+17h = 12,15 sol)
        # 21 members x 3 vars x 2 steps = 126 msgs/day (~148 MB/day -> max 5 days per request = ~740 MB!)
        # Select tight 4-5 day windows covering ALL 8 maestrale_rotazione, ALL 2 no_rotazione, and dense maestrale_forte clusters!
        it_eps = get_items(token, "ICON_2I_EPS", sample_q26)
        f_eps = {
            "run": select_runs(it_eps, [1260]),
            "product": select_products(it_eps, [(0, 2, 2), (0, 2, 3), (0, 3, 1)]),
            "level": select_levels(it_eps, [lv_10m, lv_msl]),
            "timerange": select_timeranges_inst(it_eps, [14, 17]),
        }
        # Reftime is D-1 21Z for target day D!
        # Read 2026 rotazione + no_rotazione dates dynamically and pack into <=5-day windows
        db26 = pd.read_csv(os.path.join(BASE_DIR, "data_lake", "vada_lamma_regimes_db_2026.csv"))
        key_dates = sorted(db26[db26["regime"].isin(["maestrale_rotazione", "no_rotazione"])]["date"].tolist())
        # Add 2 high-density forte windows (June 17-22 & July 17-21)
        # Cluster key_dates (shifted -1 day for 21Z reftime) into windows of max span 4 days
        reftimes = sorted(set((pd.Timestamp(d) - pd.Timedelta(days=1)).strftime("%Y-%m-%d") for d in key_dates))
        windows = []
        for rt in reftimes:
            if not windows or (pd.Timestamp(rt) - pd.Timestamp(windows[-1][0])).days > 4:
                windows.append([rt, rt])
            else:
                windows[-1][1] = rt
        # Also include a pure forte cluster (2026-06-17..2026-06-21) if not already covered
        windows.append(["2026-06-16", "2026-06-20"])
        for wi, (w0, w1) in enumerate(windows, 1):
            jobs.append({
                "name": f"l4_eps_key_{wi:02d}_{w0.replace('-','')}",
                "model": "ICON_EPS_21Z",
                "dataset": "ICON_2I_EPS",
                "from": f"{w0}T00:00:00Z",
                "to": f"{w1}T23:59:59Z",
                "filters": f_eps,
                "include_member": True,
            })

    elif lot == "lotto5_2025":
        # 2025 Apr-May from archive ICON_2I_ASSIM_all2km (through May 26)
        sample_q25_am = "reftime:>=2025-05-15 00:00:00,<=2025-05-15 23:59:59"
        it_all25 = get_items(token, "ICON_2I_ASSIM_all2km", sample_q25_am)
        f_aml25_am = {
            "run": select_runs(it_all25, [300]),  # 07:00 solar
            "product": select_products(it_all25, [(0, 2, 2), (0, 2, 3), (0, 0, 0)]),
            "level": select_levels(it_all25, [lv_ml_d(65), lv_ml_d(62), lv_ml_d(59), lv_ml_d(55)]),
            "timerange": select_timeranges_inst(it_all25, [1]),
        }
        jobs.append({"name": "l5_assim_ml07_aprmay25", "model": "ICON_ASSIM_ML_25", "dataset": "ICON_2I_ASSIM_all2km", "from": "2025-04-01T00:00:00Z", "to": "2025-05-26T23:59:59Z", "filters": f_aml25_am})

        # 2025 operational extension (May 28 - Oct 31, 2025): ICON-ASSIM ML 07h + SURF MSLP/T2m/RH2m/850 + MOLOCH 1.2 km
        P25_3 = [
            ("jun25",   "2025-05-28T00:00:00Z", "2025-07-15T23:59:59Z"),  # 49d
            ("julaug25","2025-07-16T00:00:00Z", "2025-09-05T23:59:59Z"),  # 52d
            ("sepoct25","2025-09-06T00:00:00Z", "2025-10-31T23:59:59Z"),  # 56d
        ]
        it_aml25 = get_items(token, "ICON_2I_ASSIM_MODEL_LEVELS", sample_q25)
        f_aml25 = {
            "run": select_runs(it_aml25, [300]),  # 07:00 solar (12 msgs/day x 50d = 600 msgs ~660 MB)
            "product": select_products(it_aml25, [(0, 2, 2), (0, 2, 3), (0, 0, 0)]),
            "level": select_levels(it_aml25, [lv_ml_d(65), lv_ml_d(62), lv_ml_d(59), lv_ml_d(55)]),
            "timerange": select_timeranges_inst(it_aml25, [1]),
        }
        for tag, d0, d1 in P25_3:
            jobs.append({"name": f"l5_assim_ml07_{tag}", "model": "ICON_ASSIM_ML_25", "dataset": "ICON_2I_ASSIM_MODEL_LEVELS", "from": d0, "to": d1, "filters": f_aml25})

        it_as25 = get_items(token, "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", sample_q25)
        f_as25 = {
            "run": select_runs(it_as25, [300, 660]),  # 07h & 13h solar -> 12 msgs/day x 50d ~660 MB
            "product": select_products(it_as25, [(0, 3, 1), (0, 1, 1), (0, 0, 0), (0, 2, 2), (0, 2, 3)]),
            "level": select_levels(it_as25, [lv_msl, lv_2m, lv_850]),
            "timerange": select_timeranges_inst(it_as25, [1]),
        }
        for tag, d0, d1 in P25_3:
            jobs.append({"name": f"l5_assim_sf_{tag}", "model": "ICON_ASSIM_SF_25", "dataset": "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", "from": d0, "to": d1, "filters": f_as25})

        # MOLOCH 1.2 km Apr-Oct 2025 (u/v 10m + MSLP at +8,+10,+12h = 9 msgs/day x 55d = 495 msgs ~690 MB)
        it_mol25 = get_items(token, "MOLOCH", sample_q25)
        f_mol25 = {
            "product": select_products(it_mol25, [(0, 2, 2), (0, 2, 3), (0, 3, 1)]),
            "level": select_levels(it_mol25, [lv_msl, lv_10m]),
            "timerange": select_timeranges_inst(it_mol25, [8, 10, 12]),
        }
        for tag, d0, d1 in [
            ("aprmay25", "2025-04-01T00:00:00Z", "2025-05-31T23:59:59Z"),
            ("junjul25", "2025-06-01T00:00:00Z", "2025-07-31T23:59:59Z"),
            ("augoct25", "2025-08-01T00:00:00Z", "2025-10-31T23:59:59Z"),
        ]:
            jobs.append({"name": f"l5_moloch12_{tag}", "model": "MOLOCH12_25", "dataset": "MOLOCH", "from": d0, "to": d1, "filters": f_mol25})

    elif lot == "lotto_eps_2025":
        # All 17 maestrale_rotazione + no_rotazione days of 2025 packed into 9 tight <=5d windows (<=550 MB each)
        it_fc = get_items(token, "ICON_2I_FCENS", "reftime:>=2025-05-15 00:00:00,<=2025-05-15 23:59:59")
        f_fc = {
            "run": select_runs(it_fc, [1260]),
            "product": select_products(it_fc, [(0, 2, 2), (0, 2, 3), (0, 3, 1)]),
            "level": select_levels(it_fc, [lv_10m, lv_msl]),
            "timerange": select_timeranges_inst(it_fc, [14, 17]),
        }
        for tag, d0, d1 in [
            ("01_20250331", "2025-03-31T00:00:00Z", "2025-04-01T23:59:59Z"),  # targets 04-01, 04-02 (no_rot)
            ("02_20250515", "2025-05-15T00:00:00Z", "2025-05-15T23:59:59Z"),  # target  05-16 (no_rot)
            ("03_20250523", "2025-05-23T00:00:00Z", "2025-05-23T23:59:59Z"),  # target  05-24 (rot)
        ]:
            jobs.append({"name": f"l5_eps25_{tag}", "model": "ICON_EPS_21Z", "dataset": "ICON_2I_FCENS", "from": d0, "to": d1, "filters": f_fc, "include_member": True})

        it_ep = get_items(token, "ICON_2I_EPS", "reftime:>=2025-06-16 00:00:00,<=2025-06-16 23:59:59")
        f_ep = {
            "run": select_runs(it_ep, [1260]),
            "product": select_products(it_ep, [(0, 2, 2), (0, 2, 3), (0, 3, 1)]),
            "level": select_levels(it_ep, [lv_10m, lv_msl]),
            "timerange": select_timeranges_inst(it_ep, [14, 17]),
        }
        for tag, d0, d1 in [
            ("04_20250616", "2025-06-16T00:00:00Z", "2025-06-17T23:59:59Z"),  # targets 06-17 (no_rot), 06-18 (rot)
            ("05_20250708", "2025-07-08T00:00:00Z", "2025-07-08T23:59:59Z"),  # target  07-09 (rot)
            ("06_20250724", "2025-07-24T00:00:00Z", "2025-07-27T23:59:59Z"),  # targets 07-25, 07-28 (rot) + 2 controls
            ("07_20250802", "2025-08-02T00:00:00Z", "2025-08-02T23:59:59Z"),  # target  08-03 (rot)
            ("08_20250927", "2025-09-27T00:00:00Z", "2025-10-01T23:59:59Z"),  # targets 09-28,09-29(rot) + 10-01,10-02(no_rot)
            ("09_20251015", "2025-10-15T00:00:00Z", "2025-10-17T23:59:59Z"),  # targets 10-16(no_rot) + 10-17,10-18(rot)
        ]:
            jobs.append({"name": f"l5_eps25_{tag}", "model": "ICON_EPS_21Z", "dataset": "ICON_2I_EPS", "from": d0, "to": d1, "filters": f_ep, "include_member": True})

    return jobs


def main():
    email = os.environ["METEOHUB_EMAIL"]
    pw = os.environ["METEOHUB_PASSWORD"]
    lots = sys.argv[1:] if len(sys.argv) > 1 else ["lotto2", "lotto3", "lotto4", "lotto5_2025"]

    for lot in lots:
        print(f"\n================ {lot.upper()} ================", flush=True)
        token = login(email, pw)
        jobs = build_lot_jobs(token, lot)
        print(f"Prepared {len(jobs)} jobs for {lot}: {[j['name'] for j in jobs]}", flush=True)
        for j in jobs:
            out_pq = os.path.join(OUT_DIR, f"{j['name']}.parquet")
            if os.path.exists(out_pq):
                print(f"[SKIP] {j['name']} already exists", flush=True)
                continue
            print(f"\n>>> Running job: {j['name']} ({j['dataset']} {j['from']} -> {j['to']})", flush=True)
            grib_path = f"/tmp/{j['name']}.grib"
            req_id = None
            try:
                req_id = submit_and_download(email, pw, j["name"], j["dataset"], j["from"], j["to"], j["filters"], grib_path)
                df = parse_grib_points(grib_path, j["model"], include_member=j.get("include_member", False))
                if not df.empty:
                    df.to_parquet(out_pq, index=False)
                    print(f"  [SAVED] {out_pq} ({os.path.getsize(out_pq)/1024:.1f} KB)", flush=True)
                else:
                    print(f"  [WARN] Empty parsed df for {j['name']}", flush=True)
            except Exception as e:
                print(f"  [ERROR] {j['name']}: {e}", flush=True)
            finally:
                if os.path.exists(grib_path):
                    os.remove(grib_path)
                if req_id:
                    try:
                        tok = login(email, pw)
                        requests.delete(f"{BASE_URL}/api/requests/{req_id}", headers=get_headers(tok), timeout=20)
                        print(f"  [CLEANED] remote request {req_id}", flush=True)
                    except Exception as ce:
                        print(f"  [WARN] cleanup failed for {req_id}: {ce}", flush=True)


if __name__ == "__main__":
    main()

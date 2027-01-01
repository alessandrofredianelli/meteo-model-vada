import os
import sys
import requests
from fetch_meteohub_mj2026 import (
    BASE_URL,
    login,
    get_headers,
    get_items,
    select_products,
    select_levels,
    select_runs,
    select_timeranges_inst,
    submit_and_download,
    parse_grib_points,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_lake", "meteohub_2026_rest")
os.makedirs(OUT_DIR, exist_ok=True)


def build_jobs(token: str) -> list[dict]:
    sample_q = "reftime:>=2026-06-15 00:00:00,<=2026-06-15 23:59:59"
    U_V = [(0, 2, 2), (0, 2, 3)]
    U_V_T = [(0, 2, 2), (0, 2, 3), (0, 0, 0)]

    lv_10m = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 103 and lv.get("value") == 10
    lv_2m  = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 103 and lv.get("value") == 2
    lv_925 = lambda lv: lv.get("style") == "GRIB2S" and lv.get("level_type") == 100 and lv.get("value") == 92500
    lv_ml  = lambda v1: (lambda lv: lv.get("style") == "GRIB2D" and lv.get("l1") == 150 and lv.get("value1") == v1)

    it_aml = get_items(token, "ICON_2I_ASSIM_MODEL_LEVELS", sample_q)
    it_as  = get_items(token, "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", sample_q)
    it_wrf = get_items(token, "WRF", sample_q)
    it_mol = get_items(token, "MOLOCH", sample_q)

    f_aml = {
        "run": select_runs(it_aml, [300]),
        "product": select_products(it_aml, U_V_T),
        "level": select_levels(it_aml, [lv_ml(65), lv_ml(62), lv_ml(59), lv_ml(55)]),
        "timerange": select_timeranges_inst(it_aml, [1]),
    }
    f_as = {
        "run": select_runs(it_as, [300, 660]),
        "product": select_products(it_as, U_V_T),
        "level": select_levels(it_as, [lv_10m, lv_2m, lv_925]),
        "timerange": select_timeranges_inst(it_as, [1]),
    }
    f_wrf = {
        "run": select_runs(it_wrf, [0]),
        "product": select_products(it_wrf, U_V),
        "level": select_levels(it_wrf, [lv_10m]),
        "timerange": select_timeranges_inst(it_wrf, [11, 13, 15, 17, 19]),
    }
    f_mol = {
        "product": select_products(it_mol, U_V),
        "level": select_levels(it_mol, [lv_10m]),
        "timerange": select_timeranges_inst(it_mol, [8, 10, 12, 14]),
    }

    P_APR    = ("2026-04-01T00:00:00Z", "2026-04-30T23:59:59Z")
    P_JULAUG = ("2026-07-01T00:00:00Z", "2026-08-31T23:59:59Z")
    P_SEPOCT = ("2026-09-01T00:00:00Z", "2026-10-19T23:59:59Z")
    P_JUL    = ("2026-07-01T00:00:00Z", "2026-07-31T23:59:59Z")

    return [
        {"name": "11_assim_ml_apr26",    "model": "ICON_ASSIM_ML",   "dataset": "ICON_2I_ASSIM_MODEL_LEVELS",            "from": P_APR[0],    "to": P_APR[1],    "filters": f_aml},
        {"name": "12_assim_ml_julaug26", "model": "ICON_ASSIM_ML",   "dataset": "ICON_2I_ASSIM_MODEL_LEVELS",            "from": P_JULAUG[0], "to": P_JULAUG[1], "filters": f_aml},
        {"name": "13_assim_ml_sepoct26", "model": "ICON_ASSIM_ML",   "dataset": "ICON_2I_ASSIM_MODEL_LEVELS",            "from": P_SEPOCT[0], "to": P_SEPOCT[1], "filters": f_aml},
        {"name": "14_assim_sf_apr26",    "model": "ICON_ASSIM_SURF", "dataset": "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", "from": P_APR[0],    "to": P_APR[1],    "filters": f_as},
        {"name": "15_assim_sf_julaug26", "model": "ICON_ASSIM_SURF", "dataset": "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", "from": P_JULAUG[0], "to": P_JULAUG[1], "filters": f_as},
        {"name": "16_assim_sf_sepoct26", "model": "ICON_ASSIM_SURF", "dataset": "ICON_2I_ASSIM_SURFACE_PRESSURE_LEVELS", "from": P_SEPOCT[0], "to": P_SEPOCT[1], "filters": f_as},
        {"name": "17_wrf15_apr26",       "model": "WRF_15KM_00Z",    "dataset": "WRF",                                   "from": P_APR[0],    "to": P_APR[1],    "filters": f_wrf},
        {"name": "18_wrf15_julaug26",    "model": "WRF_15KM_00Z",    "dataset": "WRF",                                   "from": P_JULAUG[0], "to": P_JULAUG[1], "filters": f_wrf},
        {"name": "19_wrf15_sepoct26",    "model": "WRF_15KM_00Z",    "dataset": "WRF",                                   "from": P_SEPOCT[0], "to": P_SEPOCT[1], "filters": f_wrf},
        {"name": "20_moloch12_jul26",    "model": "MOLOCH_12KM_03Z", "dataset": "MOLOCH",                                "from": P_JUL[0],    "to": P_JUL[1],    "filters": f_mol},
    ]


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
            print(f"[SKIP] {j['name']} already exists", flush=True)
            continue

        print(f"\n>>> Running job: {j['name']} ({j['dataset']})", flush=True)
        grib_path = f"/tmp/{j['name']}.grib"
        req_id = None
        try:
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

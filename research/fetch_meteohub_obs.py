import os
import sys
import time
import json
import math
import requests
import numpy as np
import pandas as pd

BASE_URL = "https://meteohub.agenziaitaliameteo.it"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "data_lake", "meteohub_obs")
os.makedirs(OUT_DIR, exist_ok=True)

# Bounding box covering Capraia/Gorgona/Elba, Vada/Cecina/Rosignano/Livorno, Valdera/Pisa/Colline Metallifere/Piombino
BBOX = {"lonmin": 9.7, "latmin": 42.7, "lonmax": 11.1, "latmax": 43.9}

MS_TO_KN = 1.9438444924406

# WMO BUFR Table B codes observed in MeteoHub sir-toscana & mnw
VAR_MAP = {
    "B10004": "press_raw",   # Pressure (Pa -> hPa)
    "B11001": "wd_deg",      # Wind direction (deg)
    "B11002": "ws_ms",       # Wind speed (m/s)
    "B12101": "temp_raw",    # Dry-bulb temp (K -> C)
    "B13003": "rh_pct",      # Relative humidity (%)
    "B13011": "precip_mm",   # Precipitation (mm)
    "B14198": "rad_wm2",     # Global downward irradiance (W/m2)
}


def login(email: str, password: str) -> str:
    r = requests.post(f"{BASE_URL}/auth/login", json={"username": email, "password": password}, timeout=20)
    r.raise_for_status()
    return r.json()


def get_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def submit_obs_job(email: str, pw: str, job_name: str, dataset: str, dt_from: str, dt_to: str, raw_path: str) -> int:
    token = login(email, pw)
    h = get_headers(token)

    # Check if already present on server
    rr0 = requests.get(f"{BASE_URL}/api/requests", headers=h, timeout=30)
    rr0.raise_for_status()
    existing = [
        x for x in rr0.json()
        if x.get("name") == job_name and str(x.get("status", "")).upper() not in ("ERROR", "FAILED", "ABORTED")
    ]
    if existing:
        existing.sort(key=lambda x: x.get("id", 0), reverse=True)
        req_id = existing[0]["id"]
        print(f"  [{job_name}] resuming request_id={req_id} (status={existing[0].get('status')})", flush=True)
    else:
        payload = {
            "request_name": job_name,
            "dataset_names": [dataset],
            "reftime": {"from": dt_from, "to": dt_to},
            "output_format": "json",
            "filters": {"bounding_box": BBOX},
        }
        # Auto-retry on 429 hourly rate limit
        while True:
            token = login(email, pw)
            h = get_headers(token)
            r = requests.post(f"{BASE_URL}/api/data", json=payload, headers=h, timeout=40)
            if r.status_code == 429:
                print(f"  [{job_name}] HTTP 429 rate limit — sleeping 180s...", flush=True)
                time.sleep(180)
                continue
            if r.status_code not in (200, 201, 202):
                raise RuntimeError(f"POST /api/data failed ({r.status_code}): {r.text[:400]}")
            req_id = r.json().get("request_id")
            print(f"  [{job_name}] queued ({r.status_code}): request_id={req_id}", flush=True)
            break

    # Poll up to 40 minutes (OBS Celery queue can wait ~10 min before starting)
    t0 = time.time()
    filename = None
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
            time.sleep(10)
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
        time.sleep(10)

    if not filename:
        raise TimeoutError(f"Timeout waiting for {job_name} (id={req_id})")

    t_dl = time.time()
    token = login(email, pw)
    h = get_headers(token)
    with requests.get(f"{BASE_URL}/api/data/{filename}", headers=h, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        tot = 0
        with open(raw_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    tot += len(chunk)
    print(f"  [{job_name}] downloaded {tot/(1024*1024):.1f} MB in {time.time()-t_dl:.1f}s", flush=True)
    return req_id


def parse_obs_json(raw_path: str, network_tag: str) -> pd.DataFrame:
    t0 = time.time()
    rows = []
    with open(raw_path, "r", encoding="utf-8") as f:
        first_ch = f.read(1)
        f.seek(0)
        if first_ch == "[":
            records = json.load(f)
        else:
            records = (json.loads(line) for line in f if line.strip())

        sample_logged = False
        for rec in records:
            lat = rec.get("lat")
            lon = rec.get("lon")
            if lat is not None and abs(lat) > 90:
                lat = lat / 1e5
                lon = lon / 1e5
            dt_utc = rec.get("date")
            ident = rec.get("ident")
            st_name = ident
            vals = {}
            for d in rec.get("data", []):
                vdict = d.get("vars", {})
                if "B01019" in vdict and vdict["B01019"].get("v"):
                    st_name = str(vdict["B01019"]["v"]).strip()
                for code, col in VAR_MAP.items():
                    if code in vdict and vdict[code].get("v") is not None:
                        vals[col] = vdict[code]["v"]
            if not vals:
                continue
            if not sample_logged:
                print(f"    sample parsed ({network_tag}): st={st_name} ({lat:.4f},{lon:.4f}) dt={dt_utc} vals={vals}", flush=True)
                sample_logged = True
            row = {
                "network": network_tag,
                "station": st_name or f"{lat:.4f}_{lon:.4f}",
                "lat": round(float(lat), 5) if lat is not None else np.nan,
                "lon": round(float(lon), 5) if lon is not None else np.nan,
                "dt_utc": dt_utc,
            }
            row.update(vals)
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["dt_utc"] = pd.to_datetime(df["dt_utc"], utc=True, errors="coerce")
    # Convert to fixed Italian solar time Etc/GMT-1 = UTC + 1h (tz-naive)
    df["dt_solare"] = (df["dt_utc"] + pd.Timedelta(hours=1)).dt.tz_localize(None)
    df = df.drop(columns=["dt_utc"])

    # Normalize units cleanly
    if "temp_raw" in df.columns:
        t = pd.to_numeric(df["temp_raw"], errors="coerce")
        df["temp_c"] = np.where(t > 150.0, t - 273.15, t)
        df = df.drop(columns=["temp_raw"])
    if "press_raw" in df.columns:
        p = pd.to_numeric(df["press_raw"], errors="coerce")
        df["press_hpa"] = np.where(p > 2000.0, p / 100.0, p)
        df = df.drop(columns=["press_raw"])
    if "ws_ms" in df.columns:
        ws = pd.to_numeric(df["ws_ms"], errors="coerce")
        df["ws_kn"] = ws * MS_TO_KN
        df = df.drop(columns=["ws_ms"])
    for c in ["wd_deg", "rh_pct", "precip_mm", "rad_wm2"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Deduplicate (station, dt_solare) cleanly (circular-safe for wd_deg)
    num_cols = [c for c in ["ws_kn", "temp_c", "rh_pct", "press_hpa", "rad_wm2", "precip_mm"] if c in df.columns]
    agg = {c: "mean" for c in num_cols}
    if "wd_deg" in df.columns:
        agg["wd_deg"] = "first"
    agg["lat"] = "first"
    agg["lon"] = "first"
    agg["network"] = "first"
    df = df.groupby(["station", "dt_solare"], as_index=False).agg(agg)
    print(f"    parsed -> {len(df)} rows, {df['station'].nunique()} stations in {time.time()-t0:.1f}s", flush=True)
    return df


def build_jobs() -> list[dict]:
    jobs = []
    # 1. MeteoNetwork (mnw) Apr-Oct 2026 + 2025 + 2024 + 2023 + 2022 (~80 MB/season -> 5 fast jobs)
    jobs.append({"name": "obs_mnw_2026", "dataset": "mnw", "from": "2026-04-01T00:00:00Z", "to": "2026-10-20T00:00:00Z"})
    jobs.append({"name": "obs_mnw_2025", "dataset": "mnw", "from": "2025-04-01T00:00:00Z", "to": "2025-10-31T23:59:59Z"})
    jobs.append({"name": "obs_mnw_2024", "dataset": "mnw", "from": "2024-04-01T00:00:00Z", "to": "2024-10-31T23:59:59Z"})
    jobs.append({"name": "obs_mnw_2023", "dataset": "mnw", "from": "2023-04-01T00:00:00Z", "to": "2023-10-31T23:59:59Z"})
    jobs.append({"name": "obs_mnw_2022", "dataset": "mnw", "from": "2022-05-19T00:00:00Z", "to": "2022-10-31T23:59:59Z"})

    # 2. SIR-Toscana (sir-toscana) Apr-Oct 2026 in 2 safe chunks (~300 MB each, well below 1 GB)
    jobs.append({"name": "obs_sir_2026_p1", "dataset": "sir-toscana", "from": "2026-04-01T00:00:00Z", "to": "2026-06-30T23:59:59Z"})
    jobs.append({"name": "obs_sir_2026_p2", "dataset": "sir-toscana", "from": "2026-07-01T00:00:00Z", "to": "2026-10-20T00:00:00Z"})
    return jobs


def main():
    email = os.environ["METEOHUB_EMAIL"]
    pw = os.environ["METEOHUB_PASSWORD"]
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None

    for j in build_jobs():
        if only and j["name"] not in only:
            continue
        out_pq = os.path.join(OUT_DIR, f"{j['name']}.parquet")
        if os.path.exists(out_pq):
            print(f"[SKIP] {j['name']} already exists", flush=True)
            continue

        print(f"\n>>> OBS job: {j['name']} ({j['dataset']} {j['from']} -> {j['to']})", flush=True)
        raw_path = f"/tmp/{j['name']}.json"
        req_id = None
        try:
            req_id = submit_obs_job(email, pw, j["name"], j["dataset"], j["from"], j["to"], raw_path)
            df = parse_obs_json(raw_path, j["dataset"])
            if not df.empty:
                df.to_parquet(out_pq, index=False)
                print(f"  [SAVED] {out_pq} ({os.path.getsize(out_pq)/1024:.1f} KB)", flush=True)
            else:
                print(f"  [WARN] Empty dataframe for {j['name']}", flush=True)
        except Exception as e:
            print(f"  [ERROR] {j['name']}: {e}", flush=True)
        finally:
            if os.path.exists(raw_path):
                os.remove(raw_path)
            if req_id:
                try:
                    tok = login(email, pw)
                    requests.delete(f"{BASE_URL}/api/requests/{req_id}", headers=get_headers(tok), timeout=20)
                    print(f"  [CLEANED] remote request {req_id}", flush=True)
                except Exception as ce:
                    print(f"  [WARN] remote cleanup failed for {req_id}: {ce}", flush=True)


if __name__ == "__main__":
    main()

"""
Meteo Vada Live — FastAPI Backend (`Unified v6.1`) on Google Cloud Run
======================================================================
- Timezone: strictly Italian solar time (`Etc/GMT-1`, UTC+1, never CEST).
- Persistence: Google Cloud Firestore Native `(default)` (`freeTier: true`).
- Secrets: `METEOHUB_EMAIL`, `METEOHUB_PASSWORD`, `CRON_TOKEN` via Secret Manager.
"""
import os
import hmac
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse

import firestore_store as store
import stations_live as st_live
import meteohub_live as mh_live
import inference_v61 as inf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("meteo_vada.app")

app = FastAPI(title="Meteo Vada Live — Unified v6.1", docs_url=None, redoc_url=None)

TEMPLATE_PATH = Path(__file__).parent / "templates" / "dashboard.html"
_LAST_MANUAL_REFRESH: dict[str, float] = {}


def _verify_cron_token(x_cron_token: str | None) -> None:
    expected = os.environ.get("CRON_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="CRON_TOKEN secret not configured")
    if not x_cron_token or not hmac.compare_digest(x_cron_token.strip(), expected):
        raise HTTPException(status_code=403, detail="Invalid cron token")


def _solar_now_info(target_date: str) -> tuple[float, str, bool]:
    """Return `(now_hr_sol, hm_label, is_today)` relative to `target_date`."""
    now_s = st_live.now_solare_naive()
    today_str = now_s.strftime("%Y-%m-%d")
    tom_str = (now_s + timedelta(days=1)).strftime("%Y-%m-%d")
    if target_date == today_str:
        hr = now_s.hour + now_s.minute / 60.0
        return hr, now_s.strftime("%H:%M"), True
    if target_date == tom_str:
        # Evening before preview!
        return -2.0, "Sera prima (22:00)", False
    # Past date -> end-of-day complete view
    return 20.0, "20:00 (conclusa)", False


def _refresh_stations_and_infer(target_date: str, save_snapshot: bool = True) -> dict:
    """Fetch live Vada LaMMA + 4 CFR sentinels + Open-Meteo, merge into Firestore, and run Unified v6.1."""
    day_doc = store.load_day(target_date)
    now_hr, hm_lbl, is_today = _solar_now_info(target_date)

    # 1. Open-Meteo hourly (AROME + ICON)
    try:
        om_h = st_live.fetch_openmeteo_hourly(target_date)
        if om_h:
            day_doc["openmeteo"] = om_h
    except Exception as exc:
        logger.warning("Open-Meteo fetch failed for %s: %s", target_date, exc)

    # 2. Live 15m stations (only for today or past dates, not tomorrow)
    if now_hr >= 6.0:
        try:
            v15 = st_live.fetch_vada_lamma_15m(target_date)
            if v15.get("last_q_idx", -1) >= 0 or "v15" not in day_doc:
                day_doc["v15"] = v15
        except Exception as exc:
            logger.warning("Vada LaMMA fetch failed for %s: %s", target_date, exc)

        try:
            sir = st_live.fetch_cfr_sentinels_15m(target_date)
            day_doc["sir"] = sir
        except Exception as exc:
            logger.warning("CFR sentinels fetch failed for %s: %s", target_date, exc)

    # 3. Run Unified v6.1 inference
    fc = inf.run_live_inference(target_date, day_doc, now_hr)
    day_doc["latest_forecast"] = fc

    # 4. Update diary cleanly
    diary = list(day_doc.get("diary", []))
    v15_d = day_doc.get("v15", {})
    q0 = fc.get("q0", -1)
    if is_today and q0 >= 0 and v15_d.get("ws") and v15_d["ws"][q0] is not None:
        ws_v = v15_d["ws"][q0]
        wd_v = v15_d.get("wd", [None] * 57)[q0]
        slot_hm = v15_d.get("last_slot_hm") or hm_lbl
        entry = {"time": slot_hm, "tag": "LIVE 15m", "txt": f"Vada {ws_v} kn ({wd_v if wd_v is not None else '—'}°) · nowcast Unified v6.1 aggiornato."}
        diary = [e for e in diary if e.get("tag") != "LIVE 15m"] + [entry]
    elif not diary and day_doc.get("openmeteo"):
        diary.append({"time": hm_lbl, "tag": "OPEN-METEO", "txt": "Run AROME 2.5 km + ICON-2I acquisiti."})
    day_doc["diary"] = diary[-30:]

    # 5. Persist to Firestore
    store.merge_day(target_date, {
        "openmeteo": day_doc.get("openmeteo", {}),
        "v15": day_doc.get("v15", {}),
        "sir": day_doc.get("sir", {}),
        "latest_forecast": fc,
        "diary": day_doc["diary"],
    })

    # 6. Shadow-mode verification snapshot (key checkpoints & hourly marks)
    if save_snapshot and is_today and q0 >= 0:
        slot_key = (v15_d.get("last_slot_hm") or hm_lbl).replace(":", "")
        store.save_forecast_snapshot(target_date, slot_key, {
            "slot": v15_d.get("last_slot_hm") or hm_lbl,
            "checkpoint_id": fc["checkpoint_id"],
            "p": fc["p"],
            "med": fc["med"],
            "tr": fc["tr"],
            "tws": fc["tws"],
            "twe": fc["twe"],
            "v6_knots": fc["v6_knots"],
            "ws_t0": v15_d["ws"][q0],
            "wd_t0": v15_d.get("wd", [None] * 57)[q0],
        })

    return day_doc


@app.on_event("startup")
def _startup():
    art = inf.load_artifacts()
    logger.info("Loaded Unified v6.1 artifact version=%s trained_at=%s", art.get("version"), art.get("trained_at_utc"))


@app.get("/health")
def health():
    art = inf.load_artifacts()
    now_s = st_live.now_solare_naive()
    return {
        "status": "ok",
        "model": art.get("version"),
        "trained_at_utc": art.get("trained_at_utc"),
        "now_solare": now_s.strftime("%Y-%m-%d %H:%M:%S Etc/GMT-1"),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/api/dates")
def api_dates():
    now_s = st_live.now_solare_naive()
    today_str = now_s.strftime("%Y-%m-%d")
    tom_str = (now_s + timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        saved = store.list_recent_dates(limit=45)
    except Exception as exc:
        logger.warning("Firestore list_recent_dates failed: %s", exc)
        saved = []
    dates = []
    if now_s.hour >= 21:
        dates.append(tom_str)
    if today_str not in dates:
        dates.append(today_str)
    for d in saved:
        if d not in dates:
            dates.append(d)
    return {"today": today_str, "now_solare": now_s.strftime("%H:%M"), "dates": dates}


@app.get("/api/day")
def api_day(date: str | None = Query(default=None)):
    now_s = st_live.now_solare_naive()
    target_date = date or now_s.strftime("%Y-%m-%d")
    try:
        datetime.strptime(target_date, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format (expected YYYY-MM-DD)")

    day_doc = store.load_day(target_date)
    if not day_doc or "latest_forecast" not in day_doc:
        # First visit for this day -> run immediate live fetch + inference so page is never empty!
        day_doc = _refresh_stations_and_infer(target_date, save_snapshot=False)

    now_hr, hm_lbl, is_today = _solar_now_info(target_date)
    fc = day_doc.get("latest_forecast") or inf.run_live_inference(target_date, day_doc, now_hr)
    return JSONResponse({
        "date": target_date,
        "is_today": is_today,
        "now_solare_hm": hm_lbl,
        "updated_at_utc": day_doc.get("updated_at_utc"),
        "v15": day_doc.get("v15", {"ws": [None] * 57, "wg": [None] * 57, "wd": [None] * 57, "rh": [None] * 57}),
        "sir": day_doc.get("sir", {}),
        "forecast": fc,
        "diary": day_doc.get("diary", []),
    })


@app.post("/api/refresh")
def api_refresh(date: str | None = Query(default=None)):
    now_s = st_live.now_solare_naive()
    target_date = date or now_s.strftime("%Y-%m-%d")
    last_ts = _LAST_MANUAL_REFRESH.get(target_date, 0.0)
    if time.time() - last_ts < 120:
        # Return cached Firestore data if refreshed within last 2 minutes
        return api_day(date=target_date)
    _LAST_MANUAL_REFRESH[target_date] = time.time()
    _refresh_stations_and_infer(target_date, save_snapshot=False)
    return api_day(date=target_date)


@app.post("/api/cron/stations")
def cron_stations(
    x_cron_token: str | None = Header(default=None, alias="X-Cron-Token"),
    date: str | None = Query(default=None),
):
    _verify_cron_token(x_cron_token)
    target_date = date or st_live.now_solare_naive().strftime("%Y-%m-%d")
    doc = _refresh_stations_and_infer(target_date, save_snapshot=True)
    fc = doc.get("latest_forecast", {})
    return {
        "ok": True,
        "date": target_date,
        "checkpoint": fc.get("checkpoint_id"),
        "last_vada_slot": doc.get("v15", {}).get("last_slot_hm"),
        "p_regimes": fc.get("p"),
        "v6_knots": fc.get("v6_knots"),
    }


@app.post("/api/cron/nwp")
def cron_nwp(
    x_cron_token: str | None = Header(default=None, alias="X-Cron-Token"),
    window: str = Query(default="auto"),
    date: str | None = Query(default=None),
):
    _verify_cron_token(x_cron_token)
    now_s = st_live.now_solare_naive()

    if window == "auto":
        if now_s.hour >= 20:
            window = "evening_12z"
            target_date = date or (now_s + timedelta(days=1)).strftime("%Y-%m-%d")
        elif now_s.hour < 8:
            window = "morning_07"
            target_date = date or now_s.strftime("%Y-%m-%d")
        elif now_s.hour < 10:
            window = "morning_0830"
            target_date = date or now_s.strftime("%Y-%m-%d")
        else:
            window = "morning_1115"
            target_date = date or now_s.strftime("%Y-%m-%d")
    else:
        target_date = date or (
            (now_s + timedelta(days=1)).strftime("%Y-%m-%d")
            if window == "evening_12z"
            else now_s.strftime("%Y-%m-%d")
        )

    patch, events = mh_live.fetch_meteohub_window(target_date, window)
    day_doc = store.load_day(target_date)
    mh_cur = dict(day_doc.get("meteohub", {}))
    mh_cur.update(patch)
    store.merge_day(target_date, {"meteohub": mh_cur})

    for ev in events:
        store.append_diary_event(target_date, ev["time"], ev["tag"], ev["txt"])

    # Also refresh Open-Meteo & re-run Unified v6.1 with the new MeteoHub data!
    doc = _refresh_stations_and_infer(target_date, save_snapshot=(window != "evening_12z"))
    return {
        "ok": True,
        "window": window,
        "target_date": target_date,
        "meteohub_keys_updated": sorted(patch.keys()),
        "checkpoint": doc.get("latest_forecast", {}).get("checkpoint_id"),
        "p_regimes": doc.get("latest_forecast", {}).get("p"),
    }

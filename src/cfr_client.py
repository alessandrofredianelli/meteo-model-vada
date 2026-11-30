import re
from datetime import datetime
import pandas as pd
import requests

CFR_DETAIL_URL = "https://www.cfr.toscana.it/monitoraggio/dettaglio.php"
USER_AGENT = "MeteoModelVada/1.0 (https://github.com/alessandrofredianelli/meteo-model-vada)"
MS_TO_KMH = 3.6
MS_TO_KN = 1.94384449

CFR_STATIONS = [
    {
        "code": "TOS11000002",
        "short": "Cecina",
        "role": "Immediato Entroterra (7.7 km E)",
    },
    {
        "code": "TOS03002016",
        "short": "Castellina Marittima",
        "role": "Collina ENE (13.2 km ENE)",
    },
    {
        "code": "TOS11000010",
        "short": "Santermo",
        "role": "Valico NNE / Valdera (23.1 km NNE)",
    },
    {
        "code": "TOS01002131",
        "short": "Montecatini V. Cecina",
        "role": "Interno Val di Cecina (25.7 km E)",
    },
]

_ARRAY_RE = re.compile(r'new Array\("[^"]+","([^"]+)","([^"]*)","([^"]*)"\)')


def _deg_to_card(deg: float | None) -> str:
    if deg is None or pd.isna(deg):
        return "N/D"
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSO", "SO", "OSO", "O", "ONO", "NO", "NNO"]
    return dirs[int((float(deg) + 11.25) // 22.5) % 16]


def _fetch_cfr_sensor(session: requests.Session, station_id: str, sensor_type: str) -> list[tuple[str, str, str]]:
    resp = session.get(
        CFR_DETAIL_URL,
        params={"id": station_id, "type": sensor_type},
        timeout=10,
    )
    resp.raise_for_status()
    return _ARRAY_RE.findall(resp.text)


def fetch_cfr_station_series(station_id: str, session: requests.Session | None = None) -> pd.DataFrame:
    """
    Scarica le ultime ~40h (passo 15 min, ora solare Etc/GMT-1) per una stazione CFR Toscana
    dai feed diretti dettaglio.php (anemo, termo, igro), senza CAPTCHA.
    """
    http = session or requests.Session()
    http.headers.update({"User-Agent": USER_AGENT})
    rows_by_ts: dict[str, dict] = {}

    try:
        for ts_str, v_str, dir_str in _fetch_cfr_sensor(http, station_id, "anemo"):
            rec = rows_by_ts.setdefault(ts_str, {"ts_raw": ts_str})
            if "/" in v_str:
                ws_s, gust_s = v_str.split("/", 1)
                try:
                    ws_ms = float(ws_s)
                    rec["ws_kmh"] = round(ws_ms * MS_TO_KMH, 1)
                    rec["ws_kn"] = round(ws_ms * MS_TO_KN, 2)
                except ValueError:
                    pass
                try:
                    g_ms = float(gust_s)
                    rec["gust_kmh"] = round(g_ms * MS_TO_KMH, 1)
                    rec["gust_kn"] = round(g_ms * MS_TO_KN, 2)
                except ValueError:
                    pass
            try:
                rec["wd_deg"] = float(dir_str)
            except ValueError:
                pass
    except Exception:
        pass

    for sensor_type, col_name in (("termo", "temp_c"), ("igro", "rh_pct")):
        try:
            for ts_str, val_str, _ in _fetch_cfr_sensor(http, station_id, sensor_type):
                rec = rows_by_ts.setdefault(ts_str, {"ts_raw": ts_str})
                try:
                    rec[col_name] = round(float(val_str), 1)
                except ValueError:
                    pass
        except Exception:
            pass

    if not rows_by_ts:
        return pd.DataFrame()

    records = []
    for ts_str, rec in rows_by_ts.items():
        try:
            dt_sol = datetime.strptime(ts_str, "%d/%m/%Y %H.%M")
        except ValueError:
            continue
        rec["time_solare"] = dt_sol.strftime("%Y-%m-%d %H:%M:%S")
        rec["ora_solare"] = dt_sol.strftime("%H:%M")
        rec["time_solare_dt"] = dt_sol
        records.append(rec)

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values("time_solare_dt").reset_index(drop=True)


def _latest_valid(df_st: pd.DataFrame, col: str):
    if col not in df_st.columns:
        return None
    s = df_st[col].dropna()
    return s.iloc[-1] if not s.empty else None


def fetch_cfr_sentinels() -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    """
    Restituisce (df_latest, df_series, warning_msg) per le 4 stazioni CFR Toscana
    nell'immediato entroterra di Vada (connessione sequenziale Keep-Alive per evitare
    rate-limit su cfr.toscana.it).
    """
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})

    latest_rows = []
    all_series = []
    for meta in CFR_STATIONS:
        df_st = fetch_cfr_station_series(meta["code"], session=sess)
        if df_st.empty:
            continue
        df_st["code"] = meta["code"]
        df_st["Stazione"] = meta["short"]
        df_st["Ruolo"] = meta["role"]
        all_series.append(df_st)

        last = df_st.iloc[-1]
        wd_val = _latest_valid(df_st, "wd_deg")
        latest_rows.append({
            "code": meta["code"],
            "Stazione": meta["short"],
            "Ruolo": meta["role"],
            "Ora Solare": last["ora_solare"],
            "time_solare": last["time_solare"],
            "ws_kmh": _latest_valid(df_st, "ws_kmh"),
            "ws_kn": _latest_valid(df_st, "ws_kn"),
            "gust_kmh": _latest_valid(df_st, "gust_kmh"),
            "gust_kn": _latest_valid(df_st, "gust_kn"),
            "wd_deg": wd_val,
            "wd_card": _deg_to_card(wd_val),
            "temp_c": _latest_valid(df_st, "temp_c"),
            "rh_pct": _latest_valid(df_st, "rh_pct"),
        })

    if not latest_rows:
        return pd.DataFrame(), pd.DataFrame(), "Nessun dato live disponibile dai feed CFR Toscana."

    return (
        pd.DataFrame(latest_rows),
        pd.concat(all_series, ignore_index=True),
        None,
    )

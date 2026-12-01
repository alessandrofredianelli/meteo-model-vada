import math
import os
from datetime import datetime, timezone, timedelta
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

import numpy as np
from src.detector_v35_live import load_v35_artifacts, evaluate_live_v35
from src.corrector_mm_hgbr_live import load_corrector_artifacts, evaluate_live_corrector
from src.nowcaster_vada_live import (
    load_nowcaster_artifacts,
    evaluate_live_nowcaster,
    load_nowcaster_v3_artifacts,
    evaluate_live_nowcaster_v3,
)
from src.maestrale_engine_live import (
    load_maestrale_engine_artifacts,
    fetch_engine_nwp_today,
    run_maestrale_engine_inference,
)
from src.meteonetwork_client import fetch_meteonetwork_sentinels, compute_mesoscale_diagnostics
from src.cfr_client import fetch_cfr_sentinels

st.set_page_config(page_title="Vada Meteo Live (LaMMA)", layout="wide")

CSV_PATH = os.environ.get("VADA_LIVE_CSV", "data/live/vada_lamma_15m.csv")
VADA_LAT = 43.35
VADA_LON = 10.45

MODELS = {
    "arome25": {
        "id": "meteofrance_arome_france",
        "meta_id": "meteofrance_arome_france_hd",
        "label": "AROME 2.5",
        "dash": "solid",
    },
    "arome": {
        "id": "meteofrance_arome_france_hd",
        "meta_id": "meteofrance_arome_france_hd",
        "label": "AROME HD",
        "dash": "dash",
    },
    "icon2i": {
        "id": "italia_meteo_arpae_icon_2i",
        "meta_id": "italia_meteo_arpae_icon_2i",
        "label": "ICON-2I",
        "dash": "dot",
    },
}


@st.cache_data(ttl=1800)
def fetch_openmeteo_data():
    runs = {}
    for key, info in MODELS.items():
        try:
            r_meta = requests.get(
                f"https://api.open-meteo.com/data/{info.get('meta_id', info['id'])}/static/meta.json",
                timeout=8,
            )
            if r_meta.ok:
                ts = r_meta.json().get("last_run_initialisation_time")
                if ts:
                    dt_utc = datetime.fromtimestamp(ts, tz=timezone.utc)
                    dt_sol = dt_utc.astimezone(timezone(timedelta(hours=1)))
                    runs[key] = f"{dt_utc.strftime('%Y-%m-%d %H:%M UTC')} ({dt_sol.strftime('%H:%M')} solare)"
        except Exception:
            pass

    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": VADA_LAT,
            "longitude": VADA_LON,
            "hourly": "wind_speed_10m,wind_direction_10m,wind_gusts_10m,pressure_msl,temperature_2m,relative_humidity_2m,shortwave_radiation,cloud_cover",
            "models": ",".join(m["id"] for m in MODELS.values()),
            "timezone": "Etc/GMT-1",
            "past_days": 1,
            "forecast_days": 2,
        },
        timeout=10,
    )
    r.raise_for_status()
    hourly = r.json().get("hourly", {})
    df_om = pd.DataFrame(hourly)
    if not df_om.empty and "time" in df_om.columns:
        df_om["time_dt"] = pd.to_datetime(df_om["time"])
    return df_om, runs


@st.cache_data(ttl=600)
def fetch_icon2i_ruc(api_key: str):
    now = datetime.now(timezone.utc)
    r = requests.post(
        "https://gribstream.com/api/v2/icon2iruc/timeseries",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        json={
            "fromTime": (now - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "untilTime": (now + timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "coordinates": [{"lat": VADA_LAT, "lon": VADA_LON}],
            "variables": [
                {"name": "T_2M", "level": "2 m above ground", "alias": "t2m"},
                {"name": "RELHUM_2M", "level": "2 m above ground", "alias": "rh2m"},
                {"name": "PMSL", "level": "mean sea level", "alias": "pmsl"},
                {"name": "U_10M", "level": "10 m above ground", "alias": "u10"},
                {"name": "V_10M", "level": "10 m above ground", "alias": "v10"},
                {"name": "ASOB_S", "level": "surface", "alias": "asob"},
            ],
        },
        timeout=15,
    )
    r.raise_for_status()
    rows = r.json()
    if not rows:
        return pd.DataFrame(), None

    df_ruc = pd.DataFrame(rows)
    df_ruc["forecasted_time_dt"] = pd.to_datetime(df_ruc["forecasted_time"], utc=True)
    df_ruc["forecasted_at_dt"] = pd.to_datetime(df_ruc["forecasted_at"], utc=True)
    # Keep latest run per valid timestamp
    df_ruc = (
        df_ruc.sort_values("forecasted_at_dt")
        .drop_duplicates(subset=["forecasted_time_dt"], keep="last")
        .sort_values("forecasted_time_dt")
        .reset_index(drop=True)
    )
    df_ruc["time_dt"] = (df_ruc["forecasted_time_dt"] + timedelta(hours=1)).dt.tz_localize(None)

    if {"u10", "v10"}.issubset(df_ruc.columns):
        u_vals = df_ruc["u10"].astype(float)
        v_vals = df_ruc["v10"].astype(float)
        df_ruc["wind_speed_10m_ruc"] = (
            (u_vals ** 2 + v_vals ** 2).apply(math.sqrt) * 3.6
        ).round(2)
        df_ruc["wind_direction_10m_ruc"] = [
            round((math.degrees(math.atan2(-u, -v)) + 360) % 360, 1)
            for u, v in zip(u_vals, v_vals)
        ]
    if "pmsl" in df_ruc.columns:
        df_ruc["pressure_msl_ruc"] = (df_ruc["pmsl"].astype(float) / 100.0).round(2)
    if "t2m" in df_ruc.columns:
        df_ruc["temperature_2m_ruc"] = (df_ruc["t2m"].astype(float) - 273.15).round(2)
    if "rh2m" in df_ruc.columns:
        df_ruc["relative_humidity_2m_ruc"] = pd.to_numeric(df_ruc["rh2m"], errors="coerce").round(1)
    if "asob" in df_ruc.columns:
        df_ruc["shortwave_radiation_ruc"] = pd.to_numeric(df_ruc["asob"], errors="coerce").round(1)

    latest_run_utc = df_ruc["forecasted_at_dt"].max()
    latest_run_sol = latest_run_utc + timedelta(hours=1)
    run_str = f"{latest_run_utc.strftime('%Y-%m-%d %H:%M UTC')} ({latest_run_sol.strftime('%H:%M')} solare)"
    return df_ruc, run_str


st.title("Vada — Acquisizione Stazione Live (LaMMA)")
st.caption("Vento, Pressione, Temperatura, Umidità e Radiazione Solare • Passo 15 minuti (ora solare) + Modelli Open-Meteo & MeteoHub")

col_u, col_m0, col_m1, col_m2, col_m3 = st.columns([1.6, 1, 1, 1, 1])
with col_u:
    unit = st.radio("Unità vento", ["km/h", "kn"], horizontal=True)
with col_m0:
    show_arome25 = st.checkbox("AROME 2.5", value=True)
with col_m1:
    show_arome = st.checkbox("AROME HD", value=True)
with col_m2:
    show_icon2i = st.checkbox("ICON-2I", value=True)
with col_m3:
    show_ruc = st.checkbox("ICON-2I RUC", value=True)

if not os.path.exists(CSV_PATH):
    st.warning(f"File dati non ancora presente in `{CSV_PATH}`. Esegui prima la GitHub Action.")
    st.stop()

df = pd.read_csv(CSV_PATH)
if df.empty:
    st.info("Il file CSV esiste ma non contiene ancora rilevazioni.")
    st.stop()

for col in ["ws_kmh", "ws_kn", "press_hpa", "temp_c", "rh_pct", "rad_wm2"]:
    if col not in df.columns:
        df[col] = pd.NA

@st.cache_data(ttl=300)
def fetch_live_lamma_series():
    from src.fetch_vada_lamma_15m import digitize_lamma_day

    now_solare = datetime.now(timezone.utc) + timedelta(hours=1)
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0"})
    frames = []
    for delta_days in (1, 0):
        day_df = digitize_lamma_day(now_solare - timedelta(days=delta_days), station_id="3950", session=sess)
        if not day_df.empty:
            frames.append(day_df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["fetched_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return out


@st.cache_data(ttl=600)
def fetch_live_sesto_series():
    from src.fetch_vada_lamma_15m import digitize_lamma_day

    now_solare = datetime.now(timezone.utc) + timedelta(hours=1)
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0"})
    frames = []
    for delta_days in (1, 0):
        day_df = digitize_lamma_day(now_solare - timedelta(days=delta_days), station_id="2395", session=sess)
        if not day_df.empty:
            frames.append(day_df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["time_solare_dt"] = pd.to_datetime(out["time_solare"])
    return out.drop_duplicates(subset=["time_solare"], keep="last").sort_values("time_solare_dt").reset_index(drop=True)


for col in ["ws_kmh", "ws_kn", "wd_deg", "press_hpa", "temp_c", "rh_pct", "rad_wm2"]:
    if col not in df.columns:
        df[col] = pd.NA

df["time_solare_dt"] = pd.to_datetime(df["time_solare"])

try:
    live_df = fetch_live_lamma_series()
    if not live_df.empty:
        live_df["time_solare_dt"] = pd.to_datetime(live_df["time_solare"])
        df = pd.concat([live_df, df], ignore_index=True)
        df = df.drop_duplicates(subset=["time_solare"], keep="last")
except Exception:
    pass

df_sesto = pd.DataFrame()
try:
    df_sesto = fetch_live_sesto_series()
except Exception:
    df_sesto = pd.DataFrame()

df = df.sort_values("time_solare_dt").reset_index(drop=True)

df_om = pd.DataFrame()
om_runs = {}
if show_arome25 or show_arome or show_icon2i:
    try:
        df_om, om_runs = fetch_openmeteo_data()
    except Exception as exc:
        if "429" in str(exc):
            st.warning("Open-Meteo temporaneamente limitato (429 Too Many Requests su IP condiviso): riprova tra qualche minuto.")
        else:
            st.warning(f"Impossibile caricare i dati Open-Meteo: {exc}")

df_ruc = pd.DataFrame()
ruc_run = None
if show_ruc:
    grib_key = st.secrets.get("GRIBSTREAM_API_KEY", "") if hasattr(st, "secrets") else ""
    if not grib_key:
        grib_key = os.environ.get("GRIBSTREAM_API_KEY", "")
    if grib_key:
        try:
            df_ruc, ruc_run = fetch_icon2i_ruc(grib_key)
        except Exception as exc:
            st.warning(f"Impossibile caricare ICON-2I RUC (GribStream): {exc}")
    else:
        st.info("Per visualizzare **ICON-2I RUC**, imposta `GRIBSTREAM_API_KEY` nei Secrets di Streamlit.")

run_parts = [
    f"**{MODELS[k]['label']}**: Run `{om_runs[k]}`"
    for k in ("arome25", "arome", "icon2i")
    if k in om_runs
]
if ruc_run:
    run_parts.append(f"**ICON-2I RUC**: Run `{ruc_run}`")
@st.cache_data(ttl=900)
def get_live_meteonetwork(tok: str):
    return fetch_meteonetwork_sentinels(tok)


mnw_token = ""
try:
    mnw_token = st.secrets.get("METEONETWORK_TOKEN", "") if hasattr(st, "secrets") else ""
except Exception:
    mnw_token = ""
if not mnw_token:
    mnw_token = os.environ.get("METEONETWORK_TOKEN", "")

df_mnw = pd.DataFrame()
mnw_warn = None
mnw_diag = {}
if mnw_token:
    try:
        df_mnw, mnw_warn = get_live_meteonetwork(mnw_token)
        mnw_diag = compute_mesoscale_diagnostics(df_mnw)
    except Exception as exc:
        mnw_warn = f"Impossibile interrogare MeteoNetwork API: {exc}"

if run_parts:
    st.info(" • ".join(run_parts))

val_col = "ws_kmh" if unit == "km/h" else "ws_kn"
last = df.iloc[-1]

def fmt_metric(val, suffix):
    return f"{val} {suffix}" if pd.notna(val) else "N/D"

temp_kpi_str = fmt_metric(last["temp_c"], "°C")
if temp_kpi_str == "N/D" and "local_temp_c" in mnw_diag:
    temp_kpi_str = f"{mnw_diag['local_temp_c']:.1f} °C (Rosignano)"

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Vento attuale", fmt_metric(last[val_col], unit))
c2.metric("Pressione", fmt_metric(last["press_hpa"], "hPa"))
c3.metric("Temperatura", temp_kpi_str)
c4.metric("Umidità", fmt_metric(last["rh_pct"], "%"))
c5.metric("Radiazione", fmt_metric(last["rad_wm2"], "W/m²"))
c6.metric("Ora solare", str(last["time_solare"])[-8:-3])

if mnw_warn:
    st.warning(mnw_warn)

if not df_mnw.empty:
    st.subheader("Sentinelle Mesoscala Live (MeteoNetwork API v3 • Ora Solare)")
    m1, m2, m3, m4 = st.columns(4)
    if "delta_t_c" in mnw_diag:
        m1.metric(
            f"ΔT Terra–Mare ({mnw_diag['delta_t_ref']})",
            f"{mnw_diag['delta_t_c']:+.1f} °C",
            delta=mnw_diag["delta_t_regime"],
            delta_color="off",
        )
    if "delta_p_hpa" in mnw_diag:
        m2.metric(
            f"ΔP Interno–Costa ({mnw_diag['delta_p_ref']})",
            f"{mnw_diag['delta_p_hpa']:+.1f} hPa",
            delta=mnw_diag["delta_p_regime"],
            delta_color="off",
        )
    by_c = {r["code"]: r for _, r in df_mnw.iterrows()}
    w_key = "ws_kmh" if unit == "km/h" else "ws_kn"
    g_key = "gust_kmh" if unit == "km/h" else "gust_kn"
    if "tsc265" in by_c and pd.notna(by_c["tsc265"][w_key]):
        rl = by_c["tsc265"]
        g_txt = f"Raff. {rl[g_key]:.1f} {unit} • " if pd.notna(rl[g_key]) else ""
        m3.metric(
            f"Sopravento NNW: Livorno ({rl['Ora Solare']})",
            f"{rl[w_key]:.1f} {unit}",
            delta=f"{g_txt}Dir {rl['wd_card']} ({rl['wd_deg']:.0f}°)" if pd.notna(rl["wd_deg"]) else f"{g_txt}Dir {rl['wd_card']}",
            delta_color="off",
        )
    if "tsc201" in by_c and pd.notna(by_c["tsc201"][w_key]):
        rc = by_c["tsc201"]
        g_txt = f"Raff. {rc[g_key]:.1f} {unit} • " if pd.notna(rc[g_key]) else ""
        m4.metric(
            f"Mare Aperto: Capraia ({rc['Ora Solare']})",
            f"{rc[w_key]:.1f} {unit}",
            delta=f"{g_txt}Dir {rc['wd_card']} ({rc['wd_deg']:.0f}°)" if pd.notna(rc["wd_deg"]) else f"{g_txt}Dir {rc['wd_card']}",
            delta_color="off",
        )

    disp_rows = []
    for _, r_m in df_mnw.iterrows():
        d_str = f"{r_m['wd_card']} ({r_m['wd_deg']:.0f}°)" if pd.notna(r_m["wd_deg"]) else str(r_m["wd_card"])
        disp_rows.append({
            "Codice": r_m["code"],
            "Stazione": r_m["Stazione"],
            "Ruolo": r_m["Ruolo"],
            "Ora Solare": r_m["Ora Solare"],
            f"Vento ({unit})": round(float(r_m[w_key]), 1) if pd.notna(r_m[w_key]) else None,
            f"Raffica ({unit})": round(float(r_m[g_key]), 1) if pd.notna(r_m[g_key]) else None,
            "Direzione": d_str,
            "Temp (°C)": r_m["temp_c"],
            "UR (%)": r_m["rh_pct"],
            "Pressione MSL (hPa)": r_m["smlp_hpa"],
            "Radiazione (W/m²)": r_m["rad_wm2"],
        })
    st.dataframe(pd.DataFrame(disp_rows), use_container_width=True, hide_index=True)


from src.cfr_client import fetch_cfr_sentinels, CFR_STATIONS, _deg_to_card


@st.cache_data(ttl=600)
def get_live_cfr_sentinels():
    sent_csv = os.environ.get("SENTINELS_LIVE_CSV", "data/live/sentinels_15m.csv")
    if os.path.exists(sent_csv):
        try:
            sdf = pd.read_csv(sent_csv, dtype={"code": str})
            cfr_df = sdf[sdf["source"] == "cfr"].copy()
            if not cfr_df.empty:
                cfr_df["time_solare_dt"] = pd.to_datetime(cfr_df["time_solare"])
                now_sol = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(tzinfo=None)
                age_min = (now_sol - cfr_df["time_solare_dt"].max()).total_seconds() / 60.0
                if age_min <= 40.0:
                    rows = []
                    for meta in CFR_STATIONS:
                        sub = cfr_df[cfr_df["code"] == meta["code"]].sort_values("time_solare_dt")
                        if sub.empty:
                            continue
                        last_dt = sub["time_solare_dt"].iloc[-1]
                        def _lv(col):
                            s = sub[col].dropna() if col in sub.columns else pd.Series(dtype=float)
                            return s.iloc[-1] if not s.empty else None
                        wd_v = _lv("wd_deg")
                        rows.append({
                            "code": meta["code"],
                            "Stazione": meta["short"],
                            "Ruolo": meta["role"],
                            "Ora Solare": last_dt.strftime("%H:%M"),
                            "time_solare": last_dt.strftime("%Y-%m-%d %H:%M:%S"),
                            "ws_kmh": _lv("ws_kmh"),
                            "ws_kn": _lv("ws_kn"),
                            "gust_kmh": _lv("gust_kmh"),
                            "gust_kn": _lv("gust_kn"),
                            "wd_deg": wd_v,
                            "wd_card": _deg_to_card(wd_v),
                            "temp_c": _lv("temp_c"),
                            "rh_pct": _lv("rh_pct"),
                        })
                    if rows:
                        return pd.DataFrame(rows), cfr_df, None
        except Exception:
            pass
    return fetch_cfr_sentinels()


df_cfr, df_cfr_series, cfr_warn = get_live_cfr_sentinels()
if cfr_warn:
    st.warning(cfr_warn)
elif not df_cfr.empty:
    st.subheader("Sentinelle Entroterra Immediato (CFR Toscana • 15m Ora Solare)")
    w_key = "ws_kmh" if unit == "km/h" else "ws_kn"
    g_key = "gust_kmh" if unit == "km/h" else "gust_kn"
    cfr_rows = []
    for _, r_c in df_cfr.iterrows():
        d_str = f"{r_c['wd_card']} ({r_c['wd_deg']:.0f}°)" if pd.notna(r_c["wd_deg"]) else str(r_c["wd_card"])
        cfr_rows.append({
            "Codice": r_c["code"],
            "Stazione": r_c["Stazione"],
            "Ruolo": r_c["Ruolo"],
            "Ora Solare": r_c["Ora Solare"],
            f"Vento ({unit})": round(float(r_c[w_key]), 1) if pd.notna(r_c[w_key]) else None,
            f"Raffica ({unit})": round(float(r_c[g_key]), 1) if pd.notna(r_c[g_key]) else None,
            "Direzione": d_str,
            "Temp (°C)": r_c["temp_c"],
            "UR (%)": r_c["rh_pct"],
        })
    st.dataframe(pd.DataFrame(cfr_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# SEZIONE DETECTOR v3.4 & INDICI DI AFFIDABILITÀ LIVE
# ==============================================================================
@st.cache_resource
def get_v35_artifacts():
    return load_v35_artifacts()


@st.cache_resource
def get_corrector_artifacts():
    return load_corrector_artifacts()


@st.cache_resource
def get_nowcaster_artifacts():
    return load_nowcaster_artifacts()


@st.cache_resource
def get_nowcaster_v3_artifacts():
    return load_nowcaster_v3_artifacts()


@st.cache_resource
def get_maestrale_engine_artifacts():
    try:
        return load_maestrale_engine_artifacts()
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False)
def fetch_cached_engine_3d_nwp(today_str: str, tomorrow_str: str) -> pd.DataFrame:
    art = get_maestrale_engine_artifacts()
    if art is None:
        return pd.DataFrame()
    try:
        return fetch_engine_nwp_today(today_str, art, end_date_str=tomorrow_str)
    except Exception:
        return pd.DataFrame()


def compute_model_agreement_indices(df_obs: pd.DataFrame, df_om_in: pd.DataFrame, df_ruc_in: pd.DataFrame) -> pd.DataFrame:
    obs = df_obs[["time_solare_dt", "ws_kn"]].dropna().copy()
    if obs.empty:
        return pd.DataFrame()
    obs["ws_obs"] = pd.to_numeric(obs["ws_kn"], errors="coerce")
    obs["dt"] = obs["time_solare_dt"].dt.floor("15min")
    obs = obs.drop_duplicates("dt").sort_values("dt")

    candidates = []
    if not df_om_in.empty:
        om_idx = df_om_in.copy().set_index("time_dt").sort_index()
        for key in ("arome25", "arome", "icon2i"):
            ws_col = f"wind_speed_10m_{MODELS[key]['id']}"
            if ws_col in om_idx.columns and om_idx[ws_col].notna().any():
                candidates.append((MODELS[key]["label"], pd.to_numeric(om_idx[ws_col], errors="coerce") / 1.852))
    if not df_ruc_in.empty and "wind_speed_10m_ruc" in df_ruc_in.columns:
        ruc_idx = df_ruc_in.copy().set_index("time_dt").sort_index()
        candidates.append(("ICON-2I RUC", pd.to_numeric(ruc_idx["wind_speed_10m_ruc"], errors="coerce") / 1.852))

    rows = []
    for label, ser_kn in candidates:
        ser_15 = ser_kn.resample("15min").interpolate(method="time", limit=4)
        mrg = pd.merge(obs, ser_15.rename("ws_mod").reset_index(), left_on="dt", right_on="time_dt", how="inner").dropna()
        if mrg.empty:
            continue
        recent = mrg.tail(8)
        err = recent["ws_mod"] - recent["ws_obs"]
        mae_2h = float(np.mean(np.abs(err)))
        bias_2h = float(np.mean(err))
        err_now = float(mrg.iloc[-1]["ws_mod"] - mrg.iloc[-1]["ws_obs"])
        accordo_pct = float(np.clip(100.0 * np.exp(-mae_2h / 5.0), 0.0, 100.0))
        rows.append({
            "Modello": label,
            "Accordo Vento (%)": round(accordo_pct, 1),
            "MAE 2h (kn)": round(mae_2h, 2),
            "Bias 2h (kn)": round(bias_2h, 2),
            "Scarto Attuale (kn)": round(err_now, 2),
        })
    return pd.DataFrame(rows)


st.subheader("Motore del Maestrale 3D (Sfondamento & Raffica >=16 kn / 1h)")
now_solare_hdr = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(tzinfo=None)
today_sol_str = now_solare_hdr.strftime("%Y-%m-%d")
tomorrow_sol_str = (now_solare_hdr + timedelta(days=1)).strftime("%Y-%m-%d")
eng_art = get_maestrale_engine_artifacts()
df_engine_3d = fetch_cached_engine_3d_nwp(today_sol_str, tomorrow_sol_str) if eng_art is not None else pd.DataFrame()

if eng_art is not None and not df_engine_3d.empty:
    df_eng_today = df_engine_3d[df_engine_3d["dt"].dt.strftime("%Y-%m-%d") == today_sol_str].copy()
    if not df_eng_today.empty:
        df_obs_am_live = pd.DataFrame()
        if not df.empty and "time_solare_dt" in df.columns:
            obs_t = df[df["time_solare_dt"].dt.strftime("%Y-%m-%d") == today_sol_str].copy()
            hr_obs = obs_t["time_solare_dt"].dt.hour + obs_t["time_solare_dt"].dt.minute / 60.0
            df_obs_am_live = obs_t[hr_obs.between(8.0, 11.75)].copy()
        eng_res = run_maestrale_engine_inference(
            df_eng_today,
            df_obs_am=df_obs_am_live if len(df_obs_am_live) >= 4 else None,
            artifacts=eng_art,
        )
        sem_icon = "🟢" if eng_res["semaforo"] == "VERDE" else ("🟡" if eng_res["semaforo"] == "GIALLO" else "🔴")
        d3 = eng_res["diagnostics"]
        e_cols = st.columns(4)
        e_cols[0].metric(
            label=f"{sem_icon} Verdetto Motore 3D",
            value=eng_res["semaforo"],
            delta=eng_res["verdict"],
            delta_color="off",
        )
        e_cols[1].metric(
            label="Prob. Raffica >=16 kn (1h)",
            value=f"{int(round(eng_res['prob_gust16_1h'] * 100))}%",
            delta=(f"Prob. Sfondamento: {int(round(eng_res['prob_sfondamento'] * 100))}%" if eng_res["prob_sfondamento"] is not None else eng_res["regime"].split("—")[0].strip()),
            delta_color="off",
        )
        e_cols[2].metric(
            label="Ora Inizio Stimata (Solare)",
            value=eng_res["ora_inizio_stimata"],
            delta=eng_res["regime_source"],
            delta_color="off",
        )
        e_cols[3].metric(
            label="Grecale Quota 925 hPa (Cross30)",
            value=f"{d3['cross30_925_pm']:+.1f} kn",
            delta=f"Lapse: {d3['lapse_925_850_pm']:.1f}°C | ΔP 20km: {d3['dP_R4_NNW_SSE_pm']:+.2f} hPa",
            delta_color="off",
        )

st.subheader("Affidabilità Modelli Live (Passo 15m)")
v35_art = get_v35_artifacts()
v35_summary, v35_df = evaluate_live_v35(df, df_om, v35_art) if (v35_art is not None and not df_om.empty) else ({}, pd.DataFrame())
corr_art = get_corrector_artifacts()
corr_df = evaluate_live_corrector(df_om, corr_art) if (corr_art is not None and not df_om.empty) else pd.DataFrame()

now_v3_art = get_nowcaster_v3_artifacts()
now_summary, now_df = (
    evaluate_live_nowcaster_v3(df, df_om, corr_df, df_engine_3d, now_v3_art)
    if (now_v3_art is not None and not df_om.empty and not corr_df.empty and not df_engine_3d.empty)
    else ({}, pd.DataFrame())
)
if "ws_1h_kn" not in now_summary:
    now_art = get_nowcaster_artifacts()
    now_summary, now_df = (
        evaluate_live_nowcaster(df, df_om, corr_df, now_art, df_sesto=df_sesto)
        if (now_art is not None and not df_om.empty and not corr_df.empty)
        else ({}, pd.DataFrame())
    )

if "ws_1h_kn" in now_summary:
    suf_n = "kn" if unit == "kn" else "kmh"
    if now_summary.get("version") == "v3_3d_engine":
        now_badge = (
            f" • **Stage 2 v3 (Motore 3D + Persistenza)** "
            f"`Cross30: {now_summary['cross30_925_kn']:+.1f} kn | Lapse: {now_summary['lapse_925_850_c']:.1f}°C | ΔP 20km: {now_summary['dp_r4_hpa']:+.2f} hPa`"
        )
    else:
        now_badge = " • Stage 2 v2 (fallback)"
        if now_summary.get("has_sesto"):
            parts_s = []
            if now_summary.get("t_sesto_c") is not None:
                parts_s.append(f"T Sesto: `{now_summary['t_sesto_c']:.1f} °C`")
            if now_summary.get("dt_sesto_costa_c") is not None:
                parts_s.append(f"ΔT Sesto−Costa: `{now_summary['dt_sesto_costa_c']:+.1f} °C`")
            if now_summary.get("dp_sesto_vada_hpa") is not None:
                parts_s.append(f"ΔP Sesto−Vada: `{now_summary['dp_sesto_vada_hpa']:+.1f} hPa`")
            if parts_s:
                now_badge += " • Asse Firenze–Vada (`2395`): " + ", ".join(parts_s)
    st.markdown(f"**Nowcasting Vento Live (da misura `{now_summary['t0_str']}` solare → `+5h`)**{now_badge}")
    horizons_ui = [("1h", "+1h"), ("2h", "+2h"), ("3h", "+3h")]
    if f"ws_4h_{suf_n}" in now_summary:
        horizons_ui.append(("4h", "+4h"))
    n_cols = st.columns(len(horizons_ui))
    for col_ui, (tag_h, lbl_h) in zip(n_cols, horizons_ui):
        if f"ws_{tag_h}_{suf_n}" in now_summary:
            v_h = now_summary[f"ws_{tag_h}_{suf_n}"]
            q10_h = now_summary[f"q10_{tag_h}_{suf_n}"]
            q90_h = now_summary[f"q90_{tag_h}_{suf_n}"]
            d_ai = now_summary[f"delta_ai_{tag_h}_{suf_n}"]
            col_ui.metric(
                label=f"Nowcast {lbl_h} (P10–P90: {q10_h:.1f}–{q90_h:.1f} {unit})",
                value=f"{v_h:.1f} {unit}",
                delta=f"{d_ai:+.1f} {unit} vs AI Statico",
                delta_color="off",
            )
agree_df = compute_model_agreement_indices(df, df_om, df_ruc)
agree_map = {r["Modello"]: r for _, r in agree_df.iterrows()} if not agree_df.empty else {}

def _rel_dot(pct: float) -> str:
    return "🟢" if pct >= 70.0 else ("🟡" if pct >= 45.0 else "🔴")

cards = []
if "AR25" in v35_summary:
    info = v35_summary["AR25"]
    cards.append(("AROME 2.5 (v3.5)", info["aff_pct"], f"Scarto vento: {info['err_ws_kn']:.1f} kn"))
if "AROME HD" in agree_map:
    r_hd = agree_map["AROME HD"]
    cards.append(("AROME HD (Accordo 2h)", r_hd["Accordo Vento (%)"], f"Scarto vento: {r_hd['Scarto Attuale (kn)']:+.1f} kn"))
if "ICON" in v35_summary:
    info = v35_summary["ICON"]
    cards.append(("ICON-2I (v3.5)", info["aff_pct"], f"Scarto vento: {info['err_ws_kn']:.1f} kn"))
if "ICON-2I RUC" in agree_map:
    r_ruc = agree_map["ICON-2I RUC"]
    cards.append(("ICON-2I RUC (Accordo 2h)", r_ruc["Accordo Vento (%)"], f"Scarto vento: {r_ruc['Scarto Attuale (kn)']:+.1f} kn"))

if cards:
    c_cols = st.columns(len(cards))
    for idx, (title_c, pct_c, delta_c) in enumerate(cards):
        with c_cols[idx]:
            st.metric(label=f"{_rel_dot(pct_c)} {title_c}", value=f"{pct_c:.1f}%", delta=delta_c, delta_color="off")

if v35_summary:
    st.markdown("**Elementi che determinano l'affidabilità attuale (v3.5)**")
    factor_rows = []
    tag_labels = {"AR25": "AROME 2.5", "ICON": "ICON-2I"}
    for tag, info in v35_summary.items():
        dir_txt = f"{info['err_dir_deg']:.0f}°" if info.get("err_dir_deg") is not None else "N/D"
        factor_rows.append({
            "Modello": tag_labels.get(tag, tag),
            "Affidabilità (%)": f"{info['aff_pct']:.1f}%",
            "Scarto Intensità (kn)": info["err_ws_kn"],
            "Scarto Direzione (°)": dir_txt,
            "Errore Vettoriale (kn)": info["err_vec_kn"],
            "Trend Errore 1h (kn)": f"{info['derr_1h_kn']:+.2f}",
            "Errore Rampa 3h (kn)": info["err_acc3h_kn"],
            "Scarto ΔP 3h (hPa)": info["err_dP_3h_hpa"],
            "Deficit Radiazione (%)": f"{info['rad_def_pct']:.1f}%",
        })
    st.dataframe(pd.DataFrame(factor_rows), use_container_width=True, hide_index=True)

now_solare_ui = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(tzinfo=None)
x_min_win = now_solare_ui.replace(hour=0, minute=0, second=0, microsecond=0)
x_max_win = (now_solare_ui + timedelta(days=1)).replace(hour=23, minute=59, second=59, microsecond=0)

if not v35_df.empty:
    fig_det = make_subplots(specs=[[{"secondary_y": True}]])
    for tag, label, col in [("AR25", "AROME 2.5", "#1f77b4"), ("ICON", "ICON-2I", "#2ca02c")]:
        if f"Aff_{tag}" in v35_df.columns:
            fig_det.add_trace(
                go.Scatter(x=v35_df["dt"], y=v35_df[f"Aff_{tag}"], mode="lines", name=f"Affidabilità % ({label})", line=dict(color=col, width=2)),
                secondary_y=False,
            )
            fig_det.add_trace(
                go.Scatter(x=v35_df["dt"], y=v35_df[f"cusum_{tag}"], mode="lines", name=f"CUSUM ({label})", line=dict(color=col, dash="dot", width=1.6)),
                secondary_y=True,
            )
    fig_det.update_yaxes(title_text="Affidabilità (%)", range=[0, 105], secondary_y=False)
    fig_det.update_yaxes(title_text="CUSUM", secondary_y=True)
    fig_det.update_layout(
        title="Andamento Affidabilità v3.5 (%) e CUSUM",
        xaxis_range=[x_min_win, x_max_win],
        height=320,
        hovermode="x unified",
        margin=dict(l=40, r=40, t=45, b=30),
    )
    st.plotly_chart(fig_det, use_container_width=True)

def _wind_marker_kwargs(dir_series, size_arrow: int = 10):
    dirs = pd.to_numeric(dir_series, errors="coerce")
    symbols = ["arrow" if pd.notna(d) else "circle" for d in dirs]
    angles = [float((d + 180) % 360) if pd.notna(d) else 0.0 for d in dirs]
    sizes = [size_arrow if pd.notna(d) else 5 for d in dirs]
    return dict(symbol=symbols, angle=angles, size=sizes)


def build_chart(
    title: str,
    y_title: str,
    lamma_y,
    om_col_prefix: str,
    convert_kn: bool = False,
    wind_arrows: bool = False,
):
    fig = go.Figure()
    lamma_kwargs = {}
    if wind_arrows and "wd_deg" in df.columns:
        lamma_kwargs["marker"] = _wind_marker_kwargs(df["wd_deg"], size_arrow=9)
        lamma_kwargs["customdata"] = df["wd_deg"].fillna(-1)
        lamma_kwargs["hovertemplate"] = f"%{{y}} {y_title} • Dir: %{{customdata:.0f}}°<extra>LaMMA (misurato)</extra>"

    fig.add_trace(
        go.Scatter(
            x=df["time_solare_dt"],
            y=lamma_y,
            mode="lines+markers",
            name="LaMMA (misurato)",
            **lamma_kwargs,
        )
    )

    if not df_om.empty:
        active_models = []
        if show_arome25:
            active_models.append("arome25")
        if show_arome:
            active_models.append("arome")
        if show_icon2i:
            active_models.append("icon2i")

        for key in active_models:
            m_id = MODELS[key]["id"]
            m_label = MODELS[key]["label"]
            m_dash = MODELS[key]["dash"]
            col_name = f"{om_col_prefix}_{m_id}"
            if col_name in df_om.columns:
                y_vals = (
                    (df_om[col_name] / 1.852).round(2)
                    if (convert_kn and unit == "kn")
                    else df_om[col_name]
                )
                extra_kwargs = {}
                mode = "lines"
                dir_col = f"wind_direction_10m_{m_id}"
                if wind_arrows and dir_col in df_om.columns:
                    mode = "lines+markers"
                    extra_kwargs["marker"] = _wind_marker_kwargs(df_om[dir_col], size_arrow=10)
                    extra_kwargs["customdata"] = df_om[dir_col].fillna(-1)
                    extra_kwargs["hovertemplate"] = f"%{{y}} {y_title} • Dir: %{{customdata:.0f}}°<extra>{m_label}</extra>"

                fig.add_trace(
                    go.Scatter(
                        x=df_om["time_dt"],
                        y=y_vals,
                        mode=mode,
                        name=m_label,
                        line=dict(dash=m_dash),
                        **extra_kwargs,
                    )
                )

    if show_ruc and not df_ruc.empty:
        ruc_col = f"{om_col_prefix}_ruc"
        if ruc_col in df_ruc.columns:
            y_vals = (
                (df_ruc[ruc_col] / 1.852).round(2)
                if (convert_kn and unit == "kn")
                else df_ruc[ruc_col]
            )
            extra_kwargs = {}
            mode = "lines"
            if wind_arrows and "wind_direction_10m_ruc" in df_ruc.columns:
                mode = "lines+markers"
                extra_kwargs["marker"] = _wind_marker_kwargs(df_ruc["wind_direction_10m_ruc"], size_arrow=10)
                extra_kwargs["customdata"] = df_ruc["wind_direction_10m_ruc"].fillna(-1)
                extra_kwargs["hovertemplate"] = f"%{{y}} {y_title} • Dir: %{{customdata:.0f}}°<extra>ICON-2I RUC</extra>"

            fig.add_trace(
                go.Scatter(
                    x=df_ruc["time_dt"],
                    y=y_vals,
                    mode=mode,
                    name="ICON-2I RUC",
                    line=dict(dash="dashdot"),
                    **extra_kwargs,
                )
            )

    now_solare_ui = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(tzinfo=None)
    x_min = now_solare_ui.replace(hour=0, minute=0, second=0, microsecond=0)
    x_max = (now_solare_ui + timedelta(days=1)).replace(hour=23, minute=59, second=59, microsecond=0)

    fig.update_layout(
        title=title,
        yaxis_title=y_title,
        xaxis_range=[x_min, x_max],
        height=360 if wind_arrows else 340,
        hovermode="x unified",
        margin=dict(l=40, r=20, t=45, b=30),
    )
    return fig


wind_fig = build_chart(
    f"Velocità e direzione vento ({unit})",
    unit,
    df[val_col],
    "wind_speed_10m",
    convert_kn=True,
    wind_arrows=True,
)
if not corr_df.empty:
    suf_u = "kn" if unit == "kn" else "kmh"
    wind_fig.add_trace(
        go.Scatter(
            x=corr_df["dt"],
            y=corr_df[f"ws_q90_{suf_u}"].round(1),
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    wind_fig.add_trace(
        go.Scatter(
            x=corr_df["dt"],
            y=corr_df[f"ws_q10_{suf_u}"].round(1),
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(148, 103, 189, 0.14)",
            name="Banda P10–P90 (AI)",
            hoverinfo="skip",
        )
    )
    wind_fig.add_trace(
        go.Scatter(
            x=corr_df["dt"],
            y=corr_df[f"ws_corr_{suf_u}"].round(1),
            mode="lines",
            name="Correttore AI (AR25+ICON Q50→Q75)",
            line=dict(color="#9467bd", width=2.6),
        )
    )
if not now_df.empty:
    suf_u = "kn" if unit == "kn" else "kmh"
    wind_fig.add_trace(
        go.Scatter(
            x=now_df["dt"],
            y=now_df[f"ws_now_q90_{suf_u}"].round(1),
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    wind_fig.add_trace(
        go.Scatter(
            x=now_df["dt"],
            y=now_df[f"ws_now_q10_{suf_u}"].round(1),
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(214, 39, 40, 0.16)",
            name="Banda P10–P90 (Nowcast)",
            hoverinfo="skip",
        )
    )
    wind_fig.add_trace(
        go.Scatter(
            x=now_df["dt"],
            y=now_df[f"ws_now_{suf_u}"].round(1),
            mode="lines",
            name="Nowcast Live Stage 2 (0→+5h)",
            line=dict(color="#d62728", width=3.2),
        )
    )
st.plotly_chart(wind_fig, use_container_width=True)
st.plotly_chart(
    build_chart("Pressione atmosferica (hPa)", "hPa", df["press_hpa"], "pressure_msl"),
    use_container_width=True,
)
st.plotly_chart(
    build_chart("Radiazione solare (W/m²)", "W/m²", df["rad_wm2"], "shortwave_radiation"),
    use_container_width=True,
)
st.plotly_chart(
    build_chart("Temperatura aria (°C)", "°C", df["temp_c"], "temperature_2m"),
    use_container_width=True,
)
st.plotly_chart(
    build_chart("Umidità relativa (%)", "%", df["rh_pct"], "relative_humidity_2m"),
    use_container_width=True,
)

with st.expander("Ultimi dati acquisiti"):
    st.dataframe(df.tail(25), use_container_width=True)

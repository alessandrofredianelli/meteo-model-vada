import glob
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from src.corrector_mm_hgbr_live import evaluate_live_corrector, load_corrector_artifacts
from src.detector_v35_live import evaluate_live_v35, load_v35_artifacts
from src.fetch_vada_lamma_15m import digitize_lamma_day
from src.maestrale_engine_live import (
    fetch_engine_nwp_today,
    load_maestrale_engine_artifacts,
    run_maestrale_engine_inference,
)
from src.nowcaster_vada_live import (
    evaluate_live_nowcaster_v3,
    evaluate_live_nowcaster_v4,
    evaluate_live_nowcaster_v5,
    load_nowcaster_v3_artifacts,
    load_nowcaster_v4_artifacts,
    load_nowcaster_v5_artifacts,
)
from src.profile_3d_live import evaluate_live_profile_3d, load_profile_3d_artifacts
from src.wind_dir_3d_live import evaluate_live_wind_dir_3d, load_wind_dir_3d_artifacts

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VADA_LAT = 43.35
VADA_LON = 10.45


def now_solare_naive() -> datetime:
    """Ora solare italiana (Etc/GMT-1, sempre UTC+1, mai CEST)."""
    return (datetime.now(timezone.utc) + timedelta(hours=1)).replace(tzinfo=None)


def deg_to_card(deg) -> str:
    if deg is None or pd.isna(deg):
        return "-"
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((float(deg) + 11.25) // 22.5) % 16]


def _clean_val(v, nd: int = 1):
    if v is None or pd.isna(v):
        return None
    return round(float(v), nd)


def fetch_vada_obs_for_date(date_str: str) -> tuple[pd.DataFrame, str]:
    """
    Carica le osservazioni 15m (ora solare Etc/GMT-1) di Vada 3950 per `date_str` (06:00-20:00).
    Ordine di sorgente:
      1. Archivio locale `data_lake/VADA_(LAMMA).csv` (se presente in ambiente locale)
      2. Download & digitalizzazione live dai grafici PNG ufficiali LaMMA (`digitize_lamma_day`)
      3. Fallback/integrazione da `data/live/vada_lamma_15m.csv`
    """
    t_start = pd.Timestamp(f"{date_str} 06:00:00")
    t_end = pd.Timestamp(f"{date_str} 20:00:00")

    # 1. Local data_lake archive (if available locally)
    lake_csv = os.path.join(BASE_DIR, "data_lake", "VADA_(LAMMA).csv")
    if os.path.exists(lake_csv):
        try:
            df = pd.read_csv(lake_csv, na_values=[-999, "-999", -999.0])
            df["time_solare_dt"] = pd.to_datetime(df["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S", errors="coerce")
            sub = df[(df["time_solare_dt"] >= t_start) & (df["time_solare_dt"] <= t_end)].copy()
            if len(sub) >= 12:
                sub = sub.dropna(subset=["time_solare_dt"]).drop_duplicates("time_solare_dt").sort_values("time_solare_dt").reset_index(drop=True)
                sub["ws_kn"] = pd.to_numeric(sub["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
                sub["gust_kn"] = pd.to_numeric(sub["Velocità_del_Vento_Massima_[m/s]"], errors="coerce") * 1.94384
                sub["wd_deg"] = pd.to_numeric(sub["Direzione_Prevalente_del_Vento_[deg]"], errors="coerce")
                sub["wd_deg"] = np.where((sub["wd_deg"] <= 0) | (sub["wd_deg"] > 360), np.nan, sub["wd_deg"])
                sub["press_hpa"] = pd.to_numeric(sub["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
                sub["rh_pct"] = pd.to_numeric(sub["Umidità_relativa_media_[%]"], errors="coerce")
                sub["rad_wm2"] = pd.to_numeric(sub["Radiazione_Solare_Globale_Cumulata_[J/mq]"], errors="coerce") / 900.0
                if "Temperatura_Media_[°C]" in sub.columns:
                    sub["temp_c"] = pd.to_numeric(sub["Temperatura_Media_[°C]"], errors="coerce")
                else:
                    sub["temp_c"] = np.nan
                return sub[["time_solare_dt", "ws_kn", "gust_kn", "wd_deg", "press_hpa", "rh_pct", "rad_wm2", "temp_c"]], "Archivio CSV LaMMA 3950"
        except Exception:
            pass

    # 2. Live digitization from official LaMMA PNG charts for `date_str`
    day_dt = datetime.strptime(date_str, "%Y-%m-%d")
    today_sol = now_solare_naive().date()
    is_past = day_dt.date() < today_sol
    lamma_df = pd.DataFrame()
    try:
        lamma_df = digitize_lamma_day(day_dt, station_id="3950", force_full_day=is_past)
    except Exception:
        lamma_df = pd.DataFrame()

    if not lamma_df.empty:
        lamma_df["time_solare_dt"] = pd.to_datetime(lamma_df["time_solare"], errors="coerce")
        sub = lamma_df[(lamma_df["time_solare_dt"] >= t_start) & (lamma_df["time_solare_dt"] <= t_end)].copy()
        if not sub.empty:
            sub = sub.dropna(subset=["time_solare_dt"]).drop_duplicates("time_solare_dt").sort_values("time_solare_dt").reset_index(drop=True)
            for col in ("ws_kn", "wd_deg", "press_hpa", "rh_pct", "rad_wm2", "temp_c"):
                if col not in sub.columns:
                    sub[col] = np.nan
                sub[col] = pd.to_numeric(sub[col], errors="coerce")
            # I grafici PNG LaMMA espongono vento medio 15m; stima raffica solo per diagnostica interna Motore 3D
            sub["gust_kn"] = sub["ws_kn"] * 1.25
            return sub[["time_solare_dt", "ws_kn", "gust_kn", "wd_deg", "press_hpa", "rh_pct", "rad_wm2", "temp_c"]], "LaMMA 3950 Live (PNG 15m)"

    # 3. Fallback to tracked live CSV (`data/live/vada_lamma_15m.csv`)
    live_csv = os.path.join(BASE_DIR, "data", "live", "vada_lamma_15m.csv")
    if os.path.exists(live_csv):
        try:
            df = pd.read_csv(live_csv)
            df["time_solare_dt"] = pd.to_datetime(df["time_solare"], errors="coerce")
            sub = df[(df["time_solare_dt"] >= t_start) & (df["time_solare_dt"] <= t_end)].copy()
            if not sub.empty:
                sub = sub.dropna(subset=["time_solare_dt"]).drop_duplicates("time_solare_dt").sort_values("time_solare_dt").reset_index(drop=True)
                for col in ("ws_kn", "wd_deg", "press_hpa", "rh_pct", "rad_wm2", "temp_c"):
                    if col not in sub.columns:
                        sub[col] = np.nan
                    sub[col] = pd.to_numeric(sub[col], errors="coerce")
                sub["gust_kn"] = sub["ws_kn"] * 1.25
                return sub[["time_solare_dt", "ws_kn", "gust_kn", "wd_deg", "press_hpa", "rh_pct", "rad_wm2", "temp_c"]], "LaMMA 3950 Live CSV"
        except Exception:
            pass

    return pd.DataFrame(), "Nessun dato reale LaMMA disponibile"


def fetch_om_standard_for_date(date_str: str) -> tuple[pd.DataFrame, str]:
    """
    Scarica AROME 2.5km + ICON-2I 2.2km orari su Vada (43.35, 10.45) in ora solare Etc/GMT-1
    con velocità in km/h (formato atteso da Detector v3.5, Correttore e Nowcaster v3).
    """
    d_next = (pd.to_datetime(date_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # Local data_lake archive if present
    lake_nwp = os.path.join(BASE_DIR, "data_lake", "NWP_ICON2I_AROME_VADA.csv")
    if os.path.exists(lake_nwp):
        try:
            nwp = pd.read_csv(lake_nwp)
            nwp["time_dt"] = pd.to_datetime(nwp["time_solare"])
            sub = nwp[(nwp["time_dt"] >= f"{date_str} 00:00:00") & (nwp["time_dt"] <= f"{d_next} 02:00:00")].copy()
            if len(sub) >= 24:
                sub = sub.drop_duplicates("time_dt").sort_values("time_dt").reset_index(drop=True)
                for c in sub.columns:
                    if "wind_speed_10m_" in c or "wind_gusts_10m_" in c:
                        sub[c] = sub[c] * 1.852
                return sub, "Archivio NWP locale"
        except Exception:
            pass

    today_sol = pd.Timestamp(now_solare_naive().date())
    req_dt = pd.to_datetime(date_str).normalize()
    is_hist = req_dt < (today_sol - pd.Timedelta(days=2))
    base_url = (
        "https://historical-forecast-api.open-meteo.com/v1/forecast"
        if is_hist
        else "https://api.open-meteo.com/v1/forecast"
    )
    src_lbl = "Open-Meteo Historical Forecast" if is_hist else "Open-Meteo Forecast Live"

    r = requests.get(
        base_url,
        params={
            "latitude": VADA_LAT,
            "longitude": VADA_LON,
            "start_date": date_str,
            "end_date": d_next,
            "hourly": "wind_speed_10m,wind_direction_10m,wind_gusts_10m,pressure_msl,temperature_2m,relative_humidity_2m,shortwave_radiation,cloud_cover",
            "models": "meteofrance_arome_france,italia_meteo_arpae_icon_2i",
            "timezone": "Etc/GMT-1",
            "wind_speed_unit": "kmh",
        },
        timeout=25,
    )
    r.raise_for_status()
    hourly = r.json().get("hourly", {})
    df_om = pd.DataFrame(hourly)
    if df_om.empty or "time" not in df_om.columns:
        return pd.DataFrame(), src_lbl
    df_om["time_dt"] = pd.to_datetime(df_om["time"])
    df_om = df_om.drop_duplicates("time_dt").sort_values("time_dt").reset_index(drop=True)
    return df_om, src_lbl


def fetch_engine_nwp_for_date(date_str: str, eng_art: dict) -> pd.DataFrame:
    """Carica la matrice 16 punti (superficie + 100m + 925/850 hPa) per il Motore 3D e Nowcaster v3."""
    d_next = (pd.to_datetime(date_str) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # Local data_lake parquet if available
    gh_dir = os.path.join(BASE_DIR, "data_lake", "gh_om_artifacts")
    yr = date_str[:4]
    if os.path.isdir(gh_dir):
        block_files = sorted(glob.glob(os.path.join(gh_dir, f"vada_om_{yr}_*", "om_concentric_*.parquet")))
        if block_files:
            try:
                dfs = []
                for f in block_files:
                    tmp = pd.read_parquet(f)
                    tmp["dt"] = pd.to_datetime(tmp["time_solare"])
                    sub = tmp[(tmp["dt"] >= f"{date_str} 00:00:00") & (tmp["dt"] <= f"{d_next} 02:00:00")]
                    if not sub.empty:
                        dfs.append(sub)
                if dfs:
                    df_c = pd.concat(dfs, ignore_index=True).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
                    ic_p = os.path.join(gh_dir, "vada_om_ERA5_CORNERS", "om_era5_corners_comparison_2024_2026.parquet")
                    if os.path.exists(ic_p):
                        om_c = pd.read_parquet(ic_p)
                        om_c["dt"] = pd.to_datetime(om_c["time_solare"])
                        om_c = om_c.drop_duplicates("dt")
                        df_c = pd.merge(df_c, om_c.drop(columns=["time_solare"], errors="ignore"), on="dt", how="inner")
                    df_c["hour"] = df_c["dt"].dt.hour
                    if len(df_c) >= 24 and "ICON_ws_925hPa__R0_0km_C" in df_c.columns:
                        return df_c
            except Exception:
                pass

    return fetch_engine_nwp_today(date_str, eng_art, end_date_str=d_next)


def build_day_simulation_payload(date_str: str) -> dict:
    """
    Esegue la simulazione strettamente causale 15m × 15m (09:00 → 18:00 ora solare Etc/GMT-1)
    per la data `date_str`, combinando Motore 3D, Nowcaster Stage 2 v3 e Detector v3.5.
    """
    corr_art = load_corrector_artifacts()
    prof3d_art = load_profile_3d_artifacts()
    wd_ml_art = load_wind_dir_3d_artifacts()
    now_v5_art = load_nowcaster_v5_artifacts()
    now_v4_art = None if now_v5_art is not None else load_nowcaster_v4_artifacts()
    now_v3_art = None if (now_v5_art is not None or now_v4_art is not None) else load_nowcaster_v3_artifacts()
    v35_art = load_v35_artifacts()
    eng_art = load_maestrale_engine_artifacts()

    obs_day, obs_src = fetch_vada_obs_for_date(date_str)
    om_win, nwp_src = fetch_om_standard_for_date(date_str)
    if om_win.empty:
        raise RuntimeError(f"Nessun dato NWP (AROME/ICON-2I) disponibile su Open-Meteo per il {date_str}.")

    eng_win = fetch_engine_nwp_for_date(date_str, eng_art)
    eng_today = eng_win[eng_win["dt"].dt.strftime("%Y-%m-%d") == date_str].copy()
    if eng_today.empty:
        raise RuntimeError(f"Matrice 3D Open-Meteo vuota per il {date_str}.")

    corr_df = evaluate_live_corrector(om_win, corr_art)
    prof3d_df = evaluate_live_profile_3d(om_win, corr_df, eng_win, prof3d_art) if prof3d_art is not None else pd.DataFrame()
    wd_ml_df = evaluate_live_wind_dir_3d(om_win, eng_win, wd_ml_art) if wd_ml_art is not None else pd.DataFrame()

    om_15 = om_win.set_index("time_dt")[
        [
            "wind_speed_10m_meteofrance_arome_france",
            "wind_direction_10m_meteofrance_arome_france",
            "wind_speed_10m_italia_meteo_arpae_icon_2i",
        ]
    ].resample("15min").interpolate("time", limit=4).reset_index()
    om_15["ar25_kn"] = om_15["wind_speed_10m_meteofrance_arome_france"] / 1.852
    om_15["icon_kn"] = om_15["wind_speed_10m_italia_meteo_arpae_icon_2i"] / 1.852
    om_15["ar25_wd"] = om_15["wind_direction_10m_meteofrance_arome_france"]
    c_15 = corr_df.set_index("dt")[["ws_corr_kn"]].resample("15min").interpolate("time", limit=4).reset_index()
    if not prof3d_df.empty:
        p3_15 = prof3d_df.set_index("dt")[["ws_prof3d_kn"]].resample("15min").interpolate("time", limit=4).reset_index()
    else:
        p3_15 = pd.DataFrame(columns=["dt", "ws_prof3d_kn"])

    grid_times = pd.date_range(f"{date_str} 08:00:00", f"{date_str} 20:00:00", freq="15min")
    base_g = pd.DataFrame({"dt": grid_times})
    if not obs_day.empty:
        base_g = pd.merge(
            base_g,
            obs_day[["time_solare_dt", "ws_kn", "gust_kn", "wd_deg", "press_hpa", "rh_pct", "rad_wm2"]],
            left_on="dt",
            right_on="time_solare_dt",
            how="left",
        )
    else:
        for c in ("ws_kn", "gust_kn", "wd_deg", "press_hpa", "rh_pct", "rad_wm2"):
            base_g[c] = np.nan

    base_g = pd.merge(base_g, om_15[["time_dt", "ar25_kn", "icon_kn", "ar25_wd"]], left_on="dt", right_on="time_dt", how="left")
    base_g = pd.merge(base_g, c_15[["dt", "ws_corr_kn"]], on="dt", how="left")
    if not p3_15.empty:
        base_g = pd.merge(base_g, p3_15[["dt", "ws_prof3d_kn"]], on="dt", how="left")
    else:
        base_g["ws_prof3d_kn"] = base_g["ws_corr_kn"]
    if not wd_ml_df.empty:
        base_g = pd.merge(base_g, wd_ml_df[["dt", "wd_ml_deg"]], on="dt", how="left")
    else:
        base_g["wd_ml_deg"] = base_g["ar25_wd"]

    # Detector v3.5 causal series (CUSUM at t uses only <=t)
    det_map = {}
    if not obs_day.empty:
        _, det_df = evaluate_live_v35(obs_day, om_win, v35_art)
        if not det_df.empty:
            for _, dr in det_df.iterrows():
                det_map[dr["dt"].strftime("%H:%M")] = {
                    "aff_ar": _clean_val(dr.get("Aff_AR25"), 0),
                    "cusum_ar": _clean_val(dr.get("cusum_AR25"), 2),
                }

    # Build compact series `s`: [t, ws, gust, wd, card, ar25, ar25_wd, icon, corr, prof3d, wd_ml]
    series_compact = []
    for _, r in base_g.iterrows():
        series_compact.append([
            r["dt"].strftime("%H:%M"),
            _clean_val(r["ws_kn"], 1),
            _clean_val(r["gust_kn"], 1),
            _clean_val(r["wd_deg"], 0),
            deg_to_card(r["wd_deg"]),
            _clean_val(r["ar25_kn"], 1),
            _clean_val(r["ar25_wd"], 0),
            _clean_val(r["icon_kn"], 1),
            _clean_val(r["ws_corr_kn"], 1),
            _clean_val(r["ws_prof3d_kn"], 1),
            _clean_val(r["wd_ml_deg"], 0),
        ])

    # Ora di passaggio a soglia 15.5 kn del Profilo 3D AI (per stabilizzare Regime B)
    t_prof3d_155 = None
    if not p3_15.empty:
        p3_day_pm = p3_15[(p3_15["dt"] >= f"{date_str} 10:00:00") & (p3_15["dt"] <= f"{date_str} 20:00:00")]
        hit = p3_day_pm[p3_day_pm["ws_prof3d_kn"] >= 15.5]
        if not hit.empty:
            t_hit = hit["dt"].iloc[0]
            t_prof3d_155 = t_hit.hour + t_hit.minute / 60.0

    # Build causal frames `f` from 09:00 to 18:00 every 15 minutes
    frames_compact = []
    max_obs_dt = obs_day["time_solare_dt"].max() if not obs_day.empty else None
    step_times = pd.date_range(f"{date_str} 09:00:00", f"{date_str} 18:00:00", freq="15min")

    for t0 in step_times:
        if max_obs_dt is not None and t0 > max_obs_dt + pd.Timedelta(minutes=15):
            # Se stiamo simulando oggi in tempo reale, fermati all'ultimo dato reale acquisito
            continue
        t0_str = t0.strftime("%H:%M")
        obs_until_t0 = obs_day[obs_day["time_solare_dt"] <= t0].copy() if not obs_day.empty else pd.DataFrame()
        if obs_until_t0.empty:
            continue
        cur = obs_until_t0.iloc[-1]

        # Passa osservazioni mattutine al Motore 3D solo da t0 >= 10:45 (finestra AM completa, evita salti 09:00-10:30)
        if t0 >= pd.Timestamp(f"{date_str} 10:45:00"):
            am_cut = min(t0, pd.Timestamp(f"{date_str} 11:45:00"))
            obs_am = obs_day[(obs_day["time_solare_dt"] >= f"{date_str} 08:00:00") & (obs_day["time_solare_dt"] <= am_cut)].copy()
        else:
            obs_am = pd.DataFrame()
        eng_res = run_maestrale_engine_inference(
            eng_today,
            df_obs_am=obs_am if len(obs_am) >= 4 else None,
            artifacts=eng_art,
        )

        # In Regime B (crescita progressiva), ancora la riga viola al passaggio a soglia del Profilo 3D AI (0.25*tim_B + 0.75*Prof3D)
        if "Regime A" not in str(eng_res.get("regime", "")) and t_prof3d_155 is not None:
            h_raw = eng_res.get("ora_inizio_stimata", "-")
            if isinstance(h_raw, str) and ":" in h_raw:
                hh_r, mm_r = h_raw.split(":")
                t_b = int(hh_r) + int(mm_r) / 60.0
                t_blend = 0.25 * t_b + 0.75 * t_prof3d_155
                hh_b = int(np.floor(t_blend))
                mm_b = int(round((t_blend - hh_b) * 60))
                if mm_b == 60:
                    hh_b += 1
                    mm_b = 0
                eng_res["ora_inizio_stimata"] = f"{hh_b:02d}:{mm_b:02d}"

        if now_v5_art is not None:
            now_sum, now_df = evaluate_live_nowcaster_v5(
                obs_until_t0, om_win, corr_df, eng_win, now_v5_art, eng_res=eng_res, prof3d_df=prof3d_df
            )
        elif now_v4_art is not None:
            now_sum, now_df = evaluate_live_nowcaster_v4(obs_until_t0, om_win, corr_df, eng_win, now_v4_art)
        else:
            now_sum, now_df = evaluate_live_nowcaster_v3(obs_until_t0, om_win, corr_df, eng_win, now_v3_art)
        nc_compact = []
        if not now_df.empty:
            for _, nr in now_df.iterrows():
                if nr["dt"] <= pd.Timestamp(f"{date_str} 20:00:00"):
                    nc_compact.append([
                        nr["dt"].strftime("%H:%M"),
                        _clean_val(nr["ws_now_kn"], 1),
                        _clean_val(nr["ws_now_q10_kn"], 1),
                        _clean_val(nr["ws_now_q90_kn"], 1),
                    ])

        det_info = det_map.get(t0_str, {"aff_ar": None, "cusum_ar": 0.0})
        diag = eng_res.get("diagnostics", {})

        frames_compact.append([
            t0_str,                                    # 0
            _clean_val(cur["ws_kn"], 1),               # 1
            _clean_val(cur["gust_kn"], 1),             # 2
            _clean_val(cur["wd_deg"], 0),              # 3
            deg_to_card(cur["wd_deg"]),                # 4
            _clean_val(cur["press_hpa"], 1),           # 5
            _clean_val(cur["rh_pct"], 0),              # 6
            _clean_val(cur["rad_wm2"], 0),             # 7
            eng_res["semaforo"],                       # 8
            eng_res["regime"],                         # 9
            eng_res["prob_sfondamento"],               # 10
            eng_res["prob_gust16_1h"],                 # 11
            eng_res["ora_inizio_stimata"],             # 12
            diag.get("cross30_925_pm", 0.0),           # 13
            diag.get("lapse_925_850_pm", 0.0),         # 14
            diag.get("dP_R4_NNW_SSE_pm", 0.0),         # 15
            det_info["cusum_ar"],                      # 16
            det_info["aff_ar"],                        # 17
            now_sum.get("ws_1h_kn"),                   # 18
            now_sum.get("ws_2h_kn"),                   # 19
            now_sum.get("ws_3h_kn"),                   # 20
            nc_compact,                                # 21
        ])

    if not frames_compact:
        raise RuntimeError(
            f"Nessuna osservazione reale Vada 3950 trovata tra le 09:00 e le 18:00 per il {date_str} ({obs_src})."
        )

    dt_fmt = pd.to_datetime(date_str).strftime("%d/%m/%Y")
    last_reg = frames_compact[-1][9]
    return {
        "date": date_str,
        "title": f"{dt_fmt} — {last_reg}",
        "source_info": f"{obs_src}  |  {nwp_src}",
        "s": series_compact,
        "f": frames_compact,
    }


def render_simulator_html(day_payload: dict) -> str:
    """Restituisce l'HTML/Canvas/JS self-contained del simulatore 15m × 15m."""
    payload_json = json.dumps(day_payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<style>
  :root {{
    --bg: #0e1117;
    --card: #161b22;
    --secondary: #21262d;
    --border: #30363d;
    --fg: #f0f6fc;
    --muted: #8b949e;
    --primary: #f97316;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{
      --bg: #ffffff;
      --card: #f8fafc;
      --secondary: #e2e8f0;
      --border: #cbd5e1;
      --fg: #0f172a;
      --muted: #64748b;
      --primary: #ea580c;
    }}
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: transparent;
    color: var(--fg);
    padding: 4px 2px;
  }}
  .wrap {{ max-width: 1200px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px;
  }}
  .header-row {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; margin-bottom: 10px;
  }}
  .title {{ font-size: 14px; font-weight: 700; }}
  .legend {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
    font-size: 11px; color: var(--muted);
  }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch {{ display: inline-block; width: 14px; height: 3px; border-radius: 2px; }}
  .controls {{
    display: flex; flex-direction: column; gap: 8px;
    background: var(--secondary);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 10px;
    margin-bottom: 10px;
  }}
  .controls-top {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
  }}
  .btn-group {{ display: flex; align-items: center; gap: 6px; }}
  button {{
    font-family: inherit; font-size: 12px; font-weight: 600;
    padding: 5px 11px; border-radius: 6px; cursor: pointer;
    border: 1px solid var(--border); background: var(--card); color: var(--fg);
  }}
  button:hover {{ filter: brightness(1.12); }}
  button.primary {{
    background: var(--primary); color: #ffffff; border-color: var(--primary);
  }}
  .clock {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; font-weight: 700;
    padding: 4px 8px; border-radius: 6px;
    background: var(--card); border: 1px solid var(--border);
  }}
  .slider-row {{ display: flex; align-items: center; gap: 10px; }}
  .slider-lbl {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px; color: var(--muted);
  }}
  input[type="range"] {{ flex: 1; accent-color: var(--primary); cursor: pointer; }}
  .canvas-box {{ position: relative; width: 100%; height: 370px; }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  .table-wrap {{ overflow-x: auto; }}
  .table-hdr {{
    font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 8px;
  }}
  table {{
    width: 100%; border-collapse: collapse; font-size: 11.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  th, td {{
    padding: 6px 8px; text-align: left; border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  th {{ color: var(--muted); font-weight: 600; }}
  tr.active-row {{ background: rgba(249, 115, 22, 0.14); font-weight: 700; }}
  .c-blue {{ color: #3b82f6; }}
  .c-orange {{ color: #f97316; font-weight: 700; }}
  .c-green {{ color: #22c55e; font-weight: 700; }}
  .c-yellow {{ color: #eab308; font-weight: 700; }}
  .c-red {{ color: #ef4444; font-weight: 700; }}
  .c-muted {{ color: var(--muted); }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="header-row">
        <div id="chartTitle" class="title">-</div>
        <div class="legend">
          <span class="legend-item"><span class="swatch" style="background:var(--fg)"></span>Vento Reale (15m)</span>
          <span class="legend-item"><span class="swatch" style="background:#3b82f6"></span>AROME 10m</span>
          <span class="legend-item"><span class="swatch" style="background:#10b981"></span>Profilo 3D AI (08–20)</span>
          <span class="legend-item"><span class="swatch" style="background:#f97316"></span>Nowcast v5 (+5h)</span>
          <span class="legend-item"><span class="swatch" style="background:#a855f7"></span>Giro/Soglia</span>
        </div>
      </div>

      <div class="controls">
        <div class="controls-top">
          <div class="btn-group">
            <button id="btnPlay" class="primary">▶ Play</button>
            <button id="btnPrev">◀ -15m</button>
            <button id="btnNext">+15m ▶</button>
          </div>
          <span id="clockBadge" class="clock">09:00 solare</span>
        </div>
        <div class="slider-row">
          <span id="lblStart" class="slider-lbl">09:00</span>
          <input id="timeSlider" type="range" min="0" max="36" value="0" />
          <span id="lblEnd" class="slider-lbl">18:00</span>
        </div>
      </div>

      <div class="canvas-box">
        <canvas id="replayCanvas"></canvas>
      </div>
    </div>

    <div class="card">
      <div class="table-hdr">Log causale 15m × 15m (ultimi 6 scatti fino a t₀)</div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Ora (t₀)</th>
              <th>Vento Reale</th>
              <th>AROME</th>
              <th>ar.aff</th>
              <th>Giro/Soglia</th>
              <th>Now v5 +1h</th>
              <th>Now v5 +2h</th>
              <th>Now v5 +3h</th>
            </tr>
          </thead>
          <tbody id="logBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const DAY = {payload_json};
    let curIdx = 0;
    let timer = null;

    const slider = document.getElementById("timeSlider");
    const btnPlay = document.getElementById("btnPlay");
    const btnPrev = document.getElementById("btnPrev");
    const btnNext = document.getElementById("btnNext");
    const canvas = document.getElementById("replayCanvas");
    const ctx = canvas.getContext("2d");

    slider.max = Math.max(0, DAY.f.length - 1);
    if (DAY.f.length > 0) {{
      document.getElementById("lblStart").textContent = DAY.f[0][0];
      document.getElementById("lblEnd").textContent = DAY.f[DAY.f.length - 1][0];
    }}

    function tToMin(t) {{
      const [h, m] = t.split(":").map(Number);
      return h * 60 + m;
    }}

    function drawArrow(x, y, deg, color, size = 7) {{
      if (deg === null || deg === undefined || isNaN(deg)) return;
      const rad = ((deg + 180) * Math.PI) / 180;
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(rad);
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(0, size);
      ctx.lineTo(0, -size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, -size - 2);
      ctx.lineTo(-3.2, -size + 4);
      ctx.lineTo(3.2, -size + 4);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }}

    function drawChart() {{
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(300, Math.floor(rect.width * dpr));
      canvas.height = Math.max(200, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const W = rect.width;
      const H = rect.height;
      const padL = 42, padR = 16, padT = 46, padB = 28;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      const cs = getComputedStyle(document.documentElement);
      const fg = cs.getPropertyValue("--fg").trim() || "#f0f6fc";
      const muted = cs.getPropertyValue("--muted").trim() || "#8b949e";
      const border = cs.getPropertyValue("--border").trim() || "#30363d";
      const cardBg = cs.getPropertyValue("--card").trim() || "#161b22";

      ctx.clearRect(0, 0, W, H);

      const minT = 8 * 60, maxT = 20 * 60;
      const maxY = 34;
      const xOf = (t) => padL + ((tToMin(t) - minT) / (maxT - minT)) * plotW;
      const yOf = (v) => padT + plotH - (Math.max(0, Math.min(maxY, v)) / maxY) * plotH;

      // Grid horizontal
      ctx.strokeStyle = border;
      ctx.lineWidth = 0.8;
      ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = muted;
      for (let yv = 0; yv <= 30; yv += 5) {{
        const y = yOf(yv);
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
        ctx.fillText(yv + "kn", 4, y + 3.5);
      }}

      // Soglia 16 kn
      ctx.save();
      ctx.strokeStyle = "rgba(34,197,94,0.45)";
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(padL, yOf(16)); ctx.lineTo(W - padR, yOf(16)); ctx.stroke();
      ctx.restore();

      // Grid vertical hourly
      for (let h = 8; h <= 20; h++) {{
        const lbl = String(h).padStart(2, "0") + ":00";
        const x = xOf(lbl);
        ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
        ctx.fillText(String(h).padStart(2, "0"), x - 7, H - 8);
      }}

      const series = DAY.s;
      const fr = DAY.f[curIdx];
      const t0Min = tToMin(fr[0]);

      function plotLine(pts, color, lw, dash = []) {{
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.setLineDash(dash);
        ctx.beginPath();
        let started = false;
        for (const [t, v] of pts) {{
          if (v === null || v === undefined) {{ started = false; continue; }}
          const x = xOf(t), y = yOf(v);
          if (!started) {{ ctx.moveTo(x, y); started = true; }} else ctx.lineTo(x, y);
        }}
        ctx.stroke();
        ctx.restore();
      }}

      // 1. AROME 10m
      plotLine(series.map(r => [r[0], r[5]]), "#3b82f6", 1.9, [5, 4]);

      // 1b. Profilo Giornaliero 3D AI (08:00 -> 20:00, disponibile fin dall'inizio giornata)
      plotLine(series.map(r => [r[0], r[9]]), "#10b981", 2.1);

      // 2. Vento Reale futuro post-t0 (sempre visibile)
      plotLine(series.filter(r => tToMin(r[0]) >= t0Min).map(r => [r[0], r[1]]), "rgba(156,163,175,0.65)", 2.0, [3, 3]);

      // 3. Nowcaster v3 Forecast Fan (P10-P90 + P50)
      const nc = fr[21] || [];
      if (nc.length > 1) {{
        ctx.save();
        ctx.fillStyle = "rgba(249,115,22,0.22)";
        ctx.beginPath();
        nc.forEach((pt, i) => {{
          const x = xOf(pt[0]), y = yOf(pt[3]);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        for (let i = nc.length - 1; i >= 0; i--) {{
          ctx.lineTo(xOf(nc[i][0]), yOf(nc[i][2]));
        }}
        ctx.closePath();
        ctx.fill();
        ctx.restore();
        plotLine(nc.map(pt => [pt[0], pt[1]]), "#f97316", 2.6);
      }}

      // 4. Vento Reale acquisito fino a t0
      const acq = series.filter(r => tToMin(r[0]) <= t0Min);
      plotLine(acq.map(r => [r[0], r[1]]), fg, 2.6);

      // 5. Riga verticale t0
      const xt0 = xOf(fr[0]);
      const semEng = fr[8];
      const engCol = semEng === "VERDE" ? "#22c55e" : (semEng === "GIALLO" ? "#eab308" : "#ef4444");
      const p3d = Math.round((fr[11] ?? 0) * 100);

      ctx.save();
      ctx.strokeStyle = "#f97316";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(xt0, padT); ctx.lineTo(xt0, H - padB); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#f97316";
      ctx.font = "bold 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText("t₀ " + fr[0], Math.min(xt0 + 4, W - 64), padT + 14);
      ctx.restore();

      // 5a. Detector AR25 (ar.aff) sulla linea di AROME a t0
      const arRow = series.find(r => r[0] === fr[0]);
      if (arRow && arRow[5] !== null) {{
        const yAr = yOf(arRow[5]);
        const cus = fr[16] ?? 0;
        const aff = fr[17];
        const detCol = (cus >= 1.5 || (aff !== null && aff < 35))
          ? "#ef4444"
          : ((cus >= 0.75 || (aff !== null && aff < 55)) ? "#eab308" : "#22c55e");
        const detLbl = `ar.aff ${{aff ?? "-"}}%`;
        ctx.save();
        ctx.fillStyle = detCol;
        ctx.beginPath(); ctx.arc(xt0, yAr, 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#3b82f6";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.font = "bold 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        const pillW = ctx.measureText(detLbl).width + 20;
        const pillH = 18;
        const px = Math.min(Math.max(xt0 + 6, padL + 4), W - padR - pillW - 4);
        const py = Math.min(Math.max(yAr - pillH - 4, padT + 22), H - padB - pillH - 4);
        ctx.fillStyle = cardBg;
        ctx.globalAlpha = 0.92;
        ctx.beginPath();
        ctx.roundRect(px, py, pillW, pillH, 5);
        ctx.fill();
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = detCol;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = detCol;
        ctx.beginPath(); ctx.arc(px + 8, py + pillH / 2, 3.5, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = fg;
        ctx.fillText(detLbl, px + 15, py + 12.5);
        ctx.restore();
      }}

      // 5b. Giro/Soglia previsto + percentuale
      const oraCambio = fr[12];
      const cambioMin = (oraCambio && oraCambio !== "-" && oraCambio.includes(":")) ? tToMin(oraCambio) : null;
      if (cambioMin !== null && cambioMin >= minT && cambioMin <= maxT) {{
        const xc = xOf(oraCambio);
        ctx.save();
        ctx.strokeStyle = "#a855f7";
        ctx.lineWidth = 2.0;
        ctx.setLineDash([6, 3]);
        ctx.beginPath(); ctx.moveTo(xc, padT); ctx.lineTo(xc, H - padB); ctx.stroke();
        let yc = yOf(16);
        if (nc.length > 0) {{
          let bestPt = nc[0], bestD = 1e9;
          for (const pt of nc) {{
            const d = Math.abs(tToMin(pt[0]) - cambioMin);
            if (d < bestD) {{ bestD = d; bestPt = pt; }}
          }}
          if (bestD <= 45) yc = yOf(bestPt[1]);
        }}
        ctx.setLineDash([]);
        ctx.fillStyle = "#a855f7";
        ctx.beginPath();
        ctx.moveTo(xc, yc - 7); ctx.lineTo(xc + 7, yc); ctx.lineTo(xc, yc + 7); ctx.lineTo(xc - 7, yc);
        ctx.closePath();
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.font = "bold 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        const lblC = "⚡ Giro/Soglia " + oraCambio;
        const pTxt = `${{p3d}}%`;
        const lblCW = ctx.measureText(lblC).width;
        const pW = ctx.measureText(pTxt).width;
        const totCW = lblCW + 18 + pW;
        const lblX = Math.min(Math.max(xc + 6, padL + 4), W - padR - totCW - 6);
        ctx.fillStyle = "#a855f7";
        ctx.fillText(lblC, lblX, H - padB - 8);

        const dotCX = lblX + lblCW + 9;
        ctx.fillStyle = engCol;
        ctx.beginPath(); ctx.arc(dotCX, H - padB - 12, 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.fillText(pTxt, dotCX + 7, H - padB - 8);
        ctx.restore();
      }} else {{
        ctx.save();
        ctx.font = "bold 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = engCol;
        ctx.beginPath(); ctx.arc(padL + 12, H - padB - 12, 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.fillText(`${{p3d}}% (no giro/soglia)`, padL + 20, H - padB - 8);
        ctx.restore();
      }}

      // 6. Frecce direzione vento (Reale e Prev.)
      ctx.fillStyle = muted;
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText("Reale", 4, 18);
      ctx.fillText("Prev.", 4, 36);
      series.forEach(r => {{
        if (r[0].endsWith(":00")) {{
          const x = xOf(r[0]);
          const rMin = tToMin(r[0]);
          drawArrow(x, 14, r[3], rMin <= t0Min ? fg : "rgba(156,163,175,0.5)", 6.5);
          let predWd = (r[10] !== null && r[10] !== undefined) ? r[10] : r[6];
          let predCol = "#10b981";
          if (cambioMin !== null && semEng === "VERDE" && rMin >= cambioMin) {{
            if (predWd === null || predWd < 250 || predWd > 340) {{
              predWd = 305;
              predCol = "#f97316";
            }} else {{
              predCol = "#a855f7";
            }}
          }}
          drawArrow(x, 32, predWd, predCol, 6.2);
        }}
      }});
    }}

    function renderAll() {{
      const fr = DAY.f[curIdx];
      document.getElementById("chartTitle").textContent = DAY.title;
      document.getElementById("clockBadge").textContent = fr[0] + " solare";

      const tbody = document.getElementById("logBody");
      const arMap = Object.fromEntries(DAY.s.map(r => [r[0], r[5]]));
      const startI = Math.max(0, curIdx - 5);
      let rowsHtml = "";
      for (let i = curIdx; i >= startI; i--) {{
        const f = DAY.f[i];
        const cls = i === curIdx ? "active-row" : "";
        const arV = arMap[f[0]] ?? "-";
        const cV = f[16] ?? 0;
        const affV = f[17];
        const detCls = (cV >= 1.5 || (affV !== null && affV < 35))
          ? "c-red"
          : ((cV >= 0.75 || (affV !== null && affV < 55)) ? "c-yellow" : "c-green");
        const eDot = f[8] === "VERDE" ? "🟢" : (f[8] === "GIALLO" ? "🟡" : "🔴");
        rowsHtml += `<tr class="${{cls}}">
          <td>${{f[0]}}</td>
          <td>${{f[1] ?? "-"}} kn ${{f[4]}}</td>
          <td class="c-blue">${{arV}} kn</td>
          <td class="${{detCls}}">${{f[17] ?? "-"}}%</td>
          <td>${{eDot}} ${{f[12]}} (${{Math.round((f[11] ?? 0)*100)}}%)</td>
          <td class="c-orange">${{f[18] ?? "-"}} kn</td>
          <td class="c-orange">${{f[19] ?? "-"}} kn</td>
          <td class="c-muted">${{f[20] ?? "-"}} kn</td>
        </tr>`;
      }}
      tbody.innerHTML = rowsHtml;
      drawChart();
    }}

    function stopPlay() {{
      if (timer) {{ clearInterval(timer); timer = null; }}
      btnPlay.textContent = "▶ Play";
    }}

    btnPlay.onclick = () => {{
      if (timer) {{ stopPlay(); return; }}
      if (curIdx >= DAY.f.length - 1) curIdx = 0;
      btnPlay.textContent = "⏸ Pausa";
      timer = setInterval(() => {{
        if (curIdx < DAY.f.length - 1) {{
          curIdx++;
          slider.value = curIdx;
          renderAll();
        }} else {{
          stopPlay();
        }}
      }}, 550);
    }};

    btnPrev.onclick = () => {{ stopPlay(); if (curIdx > 0) {{ curIdx--; slider.value = curIdx; renderAll(); }} }};
    btnNext.onclick = () => {{ stopPlay(); if (curIdx < DAY.f.length - 1) {{ curIdx++; slider.value = curIdx; renderAll(); }} }};
    slider.oninput = (e) => {{ stopPlay(); curIdx = Number(e.target.value); renderAll(); }};
    window.addEventListener("resize", drawChart);

    renderAll();
  </script>
</body>
</html>
"""

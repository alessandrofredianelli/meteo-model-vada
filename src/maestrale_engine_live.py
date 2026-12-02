import os
import json
import urllib.request
import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "maestrale_engine_artifacts.joblib")

NW_SECTOR = (250.0, 340.0)
LAND_SECTOR_HI = 350.0
LAND_SECTOR_LO = 130.0

VARS_AROME_ALL = [
    "temperature_2m", "pressure_msl",
    "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
    "wind_speed_100m", "wind_direction_100m",
]
VARS_UPPER_925_850 = [
    "wind_speed_925hPa", "wind_direction_925hPa", "temperature_925hPa",
    "temperature_850hPa",
]


def load_maestrale_engine_artifacts(path: str = ARTIFACT_PATH) -> dict:
    return joblib.load(path)


def _fetch_openmeteo_json(url: str, timeout: int = 25) -> list[dict]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
        return [data] if isinstance(data, dict) else data


def fetch_engine_nwp_today(
    date_str: str,
    artifacts: dict,
    end_date_str: str | None = None,
    base_url: str | None = None,
) -> pd.DataFrame:
    """
    Scarica in tempo reale (ora solare Etc/GMT-1) i 16 punti chiave del Motore del Maestrale
    da Open-Meteo Forecast / Historical Forecast API (AROME 2.5km + ICON-2I 2.2km) per `date_str..end_date_str`.
    """
    e_dt = end_date_str or date_str
    if base_url is None:
        today_sol = (pd.Timestamp.utcnow().tz_localize(None) + pd.Timedelta(hours=1)).normalize()
        req_dt = pd.to_datetime(date_str).normalize()
        if req_dt < (today_sol - pd.Timedelta(days=2)):
            base_url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
        else:
            base_url = "https://api.open-meteo.com/v1/forecast"

    node_coords = artifacts["node_coords"]
    node_ids = artifacts["selected_node_ids"]
    lats = [node_coords[nid][0] for nid in node_ids]
    lons = [node_coords[nid][1] for nid in node_ids]

    # 1. AROME superficie + 100m su tutti i 16 punti
    url_ar_s = (
        f"{base_url}"
        f"?latitude={','.join(map(str, lats))}&longitude={','.join(map(str, lons))}"
        f"&start_date={date_str}&end_date={e_dt}"
        f"&hourly={','.join(VARS_AROME_ALL)}&models=meteofrance_arome_france"
        "&timezone=Etc%2FGMT-1&wind_speed_unit=kn"
    )
    d_ar_s = _fetch_openmeteo_json(url_ar_s)

    # 2. AROME 925/850 hPa su Centro R0 + Anello R4 (8 punti) = 9 punti
    r4_ids = ["R0_0km_C"] + [f"R4_20km_{d}" for d in ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]]
    u_lats = [node_coords[nid][0] for nid in r4_ids]
    u_lons = [node_coords[nid][1] for nid in r4_ids]
    url_ar_u = (
        f"{base_url}"
        f"?latitude={','.join(map(str, u_lats))}&longitude={','.join(map(str, u_lons))}"
        f"&start_date={date_str}&end_date={e_dt}"
        f"&hourly={','.join(VARS_UPPER_925_850)}&models=meteofrance_arome_france"
        "&timezone=Etc%2FGMT-1&wind_speed_unit=kn"
    )
    d_ar_u = _fetch_openmeteo_json(url_ar_u)

    # 3. ICON-2I superficie + 925/850 hPa sul Centro R0 (1 punto)
    lat0, lon0 = node_coords["R0_0km_C"]
    url_ic = (
        f"{base_url}"
        f"?latitude={lat0}&longitude={lon0}"
        f"&start_date={date_str}&end_date={e_dt}"
        f"&hourly={','.join(VARS_AROME_ALL[:5] + VARS_UPPER_925_850)}&models=italia_meteo_arpae_icon_2i"
        "&timezone=Etc%2FGMT-1&wind_speed_unit=kn"
    )
    d_ic = _fetch_openmeteo_json(url_ic)[0]["hourly"]

    times = d_ar_s[0]["hourly"]["time"]
    col_dict = {}
    suf_ar = "_meteofrance_arome_france"
    suf_ic = "_italia_meteo_arpae_icon_2i"

    def _get(hr, var, suf):
        k = f"{var}{suf}" if f"{var}{suf}" in hr else var
        return pd.to_numeric(pd.Series(hr.get(k, [np.nan] * len(times))), errors="coerce").values.astype(float)

    for loc_obj, nid in zip(d_ar_s, node_ids):
        hr = loc_obj["hourly"]
        col_dict[f"t2m__{nid}"] = _get(hr, "temperature_2m", suf_ar)
        col_dict[f"pmsl__{nid}"] = _get(hr, "pressure_msl", suf_ar)
        col_dict[f"ws10__{nid}"] = _get(hr, "wind_speed_10m", suf_ar)
        col_dict[f"wd10__{nid}"] = _get(hr, "wind_direction_10m", suf_ar)
        col_dict[f"gust10__{nid}"] = _get(hr, "wind_gusts_10m", suf_ar)
        col_dict[f"ws100__{nid}"] = _get(hr, "wind_speed_100m", suf_ar)
        col_dict[f"wd100__{nid}"] = _get(hr, "wind_direction_100m", suf_ar)

    for loc_obj, nid in zip(d_ar_u, r4_ids):
        hr = loc_obj["hourly"]
        col_dict[f"ws_925hPa__{nid}"] = _get(hr, "wind_speed_925hPa", suf_ar)
        col_dict[f"wd_925hPa__{nid}"] = _get(hr, "wind_direction_925hPa", suf_ar)
        col_dict[f"t_925hPa__{nid}"] = _get(hr, "temperature_925hPa", suf_ar)
        col_dict[f"t_850hPa__{nid}"] = _get(hr, "temperature_850hPa", suf_ar)

    col_dict["ICON_ws10__R0_0km_C"] = _get(d_ic, "wind_speed_10m", suf_ic)
    col_dict["ICON_wd10__R0_0km_C"] = _get(d_ic, "wind_direction_10m", suf_ic)
    col_dict["ICON_gust10__R0_0km_C"] = _get(d_ic, "wind_gusts_10m", suf_ic)
    col_dict["ICON_ws_925hPa__R0_0km_C"] = _get(d_ic, "wind_speed_925hPa", suf_ic)
    col_dict["ICON_wd_925hPa__R0_0km_C"] = _get(d_ic, "wind_direction_925hPa", suf_ic)
    col_dict["ICON_t_925hPa__R0_0km_C"] = _get(d_ic, "temperature_925hPa", suf_ic)
    col_dict["ICON_t_850hPa__R0_0km_C"] = _get(d_ic, "temperature_850hPa", suf_ic)

    out = pd.concat([pd.DataFrame({"time_solare": times}), pd.DataFrame(col_dict)], axis=1)
    out["dt"] = pd.to_datetime(out["time_solare"])
    out["hour"] = out["dt"].dt.hour
    return out


def compute_3d_engine_hourly_features(df_nwp: pd.DataFrame) -> pd.DataFrame:
    """
    Calcola le 10 colonne fisiche orarie del Motore 3D (`ens_ws925`, `ens_wnw925`, `ens_cross30_925`,
    `ens_lapse_925_850`, `dP_R4..R6`, `dT_R4_E_W`, `ws100_R2_NW`) pronte per Nowcaster v3.
    """
    g = df_nwp.copy()
    r4_dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    u9 = np.nanmean(np.column_stack([-g[f"ws_925hPa__R4_20km_{d}"] * np.sin(np.deg2rad(g[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
    v9 = np.nanmean(np.column_stack([-g[f"ws_925hPa__R4_20km_{d}"] * np.cos(np.deg2rad(g[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
    ws9_ar = np.nanmean(np.column_stack([g[f"ws_925hPa__R4_20km_{d}"] for d in r4_dirs]), axis=1)
    ws9_ic = g["ICON_ws_925hPa__R0_0km_C"].values
    u9_ic = -ws9_ic * np.sin(np.deg2rad(g["ICON_wd_925hPa__R0_0km_C"].values))
    v9_ic = -ws9_ic * np.cos(np.deg2rad(g["ICON_wd_925hPa__R0_0km_C"].values))
    wd9_ens = (np.rad2deg(np.arctan2(-(0.5 * u9 + 0.5 * u9_ic), -(0.5 * v9 + 0.5 * v9_ic))) + 360.0) % 360.0

    g["ens_ws925"] = np.where(np.isfinite(ws9_ic), 0.5 * ws9_ar + 0.5 * ws9_ic, ws9_ar)
    g["ens_wnw925"] = g["ens_ws925"] * np.cos(np.deg2rad(wd9_ens - 300.0))
    g["ens_cross30_925"] = g["ens_ws925"] * np.sin(np.deg2rad(wd9_ens - 300.0))
    lps_ar = g["t_925hPa__R0_0km_C"] - g["t_850hPa__R0_0km_C"]
    lps_ic = g["ICON_t_925hPa__R0_0km_C"] - g["ICON_t_850hPa__R0_0km_C"]
    g["ens_lapse_925_850"] = np.where(np.isfinite(lps_ic), 0.5 * lps_ar + 0.5 * lps_ic, lps_ar)
    g["dP_R4_NNW_SSE"] = g["pmsl__R4_20km_NNW"] - g["pmsl__R4_20km_SSE"]
    g["dP_R5_NNW_SSE"] = g["pmsl__R5_40km_NNW"] - g["pmsl__R5_40km_SSE"]
    g["dP_R6_NW_SE"] = g["pmsl__R6_70km_NW"] - g["pmsl__R6_70km_SE"]
    g["dP_Pull_Follonica_R6"] = g["pmsl__R0_0km_C"] - g["pmsl__R6_70km_SE"]
    g["dT_R4_E_W"] = g["t2m__R4_20km_E"] - g["t2m__R4_20km_W"]
    g["ws100_R2_NW"] = g["ws100__R2_5km_NW"]
    # Feature 100m offshore & rimescolamento verticale (Nowcaster v4 Dual-Branch, già nei 16 punti live)
    g["wnw100_R2_NW"] = g["ws100__R2_5km_NW"] * np.cos(np.deg2rad(g["wd100__R2_5km_NW"] - 300.0))
    g["cross100_R2_NW"] = g["ws100__R2_5km_NW"] * np.sin(np.deg2rad(g["wd100__R2_5km_NW"] - 300.0))
    g["ws100_R0_C"] = g["ws100__R0_0km_C"]
    g["wnw100_R0_C"] = g["ws100__R0_0km_C"] * np.cos(np.deg2rad(g["wd100__R0_0km_C"] - 300.0))
    g["ws100_R4_NW"] = g["ws100__R4_20km_NW"]
    g["wnw100_R4_NW"] = g["ws100__R4_20km_NW"] * np.cos(np.deg2rad(g["wd100__R4_20km_NW"] - 300.0))
    g["ws100_R4_W"] = g["ws100__R4_20km_W"]
    g["ws100_offshore_max"] = np.nanmax(
        np.column_stack([g["ws100__R2_5km_NW"], g["ws100__R4_20km_NW"], g["ws100__R4_20km_W"]]), axis=1
    )
    g["mix_100m"] = g["ws100_offshore_max"] * np.clip(g["ens_lapse_925_850"], 0.0, 10.0) / 6.0
    return g


def _fmt_hhmm(h_val: float | None) -> str:
    if h_val is None or pd.isna(h_val):
        return "-"
    hh = int(np.floor(h_val))
    mm = int(round((h_val - hh) * 60))
    if mm == 60:
        hh += 1
        mm = 0
    return f"{hh:02d}:{mm:02d}"


def run_maestrale_engine_inference(
    df_nwp_day: pd.DataFrame,
    df_obs_am: pd.DataFrame | None = None,
    artifacts: dict | None = None,
) -> dict:
    """
    Esegue l'inferenza giornaliera del Motore del Maestrale v1 su una giornata (`df_nwp_day`, 24 ore `Etc/GMT-1`)
    combinandola con le osservazioni mattutine reali di Vada (`df_obs_am`, se disponibili).
    Restituisce regime, probabilità sfondamento, probabilità raffica >=16 kn per 1h, ora stimata e diagnostica 3D.
    """
    art = artifacts or load_maestrale_engine_artifacts()
    g = df_nwp_day.sort_values("hour").copy()

    r4_dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    u9 = np.nanmean(np.column_stack([-g[f"ws_925hPa__R4_20km_{d}"] * np.sin(np.deg2rad(g[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
    v9 = np.nanmean(np.column_stack([-g[f"ws_925hPa__R4_20km_{d}"] * np.cos(np.deg2rad(g[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
    ws9_ar = np.nanmean(np.column_stack([g[f"ws_925hPa__R4_20km_{d}"] for d in r4_dirs]), axis=1)
    ws9_ic = g["ICON_ws_925hPa__R0_0km_C"].values
    u9_ic = -ws9_ic * np.sin(np.deg2rad(g["ICON_wd_925hPa__R0_0km_C"].values))
    v9_ic = -ws9_ic * np.cos(np.deg2rad(g["ICON_wd_925hPa__R0_0km_C"].values))
    wd9_ens = (np.rad2deg(np.arctan2(-(0.5 * u9 + 0.5 * u9_ic), -(0.5 * v9 + 0.5 * v9_ic))) + 360.0) % 360.0

    g["ens_ws925"] = np.where(np.isfinite(ws9_ic), 0.5 * ws9_ar + 0.5 * ws9_ic, ws9_ar)
    g["ens_wnw925"] = g["ens_ws925"] * np.cos(np.deg2rad(wd9_ens - 300.0))
    g["ens_cross30_925"] = g["ens_ws925"] * np.sin(np.deg2rad(wd9_ens - 300.0))
    lps_ar = g["t_925hPa__R0_0km_C"] - g["t_850hPa__R0_0km_C"]
    lps_ic = g["ICON_t_925hPa__R0_0km_C"] - g["ICON_t_850hPa__R0_0km_C"]
    g["ens_lapse_925_850"] = np.where(np.isfinite(lps_ic), 0.5 * lps_ar + 0.5 * lps_ic, lps_ar)

    g["dP_R4_NNW_SSE"] = g["pmsl__R4_20km_NNW"] - g["pmsl__R4_20km_SSE"]
    g["dP_R5_NNW_SSE"] = g["pmsl__R5_40km_NNW"] - g["pmsl__R5_40km_SSE"]
    g["dP_R6_NW_SE"] = g["pmsl__R6_70km_NW"] - g["pmsl__R6_70km_SE"]
    g["dP_Pull_Follonica_R6"] = g["pmsl__R0_0km_C"] - g["pmsl__R6_70km_SE"]
    g["dT_R4_E_W"] = g["t2m__R4_20km_E"] - g["t2m__R4_20km_W"]
    g["ws100_R2_NW"] = g["ws100__R2_5km_NW"]
    g["wd100_R2_NW"] = g["wd100__R2_5km_NW"]
    g["nw100_R2_NW"] = g["ws100_R2_NW"] * np.cos(np.deg2rad(g["wd100_R2_NW"] - 300.0))
    g["ar25_nw_comp10"] = g["ws10__R0_0km_C"] * np.cos(np.deg2rad(g["wd10__R0_0km_C"] - 300.0))

    g_am = g[g["hour"].between(8, 11)]
    g_pm = g[g["hour"].between(12, 17)]
    g_day = g[g["hour"].between(11, 19)]

    def _first_hr(df_s, mask, default=np.nan):
        return float(df_s.loc[mask, "hour"].iloc[0]) if mask.any() else default

    # Determinazione regime mattutino (da osservazioni reali Vada se disponibili, altrimenti da AROME 08-11)
    thr = art["thresholds"]
    if df_obs_am is not None and len(df_obs_am) >= 4:
        am_land_frac = float(((df_obs_am["wd_deg"] >= LAND_SECTOR_HI) | (df_obs_am["wd_deg"] <= LAND_SECTOR_LO)).mean())
        am_ws_mean = float(df_obs_am["ws_kn"].mean())
        am_ws_11h = float(df_obs_am.tail(4)["ws_kn"].mean())
        am_gust_11h = float(df_obs_am.tail(4)["gust_kn"].mean()) if "gust_kn" in df_obs_am.columns else am_ws_11h * 1.25
        am_gust_spread = float((df_obs_am["gust_kn"] - df_obs_am["ws_kn"]).mean()) if "gust_kn" in df_obs_am.columns else 2.5
        am_rad_mean = float(df_obs_am["rad_wm2"].mean()) if "rad_wm2" in df_obs_am.columns else np.nan
        am_late_nw_frac = float(df_obs_am["wd_deg"].between(*NW_SECTOR).mean())
        am_late_gust_mean = float(df_obs_am["gust_kn"].mean()) if "gust_kn" in df_obs_am.columns else am_ws_mean * 1.25
        regime_source = "Osservazioni Live Vada (08-11h)"
    else:
        am_land_frac = float(((g_am["wd10__R0_0km_C"] >= LAND_SECTOR_HI) | (g_am["wd10__R0_0km_C"] <= LAND_SECTOR_LO)).mean())
        am_ws_mean = float(g_am["ws10__R0_0km_C"].mean())
        am_ws_11h = float(g_am["ws10__R0_0km_C"].iloc[-1])
        am_gust_11h = float(g_am["gust10__R0_0km_C"].iloc[-1])
        am_gust_spread = float((g_am["gust10__R0_0km_C"] - g_am["ws10__R0_0km_C"]).mean())
        am_rad_mean = np.nan
        am_late_nw_frac = float(g_am["wd10__R0_0km_C"].between(*NW_SECTOR).mean())
        am_late_gust_mean = float(g_am["gust10__R0_0km_C"].mean())
        regime_source = "Previsione AROME Mattina (pre-11h)"

    is_regA = (am_land_frac >= thr["am_grecale_min_frac"]) and (am_ws_mean >= thr["am_grecale_min_ws"])
    is_crescendo = (not is_regA) and (am_late_nw_frac >= thr["crescendo_am_nw_frac"]) and (am_late_gust_mean < thr["crescendo_am_gust_max"])

    feat = {
        "ar25_gust10_max": float(g_day["gust10__R0_0km_C"].max()),
        "ar25_ws10_pm": float(g_pm["ws10__R0_0km_C"].mean()),
        "ar25_nw_comp10_pm": float(g_pm["ar25_nw_comp10"].mean()),
        "icon_gust10_max": float(g_day["ICON_gust10__R0_0km_C"].max()),
        "icon_ws10_pm": float(g_pm["ICON_ws10__R0_0km_C"].mean()),
        "ens_ws925_am": float(g_am["ens_ws925"].mean()),
        "ens_wnw925_am": float(g_am["ens_wnw925"].mean()),
        "ens_cross30_am": float(g_am["ens_cross30_925"].mean()),
        "ens_ws925_pm": float(g_pm["ens_ws925"].mean()),
        "ens_wnw925_pm": float(g_pm["ens_wnw925"].mean()),
        "ens_cross30_pm": float(g_pm["ens_cross30_925"].mean()),
        "ens_lapse_pm": float(g_pm["ens_lapse_925_850"].mean()),
        "ens_lapse_max": float(g_day["ens_lapse_925_850"].max()),
        "dP_R4_NNW_SSE_pm": float(g_pm["dP_R4_NNW_SSE"].mean()),
        "dP_R5_NNW_SSE_pm": float(g_pm["dP_R5_NNW_SSE"].mean()),
        "dP_R6_NW_SE_pm": float(g_pm["dP_R6_NW_SE"].mean()),
        "dP_Pull_Follonica_R6_pm": float(g_pm["dP_Pull_Follonica_R6"].mean()),
        "dT_R4_E_W_pm": float(g_pm["dT_R4_E_W"].mean()),
        "ws100_R2_NW_pm": float(g_pm["ws100_R2_NW"].mean()),
        "ws100_R2_NW_max": float(g_day["ws100_R2_NW"].max()),
        "ar_ora_sf": _first_hr(g_day, g_day["wd10__R0_0km_C"].between(*NW_SECTOR) & (g_day["ws10__R0_0km_C"] >= 7.0)),
        "ic_ora_sf": _first_hr(g_day, g_day["ICON_wd10__R0_0km_C"].between(*NW_SECTOR) & (g_day["ICON_ws10__R0_0km_C"] >= 7.0)),
        "ar_ora_g16": _first_hr(g_day, g_day["wd10__R0_0km_C"].between(*NW_SECTOR) & (g_day["gust10__R0_0km_C"] >= 16.0)),
        "ic_ora_g16": _first_hr(g_day, g_day["ICON_wd10__R0_0km_C"].between(*NW_SECTOR) & (g_day["ICON_gust10__R0_0km_C"] >= 16.0)),
        "ora_nw100_8": _first_hr(g_day, g_day["nw100_R2_NW"] >= 8.0, 18.0),
        "ora_nw100_12": _first_hr(g_day, g_day["nw100_R2_NW"] >= 12.0, 18.0),
        "ora_ws100_14": _first_hr(g_day, g_day["wd100_R2_NW"].between(*NW_SECTOR) & (g_day["ws100_R2_NW"] >= 14.0), 18.0),
        "ora_lapse_55": _first_hr(g, g["ens_lapse_925_850"] >= 5.5, 18.0),
        "ora_dp_r4_pos": _first_hr(g, g["dP_R4_NNW_SSE"] >= 0.10, 18.0),
        "ora_dp_r6_05": _first_hr(g, g["dP_R6_NW_SE"] >= 0.50, 18.0),
        "ora_dt_r4_25": _first_hr(g, g["dT_R4_E_W"] >= 2.5, 18.0),
        "ora_ar_ws10_peak": float(g_day.loc[g_day["ws10__R0_0km_C"].idxmax(), "hour"]),
        "am_ws_mean": am_ws_mean,
        "am_ws_11h": am_ws_11h,
        "am_gust_11h": am_gust_11h,
        "am_gust_spread": am_gust_spread,
        "am_rad_mean": am_rad_mean,
    }

    mdls = art["models"]
    x_clf = np.array([[feat[c] for c in art["clf_features"]]], dtype=float)

    if is_regA:
        regime = "Regime A — Inversione da Grecale"
        p_sfond = float(mdls["clf_A_sfond"].predict_proba(x_clf)[0, 1])
        p_g16 = float(mdls["clf_A_gust16"].predict_proba(x_clf)[0, 1])
        x_t = np.array([[feat[c] for c in art["time_features_A"]]], dtype=float)
        ora_pred = float(np.clip(0.5 * mdls["tim_A_sfond"]["ridge"].predict(x_t)[0] + 0.5 * mdls["tim_A_sfond"]["rf"].predict(x_t)[0], 11.5, 18.0))
        if p_sfond >= 0.50 and p_g16 >= 0.45:
            verdict, semaforo = "SFONDA FORTE (Raffica >=16kn 1h)", "VERDE"
        elif p_sfond >= 0.50:
            verdict, semaforo = "SFONDA DEBOLE (<16kn)", "GIALLO"
        else:
            verdict, semaforo = "NON SFONDA (Vince Grecale)", "ROSSO"
    elif is_crescendo:
        regime = "Regime B-Crescendo (Partenza <10kn)"
        p_sfond = None
        p_g16 = 0.70 * float(mdls["clf_C_gust16"].predict_proba(x_clf)[0, 1]) + 0.30 * float(mdls["clf_B_gust16"].predict_proba(x_clf)[0, 1])
        x_t = np.array([[feat[c] for c in art["time_features_B"]]], dtype=float)
        ora_pred = float(np.clip(0.5 * mdls["tim_B_gust16"]["ridge"].predict(x_t)[0] + 0.5 * mdls["tim_B_gust16"]["rf"].predict(x_t)[0], 11.0, 18.0))
        if p_g16 >= 0.50:
            verdict, semaforo = "ESPLODE >=16kn (1h consecutiva)", "VERDE"
        elif p_g16 >= 0.35:
            verdict, semaforo = "BORDERLINE (Possibile 15-17kn)", "GIALLO"
        else:
            verdict, semaforo = "RESTA DEBOLE (<16kn)", "ROSSO"
    else:
        regime = "Regime B — Maestrale / Termica Standard"
        p_sfond = None
        p_g16 = float(mdls["clf_B_gust16"].predict_proba(x_clf)[0, 1])
        x_t = np.array([[feat[c] for c in art["time_features_B"]]], dtype=float)
        ora_pred = float(np.clip(0.5 * mdls["tim_B_gust16"]["ridge"].predict(x_t)[0] + 0.5 * mdls["tim_B_gust16"]["rf"].predict(x_t)[0], 11.0, 18.0))
        if p_g16 >= 0.50:
            verdict, semaforo = "SI >=16kn (1h consecutiva)", "VERDE"
        elif p_g16 >= 0.35:
            verdict, semaforo = "BORDERLINE (14-16kn)", "GIALLO"
        else:
            verdict, semaforo = "NO (<16kn)", "ROSSO"

    return {
        "regime": regime,
        "regime_source": regime_source,
        "semaforo": semaforo,
        "verdict": verdict,
        "prob_sfondamento": round(p_sfond, 3) if p_sfond is not None else None,
        "prob_gust16_1h": round(p_g16, 3),
        "ora_inizio_stimata": _fmt_hhmm(ora_pred) if (semaforo in ("VERDE", "GIALLO")) else "-",
        "diagnostics": {
            "cross30_925_pm": round(feat["ens_cross30_pm"], 1),
            "ws925_pm": round(feat["ens_ws925_pm"], 1),
            "lapse_925_850_pm": round(feat["ens_lapse_pm"], 2),
            "dP_R4_NNW_SSE_pm": round(feat["dP_R4_NNW_SSE_pm"], 2),
            "dP_R6_NW_SE_pm": round(feat["dP_R6_NW_SE_pm"], 2),
            "ws100_R2_NW_max": round(feat["ws100_R2_NW_max"], 1),
        },
    }

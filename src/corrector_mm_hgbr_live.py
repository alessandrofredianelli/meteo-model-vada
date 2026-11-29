import os
import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corrector_mm_hgbr_artifacts.joblib")


def load_corrector_artifacts():
    if not os.path.exists(ARTIFACT_PATH):
        return None
    return joblib.load(ARTIFACT_PATH)


def evaluate_live_corrector(df_om: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """
    Applica il Correttore Multi-Modello (MM_HGBR Q50->Q75 Picco-Adattivo) ai dati orari
    Open-Meteo (Etc/GMT-1), restituendo previsioni corrette in nodi (kn) e km/h:
    - ws_corr_kn (profilo picco-adattivo Q50->Q75)
    - ws_q10_kn, ws_q50_kn, ws_q75_kn, ws_q90_kn
    """
    if artifacts is None or df_om is None or df_om.empty:
        return pd.DataFrame()

    om = df_om.copy()
    om["dt"] = pd.to_datetime(om["time_dt"])
    om = om.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)

    model_map = {
        "AR25": "meteofrance_arome_france",
        "ICON": "italia_meteo_arpae_icon_2i",
    }

    for tag, suf in model_map.items():
        ws_c = f"wind_speed_10m_{suf}"
        if ws_c not in om.columns:
            return pd.DataFrame()
        ws_kn = pd.to_numeric(om[ws_c], errors="coerce") / 1.852
        om[f"ws_{tag}"] = ws_kn
        dr_c = f"wind_direction_10m_{suf}"
        if dr_c in om.columns:
            r = np.deg2rad(pd.to_numeric(om[dr_c], errors="coerce"))
            om[f"u_{tag}"] = -ws_kn * np.sin(r)
            om[f"v_{tag}"] = -ws_kn * np.cos(r)
        else:
            om[f"u_{tag}"] = ws_kn
            om[f"v_{tag}"] = 0.0

        gs_c = f"wind_gusts_10m_{suf}"
        om[f"gust_{tag}"] = (pd.to_numeric(om[gs_c], errors="coerce") / 1.852) if gs_c in om.columns else ws_kn
        om[f"gust_ratio_{tag}"] = om[f"gust_{tag}"] / (om[f"ws_{tag}"] + 1.0)
        om[f"T_{tag}"] = pd.to_numeric(om[f"temperature_2m_{suf}"], errors="coerce") if f"temperature_2m_{suf}" in om.columns else np.nan
        om[f"P_{tag}"] = pd.to_numeric(om[f"pressure_msl_{suf}"], errors="coerce") if f"pressure_msl_{suf}" in om.columns else np.nan
        om[f"rad_{tag}"] = pd.to_numeric(om[f"shortwave_radiation_{suf}"], errors="coerce") if f"shortwave_radiation_{suf}" in om.columns else np.nan
        om[f"cld_{tag}"] = pd.to_numeric(om[f"cloud_cover_{suf}"], errors="coerce") if f"cloud_cover_{suf}" in om.columns else np.nan

    om["date"] = om["dt"].dt.strftime("%Y-%m-%d")
    om["hour"] = om["dt"].dt.hour
    doy = om["dt"].dt.dayofyear
    om["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    om["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

    gh = om.groupby("date")
    for tag in model_map:
        om[f"ws_m1_{tag}"] = gh[f"ws_{tag}"].shift(1).fillna(om[f"ws_{tag}"])
        om[f"ws_p1_{tag}"] = gh[f"ws_{tag}"].shift(-1).fillna(om[f"ws_{tag}"])
        om[f"dws_m1_{tag}"] = om[f"ws_{tag}"] - om[f"ws_m1_{tag}"]
        om[f"dws_p1_{tag}"] = om[f"ws_p1_{tag}"] - om[f"ws_{tag}"]
        om[f"dP_3h_{tag}"] = gh[f"P_{tag}"].diff(3).fillna(0.0)

    valid_mask = om["ws_AR25"].notna() & om["ws_ICON"].notna()
    if not valid_mask.any():
        return pd.DataFrame()

    out = om.loc[valid_mask, ["dt", "date", "hour"]].copy().reset_index(drop=True)
    X = om.loc[valid_mask, artifacts["features"]].values

    q_models = artifacts["q_models"]
    for q, col_name in [(0.10, "ws_q10_kn"), (0.50, "ws_q50_kn"), (0.75, "ws_q75_kn"), (0.90, "ws_q90_kn")]:
        out[col_name] = np.clip(q_models[q].predict(X), 0.0, None)

    d_mean = out.groupby("date")["ws_q50_kn"].transform("mean").values
    d_max = out.groupby("date")["ws_q50_kn"].transform("max").values
    w_pk = np.clip((out["ws_q50_kn"].values - d_mean) / np.maximum(d_max - d_mean, 1.0), 0.0, 1.0)
    alpha = float(artifacts.get("peak_blend_weight", 0.65))
    out["ws_corr_kn"] = np.clip((1.0 - alpha * w_pk) * out["ws_q50_kn"].values + (alpha * w_pk) * out["ws_q75_kn"].values, 0.0, None)

    for c in ["ws_corr_kn", "ws_q10_kn", "ws_q50_kn", "ws_q75_kn", "ws_q90_kn"]:
        out[c.replace("_kn", "_kmh")] = out[c] * 1.852

    return out

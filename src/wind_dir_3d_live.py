import os
import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wind_dir_3d_artifacts.joblib")


def load_wind_dir_3d_artifacts():
    if not os.path.exists(ARTIFACT_PATH):
        return None
    return joblib.load(ARTIFACT_PATH)


def evaluate_live_wind_dir_3d(
    df_om: pd.DataFrame,
    df_engine_3d: pd.DataFrame,
    artifacts_dir: dict,
    eng_res: dict | None = None,
) -> pd.DataFrame:
    """
    Predittore ML orario della direzione del vento (08:00 -> 20:00, ora solare Etc/GMT-1)
    basato su componenti circolari (sin, cos) con AROME 10m + ICON-2I 10m + griglia 3D 16 punti
    + stato regime/ora giro del Motore 3D.
    """
    if artifacts_dir is None or df_om is None or df_om.empty or df_engine_3d is None or df_engine_3d.empty:
        return pd.DataFrame()

    from src.maestrale_engine_live import (
        compute_3d_engine_hourly_features,
        load_maestrale_engine_artifacts,
        run_maestrale_engine_inference,
    )

    om = df_om.copy()
    om["dt"] = pd.to_datetime(om["time_dt"])
    om = om.drop_duplicates("dt").sort_values("dt")

    model_map = {"AR25": "meteofrance_arome_france", "ICON": "italia_meteo_arpae_icon_2i"}
    for tag, suf in model_map.items():
        ws_c = f"wind_speed_10m_{suf}"
        wd_c = f"wind_direction_10m_{suf}"
        if ws_c not in om.columns or wd_c not in om.columns:
            return pd.DataFrame()
        ws = pd.to_numeric(om[ws_c], errors="coerce") / 1.852
        wd = pd.to_numeric(om[wd_c], errors="coerce")
        rr = np.deg2rad(wd)
        om[f"ws_{tag}"] = ws
        om[f"wd_{tag}"] = wd
        om[f"sin_wd_{tag}"] = np.sin(rr)
        om[f"cos_wd_{tag}"] = np.cos(rr)
        om[f"u_{tag}"] = -ws * np.sin(rr)
        om[f"v_{tag}"] = -ws * np.cos(rr)

    ar_suf = model_map["AR25"]
    om["T_AR25"] = pd.to_numeric(om[f"temperature_2m_{ar_suf}"], errors="coerce") if f"temperature_2m_{ar_suf}" in om.columns else np.nan
    om["rad_AR25"] = pd.to_numeric(om[f"shortwave_radiation_{ar_suf}"], errors="coerce") if f"shortwave_radiation_{ar_suf}" in om.columns else np.nan
    om["cld_AR25"] = pd.to_numeric(om[f"cloud_cover_{ar_suf}"], errors="coerce") if f"cloud_cover_{ar_suf}" in om.columns else np.nan

    eng3d = compute_3d_engine_hourly_features(df_engine_3d)
    eng3d = eng3d.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    eng3d["date"] = eng3d["dt"].dt.strftime("%Y-%m-%d")
    eng3d["hour"] = eng3d["dt"].dt.hour

    eng_cols = artifacts_dir["engine_3d_cols"]
    om_keep = [
        "dt", "T_AR25", "rad_AR25", "cld_AR25",
        "ws_AR25", "sin_wd_AR25", "cos_wd_AR25", "u_AR25", "v_AR25",
        "ws_ICON", "sin_wd_ICON", "cos_wd_ICON", "u_ICON", "v_ICON",
    ]
    df = pd.merge(om[om_keep], eng3d[["dt", "date", "hour"] + eng_cols], on="dt", how="inner")
    df = df.sort_values("dt").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    doy = df["dt"].dt.day_of_year
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

    eng_art = None
    day_ctx = {}
    for d_str, g_e in eng3d.groupby("date"):
        res_d = eng_res if (eng_res is not None and d_str == df["date"].iloc[0]) else None
        if res_d is None and len(g_e) >= 20:
            try:
                if eng_art is None:
                    eng_art = load_maestrale_engine_artifacts()
                res_d = run_maestrale_engine_inference(g_e, df_obs_am=None, artifacts=eng_art)
            except Exception:
                res_d = {}
        h_str = res_d.get("ora_inizio_stimata", "-") if res_d else "-"
        t_eng = np.nan
        if isinstance(h_str, str) and ":" in h_str:
            hh, mm = h_str.split(":")
            t_eng = int(hh) + int(mm) / 60.0
        pm = g_e[g_e["hour"].between(12, 19)]
        am = g_e[g_e["hour"].between(8, 12)]
        day_ctx[d_str] = {
            "eng_prob": float(res_d["prob_sfondamento"]) if (res_d and res_d.get("prob_sfondamento") is not None) else np.nan,
            "eng_is_regA": 1.0 if (res_d and "Regime A" in str(res_d.get("regime", ""))) else 0.0,
            "eng_t_turn": t_eng,
            "pm_ws100_off_max": float(pm["ws100_offshore_max"].max()) if not pm.empty else np.nan,
            "am_cross30_925_mean": float(am["ens_cross30_925"].mean()) if not am.empty else np.nan,
        }

    ctx_df = pd.DataFrame.from_dict(day_ctx, orient="index").reset_index().rename(columns={"index": "date"})
    df = pd.merge(df, ctx_df, on="date", how="left")

    gd = df.groupby("date")
    for tag in ("AR25", "ICON"):
        df[f"u_m1_{tag}"] = gd[f"u_{tag}"].shift(1).fillna(df[f"u_{tag}"])
        df[f"v_m1_{tag}"] = gd[f"v_{tag}"].shift(1).fillna(df[f"v_{tag}"])
        df[f"u_p1_{tag}"] = gd[f"u_{tag}"].shift(-1).fillna(df[f"u_{tag}"])
        df[f"v_p1_{tag}"] = gd[f"v_{tag}"].shift(-1).fillna(df[f"v_{tag}"])
    df["dt_eng_turn"] = df["hour"] - df["eng_t_turn"]
    df["is_post_eng_turn"] = np.where(df["eng_t_turn"].notna(), (df["hour"] >= df["eng_t_turn"]).astype(float), 0.0)

    X = df[artifacts_dir["features"]].values.astype(float)
    p_sin = artifacts_dir["models"]["sin"].predict(X)
    p_cos = artifacts_dir["models"]["cos"].predict(X)
    wd_ml = (np.rad2deg(np.arctan2(p_sin, p_cos)) + 360.0) % 360.0
    conf = np.clip(np.hypot(p_sin, p_cos), 0.0, 1.0)

    return pd.DataFrame({
        "dt": df["dt"],
        "wd_ml_deg": wd_ml,
        "dir_conf": conf,
    })

import os
import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_3d_artifacts.joblib")


def load_profile_3d_artifacts():
    if not os.path.exists(ARTIFACT_PATH):
        return None
    return joblib.load(ARTIFACT_PATH)


def evaluate_live_profile_3d(
    df_om: pd.DataFrame,
    corr_df: pd.DataFrame,
    df_engine_3d: pd.DataFrame,
    artifacts_p3d: dict,
    eng_res: dict | None = None,
) -> pd.DataFrame:
    """
    Calcola la curva di previsione per tutta la giornata (08:00 -> 20:00, ora solare Etc/GMT-1,
    ZERO osservazioni reali) combinando il Correttore MM_HGBR con il Profilo Giornaliero 3D Puro
    (16 punti 100m offshore, 925/850 hPa, dipoli dP/dT, regime e ora di giro Motore 3D).
    """
    if (
        artifacts_p3d is None or df_om is None or df_om.empty
        or corr_df is None or corr_df.empty
        or df_engine_3d is None or df_engine_3d.empty
    ):
        return pd.DataFrame()

    from src.maestrale_engine_live import (
        compute_3d_engine_hourly_features,
        load_maestrale_engine_artifacts,
        run_maestrale_engine_inference,
    )

    om = df_om.copy()
    om["dt"] = pd.to_datetime(om["time_dt"])
    om = om.drop_duplicates("dt").sort_values("dt")
    ar_suf = "meteofrance_arome_france"
    if f"wind_speed_10m_{ar_suf}" not in om.columns:
        return pd.DataFrame()

    om["ws_AR25"] = pd.to_numeric(om[f"wind_speed_10m_{ar_suf}"], errors="coerce") / 1.852
    om["T_AR25"] = pd.to_numeric(om[f"temperature_2m_{ar_suf}"], errors="coerce") if f"temperature_2m_{ar_suf}" in om.columns else np.nan
    om["rad_AR25"] = pd.to_numeric(om[f"shortwave_radiation_{ar_suf}"], errors="coerce") if f"shortwave_radiation_{ar_suf}" in om.columns else np.nan
    om["cld_AR25"] = pd.to_numeric(om[f"cloud_cover_{ar_suf}"], errors="coerce") if f"cloud_cover_{ar_suf}" in om.columns else np.nan

    eng3d = compute_3d_engine_hourly_features(df_engine_3d)
    eng3d = eng3d.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    eng3d["date"] = eng3d["dt"].dt.strftime("%Y-%m-%d")
    eng3d["hour"] = eng3d["dt"].dt.hour

    eng_cols = artifacts_p3d["engine_3d_cols"]
    df = pd.merge(
        om[["dt", "ws_AR25", "T_AR25", "rad_AR25", "cld_AR25"]],
        corr_df.drop_duplicates("dt")[["dt", "ws_corr_kn"]],
        on="dt",
        how="inner",
    )
    df = pd.merge(df, eng3d[["dt", "date", "hour"] + eng_cols], on="dt", how="inner")
    df = df.sort_values("dt").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    doy = df["dt"].dt.day_of_year
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

    # Daily Motore 3D context per date present in df
    eng_art = None
    day_ctx = {}
    for d_str, g_e in eng3d.groupby("date"):
        res_d = eng_res if (eng_res is not None and len(eng3d["date"].unique()) == 1) else None
        if res_d is None:
            if eng_res is not None and d_str == df["date"].iloc[0]:
                res_d = eng_res
            elif len(g_e) >= 20:
                try:
                    if eng_art is None:
                        eng_art = load_maestrale_engine_artifacts()
                    res_d = run_maestrale_engine_inference(g_e, df_obs_am=None, artifacts=eng_art)
                except Exception:
                    res_d = {}
            else:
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
            "pm_dp_r4_max": float(pm["dP_R4_NNW_SSE"].max()) if not pm.empty else np.nan,
            "pm_dp_r6_max": float(pm["dP_R6_NW_SE"].max()) if not pm.empty else np.nan,
            "pm_dt_r4_max": float(pm["dT_R4_E_W"].max()) if not pm.empty else np.nan,
            "pm_lapse_mean": float(pm["ens_lapse_925_850"].mean()) if not pm.empty else np.nan,
            "am_ws925_mean": float(am["ens_ws925"].mean()) if not am.empty else np.nan,
            "am_cross30_925_mean": float(am["ens_cross30_925"].mean()) if not am.empty else np.nan,
        }

    ctx_df = pd.DataFrame.from_dict(day_ctx, orient="index").reset_index().rename(columns={"index": "date"})
    df = pd.merge(df, ctx_df, on="date", how="left")

    gd = df.groupby("date")
    df["ws100_m1"] = gd["ws100_offshore_max"].shift(1).fillna(df["ws100_offshore_max"])
    df["ws100_p1"] = gd["ws100_offshore_max"].shift(-1).fillna(df["ws100_offshore_max"])
    df["dws100_m1"] = df["ws100_offshore_max"] - df["ws100_m1"]
    df["dws100_p1"] = df["ws100_p1"] - df["ws100_offshore_max"]
    df["dP_R4_m1"] = df["dP_R4_NNW_SSE"] - gd["dP_R4_NNW_SSE"].shift(1).fillna(df["dP_R4_NNW_SSE"])
    df["dt_eng_turn"] = df["hour"] - df["eng_t_turn"]
    df["is_post_eng_turn"] = np.where(df["eng_t_turn"].notna(), (df["hour"] >= df["eng_t_turn"]).astype(float), 0.0)

    X = df[artifacts_p3d["features"]].values.astype(float)
    mdls = artifacts_p3d["models"]
    p_q50 = np.clip(mdls["q50"].predict(X), 0.0, None)
    p_q75 = np.clip(mdls["q75"].predict(X), 0.0, None)
    p_l2 = np.clip(mdls["l2"].predict(X), 0.0, None)

    df["_p_q50"] = p_q50
    dm = df.groupby("date")["_p_q50"].transform("mean").values
    dx = df.groupby("date")["_p_q50"].transform("max").values
    wp = np.clip((p_q50 - dm) / np.maximum(dx - dm, 1.0), 0.0, 1.0)
    alpha_pk = float(artifacts_p3d.get("peak_blend_weight", 0.55))
    ws_pure3d = (1.0 - alpha_pk * wp) * p_l2 + (alpha_pk * wp) * p_q75

    gp = artifacts_p3d.get("gate_params", {})
    w_min = float(gp.get("w_min", 0.45))
    div_lo = float(gp.get("div_lo", 4.0))
    div_hi = float(gp.get("div_hi", 10.0))
    lapse_min = float(gp.get("lapse_min", 5.0))
    rega_prob_min = float(gp.get("rega_prob_min", 0.70))
    rega_ws100_pm_min = float(gp.get("rega_ws100_pm_min", 15.0))
    rega_dt_min = float(gp.get("rega_dt_min", -0.5))
    rega_w = float(gp.get("rega_w", 1.00))

    div_3d = np.where(
        df["ens_lapse_925_850"].values >= lapse_min,
        np.maximum(0.0, df["ws100_offshore_max"].values - df["ws_AR25"].values),
        0.0,
    )
    w_div = np.clip((div_3d - div_lo) / max(div_hi - div_lo, 1e-6), 0.0, 1.0)
    is_rega_strong = (
        (df["eng_is_regA"].values == 1.0)
        & (df["eng_prob"].values >= rega_prob_min)
        & (df["pm_ws100_off_max"].values >= rega_ws100_pm_min)
        & (df["dt_eng_turn"].values >= rega_dt_min)
    )
    w_rega = np.where(is_rega_strong, rega_w, 0.0)
    ws_pure3d = np.where(is_rega_strong & (p_l2 >= 16.0), 0.10 * p_l2 + 0.90 * p_q75, ws_pure3d)
    w_3d = np.maximum(w_min, np.maximum(w_div, w_rega))
    ws_prof3d = (1.0 - w_3d) * df["ws_corr_kn"].values + w_3d * ws_pure3d

    return pd.DataFrame({
        "dt": df["dt"],
        "ws_prof3d_kn": ws_prof3d,
        "ws_pure3d_kn": ws_pure3d,
        "w_3d": w_3d,
    })

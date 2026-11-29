import os
import joblib
import numpy as np
import pandas as pd

ARTIFACT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "detector_v35_artifacts.joblib")


def get_sector(deg: pd.Series) -> pd.Series:
    s = pd.Series("Calm/Var", index=deg.index)
    s[(deg >= 240) & (deg <= 330)] = "NW_Termica"
    s[(deg > 180) & (deg < 240)] = "SW_Libeccio"
    s[(deg > 330) | (deg <= 70)] = "N_NE_Tramontana"
    s[(deg > 70) & (deg <= 180)] = "E_SE_Scirocco"
    return s


def load_v35_artifacts():
    if not os.path.exists(ARTIFACT_PATH):
        return None
    return joblib.load(ARTIFACT_PATH)


def evaluate_live_v35(df_lamma: pd.DataFrame, df_om: pd.DataFrame, artifacts: dict):
    """
    Calcola in tempo reale (passo 15 min, ora solare Etc/GMT-1) gli indici del Detector v3.5:
    - AR25: de-biasing non-lineare HistGBR + CUSUM h = 1.50
    - ICON: de-biasing Settore x Ora + CUSUM h = 1.50
    """
    if artifacts is None or df_lamma.empty or df_om.empty:
        return {}, pd.DataFrame()

    obs = df_lamma.copy()
    obs["dt"] = pd.to_datetime(obs["time_solare_dt"]).dt.floor("15min")
    obs = obs.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    obs["ws_obs"] = pd.to_numeric(obs["ws_kn"], errors="coerce")
    obs["P_obs"] = pd.to_numeric(obs["press_hpa"], errors="coerce")
    obs["RH_obs"] = pd.to_numeric(obs["rh_pct"], errors="coerce")
    obs["rad_obs"] = pd.to_numeric(obs["rad_wm2"], errors="coerce")

    dir_col_obs = (
        "wd_deg" if ("wd_deg" in obs.columns and obs["wd_deg"].notna().any())
        else ("wind_dir" if ("wind_dir" in obs.columns and obs["wind_dir"].notna().any()) else None)
    )
    has_dir = dir_col_obs is not None
    if has_dir:
        rad_l = np.deg2rad(pd.to_numeric(obs[dir_col_obs], errors="coerce"))
        obs["u_obs"] = -obs["ws_obs"] * np.sin(rad_l)
        obs["v_obs"] = -obs["ws_obs"] * np.cos(rad_l)
        obs["dir_obs"] = pd.to_numeric(obs[dir_col_obs], errors="coerce")
    else:
        obs["u_obs"] = np.nan
        obs["v_obs"] = np.nan
        obs["dir_obs"] = np.nan

    obs["gust_obs"] = pd.to_numeric(obs["gust_kn"], errors="coerce") if "gust_kn" in obs.columns else obs["ws_obs"]

    om = df_om.copy()
    om["dt"] = pd.to_datetime(om["time_dt"])
    om = om.drop_duplicates(subset=["dt"]).sort_values("dt").set_index("dt")

    model_map = {
        "AR25": "meteofrance_arome_france",
        "ICON": "italia_meteo_arpae_icon_2i",
    }

    om_cols = []
    avail_tags = []
    for tag, suf in model_map.items():
        ws_c = f"wind_speed_10m_{suf}"
        if ws_c not in om.columns:
            continue
        avail_tags.append(tag)
        # Open-Meteo restituisce km/h -> convertiamo in nodi (kn)
        ws_kn = pd.to_numeric(om[ws_c], errors="coerce") / 1.852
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
        t_c = f"temperature_2m_{suf}"
        om[f"T_{tag}"] = pd.to_numeric(om[t_c], errors="coerce") if t_c in om.columns else np.nan
        p_c = f"pressure_msl_{suf}"
        om[f"P_{tag}"] = pd.to_numeric(om[p_c], errors="coerce") if p_c in om.columns else np.nan
        rad_c = f"shortwave_radiation_{suf}"
        om[f"rad_{tag}"] = pd.to_numeric(om[rad_c], errors="coerce") if rad_c in om.columns else np.nan
        cld_c = f"cloud_cover_{suf}"
        om[f"cld_{tag}"] = pd.to_numeric(om[cld_c], errors="coerce") if cld_c in om.columns else np.nan
        om_cols += [f"u_{tag}", f"v_{tag}", f"gust_{tag}", f"T_{tag}", f"P_{tag}", f"rad_{tag}", f"cld_{tag}"]

    if not avail_tags:
        return {}, pd.DataFrame()

    om15 = om[om_cols].resample("15min").interpolate(method="time", limit=4).reset_index()
    for tag in avail_tags:
        om15[f"ws_{tag}"] = np.hypot(om15[f"u_{tag}"], om15[f"v_{tag}"])
        om15[f"dir_{tag}"] = (np.rad2deg(np.arctan2(-om15[f"u_{tag}"], -om15[f"v_{tag}"])) + 360) % 360

    df = pd.merge(obs, om15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
    if df.empty:
        return {}, pd.DataFrame()

    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hour"] = df["dt"].dt.hour
    df["hour_float"] = df["dt"].dt.hour + df["dt"].dt.minute / 60.0
    doy = df["dt"].dt.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

    gd = df.groupby("date")
    df["dWS_obs_3h"] = gd["ws_obs"].diff(12)
    df["dP_obs_3h"] = gd["P_obs"].diff(12)
    df["dRH_obs_3h"] = gd["RH_obs"].diff(12)
    is_am = (df["hour"] <= 12).astype(float)
    df["mod_am_thermo"] = is_am * (
        np.maximum(0.0, (-df["dRH_obs_3h"] - 4.5) / 8.0).fillna(0.0) +
        np.maximum(0.0, (df["dP_obs_3h"] - 1.0) / 1.0).fillna(0.0)
    )

    k_cusum = artifacts["cusum_k"]
    summary = {}

    for tag in avail_tags:
        m_art = artifacts["models"][tag]
        if m_art.get("deb_mode") == "hgbr":
            df[f"gust_ratio_{tag}"] = df[f"gust_{tag}"] / (df[f"ws_{tag}"] + 1.0)
            df[f"dws_1h_{tag}"] = gd[f"ws_{tag}"].diff(4).fillna(0.0)
            df[f"dP_3h_{tag}"] = gd[f"P_{tag}"].diff(12).fillna(0.0)
            X_deb = df[m_art["deb_features"]].values
            df[f"u_deb_{tag}"] = m_art["deb_models"]["u"].predict(X_deb)
            df[f"v_deb_{tag}"] = m_art["deb_models"]["v"].predict(X_deb)
            df[f"gust_deb_{tag}"] = m_art["deb_models"]["gust"].predict(X_deb)
        else:
            bias_tbl = m_art["bias_tbl"].rename(columns={"sector": f"sec_{tag}"})
            df[f"sec_{tag}"] = np.where(df[f"ws_{tag}"] < 6.0, "Debole_<6kn", get_sector(df[f"dir_{tag}"]))
            df = pd.merge(df, bias_tbl, on=[f"sec_{tag}", "hour"], how="left")
            df[f"u_deb_{tag}"] = df[f"u_{tag}"] + df["du_bias"].fillna(0.0)
            df[f"v_deb_{tag}"] = df[f"v_{tag}"] + df["dv_bias"].fillna(0.0)
            df[f"gust_deb_{tag}"] = df[f"gust_{tag}"] + df["dg_bias"].fillna(0.0)
            df = df.drop(columns=["du_bias", "dv_bias", "dg_bias"])

        df[f"ws_deb_{tag}"] = np.hypot(df[f"u_deb_{tag}"], df[f"v_deb_{tag}"])
        df[f"dir_deb_{tag}"] = (np.rad2deg(np.arctan2(-df[f"u_deb_{tag}"], -df[f"v_deb_{tag}"])) + 360) % 360

        df[f"err_ws_{tag}"] = np.abs(df["ws_obs"] - df[f"ws_deb_{tag}"])
        if has_dir:
            df[f"err_vec_{tag}"] = np.hypot(df["u_obs"] - df[f"u_deb_{tag}"], df["v_obs"] - df[f"v_deb_{tag}"])
            ang = np.abs(df["dir_obs"] - df[f"dir_deb_{tag}"]) % 360
            df[f"err_dir_{tag}"] = np.minimum(ang, 360 - ang)
        else:
            df[f"err_vec_{tag}"] = df[f"err_ws_{tag}"]
            df[f"err_dir_{tag}"] = 0.0

        df[f"err_gust_{tag}"] = np.abs(df["gust_obs"] - df[f"gust_deb_{tag}"])

        gd2 = df.groupby("date")
        df[f"err_vec_30m_{tag}"] = gd2[f"err_vec_{tag}"].transform(lambda s: s.rolling(2, min_periods=1).mean())
        df[f"err_vec_1h_{tag}"] = gd2[f"err_vec_{tag}"].transform(lambda s: s.rolling(4, min_periods=1).mean())
        df[f"derr_1h_{tag}"] = gd2[f"err_vec_{tag}"].diff(4).fillna(0.0)
        df[f"derr_2h_{tag}"] = gd2[f"err_vec_{tag}"].diff(8).clip(lower=0.0).fillna(0.0)
        df[f"err_acc3h_{tag}"] = np.abs(gd2[f"ws_deb_{tag}"].diff(12) - df["dWS_obs_3h"])

        p_off = m_art["p_off"]
        df[f"err_P_abs_{tag}"] = np.abs((df["P_obs"] - p_off) - df[f"P_{tag}"]).fillna(0.0)
        df[f"err_dP_3h_{tag}"] = np.abs(df["dP_obs_3h"] - gd2[f"P_{tag}"].diff(12)).fillna(0.0)
        df[f"rad_def_{tag}"] = (np.maximum(0.0, df[f"rad_{tag}"] - df["rad_obs"]) / (df[f"rad_{tag}"] + 80.0)).fillna(0.0)

        X = df[m_art["features"]].fillna(0.0).values
        p_fail = m_art["rf"].predict_proba(X)[:, 1]
        df[f"p_fail_{tag}"] = p_fail
        df[f"Aff_{tag}"] = np.clip(100.0 * (1.0 - p_fail), 5.0, 98.0)

        cusum_vals = []
        cur_date = None
        s_acc = 0.0
        for dt_s, pi in zip(df["date"], p_fail):
            if dt_s != cur_date:
                cur_date = dt_s
                s_acc = 0.0
            s_acc = max(0.0, s_acc + (float(pi) - k_cusum))
            cusum_vals.append(s_acc)
        df[f"cusum_{tag}"] = cusum_vals

        last_row = df.iloc[-1]
        h_thr = artifacts["cusum_h"][tag]
        c_now = float(last_row[f"cusum_{tag}"])
        aff_now = float(last_row[f"Aff_{tag}"])
        if c_now >= h_thr:
            stato = "ALLARME DERAGLIAMENTO"
        elif c_now >= 0.5 * h_thr or aff_now < 50.0:
            stato = "ATTENZIONE"
        else:
            stato = "IN BOLLA"

        summary[tag] = {
            "aff_pct": round(aff_now, 1),
            "cusum": round(c_now, 2),
            "h_thr": h_thr,
            "stato": stato,
            "err_ws_kn": round(float(last_row[f"err_ws_{tag}"]), 2),
            "err_dir_deg": round(float(last_row[f"err_dir_{tag}"]), 0) if has_dir else None,
            "err_vec_kn": round(float(last_row[f"err_vec_{tag}"]), 2),
            "derr_1h_kn": round(float(last_row[f"derr_1h_{tag}"]), 2),
            "err_acc3h_kn": round(float(last_row[f"err_acc3h_{tag}"]), 2) if pd.notna(last_row[f"err_acc3h_{tag}"]) else 0.0,
            "err_dP_3h_hpa": round(float(last_row[f"err_dP_3h_{tag}"]), 2),
            "rad_def_pct": round(float(last_row[f"rad_def_{tag}"]) * 100.0, 1),
            "has_dir": has_dir,
        }

    return summary, df

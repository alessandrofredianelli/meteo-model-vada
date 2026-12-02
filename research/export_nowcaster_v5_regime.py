import os
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_ARTIFACT = os.path.join(BASE_DIR, "src", "nowcaster_vada_v5_artifacts.joblib")

from src.maestrale_engine_live import (
    load_maestrale_engine_artifacts,
    run_maestrale_engine_inference,
    compute_3d_engine_hourly_features,
)

# ==============================================================================
# PARAMETRI ESPLICITI NOWCASTER STAGE 2 v5 (HYBRID SHORT-DELTA / LONG-LEVEL 3D)
# - +30m, +60m: Ramo 3D delta_obs (preserva persistenza sui picchi 26 kn come 22/06)
# - +120m..+300m: Ramo 3D Direct-Level + Regime-Clock + blend 0.5*L2 + 0.5*q60
#   (elimina la trappola del buco di rotazione nei cambi regime come 03/07)
# ==============================================================================
HORIZONS_MIN = [30, 60, 120, 180, 240, 300]
LEVEL_HORIZONS = [120, 180, 240, 300]
GATE_PARAMS = {
    "w_min": 0.35,
    "obs_lo": 2.0,
    "obs_hi": 7.0,
    "div_lo": 4.0,
    "div_hi": 10.0,
    "lapse_min": 5.0,
    "rega_prob_min": 0.70,
    "rega_ws100_pm_min": 15.0,
    "rega_dt_min": -0.5,
    "rega_w": 1.00,
}

print("[1/4] Caricamento Vada 15m, Motore 3D giornaliero e NWP (2024–2025)...", flush=True)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
lamma["ws_obs"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
lamma["gust_obs"] = pd.to_numeric(lamma["Velocità_del_Vento_Massima_[m/s]"], errors="coerce") * 1.94384
lamma["dir_obs"] = pd.to_numeric(lamma["Direzione_Prevalente_del_Vento_[deg]"], errors="coerce")
lamma["dir_obs"] = np.where((lamma["dir_obs"] <= 0) | (lamma["dir_obs"] > 360), np.nan, lamma["dir_obs"])
rad_l = np.deg2rad(lamma["dir_obs"])
lamma["u_obs"] = -lamma["ws_obs"] * np.sin(rad_l)
lamma["v_obs"] = -lamma["ws_obs"] * np.cos(rad_l)
lamma["wnw_obs"] = lamma["ws_obs"] * np.cos(np.deg2rad(lamma["dir_obs"] - 300.0))
lamma["cross30_obs"] = lamma["ws_obs"] * np.sin(np.deg2rad(lamma["dir_obs"] - 300.0))
lamma["is_nw_obs"] = np.where(lamma["dir_obs"].notna(), ((lamma["dir_obs"] >= 250.0) & (lamma["dir_obs"] <= 345.0)).astype(float), np.nan)
lamma["is_land_obs"] = np.where(lamma["dir_obs"].notna(), ((lamma["dir_obs"] >= 350.0) | (lamma["dir_obs"] <= 130.0)).astype(float), np.nan)
lamma["RH_obs"] = pd.to_numeric(lamma["Umidità_relativa_media_[%]"], errors="coerce")
lamma["P_obs"] = pd.to_numeric(lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
lamma["rad_obs"] = pd.to_numeric(lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"], errors="coerce") / 900.0
lamma["gust_spread_obs"] = lamma["gust_obs"] - lamma["ws_obs"]
lamma["date"] = lamma["dt"].dt.strftime("%Y-%m-%d")
lamma["hour_f"] = lamma["dt"].dt.hour + lamma["dt"].dt.minute / 60.0

def add_causal_obs_regime(g):
    g = g.sort_values("dt").copy()
    g["ws_max_today_obs"] = g["ws_obs"].cummax()
    g["ws_mean_1h_obs"] = g["ws_obs"].rolling(4, min_periods=1).mean()
    is_am = g["hour_f"].between(8.0, 12.0)
    am_land_cum = (is_am & (g["is_land_obs"] == 1.0)).cumsum()
    am_tot_cum = (is_am & g["is_land_obs"].notna()).cumsum()
    g["am_land_frac_obs"] = np.where(am_tot_cum > 0, am_land_cum / np.maximum(am_tot_cum, 1), np.nan)
    nw_after = (g["hour_f"] >= 10.5) & (g["is_nw_obs"] == 1.0)
    nw_prev = nw_after.shift(1, fill_value=False)
    nw_trig = nw_after & nw_prev
    if nw_trig.any():
        first_idx = nw_trig.idxmax()
        t_turn_real = g.loc[first_idx, "hour_f"]
        seen = g.index >= first_idx
        g["has_turned_nw_obs"] = np.where(seen, 1.0, 0.0)
        g["hrs_since_nw_turn_t0"] = np.where(seen, g["hour_f"] - t_turn_real, np.nan)
    else:
        g["has_turned_nw_obs"] = 0.0
        g["hrs_since_nw_turn_t0"] = np.nan
    return g

lamma = lamma.groupby("date", group_keys=False).apply(add_causal_obs_regime)
obs15 = lamma[[
    "dt", "ws_obs", "gust_obs", "gust_spread_obs", "u_obs", "v_obs",
    "wnw_obs", "cross30_obs", "is_nw_obs", "RH_obs", "P_obs", "rad_obs",
    "ws_max_today_obs", "ws_mean_1h_obs", "am_land_frac_obs",
    "has_turned_nw_obs", "hrs_since_nw_turn_t0",
]].copy()

block_files = sorted(glob.glob(os.path.join(GH_DIR, "vada_om_202*", "om_concentric_*.parquet")))
df_conc = pd.concat([pd.read_parquet(f) for f in block_files], ignore_index=True)
df_conc["dt"] = pd.to_datetime(df_conc["time_solare"])
df_conc = df_conc.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
om_c = pd.read_parquet(os.path.join(GH_DIR, "vada_om_ERA5_CORNERS", "om_era5_corners_comparison_2024_2026.parquet"))
om_c["dt"] = pd.to_datetime(om_c["time_solare"])
om_c = om_c.drop_duplicates("dt")
conc = pd.merge(df_conc, om_c.drop(columns=["time_solare"], errors="ignore"), on="dt", how="inner")
conc = compute_3d_engine_hourly_features(conc)
conc["date"] = conc["dt"].dt.strftime("%Y-%m-%d")
conc["hour"] = conc["dt"].dt.hour
conc = conc[conc["dt"].dt.year < 2026].copy().reset_index(drop=True)

eng_art = load_maestrale_engine_artifacts()
eng_daily = {}
for d_str, g_nwp in conc.groupby("date"):
    if len(g_nwp) < 20:
        continue
    res = run_maestrale_engine_inference(g_nwp, df_obs_am=None, artifacts=eng_art)
    h_str = res.get("ora_inizio_stimata", "-")
    t_eng = np.nan
    if isinstance(h_str, str) and ":" in h_str:
        hh, mm = h_str.split(":")
        t_eng = int(hh) + int(mm) / 60.0
    pm = g_nwp[g_nwp["hour"].between(12, 19)]
    am = g_nwp[g_nwp["hour"].between(8, 12)]
    eng_daily[d_str] = {
        "eng_prob": float(res["prob_sfondamento"]) if res.get("prob_sfondamento") is not None else np.nan,
        "eng_is_regA": 1.0 if "Regime A" in str(res.get("regime", "")) else 0.0,
        "eng_t_turn": t_eng,
        "pm_ws100_off_max": float(pm["ws100_offshore_max"].max()) if not pm.empty else np.nan,
        "pm_dp_r4_max": float(pm["dP_R4_NNW_SSE"].max()) if not pm.empty else np.nan,
        "pm_dt_r4_max": float(pm["dT_R4_E_W"].max()) if not pm.empty else np.nan,
        "am_cross30_925_mean": float(am["ens_cross30_925"].mean()) if not am.empty else np.nan,
    }
eng_daily_df = pd.DataFrame.from_dict(eng_daily, orient="index").reset_index().rename(columns={"index": "date"})

v4_art = joblib.load(os.path.join(BASE_DIR, "src", "nowcaster_vada_v4_artifacts.joblib"))
ENGINE_3D_ALL = v4_art["engine_3d_cols"]
T0_STD = v4_art["t0_features_std"]
FUT_STD = v4_art["fut_base_cols_std"]
FEATS_STD = v4_art["feature_order_std"]
T0_3D_SHORT = v4_art["t0_features_3d"]
FUT_3D = v4_art["fut_base_cols_3d"]
FEATS_3D_SHORT = v4_art["feature_order_3d"]

REGIME_CLOCK_T0 = [
    "ws_max_today_obs", "ws_mean_1h_obs", "am_land_frac_obs",
    "has_turned_nw_obs", "hrs_since_nw_turn_t0",
    "eng_prob", "eng_is_regA", "eng_t_turn",
    "pm_ws100_off_max", "pm_dp_r4_max", "pm_dt_r4_max", "am_cross30_925_mean",
]
T0_3D_LONG = T0_3D_SHORT + REGIME_CLOCK_T0
FEATS_3D_LONG = T0_3D_LONG + [f"{c}_fut" for c in FUT_3D] + [
    "ramp_ws100", "ramp_wnw100", "ramp_ws100_off", "ramp_dP_R4", "ramp_dP_R6", "ramp_dT_R4",
    "dt_eng_turn_t0", "dt_eng_turn_fut", "is_post_eng_turn_fut", "hrs_since_nw_turn_fut",
    "hour_float", "sin_doy", "cos_doy",
]

print("[2/4] Preparazione griglia 15m (2024–2025)...", flush=True)
nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates("dt").sort_values("dt")
suf_ar = "meteofrance_arome_france"
nwp["T_AR25"] = nwp[f"temperature_2m_{suf_ar}"]
nwp["rad_AR25"] = nwp[f"shortwave_radiation_{suf_ar}"]
nwp["cld_AR25"] = nwp[f"cloud_cover_{suf_ar}"]
nwp = pd.merge(nwp[["dt", "T_AR25", "rad_AR25", "cld_AR25"]], conc[["dt"] + ENGINE_3D_ALL], on="dt", how="inner")

interp_cols = ["T_AR25", "rad_AR25", "cld_AR25"] + ENGINE_3D_ALL
nwp15 = nwp.set_index("dt")[interp_cols].resample("15min").interpolate("time", limit=4).reset_index()

df15 = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df15 = df15[df15["dt"].dt.month.between(4, 10)].copy().reset_index(drop=True)
df15["date"] = df15["dt"].dt.strftime("%Y-%m-%d")
df15["hour_float"] = df15["dt"].dt.hour + df15["dt"].dt.minute / 60.0
doy15 = df15["dt"].dt.day_of_year
df15["sin_doy"] = np.sin(2 * np.pi * doy15 / 365.25)
df15["cos_doy"] = np.cos(2 * np.pi * doy15 / 365.25)
df15 = pd.merge(df15, eng_daily_df, on="date", how="left")

df15["dws_15m"] = np.where(df15["dt"].diff(1) == pd.Timedelta(minutes=15), df15["ws_obs"].diff(1), 0.0)
df15["dws_30m"] = np.where(df15["dt"].diff(2) == pd.Timedelta(minutes=30), df15["ws_obs"].diff(2), np.nan)
df15["dws_1h"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["ws_obs"].diff(4), np.nan)
df15["dws_2h"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["ws_obs"].diff(8), np.nan)
df15["dwnw_1h"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["wnw_obs"].diff(4), np.nan)
df15["dwnw_2h"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["wnw_obs"].diff(8), np.nan)
df15["dP_1h_obs"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["P_obs"].diff(4), np.nan)
df15["dP_3h_obs"] = np.where(df15["dt"].diff(12) == pd.Timedelta(minutes=180), df15["P_obs"].diff(12), np.nan)
df15["dRH_2h_obs"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["RH_obs"].diff(8), np.nan)
df15["rad_def_t0"] = (df15["rad_obs"] - df15["rad_AR25"]) / (df15["rad_AR25"] + 50.0)
df15["cross30_925_cummax"] = df15.groupby("date")["ens_cross30_925"].cummax()
df15["ws100_res_t0"] = df15["ws_obs"] - df15["ws100_R2_NW"]

print("[3/4] Addestramento Ramo 3D Direct-Level (+120m..+300m) su 2024–2025 (riuso v4 per Standard e +30m/+60m)...", flush=True)
rng = np.random.RandomState(42)
models_std = v4_art["models_std"]
models_3d_short = {h: v4_art["models_3d"][h] for h in [30, 60]}
models_3d_long = {}

for h_min in LEVEL_HORIZONS:
    fut = df15[["dt", "ws_obs"] + FUT_3D].copy()
    fut = fut.rename(columns={c: f"{c}_fut" for c in ["ws_obs"] + FUT_3D})
    fut["dt_t0"] = fut["dt"] - pd.Timedelta(minutes=h_min)

    m_df = pd.merge(
        df15[["dt", "sin_doy", "cos_doy", "hour_float"] + T0_3D_LONG],
        fut, left_on="dt", right_on="dt_t0", how="inner"
    )
    m_df = m_df[m_df["ws_obs"].notna() & m_df["ws_obs_fut"].notna()].copy().reset_index(drop=True)
    m_df["ramp_ws100"] = m_df["ws100_R2_NW_fut"] - m_df["ws100_R2_NW"]
    m_df["ramp_wnw100"] = m_df["wnw100_R2_NW_fut"] - m_df["wnw100_R2_NW"]
    m_df["ramp_ws100_off"] = m_df["ws100_offshore_max_fut"] - m_df["ws100_offshore_max"]
    m_df["ramp_dP_R4"] = m_df["dP_R4_NNW_SSE_fut"] - m_df["dP_R4_NNW_SSE"]
    m_df["ramp_dP_R6"] = m_df["dP_R6_NW_SE_fut"] - m_df["dP_R6_NW_SE"]
    m_df["ramp_dT_R4"] = m_df["dT_R4_E_W_fut"] - m_df["dT_R4_E_W"]
    m_df["dt_eng_turn_t0"] = m_df["hour_float"] - m_df["eng_t_turn"]
    m_df["dt_eng_turn_fut"] = m_df["hour_float_fut"] - m_df["eng_t_turn"]
    m_df["is_post_eng_turn_fut"] = np.where(m_df["eng_t_turn"].notna(), (m_df["hour_float_fut"] >= m_df["eng_t_turn"]).astype(float), 0.0)
    m_df["hrs_since_nw_turn_fut"] = m_df["hrs_since_nw_turn_t0"] + h_min / 60.0

    drop_dir = rng.rand(len(m_df)) < 0.15
    m_df.loc[drop_dir, ["u_obs", "v_obs", "wnw_obs", "cross30_obs", "is_nw_obs", "dwnw_1h", "dwnw_2h"]] = np.nan

    y_lvl = m_df["ws_obs_fut"].values
    is_tr_regA_post = (m_df["eng_is_regA"].values == 1.0) & (m_df["eng_prob"].values >= 0.50) & (m_df["is_post_eng_turn_fut"].values == 1.0)
    sw_post = np.where(is_tr_regA_post & (y_lvl >= 14.0), 3.0, np.where(y_lvl >= 15.0, 2.0, 1.0))

    X_3d = m_df[FEATS_3D_LONG].values
    m_q10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, max_iter=260, max_depth=5, learning_rate=0.04, min_samples_leaf=40, l2_regularization=2.0, random_state=42)
    m_q10.fit(X_3d, y_lvl, sample_weight=sw_post)

    m_l2 = HistGradientBoostingRegressor(loss="squared_error", max_iter=300, max_depth=5, learning_rate=0.04, min_samples_leaf=35, l2_regularization=2.0, random_state=42)
    m_l2.fit(X_3d, y_lvl, sample_weight=sw_post)

    m_q60 = HistGradientBoostingRegressor(loss="quantile", quantile=0.60, max_iter=300, max_depth=5, learning_rate=0.04, min_samples_leaf=35, l2_regularization=2.0, random_state=42)
    m_q60.fit(X_3d, y_lvl, sample_weight=sw_post)

    m_q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, max_iter=260, max_depth=5, learning_rate=0.04, min_samples_leaf=40, l2_regularization=2.0, random_state=42)
    m_q90.fit(X_3d, y_lvl, sample_weight=sw_post)

    models_3d_long[h_min] = {"q10": m_q10, "l2": m_l2, "q60": m_q60, "q90": m_q90}
    print(f"  [OK] Orizzonte +{h_min}m Direct-Level 3D addestrato su N={len(m_df)} campioni.", flush=True)

artifacts = {
    "version": "nowcast_vada_regime_v5",
    "horizons_min": HORIZONS_MIN,
    "level_horizons": LEVEL_HORIZONS,
    "gate_params": GATE_PARAMS,
    "engine_3d_cols": ENGINE_3D_ALL,
    "t0_features_std": T0_STD,
    "fut_base_cols_std": FUT_STD,
    "feature_order_std": FEATS_STD,
    "t0_features_3d_short": T0_3D_SHORT,
    "fut_base_cols_3d": FUT_3D,
    "feature_order_3d_short": FEATS_3D_SHORT,
    "t0_features_3d_long": T0_3D_LONG,
    "feature_order_3d_long": FEATS_3D_LONG,
    "models_std": models_std,
    "models_3d_short": models_3d_short,
    "models_3d_long": models_3d_long,
}

print("[4/4] Salvataggio artifact compresso...", flush=True)
joblib.dump(artifacts, OUT_ARTIFACT, compress=3)
print(f"[OK] Esportato Nowcaster v5 ({os.path.getsize(OUT_ARTIFACT)/1024:.1f} KB): {OUT_ARTIFACT}", flush=True)

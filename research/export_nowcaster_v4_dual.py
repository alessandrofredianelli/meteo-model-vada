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
OUT_ARTIFACT = os.path.join(BASE_DIR, "src", "nowcaster_vada_v4_artifacts.joblib")

# ==============================================================================
# PARAMETRI ESPLICITI NOWCASTER STAGE 2 v4 (DUAL-BRANCH 3D-DECOUPLED)
# ==============================================================================
HORIZONS_MIN = [30, 60, 120, 180, 240, 300]  # +0.5h .. +5h diretti (ora solare Etc/GMT-1, nessun fade forzato su ws_corr)
QUANTILES = [0.10, 0.50, 0.90]
GATE_PARAMS = {
    "w_min": 0.35,
    "obs_lo": 2.0,
    "obs_hi": 7.0,
    "div_lo": 4.0,
    "div_hi": 10.0,
    "lapse_min": 5.0,
}

print("[1/4] Caricamento Vada 15m, NWP e griglia Motore 3D (2024–2025)...", flush=True)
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
lamma["RH_obs"] = pd.to_numeric(lamma["Umidità_relativa_media_[%]"], errors="coerce")
lamma["P_obs"] = pd.to_numeric(lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
lamma["rad_obs"] = pd.to_numeric(lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"], errors="coerce") / 900.0
lamma["gust_spread_obs"] = lamma["gust_obs"] - lamma["ws_obs"]
obs15 = lamma[[
    "dt", "ws_obs", "gust_obs", "gust_spread_obs", "u_obs", "v_obs",
    "wnw_obs", "cross30_obs", "is_nw_obs", "RH_obs", "P_obs", "rad_obs"
]].copy()

block_files = sorted(glob.glob(os.path.join(GH_DIR, "vada_om_202*", "om_concentric_*.parquet")))
df_conc = pd.concat([pd.read_parquet(f) for f in block_files], ignore_index=True)
df_conc["dt"] = pd.to_datetime(df_conc["time_solare"])
df_conc = df_conc.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
om_c = pd.read_parquet(os.path.join(GH_DIR, "vada_om_ERA5_CORNERS", "om_era5_corners_comparison_2024_2026.parquet"))
om_c["dt"] = pd.to_datetime(om_c["time_solare"])
om_c = om_c.drop_duplicates("dt")
conc = pd.merge(df_conc, om_c.drop(columns=["time_solare"], errors="ignore"), on="dt", how="inner")

from src.maestrale_engine_live import compute_3d_engine_hourly_features
conc = compute_3d_engine_hourly_features(conc)

ENGINE_3D_BASE = [
    "ens_ws925", "ens_wnw925", "ens_cross30_925", "ens_lapse_925_850",
    "dP_R4_NNW_SSE", "dP_R5_NNW_SSE", "dP_R6_NW_SE", "dP_Pull_Follonica_R6",
    "dT_R4_E_W", "ws100_R2_NW",
]
ENGINE_3D_EXTRA = [
    "wnw100_R2_NW", "cross100_R2_NW", "ws100_R0_C", "wnw100_R0_C",
    "ws100_R4_NW", "wnw100_R4_NW", "ws100_R4_W", "ws100_offshore_max", "mix_100m",
]
ENGINE_3D_ALL = ENGINE_3D_BASE + ENGINE_3D_EXTRA

print("[2/4] Calcolo OOF Correttore MM_HGBR (< 2026)...", flush=True)
nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates("dt").sort_values("dt")
MODELS = {"AR25": "meteofrance_arome_france", "ICON": "italia_meteo_arpae_icon_2i"}
for tag, suf in MODELS.items():
    rr = np.deg2rad(nwp[f"wind_direction_10m_{suf}"])
    nwp[f"ws_{tag}"] = nwp[f"wind_speed_10m_{suf}"]
    nwp[f"u_{tag}"] = -nwp[f"ws_{tag}"] * np.sin(rr)
    nwp[f"v_{tag}"] = -nwp[f"ws_{tag}"] * np.cos(rr)
    nwp[f"gust_{tag}"] = nwp[f"wind_gusts_10m_{suf}"]
    nwp[f"T_{tag}"] = nwp[f"temperature_2m_{suf}"]
    nwp[f"P_{tag}"] = nwp[f"pressure_msl_{suf}"]
    nwp[f"rad_{tag}"] = nwp[f"shortwave_radiation_{suf}"]
    nwp[f"cld_{tag}"] = nwp[f"cloud_cover_{suf}"]

nwp["date"] = nwp["dt"].dt.strftime("%Y-%m-%d")
nwp["year"] = nwp["dt"].dt.year
nwp["hour"] = nwp["dt"].dt.hour
doy_n = nwp["dt"].dt.day_of_year
nwp["sin_doy"] = np.sin(2 * np.pi * doy_n / 365.25)
nwp["cos_doy"] = np.cos(2 * np.pi * doy_n / 365.25)
gh = nwp.groupby("date")
for tag in MODELS:
    nwp[f"gust_ratio_{tag}"] = nwp[f"gust_{tag}"] / (nwp[f"ws_{tag}"] + 1.0)
    nwp[f"ws_m1_{tag}"] = gh[f"ws_{tag}"].shift(1).fillna(nwp[f"ws_{tag}"])
    nwp[f"ws_p1_{tag}"] = gh[f"ws_{tag}"].shift(-1).fillna(nwp[f"ws_{tag}"])
    nwp[f"dws_m1_{tag}"] = nwp[f"ws_{tag}"] - nwp[f"ws_m1_{tag}"]
    nwp[f"dws_p1_{tag}"] = nwp[f"ws_p1_{tag}"] - nwp[f"ws_{tag}"]
    nwp[f"dP_3h_{tag}"] = gh[f"P_{tag}"].diff(3).fillna(0.0)

corr_art = joblib.load(os.path.join(BASE_DIR, "src", "corrector_mm_hgbr_artifacts.joblib"))
mm_feats = corr_art["features"]
obs_hr = obs15[obs15["dt"].dt.minute == 0][["dt", "ws_obs"]].copy()
nwp = pd.merge(nwp, obs_hr, on="dt", how="left")
nwp = pd.merge(nwp, conc[["dt"] + ENGINE_3D_ALL], on="dt", how="inner")
nwp = nwp[(nwp["year"] < 2026) & nwp["ws_AR25"].notna() & nwp["ws_ICON"].notna() & nwp["ws_obs"].notna()].copy().reset_index(drop=True)

gkf = GroupKFold(n_splits=5)
X_tr_mm, y_tr_mm, grp_mm = nwp[mm_feats].values, nwp["ws_obs"].values, nwp["date"].values
for q, cname in [(0.50, "mm_q50"), (0.75, "mm_q75")]:
    oof = np.zeros(len(nwp))
    for f_tr, f_va in gkf.split(X_tr_mm, y_tr_mm, grp_mm):
        m_q = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=40, random_state=42)
        m_q.fit(X_tr_mm[f_tr], y_tr_mm[f_tr])
        oof[f_va] = np.clip(m_q.predict(X_tr_mm[f_va]), 0.0, None)
    nwp[cname] = oof

dm = nwp.groupby("date")["mm_q50"].transform("mean").values
dx = nwp.groupby("date")["mm_q50"].transform("max").values
wp = np.clip((nwp["mm_q50"].values - dm) / np.maximum(dx - dm, 1.0), 0.0, 1.0)
alpha_pk = float(corr_art.get("peak_blend_weight", 0.65))
nwp["ws_corr"] = (1.0 - alpha_pk * wp) * nwp["mm_q50"].values + (alpha_pk * wp) * nwp["mm_q75"].values

interp_cols = ["ws_corr", "ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25"] + ENGINE_3D_ALL
nwp15 = nwp.set_index("dt")[interp_cols].resample("15min").interpolate("time", limit=4).reset_index()

df15 = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df15["date"] = df15["dt"].dt.strftime("%Y-%m-%d")
df15["hour_float"] = df15["dt"].dt.hour + df15["dt"].dt.minute / 60.0
doy15 = df15["dt"].dt.day_of_year
df15["sin_doy"] = np.sin(2 * np.pi * doy15 / 365.25)
df15["cos_doy"] = np.cos(2 * np.pi * doy15 / 365.25)

df15["dws_15m"] = np.where(df15["dt"].diff(1) == pd.Timedelta(minutes=15), df15["ws_obs"].diff(1), 0.0)
df15["dws_30m"] = np.where(df15["dt"].diff(2) == pd.Timedelta(minutes=30), df15["ws_obs"].diff(2), np.nan)
df15["dws_1h"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["ws_obs"].diff(4), np.nan)
df15["dws_2h"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["ws_obs"].diff(8), np.nan)
df15["dwnw_1h"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["wnw_obs"].diff(4), np.nan)
df15["dwnw_2h"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["wnw_obs"].diff(8), np.nan)
df15["dP_1h_obs"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["P_obs"].diff(4), np.nan)
df15["dP_3h_obs"] = np.where(df15["dt"].diff(12) == pd.Timedelta(minutes=180), df15["P_obs"].diff(12), np.nan)
df15["dRH_2h_obs"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["RH_obs"].diff(8), np.nan)
df15["res_corr_t0"] = df15["ws_obs"] - df15["ws_corr"]
df15["res_corr_1h_mean"] = df15.groupby("date")["res_corr_t0"].transform(lambda s: s.rolling(4, min_periods=1).mean())
df15["res_ar25_t0"] = df15["ws_obs"] - df15["ws_AR25"]
df15["rad_def_t0"] = (df15["rad_obs"] - df15["rad_AR25"]) / (df15["rad_AR25"] + 50.0)
df15["cross30_925_cummax"] = df15.groupby("date")["ens_cross30_925"].cummax()
df15["ws100_res_t0"] = df15["ws_obs"] - df15["ws100_R2_NW"]

T0_STD = [
    "ws_obs", "gust_obs", "gust_spread_obs", "u_obs", "v_obs",
    "dws_15m", "dws_30m", "dws_1h", "dws_2h",
    "res_corr_t0", "res_corr_1h_mean", "res_ar25_t0", "ws_corr",
    "P_obs", "dP_1h_obs", "dP_3h_obs", "RH_obs", "dRH_2h_obs", "rad_obs", "rad_def_t0",
] + ENGINE_3D_BASE
FUT_STD = ["ws_corr", "ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25", "hour_float"] + ENGINE_3D_BASE

T0_3D = [
    "ws_obs", "gust_obs", "gust_spread_obs", "u_obs", "v_obs",
    "wnw_obs", "cross30_obs", "is_nw_obs", "dwnw_1h", "dwnw_2h",
    "dws_15m", "dws_30m", "dws_1h", "dws_2h",
    "P_obs", "dP_1h_obs", "dP_3h_obs", "RH_obs", "dRH_2h_obs", "rad_obs", "rad_def_t0",
    "cross30_925_cummax", "ws100_res_t0",
] + ENGINE_3D_ALL
FUT_3D = ["T_AR25", "rad_AR25", "cld_AR25", "hour_float"] + ENGINE_3D_ALL

ALL_T0 = list(dict.fromkeys(T0_STD + T0_3D))
ALL_FUT = list(dict.fromkeys(FUT_STD + FUT_3D))
FEATS_STD = T0_STD + [f"{c}_fut" for c in FUT_STD] + ["ramp_corr", "ramp_ws100", "ramp_dP_R4", "hour_float", "sin_doy", "cos_doy"]
FEATS_3D = T0_3D + [f"{c}_fut" for c in FUT_3D] + ["ramp_ws100", "ramp_wnw100", "ramp_ws100_off", "ramp_dP_R4", "ramp_dP_R6", "ramp_dT_R4", "hour_float", "sin_doy", "cos_doy"]

print("[3/4] Addestramento Nowcaster v4 Dual-Branch (6 orizzonti x 3 quantili x 2 rami) su 2024–2025...", flush=True)
v3_path = os.path.join(BASE_DIR, "src", "nowcaster_vada_v3_artifacts.joblib")
v3_art = joblib.load(v3_path) if os.path.exists(v3_path) else None
can_reuse_v3 = v3_art is not None and v3_art.get("feature_order") == FEATS_STD
if can_reuse_v3:
    print("  [INFO] Riutilizzo Ramo Standard da v3 per orizzonti [30..240] (feature_order identico).", flush=True)

rng = np.random.RandomState(42)
models_std = {}
models_3d = {}

for h_min in HORIZONS_MIN:
    fut = df15[["dt", "ws_obs"] + ALL_FUT].copy()
    fut = fut.rename(columns={c: f"{c}_fut" for c in ["ws_obs"] + ALL_FUT})
    fut["dt_t0"] = fut["dt"] - pd.Timedelta(minutes=h_min)

    m_df = pd.merge(
        df15[["dt", "sin_doy", "cos_doy", "hour_float"] + ALL_T0],
        fut, left_on="dt", right_on="dt_t0", how="inner"
    )
    m_df = m_df[m_df["ws_obs"].notna() & m_df["ws_obs_fut"].notna() & m_df["ws_corr"].notna() & m_df["ws_corr_fut"].notna()].copy().reset_index(drop=True)
    m_df["ramp_corr"] = m_df["ws_corr_fut"] - m_df["ws_corr"]
    m_df["ramp_ws100"] = m_df["ws100_R2_NW_fut"] - m_df["ws100_R2_NW"]
    m_df["ramp_wnw100"] = m_df["wnw100_R2_NW_fut"] - m_df["wnw100_R2_NW"]
    m_df["ramp_ws100_off"] = m_df["ws100_offshore_max_fut"] - m_df["ws100_offshore_max"]
    m_df["ramp_dP_R4"] = m_df["dP_R4_NNW_SSE_fut"] - m_df["dP_R4_NNW_SSE"]
    m_df["ramp_dP_R6"] = m_df["dP_R6_NW_SE_fut"] - m_df["dP_R6_NW_SE"]
    m_df["ramp_dT_R4"] = m_df["dT_R4_E_W_fut"] - m_df["dT_R4_E_W"]

    # Dropout augmentation 15% su direzione vento (robustezza live)
    drop_dir = rng.rand(len(m_df)) < 0.15
    m_df.loc[drop_dir, ["u_obs", "v_obs", "wnw_obs", "cross30_obs", "is_nw_obs", "dwnw_1h", "dwnw_2h"]] = np.nan

    y_delta = m_df["ws_obs_fut"].values - m_df["ws_obs"].values
    sw = np.where(m_df["ws_obs_fut"].values >= 15.0, 1.5, 1.0)

    q_std, q_3d = {}, {}
    X_std = m_df[FEATS_STD].values
    X_3d = m_df[FEATS_3D].values
    reuse_h = can_reuse_v3 and h_min in v3_art.get("models", {})
    if reuse_h:
        q_std = v3_art["models"][h_min]
    for q in QUANTILES:
        if not reuse_h:
            m_s = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=260, max_depth=5,
                learning_rate=0.04, min_samples_leaf=45, l2_regularization=2.0, random_state=42
            )
            m_s.fit(X_std, y_delta, sample_weight=sw)
            q_std[q] = m_s

        m_d = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=260, max_depth=5,
            learning_rate=0.04, min_samples_leaf=45, l2_regularization=2.0, random_state=42
        )
        m_d.fit(X_3d, y_delta, sample_weight=sw)
        q_3d[q] = m_d

    models_std[h_min] = q_std
    models_3d[h_min] = q_3d
    print(f"  [OK] Orizzonte +{h_min}m pronto (std={'v3-reused' if reuse_h else 'trained'}, 3d=trained) su N={len(m_df)}.", flush=True)

artifacts = {
    "version": "nowcast_vada_dual_v4",
    "target_mode": "delta_obs",
    "horizons_min": HORIZONS_MIN,
    "gate_params": GATE_PARAMS,
    "engine_3d_cols": ENGINE_3D_ALL,
    "t0_features_std": T0_STD,
    "fut_base_cols_std": FUT_STD,
    "feature_order_std": FEATS_STD,
    "t0_features_3d": T0_3D,
    "fut_base_cols_3d": FUT_3D,
    "feature_order_3d": FEATS_3D,
    "models_std": models_std,
    "models_3d": models_3d,
}

print("[4/4] Salvataggio artifact compresso...", flush=True)
joblib.dump(artifacts, OUT_ARTIFACT, compress=3)
print(f"[OK] Esportato Nowcaster v4 Dual-Branch ({os.path.getsize(OUT_ARTIFACT)/1024:.1f} KB): {OUT_ARTIFACT}", flush=True)

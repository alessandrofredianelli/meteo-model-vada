import os
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_ARTIFACT = os.path.join(BASE_DIR, "src", "profile_3d_artifacts.joblib")

from src.maestrale_engine_live import (
    load_maestrale_engine_artifacts,
    run_maestrale_engine_inference,
    compute_3d_engine_hourly_features,
)

# ==============================================================================
# PARAMETRI ESPLICITI PROFILO GIORNALIERO 3D AI (08:00 -> 20:00, ZERO OBS REALI)
# ==============================================================================
PEAK_BLEND_WEIGHT = 0.55
GATE_PARAMS = {
    "w_min": 0.45,
    "div_lo": 4.0,
    "div_hi": 10.0,
    "lapse_min": 5.0,
    "rega_prob_min": 0.70,
    "rega_ws100_pm_min": 15.0,
    "rega_dt_min": -0.5,
    "rega_w": 1.00,
}

ENGINE_3D_ALL = [
    "ens_ws925", "ens_wnw925", "ens_cross30_925", "ens_lapse_925_850",
    "dP_R4_NNW_SSE", "dP_R5_NNW_SSE", "dP_R6_NW_SE", "dP_Pull_Follonica_R6",
    "dT_R4_E_W", "ws100_R2_NW",
    "wnw100_R2_NW", "cross100_R2_NW", "ws100_R0_C", "wnw100_R0_C",
    "ws100_R4_NW", "wnw100_R4_NW", "ws100_R4_W", "ws100_offshore_max", "mix_100m",
]

FEATS_3D_DAY = (
    ENGINE_3D_ALL
    + ["T_AR25", "rad_AR25", "cld_AR25", "hour", "sin_doy", "cos_doy"]
    + ["ws100_m1", "ws100_p1", "dws100_m1", "dws100_p1", "dP_R4_m1"]
    + [
        "eng_prob", "eng_is_regA", "eng_t_turn", "dt_eng_turn", "is_post_eng_turn",
        "pm_ws100_off_max", "pm_dp_r4_max", "pm_dp_r6_max", "pm_dt_r4_max", "pm_lapse_mean",
        "am_ws925_mean", "am_cross30_925_mean",
    ]
)

print("[1/3] Caricamento dati orari 2024–2025 e Motore 3D giornaliero...", flush=True)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
lamma["ws_obs"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
obs_hr = lamma[lamma["dt"].dt.minute == 0][["dt", "ws_obs"]].copy()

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
        "pm_dp_r6_max": float(pm["dP_R6_NW_SE"].max()) if not pm.empty else np.nan,
        "pm_dt_r4_max": float(pm["dT_R4_E_W"].max()) if not pm.empty else np.nan,
        "pm_lapse_mean": float(pm["ens_lapse_925_850"].mean()) if not pm.empty else np.nan,
        "am_ws925_mean": float(am["ens_ws925"].mean()) if not am.empty else np.nan,
        "am_cross30_925_mean": float(am["ens_cross30_925"].mean()) if not am.empty else np.nan,
    }
eng_daily_df = pd.DataFrame.from_dict(eng_daily, orient="index").reset_index().rename(columns={"index": "date"})

nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates("dt").sort_values("dt")
suf_ar = "meteofrance_arome_france"
nwp["T_AR25"] = nwp[f"temperature_2m_{suf_ar}"]
nwp["rad_AR25"] = nwp[f"shortwave_radiation_{suf_ar}"]
nwp["cld_AR25"] = nwp[f"cloud_cover_{suf_ar}"]
nwp["date"] = nwp["dt"].dt.strftime("%Y-%m-%d")
nwp["year"] = nwp["dt"].dt.year
nwp["hour"] = nwp["dt"].dt.hour
doy_n = nwp["dt"].dt.day_of_year
nwp["sin_doy"] = np.sin(2 * np.pi * doy_n / 365.25)
nwp["cos_doy"] = np.cos(2 * np.pi * doy_n / 365.25)

df = pd.merge(nwp[["dt", "date", "year", "hour", "sin_doy", "cos_doy", "T_AR25", "rad_AR25", "cld_AR25"]], obs_hr, on="dt", how="inner")
df = pd.merge(df, conc[["dt"] + ENGINE_3D_ALL], on="dt", how="inner")
df = pd.merge(df, eng_daily_df, on="date", how="left")
df = df[(df["year"] < 2026) & df["ws_obs"].notna()].copy().reset_index(drop=True)

gd = df.groupby("date")
df["ws100_m1"] = gd["ws100_offshore_max"].shift(1).fillna(df["ws100_offshore_max"])
df["ws100_p1"] = gd["ws100_offshore_max"].shift(-1).fillna(df["ws100_offshore_max"])
df["dws100_m1"] = df["ws100_offshore_max"] - df["ws100_m1"]
df["dws100_p1"] = df["ws100_p1"] - df["ws100_offshore_max"]
df["dP_R4_m1"] = df["dP_R4_NNW_SSE"] - gd["dP_R4_NNW_SSE"].shift(1).fillna(df["dP_R4_NNW_SSE"])
df["dt_eng_turn"] = df["hour"] - df["eng_t_turn"]
df["is_post_eng_turn"] = np.where(df["eng_t_turn"].notna(), (df["hour"] >= df["eng_t_turn"]).astype(float), 0.0)

print(f"[2/3] Addestramento Profilo Giornaliero 3D AI su N={len(df)} ore (2024–2025)...", flush=True)
X_tr = df[FEATS_3D_DAY].values
y_tr = df["ws_obs"].values
is_tr_regA_post = (df["eng_is_regA"].values == 1.0) & (df["eng_prob"].values >= 0.50) & (df["is_post_eng_turn"].values == 1.0)
sw_tr = np.where(is_tr_regA_post & (y_tr >= 14.0), 3.0, np.where(y_tr >= 15.0, 2.0, 1.0))

m_q50 = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, max_iter=300, max_depth=5, learning_rate=0.04, min_samples_leaf=30, l2_regularization=2.0, random_state=42)
m_q50.fit(X_tr, y_tr, sample_weight=sw_tr)

m_q75 = HistGradientBoostingRegressor(loss="quantile", quantile=0.75, max_iter=300, max_depth=5, learning_rate=0.04, min_samples_leaf=30, l2_regularization=2.0, random_state=42)
m_q75.fit(X_tr, y_tr, sample_weight=sw_tr)

m_l2 = HistGradientBoostingRegressor(loss="squared_error", max_iter=300, max_depth=5, learning_rate=0.04, min_samples_leaf=30, l2_regularization=2.0, random_state=42)
m_l2.fit(X_tr, y_tr, sample_weight=sw_tr)

artifacts = {
    "version": "profile_3d_fullday_v1",
    "features": FEATS_3D_DAY,
    "engine_3d_cols": ENGINE_3D_ALL,
    "peak_blend_weight": PEAK_BLEND_WEIGHT,
    "gate_params": GATE_PARAMS,
    "models": {"q50": m_q50, "q75": m_q75, "l2": m_l2},
}

print("[3/3] Salvataggio artifact compresso...", flush=True)
joblib.dump(artifacts, OUT_ARTIFACT, compress=3)
print(f"[OK] Esportato Profilo 3D AI ({os.path.getsize(OUT_ARTIFACT)/1024:.1f} KB): {OUT_ARTIFACT}", flush=True)

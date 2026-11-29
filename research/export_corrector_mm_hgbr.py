import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_ARTIFACT = os.path.join(BASE_DIR, "src", "corrector_mm_hgbr_artifacts.joblib")

print("[1/3] Caricamento dati storici (< 2026) per export Correttore MM_HGBR...", flush=True)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma[lamma["dt"].dt.minute == 0].drop_duplicates("dt").sort_values("dt")
lamma["ws_obs"] = lamma["Velocità_del_Vento_Media_[m/s]"] * 1.94384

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

df = pd.merge(lamma[["dt", "ws_obs"]], nwp, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
df["year"] = df["dt"].dt.year
df["hour"] = df["dt"].dt.hour
doy = df["dt"].dt.dayofyear
df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

gh = df.groupby("date")
for tag in MODELS:
    df[f"gust_ratio_{tag}"] = df[f"gust_{tag}"] / (df[f"ws_{tag}"] + 1.0)
    df[f"ws_m1_{tag}"] = gh[f"ws_{tag}"].shift(1).fillna(df[f"ws_{tag}"])
    df[f"ws_p1_{tag}"] = gh[f"ws_{tag}"].shift(-1).fillna(df[f"ws_{tag}"])
    df[f"dws_m1_{tag}"] = df[f"ws_{tag}"] - df[f"ws_m1_{tag}"]
    df[f"dws_p1_{tag}"] = df[f"ws_p1_{tag}"] - df[f"ws_{tag}"]
    df[f"dP_3h_{tag}"] = gh[f"P_{tag}"].diff(3).fillna(0.0)

def mf(tag):
    return [
        f"ws_{tag}", f"u_{tag}", f"v_{tag}", f"gust_{tag}", f"gust_ratio_{tag}",
        f"T_{tag}", f"P_{tag}", f"rad_{tag}", f"cld_{tag}",
        f"ws_m1_{tag}", f"ws_p1_{tag}", f"dws_m1_{tag}", f"dws_p1_{tag}", f"dP_3h_{tag}",
    ]

features = mf("AR25") + mf("ICON") + ["hour", "sin_doy", "cos_doy"]
tr = df[(df["year"] < 2026) & df["ws_obs"].notna() & df["ws_AR25"].notna() & df["ws_ICON"].notna()].copy()
print(f"[2/3] Addestramento quantili (P10, P50, P75, P90) su N={len(tr)} ore...", flush=True)

q_models = {}
for q in [0.10, 0.50, 0.75, 0.90]:
    mdl = HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=250, max_depth=5,
        learning_rate=0.05, min_samples_leaf=40, random_state=42
    )
    mdl.fit(tr[features].values, tr["ws_obs"].values)
    q_models[q] = mdl

artifacts = {
    "version": "mm_hgbr_v1",
    "features": features,
    "q_models": q_models,
    "peak_blend_weight": 0.65,
}

print("[3/3] Salvataggio compresso in src/corrector_mm_hgbr_artifacts.joblib...", flush=True)
joblib.dump(artifacts, OUT_ARTIFACT, compress=3)
print(f"[OK] Esportato ({os.path.getsize(OUT_ARTIFACT)/1024:.1f} KB): {OUT_ARTIFACT}")

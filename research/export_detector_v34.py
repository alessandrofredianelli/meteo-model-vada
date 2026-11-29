import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_ARTIFACT = os.path.join(BASE_DIR, "src", "detector_v34_artifacts.joblib")

print("[1/3] Caricamento dati storici 2024-2025 per export Detector v3.4...", flush=True)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)
lamma["ws_obs"] = lamma["Velocità_del_Vento_Media_[m/s]"] * 1.94384
lamma["gust_obs"] = lamma["Velocità_del_Vento_Massima_[m/s]"] * 1.94384
rad_l = np.deg2rad(lamma["Direzione_Prevalente_del_Vento_[deg]"])
lamma["u_obs"] = -lamma["ws_obs"] * np.sin(rad_l)
lamma["v_obs"] = -lamma["ws_obs"] * np.cos(rad_l)
lamma["dir_obs"] = lamma["Direzione_Prevalente_del_Vento_[deg]"]
lamma["RH_obs"] = lamma["Umidità_relativa_media_[%]"]
lamma["P_obs"] = lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"]
lamma["rad_obs"] = lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"] / 900.0
obs15 = lamma[["dt", "ws_obs", "gust_obs", "u_obs", "v_obs", "dir_obs", "RH_obs", "P_obs", "rad_obs"]].copy()

nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates(subset=["dt"]).sort_values("dt").set_index("dt")

MODELS = {"AR25": "meteofrance_arome_france", "ICON": "italia_meteo_arpae_icon_2i"}
nwp_cols = []
for tag, suf in MODELS.items():
    r = np.deg2rad(nwp[f"wind_direction_10m_{suf}"])
    nwp[f"u_{tag}"] = -nwp[f"wind_speed_10m_{suf}"] * np.sin(r)
    nwp[f"v_{tag}"] = -nwp[f"wind_speed_10m_{suf}"] * np.cos(r)
    nwp[f"gust_{tag}"] = nwp[f"wind_gusts_10m_{suf}"]
    nwp[f"P_{tag}"] = nwp[f"pressure_msl_{suf}"]
    nwp[f"rad_{tag}"] = nwp[f"shortwave_radiation_{suf}"]
    nwp_cols += [f"u_{tag}", f"v_{tag}", f"gust_{tag}", f"P_{tag}", f"rad_{tag}"]

nwp15 = nwp[nwp_cols].resample("15min").interpolate(method="time", limit=4).reset_index()
for tag in MODELS:
    nwp15[f"ws_{tag}"] = np.hypot(nwp15[f"u_{tag}"], nwp15[f"v_{tag}"])
    nwp15[f"dir_{tag}"] = (np.rad2deg(np.arctan2(-nwp15[f"u_{tag}"], -nwp15[f"v_{tag}"])) + 360) % 360

df = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
df["year"] = df["dt"].dt.year
df["hour"] = df["dt"].dt.hour
df["hour_float"] = df["dt"].dt.hour + df["dt"].dt.minute / 60.0

df = df[df["year"] < 2026].reset_index(drop=True)  # SOLO 2024-2025

def get_sector(deg):
    s = pd.Series("Calm/Var", index=deg.index)
    s[(deg >= 240) & (deg <= 330)] = "NW_Termica"
    s[(deg > 180) & (deg < 240)] = "SW_Libeccio"
    s[(deg > 330) | (deg <= 70)] = "N_NE_Tramontana"
    s[(deg > 70) & (deg <= 180)] = "E_SE_Scirocco"
    return s

grp_d = df.groupby("date")
df["dWS_obs_3h"] = grp_d["ws_obs"].diff(12)
df["dP_obs_3h"] = grp_d["P_obs"].diff(12)
df["dRH_obs_3h"] = grp_d["RH_obs"].diff(12)
is_am = (df["hour"] <= 12).astype(float)
df["mod_am_thermo"] = is_am * (
    np.maximum(0.0, (-df["dRH_obs_3h"] - 4.5) / 8.0).fillna(0.0) +
    np.maximum(0.0, (df["dP_obs_3h"] - 1.0) / 1.0).fillna(0.0)
)

print("[2/3] Addestramento e serializzazione modelli AR25 & ICON...", flush=True)
artifacts = {
    "version": "v3.4",
    "cusum_k": 0.45,
    "cusum_h": {"AR25": 1.00, "ICON": 1.50},
    "models": {}
}

for tag in MODELS:
    df[f"sec_{tag}"] = np.where(df[f"ws_{tag}"] < 6.0, "Debole_<6kn", get_sector(df[f"dir_{tag}"]))
    tr_sub = df[df[f"ws_{tag}"].notna() & df["ws_obs"].notna()].copy()
    tr_sub["du_bias"] = tr_sub["u_obs"] - tr_sub[f"u_{tag}"]
    tr_sub["dv_bias"] = tr_sub["v_obs"] - tr_sub[f"v_{tag}"]
    tr_sub["dg_bias"] = tr_sub["gust_obs"] - tr_sub[f"gust_{tag}"]
    bias_tbl = tr_sub.groupby([f"sec_{tag}", "hour"])[["du_bias", "dv_bias", "dg_bias"]].mean().reset_index()
    bias_tbl = bias_tbl.rename(columns={f"sec_{tag}": "sector"})

    df = pd.merge(df, bias_tbl.rename(columns={"sector": f"sec_{tag}"}), on=[f"sec_{tag}", "hour"], how="left")
    df[f"u_deb_{tag}"] = df[f"u_{tag}"] + df["du_bias"].fillna(0.0)
    df[f"v_deb_{tag}"] = df[f"v_{tag}"] + df["dv_bias"].fillna(0.0)
    df[f"ws_deb_{tag}"] = np.hypot(df[f"u_deb_{tag}"], df[f"v_deb_{tag}"])
    df[f"dir_deb_{tag}"] = (np.rad2deg(np.arctan2(-df[f"u_deb_{tag}"], -df[f"v_deb_{tag}"])) + 360) % 360
    df[f"gust_deb_{tag}"] = df[f"gust_{tag}"] + df["dg_bias"].fillna(0.0)
    df = df.drop(columns=["du_bias", "dv_bias", "dg_bias"])

    df[f"err_vec_{tag}"] = np.hypot(df["u_obs"] - df[f"u_deb_{tag}"], df["v_obs"] - df[f"v_deb_{tag}"])
    df[f"err_ws_{tag}"] = np.abs(df["ws_obs"] - df[f"ws_deb_{tag}"])
    ang = np.abs(df["dir_obs"] - df[f"dir_deb_{tag}"]) % 360
    df[f"err_dir_{tag}"] = np.minimum(ang, 360 - ang)
    df[f"err_gust_{tag}"] = np.abs(df["gust_obs"] - df[f"gust_deb_{tag}"])

    gd = df.groupby("date")
    df[f"err_vec_30m_{tag}"] = gd[f"err_vec_{tag}"].transform(lambda s: s.rolling(2, min_periods=1).mean())
    df[f"err_vec_1h_{tag}"] = gd[f"err_vec_{tag}"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    df[f"derr_1h_{tag}"] = gd[f"err_vec_{tag}"].diff(4).fillna(0.0)
    df[f"derr_2h_{tag}"] = gd[f"err_vec_{tag}"].diff(8).clip(lower=0.0).fillna(0.0)
    df[f"err_acc3h_{tag}"] = np.abs(gd[f"ws_deb_{tag}"].diff(12) - df["dWS_obs_3h"])

    p_off = float((df["P_obs"] - df[f"P_{tag}"]).mean())
    df[f"err_P_abs_{tag}"] = np.abs((df["P_obs"] - p_off) - df[f"P_{tag}"])
    df[f"err_dP_3h_{tag}"] = np.abs(df["dP_obs_3h"] - gd[f"P_{tag}"].diff(12))
    df[f"rad_def_{tag}"] = np.maximum(0.0, df[f"rad_{tag}"] - df["rad_obs"]) / (df[f"rad_{tag}"] + 80.0)

    fut_list = []
    for s in [4, 8, 12]:
        is_c = (df["dt"].shift(-s) - df["dt"]) == pd.Timedelta(minutes=15 * s)
        valid_s = is_c & df[f"u_deb_{tag}"].shift(-s).notna() & df["u_obs"].shift(-s).notna()
        fut_list.append(np.where(valid_s, np.hypot(df[f"u_deb_{tag}"].shift(-s) - df["u_obs"].shift(-s),
                                                   df[f"v_deb_{tag}"].shift(-s) - df["v_obs"].shift(-s)), np.nan))
    fut_st = np.column_stack(fut_list)
    df[f"fut_vec3h_{tag}"] = np.where(~np.all(np.isnan(fut_st), axis=1), np.nanmean(fut_st, axis=1), np.nan)

    feats_m = [
        f"err_vec_{tag}", f"err_vec_30m_{tag}", f"err_vec_1h_{tag}",
        f"err_ws_{tag}", f"err_dir_{tag}", f"err_gust_{tag}",
        f"derr_1h_{tag}", f"derr_2h_{tag}", f"err_acc3h_{tag}",
        f"err_P_abs_{tag}", f"err_dP_3h_{tag}", f"rad_def_{tag}",
        "mod_am_thermo", "hour_float"
    ]
    tr_cls = df[df["hour"].between(8, 16) & df[f"fut_vec3h_{tag}"].notna() & df[f"err_vec_{tag}"].notna()].copy()
    rf = RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=80, random_state=42, n_jobs=-1)
    rf.fit(tr_cls[feats_m].fillna(0.0).values, (tr_cls[f"fut_vec3h_{tag}"] >= 5.5).astype(int).values)

    artifacts["models"][tag] = {
        "rf": rf,
        "bias_tbl": bias_tbl,
        "p_off": p_off,
        "features": feats_m,
    }

print("[3/3] Salvataggio compressato in src/detector_v34_artifacts.joblib...", flush=True)
joblib.dump(artifacts, OUT_ARTIFACT, compress=3)
print(f"[OK] Esportato ({os.path.getsize(OUT_ARTIFACT)/1024:.1f} KB): {OUT_ARTIFACT}")

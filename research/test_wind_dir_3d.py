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
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(OUT_DIR, "report_wind_dir_3d_2026.md")

from src.maestrale_engine_live import (
    load_maestrale_engine_artifacts,
    run_maestrale_engine_inference,
    compute_3d_engine_hourly_features,
)

SAMPLE_DAYS = [
    "2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
    "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08",
]

def circ_err_deg(a, b):
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)

def to_sector(deg):
    d = np.asarray(deg, dtype=float)
    out = np.full(len(d), "OTHER", dtype=object)
    out[(d >= 250.0) & (d <= 345.0)] = "NW"
    out[(d > 345.0) | (d <= 130.0)] = "NE_LAND"
    out[(d > 130.0) & (d <= 185.0)] = "SE"
    out[(d > 185.0) & (d < 250.0)] = "SW"
    return out

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Validazione Cieca Predittore ML Direzione Vento 3D (2024–2025 -> 2026)")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), passo orario (`08:00–20:00`).")
log("- **Target:** componenti circolari unitarie `(sin_wd, cos_wd)` con `sample_weight = clip(ws_obs, 3, 20) / 10` (escluse calme `< 2 kn` dal training).")
log("")

# 1. Load Vada hourly obs
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
lamma["ws_obs"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
lamma["wd_obs"] = pd.to_numeric(lamma["Direzione_Prevalente_del_Vento_[deg]"], errors="coerce")
lamma["wd_obs"] = np.where((lamma["wd_obs"] <= 0) | (lamma["wd_obs"] > 360), np.nan, lamma["wd_obs"])
obs_hr = lamma[lamma["dt"].dt.minute == 0][["dt", "ws_obs", "wd_obs"]].copy()

# 2. Load 3D concentric + ICON upper + daily Motore 3D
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
        "eng_sem_verde": 1.0 if res.get("semaforo") == "VERDE" else 0.0,
        "eng_t_turn": t_eng,
        "pm_ws100_off_max": float(pm["ws100_offshore_max"].max()) if not pm.empty else np.nan,
        "am_cross30_925_mean": float(am["ens_cross30_925"].mean()) if not am.empty else np.nan,
    }
eng_daily_df = pd.DataFrame.from_dict(eng_daily, orient="index").reset_index().rename(columns={"index": "date"})

# 3. Load NWP standard
nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates("dt").sort_values("dt")
MODELS = {"AR25": "meteofrance_arome_france", "ICON": "italia_meteo_arpae_icon_2i"}
for tag, suf in MODELS.items():
    wd = pd.to_numeric(nwp[f"wind_direction_10m_{suf}"], errors="coerce")
    ws = pd.to_numeric(nwp[f"wind_speed_10m_{suf}"], errors="coerce")
    rr = np.deg2rad(wd)
    nwp[f"ws_{tag}"] = ws
    nwp[f"wd_{tag}"] = wd
    nwp[f"sin_wd_{tag}"] = np.sin(rr)
    nwp[f"cos_wd_{tag}"] = np.cos(rr)
    nwp[f"u_{tag}"] = -ws * np.sin(rr)
    nwp[f"v_{tag}"] = -ws * np.cos(rr)
nwp["T_AR25"] = nwp["temperature_2m_meteofrance_arome_france"]
nwp["rad_AR25"] = nwp["shortwave_radiation_meteofrance_arome_france"]
nwp["cld_AR25"] = nwp["cloud_cover_meteofrance_arome_france"]
nwp["date"] = nwp["dt"].dt.strftime("%Y-%m-%d")
nwp["year"] = nwp["dt"].dt.year
nwp["hour"] = nwp["dt"].dt.hour
doy_n = nwp["dt"].dt.day_of_year
nwp["sin_doy"] = np.sin(2 * np.pi * doy_n / 365.25)
nwp["cos_doy"] = np.cos(2 * np.pi * doy_n / 365.25)

ENG_COLS = [
    "ens_ws925", "ens_wnw925", "ens_cross30_925", "ens_lapse_925_850",
    "dP_R4_NNW_SSE", "dP_R5_NNW_SSE", "dP_R6_NW_SE", "dP_Pull_Follonica_R6",
    "dT_R4_E_W", "ws100_R2_NW",
    "wnw100_R2_NW", "cross100_R2_NW", "ws100_R0_C", "wnw100_R0_C",
    "ws100_R4_NW", "wnw100_R4_NW", "ws100_R4_W", "ws100_offshore_max", "mix_100m",
]

df = pd.merge(nwp, obs_hr, on="dt", how="inner")
df = pd.merge(df, conc[["dt"] + ENG_COLS], on="dt", how="inner")
df = pd.merge(df, eng_daily_df, on="date", how="left")
df = df[df["wd_obs"].notna() & df["ws_obs"].notna() & df["wd_AR25"].notna() & df["wd_ICON"].notna()].copy().reset_index(drop=True)

gd = df.groupby("date")
for tag in ("AR25", "ICON"):
    df[f"u_m1_{tag}"] = gd[f"u_{tag}"].shift(1).fillna(df[f"u_{tag}"])
    df[f"v_m1_{tag}"] = gd[f"v_{tag}"].shift(1).fillna(df[f"v_{tag}"])
    df[f"u_p1_{tag}"] = gd[f"u_{tag}"].shift(-1).fillna(df[f"u_{tag}"])
    df[f"v_p1_{tag}"] = gd[f"v_{tag}"].shift(-1).fillna(df[f"v_{tag}"])

df["dt_eng_turn"] = df["hour"] - df["eng_t_turn"]
df["is_post_eng_turn"] = np.where(df["eng_t_turn"].notna(), (df["hour"] >= df["eng_t_turn"]).astype(float), 0.0)

FEATS_DIR = [
    "ws_AR25", "sin_wd_AR25", "cos_wd_AR25", "u_AR25", "v_AR25", "u_m1_AR25", "v_m1_AR25", "u_p1_AR25", "v_p1_AR25",
    "ws_ICON", "sin_wd_ICON", "cos_wd_ICON", "u_ICON", "v_ICON", "u_m1_ICON", "v_m1_ICON", "u_p1_ICON", "v_p1_ICON",
    "T_AR25", "rad_AR25", "cld_AR25", "hour", "sin_doy", "cos_doy",
    "eng_prob", "eng_is_regA", "eng_t_turn", "dt_eng_turn", "is_post_eng_turn",
    "pm_ws100_off_max", "am_cross30_925_mean",
] + ENG_COLS

# Train strictly on 2024-2025 (Apr-Oct, ws >= 2 kn)
tr = df[(df["year"] < 2026) & (df["dt"].dt.month.between(4, 10)) & (df["ws_obs"] >= 2.0)].copy().reset_index(drop=True)
te = df[(df["year"] == 2026) & (df["dt"].dt.month.between(4, 10)) & (df["hour"].between(8, 20))].copy().reset_index(drop=True)

rad_tr = np.deg2rad(tr["wd_obs"].values)
y_sin = np.sin(rad_tr)
y_cos = np.cos(rad_tr)
sw_tr = np.clip(tr["ws_obs"].values, 3.0, 20.0) / 10.0

m_sin = HistGradientBoostingRegressor(max_iter=300, max_depth=5, learning_rate=0.04, min_samples_leaf=30, l2_regularization=2.0, random_state=42)
m_cos = HistGradientBoostingRegressor(max_iter=300, max_depth=5, learning_rate=0.04, min_samples_leaf=30, l2_regularization=2.0, random_state=42)
m_sin.fit(tr[FEATS_DIR].values, y_sin, sample_weight=sw_tr)
m_cos.fit(tr[FEATS_DIR].values, y_cos, sample_weight=sw_tr)

p_sin = m_sin.predict(te[FEATS_DIR].values)
p_cos = m_cos.predict(te[FEATS_DIR].values)
wd_ml = (np.rad2deg(np.arctan2(p_sin, p_cos)) + 360.0) % 360.0

# Current production heuristic: AROME 10m + override to 300 deg if sem_verde & hour >= t_turn & not in 250..340
wd_heur = te["wd_AR25"].values.copy()
ov_mask = (
    (te["eng_sem_verde"].values == 1.0)
    & (te["is_post_eng_turn"].values == 1.0)
    & ((wd_heur < 250.0) | (wd_heur > 340.0))
)
wd_heur[ov_mask] = 300.0

wd_ml_lock = wd_ml.copy()
ov_ml = (
    (te["eng_sem_verde"].values == 1.0)
    & (te["is_post_eng_turn"].values == 1.0)
    & ((wd_ml_lock < 250.0) | (wd_ml_lock > 340.0))
)
wd_ml_lock[ov_ml] = 305.0

te["wd_heur"] = wd_heur
te["wd_ml"] = wd_ml
te["wd_ml_lock"] = wd_ml_lock

# Evaluate across key slices
m_ws5 = te["ws_obs"].values >= 5.0
m_ws12 = te["ws_obs"].values >= 12.0
m_regA_post = (te["eng_is_regA"].values == 1.0) & (te["eng_prob"].values >= 0.50) & (te["is_post_eng_turn"].values == 1.0) & m_ws5
m_samp = te["date"].isin(SAMPLE_DAYS).values & m_ws5
m_j3 = (te["date"].values == "2026-07-03") & (te["hour"].values >= 15)

obs_sec = to_sector(te["wd_obs"].values)
rows = []
for name, arr in [
    ("AROME_10m_raw", te["wd_AR25"].values),
    ("ICON_10m_raw", te["wd_ICON"].values),
    ("Heuristica_Prod (AR+300)", wd_heur),
    ("ML_Dir_3D (sin/cos)", wd_ml),
    ("ML_Dir_3D + VERDE lock", wd_ml_lock),
]:
    ce = circ_err_deg(arr, te["wd_obs"].values)
    acc = (to_sector(arr) == obs_sec).astype(float) * 100.0
    rows.append({
        "Modello": name,
        "MAE_ws>=5": round(float(np.mean(ce[m_ws5])), 1),
        "SecAcc_>=5": f"{np.mean(acc[m_ws5]):.1f}%",
        "MAE_ws>=12": round(float(np.mean(ce[m_ws12])), 1),
        "SecAcc_>=12": f"{np.mean(acc[m_ws12]):.1f}%",
        "MAE_8Samp": round(float(np.mean(ce[m_samp])), 1),
        "MAE_RegA_post": round(float(np.mean(ce[m_regA_post])), 1),
        "SecAcc_RegA_post": f"{np.mean(acc[m_regA_post]):.1f}%",
        "MAE_03Jul_15_20": round(float(np.mean(ce[m_j3])), 1),
    })

log("## 1. Confronto Globale 2026 Cieco (Aprile–Ottobre 08:00–20:00)")
log("```text")
log(pd.DataFrame(rows).to_string(index=False))
log("```")
log("")

log("## 2. Dettaglio Orario `2026-07-03` e `2026-05-08` (cambio regime)")
log("```text")
sub = te[te["date"].isin(["2026-07-03", "2026-05-08"]) & te["hour"].between(10, 20)][
    ["date", "hour", "ws_obs", "wd_obs", "wd_AR25", "wd_ICON", "wd_heur", "wd_ml"]
].round(0)
log(sub.to_string(index=False))
log("```")

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[OK] Report salvato in {REPORT_PATH}", flush=True)

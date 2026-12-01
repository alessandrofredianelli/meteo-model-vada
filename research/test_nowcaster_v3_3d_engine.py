import os
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(OUT_DIR, "report_nowcaster_v3_3d_test.md")
PLOT_PATH = os.path.join(OUT_DIR, "confronto_nowcaster_v2_vs_v3_picchi.png")

# ==============================================================================
# PARAMETRI ESPLICITI NOWCASTER STAGE 2 v3 (3D ENGINE + PERSISTENZA REALE)
# ==============================================================================
HORIZONS_MIN = [60, 120, 180]   # +1h, +2h, +3h (ora solare Etc/GMT-1)
SAMPLE_DAYS = [
    "2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
    "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08",
]
JUNE_MAESTRALE_DAYS = [
    ("2026-06-01", "maestrale debole"),
    ("2026-06-04", "maestrale debole"),
    ("2026-06-05", "maestrale discreto"),
    ("2026-06-06", "maestrale debole"),
    ("2026-06-07", "maestrale debole"),
    ("2026-06-11", "maestrale discreto"),
    ("2026-06-12", "maestrale debole"),
    ("2026-06-14", "maestrale debole"),
    ("2026-06-20", "maestrale debole"),
    ("2026-06-21", "maestrale debole"),
    ("2026-06-22", "maestrale forte discontinuo"),
    ("2026-06-23", "maestrale discreto"),
    ("2026-06-25", "maestrale debole in crescendo -> discreto"),
    ("2026-06-26", "maestrale debole"),
    ("2026-06-27", "maestrale debole"),
    ("2026-06-29", "maestrale forte"),
]

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Test Nowcaster Stage 2 v3 (Grecale in Quota `925 hPa` + `Lapse 925–850` + Dipoli `ΔP R4–R6` + Target Persistenza Reale)")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), passo **15 minuti**.")
log("- **Anti-leakage:** addestramento esclusivamente sul **`2024–2025`** (Aprile–Ottobre), validazione cieca sul **`2026`**.")
log("- **Innovazioni fisiche testate rispetto a `v2` (Vada + Sesto):**")
log("  1. **Target Persistenza Reale (`ws_obs_fut - ws_obs_t0`)** invece di `ws_obs_fut - ws_corr_fut`: se AROME deraglia e crolla a 8 kn mentre a Vada ci sono 20 kn, il Nowcaster v3 non viene più trascinato verso il basso!")
log("  2. **Motore 3D Completo in ingresso (`t0` e `t0+h`):** `ens_cross30_925` (Grecale/NNE a 750m), `ens_wnw925`, `ens_ws925`, `ens_lapse_925_850`, `dP_R4_NNW_SSE` (20km), `dP_R5_NNW_SSE` (40km), `dP_R6_NW_SE` (70km), `dP_Pull_Follonica_R6`, `dT_R4_E_W`, `ws100_R2_NW`.")
log("")

# 1. Load Vada 15m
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
lamma["RH_obs"] = pd.to_numeric(lamma["Umidità_relativa_media_[%]"], errors="coerce")
lamma["P_obs"] = pd.to_numeric(lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
lamma["rad_obs"] = pd.to_numeric(lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"], errors="coerce") / 900.0
lamma["gust_spread_obs"] = lamma["gust_obs"] - lamma["ws_obs"]
obs15 = lamma[["dt", "ws_obs", "gust_obs", "gust_spread_obs", "u_obs", "v_obs", "RH_obs", "P_obs", "rad_obs"]].copy()

# 2. Load Concentric + ERA5 corners (2024-2026) -> build 3D Engine hourly columns
block_files = sorted(glob.glob(os.path.join(GH_DIR, "vada_om_202*", "om_concentric_*.parquet")))
df_conc = pd.concat([pd.read_parquet(f) for f in block_files], ignore_index=True)
df_conc["dt"] = pd.to_datetime(df_conc["time_solare"])
df_conc = df_conc.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
om_c = pd.read_parquet(os.path.join(GH_DIR, "vada_om_ERA5_CORNERS", "om_era5_corners_comparison_2024_2026.parquet"))
om_c["dt"] = pd.to_datetime(om_c["time_solare"])
om_c = om_c.drop_duplicates("dt")
conc = pd.merge(df_conc, om_c.drop(columns=["time_solare"], errors="ignore"), on="dt", how="inner")

r4_dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
u9 = np.nanmean(np.column_stack([-conc[f"ws_925hPa__R4_20km_{d}"] * np.sin(np.deg2rad(conc[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
v9 = np.nanmean(np.column_stack([-conc[f"ws_925hPa__R4_20km_{d}"] * np.cos(np.deg2rad(conc[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
ws9_ar = np.nanmean(np.column_stack([conc[f"ws_925hPa__R4_20km_{d}"] for d in r4_dirs]), axis=1)
ws9_ic = conc["ICON_ws_925hPa__R0_0km_C"].values
u9_ic = -ws9_ic * np.sin(np.deg2rad(conc["ICON_wd_925hPa__R0_0km_C"].values))
v9_ic = -ws9_ic * np.cos(np.deg2rad(conc["ICON_wd_925hPa__R0_0km_C"].values))
wd9_ens = (np.rad2deg(np.arctan2(-(0.5 * u9 + 0.5 * u9_ic), -(0.5 * v9 + 0.5 * v9_ic))) + 360.0) % 360.0

conc["ens_ws925"] = np.where(np.isfinite(ws9_ic), 0.5 * ws9_ar + 0.5 * ws9_ic, ws9_ar)
conc["ens_wnw925"] = conc["ens_ws925"] * np.cos(np.deg2rad(wd9_ens - 300.0))
conc["ens_cross30_925"] = conc["ens_ws925"] * np.sin(np.deg2rad(wd9_ens - 300.0))
lps_ar = conc["t_925hPa__R0_0km_C"] - conc["t_850hPa__R0_0km_C"]
lps_ic = conc["ICON_t_925hPa__R0_0km_C"] - conc["ICON_t_850hPa__R0_0km_C"]
conc["ens_lapse_925_850"] = np.where(np.isfinite(lps_ic), 0.5 * lps_ar + 0.5 * lps_ic, lps_ar)
conc["dP_R4_NNW_SSE"] = conc["pmsl__R4_20km_NNW"] - conc["pmsl__R4_20km_SSE"]
conc["dP_R5_NNW_SSE"] = conc["pmsl__R5_40km_NNW"] - conc["pmsl__R5_40km_SSE"]
conc["dP_R6_NW_SE"] = conc["pmsl__R6_70km_NW"] - conc["pmsl__R6_70km_SE"]
conc["dP_Pull_Follonica_R6"] = conc["pmsl__R0_0km_C"] - conc["pmsl__R6_70km_SE"]
conc["dT_R4_E_W"] = conc["t2m__R4_20km_E"] - conc["t2m__R4_20km_W"]
conc["ws100_R2_NW"] = conc["ws100__R2_5km_NW"]

ENGINE_3D_COLS = [
    "ens_ws925", "ens_wnw925", "ens_cross30_925", "ens_lapse_925_850",
    "dP_R4_NNW_SSE", "dP_R5_NNW_SSE", "dP_R6_NW_SE", "dP_Pull_Follonica_R6",
    "dT_R4_E_W", "ws100_R2_NW",
]

# 3. Load NWP standard + OOF Correttore MM_HGBR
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
nwp = pd.merge(nwp, conc[["dt"] + ENGINE_3D_COLS], on="dt", how="inner")
nwp = nwp[nwp["ws_AR25"].notna() & nwp["ws_ICON"].notna()].copy().reset_index(drop=True)

tr_hr_mask = (nwp["year"] < 2026) & nwp["ws_obs"].notna()
te_hr_mask = ~tr_hr_mask
gkf = GroupKFold(n_splits=5)
tr_idx = nwp.index[tr_hr_mask]
X_tr_mm, y_tr_mm, grp_mm = nwp.loc[tr_idx, mm_feats].values, nwp.loc[tr_idx, "ws_obs"].values, nwp.loc[tr_idx, "date"].values

for q, cname in [(0.50, "mm_q50"), (0.75, "mm_q75")]:
    arr = np.zeros(len(nwp))
    oof = np.zeros(len(tr_idx))
    for f_tr, f_va in gkf.split(X_tr_mm, y_tr_mm, grp_mm):
        m_q = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=40, random_state=42)
        m_q.fit(X_tr_mm[f_tr], y_tr_mm[f_tr])
        oof[f_va] = np.clip(m_q.predict(X_tr_mm[f_va]), 0.0, None)
    arr[tr_idx] = oof
    arr[nwp.index[te_hr_mask]] = np.clip(corr_art["q_models"][q].predict(nwp.loc[te_hr_mask, mm_feats].values), 0.0, None)
    nwp[cname] = arr

dm = nwp.groupby("date")["mm_q50"].transform("mean").values
dx = nwp.groupby("date")["mm_q50"].transform("max").values
wp = np.clip((nwp["mm_q50"].values - dm) / np.maximum(dx - dm, 1.0), 0.0, 1.0)
alpha_pk = float(corr_art.get("peak_blend_weight", 0.65))
nwp["ws_corr"] = (1.0 - alpha_pk * wp) * nwp["mm_q50"].values + (alpha_pk * wp) * nwp["mm_q75"].values

interp_cols = ["ws_corr", "ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25"] + ENGINE_3D_COLS
nwp15 = nwp.set_index("dt")[interp_cols].resample("15min").interpolate("time", limit=4).reset_index()

df15 = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df15["date"] = df15["dt"].dt.strftime("%Y-%m-%d")
df15["year"] = df15["dt"].dt.year
df15["hour"] = df15["dt"].dt.hour
df15["hour_float"] = df15["dt"].dt.hour + df15["dt"].dt.minute / 60.0
doy15 = df15["dt"].dt.day_of_year
df15["sin_doy"] = np.sin(2 * np.pi * doy15 / 365.25)
df15["cos_doy"] = np.cos(2 * np.pi * doy15 / 365.25)

# Causal t0 features
df15["dws_15m"] = np.where(df15["dt"].diff(1) == pd.Timedelta(minutes=15), df15["ws_obs"].diff(1), 0.0)
df15["dws_30m"] = np.where(df15["dt"].diff(2) == pd.Timedelta(minutes=30), df15["ws_obs"].diff(2), np.nan)
df15["dws_1h"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["ws_obs"].diff(4), np.nan)
df15["dws_2h"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["ws_obs"].diff(8), np.nan)
df15["dP_1h_obs"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["P_obs"].diff(4), np.nan)
df15["dP_3h_obs"] = np.where(df15["dt"].diff(12) == pd.Timedelta(minutes=180), df15["P_obs"].diff(12), np.nan)
df15["dRH_2h_obs"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["RH_obs"].diff(8), np.nan)
df15["res_corr_t0"] = df15["ws_obs"] - df15["ws_corr"]
df15["res_corr_1h_mean"] = df15.groupby("date")["res_corr_t0"].transform(lambda s: s.rolling(4, min_periods=1).mean())
df15["res_ar25_t0"] = df15["ws_obs"] - df15["ws_AR25"]
df15["rad_def_t0"] = (df15["rad_obs"] - df15["rad_AR25"]) / (df15["rad_AR25"] + 50.0)

# Load baseline v2 artifact for exact comparison
now_v2_art = joblib.load(os.path.join(BASE_DIR, "src", "nowcaster_vada_artifacts.joblib"))
for cs in now_v2_art["sesto_t0_features"]:
    df15[cs] = np.nan

VADA_T0_V3 = [
    "ws_obs", "gust_obs", "gust_spread_obs", "u_obs", "v_obs",
    "dws_15m", "dws_30m", "dws_1h", "dws_2h",
    "res_corr_t0", "res_corr_1h_mean", "res_ar25_t0", "ws_corr",
    "P_obs", "dP_1h_obs", "dP_3h_obs", "RH_obs", "dRH_2h_obs", "rad_obs", "rad_def_t0",
] + ENGINE_3D_COLS

FUT_COLS_V3 = [
    "ws_corr", "ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25", "hour_float"
] + ENGINE_3D_COLS

bench_rows = []
preds_2026 = {}

for h_min in HORIZONS_MIN:
    fut = df15[["dt", "date", "year", "hour", "ws_obs"] + FUT_COLS_V3].copy()
    fut = fut.rename(columns={c: f"{c}_fut" for c in ["ws_obs"] + FUT_COLS_V3})
    fut["dt_t0"] = fut["dt"] - pd.Timedelta(minutes=h_min)

    m_df = pd.merge(
        df15[["dt", "sin_doy", "cos_doy", "hour_float"] + VADA_T0_V3 + now_v2_art["sesto_t0_features"]],
        fut, left_on="dt", right_on="dt_t0", how="inner"
    )
    m_df = m_df[m_df["ws_obs"].notna() & m_df["ws_obs_fut"].notna() & m_df["ws_corr"].notna() & m_df["ws_corr_fut"].notna()].copy().reset_index(drop=True)
    m_df["ramp_corr"] = m_df["ws_corr_fut"] - m_df["ws_corr"]
    m_df["ramp_ws100"] = m_df["ws100_R2_NW_fut"] - m_df["ws100_R2_NW"]
    m_df["ramp_dP_R4"] = m_df["dP_R4_NNW_SSE_fut"] - m_df["dP_R4_NNW_SSE"]

    feats_v3 = VADA_T0_V3 + [f"{c}_fut" for c in FUT_COLS_V3] + ["ramp_corr", "ramp_ws100", "ramp_dP_R4", "hour_float", "sin_doy", "cos_doy"]

    tr = m_df[m_df["year"] < 2026].copy()
    # Target v3: DELTA RISPETTO AL VENTO REALE ATTUALE ws_obs (sganciato dal crollo di AROME!)
    y_tr_delta_obs = tr["ws_obs_fut"].values - tr["ws_obs"].values
    # Sample weight leggermente maggiore sulle ore di vento forte (>=15 kn) per non schiacciare i picchi
    sw_tr = np.where(tr["ws_obs_fut"].values >= 15.0, 1.5, 1.0)

    mdl_v3 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=260, max_depth=5,
        learning_rate=0.04, min_samples_leaf=45, l2_regularization=2.0, random_state=42
    )
    mdl_v3.fit(tr[feats_v3].values, y_tr_delta_obs, sample_weight=sw_tr)

    te = m_df[(m_df["year"] == 2026) & (m_df["hour"].between(8, 20))].copy().reset_index(drop=True)
    y_te = te["ws_obs_fut"].values

    # Baseline v2 prediction
    p_v2 = np.clip(te["ws_corr_fut"].values + now_v2_art["models"][h_min][0.50].predict(te[now_v2_art["feature_order"]].values), 0.0, None)
    # New v3 prediction (Persistence + 3D Engine delta)
    p_v3 = np.clip(te["ws_obs"].values + mdl_v3.predict(te[feats_v3].values), 0.0, None)

    te["pred_v2"] = p_v2
    te["pred_v3"] = p_v3
    preds_2026[h_min] = te

    hw = y_te >= 15.0
    for name, prd in [("Nowcaster v2 (Baseline)", p_v2), ("Nowcaster v3 (3D Engine + Persistenza)", p_v3)]:
        err = prd - y_te
        bench_rows.append({
            "Orizzonte": f"+{h_min//60}h",
            "Modello": name,
            "MAE_All26": round(float(np.mean(np.abs(err))), 2),
            "RMSE_All26": round(float(np.sqrt(np.mean(err**2))), 2),
            "MAE_Forti>=15kn": round(float(np.mean(np.abs(err[hw]))), 2),
            "Bias_Forti>=15kn": round(float(np.mean(err[hw])), 2),
        })

log("## 1. Confronto Globale 2026 Cieco (Aprile–Ottobre `08:00–20:00`, 15 min)")
log("```text")
log(pd.DataFrame(bench_rows).to_string(index=False))
log("```")
log("")

# Confronto sulle 16 Giornate di Maestrale di Giugno 2026
j_rows = []
for dt_s, note in JUNE_MAESTRALE_DAYS:
    r_d = {"Data": dt_s, "Nota": note[:20]}
    for h_min in HORIZONS_MIN:
        g = preds_2026[h_min][preds_2026[h_min]["date"] == dt_s]
        if g.empty:
            continue
        r_d[f"v2_+{h_min//60}h"] = round(float(np.mean(np.abs(g["pred_v2"] - g["ws_obs_fut"]))), 2)
        r_d[f"v3_+{h_min//60}h"] = round(float(np.mean(np.abs(g["pred_v3"] - g["ws_obs_fut"]))), 2)
    j_rows.append(r_d)
j_df = pd.DataFrame(j_rows)

log("## 2. Confronto sulle 16 Giornate di Maestrale di Giugno 2026 (`v2` vs `v3 3D Engine`)")
log("```text")
log(j_df.to_string(index=False))
log("```")
for h_min in HORIZONS_MIN:
    h = h_min // 60
    log(f"- **Media 16 Giornate Giugno (`+{h}h`):** `v2 = {j_df[f'v2_+{h}h'].mean():.2f} kn` $\\rightarrow$ **`v3 = {j_df[f'v3_+{h}h'].mean():.2f} kn`**")
log("")

# Confronto sugli 8 Giorni Campione + 03/07/2026
s_rows = []
for dt_s in SAMPLE_DAYS + ["2026-07-03"]:
    g1 = preds_2026[60][preds_2026[60]["date"] == dt_s]
    g2 = preds_2026[120][preds_2026[120]["date"] == dt_s]
    g3 = preds_2026[180][preds_2026[180]["date"] == dt_s]
    if g1.empty:
        continue
    s_rows.append({
        "Data": dt_s,
        "Obs_Max": round(float(g1["ws_obs_fut"].max()), 1),
        "v2_Max+1h": round(float(g1["pred_v2"].max()), 1),
        "v3_Max+1h": round(float(g1["pred_v3"].max()), 1),
        "v2_+1h": round(float(np.mean(np.abs(g1["pred_v2"] - g1["ws_obs_fut"]))), 2),
        "v3_+1h": round(float(np.mean(np.abs(g1["pred_v3"] - g1["ws_obs_fut"]))), 2),
        "v2_+2h": round(float(np.mean(np.abs(g2["pred_v2"] - g2["ws_obs_fut"]))), 2),
        "v3_+2h": round(float(np.mean(np.abs(g2["pred_v3"] - g2["ws_obs_fut"]))), 2),
        "v2_+3h": round(float(np.mean(np.abs(g3["pred_v2"] - g3["ws_obs_fut"]))), 2),
        "v3_+3h": round(float(np.mean(np.abs(g3["pred_v3"] - g3["ws_obs_fut"]))), 2),
    })
s_df = pd.DataFrame(s_rows)

log("## 3. Confronto sugli 8 Giorni Campione + `03/07/2026` (`v2` vs `v3 3D Engine`)")
log("```text")
log(s_df.to_string(index=False))
log("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")

# Plot confronto visivo v2 vs v3 sui 3 giorni di picco estremo (08/05, 22/06, 03/07) + 07/05 controllo
fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
for ax, (d_str, ttl) in zip(axes.flat, [
    ("2026-07-03", "03/07/2026 — Inversione Grecale -> Bomba 25/31 kn"),
    ("2026-06-22", "22/06/2026 — Maestrale Esplosivo 26/30 kn"),
    ("2026-05-08", "08/05/2026 — Inversione Grecale 18/20 kn"),
    ("2026-05-07", "07/05/2026 — Controllo Termica Debole 14 kn"),
]):
    g = preds_2026[60][preds_2026[60]["date"] == d_str].sort_values("hour_float")
    t_fut = g["hour_float"] + 1.0
    ax.plot(t_fut, g["ws_obs_fut"], color="black", lw=2.4, label="Vada Reale Medio (15m)")
    ax.plot(t_fut, g["ws_AR25_fut"], color="#1f77b4", lw=1.4, ls="--", label="AROME 2.5km (10m)")
    ax.plot(t_fut, g["pred_v2"], color="#ff7f0e", lw=1.9, ls="--", alpha=0.85, label="Nowcaster v2 (Vecchio)")
    ax.plot(t_fut, g["pred_v3"], color="#d62728", lw=2.3, label="Nowcaster v3 (3D Engine + Persistenza)")
    ax.set_title(ttl, fontweight="bold", fontsize=10)
    ax.set_ylabel("Vento (kn)")
    ax.set_xlabel("Ora Solare (Etc/GMT-1)")
    ax.set_ylim(0, 29)
    ax.set_xlim(9, 20)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
plt.close()
print(f"\n[OK] Salvati: {REPORT_PATH} e {PLOT_PATH}", flush=True)

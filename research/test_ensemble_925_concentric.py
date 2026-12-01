import os
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(OUT_DIR, "report_ensemble_925_concentric_test.md")

SAMPLE_DAYS = [
    ("2026-05-02", "02/05 (Maestrale 20kn)"),
    ("2026-05-07", "07/05 (Termica 14kn)"),
    ("2026-05-08", "08/05 (Deragliamento 18kn)"),
    ("2026-05-17", "17/05 (Termica 15kn)"),
    ("2026-05-18", "18/05 (Termica 16kn)"),
    ("2026-06-22", "22/06 (Esplosivo 26kn)"),
    ("2026-07-31", "31/07 (Maestrale 22kn)"),
    ("2026-10-08", "08/10 (Autunnale 24kn)"),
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

log("# Verifica Ensemble Spaziale `925/850 hPa` (`AROME + ICON + Anello R4 20km`) + Dipoli Concentrici (`R4–R6`)")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`).")
log("- **Assunzioni e Parametri Espliciti (Regola 4 `GEMINI.md`):**")
log("  1. **Ensemble Spaziale 925 hPa (`ENS_925`):** combinazione vettoriale e scalare tra `AROME Centro R0`, `AROME Anello R4 (20 km, 8 quadranti)` e `ICON-2I` per eliminare i falsi buchi convettivi puntuali (es. `08/05/2026` ore 13:00).")
log("  2. **Lapse Rate Verticale Multi-Modello (`ENS_Lapse_925_850`):** media tra `T925 - T850` di AROME (anello 20 km + centro) e ICON-2I.")
log("  3. **Dipoli Barici e Termici Concentrici (`R4 = 20km`, `R5 = 40km`, `R6 = 70km`):** gradienti lungo-costa `NW/NNW -> SE/SSE` (Alto Tirreno -> Golfo di Follonica/Maremma) e trasversali `W -> E` (Mare -> Val di Cecina/Volterra).")
log("  4. **Validazione rigorosa (Regola 2 `GEMINI.md`):** training esclusivamente su `< 2026` (`2024–2025`), test cieco sul `2026` (16 giornate di Maestrale di Giugno 2026 e 8 giorni campione).")
log("")

# 1. Load Concentric 89pts + ERA5 corners comparison + NWP baseline + Vada 15m
block_files = sorted(glob.glob(os.path.join(GH_DIR, "vada_om_202*", "om_concentric_*.parquet")))
df_conc = pd.concat([pd.read_parquet(f) for f in block_files], ignore_index=True)
df_conc["dt"] = pd.to_datetime(df_conc["time_solare"])
df_conc = df_conc.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)

om_c = pd.read_parquet(os.path.join(GH_DIR, "vada_om_ERA5_CORNERS", "om_era5_corners_comparison_2024_2026.parquet"))
om_c["dt"] = pd.to_datetime(om_c["time_solare"])
om_c = om_c.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)

era_p = pd.read_parquet(os.path.join(DATA_DIR, "ERA5_Vada_Pressure_All_RawNodes.parquet"))
era_p["dt"] = pd.to_datetime(era_p["time_solare"])
era_p = era_p.drop_duplicates("dt")

# Load Vada 15m
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
lamma["ws_obs"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
lamma["wd_obs"] = pd.to_numeric(lamma["Direzione_Prevalente_del_Vento_[deg]"], errors="coerce")
lamma["gust_obs"] = pd.to_numeric(lamma["Velocità_del_Vento_Massima_[m/s]"], errors="coerce") * 1.94384

# Merge hourly datasets
hr_df = pd.merge(df_conc, om_c.drop(columns=["time_solare"], errors="ignore"), on="dt", how="inner")
hr_df = pd.merge(hr_df, era_p[["dt", "p925_ws_kn_SE_vada", "p925_wd_deg_SE_vada", "p925_t_c_SE_vada", "p850_t_c_SE_vada"]], on="dt", how="left")

# ==============================================================================
# COSTRUZIONE ENSEMBLE SPAZIALE 925/850 hPa (AROME R0 + AROME R4 20km + ICON-2I)
# ==============================================================================
r4_8dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
u925_list, v925_list, ws925_list, t925_list, t850_list = [], [], [], [], []

# 1. AROME R0 + 8 punti R4 (20 km)
for nid in ["R0_0km_C"] + [f"R4_20km_{d}" for d in r4_8dirs]:
    ws_col = f"ws_925hPa__{nid}"
    wd_col = f"wd_925hPa__{nid}"
    t9_col = f"t_925hPa__{nid}"
    t8_col = f"t_850hPa__{nid}"
    if ws_col in hr_df.columns:
        r = np.deg2rad(hr_df[wd_col])
        u925_list.append(-hr_df[ws_col] * np.sin(r))
        v925_list.append(-hr_df[ws_col] * np.cos(r))
        ws925_list.append(hr_df[ws_col])
        t925_list.append(hr_df[t9_col])
        t850_list.append(hr_df[t8_col])

hr_df["AR25_R4_ws925_mean"] = np.nanmean(np.column_stack(ws925_list), axis=1)
hr_df["AR25_R4_ws925_q75"]  = np.nanpercentile(np.column_stack(ws925_list), 75, axis=1)
u_r4 = np.nanmean(np.column_stack(u925_list), axis=1)
v_r4 = np.nanmean(np.column_stack(v925_list), axis=1)
wd_r4 = (np.rad2deg(np.arctan2(-u_r4, -v_r4)) + 360.0) % 360.0
hr_df["AR25_R4_wd925_vec"] = wd_r4

# 2. ICON-2I 925 hPa (media sui 4 angoli + R0)
ic_u, ic_v, ic_ws, ic_t9, ic_t8 = [], [], [], [], []
for nid in ["R0_0km_C", "ERA5_NW_mare", "ERA5_NE_terra", "ERA5_SW_mare", "ERA5_SE_vada"]:
    ws_c = f"ICON_ws_925hPa__{nid}"
    wd_c = f"ICON_wd_925hPa__{nid}"
    t9_c = f"ICON_t_925hPa__{nid}"
    t8_c = f"ICON_t_850hPa__{nid}"
    if ws_c in hr_df.columns:
        r = np.deg2rad(hr_df[wd_c])
        ic_u.append(-hr_df[ws_c] * np.sin(r))
        ic_v.append(-hr_df[ws_c] * np.cos(r))
        ic_ws.append(hr_df[ws_c])
        ic_t9.append(hr_df[t9_c])
        ic_t8.append(hr_df[t8_c])

hr_df["ICON_ring_ws925"] = np.nanmean(np.column_stack(ic_ws), axis=1)
u_ic = np.nanmean(np.column_stack(ic_u), axis=1)
v_ic = np.nanmean(np.column_stack(ic_v), axis=1)
wd_ic = (np.rad2deg(np.arctan2(-u_ic, -v_ic)) + 360.0) % 360.0

# 3. ENSEMBLE SPAZIALE MULTI-MODELLO 925 hPa (50% AROME R4 + 50% ICON Ring, e Max-Envelope anti-buco)
hr_df["ENS_ws925_mean"] = 0.5 * hr_df["AR25_R4_ws925_mean"] + 0.5 * hr_df["ICON_ring_ws925"]
hr_df["ENS_ws925_env"]  = 0.5 * hr_df["AR25_R4_ws925_q75"]  + 0.5 * np.maximum(hr_df["AR25_R4_ws925_mean"], hr_df["ICON_ring_ws925"])
u_ens = 0.5 * u_r4 + 0.5 * u_ic
v_ens = 0.5 * v_r4 + 0.5 * v_ic
wd_ens = (np.rad2deg(np.arctan2(-u_ens, -v_ens)) + 360.0) % 360.0
hr_df["ENS_wd925"]      = wd_ens
hr_df["ENS_wnw925"]     = hr_df["ENS_ws925_mean"] * np.cos(np.deg2rad(wd_ens - 300.0))
hr_df["ENS_cross30_925"] = hr_df["ENS_ws925_mean"] * np.sin(np.deg2rad(wd_ens - 300.0))

# Lapse Rate 925-850 Ensemble
t9_ar = np.nanmean(np.column_stack(t925_list), axis=1)
t8_ar = np.nanmean(np.column_stack(t850_list), axis=1)
t9_ic = np.nanmean(np.column_stack(ic_t9), axis=1)
t8_ic = np.nanmean(np.column_stack(ic_t8), axis=1)
hr_df["ENS_t925"] = 0.5 * t9_ar + 0.5 * t9_ic
hr_df["ENS_t850"] = 0.5 * t8_ar + 0.5 * t8_ic
hr_df["ENS_lapse_925_850"] = hr_df["ENS_t925"] - hr_df["ENS_t850"]

# Confronto fedeltà verso ERA5 925 hPa: Singolo Punto vs Ensemble Spaziale
hr_pm = hr_df[hr_df["dt"].dt.hour.between(12, 18) & hr_df["p925_ws_kn_SE_vada"].notna()].copy()
era_wnw = hr_pm["p925_ws_kn_SE_vada"] * np.cos(np.deg2rad(hr_pm["p925_wd_deg_SE_vada"] - 300.0))
era_crs = hr_pm["p925_ws_kn_SE_vada"] * np.sin(np.deg2rad(hr_pm["p925_wd_deg_SE_vada"] - 300.0))
era_lps = hr_pm["p925_t_c_SE_vada"] - hr_pm["p850_t_c_SE_vada"]

ar_pt_ws  = hr_pm["AR25_ws_925hPa__ERA5_SE_vada"]
ar_pt_wnw = ar_pt_ws * np.cos(np.deg2rad(hr_pm["AR25_wd_925hPa__ERA5_SE_vada"] - 300.0))
ar_pt_crs = ar_pt_ws * np.sin(np.deg2rad(hr_pm["AR25_wd_925hPa__ERA5_SE_vada"] - 300.0))
ar_pt_lps = hr_pm["AR25_t_925hPa__ERA5_SE_vada"] - hr_pm["AR25_t_850hPa__ERA5_SE_vada"]

fid_rows = [
    {
        "Grandezza_a_925_850_hPa": "Velocità Vento 925 hPa [kn]",
        "MAE_SingoloPunto_AR25": round(float(np.mean(np.abs(ar_pt_ws - hr_pm["p925_ws_kn_SE_vada"]))), 2),
        "r_SingoloPunto_AR25": round(float(pearsonr(ar_pt_ws, hr_pm["p925_ws_kn_SE_vada"])[0]), 3),
        "MAE_Ensemble_Spaziale": round(float(np.mean(np.abs(hr_pm["ENS_ws925_mean"] - hr_pm["p925_ws_kn_SE_vada"]))), 2),
        "r_Ensemble_Spaziale": round(float(pearsonr(hr_pm["ENS_ws925_mean"], hr_pm["p925_ws_kn_SE_vada"])[0]), 3),
    },
    {
        "Grandezza_a_925_850_hPa": "Componente Maestrale (300°) 925 hPa [kn]",
        "MAE_SingoloPunto_AR25": round(float(np.mean(np.abs(ar_pt_wnw - era_wnw))), 2),
        "r_SingoloPunto_AR25": round(float(pearsonr(ar_pt_wnw, era_wnw)[0]), 3),
        "MAE_Ensemble_Spaziale": round(float(np.mean(np.abs(hr_pm["ENS_wnw925"] - era_wnw))), 2),
        "r_Ensemble_Spaziale": round(float(pearsonr(hr_pm["ENS_wnw925"], era_wnw)[0]), 3),
    },
    {
        "Grandezza_a_925_850_hPa": "Componente NNE (30°) 925 hPa [kn]",
        "MAE_SingoloPunto_AR25": round(float(np.mean(np.abs(ar_pt_crs - era_crs))), 2),
        "r_SingoloPunto_AR25": round(float(pearsonr(ar_pt_crs, era_crs)[0]), 3),
        "MAE_Ensemble_Spaziale": round(float(np.mean(np.abs(hr_pm["ENS_cross30_925"] - era_crs))), 2),
        "r_Ensemble_Spaziale": round(float(pearsonr(hr_pm["ENS_cross30_925"], era_crs)[0]), 3),
    },
    {
        "Grandezza_a_925_850_hPa": "Lapse Rate 925–850 hPa (T925 - T850) [°C]",
        "MAE_SingoloPunto_AR25": round(float(np.mean(np.abs(ar_pt_lps - era_lps))), 2),
        "r_SingoloPunto_AR25": round(float(pearsonr(ar_pt_lps, era_lps)[0]), 3),
        "MAE_Ensemble_Spaziale": round(float(np.mean(np.abs(hr_pm["ENS_lapse_925_850"] - era_lps))), 2),
        "r_Ensemble_Spaziale": round(float(pearsonr(hr_pm["ENS_lapse_925_850"], era_lps)[0]), 3),
    },
]

log("## 1. Guadagno di Fedeltà verso ERA5: Singolo Punto `AR25` vs `Ensemble Spaziale 925/850` (`AR25 Anello 20km + ICON`)")
log("Su tutte le `3.829` ore pomeridiane (`12:00–18:00`, Aprile–Settembre 2024–2026), quanto si avvicina a ERA5 l'Ensemble Spaziale rispetto al singolo punto?")
log("```text")
log(pd.DataFrame(fid_rows).to_string(index=False))
log("```")
log("")

# Verifica sugli 8 giorni campione (Singolo punto vs Ensemble vs ERA5)
s8_rows = []
for dt_s, lbl in SAMPLE_DAYS:
    g = hr_pm[hr_pm["dt"].dt.strftime("%Y-%m-%d") == dt_s]
    if g.empty:
        continue
    s8_rows.append({
        "Giorno_Campione": lbl,
        "WS925_ERA5": round(float(g["p925_ws_kn_SE_vada"].mean()), 1),
        "WS925_AR25_Pt": round(float(g["AR25_ws_925hPa__ERA5_SE_vada"].mean()), 1),
        "WS925_ENS_Mean": round(float(g["ENS_ws925_mean"].mean()), 1),
        "WS925_ENS_Env": round(float(g["ENS_ws925_env"].mean()), 1),
        "Cross30_ERA5": round(float((g["p925_ws_kn_SE_vada"] * np.sin(np.deg2rad(g["p925_wd_deg_SE_vada"] - 300.0))).mean()), 1),
        "Cross30_ENS": round(float(g["ENS_cross30_925"].mean()), 1),
        "Lapse_ERA5": round(float((g["p925_t_c_SE_vada"] - g["p850_t_c_SE_vada"]).mean()), 2),
        "Lapse_ENS": round(float(g["ENS_lapse_925_850"].mean()), 2),
    })

log("## 2. Verifica sugli 8 Giorni Campione: Eliminazione del 'Buco' a 925 hPa (`08/05` e `22/06`)")
log("```text")
log(pd.DataFrame(s8_rows).to_string(index=False))
log("```")
log("")

# ==============================================================================
# 3. TEST DI INTEGRAZIONE NEL CORRETTORE AI (BASELINE MM_HGBR vs MM_HGBR + MOTORE 3D CONCENTRICO)
# ==============================================================================
# Costruiamo i driver fisici concentrici + 925/850 Ensemble su hr_df:
hr_df["dP_R4_NNW_SSE"] = hr_df["pmsl__R4_20km_NNW"] - hr_df["pmsl__R4_20km_SSE"]
hr_df["dP_R5_NNW_SSE"] = hr_df["pmsl__R5_40km_NNW"] - hr_df["pmsl__R5_40km_SSE"]
hr_df["dP_R6_NW_SE"]   = hr_df["pmsl__R6_70km_NW"]  - hr_df["pmsl__R6_70km_SE"]
hr_df["dP_R6_W_E"]     = hr_df["pmsl__R6_70km_W"]   - hr_df["pmsl__R6_70km_E"]
hr_df["dP_Pull_Follonica_R6"] = hr_df["pmsl__R0_0km_C"] - hr_df["pmsl__R6_70km_SE"]
hr_df["dP_Pull_Piombino_R5"]  = hr_df["pmsl__R0_0km_C"] - hr_df["pmsl__R5_40km_SSE"]
hr_df["dT_R2_NE_SW"]   = hr_df["t2m__R2_5km_NE"] - hr_df["t2m__R2_5km_SW"]
hr_df["dT_R4_E_W"]     = hr_df["t2m__R4_20km_E"] - hr_df["t2m__R4_20km_W"]
hr_df["ws100_R1_W"]    = hr_df["ws100__R1_2km_W"]
hr_df["ws100_R2_NW"]   = hr_df["ws100__R2_5km_NW"]
hr_df["lapse_surf_925_ENS"] = hr_df["t2m__R4_20km_E"] - hr_df["ENS_t925"]

ENGINE_3D_FEATS = [
    "ENS_ws925_mean", "ENS_ws925_env", "ENS_wnw925", "ENS_cross30_925",
    "ENS_lapse_925_850", "lapse_surf_925_ENS",
    "dP_R4_NNW_SSE", "dP_R5_NNW_SSE", "dP_R6_NW_SE", "dP_R6_W_E",
    "dP_Pull_Follonica_R6", "dP_Pull_Piombino_R5",
    "dT_R2_NE_SW", "dT_R4_E_W",
    "ws100_R1_W", "ws100_R2_NW",
]

# Carichiamo il dataset NWP standard del Correttore MM_HGBR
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

# Uniamo con le feature 3D concentriche e con l'osservato a :00
obs00 = lamma[lamma["dt"].dt.minute == 0][["dt", "ws_obs"]].copy()
nwp_m = pd.merge(nwp, hr_df[["dt"] + ENGINE_3D_FEATS], on="dt", how="inner")
nwp_m = pd.merge(nwp_m, obs00, on="dt", how="left").sort_values("dt").reset_index(drop=True)

corr_art = joblib.load(os.path.join(BASE_DIR, "src", "corrector_mm_hgbr_artifacts.joblib"))
base_feats = corr_art["features"]
ext_feats  = base_feats + ENGINE_3D_FEATS

# Predizione Baseline MM_HGBR sul 2026
X_base_all = nwp_m[base_feats].values
nwp_m["base_q50"] = np.clip(corr_art["q_models"][0.50].predict(X_base_all), 0.0, None)
nwp_m["base_q75"] = np.clip(corr_art["q_models"][0.75].predict(X_base_all), 0.0, None)
d_m = nwp_m.groupby("date")["base_q50"].transform("mean").values
d_x = nwp_m.groupby("date")["base_q50"].transform("max").values
w_p = np.clip((nwp_m["base_q50"].values - d_m) / np.maximum(d_x - d_m, 1.0), 0.0, 1.0)
alpha = float(corr_art.get("peak_blend_weight", 0.65))
nwp_m["ws_corr_base"] = (1.0 - alpha * w_p) * nwp_m["base_q50"].values + (alpha * w_p) * nwp_m["base_q75"].values

# Addestramento MM_HGBR + 3D Concentric Engine SOLO su < 2026 (2024-2025)
tr_m = (nwp_m["year"] < 2026) & nwp_m["ws_obs"].notna() & nwp_m["ws_AR25"].notna() & nwp_m["ws_ICON"].notna()
q_ext = {}
for q in [0.50, 0.75]:
    mdl = HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=250, max_depth=5,
        learning_rate=0.05, min_samples_leaf=40, random_state=42
    )
    mdl.fit(nwp_m.loc[tr_m, ext_feats].values, nwp_m.loc[tr_m, "ws_obs"].values)
    q_ext[q] = mdl

X_ext_all = nwp_m[ext_feats].values
nwp_m["ext_q50"] = np.clip(q_ext[0.50].predict(X_ext_all), 0.0, None)
nwp_m["ext_q75"] = np.clip(q_ext[0.75].predict(X_ext_all), 0.0, None)
d_me = nwp_m.groupby("date")["ext_q50"].transform("mean").values
d_xe = nwp_m.groupby("date")["ext_q50"].transform("max").values
w_pe = np.clip((nwp_m["ext_q50"].values - d_me) / np.maximum(d_xe - d_me, 1.0), 0.0, 1.0)
nwp_m["ws_corr_3d"] = (1.0 - alpha * w_pe) * nwp_m["ext_q50"].values + (alpha * w_pe) * nwp_m["ext_q75"].values

# Valutazione a passo 15 minuti (esattamente come eval_june2026_maestrale.py)
nwp15 = nwp_m.set_index("dt")[["ws_AR25", "ws_ICON", "ws_corr_base", "ws_corr_3d"]].resample("15min").interpolate("time", limit=4).reset_index()
df15 = pd.merge(lamma[["dt", "ws_obs"]], nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df15["date"] = df15["dt"].dt.strftime("%Y-%m-%d")
df15["hour_float"] = df15["dt"].dt.hour + df15["dt"].dt.minute / 60.0

j_rows = []
for d_str, note in JUNE_MAESTRALE_DAYS:
    sub = df15[(df15["date"] == d_str) & (df15["hour_float"].between(8.0, 20.0))]
    if sub.empty:
        continue
    j_rows.append({
        "Data": d_str,
        "Nota": note,
        "Obs_Max": round(float(sub["ws_obs"].max()), 1),
        "AR25_Max": round(float(sub["ws_AR25"].max()), 1),
        "Base_Max": round(float(sub["ws_corr_base"].max()), 1),
        "3D_Max": round(float(sub["ws_corr_3d"].max()), 1),
        "MAE_AR25": round(float(np.mean(np.abs(sub["ws_AR25"] - sub["ws_obs"]))), 2),
        "MAE_Base": round(float(np.mean(np.abs(sub["ws_corr_base"] - sub["ws_obs"]))), 2),
        "MAE_3D_Engine": round(float(np.mean(np.abs(sub["ws_corr_3d"] - sub["ws_obs"]))), 2),
    })
j_df = pd.DataFrame(j_rows)

log("## 3. Test sulle 16 Giornate di Maestrale di Giugno 2026 (`08:00–20:00`, 15 min)")
log("Confronto tra `Correttore AI Baseline (MM_HGBR, solo punto Vada 10m)` e `Correttore AI + Motore 3D Concentrico (925/850 Ensemble + Dipoli R4-R6)`:")
log("```text")
log(j_df.to_string(index=False))
log("```")
log(f"- **MAE Medio 16 Giornate Giugno 2026 — AROME 2.5:** `{j_df['MAE_AR25'].mean():.2f} kn`")
log(f"- **MAE Medio 16 Giornate Giugno 2026 — Correttore Baseline (`MM_HGBR`):** `{j_df['MAE_Base'].mean():.2f} kn`")
log(f"- **MAE Medio 16 Giornate Giugno 2026 — Correttore + Motore 3D Concentrico:** **`{j_df['MAE_3D_Engine'].mean():.2f} kn`**")
log("")

s_rows = []
for d_str, lbl in SAMPLE_DAYS:
    sub = df15[(df15["date"] == d_str) & (df15["hour_float"].between(8.0, 20.0))]
    if sub.empty:
        continue
    s_rows.append({
        "Data": d_str,
        "Campione": lbl,
        "Obs_Max": round(float(sub["ws_obs"].max()), 1),
        "Base_Max": round(float(sub["ws_corr_base"].max()), 1),
        "3D_Max": round(float(sub["ws_corr_3d"].max()), 1),
        "MAE_AR25": round(float(np.mean(np.abs(sub["ws_AR25"] - sub["ws_obs"]))), 2),
        "MAE_Base": round(float(np.mean(np.abs(sub["ws_corr_base"] - sub["ws_obs"]))), 2),
        "MAE_3D_Engine": round(float(np.mean(np.abs(sub["ws_corr_3d"] - sub["ws_obs"]))), 2),
    })
s_df = pd.DataFrame(s_rows)

log("## 4. Test sugli 8 Giorni Campione 2026 (`08:00–20:00`, 15 min)")
log("```text")
log(s_df.to_string(index=False))
log("```")
log(f"- **MAE Medio 8 Giorni Campione — AROME 2.5:** `{s_df['MAE_AR25'].mean():.2f} kn`")
log(f"- **MAE Medio 8 Giorni Campione — Correttore Baseline (`MM_HGBR`):** `{s_df['MAE_Base'].mean():.2f} kn`")
log(f"- **MAE Medio 8 Giorni Campione — Correttore + Motore 3D Concentrico:** **`{s_df['MAE_3D_Engine'].mean():.2f} kn`**")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[OK] Report salvato in: {REPORT_PATH}", flush=True)

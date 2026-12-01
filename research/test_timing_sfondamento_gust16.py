import os
import glob
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(OUT_DIR, "report_timing_sfondamento_gust16.md")

# ==============================================================================
# PARAMETRI ESPLICITI (GEMINI.md Regola 4)
# ==============================================================================
MONTHS_TARGET = (4, 9)
NW_SECTOR = (250.0, 340.0)
LAND_SECTOR_HI = 350.0
LAND_SECTOR_LO = 130.0
GUST_THR_KN = 16.0
MIN_CONSEC_SLOTS = 4  # 1 ora consecutiva (4 x 15m)

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Predizione dell'ORARIO di Innesco (Aprile–Settembre, Ora Solare `Etc/GMT-1`)")
log("- **Target 1 (Regime A — Inversione da Grecale):** `ora_sfond` = ora esatta di inizio della prima ora consecutiva di Maestrale (`250°–340°`, `ws >= 7 kn`).")
log("- **Target 2 (Regime B — Senza Grecale):** `ora_hit16` = ora esatta di inizio della prima ora consecutiva di raffica Maestrale `>= 16 kn`.")
log("- **Target 3 (Regime B-Crescendo `<10 kn` AM):** `ora_hit16` = ora esatta di inizio della prima ora consecutiva `>= 16 kn` nei giorni partiti piano.")
log("- **Anti-leakage:** modelli calibrati esclusivamente sul `2024–2025`, test cieco rigoroso sul `2026` (errore espresso in **minuti**).")
log("")

# 1. Load Vada 15m
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
lamma["ws"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
lamma["gust"] = pd.to_numeric(lamma["Velocità_del_Vento_Massima_[m/s]"], errors="coerce") * 1.94384
lamma["wd"] = pd.to_numeric(lamma["Direzione_Prevalente_del_Vento_[deg]"], errors="coerce")
lamma["wd"] = np.where((lamma["wd"] <= 0) | (lamma["wd"] > 360), np.nan, lamma["wd"])
lamma["rad"] = pd.to_numeric(lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"], errors="coerce") / 900.0
lamma["date"] = lamma["dt"].dt.strftime("%Y-%m-%d")
lamma["year"] = lamma["dt"].dt.year
lamma["month"] = lamma["dt"].dt.month
lamma["hr"] = lamma["dt"].dt.hour + lamma["dt"].dt.minute / 60.0

sub_l = lamma[lamma["month"].between(*MONTHS_TARGET) & (lamma["year"] >= 2024)].copy()

day_rows = []
for dt_s, g in sub_l.groupby("date"):
    am = g[g["hr"].between(8.0, 11.75)]
    am11 = g[g["hr"].between(10.5, 11.75)]
    am_late = g[g["hr"].between(9.0, 11.75)]
    pm = g[g["hr"].between(12.0, 19.75)]
    if len(am) < 10 or len(pm) < 20:
        continue

    am_land_frac = float(((am["wd"] >= LAND_SECTOR_HI) | (am["wd"] <= LAND_SECTOR_LO)).mean())
    am_ws_mean = float(am["ws"].mean())
    am_ws_11h = float(am11["ws"].mean()) if len(am11) else am_ws_mean
    am_gust_11h = float(am11["gust"].mean()) if len(am11) else float(am["gust"].mean())
    am_gust_spread = float((am["gust"] - am["ws"]).mean())
    am_rad_mean = float(am["rad"].mean())
    am_late_nw_frac = float(am_late["wd"].between(*NW_SECTOR).mean()) if len(am_late) >= 4 else 0.0
    am_late_gust_mean = float(am_late["gust"].mean()) if len(am_late) >= 4 else np.nan

    is_regA = (am_land_frac >= 0.50) and (am_ws_mean >= 5.0)
    is_crescendo = (not is_regA) and (am_late_nw_frac >= 0.50) and (am_late_gust_mean < 10.0)

    # Sfondamento Maestrale (pomeriggio 12:00-19:45)
    pm_nw = pm["wd"].between(*NW_SECTOR) & (pm["ws"] >= 7.0)
    r4_nw = pm_nw.rolling(MIN_CONSEC_SLOTS, min_periods=MIN_CONSEC_SLOTS).sum()
    sfondato = int((r4_nw >= MIN_CONSEC_SLOTS).any())
    ora_sfond = float(pm.loc[r4_nw >= MIN_CONSEC_SLOTS, "hr"].iloc[0] - 0.75) if sfondato else np.nan

    # Raffica >= 16 kn per 1h consecutiva (11:00-19:45)
    g_day = g[g["hr"].between(11.0, 19.75)]
    g16_mask = g_day["wd"].between(*NW_SECTOR) & (g_day["gust"] >= GUST_THR_KN)
    r4_g16 = g16_mask.rolling(MIN_CONSEC_SLOTS, min_periods=MIN_CONSEC_SLOTS).sum()
    hit16 = int((r4_g16 >= MIN_CONSEC_SLOTS).any())
    ora_hit16 = float(g_day.loc[r4_g16 >= MIN_CONSEC_SLOTS, "hr"].iloc[0] - 0.75) if hit16 else np.nan

    day_rows.append({
        "date": dt_s, "year": int(g["year"].iloc[0]), "month": int(g["month"].iloc[0]),
        "is_regA": is_regA, "is_crescendo": is_crescendo,
        "am_ws_mean": am_ws_mean, "am_ws_11h": am_ws_11h, "am_gust_11h": am_gust_11h,
        "am_gust_spread": am_gust_spread, "am_rad_mean": am_rad_mean,
        "sfondato": sfondato, "ora_sfond": ora_sfond,
        "hit16": hit16, "ora_hit16": ora_hit16,
    })

days_df = pd.DataFrame(day_rows)

# 2. Load Concentric 89pts + ERA5 corners (AROME + ICON)
block_files = sorted(glob.glob(os.path.join(GH_DIR, "vada_om_202*", "om_concentric_*.parquet")))
df_conc = pd.concat([pd.read_parquet(f) for f in block_files], ignore_index=True)
df_conc["dt"] = pd.to_datetime(df_conc["time_solare"])
df_conc = df_conc.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
df_conc["date"] = df_conc["dt"].dt.strftime("%Y-%m-%d")
df_conc["hour"] = df_conc["dt"].dt.hour

om_c = pd.read_parquet(os.path.join(GH_DIR, "vada_om_ERA5_CORNERS", "om_era5_corners_comparison_2024_2026.parquet"))
om_c["dt"] = pd.to_datetime(om_c["time_solare"])
om_c = om_c.drop_duplicates("dt")

conc = pd.merge(df_conc, om_c.drop(columns=["time_solare"], errors="ignore"), on="dt", how="inner")

# Calcolo grandezze fisiche orarie per estrarre l'ORARIO DI SOGLIA (Timing Features!)
r4_dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
u9 = np.nanmean(np.column_stack([-conc[f"ws_925hPa__R4_20km_{d}"] * np.sin(np.deg2rad(conc[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
v9 = np.nanmean(np.column_stack([-conc[f"ws_925hPa__R4_20km_{d}"] * np.cos(np.deg2rad(conc[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
ws9_ar = np.nanmean(np.column_stack([conc[f"ws_925hPa__R4_20km_{d}"] for d in r4_dirs]), axis=1)
ws9_ic = conc["ICON_ws_925hPa__R0_0km_C"].values
u9_ic = -ws9_ic * np.sin(np.deg2rad(conc["ICON_wd_925hPa__R0_0km_C"].values))
v9_ic = -ws9_ic * np.cos(np.deg2rad(conc["ICON_wd_925hPa__R0_0km_C"].values))
wd9_ens = (np.rad2deg(np.arctan2(-(0.5*u9 + 0.5*u9_ic), -(0.5*v9 + 0.5*v9_ic))) + 360.0) % 360.0

conc["ens_ws925"] = 0.5 * ws9_ar + 0.5 * ws9_ic
conc["ens_wnw925"] = conc["ens_ws925"] * np.cos(np.deg2rad(wd9_ens - 300.0))
conc["ens_cross30_925"] = conc["ens_ws925"] * np.sin(np.deg2rad(wd9_ens - 300.0))
conc["ens_lapse"] = 0.5 * (conc["t_925hPa__R0_0km_C"] - conc["t_850hPa__R0_0km_C"]) + 0.5 * (conc["ICON_t_925hPa__R0_0km_C"] - conc["ICON_t_850hPa__R0_0km_C"])

conc["dP_R4_NNW_SSE"] = conc["pmsl__R4_20km_NNW"] - conc["pmsl__R4_20km_SSE"]
conc["dP_R5_NNW_SSE"] = conc["pmsl__R5_40km_NNW"] - conc["pmsl__R5_40km_SSE"]
conc["dP_R6_NW_SE"] = conc["pmsl__R6_70km_NW"] - conc["pmsl__R6_70km_SE"]
conc["dT_R4_E_W"] = conc["t2m__R4_20km_E"] - conc["t2m__R4_20km_W"]
conc["ws100_R2_NW"] = conc["ws100__R2_5km_NW"]
conc["wd100_R2_NW"] = conc["wd100__R2_5km_NW"]
conc["nw100_R2_NW"] = conc["ws100_R2_NW"] * np.cos(np.deg2rad(conc["wd100_R2_NW"] - 300.0))

def first_hour_ge(g, mask, default=np.nan):
    if mask.any():
        return float(g.loc[mask, "hour"].iloc[0])
    return default

# Estrazione feature giornaliere di TIMING (dalle curve orarie 09:00-19:00)
t_rows = []
for dt_s, g in conc[conc["hour"].between(9, 19)].groupby("date"):
    g = g.sort_values("hour")
    g_pm = g[g["hour"].between(11, 19)]
    g_am = g[g["hour"].between(8, 11)]

    # Orari previsti da AROME 10m e ICON 10m
    ar_ora_sf = first_hour_ge(g_pm, g_pm["wd10__R0_0km_C"].between(*NW_SECTOR) & (g_pm["ws10__R0_0km_C"] >= 7.0))
    ic_ora_sf = first_hour_ge(g_pm, g_pm["ICON_wd10__R0_0km_C"].between(*NW_SECTOR) & (g_pm["ICON_ws10__R0_0km_C"] >= 7.0))
    ar_ora_g16 = first_hour_ge(g_pm, g_pm["wd10__R0_0km_C"].between(*NW_SECTOR) & (g_pm["gust10__R0_0km_C"] >= 16.0))
    ic_ora_g16 = first_hour_ge(g_pm, g_pm["ICON_wd10__R0_0km_C"].between(*NW_SECTOR) & (g_pm["ICON_gust10__R0_0km_C"] >= 16.0))

    # Orari fisici dei determinanti 3D e concentrici (quando si accendono!)
    ora_nw100_8  = first_hour_ge(g_pm, g_pm["nw100_R2_NW"] >= 8.0, 18.0)
    ora_nw100_12 = first_hour_ge(g_pm, g_pm["nw100_R2_NW"] >= 12.0, 18.0)
    ora_ws100_14 = first_hour_ge(g_pm, (g_pm["wd100_R2_NW"].between(*NW_SECTOR)) & (g_pm["ws100_R2_NW"] >= 14.0), 18.0)
    ora_lapse_55 = first_hour_ge(g, g["ens_lapse"] >= 5.5, 18.0)
    ora_dp_r4_pos = first_hour_ge(g, g["dP_R4_NNW_SSE"] >= 0.10, 18.0)
    ora_dp_r6_05  = first_hour_ge(g, g["dP_R6_NW_SE"] >= 0.50, 18.0)
    ora_dt_r4_25  = first_hour_ge(g, g["dT_R4_E_W"] >= 2.5, 18.0)
    ora_ar_ws10_peak = float(g_pm.loc[g_pm["ws10__R0_0km_C"].idxmax(), "hour"]) if g_pm["ws10__R0_0km_C"].notna().any() else 15.0

    t_rows.append({
        "date": dt_s,
        "ar_ora_sf": ar_ora_sf, "ic_ora_sf": ic_ora_sf,
        "ar_ora_g16": ar_ora_g16, "ic_ora_g16": ic_ora_g16,
        "ora_nw100_8": ora_nw100_8, "ora_nw100_12": ora_nw100_12, "ora_ws100_14": ora_ws100_14,
        "ora_lapse_55": ora_lapse_55, "ora_dp_r4_pos": ora_dp_r4_pos, "ora_dp_r6_05": ora_dp_r6_05,
        "ora_dt_r4_25": ora_dt_r4_25, "ora_ar_ws10_peak": ora_ar_ws10_peak,
        "ens_ws925_am": float(g_am["ens_ws925"].mean()),
        "ens_wnw925_am": float(g_am["ens_wnw925"].mean()),
        "ens_cross30_am": float(g_am["ens_cross30_925"].mean()),
        "ens_lapse_pm": float(g_pm["ens_lapse"].mean()),
        "dP_R4_pm": float(g_pm["dP_R4_NNW_SSE"].mean()),
        "dP_R6_pm": float(g_pm["dP_R6_NW_SE"].mean()),
        "dT_R4_pm": float(g_pm["dT_R4_E_W"].mean()),
        "ws100_R2_pm": float(g_pm["ws100_R2_NW"].mean()),
    })

t_df = pd.DataFrame(t_rows)
m = pd.merge(days_df, t_df, on="date", how="inner")

def eval_timing_regime(sub_df, target_col, ar_base_col, ic_base_col, feats, label):
    df_v = sub_df[sub_df[target_col].notna()].copy().reset_index(drop=True)
    tr = df_v[df_v["year"] < 2026].copy()
    te = df_v[df_v["year"] == 2026].copy()

    # Baseline 1: AROME 10m diretto (se AROME non vede l'evento, fallback alla mediana di training)
    med_tr = float(tr[target_col].median())
    pred_ar_raw = te[ar_base_col].fillna(med_tr).values
    pred_ic_raw = te[ic_base_col].fillna(med_tr).values
    y_te = te[target_col].values

    mae_ar_all = float(np.mean(np.abs(pred_ar_raw - y_te)) * 60.0)
    ok_ar = te[ar_base_col].notna().values
    mae_ar_only_hit = float(np.mean(np.abs(te.loc[ok_ar, ar_base_col].values - y_te[ok_ar])) * 60.0) if ok_ar.sum() > 0 else np.nan
    bias_ar_min = float(np.mean(te.loc[ok_ar, ar_base_col].values - y_te[ok_ar]) * 60.0) if ok_ar.sum() > 0 else np.nan
    mae_med = float(np.mean(np.abs(med_tr - y_te)) * 60.0)

    # Modello Ridge regolarizzato (robusto su N=30..90 giorni, zero overfitting)
    pipe_ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=15.0))
    pipe_ridge.fit(tr[feats].values, tr[target_col].values)
    pred_ridge = np.clip(pipe_ridge.predict(te[feats].values), 11.0, 18.5)
    mae_ridge = float(np.mean(np.abs(pred_ridge - y_te)) * 60.0)
    within_60_ar = float(np.mean(np.abs(pred_ar_raw - y_te) <= 1.0) * 100.0)
    within_60_rd = float(np.mean(np.abs(pred_ridge - y_te) <= 1.0) * 100.0)

    # Modello RF shallow
    pipe_rf = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=200, max_depth=3, min_samples_leaf=5, random_state=42))
    pipe_rf.fit(tr[feats].values, tr[target_col].values)
    pred_rf = np.clip(pipe_rf.predict(te[feats].values), 11.0, 18.5)
    mae_rf = float(np.mean(np.abs(pred_rf - y_te)) * 60.0)
    within_60_rf = float(np.mean(np.abs(pred_rf - y_te) <= 1.0) * 100.0)

    # Blend Ridge + RF
    pred_ens = 0.5 * pred_ridge + 0.5 * pred_rf
    mae_ens = float(np.mean(np.abs(pred_ens - y_te)) * 60.0)
    within_60_ens = float(np.mean(np.abs(pred_ens - y_te) <= 1.0) * 100.0)

    te_out = te[["date", target_col, ar_base_col, ic_base_col, "am_ws_11h", "am_gust_11h"]].copy()
    te_out["pred_timing"] = np.round(pred_ens, 2)
    te_out["err_ar_min"] = np.round((pred_ar_raw - y_te) * 60.0, 0)
    te_out["err_new_min"] = np.round((pred_ens - y_te) * 60.0, 0)

    return {
        "Regime": label,
        "N_Train_24_25": len(tr),
        "N_Test_2026": len(te),
        "MAE_Mediana_min": round(mae_med, 0),
        "MAE_AROME_10m_min": round(mae_ar_all, 0),
        "Bias_AROME_min": round(bias_ar_min, 0),
        "MAE_Modello_Timing_min": round(mae_ens, 0),
        "Entro_1h_AROME%": round(within_60_ar, 1),
        "Entro_1h_Nuovo%": round(within_60_ens, 1),
    }, te_out

FEATS_REG_A = [
    "ar_ora_sf", "ic_ora_sf", "ora_nw100_8", "ora_dp_r4_pos", "ora_dt_r4_25",
    "am_ws_mean", "am_ws_11h", "am_rad_mean", "ens_ws925_am", "ens_wnw925_am", "dT_R4_pm"
]

FEATS_REG_B = [
    "ar_ora_g16", "ic_ora_g16", "ora_nw100_12", "ora_ws100_14", "ora_lapse_55",
    "ora_dp_r4_pos", "ora_dp_r6_05", "ora_ar_ws10_peak",
    "am_ws_11h", "am_gust_11h", "am_gust_spread",
    "ens_cross30_am", "ens_lapse_pm", "dP_R4_pm", "ws100_R2_pm"
]

res_rows = []
details = {}
for sub_d, tgt, ar_c, ic_c, flist, lbl in [
    (m[m["is_regA"]], "ora_sfond", "ar_ora_sf", "ic_ora_sf", FEATS_REG_A, "Regime A: Ora Sfondamento Maestrale"),
    (m[~m["is_regA"]], "ora_hit16", "ar_ora_g16", "ic_ora_g16", FEATS_REG_B, "Regime B: Ora Inizio Raffica >=16kn (1h)"),
    (m[m["is_crescendo"]], "ora_hit16", "ar_ora_g16", "ic_ora_g16", FEATS_REG_B, "Regime B-Crescendo: Ora Inizio >=16kn (da <10kn AM)"),
]:
    r_dict, te_tbl = eval_timing_regime(sub_d, tgt, ar_c, ic_c, flist, lbl)
    res_rows.append(r_dict)
    details[lbl] = te_tbl

log("## 1. Confronto Errore di Orario sul 2026 Cieco (in Minuti)")
log("```text")
log(pd.DataFrame(res_rows).to_string(index=False))
log("```")
log("")

for lbl, tbl in details.items():
    log(f"## 2. Dettaglio Giorno-per-Giorno 2026 — {lbl}")
    log("```text")
    log(tbl.to_string(index=False))
    log("```")
    log("")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[OK] Report salvato in: {REPORT_PATH}", flush=True)

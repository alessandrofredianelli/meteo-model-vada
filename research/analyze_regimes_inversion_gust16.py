import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(OUT_DIR, "report_regimi_sfondamento_gust16.md")
PLOT_PATH = os.path.join(OUT_DIR, "cruscotto_regimi_sfondamento_gust16.png")

# ==============================================================================
# PARAMETRI ESPLICITI (GEMINI.md Regola 4)
# ==============================================================================
MONTHS_TARGET = (4, 9)         # Aprile - Settembre
NW_SECTOR = (250.0, 340.0)     # Settore Maestrale a Vada
LAND_SECTOR_HI = 350.0         # Settore Grecale/Terra: >= 350° o <= 130°
LAND_SECTOR_LO = 130.0
GUST_THR_KN = 16.0             # Soglia raffica target: >= 16 kn
MIN_CONSEC_SLOTS = 4           # 4 slot consecutivi da 15m = 1 ora consecutiva
AM_GRECALE_MIN_FRAC = 0.50     # >= 50% della mattina (08:00-11:45) da terra
AM_GRECALE_MIN_WS = 5.0        # Vento medio mattutino >= 5 kn
CRESCENDO_AM_NW_FRAC = 0.50    # >= 50% tra 09:00-11:45 già da Maestrale (250-340°)
CRESCENDO_AM_GUST_MAX = 10.0   # Raffica media prima delle 12:00 < 10 kn

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Analisi Determinanti per Regime Operativo (Aprile–Settembre, Ora Solare `Etc/GMT-1`)")
log("- **Regime A (Inversione Repentina da Grecale):** `08:00–11:45` vento da terra (`350°–130°`) per `>=50%` degli slot e media `>=5 kn`. Target: **Sfonda sì/no** (`>=1h` continua `NW >=7 kn`), **Ora sfondamento**, **Intensità & Raffica `>=16 kn` per 1h**.")
log("- **Regime B (Senza Inversione da Grecale):** Target: **Raffica `>=16 kn` da Maestrale per `>=1h` consecutiva** (Sì/No) e **Ora di inizio**.")
log("- **Regime B-Crescendo ('Salito piano piano'):** già Maestrale (`250°–340°` per `>=50%` tra `09:00–11:45`) ma con **raffica media `< 10 kn`** prima delle `12:00` $\\rightarrow$ Target: **arriva a raffica `>=16 kn` per `>=1h` consecutiva** (Sì/No) e **Ora di inizio**.")
log("")

# ==============================================================================
# 1. COSTRUZIONE TARGET GIORNALIERI DAI DATI REALI 15m DI VADA (2022–2026)
# ==============================================================================
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
lamma["ws"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
lamma["gust"] = pd.to_numeric(lamma["Velocità_del_Vento_Massima_[m/s]"], errors="coerce") * 1.94384
lamma["wd"] = pd.to_numeric(lamma["Direzione_Prevalente_del_Vento_[deg]"], errors="coerce")
lamma["wd"] = np.where((lamma["wd"] <= 0) | (lamma["wd"] > 360), np.nan, lamma["wd"])
lamma["P"] = pd.to_numeric(lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
lamma["T"] = pd.to_numeric(lamma["Temperatura_Media_Aria_[°C]"], errors="coerce")
lamma["RH"] = pd.to_numeric(lamma["Umidità_relativa_media_[%]"], errors="coerce")
lamma["rad"] = pd.to_numeric(lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"], errors="coerce") / 900.0
lamma["date"] = lamma["dt"].dt.strftime("%Y-%m-%d")
lamma["year"] = lamma["dt"].dt.year
lamma["month"] = lamma["dt"].dt.month
lamma["hr"] = lamma["dt"].dt.hour + lamma["dt"].dt.minute / 60.0

sub_l = lamma[lamma["month"].between(*MONTHS_TARGET)].copy()

day_rows = []
for dt_s, g in sub_l.groupby("date"):
    am = g[g["hr"].between(8.0, 11.75)]
    am_late = g[g["hr"].between(9.0, 11.75)]
    pm = g[g["hr"].between(12.0, 19.75)]
    if len(am) < 10 or len(pm) < 20:
        continue

    am_land_frac = float(((am["wd"] >= LAND_SECTOR_HI) | (am["wd"] <= LAND_SECTOR_LO)).mean())
    am_ws_mean = float(am["ws"].mean())
    am_gust_mean = float(am["gust"].mean())
    am_gust_spread = float((am["gust"] - am["ws"]).mean())
    am_rad_mean = float(am["rad"].mean())
    am_rh_drop = float(am["RH"].iloc[-1] - am["RH"].iloc[0]) if am["RH"].notna().sum() >= 2 else np.nan
    am_p_drop = float(am["P"].iloc[-1] - am["P"].iloc[0]) if am["P"].notna().sum() >= 2 else np.nan

    am_late_nw_frac = float(am_late["wd"].between(*NW_SECTOR).mean()) if len(am_late) >= 4 else 0.0
    am_late_gust_mean = float(am_late["gust"].mean()) if len(am_late) >= 4 else np.nan

    # Regime A: Grecale/Terra al mattino
    is_regA = (am_land_frac >= AM_GRECALE_MIN_FRAC) and (am_ws_mean >= AM_GRECALE_MIN_WS)
    # Regime B-Crescendo: già Maestrale tra 09:00-11:45, ma raffiche medie < 10 kn
    is_crescendo = (not is_regA) and (am_late_nw_frac >= CRESCENDO_AM_NW_FRAC) and (am_late_gust_mean < CRESCENDO_AM_GUST_MAX)

    # Target Sfondamento Maestrale (pomeriggio 12:00-19:45): 4 slot consecutivi (1h) NW >= 7 kn
    pm_nw = pm["wd"].between(*NW_SECTOR) & (pm["ws"] >= 7.0)
    r4_nw = pm_nw.rolling(MIN_CONSEC_SLOTS, min_periods=MIN_CONSEC_SLOTS).sum()
    sfondato = int((r4_nw >= MIN_CONSEC_SLOTS).any())
    ora_sfond = float(pm.loc[r4_nw >= MIN_CONSEC_SLOTS, "hr"].iloc[0] - 0.75) if sfondato else np.nan

    # Target Raffica >= 16 kn per 1h consecutiva (4 slot da 15m) nel settore Maestrale (anche a cavallo 11:30-19:45)
    g_day = g[g["hr"].between(11.0, 19.75)]
    g16_mask = g_day["wd"].between(*NW_SECTOR) & (g_day["gust"] >= GUST_THR_KN)
    r4_g16 = g16_mask.rolling(MIN_CONSEC_SLOTS, min_periods=MIN_CONSEC_SLOTS).sum()
    hit16 = int((r4_g16 >= MIN_CONSEC_SLOTS).any())
    ora_hit16 = float(g_day.loc[r4_g16 >= MIN_CONSEC_SLOTS, "hr"].iloc[0] - 0.75) if hit16 else np.nan
    durata16_h = float(g16_mask.sum() * 0.25)

    pm_nw_only = pm[pm["wd"].between(*NW_SECTOR)]
    max_ws_nw = float(pm_nw_only["ws"].max()) if len(pm_nw_only) else 0.0
    max_gust_nw = float(pm_nw_only["gust"].max()) if len(pm_nw_only) else 0.0

    day_rows.append({
        "date": dt_s, "year": int(g["year"].iloc[0]), "month": int(g["month"].iloc[0]),
        "is_regA": is_regA, "is_crescendo": is_crescendo,
        "am_land_frac": am_land_frac, "am_ws_mean": am_ws_mean, "am_gust_mean": am_gust_mean,
        "am_gust_spread": am_gust_spread, "am_rad_mean": am_rad_mean,
        "am_rh_drop": am_rh_drop, "am_p_drop": am_p_drop,
        "am_late_nw_frac": am_late_nw_frac, "am_late_gust_mean": am_late_gust_mean,
        "sfondato": sfondato, "ora_sfond": ora_sfond,
        "hit16": hit16, "ora_hit16": ora_hit16, "durata16_h": durata16_h,
        "max_ws_nw": max_ws_nw, "max_gust_nw": max_gust_nw,
    })

days_df = pd.DataFrame(day_rows)

# ==============================================================================
# 2. INTEGRAZIONE DATI ATMOSFERICI 3D (ERA5 2022–2026 + STAZIONI LAMMA + CONCENTRICI 2024–2026)
# ==============================================================================
# A) ERA5 2022-2026 (Mattina 08-11 e Pomeriggio 12-17)
era_s = pd.read_parquet(os.path.join(DATA_DIR, "ERA5_Vada_Surface_All_RawNodes.parquet"))
era_p = pd.read_parquet(os.path.join(DATA_DIR, "ERA5_Vada_Pressure_All_RawNodes.parquet"))
era_s["dt"] = pd.to_datetime(era_s["time_solare"])
era_p["dt"] = pd.to_datetime(era_p["time_solare"])
era = pd.merge(
    era_s.drop(columns=["time_utc", "time_solare"], errors="ignore").drop_duplicates("dt"),
    era_p.drop(columns=["time_utc", "time_solare"], errors="ignore").drop_duplicates("dt"),
    on="dt", how="inner"
)
era["date"] = era["dt"].dt.strftime("%Y-%m-%d")
era["hour"] = era["dt"].dt.hour

# Feature fisiche ERA5
era["era_wnw925"] = era["p925_ws_kn_SE_vada"] * np.cos(np.deg2rad(era["p925_wd_deg_SE_vada"] - 300.0))
era["era_cross30_925"] = era["p925_ws_kn_SE_vada"] * np.sin(np.deg2rad(era["p925_wd_deg_SE_vada"] - 300.0))
era["era_ws925"] = era["p925_ws_kn_SE_vada"]
era["era_wnw850"] = era["p850_ws_kn_SE_vada"] * np.cos(np.deg2rad(era["p850_wd_deg_SE_vada"] - 300.0))
era["era_lapse_925_850"] = era["p925_t_c_SE_vada"] - era["p850_t_c_SE_vada"]
era["era_lapse_surf_925"] = era["t2m_c_NE_terra"] - era["p925_t_c_NE_terra"]
era["era_dT_NE_SW"] = era["t2m_c_NE_terra"] - era["t2m_c_SW_mare"]
era["era_blh_terra"] = era["blh_m_NE_terra"]
era["era_dBLH"] = era["blh_m_NE_terra"] - era["blh_m_SW_mare"]
era["era_tcc"] = era["tcc_pct_SE_vada"]

ERA_COLS = [
    "era_wnw925", "era_cross30_925", "era_ws925", "era_wnw850",
    "era_lapse_925_850", "era_lapse_surf_925", "era_dT_NE_SW",
    "era_blh_terra", "era_dBLH", "era_tcc"
]
era_pm = era[era["hour"].between(12, 17)].groupby("date")[ERA_COLS].mean().add_suffix("_pm").reset_index()
era_am = era[era["hour"].between(8, 11)].groupby("date")[ERA_COLS].mean().add_suffix("_am").reset_index()

# B) Stazioni Reali LaMMA (Pianosa, Follonica, San Vincenzo, Giglio Castello 470m) -> Dipoli reali mattutini & pomeridiani
def load_lamma_basic(fn, pref):
    d = pd.read_csv(os.path.join(DATA_DIR, "LAMMA", fn), na_values=[-999, "-999", -999.0])
    d["dt"] = pd.to_datetime(d.iloc[:, 0], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    d = d.dropna(subset=["dt"]).drop_duplicates("dt")
    d[f"T_{pref}"] = pd.to_numeric(d.iloc[:, 1], errors="coerce")
    d[f"P_{pref}"] = pd.to_numeric(d.iloc[:, 4], errors="coerce")
    d[f"ws_{pref}"] = pd.to_numeric(d.iloc[:, 5], errors="coerce") * 1.94384
    d[f"wd_{pref}"] = pd.to_numeric(d.iloc[:, 6], errors="coerce")
    d["date"] = d["dt"].dt.strftime("%Y-%m-%d")
    d["hour"] = d["dt"].dt.hour
    return d

st_vada_hr = sub_l.groupby(["date", sub_l["dt"].dt.hour])[["P", "T", "ws", "gust"]].mean().reset_index().rename(columns={"dt": "hour", "P": "P_vada", "T": "T_vada"})
for fn, pref in [("PIANOSA_(LAMMA).csv", "pian"), ("FOLLONICA_(LAMMA).csv", "foll"), ("GIGLIO_PORTO.csv", "gpor"), ("GIGLIO_CASTELLO.csv", "gcas")]:
    sd = load_lamma_basic(fn, pref)
    sh = sd.groupby(["date", "hour"])[[f"T_{pref}", f"P_{pref}", f"ws_{pref}"]].mean().reset_index()
    st_vada_hr = pd.merge(st_vada_hr, sh, on=["date", "hour"], how="left")

st_vada_hr["dP_real_Pian_Foll"] = (st_vada_hr["P_pian"] - st_vada_hr["P_foll"]) - (st_vada_hr["P_pian"] - st_vada_hr["P_foll"]).median()
st_vada_hr["dP_real_Vada_Foll"] = (st_vada_hr["P_vada"] - st_vada_hr["P_foll"]) - (st_vada_hr["P_vada"] - st_vada_hr["P_foll"]).median()
st_vada_hr["lapse_real_giglio"] = st_vada_hr["T_gpor"] - st_vada_hr["T_gcas"]

ST_COLS = ["dP_real_Pian_Foll", "dP_real_Vada_Foll", "lapse_real_giglio", "ws_pian", "ws_gcas"]
st_am = st_vada_hr[st_vada_hr["hour"].between(8, 11)].groupby("date")[ST_COLS].mean().add_suffix("_am").reset_index()
st_pm = st_vada_hr[st_vada_hr["hour"].between(12, 17)].groupby("date")[ST_COLS].mean().add_suffix("_pm").reset_index()

# C) Concentrici 89 punti + NWP 925/850 Ensemble (2024–2026)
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

# Calcolo Ensemble 925/850 + Dipoli Concentrici + Baseline AROME 10m Gust/WS
r4_dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
u9 = np.nanmean(np.column_stack([-conc[f"ws_925hPa__R4_20km_{d}"] * np.sin(np.deg2rad(conc[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
v9 = np.nanmean(np.column_stack([-conc[f"ws_925hPa__R4_20km_{d}"] * np.cos(np.deg2rad(conc[f"wd_925hPa__R4_20km_{d}"])) for d in r4_dirs]), axis=1)
ws9_ar = np.nanmean(np.column_stack([conc[f"ws_925hPa__R4_20km_{d}"] for d in r4_dirs]), axis=1)
ws9_ic = conc["ICON_ws_925hPa__R0_0km_C"].values
u9_ic = -ws9_ic * np.sin(np.deg2rad(conc["ICON_wd_925hPa__R0_0km_C"].values))
v9_ic = -ws9_ic * np.cos(np.deg2rad(conc["ICON_wd_925hPa__R0_0km_C"].values))
wd9_ens = (np.rad2deg(np.arctan2(-(0.5*u9 + 0.5*u9_ic), -(0.5*v9 + 0.5*v9_ic))) + 360.0) % 360.0

conc["nwp_ens_ws925"] = 0.5 * ws9_ar + 0.5 * ws9_ic
conc["nwp_ens_wnw925"] = conc["nwp_ens_ws925"] * np.cos(np.deg2rad(wd9_ens - 300.0))
conc["nwp_ens_cross30_925"] = conc["nwp_ens_ws925"] * np.sin(np.deg2rad(wd9_ens - 300.0))
conc["nwp_ens_lapse_925_850"] = 0.5 * (conc["t_925hPa__R0_0km_C"] - conc["t_850hPa__R0_0km_C"]) + 0.5 * (conc["ICON_t_925hPa__R0_0km_C"] - conc["ICON_t_850hPa__R0_0km_C"])

# Dipoli barici e termici concentrici (pomeriggio 12-17 e variazione mattina->pomeriggio)
conc["dP_R6_NW_SE"] = conc["pmsl__R6_70km_NW"] - conc["pmsl__R6_70km_SE"]
conc["dP_R5_NNW_SSE"] = conc["pmsl__R5_40km_NNW"] - conc["pmsl__R5_40km_SSE"]
conc["dP_R4_NNW_SSE"] = conc["pmsl__R4_20km_NNW"] - conc["pmsl__R4_20km_SSE"]
conc["dP_Pull_Follonica_R6"] = conc["pmsl__R0_0km_C"] - conc["pmsl__R6_70km_SE"]
conc["dP_R6_W_E"] = conc["pmsl__R6_70km_W"] - conc["pmsl__R6_70km_E"]
conc["dT_R4_E_W"] = conc["t2m__R4_20km_E"] - conc["t2m__R4_20km_W"]
conc["dT_R5_SE_NW"] = conc["t2m__R5_40km_SE"] - conc["t2m__R5_40km_NW"]
conc["ws100_R2_NW"] = conc["ws100__R2_5km_NW"]
conc["ar25_gust10_R0"] = conc["gust10__R0_0km_C"]
conc["ar25_ws10_R0"] = conc["ws10__R0_0km_C"]
conc["ar25_nw_comp10"] = conc["ws10__R0_0km_C"] * np.cos(np.deg2rad(conc["wd10__R0_0km_C"] - 300.0))
conc["ar25_cape_R4_E"] = conc["cape__R4_20km_E"]
conc["icon_gust10_R0"] = conc["ICON_gust10__R0_0km_C"]
conc["icon_ws10_R0"] = conc["ICON_ws10__R0_0km_C"]

CONC_COLS = [
    "nwp_ens_ws925", "nwp_ens_wnw925", "nwp_ens_cross30_925", "nwp_ens_lapse_925_850",
    "dP_R6_NW_SE", "dP_R5_NNW_SSE", "dP_R4_NNW_SSE", "dP_Pull_Follonica_R6", "dP_R6_W_E",
    "dT_R4_E_W", "dT_R5_SE_NW", "ws100_R2_NW", "ar25_cape_R4_E",
    "ar25_gust10_R0", "ar25_ws10_R0", "ar25_nw_comp10", "icon_gust10_R0", "icon_ws10_R0"
]

conc_pm_mean = conc[conc["hour"].between(12, 17)].groupby("date")[CONC_COLS].mean().add_suffix("_pm").reset_index()
conc_pm_max = conc[conc["hour"].between(12, 18)].groupby("date")[["ar25_gust10_R0", "icon_gust10_R0", "ws100_R2_NW", "dP_R6_NW_SE", "dP_Pull_Follonica_R6", "nwp_ens_lapse_925_850"]].max().add_suffix("_max").reset_index()
conc_am_mean = conc[conc["hour"].between(8, 11)].groupby("date")[["dP_R6_NW_SE", "dP_Pull_Follonica_R6", "nwp_ens_ws925", "nwp_ens_wnw925", "nwp_ens_cross30_925", "nwp_ens_lapse_925_850"]].mean().add_suffix("_am").reset_index()

# Anche l'ora prevista da AROME 10m per lo sfondamento (wd 250-340 & ws >= 7) e per raffica >= 16 kn
ar_time_rows = []
for dt_s, g in conc[conc["hour"].between(11, 19)].groupby("date"):
    g = g.sort_values("hour")
    nw_m = g["wd10__R0_0km_C"].between(*NW_SECTOR) & (g["ws10__R0_0km_C"] >= 7.0)
    g16_m = g["wd10__R0_0km_C"].between(*NW_SECTOR) & (g["gust10__R0_0km_C"] >= 16.0)
    ar_time_rows.append({
        "date": dt_s,
        "ar25_ora_sfond": float(g.loc[nw_m, "hour"].iloc[0]) if nw_m.any() else np.nan,
        "ar25_ora_g16": float(g.loc[g16_m, "hour"].iloc[0]) if g16_m.any() else np.nan,
    })
ar_time_df = pd.DataFrame(ar_time_rows)

# Master unificato
master = days_df.copy()
for extra in [era_pm, era_am, st_am, st_pm, conc_pm_mean, conc_pm_max, conc_am_mean, ar_time_df]:
    master = pd.merge(master, extra, on="date", how="left")

# Helper per ranking ROC-AUC su target binario (zero-bias su tutte le feature fisiche)
def rank_binary_determinants(sub_df, target_col, feat_list, top_n=14):
    rows = []
    y = sub_df[target_col].values
    if len(np.unique(y)) < 2:
        return pd.DataFrame()
    for f in feat_list:
        if f not in sub_df.columns:
            continue
        x = sub_df[f].values
        ok = np.isfinite(x) & np.isfinite(y)
        if np.sum(ok) < 25 or len(np.unique(y[ok])) < 2:
            continue
        auc_raw = roc_auc_score(y[ok], x[ok])
        auc = max(auc_raw, 1.0 - auc_raw)
        sign = "+" if auc_raw >= 0.5 else "-"
        m1 = float(np.mean(x[ok & (y == 1)]))
        m0 = float(np.mean(x[ok & (y == 0)]))
        rows.append({
            "Determinante": f,
            "ROC_AUC": round(float(auc), 3),
            "Direzione": sign,
            "Media_SI": round(m1, 2),
            "Media_NO": round(m0, 2),
            "N": int(np.sum(ok)),
        })
    return pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).head(top_n).reset_index(drop=True)

ALL_PHYS_FEATS_22_26 = [c + "_pm" for c in ERA_COLS] + [c + "_am" for c in ERA_COLS] + [c + "_am" for c in ST_COLS] + [c + "_pm" for c in ST_COLS] + ["am_ws_mean", "am_gust_spread", "am_rad_mean", "am_rh_drop", "am_p_drop"]
ALL_CONC_FEATS_24_26 = [c + "_pm" for c in CONC_COLS] + ["ar25_gust10_R0_max", "icon_gust10_R0_max", "ws100_R2_NW_max", "dP_R6_NW_SE_max", "dP_Pull_Follonica_R6_max", "nwp_ens_lapse_925_850_max", "dP_R6_NW_SE_am", "dP_Pull_Follonica_R6_am", "nwp_ens_wnw925_am", "nwp_ens_cross30_925_am", "nwp_ens_lapse_925_850_am"]

# ==============================================================================
# REGIME A: INVERSIONE REPENTINA DA GRECALE (SFONDA SI/NO, ORA, INTENSITA')
# ==============================================================================
regA_all = master[master["is_regA"]].copy().reset_index(drop=True)
regA_24_26 = regA_all[regA_all["year"] >= 2024].copy().reset_index(drop=True)

log("## 1. REGIME A — Giorni con Grecale/Terra al Mattino (`08:00–11:45 >= 50%` terra, `>= 5 kn`)")
log(f"- **Campione 2022–2026 (Apr–Set):** **`{len(regA_all)}` giorni** -> **Sfonda Maestrale:** `{regA_all['sfondato'].sum()}` (`{regA_all['sfondato'].mean()*100:.1f}%`) | **Non sfonda:** `{(1-regA_all['sfondato']).sum()}` (`{(1-regA_all['sfondato']).mean()*100:.1f}%`).")
log(f"- **Campione 2024–2026 (con griglia 89 punti):** **`{len(regA_24_26)}` giorni** -> **Sfonda:** `{regA_24_26['sfondato'].sum()}` | **Non sfonda:** `{(1-regA_24_26['sfondato']).sum()}`.")
log("")
log("### 1A. Cosa decide se SFONDA o NON SFONDA? (Ranking ROC-AUC su `2022–2026` ERA5+LaMMA e su `2024–2026` Concentrici 89 punti)")
rk_A_era = rank_binary_determinants(regA_all, "sfondato", ALL_PHYS_FEATS_22_26, top_n=12)
rk_A_conc = rank_binary_determinants(regA_24_26, "sfondato", ALL_CONC_FEATS_24_26, top_n=12)
log("**Top Determinanti Fisici (`2022–2026`, ERA5 + Stazioni Reali):**")
log("```text")
log(rk_A_era.to_string(index=False))
log("```")
log("**Top Determinanti sui Cerchi Concentrici (`2024–2026`, 89 punti Open-Meteo):**")
log("```text")
log(rk_A_conc.to_string(index=False))
log("```")

# Ora di sfondamento nei giorni in cui sfonda
regA_sf = regA_24_26[regA_24_26["sfondato"] == 1].copy()
ora_rows_A = []
for f in ["am_ws_mean", "era_wnw925_am", "era_cross30_925_am", "dP_R6_NW_SE_am", "dP_Pull_Follonica_R6_am", "dT_R4_E_W_pm", "nwp_ens_lapse_925_850_pm", "ar25_ora_sfond"]:
    ok = regA_sf[f].notna() & regA_sf["ora_sfond"].notna()
    if ok.sum() >= 15:
        rho, _ = spearmanr(regA_sf.loc[ok, f], regA_sf.loc[ok, "ora_sfond"])
        ora_rows_A.append({"Variabile": f, "Spearman_con_Ora_Sfondamento": round(float(rho), 3), "N": int(ok.sum())})
log("### 1B. Quando SFONDA: cosa decide l'ORA dello sfondamento (più presto vs più tardi) e l'INTENSITÀ (raffica >=16 kn per 1h)?")
log("```text")
log(pd.DataFrame(ora_rows_A).sort_values("Spearman_con_Ora_Sfondamento", key=abs, ascending=False).to_string(index=False))
log("```")
if regA_sf["ar25_ora_sfond"].notna().sum() >= 10:
    ok_t = regA_sf["ar25_ora_sfond"].notna() & regA_sf["ora_sfond"].notna()
    mae_min_A = float(np.mean(np.abs(regA_sf.loc[ok_t, "ar25_ora_sfond"] - regA_sf.loc[ok_t, "ora_sfond"])) * 60.0)
    log(f"- Errore medio dell'ora di sfondamento prevista da AROME 10m: **`{mae_min_A:.0f} minuti`** (su `{ok_t.sum()}` giorni).")
rk_A_int = rank_binary_determinants(regA_all[regA_all["sfondato"] == 1], "hit16", ALL_PHYS_FEATS_22_26, top_n=8)
log("**Una volta sfondato, cosa decide se fa Raffica `>= 16 kn` per 1 ora (`2022–2026`, `N=" + str(int(regA_all['sfondato'].sum())) + "`):**")
log("```text")
log(rk_A_int.to_string(index=False))
log("```")
log("")

# ==============================================================================
# REGIME B: SENZA INVERSIONE DA GRECALE (RAFFICA >= 16 KN PER 1 ORA CONSECUTIVA)
# ==============================================================================
regB_all = master[~master["is_regA"]].copy().reset_index(drop=True)
regB_24_26 = regB_all[regB_all["year"] >= 2024].copy().reset_index(drop=True)

log("## 2. REGIME B — Giorni SENZA Inversione da Grecale (`Raffica >= 16 kn` per `>= 1 ora` consecutiva)")
log(f"- **Campione 2022–2026 (Apr–Set):** **`{len(regB_all)}` giorni** -> **Raggiunge `>=16 kn` per 1h:** `{regB_all['hit16'].sum()}` (`{regB_all['hit16'].mean()*100:.1f}%`).")
log(f"- **Campione 2024–2026 (con griglia 89 punti):** **`{len(regB_24_26)}` giorni** -> **Raggiunge `>=16 kn` per 1h:** `{regB_24_26['hit16'].sum()}` (`{regB_24_26['hit16'].mean()*100:.1f}%`).")
log("")
rk_B_era = rank_binary_determinants(regB_all, "hit16", ALL_PHYS_FEATS_22_26, top_n=12)
rk_B_conc = rank_binary_determinants(regB_24_26, "hit16", ALL_CONC_FEATS_24_26, top_n=12)
log("**Top Determinanti Fisici (`2022–2026`, ERA5 + Stazioni Reali):**")
log("```text")
log(rk_B_era.to_string(index=False))
log("```")
log("**Top Determinanti sui Cerchi Concentrici (`2024–2026`, 89 punti Open-Meteo):**")
log("```text")
log(rk_B_conc.to_string(index=False))
log("```")
log("")

# ==============================================================================
# REGIME B-CRESCENDO: "SALITO PIANO PIANO" (MAESTRALE < 10 KN RAFFICA PRIMA DELLE 12 -> >= 16 KN PER 1H)
# ==============================================================================
regC_all = master[master["is_crescendo"]].copy().reset_index(drop=True)
regC_24_26 = regC_all[regC_all["year"] >= 2024].copy().reset_index(drop=True)

log("## 3. REGIME B-CRESCENDO ('Salito Piano Piano': già Maestrale `09:00–11:45` con raffica `< 10 kn` -> esplode `>= 16 kn` per 1h?)")
log(f"- **Campione 2022–2026 (Apr–Set):** **`{len(regC_all)}` giorni** -> **Sale a raffica `>=16 kn` per 1h:** `{regC_all['hit16'].sum()}` (`{regC_all['hit16'].mean()*100:.1f}%`) | **Resta debole (`<16 kn`):** `{(1-regC_all['hit16']).sum()}`.")
log(f"- **Campione 2024–2026 (con griglia 89 punti):** **`{len(regC_24_26)}` giorni** -> **Sale a `>=16 kn` per 1h:** `{regC_24_26['hit16'].sum()}` (`{regC_24_26['hit16'].mean()*100:.1f}%`).")
log("")
rk_C_era = rank_binary_determinants(regC_all, "hit16", ALL_PHYS_FEATS_22_26, top_n=12)
rk_C_conc = rank_binary_determinants(regC_24_26, "hit16", ALL_CONC_FEATS_24_26, top_n=12)
log("**Top Determinanti Fisici nel Crescendo (`2022–2026`, ERA5 + Stazioni Reali):**")
log("```text")
log(rk_C_era.to_string(index=False))
log("```")
log("**Top Determinanti nel Crescendo sui Cerchi Concentrici (`2024–2026`, 89 punti Open-Meteo):**")
log("```text")
log(rk_C_conc.to_string(index=False))
log("```")
log("")

# ==============================================================================
# 4. TEST PREDITTIVO CIECO SUL 2026: AROME 10m SOLO vs DETERMINANTI 3D + CONCENTRICI
# ==============================================================================
log("## 4. Verifica Operativa Cieca sul 2026 (`Training 2024–2025 -> Test 2026`, ZERO Leakage)")

def eval_2026_classifier(df_sub, target_col, base_feats, engine_feats, label):
    tr = df_sub[df_sub["year"] < 2026].dropna(subset=[target_col]).copy()
    te = df_sub[df_sub["year"] == 2026].dropna(subset=[target_col]).copy()
    if len(te) < 10 or te[target_col].nunique() < 2 or tr[target_col].nunique() < 2:
        return None
    m_base = HistGradientBoostingClassifier(max_iter=120, max_depth=3, min_samples_leaf=10, learning_rate=0.05, random_state=42)
    m_base.fit(tr[base_feats].values, tr[target_col].values)
    p_base = m_base.predict_proba(te[base_feats].values)[:, 1]

    m_eng = HistGradientBoostingClassifier(max_iter=120, max_depth=3, min_samples_leaf=10, learning_rate=0.05, random_state=42)
    m_eng.fit(tr[base_feats + engine_feats].values, tr[target_col].values)
    p_eng = m_eng.predict_proba(te[base_feats + engine_feats].values)[:, 1]

    y_te = te[target_col].values
    return {
        "Regime_Target": label,
        "N_2026": len(te),
        "Positivi_2026": int(y_te.sum()),
        "AUC_Solo_AROME_ICON_10m": round(float(roc_auc_score(y_te, p_base)), 3),
        "AUC_Con_Motore_3D_Cerchi": round(float(roc_auc_score(y_te, p_eng)), 3),
        "Prec_Solo10m": round(float(precision_score(y_te, p_base >= 0.5, zero_division=0)), 2),
        "Rec_Solo10m": round(float(recall_score(y_te, p_base >= 0.5, zero_division=0)), 2),
        "Prec_Con3D": round(float(precision_score(y_te, p_eng >= 0.5, zero_division=0)), 2),
        "Rec_Con3D": round(float(recall_score(y_te, p_eng >= 0.5, zero_division=0)), 2),
    }

BASE_10M = ["ar25_gust10_R0_max", "ar25_ws10_R0_pm", "ar25_nw_comp10_pm", "icon_gust10_R0_max", "icon_ws10_R0_pm"]
ENG_3D = [
    "nwp_ens_ws925_pm", "nwp_ens_wnw925_pm", "nwp_ens_cross30_925_pm",
    "nwp_ens_lapse_925_850_pm", "nwp_ens_lapse_925_850_max",
    "dP_R6_NW_SE_pm", "dP_Pull_Follonica_R6_pm", "dP_R5_NNW_SSE_pm",
    "dT_R4_E_W_pm", "ws100_R2_NW_max"
]

eval_rows = []
for sub_d, tgt, lbl in [
    (regA_24_26, "sfondato", "Regime A: Grecale -> SFONDA Maestrale (Sì/No)"),
    (regB_24_26, "hit16",    "Regime B: No Grecale -> Raffica >=16kn per 1h (Sì/No)"),
    (regC_24_26, "hit16",    "Regime B-Crescendo: <10kn AM -> Raffica >=16kn 1h (Sì/No)"),
]:
    r = eval_2026_classifier(sub_d, tgt, BASE_10M, ENG_3D, lbl)
    if r:
        eval_rows.append(r)

log("```text")
log(pd.DataFrame(eval_rows).to_string(index=False))
log("```")
log("")

# ==============================================================================
# 5. REGOLE FISICHE SEMPLICI (ALBERI A PROFONDITA' 2) PER I 3 REGIMI
# ==============================================================================
log("## 5. Regole Fisiche Semplici (Soglie Dirette per Leggere la Giornata)")
for name, sub_d, tgt, feats in [
    ("Regime A — Sfonda sì/no (2022–2026)", regA_all, "sfondato", ["era_wnw925_pm", "era_cross30_925_pm", "dP_real_Pian_Foll_pm", "era_dT_NE_SW_pm", "am_ws_mean"]),
    ("Regime B-Crescendo — Da <10kn a >=16kn 1h (2022–2026)", regC_all, "hit16", ["era_ws925_pm", "era_cross30_925_pm", "era_lapse_925_850_pm", "era_blh_terra_pm", "dP_real_Pian_Foll_pm"]),
]:
    clean = sub_d.dropna(subset=feats + [tgt])
    if len(clean) >= 30:
        dt_c = DecisionTreeClassifier(max_depth=2, min_samples_leaf=12, random_state=42)
        dt_c.fit(clean[feats], clean[tgt])
        log(f"### {name} (`N = {len(clean)}`)")
        log("```text")
        log(export_text(dt_c, feature_names=feats, decimals=2))
        log("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")

# ==============================================================================
# 6. CRUSCOTTO GRAFICO 4 PANNELLI
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# 1. Regime A: Sfonda vs Non Sfonda (Top determinanti ROC-AUC)
topA = rk_A_conc.head(8).iloc[::-1]
axes[0, 0].barh(topA["Determinante"], topA["ROC_AUC"], color="#1f77b4", edgecolor="black")
axes[0, 0].set_xlim(0.5, 1.0)
axes[0, 0].set_title("1. Regime A (Grecale AM): Cosa decide se SFONDA (ROC-AUC)")
axes[0, 0].grid(alpha=0.3)

# 2. Regime B: Raffica >= 16 kn per 1h (Top determinanti ROC-AUC)
topB = rk_B_conc.head(8).iloc[::-1]
axes[0, 1].barh(topB["Determinante"], topB["ROC_AUC"], color="#2ca02c", edgecolor="black")
axes[0, 1].set_xlim(0.5, 1.0)
axes[0, 1].set_title("2. Regime B (No Grecale): Raffica >=16kn per 1h (ROC-AUC)")
axes[0, 1].grid(alpha=0.3)

# 3. Regime B-Crescendo (<10kn AM -> >=16kn per 1h)
topC = rk_C_conc.head(8).iloc[::-1]
axes[1, 0].barh(topC["Determinante"], topC["ROC_AUC"], color="#ff7f0e", edgecolor="black")
axes[1, 0].set_xlim(0.5, 1.0)
axes[1, 0].set_title("3. Regime B-Crescendo (<10kn AM -> >=16kn 1h): ROC-AUC")
axes[1, 0].grid(alpha=0.3)

# 4. Confronto Test Cieco 2026: Solo AROME/ICON 10m vs Motore 3D + Cerchi Concentrici
ev_df = pd.DataFrame(eval_rows)
x_p = np.arange(len(ev_df))
w = 0.35
axes[1, 1].bar(x_p - w/2, ev_df["AUC_Solo_AROME_ICON_10m"], width=w, color="gray", label="Solo AROME + ICON 10m")
axes[1, 1].bar(x_p + w/2, ev_df["AUC_Con_Motore_3D_Cerchi"], width=w, color="#d62728", label="Con Motore 3D + Cerchi Concentrici")
axes[1, 1].set_xticks(x_p)
axes[1, 1].set_xticklabels(["Regime A\n(Sfonda Sì/No)", "Regime B\n(>=16kn 1h)", "B-Crescendo\n(<10kn -> >=16kn)"], fontsize=9)
axes[1, 1].set_ylim(0.5, 1.05)
axes[1, 1].set_ylabel("ROC-AUC (Test Cieco 2026)")
axes[1, 1].set_title("4. Test Cieco 2026: Solo 10m vs Motore 3D + Cerchi")
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
plt.close()
print(f"\n[OK] Report salvato in: {REPORT_PATH}", flush=True)
print(f"[OK] Cruscotto salvato in: {PLOT_PATH}", flush=True)

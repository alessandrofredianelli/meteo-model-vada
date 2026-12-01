import os
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_ARTIFACT = os.path.join(BASE_DIR, "src", "maestrale_engine_artifacts.joblib")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(OUT_DIR, "report_simulazione_motore_maestrale_2026.md")

# ==============================================================================
# PARAMETRI ESPLICITI DEL MOTORE DEL MAESTRALE v1 (GEMINI.md Regola 4)
# ==============================================================================
MONTHS_TRAIN = (4, 9)            # Stagione Maestrale: Aprile - Settembre
NW_SECTOR = (250.0, 340.0)       # Settore Maestrale a Vada
LAND_SECTOR_HI = 350.0           # Settore Grecale/Terra: >=350° o <=130°
LAND_SECTOR_LO = 130.0
GUST_THR_KN = 16.0               # Soglia raffica: >= 16 kn per 1 ora consecutiva
MIN_CONSEC_SLOTS = 4             # 4 slot da 15 min = 1 ora consecutiva
AM_GRECALE_MIN_FRAC = 0.50       # >=50% della mattina (08:00-11:45) da terra
AM_GRECALE_MIN_WS = 5.0          # Vento medio mattutino >= 5 kn
CRESCENDO_AM_NW_FRAC = 0.50      # >=50% tra 09:00-11:45 già da Maestrale
CRESCENDO_AM_GUST_MAX = 10.0     # Raffica media 09:00-11:45 < 10 kn

SAMPLE_DAYS = [
    ("2026-05-02", "Campione 1 (Maestrale 20kn)"),
    ("2026-05-07", "Campione 2 (Termica 14kn)"),
    ("2026-05-08", "Campione 3 (Inversione Grecale 18kn)"),
    ("2026-05-17", "Campione 4 (Termica 15kn)"),
    ("2026-05-18", "Campione 5 (Termica 16kn)"),
    ("2026-06-22", "Campione 6 (Esplosivo 26kn)"),
    ("2026-07-31", "Campione 7 (Maestrale 22kn)"),
    ("2026-10-08", "Campione 8 (Autunnale 24kn)"),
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

# Coordinate esatte dei 15 nodi fisici usati dal Motore del Maestrale
META_PATH = os.path.join(GH_DIR, "vada_om_2024_H1", "grid_93_vada_metadata.csv")
meta_df = pd.read_csv(META_PATH)
SELECTED_NODE_IDS = [
    "R0_0km_C",
    "R2_5km_NW",
    "R4_20km_N", "R4_20km_NE", "R4_20km_E", "R4_20km_SE",
    "R4_20km_S", "R4_20km_SW", "R4_20km_W", "R4_20km_NW",
    "R4_20km_NNW", "R4_20km_SSE",
    "R5_40km_NNW", "R5_40km_SSE",
    "R6_70km_NW", "R6_70km_SE",
]
NODE_COORDS = {
    row["node_id"]: (float(row["lat"]), float(row["lon"]))
    for _, row in meta_df[meta_df["node_id"].isin(SELECTED_NODE_IDS)].iterrows()
}

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Modulo Motore del Maestrale v1 — Export & Simulazione Cieca 2026")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`).")
log("- **Anti-leakage:** tutti i classificatori e i predittori di orario sono addestrati **esclusivamente sul `2024–2025`** (Aprile–Settembre); simulazione cieca completa sul **`2026`**.")
log(f"- **Nodi spaziali impiegati:** `{len(SELECTED_NODE_IDS)}` punti chiave (`R0 Vada`, `R2 5km NW`, `Anello R4 20km`, `Dipoli R4/R5 NNW–SSE`, `Dipolo R6 70km NW–SE`).")
log("")

# 1. Load Vada 15m (2024-2026)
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

sub_l = lamma[lamma["year"] >= 2024].copy()

day_rows = []
for dt_s, g in sub_l.groupby("date"):
    am = g[g["hr"].between(8.0, 11.75)]
    am11 = g[g["hr"].between(10.5, 11.75)]
    am_late = g[g["hr"].between(9.0, 11.75)]
    pm = g[g["hr"].between(12.0, 19.75)]
    if len(am) < 8 or len(pm) < 16:
        continue

    am_land_frac = float(((am["wd"] >= LAND_SECTOR_HI) | (am["wd"] <= LAND_SECTOR_LO)).mean())
    am_ws_mean = float(am["ws"].mean())
    am_ws_11h = float(am11["ws"].mean()) if len(am11) else am_ws_mean
    am_gust_11h = float(am11["gust"].mean()) if len(am11) else float(am["gust"].mean())
    am_gust_spread = float((am["gust"] - am["ws"]).mean())
    am_rad_mean = float(am["rad"].mean())
    am_late_nw_frac = float(am_late["wd"].between(*NW_SECTOR).mean()) if len(am_late) >= 4 else 0.0
    am_late_gust_mean = float(am_late["gust"].mean()) if len(am_late) >= 4 else np.nan

    is_regA = (am_land_frac >= AM_GRECALE_MIN_FRAC) and (am_ws_mean >= AM_GRECALE_MIN_WS)
    is_crescendo = (not is_regA) and (am_late_nw_frac >= CRESCENDO_AM_NW_FRAC) and (am_late_gust_mean < CRESCENDO_AM_GUST_MAX)

    pm_nw = pm["wd"].between(*NW_SECTOR) & (pm["ws"] >= 7.0)
    r4_nw = pm_nw.rolling(MIN_CONSEC_SLOTS, min_periods=MIN_CONSEC_SLOTS).sum()
    sfondato = int((r4_nw >= MIN_CONSEC_SLOTS).any())
    ora_sfond = float(pm.loc[r4_nw >= MIN_CONSEC_SLOTS, "hr"].iloc[0] - 0.75) if sfondato else np.nan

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
        "am_ws_mean": am_ws_mean, "am_ws_11h": am_ws_11h, "am_gust_11h": am_gust_11h,
        "am_gust_spread": am_gust_spread, "am_rad_mean": am_rad_mean,
        "sfondato": sfondato, "ora_sfond": ora_sfond,
        "hit16": hit16, "ora_hit16": ora_hit16, "durata16_h": durata16_h,
        "max_ws_nw": max_ws_nw, "max_gust_nw": max_gust_nw,
    })

days_df = pd.DataFrame(day_rows)

# 2. Load Concentric + ERA5 Corners (AROME + ICON)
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

# Calcolo grandezze fisiche orarie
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
conc["wd100_R2_NW"] = conc["wd100__R2_5km_NW"]
conc["nw100_R2_NW"] = conc["ws100_R2_NW"] * np.cos(np.deg2rad(conc["wd100_R2_NW"] - 300.0))
conc["ar25_nw_comp10"] = conc["ws10__R0_0km_C"] * np.cos(np.deg2rad(conc["wd10__R0_0km_C"] - 300.0))

def first_hr(g, mask, default=np.nan):
    return float(g.loc[mask, "hour"].iloc[0]) if mask.any() else default

feat_rows = []
for dt_s, g in conc[conc["hour"].between(8, 19)].groupby("date"):
    g = g.sort_values("hour")
    g_am = g[g["hour"].between(8, 11)]
    g_pm = g[g["hour"].between(12, 17)]
    g_day = g[g["hour"].between(11, 19)]
    if len(g_pm) < 4:
        continue

    feat_rows.append({
        "date": dt_s,
        # Base 10m AROME & ICON
        "ar25_gust10_max": float(g_day["gust10__R0_0km_C"].max()),
        "ar25_ws10_pm": float(g_pm["ws10__R0_0km_C"].mean()),
        "ar25_nw_comp10_pm": float(g_pm["ar25_nw_comp10"].mean()),
        "icon_gust10_max": float(g_day["ICON_gust10__R0_0km_C"].max()) if g_day["ICON_gust10__R0_0km_C"].notna().any() else np.nan,
        "icon_ws10_pm": float(g_pm["ICON_ws10__R0_0km_C"].mean()) if g_pm["ICON_ws10__R0_0km_C"].notna().any() else np.nan,
        # Motore 3D (925/850 Ensemble)
        "ens_ws925_am": float(g_am["ens_ws925"].mean()),
        "ens_wnw925_am": float(g_am["ens_wnw925"].mean()),
        "ens_cross30_am": float(g_am["ens_cross30_925"].mean()),
        "ens_ws925_pm": float(g_pm["ens_ws925"].mean()),
        "ens_wnw925_pm": float(g_pm["ens_wnw925"].mean()),
        "ens_cross30_pm": float(g_pm["ens_cross30_925"].mean()),
        "ens_lapse_pm": float(g_pm["ens_lapse_925_850"].mean()),
        "ens_lapse_max": float(g_day["ens_lapse_925_850"].max()),
        # Dipoli Concentrici + 100m al largo
        "dP_R4_NNW_SSE_pm": float(g_pm["dP_R4_NNW_SSE"].mean()),
        "dP_R5_NNW_SSE_pm": float(g_pm["dP_R5_NNW_SSE"].mean()),
        "dP_R6_NW_SE_pm": float(g_pm["dP_R6_NW_SE"].mean()),
        "dP_Pull_Follonica_R6_pm": float(g_pm["dP_Pull_Follonica_R6"].mean()),
        "dT_R4_E_W_pm": float(g_pm["dT_R4_E_W"].mean()),
        "ws100_R2_NW_pm": float(g_pm["ws100_R2_NW"].mean()),
        "ws100_R2_NW_max": float(g_day["ws100_R2_NW"].max()),
        # Timing features
        "ar_ora_sf": first_hr(g_day, g_day["wd10__R0_0km_C"].between(*NW_SECTOR) & (g_day["ws10__R0_0km_C"] >= 7.0)),
        "ic_ora_sf": first_hr(g_day, g_day["ICON_wd10__R0_0km_C"].between(*NW_SECTOR) & (g_day["ICON_ws10__R0_0km_C"] >= 7.0)),
        "ar_ora_g16": first_hr(g_day, g_day["wd10__R0_0km_C"].between(*NW_SECTOR) & (g_day["gust10__R0_0km_C"] >= 16.0)),
        "ic_ora_g16": first_hr(g_day, g_day["ICON_wd10__R0_0km_C"].between(*NW_SECTOR) & (g_day["ICON_gust10__R0_0km_C"] >= 16.0)),
        "ora_nw100_8": first_hr(g_day, g_day["nw100_R2_NW"] >= 8.0, 18.0),
        "ora_nw100_12": first_hr(g_day, g_day["nw100_R2_NW"] >= 12.0, 18.0),
        "ora_ws100_14": first_hr(g_day, g_day["wd100_R2_NW"].between(*NW_SECTOR) & (g_day["ws100_R2_NW"] >= 14.0), 18.0),
        "ora_lapse_55": first_hr(g, g["ens_lapse_925_850"] >= 5.5, 18.0),
        "ora_dp_r4_pos": first_hr(g, g["dP_R4_NNW_SSE"] >= 0.10, 18.0),
        "ora_dp_r6_05": first_hr(g, g["dP_R6_NW_SE"] >= 0.50, 18.0),
        "ora_dt_r4_25": first_hr(g, g["dT_R4_E_W"] >= 2.5, 18.0),
        "ora_ar_ws10_peak": float(g_day.loc[g_day["ws10__R0_0km_C"].idxmax(), "hour"]) if g_day["ws10__R0_0km_C"].notna().any() else 15.0,
    })

f_df = pd.DataFrame(feat_rows)
m = pd.merge(days_df, f_df, on="date", how="inner").sort_values("date").reset_index(drop=True)

# Feature sets
CLF_FEATS = [
    "ar25_gust10_max", "ar25_ws10_pm", "ar25_nw_comp10_pm", "icon_gust10_max", "icon_ws10_pm",
    "ens_ws925_pm", "ens_wnw925_pm", "ens_cross30_pm", "ens_lapse_pm", "ens_lapse_max",
    "dP_R6_NW_SE_pm", "dP_Pull_Follonica_R6_pm", "dP_R5_NNW_SSE_pm", "dP_R4_NNW_SSE_pm",
    "dT_R4_E_W_pm", "ws100_R2_NW_pm", "ws100_R2_NW_max"
]

TIME_FEATS_A = [
    "ar_ora_sf", "ic_ora_sf", "ora_nw100_8", "ora_dp_r4_pos", "ora_dt_r4_25",
    "am_ws_mean", "am_ws_11h", "am_rad_mean", "ens_ws925_am", "ens_wnw925_am", "dT_R4_E_W_pm"
]

TIME_FEATS_B = [
    "ar_ora_g16", "ic_ora_g16", "ora_nw100_12", "ora_ws100_14", "ora_lapse_55",
    "ora_dp_r4_pos", "ora_dp_r6_05", "ora_ar_ws10_peak",
    "am_ws_11h", "am_gust_11h", "am_gust_spread",
    "ens_cross30_am", "ens_lapse_pm", "dP_R4_NNW_SSE_pm", "ws100_R2_NW_pm"
]

# 3. ADDESTRAMENTO RIGOROSO SOLO SU < 2026 (APRILE-SETTEMBRE 2024-2025)
tr_all = m[(m["year"] < 2026) & m["month"].between(*MONTHS_TRAIN)].copy()

def fit_clf(df_sub, target_col):
    mdl = HistGradientBoostingClassifier(max_iter=120, max_depth=3, min_samples_leaf=10, learning_rate=0.05, random_state=42)
    mdl.fit(df_sub[CLF_FEATS].values, df_sub[target_col].values)
    return mdl

def fit_timing(df_sub, target_col, feats):
    sub = df_sub[df_sub[target_col].notna()].copy()
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=15.0))
    rf = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=200, max_depth=3, min_samples_leaf=5, random_state=42))
    ridge.fit(sub[feats].values, sub[target_col].values)
    rf.fit(sub[feats].values, sub[target_col].values)
    return {"ridge": ridge, "rf": rf, "median": float(sub[target_col].median())}

# Classificatori dedicati per i 3 regimi
clf_A_sfond   = fit_clf(tr_all[tr_all["is_regA"]], "sfondato")
clf_A_gust16  = fit_clf(tr_all[tr_all["is_regA"]], "hit16")
clf_B_gust16  = fit_clf(tr_all[~tr_all["is_regA"]], "hit16")
clf_C_gust16  = fit_clf(tr_all[tr_all["is_crescendo"]], "hit16")

# Predittori di orario
tim_A_sfond = fit_timing(tr_all[tr_all["is_regA"]], "ora_sfond", TIME_FEATS_A)
tim_B_gust16 = fit_timing(tr_all[~tr_all["is_regA"]], "ora_hit16", TIME_FEATS_B)

artifacts = {
    "version": "maestrale_engine_v1",
    "node_coords": NODE_COORDS,
    "selected_node_ids": SELECTED_NODE_IDS,
    "clf_features": CLF_FEATS,
    "time_features_A": TIME_FEATS_A,
    "time_features_B": TIME_FEATS_B,
    "models": {
        "clf_A_sfond": clf_A_sfond,
        "clf_A_gust16": clf_A_gust16,
        "clf_B_gust16": clf_B_gust16,
        "clf_C_gust16": clf_C_gust16,
        "tim_A_sfond": tim_A_sfond,
        "tim_B_gust16": tim_B_gust16,
    },
    "thresholds": {
        "gust_thr_kn": GUST_THR_KN,
        "min_consec_slots": MIN_CONSEC_SLOTS,
        "am_grecale_min_frac": AM_GRECALE_MIN_FRAC,
        "am_grecale_min_ws": AM_GRECALE_MIN_WS,
        "crescendo_am_nw_frac": CRESCENDO_AM_NW_FRAC,
        "crescendo_am_gust_max": CRESCENDO_AM_GUST_MAX,
    },
}
joblib.dump(artifacts, OUT_ARTIFACT, compress=3)
print(f"[OK] Esportato artifact Motore del Maestrale v1 ({os.path.getsize(OUT_ARTIFACT)/1024:.1f} KB): {OUT_ARTIFACT}", flush=True)

# ==============================================================================
# 4. SIMULAZIONE CIECA SUL 2026 (GIORNI CAMPIONE + 16 GIORNATE GIUGNO + REGIME A)
# ==============================================================================
def fmt_hhmm(h_val):
    if pd.isna(h_val):
        return "-"
    hh = int(np.floor(h_val))
    mm = int(round((h_val - hh) * 60))
    if mm == 60:
        hh += 1
        mm = 0
    return f"{hh:02d}:{mm:02d}"

def predict_row(r):
    x_clf = np.array([[r[c] for c in CLF_FEATS]], dtype=float)
    if r["is_regA"]:
        reg_lbl = "A: Grecale AM"
        p_sf = float(clf_A_sfond.predict_proba(x_clf)[0, 1])
        p_g16 = float(clf_A_gust16.predict_proba(x_clf)[0, 1])
        x_t = np.array([[r[c] for c in TIME_FEATS_A]], dtype=float)
        ora_pred = float(np.clip(0.5 * tim_A_sfond["ridge"].predict(x_t)[0] + 0.5 * tim_A_sfond["rf"].predict(x_t)[0], 11.5, 18.0))
        ora_real = r["ora_sfond"] if r["sfondato"] else np.nan
        verdict = "SFONDA FORTE (>=16kn)" if (p_sf >= 0.50 and p_g16 >= 0.45) else ("SFONDA DEBOLE" if p_sf >= 0.50 else "NON SFONDA")
    elif r["is_crescendo"]:
        reg_lbl = "B-Crescendo (<10kn)"
        p_sf = np.nan
        # Blend 70% Crescendo + 30% Regime B generale per stabilità
        p_g16 = 0.70 * float(clf_C_gust16.predict_proba(x_clf)[0, 1]) + 0.30 * float(clf_B_gust16.predict_proba(x_clf)[0, 1])
        x_t = np.array([[r[c] for c in TIME_FEATS_B]], dtype=float)
        ora_pred = float(np.clip(0.5 * tim_B_gust16["ridge"].predict(x_t)[0] + 0.5 * tim_B_gust16["rf"].predict(x_t)[0], 11.0, 18.0))
        ora_real = r["ora_hit16"] if r["hit16"] else np.nan
        verdict = "ESPLODE >=16kn" if p_g16 >= 0.50 else ("BORDERLINE" if p_g16 >= 0.35 else "RESTA DEBOLE")
    else:
        reg_lbl = "B: Standard"
        p_sf = np.nan
        p_g16 = float(clf_B_gust16.predict_proba(x_clf)[0, 1])
        x_t = np.array([[r[c] for c in TIME_FEATS_B]], dtype=float)
        ora_pred = float(np.clip(0.5 * tim_B_gust16["ridge"].predict(x_t)[0] + 0.5 * tim_B_gust16["rf"].predict(x_t)[0], 11.0, 18.0))
        ora_real = r["ora_hit16"] if r["hit16"] else np.nan
        verdict = "SI >=16kn (1h)" if p_g16 >= 0.50 else ("BORDERLINE" if p_g16 >= 0.35 else "NO (<16kn)")

    return {
        "Regime": reg_lbl,
        "P_Sfonda": f"{int(round(p_sf*100))}%" if pd.notna(p_sf) else "-",
        "P_Gust16_1h": f"{int(round(p_g16*100))}%",
        "Verdetto_Motore": verdict,
        "Ora_Pred": fmt_hhmm(ora_pred) if (p_g16 >= 0.35 or (pd.notna(p_sf) and p_sf >= 0.50)) else "-",
        "Ora_Reale": fmt_hhmm(ora_real),
        "Esito_Reale": f"SI ({r['max_gust_nw']:.0f}kn, {r['durata16_h']:.1f}h)" if r["hit16"] else (f"Sfonda <16 ({r['max_gust_nw']:.0f}kn)" if (r["is_regA"] and r["sfondato"]) else f"NO (max {r['max_gust_nw']:.0f}kn)"),
        "Cross30_925": round(float(r["ens_cross30_pm"]), 1),
        "Lapse_925_850": round(float(r["ens_lapse_pm"]), 1),
        "dP_R4_NNW_SSE": round(float(r["dP_R4_NNW_SSE_pm"]), 2),
    }

m26 = m[m["year"] == 2026].copy().reset_index(drop=True)

# 4A. Simulazione sugli 8 Giorni Campione 2026
s_rows = []
for dt_s, lbl in SAMPLE_DAYS:
    sub = m26[m26["date"] == dt_s]
    if sub.empty:
        continue
    out = predict_row(sub.iloc[0])
    s_rows.append({"Data": dt_s, "Campione": lbl, **out})

log("## 1. Simulazione Cieca sugli 8 Giorni Campione 2026")
log("```text")
log(pd.DataFrame(s_rows).to_string(index=False))
log("```")
log("")

# 4B. Simulazione sulle 16 Giornate di Maestrale di Giugno 2026
j_rows = []
for dt_s, note in JUNE_MAESTRALE_DAYS:
    sub = m26[m26["date"] == dt_s]
    if sub.empty:
        continue
    out = predict_row(sub.iloc[0])
    j_rows.append({"Data": dt_s, "Nota_Utente": note[:22], **out})

log("## 2. Simulazione Cieca sulle 16 Giornate di Maestrale di Giugno 2026")
log("```text")
log(pd.DataFrame(j_rows).to_string(index=False))
log("```")
log("")

# 4C. Simulazione su TUTTI i giorni di Regime A (Grecale AM) del 2026 (Aprile-Settembre)
a_rows = []
for _, r in m26[m26["is_regA"] & m26["month"].between(4, 9)].iterrows():
    out = predict_row(r)
    a_rows.append({
        "Data": r["date"],
        "AM_Grec_kn": round(float(r["am_ws_mean"]), 1),
        "Sfonda_Reale": "SI" if r["sfondato"] else "NO",
        **out
    })

log(f"## 3. Simulazione Cieca su TUTTI i {len(a_rows)} Giorni di Regime A (Grecale AM) del 2026 (Aprile–Settembre)")
log("```text")
log(pd.DataFrame(a_rows).to_string(index=False))
log("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[OK] Report simulazione salvato in: {REPORT_PATH}", flush=True)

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
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(OUT_DIR, "report_nowcaster_v4_dual_branch.md")

# ==============================================================================
# PARAMETRI ESPLICITI NOWCASTER STAGE 2 v4 (DUAL-BRANCH 3D-DECOUPLED)
# ==============================================================================
HORIZONS_MIN = [60, 120, 180, 240, 300]  # +1h, +2h, +3h, +4h, +5h diretti (ora solare Etc/GMT-1)
GATE_W_MIN = 0.35
GATE_OBS_LO, GATE_OBS_HI = 2.0, 7.0      # discrepanza |obs - NWP| a t0 (kn)
GATE_DIV_LO, GATE_DIV_HI = 4.0, 10.0     # divergenza ws100_offshore_max(t_fut) - ws_AR25(t_fut) (kn)
GATE_LAPSE_MIN = 5.0                     # lapse 925-850 minimo (°C) per attivare gate divergenza 3D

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
JUNE_DATES = [d for d, _ in JUNE_MAESTRALE_DAYS]

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Validazione Cieca Nowcaster Stage 2 v4 (Dual-Branch 3D-Decoupled + Orizzonte Diretto +5h)")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), passo **15 minuti**.")
log("- **Anti-leakage:** addestramento esclusivamente sul **`2024–2025`**, validazione cieca sul **`2026`**.")
log(f"- **Parametri Gate Fisico Causale:** `w_min={GATE_W_MIN}`, `d_obs ∈ [{GATE_OBS_LO}, {GATE_OBS_HI}] kn`, `div_3d_10m ∈ [{GATE_DIV_LO}, {GATE_DIV_HI}] kn` (con `lapse_925_850 >= {GATE_LAPSE_MIN} °C`).")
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

# 2. Load 3D concentric + ICON upper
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

conc["wnw100_R2_NW"] = conc["ws100__R2_5km_NW"] * np.cos(np.deg2rad(conc["wd100__R2_5km_NW"] - 300.0))
conc["cross100_R2_NW"] = conc["ws100__R2_5km_NW"] * np.sin(np.deg2rad(conc["wd100__R2_5km_NW"] - 300.0))
conc["ws100_R0_C"] = conc["ws100__R0_0km_C"]
conc["wnw100_R0_C"] = conc["ws100__R0_0km_C"] * np.cos(np.deg2rad(conc["wd100__R0_0km_C"] - 300.0))
conc["ws100_R4_NW"] = conc["ws100__R4_20km_NW"]
conc["wnw100_R4_NW"] = conc["ws100__R4_20km_NW"] * np.cos(np.deg2rad(conc["wd100__R4_20km_NW"] - 300.0))
conc["ws100_R4_W"] = conc["ws100__R4_20km_W"]
conc["ws100_offshore_max"] = np.nanmax(
    np.column_stack([conc["ws100__R2_5km_NW"], conc["ws100__R4_20km_NW"], conc["ws100__R4_20km_W"]]), axis=1
)
conc["mix_100m"] = conc["ws100_offshore_max"] * np.clip(conc["ens_lapse_925_850"], 0.0, 10.0) / 6.0

ENGINE_3D_BASE = [
    "ens_ws925", "ens_wnw925", "ens_cross30_925", "ens_lapse_925_850",
    "dP_R4_NNW_SSE", "dP_R5_NNW_SSE", "dP_R6_NW_SE", "dP_Pull_Follonica_R6",
    "dT_R4_E_W", "ws100_R2_NW",
]
ENGINE_3D_EXTRA = [
    "wnw100_R2_NW", "cross100_R2_NW", "ws100_R0_C", "wnw100_R0_C",
    "ws100_R4_NW", "wnw100_R4_NW", "ws100_R4_W", "ws100_offshore_max", "mix_100m"
]

# 3. Load NWP standard + OOF Correttore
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
nwp = pd.merge(nwp, conc[["dt"] + ENGINE_3D_BASE + ENGINE_3D_EXTRA], on="dt", how="inner")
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

interp_cols = ["ws_corr", "ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25"] + ENGINE_3D_BASE + ENGINE_3D_EXTRA
nwp15 = nwp.set_index("dt")[interp_cols].resample("15min").interpolate("time", limit=4).reset_index()

df15 = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df15["date"] = df15["dt"].dt.strftime("%Y-%m-%d")
df15["year"] = df15["dt"].dt.year
df15["hour"] = df15["dt"].dt.hour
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
] + ENGINE_3D_BASE + ENGINE_3D_EXTRA
FUT_3D = ["T_AR25", "rad_AR25", "cld_AR25", "hour_float"] + ENGINE_3D_BASE + ENGINE_3D_EXTRA

ALL_T0 = list(dict.fromkeys(T0_STD + T0_3D))
ALL_FUT = list(dict.fromkeys(FUT_STD + FUT_3D))
FEATS_STD = T0_STD + [f"{c}_fut" for c in FUT_STD] + ["ramp_corr", "ramp_ws100", "ramp_dP_R4", "hour_float", "sin_doy", "cos_doy"]
FEATS_3D = T0_3D + [f"{c}_fut" for c in FUT_3D] + ["ramp_ws100", "ramp_wnw100", "ramp_ws100_off", "ramp_dP_R4", "ramp_dP_R6", "ramp_dT_R4", "hour_float", "sin_doy", "cos_doy"]

rng = np.random.RandomState(42)
global_rows = []
preds_by_h = {}

for h_min in HORIZONS_MIN:
    fut = df15[["dt", "date", "year", "hour", "ws_obs"] + ALL_FUT].copy()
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

    tr = m_df[m_df["year"] < 2026].copy().reset_index(drop=True)
    # 15% direction dropout augmentation (robustezza live)
    drop_dir = rng.rand(len(tr)) < 0.15
    tr.loc[drop_dir, ["u_obs", "v_obs", "wnw_obs", "cross30_obs", "is_nw_obs", "dwnw_1h", "dwnw_2h"]] = np.nan

    te = m_df[(m_df["year"] == 2026) & (m_df["hour"].between(8, 20))].copy().reset_index(drop=True)
    y_tr = tr["ws_obs_fut"].values - tr["ws_obs"].values
    sw_tr = np.where(tr["ws_obs_fut"].values >= 15.0, 1.5, 1.0)

    mdl_std = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=260, max_depth=5,
        learning_rate=0.04, min_samples_leaf=45, l2_regularization=2.0, random_state=42
    )
    mdl_std.fit(tr[FEATS_STD].values, y_tr, sample_weight=sw_tr)

    mdl_3d = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.50, max_iter=260, max_depth=5,
        learning_rate=0.04, min_samples_leaf=45, l2_regularization=2.0, random_state=42
    )
    mdl_3d.fit(tr[FEATS_3D].values, y_tr, sample_weight=sw_tr)

    p_std = np.clip(te["ws_obs"].values + mdl_std.predict(te[FEATS_STD].values), 0.0, None)
    p_3d = np.clip(te["ws_obs"].values + mdl_3d.predict(te[FEATS_3D].values), 0.0, None)

    # Gate 1: Observed discrepancy at t0 only
    d_obs = np.maximum(np.abs(te["res_ar25_t0"].values), np.abs(te["res_corr_t0"].values))
    w_obs = np.clip((d_obs - GATE_OBS_LO) / (GATE_OBS_HI - GATE_OBS_LO), 0.0, 1.0)
    w_g1 = np.maximum(GATE_W_MIN, w_obs)
    p_g1 = (1.0 - w_g1) * p_std + w_g1 * p_3d

    # Gate 2: Observed discrepancy + future 3D(100m offshore) vs AROME 10m divergence under unstable lapse
    div_3d = np.where(
        te["ens_lapse_925_850_fut"].values >= GATE_LAPSE_MIN,
        np.maximum(0.0, te["ws100_offshore_max_fut"].values - te["ws_AR25_fut"].values),
        0.0
    )
    w_div = np.clip((div_3d - GATE_DIV_LO) / (GATE_DIV_HI - GATE_DIV_LO), 0.0, 1.0)
    w_g2 = np.maximum(GATE_W_MIN, np.maximum(w_obs, w_div))
    p_g2 = (1.0 - w_g2) * p_std + w_g2 * p_3d

    # Baseline at +5h in v3 production was raw ws_corr_fut!
    p_v3_prod = te["ws_corr_fut"].values if h_min == 300 else p_std

    te["p_v3"] = p_v3_prod
    te["p_3d"] = p_3d
    te["p_g1"] = p_g1
    te["p_g2"] = p_g2
    te["w_g2"] = w_g2
    preds_by_h[h_min] = te[["dt_x", "date", "hour_float", "ws_obs", "ws_obs_fut", "p_v3", "p_3d", "p_g1", "p_g2", "w_g2"]].copy()

    y_te = te["ws_obs_fut"].values
    strong = y_te >= 15.0
    is_june = te["date"].isin(JUNE_DATES).values
    is_samp = te["date"].isin(SAMPLE_DAYS).values
    is_j3 = (te["date"] == "2026-07-03").values
    is_j3_post = is_j3 & (te["hour_float"].values >= 14.5)

    for lbl, arr in [("v3_prod", p_v3_prod), ("v4_GateObs", p_g1), ("v4_GateObsDiv3D", p_g2)]:
        err = arr - y_te
        ae = np.abs(err)
        global_rows.append({
            "h": f"+{h_min//60}h",
            "Modello": lbl,
            "MAE_All26": round(float(np.mean(ae)), 2),
            "MAE_Forti": round(float(np.mean(ae[strong])), 2),
            "Bias_Forti": round(float(np.mean(err[strong])), 2),
            "MAE_Jun16": round(float(np.mean(ae[is_june])), 2),
            "MAE_8Samp": round(float(np.mean(ae[is_samp])), 2),
            "MAE_Jul3": round(float(np.mean(ae[is_j3])), 2),
            "MAE_Jul3_post1430": round(float(np.mean(ae[is_j3_post])), 2),
        })

log("## 1. Confronto Globale 2026 Cieco (+1h .. +5h)")
log("```text")
log(pd.DataFrame(global_rows).to_string(index=False))
log("```")
log("")

# 2. 16 June Maestrale days (day-by-day)
j_rows = []
for d_str, nota in JUNE_MAESTRALE_DAYS:
    row = {"Data": d_str, "Nota": nota[:22]}
    for h_m, tag in [(60, "+1h"), (120, "+2h"), (180, "+3h")]:
        sub = preds_by_h[h_m]
        sd = sub[sub["date"] == d_str]
        row[f"v3_{tag}"] = round(float(np.mean(np.abs(sd["p_v3"] - sd["ws_obs_fut"]))), 2)
        row[f"v4_{tag}"] = round(float(np.mean(np.abs(sd["p_g2"] - sd["ws_obs_fut"]))), 2)
    j_rows.append(row)
j_df = pd.DataFrame(j_rows)
log("## 2. 16 Giornate Maestrale Giugno 2026 (`v3` vs `v4_GateObsDiv3D`)")
log("```text")
log(j_df.to_string(index=False))
log("```")
for tag in ["+1h", "+2h", "+3h"]:
    log(f"- **Media 16 Giugno ({tag}):** `v3 = {j_df[f'v3_{tag}'].mean():.2f} kn` -> **`v4 = {j_df[f'v4_{tag}'].mean():.2f} kn`**")
log("")

# 3. 8 Sample days + 03/07
s_rows = []
for d_str in SAMPLE_DAYS + ["2026-07-03"]:
    row = {"Data": d_str}
    sub1 = preds_by_h[60]
    sd1 = sub1[sub1["date"] == d_str]
    row["Obs_Max"] = round(float(sd1["ws_obs_fut"].max()), 1)
    row["v3_Max+1h"] = round(float(sd1["p_v3"].max()), 1)
    row["v4_Max+1h"] = round(float(sd1["p_g2"].max()), 1)
    for h_m, tag in [(60, "+1h"), (120, "+2h"), (180, "+3h"), (300, "+5h")]:
        sub = preds_by_h[h_m]
        sd = sub[sub["date"] == d_str]
        row[f"v3_{tag}"] = round(float(np.mean(np.abs(sd["p_v3"] - sd["ws_obs_fut"]))), 2)
        row[f"v4_{tag}"] = round(float(np.mean(np.abs(sd["p_g2"] - sd["ws_obs_fut"]))), 2)
    s_rows.append(row)
s_df = pd.DataFrame(s_rows)
log("## 3. 8 Giorni Campione + 03/07/2026 (`v3` vs `v4_GateObsDiv3D`)")
log("```text")
log(s_df.to_string(index=False))
log("```")
log("")

# 4. Dettaglio 03/07/2026 t0 = 14:00..17:00
d3_rows = []
for h_m in [60, 120, 180, 300]:
    sub = preds_by_h[h_m]
    sd = sub[(sub["date"] == "2026-07-03") & (sub["hour_float"].isin([14.0, 14.5, 15.0, 15.5, 16.0, 16.5, 17.0]))]
    for _, r in sd.iterrows():
        d3_rows.append({
            "h": f"+{h_m//60}h",
            "t0": r["dt_x"].strftime("%H:%M"),
            "obs_t0": round(r["ws_obs"], 1),
            "obs_fut": round(r["ws_obs_fut"], 1),
            "v3": round(r["p_v3"], 1),
            "v4_G1": round(r["p_g1"], 1),
            "v4_G2": round(r["p_g2"], 1),
            "w3d_G2": round(r["w_g2"], 2),
        })
log("## 4. Dettaglio 03/07/2026 (cambio regime 14:00–17:00)")
log("```text")
log(pd.DataFrame(d3_rows).to_string(index=False))
log("```")

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[OK] Report salvato in {REPORT_PATH}", flush=True)

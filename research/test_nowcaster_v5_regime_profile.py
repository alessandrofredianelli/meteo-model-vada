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
REPORT_PATH = os.path.join(OUT_DIR, "report_nowcaster_v5_regime_profile.md")

from src.maestrale_engine_live import (
    load_maestrale_engine_artifacts,
    run_maestrale_engine_inference,
    compute_3d_engine_hourly_features,
)

# ==============================================================================
# PARAMETRI ESPLICITI NOWCASTER STAGE 2 v5 (REGIME-CLOCK + DIRECT-LEVEL 3D)
# ==============================================================================
HORIZONS_MIN = [60, 120, 180, 240, 300]  # +1h..+5h (ora solare Etc/GMT-1)
GATE_PARAMS = {
    "w_min": 0.35,
    "obs_lo": 2.0,
    "obs_hi": 7.0,
    "div_lo": 4.0,
    "div_hi": 10.0,
    "lapse_min": 5.0,
    "rega_prob_min": 0.70,
    "rega_ws100_pm_min": 15.0,
    "rega_dt_min": -0.5,
    "rega_w": 0.90,
}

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

log("# Validazione Cieca Nowcaster Stage 2 v5 (Regime-Clock + Direct-Level 3D + Gate Raffinato)")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), passo **15 minuti**.")
log("- **Anti-leakage:** addestramento esclusivamente sul **`2024–2025`**, validazione cieca sul **`2026`**.")
log(f"- **Parametri Gate v5:** `{GATE_PARAMS}`")
log("")

# 1. Load Vada 15m + causal regime state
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
lamma["is_land_obs"] = np.where(lamma["dir_obs"].notna(), ((lamma["dir_obs"] >= 350.0) | (lamma["dir_obs"] <= 130.0)).astype(float), np.nan)
lamma["RH_obs"] = pd.to_numeric(lamma["Umidità_relativa_media_[%]"], errors="coerce")
lamma["P_obs"] = pd.to_numeric(lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
lamma["rad_obs"] = pd.to_numeric(lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"], errors="coerce") / 900.0
lamma["gust_spread_obs"] = lamma["gust_obs"] - lamma["ws_obs"]
lamma["date"] = lamma["dt"].dt.strftime("%Y-%m-%d")
lamma["hour_f"] = lamma["dt"].dt.hour + lamma["dt"].dt.minute / 60.0

def add_causal_obs_regime(g):
    g = g.sort_values("dt").copy()
    g["ws_max_today_obs"] = g["ws_obs"].cummax()
    g["ws_mean_1h_obs"] = g["ws_obs"].rolling(4, min_periods=1).mean()
    is_am = g["hour_f"].between(8.0, 12.0)
    am_land_cum = (is_am & (g["is_land_obs"] == 1.0)).cumsum()
    am_tot_cum = (is_am & g["is_land_obs"].notna()).cumsum()
    g["am_land_frac_obs"] = np.where(am_tot_cum > 0, am_land_cum / np.maximum(am_tot_cum, 1), np.nan)
    nw_after = (g["hour_f"] >= 10.5) & (g["is_nw_obs"] == 1.0)
    nw_prev = nw_after.shift(1, fill_value=False)
    nw_trig = nw_after & nw_prev
    if nw_trig.any():
        first_idx = nw_trig.idxmax()
        t_turn_real = g.loc[first_idx, "hour_f"]
        seen = g.index >= first_idx
        g["has_turned_nw_obs"] = np.where(seen, 1.0, 0.0)
        g["hrs_since_nw_turn_t0"] = np.where(seen, g["hour_f"] - t_turn_real, np.nan)
    else:
        g["has_turned_nw_obs"] = 0.0
        g["hrs_since_nw_turn_t0"] = np.nan
    return g

lamma = lamma.groupby("date", group_keys=False).apply(add_causal_obs_regime)
obs15 = lamma[[
    "dt", "ws_obs", "gust_obs", "gust_spread_obs", "u_obs", "v_obs",
    "wnw_obs", "cross30_obs", "is_nw_obs", "RH_obs", "P_obs", "rad_obs",
    "ws_max_today_obs", "ws_mean_1h_obs", "am_land_frac_obs",
    "has_turned_nw_obs", "hrs_since_nw_turn_t0",
]].copy()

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
        "eng_t_turn": t_eng,
        "pm_ws100_off_max": float(pm["ws100_offshore_max"].max()) if not pm.empty else np.nan,
        "pm_dp_r4_max": float(pm["dP_R4_NNW_SSE"].max()) if not pm.empty else np.nan,
        "pm_dt_r4_max": float(pm["dT_R4_E_W"].max()) if not pm.empty else np.nan,
        "am_cross30_925_mean": float(am["ens_cross30_925"].mean()) if not am.empty else np.nan,
    }
eng_daily_df = pd.DataFrame.from_dict(eng_daily, orient="index").reset_index().rename(columns={"index": "date"})

ENGINE_3D_BASE = [
    "ens_ws925", "ens_wnw925", "ens_cross30_925", "ens_lapse_925_850",
    "dP_R4_NNW_SSE", "dP_R5_NNW_SSE", "dP_R6_NW_SE", "dP_Pull_Follonica_R6",
    "dT_R4_E_W", "ws100_R2_NW",
]
ENGINE_3D_EXTRA = [
    "wnw100_R2_NW", "cross100_R2_NW", "ws100_R0_C", "wnw100_R0_C",
    "ws100_R4_NW", "wnw100_R4_NW", "ws100_R4_W", "ws100_offshore_max", "mix_100m",
]
ENGINE_3D_ALL = ENGINE_3D_BASE + ENGINE_3D_EXTRA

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
nwp = pd.merge(nwp, conc[["dt"] + ENGINE_3D_ALL], on="dt", how="inner")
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

interp_cols = ["ws_corr", "ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25"] + ENGINE_3D_ALL
nwp15 = nwp.set_index("dt")[interp_cols].resample("15min").interpolate("time", limit=4).reset_index()

df15 = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df15["date"] = df15["dt"].dt.strftime("%Y-%m-%d")
df15["year"] = df15["dt"].dt.year
df15["hour"] = df15["dt"].dt.hour
df15["hour_float"] = df15["dt"].dt.hour + df15["dt"].dt.minute / 60.0
doy15 = df15["dt"].dt.day_of_year
df15["sin_doy"] = np.sin(2 * np.pi * doy15 / 365.25)
df15["cos_doy"] = np.cos(2 * np.pi * doy15 / 365.25)
df15 = pd.merge(df15, eng_daily_df, on="date", how="left")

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

v4_art = joblib.load(os.path.join(BASE_DIR, "src", "nowcaster_vada_v4_artifacts.joblib"))
FEATS_STD = v4_art["feature_order_std"]
FEATS_3D_V4 = v4_art["feature_order_3d"]
T0_STD = v4_art["t0_features_std"]
FUT_STD = v4_art["fut_base_cols_std"]
T0_3D_V4 = v4_art["t0_features_3d"]
FUT_3D = v4_art["fut_base_cols_3d"]

REGIME_CLOCK_T0 = [
    "ws_max_today_obs", "ws_mean_1h_obs", "am_land_frac_obs",
    "has_turned_nw_obs", "hrs_since_nw_turn_t0",
    "eng_prob", "eng_is_regA", "eng_t_turn",
    "pm_ws100_off_max", "pm_dp_r4_max", "pm_dt_r4_max", "am_cross30_925_mean",
]
T0_3D_V5 = T0_3D_V4 + REGIME_CLOCK_T0
FEATS_3D_V5 = T0_3D_V5 + [f"{c}_fut" for c in FUT_3D] + [
    "ramp_ws100", "ramp_wnw100", "ramp_ws100_off", "ramp_dP_R4", "ramp_dP_R6", "ramp_dT_R4",
    "dt_eng_turn_t0", "dt_eng_turn_fut", "is_post_eng_turn_fut", "hrs_since_nw_turn_fut",
    "hour_float", "sin_doy", "cos_doy",
]

ALL_T0 = list(dict.fromkeys(T0_STD + T0_3D_V5))
ALL_FUT = list(dict.fromkeys(FUT_STD + FUT_3D))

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
    m_df["dt_eng_turn_t0"] = m_df["hour_float"] - m_df["eng_t_turn"]
    m_df["dt_eng_turn_fut"] = m_df["hour_float_fut"] - m_df["eng_t_turn"]
    m_df["is_post_eng_turn_fut"] = np.where(m_df["eng_t_turn"].notna(), (m_df["hour_float_fut"] >= m_df["eng_t_turn"]).astype(float), 0.0)
    m_df["hrs_since_nw_turn_fut"] = m_df["hrs_since_nw_turn_t0"] + h_min / 60.0

    tr = m_df[m_df["year"] < 2026].copy().reset_index(drop=True)
    drop_dir = rng.rand(len(tr)) < 0.15
    tr.loc[drop_dir, ["u_obs", "v_obs", "wnw_obs", "cross30_obs", "is_nw_obs", "dwnw_1h", "dwnw_2h"]] = np.nan
    te = m_df[(m_df["year"] == 2026) & (m_df["hour"].between(8, 20))].copy().reset_index(drop=True)

    # Exact v4 production predictions (from saved v4 artifact, trained only on 2024-2025!)
    p_std = np.clip(te["ws_obs"].values + v4_art["models_std"][h_min][0.50].predict(te[FEATS_STD].values), 0.0, None)
    p_3d_v4 = np.clip(te["ws_obs"].values + v4_art["models_3d"][h_min][0.50].predict(te[FEATS_3D_V4].values), 0.0, None)

    d_obs = np.maximum(np.abs(te["res_ar25_t0"].values), np.abs(te["res_corr_t0"].values))
    w_obs = np.clip((d_obs - 2.0) / 5.0, 0.0, 1.0)
    div_3d = np.where(te["ens_lapse_925_850_fut"].values >= 5.0, np.maximum(0.0, te["ws100_offshore_max_fut"].values - te["ws_AR25_fut"].values), 0.0)
    w_div = np.clip((div_3d - 4.0) / 6.0, 0.0, 1.0)
    w_v4 = np.maximum(0.35, np.maximum(w_obs, w_div))
    p_v4 = (1.0 - w_v4) * p_std + w_v4 * p_3d_v4

    # Train v5 3D Direct-Level (L2 + q60 blend) on 2024-2025 ONLY
    y_tr_lvl = tr["ws_obs_fut"].values
    is_tr_regA_post = (tr["eng_is_regA"].values == 1.0) & (tr["eng_prob"].values >= 0.50) & (tr["is_post_eng_turn_fut"].values == 1.0)
    sw_post = np.where(is_tr_regA_post & (y_tr_lvl >= 14.0), 3.0, np.where(y_tr_lvl >= 15.0, 2.0, 1.0))

    m_l2 = HistGradientBoostingRegressor(loss="squared_error", max_iter=300, max_depth=5, learning_rate=0.04, min_samples_leaf=35, l2_regularization=2.0, random_state=42)
    m_l2.fit(tr[FEATS_3D_V5].values, y_tr_lvl, sample_weight=sw_post)
    m_q60 = HistGradientBoostingRegressor(loss="quantile", quantile=0.60, max_iter=300, max_depth=5, learning_rate=0.04, min_samples_leaf=35, l2_regularization=2.0, random_state=42)
    m_q60.fit(tr[FEATS_3D_V5].values, y_tr_lvl, sample_weight=sw_post)

    p_3d_v5 = 0.5 * np.clip(m_l2.predict(te[FEATS_3D_V5].values), 0.0, None) + 0.5 * np.clip(m_q60.predict(te[FEATS_3D_V5].values), 0.0, None)

    # Refined Gate v5: Regime A boost ONLY when pm_ws100_off_max >= 15.0 kn!
    w_regA = np.where(
        (te["eng_is_regA"].values == 1.0)
        & (te["eng_prob"].values >= GATE_PARAMS["rega_prob_min"])
        & (te["pm_ws100_off_max"].values >= GATE_PARAMS["rega_ws100_pm_min"])
        & (te["dt_eng_turn_fut"].values >= GATE_PARAMS["rega_dt_min"]),
        GATE_PARAMS["rega_w"], 0.0
    )
    w_v5 = np.maximum(w_v4, w_regA)
    p_v5 = (1.0 - w_v5) * p_std + w_v5 * p_3d_v5

    te["p_v4"] = p_v4
    te["p_v5"] = p_v5
    preds_by_h[h_min] = te[["dt_x", "date", "hour_float", "ws_obs", "ws_obs_fut", "p_v4", "p_v5", "eng_is_regA", "eng_prob", "is_post_eng_turn_fut"]].copy()

    y_te = te["ws_obs_fut"].values
    strong = y_te >= 15.0
    is_june = te["date"].isin(JUNE_DATES).values
    is_samp = te["date"].isin(SAMPLE_DAYS).values
    is_regA_str = (te["eng_is_regA"].values == 1.0) & (te["eng_prob"].values >= 0.50) & (te["is_post_eng_turn_fut"].values == 1.0) & (y_te >= 16.0)
    is_j3 = (te["date"] == "2026-07-03").values
    is_j3_post = is_j3 & (te["hour_float"].values >= 14.5)

    for lbl, arr in [("v4_prod", p_v4), ("v5_refined", p_v5)]:
        err = arr - y_te
        ae = np.abs(err)
        global_rows.append({
            "h": f"+{h_min//60}h",
            "Modello": lbl,
            "All26": round(float(np.mean(ae)), 2),
            "Forti": round(float(np.mean(ae[strong])), 2),
            "BiasF": round(float(np.mean(err[strong])), 2),
            "Jun16": round(float(np.mean(ae[is_june])), 2),
            "8Samp": round(float(np.mean(ae[is_samp])), 2),
            "RegA_str": round(float(np.mean(ae[is_regA_str])), 2),
            "Jul3": round(float(np.mean(ae[is_j3])), 2),
            "Jul3_post": round(float(np.mean(ae[is_j3_post])), 2),
        })

log("## 1. Confronto Globale 2026 Cieco (`v4_prod` vs `v5_refined`)")
log("```text")
log(pd.DataFrame(global_rows).to_string(index=False))
log("```")
log("")

# 16 June days
j_rows = []
for d_str, nota in JUNE_MAESTRALE_DAYS:
    row = {"Data": d_str, "Nota": nota[:22]}
    for h_m, tag in [(60, "+1h"), (120, "+2h"), (180, "+3h")]:
        sd = preds_by_h[h_m]
        sd = sd[sd["date"] == d_str]
        row[f"v4_{tag}"] = round(float(np.mean(np.abs(sd["p_v4"] - sd["ws_obs_fut"]))), 2)
        row[f"v5_{tag}"] = round(float(np.mean(np.abs(sd["p_v5"] - sd["ws_obs_fut"]))), 2)
    j_rows.append(row)
j_df = pd.DataFrame(j_rows)
log("## 2. 16 Giornate Maestrale Giugno 2026 (`v4` vs `v5`)")
log("```text")
log(j_df.to_string(index=False))
log("```")
for tag in ["+1h", "+2h", "+3h"]:
    log(f"- **Media 16 Giugno ({tag}):** `v4 = {j_df[f'v4_{tag}'].mean():.2f} kn` -> **`v5 = {j_df[f'v5_{tag}'].mean():.2f} kn`**")
log("")

# 8 Sample days + 03/07
s_rows = []
for d_str in SAMPLE_DAYS + ["2026-07-03"]:
    row = {"Data": d_str}
    sd1 = preds_by_h[60]
    sd1 = sd1[sd1["date"] == d_str]
    row["Obs_Max"] = round(float(sd1["ws_obs_fut"].max()), 1)
    row["v4_Max+1h"] = round(float(sd1["p_v4"].max()), 1)
    row["v5_Max+1h"] = round(float(sd1["p_v5"].max()), 1)
    for h_m, tag in [(60, "+1h"), (120, "+2h"), (180, "+3h"), (300, "+5h")]:
        sd = preds_by_h[h_m]
        sd = sd[sd["date"] == d_str]
        row[f"v4_{tag}"] = round(float(np.mean(np.abs(sd["p_v4"] - sd["ws_obs_fut"]))), 2)
        row[f"v5_{tag}"] = round(float(np.mean(np.abs(sd["p_v5"] - sd["ws_obs_fut"]))), 2)
    s_rows.append(row)
log("## 3. 8 Giorni Campione + 03/07/2026 (`v4` vs `v5`)")
log("```text")
log(pd.DataFrame(s_rows).to_string(index=False))
log("```")

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[OK] Report salvato in {REPORT_PATH}", flush=True)

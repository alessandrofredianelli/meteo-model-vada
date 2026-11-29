import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_ARTIFACT = os.path.join(BASE_DIR, "src", "nowcaster_vada_artifacts.joblib")
REPORT_PATH = os.path.join(OUT_DIR, "report_nowcaster_2026.md")

# ==============================================================================
# PARAMETRI ESPLICITI STAGE 2 NOWCASTER (GEMINI.md: Divieto decisioni silenziose)
# ==============================================================================
HORIZONS_MIN = [30, 60, 120, 180]   # Orizzonti dedicati: +0.5h, +1h, +2h, +3h (Etc/GMT-1)
FADE_END_MIN = 240                  # Raccordo lineare a Correttore AI completato a +4h (240 min)
QUANTILES = [0.10, 0.50, 0.90]
SAMPLE_DAYS = [
    "2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
    "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08",
]

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Stage 2 Nowcaster Live Vada (`+0.5h → +3h`, raccordo `+4h`) — Validazione 2026 Cieco")
log("- **Fuso orario:** ora solare italiana (`Etc/GMT-1`), passo nativo **15 minuti**.")
log(f"- **Orizzonti diretti:** `{HORIZONS_MIN}` minuti (`+0.5h, +1h, +2h, +3h`), ancoraggio a `t0` su `ws_obs(t0)` e raccordo lineare sul Correttore AI `MM_HGBR` tra `+180` e `+{FADE_END_MIN}` min.")
log("- **Sensori live usati (compatibili 100% con `fetch_vada_lamma_15m.py`):** `ws_kn`, `wd_deg` (NaN-safe), `press_hpa`, `rh_pct`, `rad_wm2` (nessuna dipendenza da raffiche o sensori assenti live).")
log("- **Anti-leakage:** Correttore base calcolato in OOF (5-fold GroupKFold per data) sul `< 2026`; addestramento Stage 2 **solo su `< 2026`**; test cieco sul **2026**.")
log("")

# ==============================================================================
# 1. CARICAMENTO LAMMA 15m + NWP ORARIO + CORRETTORE BASE MM_HGBR
# ==============================================================================
print("[1/4] Caricamento LaMMA 15m, NWP e calcolo base MM_HGBR (OOF <2026)...", flush=True)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
lamma["ws_obs"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
lamma["dir_obs"] = pd.to_numeric(lamma["Direzione_Prevalente_del_Vento_[deg]"], errors="coerce")
rad_l = np.deg2rad(lamma["dir_obs"])
lamma["u_obs"] = -lamma["ws_obs"] * np.sin(rad_l)
lamma["v_obs"] = -lamma["ws_obs"] * np.cos(rad_l)
lamma["RH_obs"] = pd.to_numeric(lamma["Umidità_relativa_media_[%]"], errors="coerce")
lamma["P_obs"] = pd.to_numeric(lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
lamma["rad_obs"] = pd.to_numeric(lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"], errors="coerce") / 900.0
obs15 = lamma[["dt", "ws_obs", "u_obs", "v_obs", "RH_obs", "P_obs", "rad_obs"]].copy()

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

# Merge hourly obs onto nwp to compute OOF MM_HGBR on <2026
obs_hr = obs15[obs15["dt"].dt.minute == 0][["dt", "ws_obs"]].copy()
nwp = pd.merge(nwp, obs_hr, on="dt", how="left")
valid_nwp = nwp["ws_AR25"].notna() & nwp["ws_ICON"].notna()
nwp = nwp[valid_nwp].copy().reset_index(drop=True)

tr_hr_mask = (nwp["year"] < 2026) & nwp["ws_obs"].notna()
te_hr_mask = ~tr_hr_mask

gkf = GroupKFold(n_splits=5)
tr_idx = nwp.index[tr_hr_mask]
X_tr_mm = nwp.loc[tr_idx, mm_feats].values
y_tr_mm = nwp.loc[tr_idx, "ws_obs"].values
grp_mm = nwp.loc[tr_idx, "date"].values

for q, cname in [(0.10, "mm_q10"), (0.50, "mm_q50"), (0.75, "mm_q75"), (0.90, "mm_q90")]:
    arr = np.zeros(len(nwp))
    oof = np.zeros(len(tr_idx))
    for f_tr, f_va in gkf.split(X_tr_mm, y_tr_mm, grp_mm):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=250, max_depth=5, learning_rate=0.05, min_samples_leaf=40, random_state=42)
        m.fit(X_tr_mm[f_tr], y_tr_mm[f_tr])
        oof[f_va] = np.clip(m.predict(X_tr_mm[f_va]), 0.0, None)
    arr[tr_idx] = oof
    arr[nwp.index[te_hr_mask]] = np.clip(corr_art["q_models"][q].predict(nwp.loc[te_hr_mask, mm_feats].values), 0.0, None)
    nwp[cname] = arr

dm = nwp.groupby("date")["mm_q50"].transform("mean").values
dx = nwp.groupby("date")["mm_q50"].transform("max").values
wp = np.clip((nwp["mm_q50"].values - dm) / np.maximum(dx - dm, 1.0), 0.0, 1.0)
alpha_pk = float(corr_art.get("peak_blend_weight", 0.65))
nwp["ws_corr"] = (1.0 - alpha_pk * wp) * nwp["mm_q50"].values + (alpha_pk * wp) * nwp["mm_q75"].values

# Interpolate NWP + MM_HGBR onto 15-minute grid
interp_cols = [
    "ws_corr", "mm_q10", "mm_q90",
    "ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "rad_AR25", "cld_AR25"
]
nwp15 = nwp.set_index("dt")[interp_cols].resample("15min").interpolate("time", limit=4).reset_index()

df15 = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df15["date"] = df15["dt"].dt.strftime("%Y-%m-%d")
df15["year"] = df15["dt"].dt.year
df15["hour"] = df15["dt"].dt.hour
df15["hour_float"] = df15["dt"].dt.hour + df15["dt"].dt.minute / 60.0
doy15 = df15["dt"].dt.day_of_year
df15["sin_doy"] = np.sin(2 * np.pi * doy15 / 365.25)
df15["cos_doy"] = np.cos(2 * np.pi * doy15 / 365.25)

# Causal real-time features at t0 (strictly <= t0, grouped by continuous 15m steps)
is_15m = df15["dt"].diff() == pd.Timedelta(minutes=15)
df15["dws_15m"] = np.where(is_15m, df15["ws_obs"].diff(1), 0.0)
df15["dws_30m"] = np.where(df15["dt"].diff(2) == pd.Timedelta(minutes=30), df15["ws_obs"].diff(2), np.nan)
df15["dws_1h"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["ws_obs"].diff(4), np.nan)
df15["dws_2h"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["ws_obs"].diff(8), np.nan)
df15["dP_1h_obs"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["P_obs"].diff(4), np.nan)
df15["dP_3h_obs"] = np.where(df15["dt"].diff(12) == pd.Timedelta(minutes=180), df15["P_obs"].diff(12), np.nan)
df15["dRH_2h_obs"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["RH_obs"].diff(8), np.nan)

df15["res_corr_t0"] = df15["ws_obs"] - df15["ws_corr"]
df15["res_corr_1h_mean"] = df15.groupby("date")["res_corr_t0"].transform(lambda s: s.rolling(4, min_periods=1).mean())
df15["rad_def_t0"] = (df15["rad_obs"] - df15["rad_AR25"]) / (df15["rad_AR25"] + 50.0)

T0_FEATS = [
    "ws_obs", "u_obs", "v_obs",
    "dws_15m", "dws_30m", "dws_1h", "dws_2h",
    "res_corr_t0", "res_corr_1h_mean", "ws_corr",
    "P_obs", "dP_1h_obs", "dP_3h_obs",
    "RH_obs", "dRH_2h_obs", "rad_obs", "rad_def_t0",
]

FUT_BASE_COLS = [
    "ws_corr", "ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "rad_AR25", "cld_AR25", "hour_float"
]

# ==============================================================================
# 2. ADDESTRAMENTO MODELLI PER ORIZZONTE (+30m, +60m, +120m, +180m) SU < 2026
# ==============================================================================
print("[2/4] Addestramento Stage 2 Nowcaster (< 2026) e validazione cieca 2026...", flush=True)

horizon_models = {}
bench_rows = []
sample_eval_60 = None
sample_eval_120 = None

# Simulate occasional missing wd_deg (15% random dropout of u_obs/v_obs in train) so live fallback without direction is calibrated!
rng = np.random.RandomState(42)

for h_min in HORIZONS_MIN:
    steps = h_min // 15
    fut = df15[["dt", "date", "year", "hour", "ws_obs"] + FUT_BASE_COLS].copy()
    fut = fut.rename(columns={c: f"{c}_fut" for c in ["ws_obs"] + FUT_BASE_COLS})
    fut["dt_t0"] = fut["dt"] - pd.Timedelta(minutes=h_min)

    m_df = pd.merge(
        df15[["dt", "sin_doy", "cos_doy", "hour_float"] + T0_FEATS],
        fut,
        left_on="dt", right_on="dt_t0", how="inner"
    )
    m_df = m_df[
        m_df["ws_obs"].notna() & m_df["ws_obs_fut"].notna() &
        m_df["ws_corr"].notna() & m_df["ws_corr_fut"].notna()
    ].copy().reset_index(drop=True)
    m_df["ramp_corr"] = m_df["ws_corr_fut"] - m_df["ws_corr"]

    feat_list = T0_FEATS + [f"{c}_fut" for c in FUT_BASE_COLS] + ["ramp_corr", "hour_float", "sin_doy", "cos_doy"]

    tr = m_df[m_df["year"] < 2026].copy()
    # 15% direction dropout augmentation in train for robustness when live wd_deg is NaN
    drop_dir = rng.rand(len(tr)) < 0.15
    tr.loc[drop_dir, ["u_obs", "v_obs"]] = np.nan

    X_tr = tr[feat_list].values
    y_tr_res = tr["ws_obs_fut"].values - tr["ws_corr_fut"].values

    q_mdls = {}
    for q in QUANTILES:
        mdl = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=220, max_depth=4,
            learning_rate=0.04, min_samples_leaf=60, l2_regularization=3.0, random_state=42
        )
        mdl.fit(X_tr, y_tr_res)
        q_mdls[q] = mdl
    horizon_models[h_min] = q_mdls

    # Blind 2026 evaluation on daytime target window 08:00-20:00
    te = m_df[(m_df["year"] == 2026) & (m_df["hour"].between(8, 20))].copy().reset_index(drop=True)
    X_te = te[feat_list].values
    p10 = np.clip(te["ws_corr_fut"].values + q_mdls[0.10].predict(X_te), 0.0, None)
    p50 = np.clip(te["ws_corr_fut"].values + q_mdls[0.50].predict(X_te), 0.0, None)
    p90 = np.clip(te["ws_corr_fut"].values + q_mdls[0.90].predict(X_te), 0.0, None)

    y_te = te["ws_obs_fut"].values
    cov_now = 100.0 * np.mean((y_te >= p10) & (y_te <= p90))
    wid_now = np.mean(p90 - p10)

    te["pred_now"] = p50
    if h_min == 60:
        sample_eval_60 = te.copy()
    elif h_min == 120:
        sample_eval_120 = te.copy()

    for name, prd, cov_s, wid_s in [
        ("AR25 Raw", te["ws_AR25_fut"].values, "-", "-"),
        ("Correttore AI Statico", te["ws_corr_fut"].values, "-", "-"),
        ("Nowcaster Live Stage 2", p50, f"{cov_now:.1f}%", f"{wid_now:.2f}"),
    ]:
        err = prd - y_te
        hw = y_te >= 14.0
        bench_rows.append({
            "Orizzonte": f"+{h_min}m ({h_min/60:.1f}h)",
            "Modello": name,
            "MAE": round(np.mean(np.abs(err)), 2),
            "RMSE": round(np.sqrt(np.mean(err**2)), 2),
            "Bias": round(np.mean(err), 2),
            "Tail>4kn%": round(100.0 * np.mean(np.abs(err) > 4.0), 1),
            "MAE_>=14kn": round(np.mean(np.abs(err[hw])), 2),
            "Cov_P10_90": cov_s,
            "Width_kn": wid_s,
        })

b_df = pd.DataFrame(bench_rows)
log("## 1. Prestazioni su Tutto il 2026 Cieco (`08:00–20:00`, passo 15 min)")
log("```text")
log(b_df.to_string(index=False))
log("```")
log("")

# Sample days check
s_rows = []
for dt_s in SAMPLE_DAYS:
    g1 = sample_eval_60[sample_eval_60["date"] == dt_s]
    g2 = sample_eval_120[sample_eval_120["date"] == dt_s]
    if g1.empty:
        continue
    y1 = g1["ws_obs_fut"].values
    y2 = g2["ws_obs_fut"].values
    s_rows.append({
        "Data": dt_s,
        "Obs_Max": round(y1.max(), 1),
        "MAE_AR25": round(np.mean(np.abs(g1["ws_AR25_fut"] - y1)), 2),
        "MAE_AI_Stat": round(np.mean(np.abs(g1["ws_corr_fut"] - y1)), 2),
        "MAE_Now_+1h": round(np.mean(np.abs(g1["pred_now"] - y1)), 2),
        "MAE_Now_+2h": round(np.mean(np.abs(g2["pred_now"] - y2)), 2),
    })
s_df = pd.DataFrame(s_rows)
log("## 2. Verifica sugli 8 Giorni Campione 2026 (`08:00–20:00`)")
log("```text")
log(s_df.to_string(index=False))
log("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"[3/4] Report salvato in {REPORT_PATH}", flush=True)

# ==============================================================================
# 3. SERIALIZZAZIONE ARTEFATTO LIVE
# ==============================================================================
artifacts = {
    "version": "nowcast_vada_v1",
    "horizons_min": HORIZONS_MIN,
    "fade_end_min": FADE_END_MIN,
    "t0_features": T0_FEATS,
    "fut_base_cols": FUT_BASE_COLS,
    "feature_order": feat_list,
    "models": horizon_models,
}
joblib.dump(artifacts, OUT_ARTIFACT, compress=3)
print(f"[4/4] Esportato ({os.path.getsize(OUT_ARTIFACT)/1024:.1f} KB): {OUT_ARTIFACT}", flush=True)

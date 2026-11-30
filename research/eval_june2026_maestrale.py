import os
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_PATH = os.path.join(BASE_DIR, "research", "output", "report_june2026_maestrale.md")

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

# 1. Load Vada 15m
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
obs15 = lamma[["dt", "ws_obs", "dir_obs", "u_obs", "v_obs", "RH_obs", "P_obs", "rad_obs"]].copy()

# 2. Load Sesto 2395
sesto = pd.read_csv(os.path.join(DATA_DIR, "LAMMA", "SESTO_2395_(LAMMA).csv"))
sesto["dt"] = pd.to_datetime(sesto["time_solare"])
sesto = sesto.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
sesto["ws_sesto"] = pd.to_numeric(sesto["ws_kn"], errors="coerce")
rad_s = np.deg2rad(pd.to_numeric(sesto["wd_deg"], errors="coerce"))
sesto["u_sesto"] = -sesto["ws_sesto"] * np.sin(rad_s)
sesto["v_sesto"] = -sesto["ws_sesto"] * np.cos(rad_s)
sesto["T_sesto"] = pd.to_numeric(sesto["temp_c"], errors="coerce")
sesto["P_sesto"] = pd.to_numeric(sesto["press_hpa"], errors="coerce")
sesto["RH_sesto"] = pd.to_numeric(sesto["rh_pct"], errors="coerce")
sesto["rad_sesto"] = pd.to_numeric(sesto["rad_wm2"], errors="coerce")
obs15 = pd.merge(
    obs15,
    sesto[["dt", "ws_sesto", "u_sesto", "v_sesto", "T_sesto", "P_sesto", "RH_sesto", "rad_sesto"]],
    on="dt",
    how="left",
)

# 3. Load NWP & Corrector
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

nwp = nwp[nwp["dt"].dt.year == 2026].copy().reset_index(drop=True)
corr_art = joblib.load(os.path.join(BASE_DIR, "src", "corrector_mm_hgbr_artifacts.joblib"))
X_c = nwp[corr_art["features"]].values
nwp["mm_q50"] = np.clip(corr_art["q_models"][0.50].predict(X_c), 0.0, None)
nwp["mm_q75"] = np.clip(corr_art["q_models"][0.75].predict(X_c), 0.0, None)
d_mean = nwp.groupby("date")["mm_q50"].transform("mean").values
d_max = nwp.groupby("date")["mm_q50"].transform("max").values
w_pk = np.clip((nwp["mm_q50"].values - d_mean) / np.maximum(d_max - d_mean, 1.0), 0.0, 1.0)
alpha = float(corr_art.get("peak_blend_weight", 0.65))
nwp["ws_corr"] = np.clip((1.0 - alpha * w_pk) * nwp["mm_q50"].values + (alpha * w_pk) * nwp["mm_q75"].values, 0.0, None)

# 15m grid
nwp15 = nwp.set_index("dt")[["ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "T_AR25", "rad_AR25", "cld_AR25", "ws_corr"]].resample("15min").interpolate("time", limit=4).reset_index()
df15 = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df15["date"] = df15["dt"].dt.strftime("%Y-%m-%d")
df15["hour_float"] = df15["dt"].dt.hour + df15["dt"].dt.minute / 60.0
doy = df15["dt"].dt.day_of_year
df15["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
df15["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

df15["dws_15m"] = np.where(df15["dt"].diff(1) == pd.Timedelta(minutes=15), df15["ws_obs"].diff(1), 0.0)
df15["dws_30m"] = np.where(df15["dt"].diff(2) == pd.Timedelta(minutes=30), df15["ws_obs"].diff(2), np.nan)
df15["dws_1h"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["ws_obs"].diff(4), np.nan)
df15["dws_2h"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["ws_obs"].diff(8), np.nan)
df15["dP_1h_obs"] = np.where(df15["dt"].diff(4) == pd.Timedelta(minutes=60), df15["P_obs"].diff(4), np.nan)
df15["dP_3h_obs"] = np.where(df15["dt"].diff(12) == pd.Timedelta(minutes=180), df15["P_obs"].diff(12), np.nan)
df15["dRH_2h_obs"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["RH_obs"].diff(8), np.nan)
df15["res_corr_t0"] = df15["ws_obs"] - df15["ws_corr"]
df15["res_corr_1h_mean"] = df15.groupby("date")["res_corr_t0"].transform(lambda s: s.rolling(4, min_periods=1).mean())
df15["rad_def_t0"] = (df15["rad_obs"] - df15["rad_AR25"]) / (df15["rad_AR25"] + 50.0)

now_art = joblib.load(os.path.join(BASE_DIR, "src", "nowcaster_vada_artifacts.joblib"))
p_off_sv = float(now_art["p_off_sesto_vada"])
df15["dP_sesto_vada"] = (df15["P_sesto"] - p_off_sv) - df15["P_obs"]
df15["ddP_sesto_vada_2h"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["dP_sesto_vada"].diff(8), np.nan)
df15["dT_sesto_costa"] = df15["T_sesto"] - df15["T_AR25"]
df15["dT_2h_sesto"] = np.where(df15["dt"].diff(8) == pd.Timedelta(minutes=120), df15["T_sesto"].diff(8), np.nan)

for h_min in [60, 120, 180]:
    steps = h_min // 15
    dt_fut = df15["dt"].shift(-steps)
    ok = (dt_fut - df15["dt"]) == pd.Timedelta(minutes=h_min)
    X_f = pd.DataFrame(index=df15.index)
    for k in now_art["t0_features"]:
        X_f[k] = df15[k]
    for c in now_art["fut_base_cols"]:
        X_f[f"{c}_fut"] = df15[c].shift(-steps)
    X_f["ramp_corr"] = df15["ws_corr"].shift(-steps) - df15["ws_corr"]
    X_f["hour_float"] = df15["hour_float"]
    X_f["sin_doy"] = df15["sin_doy"]
    X_f["cos_doy"] = df15["cos_doy"]
    pred = np.clip(df15["ws_corr"].shift(-steps) + now_art["models"][h_min][0.50].predict(X_f[now_art["feature_order"]].values), 0.0, None)
    df15[f"now_{h_min}_fut"] = np.where(ok, pred, np.nan)
    df15[f"obs_{h_min}_fut"] = np.where(ok, df15["ws_obs"].shift(-steps), np.nan)
    df15[f"ai_{h_min}_fut"] = np.where(ok, df15["ws_corr"].shift(-steps), np.nan)

rows = []
for d_str, note in JUNE_MAESTRALE_DAYS:
    sub = df15[(df15["date"] == d_str) & (df15["hour_float"].between(8.0, 20.0))].copy()
    sub_pm = sub[sub["hour_float"].between(12.0, 18.0)]
    if sub.empty:
        continue
    obs_max = sub["ws_obs"].max()
    obs_pm = sub_pm["ws_obs"].mean()
    ar_max = sub["ws_AR25"].max()
    ic_max = sub["ws_ICON"].max()
    ai_max = sub["ws_corr"].max()
    mae_ar = np.mean(np.abs(sub["ws_AR25"] - sub["ws_obs"]))
    mae_ic = np.mean(np.abs(sub["ws_ICON"] - sub["ws_obs"]))
    mae_ai = np.mean(np.abs(sub["ws_corr"] - sub["ws_obs"]))
    mae_1h = np.nanmean(np.abs(sub["now_60_fut"] - sub["obs_60_fut"]))
    mae_2h = np.nanmean(np.abs(sub["now_120_fut"] - sub["obs_120_fut"]))
    mae_3h = np.nanmean(np.abs(sub["now_180_fut"] - sub["obs_180_fut"]))
    rows.append({
        "Data": d_str,
        "Nota_Utente": note,
        "Obs_Max": round(obs_max, 1),
        "Obs_12_18": round(obs_pm, 1),
        "AR25_Max": round(ar_max, 1),
        "ICON_Max": round(ic_max, 1),
        "AI_Max": round(ai_max, 1),
        "MAE_AR25": round(mae_ar, 2),
        "MAE_ICON": round(mae_ic, 2),
        "MAE_AI": round(mae_ai, 2),
        "Now_+1h": round(mae_1h, 2),
        "Now_+2h": round(mae_2h, 2),
        "Now_+3h": round(mae_3h, 2),
    })

res_df = pd.DataFrame(rows)
lines = [
    "# Validazione Cieca 16 Giornate Maestrale Giugno 2026 (Vada 3950 + Sesto 2395)",
    "",
    "## 1. Tabella Giornaliera (`08:00–20:00` solare `Etc/GMT-1`, unità in nodi `kn`)",
    "```text",
    res_df.to_string(index=False),
    "```",
    "",
    "## 2. Medie sulle 16 Giornate di Maestrale",
    f"- **AROME 2.5 MAE:** `{res_df['MAE_AR25'].mean():.2f} kn`",
    f"- **ICON-2I MAE:** `{res_df['MAE_ICON'].mean():.2f} kn`",
    f"- **Correttore AI Statico (MM_HGBR) MAE:** `{res_df['MAE_AI'].mean():.2f} kn`",
    f"- **Nowcaster Stage 2 v2 (+1h):** `{res_df['Now_+1h'].mean():.2f} kn`",
    f"- **Nowcaster Stage 2 v2 (+2h):** `{res_df['Now_+2h'].mean():.2f} kn`",
    f"- **Nowcaster Stage 2 v2 (+3h):** `{res_df['Now_+3h'].mean():.2f} kn`",
]
out_txt = "\n".join(lines)
with open(OUT_PATH, "w") as f:
    f.write(out_txt + "\n")
print(out_txt)

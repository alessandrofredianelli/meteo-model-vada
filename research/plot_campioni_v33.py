import os
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PNG = os.path.join(OUT_DIR, "campioni_2026_v33.png")

# Caricamento e pipeline v3.3 (identica a validazione_detector_2026_v33.py)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)
lamma["ws_obs"] = lamma["Velocità_del_Vento_Media_[m/s]"] * 1.94384
lamma["gust_obs"] = lamma["Velocità_del_Vento_Massima_[m/s]"] * 1.94384
rad_l = np.deg2rad(lamma["Direzione_Prevalente_del_Vento_[deg]"])
lamma["u_obs"] = -lamma["ws_obs"] * np.sin(rad_l)
lamma["v_obs"] = -lamma["ws_obs"] * np.cos(rad_l)
lamma["dir_obs"] = lamma["Direzione_Prevalente_del_Vento_[deg]"]
lamma["RH_obs"] = lamma["Umidità_relativa_media_[%]"]
lamma["P_obs"] = lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"]
lamma["rad_obs"] = lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"] / 900.0
obs15 = lamma[["dt", "ws_obs", "gust_obs", "u_obs", "v_obs", "dir_obs", "RH_obs", "P_obs", "rad_obs"]].copy()

nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates(subset=["dt"]).sort_values("dt").set_index("dt")

MODELS = {"AR25": "meteofrance_arome_france", "ICON": "italia_meteo_arpae_icon_2i"}
nwp_cols = []
for tag, suf in MODELS.items():
    r = np.deg2rad(nwp[f"wind_direction_10m_{suf}"])
    nwp[f"u_{tag}"] = -nwp[f"wind_speed_10m_{suf}"] * np.sin(r)
    nwp[f"v_{tag}"] = -nwp[f"wind_speed_10m_{suf}"] * np.cos(r)
    nwp[f"gust_{tag}"] = nwp[f"wind_gusts_10m_{suf}"]
    nwp[f"P_{tag}"] = nwp[f"pressure_msl_{suf}"]
    nwp[f"rad_{tag}"] = nwp[f"shortwave_radiation_{suf}"]
    nwp_cols += [f"u_{tag}", f"v_{tag}", f"gust_{tag}", f"P_{tag}", f"rad_{tag}"]

nwp15 = nwp[nwp_cols].resample("15min").interpolate(method="time", limit=4).reset_index()
for tag in MODELS:
    nwp15[f"ws_{tag}"] = np.hypot(nwp15[f"u_{tag}"], nwp15[f"v_{tag}"])
    nwp15[f"dir_{tag}"] = (np.rad2deg(np.arctan2(-nwp15[f"u_{tag}"], -nwp15[f"v_{tag}"])) + 360) % 360

df = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
df["year"] = df["dt"].dt.year
df["hour"] = df["dt"].dt.hour
df["hour_float"] = df["dt"].dt.hour + df["dt"].dt.minute / 60.0

def get_sector(deg):
    s = pd.Series("Calm/Var", index=deg.index)
    s[(deg >= 240) & (deg <= 330)] = "NW_Termica"
    s[(deg > 180) & (deg < 240)] = "SW_Libeccio"
    s[(deg > 330) | (deg <= 70)] = "N_NE_Tramontana"
    s[(deg > 70) & (deg <= 180)] = "E_SE_Scirocco"
    return s

train_mask = df["year"] < 2026
for tag in MODELS:
    df[f"sec_{tag}"] = np.where(df[f"ws_{tag}"] < 6.0, "Debole_<6kn", get_sector(df[f"dir_{tag}"]))
    tr_sub = df[train_mask & df[f"ws_{tag}"].notna() & df["ws_obs"].notna()].copy()
    tr_sub["du_bias"] = tr_sub["u_obs"] - tr_sub[f"u_{tag}"]
    tr_sub["dv_bias"] = tr_sub["v_obs"] - tr_sub[f"v_{tag}"]
    tr_sub["dg_bias"] = tr_sub["gust_obs"] - tr_sub[f"gust_{tag}"]
    bias_tbl = tr_sub.groupby([f"sec_{tag}", "hour"])[["du_bias", "dv_bias", "dg_bias"]].mean().reset_index()
    df = pd.merge(df, bias_tbl, on=[f"sec_{tag}", "hour"], how="left")
    df[f"u_deb_{tag}"] = df[f"u_{tag}"] + df["du_bias"].fillna(0.0)
    df[f"v_deb_{tag}"] = df[f"v_{tag}"] + df["dv_bias"].fillna(0.0)
    df[f"ws_deb_{tag}"] = np.hypot(df[f"u_deb_{tag}"], df[f"v_deb_{tag}"])
    df[f"dir_deb_{tag}"] = (np.rad2deg(np.arctan2(-df[f"u_deb_{tag}"], -df[f"v_deb_{tag}"])) + 360) % 360
    df[f"gust_deb_{tag}"] = df[f"gust_{tag}"] + df["dg_bias"].fillna(0.0)
    df = df.drop(columns=["du_bias", "dv_bias", "dg_bias"])

df["u_ens"] = np.nanmean(np.column_stack([df["u_deb_AR25"], df["u_deb_ICON"]]), axis=1)
df["v_ens"] = np.nanmean(np.column_stack([df["v_deb_AR25"], df["v_deb_ICON"]]), axis=1)
df["ws_ens"] = np.hypot(df["u_ens"], df["v_ens"])
df["spread_2m"] = np.hypot(df["u_deb_AR25"] - df["u_deb_ICON"], df["v_deb_AR25"] - df["v_deb_ICON"])

for tag in MODELS:
    df[f"err_vec_{tag}"] = np.hypot(df["u_obs"] - df[f"u_deb_{tag}"], df["v_obs"] - df[f"v_deb_{tag}"])
    df[f"err_ws_{tag}"] = np.abs(df["ws_obs"] - df[f"ws_deb_{tag}"])
    ang = np.abs(df["dir_obs"] - df[f"dir_deb_{tag}"]) % 360
    df[f"err_dir_{tag}"] = np.minimum(ang, 360 - ang)
    df[f"err_gust_{tag}"] = np.abs(df["gust_obs"] - df[f"gust_deb_{tag}"])

df["err_vec_ens"] = np.hypot(df["u_obs"] - df["u_ens"], df["v_obs"] - df["v_ens"])
df["err_vec_min2m"] = np.nanmin(np.column_stack([df["err_vec_AR25"], df["err_vec_ICON"]]), axis=1)
grp_d = df.groupby("date")
df["err_vec_ens_30m"] = grp_d["err_vec_ens"].transform(lambda s: s.rolling(2, min_periods=1).mean())
df["err_vec_ens_1h"] = grp_d["err_vec_ens"].transform(lambda s: s.rolling(4, min_periods=1).mean())
df["derr_1h"] = grp_d["err_vec_ens"].diff(4).fillna(0.0)
df["derr_2h"] = grp_d["err_vec_ens"].diff(8).clip(lower=0.0).fillna(0.0)
df["dWS_obs_3h"] = grp_d["ws_obs"].diff(12)
df["dWS_ens_3h"] = grp_d["ws_ens"].diff(12)
df["err_acc3h"] = np.abs(df["dWS_ens_3h"] - df["dWS_obs_3h"])
df["P_nwp"] = np.nanmean(np.column_stack([df["P_AR25"], df["P_ICON"]]), axis=1)
p_off = (df.loc[train_mask, "P_obs"] - df.loc[train_mask, "P_nwp"]).mean()
df["err_P_abs"] = np.abs((df["P_obs"] - p_off) - df["P_nwp"])
df["dP_obs_3h"] = grp_d["P_obs"].diff(12)
df["dP_nwp_3h"] = grp_d["P_nwp"].diff(12)
df["err_dP_3h"] = np.abs(df["dP_obs_3h"] - df["dP_nwp_3h"])
df["rad_nwp"] = np.nanmean(np.column_stack([df["rad_AR25"], df["rad_ICON"]]), axis=1)
df["rad_deficit"] = np.maximum(0.0, df["rad_nwp"] - df["rad_obs"]) / (df["rad_nwp"] + 80.0)
df["dRH_obs_3h"] = grp_d["RH_obs"].diff(12)
is_am = (df["hour"] <= 12).astype(float)
df["mod_am_thermo"] = is_am * (
    np.maximum(0.0, (-df["dRH_obs_3h"] - 4.5) / 8.0).fillna(0.0) +
    np.maximum(0.0, (df["dP_obs_3h"] - 1.0) / 1.0).fillna(0.0)
)

fut_list = []
for s in [4, 8, 12]:
    is_c = (df["dt"].shift(-s) - df["dt"]) == pd.Timedelta(minutes=15 * s)
    valid_s = is_c & df["u_ens"].shift(-s).notna() & df["u_obs"].shift(-s).notna()
    fut_list.append(np.where(valid_s, np.hypot(df["u_ens"].shift(-s) - df["u_obs"].shift(-s),
                                               df["v_ens"].shift(-s) - df["v_obs"].shift(-s)), np.nan))
fut_st = np.column_stack(fut_list)
df["fut_vec3h_ens"] = np.where(~np.all(np.isnan(fut_st), axis=1), np.nanmean(fut_st, axis=1), np.nan)

FEATS = [
    "err_vec_AR25", "err_vec_ICON", "err_vec_ens", "err_vec_min2m",
    "err_vec_ens_30m", "err_vec_ens_1h", "err_ws_AR25", "err_ws_ICON",
    "err_dir_AR25", "err_dir_ICON", "err_gust_AR25", "err_gust_ICON",
    "derr_1h", "derr_2h", "err_acc3h", "spread_2m",
    "err_P_abs", "err_dP_3h", "rad_deficit", "mod_am_thermo", "hour_float"
]

tr_cls = df[train_mask & df["hour"].between(8, 16) & df["fut_vec3h_ens"].notna() & df["err_vec_ens"].notna()].copy()
rf = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=80, random_state=42, n_jobs=-1)
rf.fit(tr_cls[FEATS].fillna(0.0).values, (tr_cls["fut_vec3h_ens"] >= 5.5).astype(int).values)
df["p_fail_v33"] = rf.predict_proba(df[FEATS].fillna(0.0).values)[:, 1]
df["Aff_v33"] = np.clip(100.0 * (1.0 - df["p_fail_v33"]), 5.0, 98.0)

SAMPLES = [
    ("2026-05-02", "In Bolla"), ("2026-05-07", "In Bolla"),
    ("2026-05-08", "Deragliamento"), ("2026-05-17", "In Bolla"),
    ("2026-05-18", "In Bolla"), ("2026-06-22", "Deragliamento"),
    ("2026-07-31", "In Bolla"), ("2026-10-08", "Deragliamento"),
]

CUSUM_K, CUSUM_H = 0.45, 1.00
fig, axes = plt.subplots(4, 2, figsize=(16, 18), sharex=True)

for idx, (d_str, label) in enumerate(SAMPLES):
    ax = axes[idx // 2, idx % 2]
    grp = df[df["date"] == d_str].sort_values("dt").copy()
    w10_18 = grp[grp["hour"].between(10, 18)]
    vrms = float(np.sqrt(np.mean((w10_18["u_ens"] - w10_18["u_obs"])**2 + (w10_18["v_ens"] - w10_18["v_obs"])**2)))

    op = grp[grp["hour_float"].between(9.0, 16.75)].copy()
    p = (100.0 - op["Aff_v33"].values) / 100.0
    s = 0.0
    sv = []
    for pi in p:
        s = max(0.0, s + (pi - CUSUM_K))
        sv.append(s)
    op["cusum"] = sv
    al_hrs = op.loc[op["cusum"] >= CUSUM_H, "hour_float"].tolist()
    h_al = al_hrs[0] if al_hrs else None

    sub = grp[grp["hour_float"].between(8.0, 20.0)]
    ax.plot(sub["hour_float"], sub["ws_obs"], color="black", lw=2.2, label="LaMMA Reale (15m)")
    ax.plot(sub["hour_float"], sub["ws_deb_AR25"], "--", color="#1f77b4", lw=1.6, label="AROME 2.5 (deb)")
    ax.plot(sub["hour_float"], sub["ws_deb_ICON"], ":", color="#2ca02c", lw=1.8, label="ICON-2I (deb)")
    ax.set_ylim(0, 28)
    ax.set_ylabel("Vento (kn)")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(op["hour_float"], op["cusum"], color="#d62728", lw=1.8, alpha=0.85, label="CUSUM v3.3")
    ax2.axhline(CUSUM_H, color="#d62728", linestyle="--", lw=1.0, alpha=0.6)
    ax2.set_ylim(0, max(2.2, op["cusum"].max() * 1.15))
    ax2.set_ylabel("CUSUM", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    if h_al is not None:
        hh = int(h_al)
        mm = int(round((h_al - hh) * 60))
        ax.axvline(h_al, color="#d62728", lw=2.0, alpha=0.8)
        ax.axvspan(h_al, 20.0, color="#d62728", alpha=0.08)
        st_txt = f"ALLARME {hh:02d}:{mm:02d}"
        t_col = "#b2182b"
    else:
        st_txt = "IN BOLLA (Nessun Allarme)"
        t_col = "#1b7837"

    ax.set_title(f"{d_str} [{label}] — VRMS={vrms:.1f} kn | {st_txt}", color=t_col, fontweight="bold", fontsize=11)
    if idx == 0:
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    if idx >= 6:
        ax.set_xlabel("Ora Solare Italiana (Etc/GMT-1)")

plt.suptitle("Detector v3.3 (15-min AROME 2.5 + ICON-2I + RF + CUSUM) — 8 Giorni Campione 2026", fontsize=14, fontweight="bold", y=0.995)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=140)
plt.close()

ART_PNG = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/65fb9121-266f-4863-b038-500468c90f04/campioni_2026_v33.png"
shutil.copyfile(OUT_PNG, ART_PNG)
print(f"[OK] Grafico salvato in {OUT_PNG} e {ART_PNG}")

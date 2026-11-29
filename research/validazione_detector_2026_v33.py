import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(OUT_DIR, "report_validazione_2026_v33.md")
PLOT_PATH = os.path.join(OUT_DIR, "validazione_2026_cruscotto_v33.png")

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Cruscotto di Validazione Detector v3.3 (15-min Multivariato AROME 2.5 + ICON-2I + RF + CUSUM) — 2026 Cieco")
log("- **Modelli valutati:** AROME 2.5 km (`meteofrance_arome_france`) e ICON-2I 2.2 km (`italia_meteo_arpae_icon_2i`).")
log("- **Risoluzione temporale:** 15 minuti (ora solare italiana `Etc/GMT-1`, interpolazione causale delle curve NWP).")
log("- **Grandezze utilizzate:** vento medio `(u, v)`, direzione circolare, raffiche (`gust`), pressione e `dP_3h`, deficit radiazione solare, umidità (`dRH_3h`), spread 2 modelli.")
log("- **Trigger online:** CUSUM su probabilità di deragliamento `p_fail` con parametri `k = 0.45`, `h = 1.00`.")
log("- **Anti-leakage:** de-biasing climatico (settore x ora) e RandomForest calibrati **esclusivamente sul 2024–2025**; validazione sul **2026 cieco**.")
log("")

# ==============================================================================
# 1. CARICAMENTO DATI LAMMA (15 MIN) + NWP AROME 2.5 & ICON-2I (1H -> 15 MIN)
# ==============================================================================
print("[1/4] Caricamento LaMMA (15 min) e NWP (AROME 2.5 + ICON-2I)...", flush=True)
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

MODELS = {
    "AR25": "meteofrance_arome_france",
    "ICON": "italia_meteo_arpae_icon_2i",
}

nwp_cols = []
for tag, suf in MODELS.items():
    ws_c = f"wind_speed_10m_{suf}"
    dr_c = f"wind_direction_10m_{suf}"
    r = np.deg2rad(nwp[dr_c])
    nwp[f"u_{tag}"] = -nwp[ws_c] * np.sin(r)
    nwp[f"v_{tag}"] = -nwp[ws_c] * np.cos(r)
    nwp[f"gust_{tag}"] = nwp[f"wind_gusts_10m_{suf}"]
    nwp[f"P_{tag}"] = nwp[f"pressure_msl_{suf}"]
    nwp[f"rad_{tag}"] = nwp[f"shortwave_radiation_{suf}"]
    nwp[f"cld_{tag}"] = nwp[f"cloud_cover_{suf}"]
    nwp_cols += [f"u_{tag}", f"v_{tag}", f"gust_{tag}", f"P_{tag}", f"rad_{tag}", f"cld_{tag}"]

nwp15 = nwp[nwp_cols].resample("15min").interpolate(method="time", limit=4).reset_index()

for tag in MODELS:
    nwp15[f"ws_{tag}"] = np.hypot(nwp15[f"u_{tag}"], nwp15[f"v_{tag}"])
    nwp15[f"dir_{tag}"] = (np.rad2deg(np.arctan2(-nwp15[f"u_{tag}"], -nwp15[f"v_{tag}"])) + 360) % 360

df = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
df["year"] = df["dt"].dt.year
df["hour"] = df["dt"].dt.hour
df["hour_float"] = df["dt"].dt.hour + df["dt"].dt.minute / 60.0

# ==============================================================================
# 2. DE-BIASING CLIMATICO + FEATURE MULTIVARIATA + ADDESTRAMENTO RF (2024-2025)
# ==============================================================================
print("[2/4] Calibrazione de-biasing e RandomForest su 2024-2025...", flush=True)

def get_sector(deg):
    s = pd.Series("Calm/Var", index=deg.index)
    s[(deg >= 240) & (deg <= 330)] = "NW_Termica"
    s[(deg > 180) & (deg < 240)]   = "SW_Libeccio"
    s[(deg > 330) | (deg <= 70)]   = "N_NE_Tramontana"
    s[(deg > 70) & (deg <= 180)]   = "E_SE_Scirocco"
    return s

train_mask = df["year"] < 2026

for tag in MODELS:
    df[f"sec_{tag}"] = get_sector(df[f"dir_{tag}"])
    df[f"sec_{tag}"] = np.where(df[f"ws_{tag}"] < 6.0, "Debole_<6kn", df[f"sec_{tag}"])

    tr_sub = df[train_mask & df[f"ws_{tag}"].notna() & df["ws_obs"].notna()].copy()
    tr_sub["du_bias"] = tr_sub["u_obs"] - tr_sub[f"u_{tag}"]
    tr_sub["dv_bias"] = tr_sub["v_obs"] - tr_sub[f"v_{tag}"]
    tr_sub["dg_bias"] = tr_sub["gust_obs"] - tr_sub[f"gust_{tag}"]

    bias_tbl = tr_sub.groupby([f"sec_{tag}", "hour"])[["du_bias", "dv_bias", "dg_bias"]].mean().reset_index()
    df = pd.merge(df, bias_tbl, on=[f"sec_{tag}", "hour"], how="left")
    df["du_bias"] = df["du_bias"].fillna(0.0)
    df["dv_bias"] = df["dv_bias"].fillna(0.0)
    df["dg_bias"] = df["dg_bias"].fillna(0.0)

    df[f"u_deb_{tag}"] = df[f"u_{tag}"] + df["du_bias"]
    df[f"v_deb_{tag}"] = df[f"v_{tag}"] + df["dv_bias"]
    df[f"ws_deb_{tag}"] = np.hypot(df[f"u_deb_{tag}"], df[f"v_deb_{tag}"])
    df[f"dir_deb_{tag}"] = (np.rad2deg(np.arctan2(-df[f"u_deb_{tag}"], -df[f"v_deb_{tag}"])) + 360) % 360
    df[f"gust_deb_{tag}"] = df[f"gust_{tag}"] + df["dg_bias"]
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
df["err_vec_ens_1h"]  = grp_d["err_vec_ens"].transform(lambda s: s.rolling(4, min_periods=1).mean())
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
    e_s = np.where(valid_s, np.hypot(df["u_ens"].shift(-s) - df["u_obs"].shift(-s),
                                     df["v_ens"].shift(-s) - df["v_obs"].shift(-s)), np.nan)
    fut_list.append(e_s)
fut_st = np.column_stack(fut_list)
df["fut_vec3h_ens"] = np.where(~np.all(np.isnan(fut_st), axis=1), np.nanmean(fut_st, axis=1), np.nan)

FEATS = [
    "err_vec_AR25", "err_vec_ICON", "err_vec_ens", "err_vec_min2m",
    "err_vec_ens_30m", "err_vec_ens_1h",
    "err_ws_AR25", "err_ws_ICON", "err_dir_AR25", "err_dir_ICON",
    "err_gust_AR25", "err_gust_ICON",
    "derr_1h", "derr_2h", "err_acc3h", "spread_2m",
    "err_P_abs", "err_dP_3h", "rad_deficit", "mod_am_thermo", "hour_float"
]

tr_cls = df[train_mask & df["hour"].between(8, 16) & df["fut_vec3h_ens"].notna() & df["err_vec_ens"].notna()].copy()
X_tr = tr_cls[FEATS].fillna(0.0).values
y_tr = (tr_cls["fut_vec3h_ens"] >= 5.5).astype(int).values

rf = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=80, random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)

X_all = df[FEATS].fillna(0.0).values
df["p_fail_v33"] = rf.predict_proba(X_all)[:, 1]
df["Aff_v33"] = np.clip(100.0 * (1.0 - df["p_fail_v33"]), 5.0, 98.0)

# ==============================================================================
# 3. VALIDAZIONE CIECA 2026 (CUSUM k=0.45, h=1.00)
# ==============================================================================
print("[3/4] Validazione cieca su 2026...", flush=True)
CUSUM_K = 0.45
CUSUM_H = 1.00
FAIL_THR = 6.5

df26 = df[df["year"] == 2026].copy()
recs = []

for dt_str, grp in df26.groupby("date"):
    w10_18 = grp[grp["hour"].between(10, 18) & grp["ws_obs"].notna() & grp["ws_ens"].notna()]
    if len(w10_18) < 28:
        continue
    vrms = float(np.sqrt(np.mean((w10_18["u_ens"] - w10_18["u_obs"])**2 + (w10_18["v_ens"] - w10_18["v_obs"])**2)))
    bias = float(np.mean(w10_18["ws_ens"] - w10_18["ws_obs"]))
    op = grp[grp["hour_float"].between(9.0, 16.75) & grp["Aff_v33"].notna()].sort_values("dt").copy()
    if len(op) < 16:
        continue

    hr_err = w10_18.groupby("hour").apply(
        lambda g: float(np.hypot(g["u_ens"].mean() - g["u_obs"].mean(), g["v_ens"].mean() - g["v_obs"].mean()))
    )
    fail_hrs = hr_err[hr_err >= FAIL_THR].index.tolist()
    first_fail = float(fail_hrs[0]) if fail_hrs else np.nan

    p = (100.0 - op["Aff_v33"].values) / 100.0
    s = 0.0
    sv = []
    for pi in p:
        s = max(0.0, s + (pi - CUSUM_K))
        sv.append(s)
    op["cusum"] = sv
    al_hrs = op.loc[op["cusum"] >= CUSUM_H, "hour_float"].tolist()

    recs.append({
        "Data": dt_str,
        "Max_R": round(float(w10_18["ws_obs"].max()), 2),
        "VRMS_Netto": round(vrms, 2),
        "Bias_Netto": round(bias, 2),
        "Derail": int(vrms >= FAIL_THR),
        "Gray": int(5.5 <= vrms < FAIL_THR),
        "Aff_Min%": round(float(op["Aff_v33"].min()), 1),
        "CUSUM_Max": round(float(op["cusum"].max()), 2),
        "Ora_All": round(al_hrs[0], 2) if al_hrs else np.nan,
        "Ora_Guasto": first_fail,
    })

vdf = pd.DataFrame(recs).sort_values("Data").reset_index(drop=True)
auc = roc_auc_score(vdf["Derail"], vdf["CUSUM_Max"])
al = vdf["Ora_All"].notna()
tp = int(((vdf["Derail"] == 1) & al).sum())
fn = int(((vdf["Derail"] == 1) & ~al).sum())
fp_tot = int(((vdf["Derail"] == 0) & al).sum())
fp_gray = int(((vdf["Gray"] == 1) & al).sum())
fp_net = int(((vdf["Derail"] == 0) & (vdf["Gray"] == 0) & al).sum())
pod = 100 * tp / (tp + fn)
far_tot = 100 * fp_tot / (tp + fp_tot) if (tp + fp_tot) > 0 else 0.0
far_net = 100 * fp_net / (tp + fp_net) if (tp + fp_net) > 0 else 0.0
csi = 100 * tp / (tp + fp_tot + fn)
tp_df = vdf[(vdf["Derail"] == 1) & al & vdf["Ora_Guasto"].notna()]
lead_h = float((tp_df["Ora_Guasto"] - tp_df["Ora_All"]).mean()) if len(tp_df) > 0 else np.nan

log(f"## 1. Metriche Operative v3.3 — Tutto il 2026 Cieco (N = {len(vdf)} giorni)")
log(f"- **Deragliamenti reali (`VRMS_Netto >= {FAIL_THR} kn`):** `{vdf['Derail'].sum()}` giorni (`{100*vdf['Derail'].mean():.1f}%`) | **Zona grigia (`5.5–6.5 kn`):** `{vdf['Gray'].sum()}` giorni.")
log(f"- **ROC-AUC giornaliera (CUSUM Max):** **`{auc:.3f}`** (baseline v3.1: `0.964`)")
log(f"- **POD:** **`{pod:.1f}%`** (`{tp}/{tp+fn}`) | **FAR Netto (`< 5.5 kn`):** **`{far_net:.1f}%`** (`{fp_net}` FP, baseline v3.1: `3.3%`)")
log(f"- **CSI:** **`{csi:.1f}%`** (baseline v3.1: `63.7%`) | **Lead Time (`Anticipo_h`):** **`{lead_h:+.2f} h`** (baseline v3.1: `-1.34 h`)")
log("")

log("## 2. Falsi Allarmi Netti (VRMS_Netto < 5.5 kn)")
fp_df = vdf[(vdf["Derail"] == 0) & (vdf["Gray"] == 0) & al]
log("```text")
log(fp_df[["Data", "Max_R", "VRMS_Netto", "Bias_Netto", "Aff_Min%", "CUSUM_Max", "Ora_All"]].to_string(index=False) if len(fp_df) else "Nessun falso allarme netto.")
log("```")
log("")

SAMPLES = ["2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
           "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08"]
SAMPLE_EXP = {"2026-05-02": 0, "2026-05-07": 0, "2026-05-08": 1, "2026-05-17": 0,
              "2026-05-18": 0, "2026-06-22": 1, "2026-07-31": 0, "2026-10-08": 1}
sdf = vdf[vdf["Data"].isin(SAMPLES)].copy()
sdf["Esito"] = [
    "OK" if int(pd.notna(r["Ora_All"])) == SAMPLE_EXP[r["Data"]] else "FAIL"
    for _, r in sdf.iterrows()
]
log(f"## 3. Pagella sugli 8 Giorni Campione ({(sdf['Esito']=='OK').sum()}/8)")
log("```text")
log(sdf[["Data", "Max_R", "VRMS_Netto", "Derail", "Aff_Min%", "CUSUM_Max", "Ora_All", "Ora_Guasto", "Esito"]].to_string(index=False))
log("```")
log("")

imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False).head(10)
log("## 4. Top 10 Feature Importance (RandomForest 15-min)")
log("```text")
for k, v in imp.items():
    log(f"{k:20s}: {v:.4f}")
log("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")

# ==============================================================================
# 4. CRUSCOTTO GRAFICO v3.3
# ==============================================================================
print("[4/4] Generazione cruscotto grafico v3.3...", flush=True)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel 1: ROC Curve
fpr, tpr, _ = roc_curve(vdf["Derail"], vdf["CUSUM_Max"])
axes[0].plot(fpr, tpr, lw=2.5, color="#1f77b4", label=f"v3.3 15m RF+CUSUM (AUC = {auc:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[0].set_title("Curva ROC — 2026 Cieco")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

# Panel 2: CUSUM_Max vs VRMS_Netto
colors = np.where(vdf["Derail"] == 1, "#d62728", np.where(vdf["Gray"] == 1, "#ff7f0e", "#2ca02c"))
axes[1].scatter(vdf["VRMS_Netto"], vdf["CUSUM_Max"], c=colors, alpha=0.7, edgecolors="k", linewidth=0.3)
axes[1].axvline(FAIL_THR, color="red", linestyle="--", label="Soglia Deragliamento (6.5 kn)")
axes[1].axhline(CUSUM_H, color="navy", linestyle="--", label=f"Soglia CUSUM (h={CUSUM_H})")
axes[1].set_title("CUSUM Max vs VRMS Netto (10-18h)")
axes[1].set_xlabel("VRMS Netto (kn)")
axes[1].set_ylabel("CUSUM Max")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

# Panel 3: Top 8 Feature Importances
imp8 = imp.head(8)[::-1]
axes[2].barh(imp8.index, imp8.values, color="#4c72b0")
axes[2].set_title("Top 8 Feature Importance (RF 15m)")
axes[2].set_xlabel("Importanza")
axes[2].grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
plt.close()

print(f"\n[OK] Report v3.3 salvato in: {REPORT_PATH}")
print(f"[OK] Cruscotto v3.3 salvato in: {PLOT_PATH}")

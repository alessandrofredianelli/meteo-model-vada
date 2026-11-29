import os
import shutil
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

REPORT_PATH = os.path.join(OUT_DIR, "report_validazione_2026_v34.md")
PLOT_ROC_PATH = os.path.join(OUT_DIR, "validazione_2026_cruscotto_v34.png")
PLOT_SAMPLES_PATH = os.path.join(OUT_DIR, "campioni_2026_v34.png")

# ==============================================================================
# PARAMETRI ESPLICITI v3.4 (GEMINI.md: Divieto di decisioni silenziose)
# ==============================================================================
CUSUM_K = 0.45
CUSUM_H = {"AR25": 1.00, "ICON": 1.50}
FAIL_THR = 6.5

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Cruscotto di Validazione Detector v3.4 (Due Semafori Indipendenti 15-min: AROME 2.5 + ICON-2I) — 2026 Cieco")
log("- **Architettura:** due detector indipendenti a passo **15 minuti** (ora solare italiana `Etc/GMT-1`), uno per **AROME 2.5 km** e uno per **ICON-2I 2.2 km**.")
log("- **Grandezze per modello:** vento medio `(u, v)`, direzione circolare, raffiche (`gust`), pressione e `dP_3h`, deficit radiazione solare, umidità (`dRH_3h`).")
log(f"- **Trigger online CUSUM:** `k = {CUSUM_K}`, `h_AR25 = {CUSUM_H['AR25']:.2f}`, `h_ICON = {CUSUM_H['ICON']:.2f}`.")
log("- **Anti-leakage:** de-biasing climatico (settore x ora) e RandomForest calibrati **esclusivamente sul 2024–2025**; validazione sul **2026 cieco**.")
log("")

# ==============================================================================
# 1. CARICAMENTO DATI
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
grp_d = df.groupby("date")
df["dWS_obs_3h"] = grp_d["ws_obs"].diff(12)
df["dP_obs_3h"] = grp_d["P_obs"].diff(12)
df["dRH_obs_3h"] = grp_d["RH_obs"].diff(12)
is_am = (df["hour"] <= 12).astype(float)
df["mod_am_thermo"] = is_am * (
    np.maximum(0.0, (-df["dRH_obs_3h"] - 4.5) / 8.0).fillna(0.0) +
    np.maximum(0.0, (df["dP_obs_3h"] - 1.0) / 1.0).fillna(0.0)
)

# ==============================================================================
# 2. ADDESTRAMENTO INDIPENDENTE SU 2024-2025
# ==============================================================================
print("[2/4] Calibrazione de-biasing e RandomForest indipendenti (2024-2025)...", flush=True)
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

    df[f"err_vec_{tag}"] = np.hypot(df["u_obs"] - df[f"u_deb_{tag}"], df["v_obs"] - df[f"v_deb_{tag}"])
    df[f"err_ws_{tag}"] = np.abs(df["ws_obs"] - df[f"ws_deb_{tag}"])
    ang = np.abs(df["dir_obs"] - df[f"dir_deb_{tag}"]) % 360
    df[f"err_dir_{tag}"] = np.minimum(ang, 360 - ang)
    df[f"err_gust_{tag}"] = np.abs(df["gust_obs"] - df[f"gust_deb_{tag}"])

    gd = df.groupby("date")
    df[f"err_vec_30m_{tag}"] = gd[f"err_vec_{tag}"].transform(lambda s: s.rolling(2, min_periods=1).mean())
    df[f"err_vec_1h_{tag}"] = gd[f"err_vec_{tag}"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    df[f"derr_1h_{tag}"] = gd[f"err_vec_{tag}"].diff(4).fillna(0.0)
    df[f"derr_2h_{tag}"] = gd[f"err_vec_{tag}"].diff(8).clip(lower=0.0).fillna(0.0)
    df[f"err_acc3h_{tag}"] = np.abs(gd[f"ws_deb_{tag}"].diff(12) - df["dWS_obs_3h"])

    p_off = (df.loc[train_mask, "P_obs"] - df.loc[train_mask, f"P_{tag}"]).mean()
    df[f"err_P_abs_{tag}"] = np.abs((df["P_obs"] - p_off) - df[f"P_{tag}"])
    df[f"err_dP_3h_{tag}"] = np.abs(df["dP_obs_3h"] - gd[f"P_{tag}"].diff(12))
    df[f"rad_def_{tag}"] = np.maximum(0.0, df[f"rad_{tag}"] - df["rad_obs"]) / (df[f"rad_{tag}"] + 80.0)

    fut_list = []
    for s in [4, 8, 12]:
        is_c = (df["dt"].shift(-s) - df["dt"]) == pd.Timedelta(minutes=15 * s)
        valid_s = is_c & df[f"u_deb_{tag}"].shift(-s).notna() & df["u_obs"].shift(-s).notna()
        fut_list.append(np.where(valid_s, np.hypot(df[f"u_deb_{tag}"].shift(-s) - df["u_obs"].shift(-s),
                                                   df[f"v_deb_{tag}"].shift(-s) - df["v_obs"].shift(-s)), np.nan))
    fut_st = np.column_stack(fut_list)
    df[f"fut_vec3h_{tag}"] = np.where(~np.all(np.isnan(fut_st), axis=1), np.nanmean(fut_st, axis=1), np.nan)

    feats_m = [
        f"err_vec_{tag}", f"err_vec_30m_{tag}", f"err_vec_1h_{tag}",
        f"err_ws_{tag}", f"err_dir_{tag}", f"err_gust_{tag}",
        f"derr_1h_{tag}", f"derr_2h_{tag}", f"err_acc3h_{tag}",
        f"err_P_abs_{tag}", f"err_dP_3h_{tag}", f"rad_def_{tag}",
        "mod_am_thermo", "hour_float"
    ]
    tr_cls = df[train_mask & df["hour"].between(8, 16) & df[f"fut_vec3h_{tag}"].notna() & df[f"err_vec_{tag}"].notna()].copy()
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=80, random_state=42, n_jobs=-1)
    rf.fit(tr_cls[feats_m].fillna(0.0).values, (tr_cls[f"fut_vec3h_{tag}"] >= 5.5).astype(int).values)
    df[f"p_fail_{tag}"] = rf.predict_proba(df[feats_m].fillna(0.0).values)[:, 1]
    df[f"Aff_{tag}"] = np.clip(100.0 * (1.0 - df[f"p_fail_{tag}"]), 5.0, 98.0)

# ==============================================================================
# 3. VALIDAZIONE CIECA 2026
# ==============================================================================
print("[3/4] Validazione cieca su 2026...", flush=True)
df26 = df[df["year"] == 2026].copy()

def eval_single(tag):
    h_thr = CUSUM_H[tag]
    recs = []
    for dt_str, grp in df26.groupby("date"):
        w10_18 = grp[grp["hour"].between(10, 18) & grp["ws_obs"].notna() & grp[f"ws_deb_{tag}"].notna()]
        if len(w10_18) < 28:
            continue
        vrms = float(np.sqrt(np.mean((w10_18[f"u_deb_{tag}"] - w10_18["u_obs"])**2 + (w10_18[f"v_deb_{tag}"] - w10_18["v_obs"])**2)))
        op = grp[grp["hour_float"].between(9.0, 16.75) & grp[f"Aff_{tag}"].notna()].sort_values("dt").copy()
        if len(op) < 16:
            continue
        hr_err = w10_18.groupby("hour").apply(
            lambda g: float(np.hypot(g[f"u_deb_{tag}"].mean() - g["u_obs"].mean(), g[f"v_deb_{tag}"].mean() - g["v_obs"].mean()))
        )
        fail_hrs = hr_err[hr_err >= FAIL_THR].index.tolist()
        first_fail = float(fail_hrs[0]) if fail_hrs else np.nan
        p = op[f"p_fail_{tag}"].values
        s = 0.0; sv = []
        for pi in p:
            s = max(0.0, s + (pi - CUSUM_K))
            sv.append(s)
        op["cusum"] = sv
        al_hrs = op.loc[op["cusum"] >= h_thr, "hour_float"].tolist()
        recs.append({
            "Data": dt_str, "VRMS": round(vrms, 2), "Derail": int(vrms >= FAIL_THR),
            "Gray": int(5.5 <= vrms < FAIL_THR), "CUSUM_Max": round(float(op["cusum"].max()), 2),
            "Ora_All": round(al_hrs[0], 2) if al_hrs else np.nan, "Ora_Guasto": first_fail
        })
    v = pd.DataFrame(recs)
    auc = roc_auc_score(v["Derail"], v["CUSUM_Max"])
    al = v["Ora_All"].notna()
    tp = int(((v["Derail"] == 1) & al).sum())
    fn = int(((v["Derail"] == 1) & ~al).sum())
    fp_net = int(((v["Derail"] == 0) & (v["Gray"] == 0) & al).sum())
    fp_tot = int(((v["Derail"] == 0) & al).sum())
    pod = 100 * tp / (tp + fn)
    far_net = 100 * fp_net / (tp + fp_net) if (tp + fp_net) > 0 else 0.0
    csi = 100 * tp / (tp + fp_tot + fn)
    tp_df = v[(v["Derail"] == 1) & al & v["Ora_Guasto"].notna()]
    lead = float((tp_df["Ora_Guasto"] - tp_df["Ora_All"]).mean()) if len(tp_df) > 0 else np.nan
    return v, {
        "Semaforo": tag, "h_CUSUM": h_thr, "Derail_N": int(v["Derail"].sum()),
        "ROC_AUC": round(auc, 3), "POD%": round(pod, 1), "FAR_Net%": round(far_net, 1),
        "FP_Net": fp_net, "CSI%": round(csi, 1), "Lead_h": round(lead, 2)
    }

v_ar, m_ar = eval_single("AR25")
v_ic, m_ic = eval_single("ICON")

log("## 1. Metriche Operative v3.4 — Tutto il 2026 Cieco (N = 290 giorni)")
log("```text")
log(pd.DataFrame([m_ar, m_ic]).to_string(index=False))
log("```")
log("")

SAMPLES = ["2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
           "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08"]
mrg = pd.merge(
    v_ar[["Data", "VRMS", "Derail", "Ora_All"]],
    v_ic[["Data", "VRMS", "Derail", "Ora_All"]],
    on="Data", suffixes=("_AR25", "_ICON")
)
log("## 2. Pagella sugli 8 Giorni Campione (Semafori Indipendenti)")
log("```text")
log(mrg[mrg["Data"].isin(SAMPLES)].to_string(index=False))
log("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")

# ==============================================================================
# 4. GRAFICI v3.4: CRUSCOTTO ROC + 8 GIORNI CAMPIONE DOPPIO SEMAFORO
# ==============================================================================
print("[4/4] Generazione cruscotti grafici v3.4...", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for tag, vdf, col in [("AROME 2.5", v_ar, "#1f77b4"), ("ICON-2I", v_ic, "#2ca02c")]:
    fpr, tpr, _ = roc_curve(vdf["Derail"], vdf["CUSUM_Max"])
    auc_v = roc_auc_score(vdf["Derail"], vdf["CUSUM_Max"])
    axes[0].plot(fpr, tpr, lw=2.2, color=col, label=f"{tag} (AUC = {auc_v:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
axes[0].set_title("Curva ROC Semafori Indipendenti — 2026 Cieco")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

axes[1].scatter(v_ar["VRMS"], v_ar["CUSUM_Max"], alpha=0.65, color="#1f77b4", label="AROME 2.5", edgecolors="k", lw=0.3)
axes[1].scatter(v_ic["VRMS"], v_ic["CUSUM_Max"], alpha=0.55, color="#2ca02c", marker="^", label="ICON-2I", edgecolors="k", lw=0.3)
axes[1].axvline(FAIL_THR, color="red", linestyle="--", label="Deragliamento (6.5 kn)")
axes[1].axhline(CUSUM_H["AR25"], color="#1f77b4", linestyle=":", label=f"Soglia AR25 ({CUSUM_H['AR25']})")
axes[1].axhline(CUSUM_H["ICON"], color="#2ca02c", linestyle=":", label=f"Soglia ICON ({CUSUM_H['ICON']})")
axes[1].set_title("CUSUM Max vs VRMS Netto per Modello")
axes[1].set_xlabel("VRMS Netto (kn)")
axes[1].set_ylabel("CUSUM Max")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PLOT_ROC_PATH, dpi=140)
plt.close()

# Grafico 8 campioni con doppio semaforo
fig, axes = plt.subplots(4, 2, figsize=(16, 18), sharex=True)
for idx, d_str in enumerate(SAMPLES):
    ax = axes[idx // 2, idx % 2]
    grp = df[df["date"] == d_str].sort_values("dt").copy()
    op = grp[grp["hour_float"].between(9.0, 16.75)].copy()
    for tag in MODELS:
        s = 0.0; sv = []
        for pi in op[f"p_fail_{tag}"].values:
            s = max(0.0, s + (pi - CUSUM_K))
            sv.append(s)
        op[f"cusum_{tag}"] = sv

    sub = grp[grp["hour_float"].between(8.0, 20.0)]
    ax.plot(sub["hour_float"], sub["ws_obs"], color="black", lw=2.2, label="LaMMA Reale (15m)")
    ax.plot(sub["hour_float"], sub["ws_deb_AR25"], "--", color="#1f77b4", lw=1.6, label="AROME 2.5")
    ax.plot(sub["hour_float"], sub["ws_deb_ICON"], ":", color="#2ca02c", lw=1.8, label="ICON-2I")
    ax.set_ylim(0, 28)
    ax.set_ylabel("Vento (kn)")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(op["hour_float"], op["cusum_AR25"], color="#1f77b4", lw=1.5, alpha=0.75, label="CUSUM AR25")
    ax2.plot(op["hour_float"], op["cusum_ICON"], color="#2ca02c", lw=1.5, alpha=0.75, label="CUSUM ICON")
    ax2.axhline(CUSUM_H["AR25"], color="#1f77b4", ls="--", lw=0.8, alpha=0.5)
    ax2.axhline(CUSUM_H["ICON"], color="#2ca02c", ls="--", lw=0.8, alpha=0.5)
    ax2.set_ylim(0, max(2.2, op[["cusum_AR25", "cusum_ICON"]].max().max() * 1.15))
    ax2.set_ylabel("CUSUM")

    al_ar = op.loc[op["cusum_AR25"] >= CUSUM_H["AR25"], "hour_float"].tolist()
    al_ic = op.loc[op["cusum_ICON"] >= CUSUM_H["ICON"], "hour_float"].tolist()
    lbls = []
    if al_ar:
        hh, mm = int(al_ar[0]), int(round((al_ar[0] % 1) * 60))
        ax.axvline(al_ar[0], color="#1f77b4", lw=1.8, alpha=0.85)
        lbls.append(f"AR25:{hh:02d}:{mm:02d}")
    if al_ic:
        hh, mm = int(al_ic[0]), int(round((al_ic[0] % 1) * 60))
        ax.axvline(al_ic[0], color="#2ca02c", lw=1.8, alpha=0.85)
        lbls.append(f"ICON:{hh:02d}:{mm:02d}")

    st_txt = " | ".join(lbls) if lbls else "ENTRAMBI IN BOLLA"
    t_col = "#b2182b" if lbls else "#1b7837"
    ax.set_title(f"{d_str} — {st_txt}", color=t_col, fontweight="bold", fontsize=11)
    if idx == 0:
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5)
    if idx >= 6:
        ax.set_xlabel("Ora Solare Italiana (Etc/GMT-1)")

plt.suptitle("Detector v3.4 (Due Semafori Indipendenti 15-min) — 8 Giorni Campione 2026", fontsize=14, fontweight="bold", y=0.995)
plt.tight_layout()
plt.savefig(PLOT_SAMPLES_PATH, dpi=140)
plt.close()

ART_SAMPLES = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/65fb9121-266f-4863-b038-500468c90f04/campioni_2026_v34.png"
shutil.copyfile(PLOT_SAMPLES_PATH, ART_SAMPLES)
print(f"\n[OK] Report v3.4: {REPORT_PATH}")
print(f"[OK] Cruscotto v3.4: {PLOT_ROC_PATH}")
print(f"[OK] Campioni v3.4: {PLOT_SAMPLES_PATH}")

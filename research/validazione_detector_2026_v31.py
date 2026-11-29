import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    from google.colab import drive
    if not os.path.exists("/content/drive"):
        drive.mount("/content/drive")
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(OUT_DIR, "report_validazione_2026_v31.md")

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Cruscotto di Validazione Detector v3.1 (Persistenza 2h + Soglia 45-50% + Zona Grigia + Anti-Warning) — 2026 Cieco")
log("- **Modelli valutati:** AROME HD (1.3 km), AROME (2.5 km), ICON-2I (2.2 km).")
log("- **Anti-leakage:** de-biasing climatico (settore x ora) e pesi calibrati **esclusivamente sul 2024-2025**; validazione sul **2026 cieco**.")
log("")

# ==============================================================================
# 1. CARICAMENTO DATI LAMMA + NWP 3 MODELLI (2024 - 2026)
# ==============================================================================
print("[1/4] Caricamento dati reali LaMMA Vada e archivio NWP 3 modelli...", flush=True)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
lamma["dt_hour"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S").dt.floor("h")
lamma["ws_kn"] = lamma["Velocità_del_Vento_Media_[m/s]"] * 1.94384
rad_l = np.deg2rad(lamma["Direzione_Prevalente_del_Vento_[deg]"])
lamma["u_l"] = -lamma["ws_kn"] * np.sin(rad_l)
lamma["v_l"] = -lamma["ws_kn"] * np.cos(rad_l)

def fcol(cols, keys):
    return next((c for c in cols if all(k in c.lower() for k in keys)), None)

c_rh   = fcol(lamma.columns, ["umid"])
c_pres = fcol(lamma.columns, ["press"])

agg = {"ws_obs": ("ws_kn", "mean"), "u_obs": ("u_l", "mean"), "v_obs": ("v_l", "mean")}
if c_rh:   agg["RH_obs"] = (c_rh, "mean")
if c_pres: agg["P_obs"]  = (c_pres, "mean")

obs = lamma.groupby("dt_hour").agg(**agg).reset_index().sort_values("dt_hour").reset_index(drop=True)
obs["dir_obs"] = (np.rad2deg(np.arctan2(-obs["u_obs"], -obs["v_obs"])) + 360) % 360

nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt_hour"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates(subset=["dt_hour"]).sort_values("dt_hour").reset_index(drop=True)

df = pd.merge(obs, nwp, on="dt_hour", how="inner").sort_values("dt_hour").reset_index(drop=True)
df["date"] = df["dt_hour"].dt.strftime("%Y-%m-%d")
df["year"] = df["dt_hour"].dt.year
df["hour"] = df["dt_hour"].dt.hour

MODELS = {
    "AR_HD": "meteofrance_arome_france_hd",
    "AR25":  "meteofrance_arome_france",
    "ICON":  "italia_meteo_arpae_icon_2i",
}

for tag, suf in MODELS.items():
    ws_c = f"wind_speed_10m_{suf}"
    dr_c = f"wind_direction_10m_{suf}"
    df[f"ws_{tag}"]  = df[ws_c]
    df[f"dir_{tag}"] = df[dr_c]
    r = np.deg2rad(df[dr_c])
    df[f"u_{tag}"]   = -df[ws_c] * np.sin(r)
    df[f"v_{tag}"]   = -df[ws_c] * np.cos(r)

# ==============================================================================
# 2. DE-BIASING CLIMATICO + DETECTOR v3.1 (ANTI-WARNING + CEDIMENTI TARDIVI)
# ==============================================================================
print("[2/4] Calibrazione Detector v3.1 su 2024-2025...", flush=True)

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

    bias_tbl = tr_sub.groupby([f"sec_{tag}", "hour"])[["du_bias", "dv_bias"]].mean().reset_index()
    df = pd.merge(df, bias_tbl, on=[f"sec_{tag}", "hour"], how="left")
    df["du_bias"] = df["du_bias"].fillna(0.0)
    df["dv_bias"] = df["dv_bias"].fillna(0.0)

    df[f"u_deb_{tag}"] = df[f"u_{tag}"] + df["du_bias"]
    df[f"v_deb_{tag}"] = df[f"v_{tag}"] + df["dv_bias"]
    df[f"ws_deb_{tag}"] = np.hypot(df[f"u_deb_{tag}"], df[f"v_deb_{tag}"])
    df.drop(columns=["du_bias", "dv_bias"], inplace=True)

df["dRH_obs_3h"] = df.groupby("date")["RH_obs"].diff(3)
df["dP_obs_3h"]  = df.groupby("date")["P_obs"].diff(3)
df["dWS_obs_3h"] = df.groupby("date")["ws_obs"].diff(3)

u_st = np.column_stack([df["u_deb_AR_HD"], df["u_deb_AR25"], df["u_deb_ICON"]])
v_st = np.column_stack([df["v_deb_AR_HD"], df["v_deb_AR25"], df["v_deb_ICON"]])
n_valid_3m = np.sum(~np.isnan(u_st), axis=1)
std_u = np.where(n_valid_3m >= 2, np.nanstd(u_st, axis=1), 0.0)
std_v = np.where(n_valid_3m >= 2, np.nanstd(v_st, axis=1), 0.0)
df["spread_wind_3m"] = np.hypot(std_u, std_v)

is_morning = (df["hour"] <= 12).astype(float)
mod_am_thermo = is_morning * (
    np.maximum(0.0, (-df["dRH_obs_3h"] - 4.5) / 8.0).fillna(0.0) +
    np.maximum(0.0, (df["dP_obs_3h"] - 1.0) / 1.0).fillna(0.0)
)

for tag in MODELS:
    err_vec_deb_h = []
    for h in range(1, 4):
        is_c = (df["dt_hour"].shift(-h) - df["dt_hour"]) == pd.Timedelta(hours=h)
        u_fut = df[f"u_deb_{tag}"].shift(-h)
        v_fut = df[f"v_deb_{tag}"].shift(-h)
        uo_fut = df["u_obs"].shift(-h)
        vo_fut = df["v_obs"].shift(-h)
        valid_h = is_c & u_fut.notna() & uo_fut.notna()
        e_deb = np.where(valid_h, np.hypot(u_fut - uo_fut, v_fut - vo_fut), np.nan)
        err_vec_deb_h.append(e_deb)

    err_stack = np.column_stack(err_vec_deb_h)
    has_any_fut = ~np.all(np.isnan(err_stack), axis=1)
    df[f"fut_vec3h_deb_{tag}"] = np.where(has_any_fut, np.nanmean(err_stack, axis=1), np.nan)

    df[f"err_vec0_deb_{tag}"] = np.hypot(df["u_obs"] - df[f"u_deb_{tag}"], df["v_obs"] - df[f"v_deb_{tag}"])
    derr_2h = df.groupby("date")[f"err_vec0_deb_{tag}"].diff(2).clip(lower=0.0).fillna(0.0)
    df[f"derr_vec2h_deb_{tag}"] = derr_2h

    dws_deb_3h = df.groupby("date")[f"ws_deb_{tag}"].diff(3)
    df[f"err_acc3h_deb_{tag}"] = np.abs(dws_deb_3h - df["dWS_obs_3h"])
    df[f"mod_am_{tag}"] = mod_am_thermo

    feat_cols = [
        f"err_vec0_deb_{tag}",
        f"derr_vec2h_deb_{tag}",
        f"err_acc3h_deb_{tag}",
        "spread_wind_3m",
        f"mod_am_{tag}",
    ]

    tr_cls = df[
        train_mask & df["hour"].between(8, 16) &
        df[f"fut_vec3h_deb_{tag}"].notna() & df[f"err_vec0_deb_{tag}"].notna()
    ].copy()
    X_tr = tr_cls[feat_cols].fillna(0.0).values
    y_tr = (tr_cls[f"fut_vec3h_deb_{tag}"] >= 5.5).astype(int).values

    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(X_tr, y_tr)

    X_all = df[feat_cols].fillna(0.0).values
    p_fail = clf.predict_proba(X_all)[:, 1]
    aff = np.clip(100.0 * (1.0 - p_fail), 5.0, 98.0)
    df[f"Aff_{tag}"] = np.where(df[f"ws_{tag}"].notna(), aff, np.nan)

    c_scores = np.column_stack([
        (df[f"err_vec0_deb_{tag}"].fillna(0) + 0.7 * df[f"derr_vec2h_deb_{tag}"].fillna(0)) / 4.5,
        df[f"err_acc3h_deb_{tag}"].fillna(0) / 3.5,
        df["spread_wind_3m"].fillna(0) / 2.5,
        mod_am_thermo.values * 0.8,
    ])
    c_names = ["Vento_Suolo", "Accel_3h", "Spread_3Mod", "Termo_Baro_AM"]
    df[f"Causa_{tag}"] = [
        c_names[i] if np.max(c_scores[k]) > 0.75 else "In_Bolla"
        for k, i in enumerate(np.argmax(c_scores, axis=1))
    ]

# ==============================================================================
# 3. VALIDAZIONE CON PERSISTENZA 2H + SOGLIA 45-50% + ZONA GRIGIA (5.5 - 6.5 KN)
# ==============================================================================
print("[3/4] Calcolo matrice di confusione, persistenza 2h e analisi casi limite sul 2026...", flush=True)

df26 = df[df["year"] == 2026].copy()
day_records = []

for dt_str, grp in df26.groupby("date"):
    w10_18 = grp[grp["hour"].between(10, 18) & grp["ws_obs"].notna() & grp["ws_deb_AR_HD"].notna()]
    if len(w10_18) < 7:
        continue

    vrms_raw_hd = float(np.sqrt(np.mean((w10_18["u_AR_HD"] - w10_18["u_obs"])**2 + (w10_18["v_AR_HD"] - w10_18["v_obs"])**2)))
    vrms_deb_hd = float(np.sqrt(np.mean((w10_18["u_deb_AR_HD"] - w10_18["u_obs"])**2 + (w10_18["v_deb_AR_HD"] - w10_18["v_obs"])**2)))
    bias_deb_hd = float(np.mean(w10_18["ws_deb_AR_HD"] - w10_18["ws_obs"]))

    op_win = grp[grp["hour"].between(9, 16) & grp["Aff_AR_HD"].notna()].sort_values("hour").copy()
    if len(op_win) < 4:
        continue

    op_win["aff_roll2h"] = op_win["Aff_AR_HD"].rolling(2, min_periods=2).mean()
    op_win["aff_max2h"]  = op_win["Aff_AR_HD"].rolling(2, min_periods=2).max()

    aff_min_op    = float(op_win["Aff_AR_HD"].min())
    aff_med_op    = float(op_win["Aff_AR_HD"].mean())
    aff_roll2_min = float(op_win["aff_roll2h"].min()) if op_win["aff_roll2h"].notna().any() else aff_min_op
    aff_2cons_min = float(op_win["aff_max2h"].min()) if op_win["aff_max2h"].notna().any() else aff_min_op

    h_min48   = op_win[op_win["Aff_AR_HD"] < 48.0]["hour"].tolist()
    h_roll48  = op_win[op_win["aff_roll2h"] < 48.0]["hour"].tolist()
    h_2cons50 = op_win[op_win["aff_max2h"] < 50.0]["hour"].tolist()
    h_2cons48 = op_win[op_win["aff_max2h"] < 48.0]["hour"].tolist()

    err_inst = np.hypot(w10_18["u_deb_AR_HD"] - w10_18["u_obs"], w10_18["v_deb_AR_HD"] - w10_18["v_obs"])
    fail_hrs = w10_18.loc[err_inst >= 6.5, "hour"].tolist()
    first_fail_hr = fail_hrs[0] if fail_hrs else np.nan

    worst_row = op_win.loc[op_win["Aff_AR_HD"].idxmin()]

    day_records.append({
        "date": dt_str,
        "ws_obs_max": float(w10_18["ws_obs"].max()),
        "vrms_raw_hd": vrms_raw_hd,
        "vrms_deb_hd": vrms_deb_hd,
        "bias_deb_hd": bias_deb_hd,
        "aff_min_op": aff_min_op,
        "aff_med_op": aff_med_op,
        "aff_roll2_min": aff_roll2_min,
        "aff_2cons_min": aff_2cons_min,
        "h_min48": h_min48[0] if h_min48 else np.nan,
        "h_roll48": h_roll48[0] if h_roll48 else np.nan,
        "h_2cons50": h_2cons50[0] if h_2cons50 else np.nan,
        "h_2cons48": h_2cons48[0] if h_2cons48 else np.nan,
        "first_fail_hr": first_fail_hr,
        "dom_cause": worst_row["Causa_AR_HD"],
    })

vdf = pd.DataFrame(day_records).sort_values("date").reset_index(drop=True)
FAIL_THR = 6.5
vdf["is_derail"] = (vdf["vrms_deb_hd"] >= FAIL_THR).astype(int)
vdf["is_gray"]   = ((vdf["vrms_deb_hd"] >= 5.5) & (vdf["vrms_deb_hd"] < FAIL_THR)).astype(int)

log(f"## 1. Matrice di Confusione e Indici Operativi v3.1 — Tutto il 2026 (N = {len(vdf)} giorni)")
log(f"- **Deragliamenti reali (`VRMS_Netto >= {FAIL_THR} kn`):** `{vdf['is_derail'].sum()}` giorni (`{100*vdf['is_derail'].mean():.1f}%`) | **Zona grigia (`5.5 - 6.5 kn`):** `{vdf['is_gray'].sum()}` giorni.")
log(f"- **ROC-AUC giornaliera (Media Mobile 2h Minima):** `{roc_auc_score(vdf['is_derail'], 100.0 - vdf['aff_roll2_min']):.3f}`")
log(f"- **ROC-AUC giornaliera (2 Ore Consecutive Sotto Soglia):** `{roc_auc_score(vdf['is_derail'], 100.0 - vdf['aff_2cons_min']):.3f}`")
log("")

cm_rows = []
for rule_name, alarm_mask, lt_col in [
    ("1. Istantaneo Min < 48% (soglia rivista)",    vdf["aff_min_op"] < 48.0,    "h_min48"),
    ("2. Media Mobile 2h < 50%",                   vdf["aff_roll2_min"] < 50.0, "h_roll48"),
    ("3. Media Mobile 2h < 48%",                   vdf["aff_roll2_min"] < 48.0, "h_roll48"),
    ("4. 2 Ore Consecutive < 50%",                 vdf["aff_2cons_min"] < 50.0, "h_2cons50"),
    ("5. 2 Ore Consecutive < 48%",                 vdf["aff_2cons_min"] < 48.0, "h_2cons48"),
]:
    tp = int((alarm_mask & (vdf["is_derail"] == 1)).sum())
    fp_non_gray = int((alarm_mask & (vdf["vrms_deb_hd"] < 5.5)).sum())
    fp_gray     = int((alarm_mask & (vdf["is_gray"] == 1)).sum())
    fp_tot      = int((alarm_mask & (vdf["is_derail"] == 0)).sum())
    fn = int((~alarm_mask & (vdf["is_derail"] == 1)).sum())
    tn = int((~alarm_mask & (vdf["is_derail"] == 0)).sum())

    pod = 100.0 * tp / max(1, tp + fn)
    far_tot = 100.0 * fp_tot / max(1, tp + fp_tot)
    far_net = 100.0 * fp_non_gray / max(1, tp + fp_non_gray)
    csi = 100.0 * tp / max(1, tp + fp_tot + fn)

    hits_df = vdf[alarm_mask & (vdf["is_derail"] == 1)].dropna(subset=[lt_col, "first_fail_hr"])
    lead_h  = float((hits_df["first_fail_hr"] - hits_df[lt_col]).mean()) if len(hits_df) else np.nan
    med_hr  = float(vdf.loc[alarm_mask & (vdf["is_derail"] == 1), lt_col].median()) if tp > 0 else np.nan

    cm_rows.append({
        "Regola_Allarme": rule_name,
        "TP": tp,
        "FP_Tot": fp_tot,
        "FP_Grigia": fp_gray,
        "FP_Netti(<5.5)": fp_non_gray,
        "FN": fn,
        "POD%": round(pod, 1),
        "FAR_Tot%": round(far_tot, 1),
        "FAR_Netto%": round(far_net, 1),
        "CSI%": round(csi, 1),
        "OraMed": round(med_hr, 1) if pd.notna(med_hr) else np.nan,
        "Anticipo_h": round(lead_h, 2) if pd.notna(lead_h) else np.nan,
    })

log("```text")
log(pd.DataFrame(cm_rows).to_string(index=False))
log("```")
log("")

log("## 2. Falsi Allarmi Netti (VRMS_Netto < 5.5 kn) con 2 Ore Consecutive < 48%")
fp_net_df = vdf[(vdf["aff_2cons_min"] < 48.0) & (vdf["vrms_deb_hd"] < 5.5)].sort_values("aff_2cons_min", ascending=True).head(10)
if fp_net_df.empty:
    log("- Nessun falso allarme netto (`VRMS_Netto < 5.5 kn`) con la regola `2 Ore Consecutive < 48%`!")
else:
    fp_out = fp_net_df[["date", "ws_obs_max", "vrms_deb_hd", "bias_deb_hd", "aff_2cons_min", "h_2cons48", "dom_cause"]].copy()
    fp_out.columns = ["Data", "Max_R", "VRMS_Netto", "Bias_Netto", "Aff_2Cons%", "Ora_All", "Causa_Dom"]
    log("```text")
    log(fp_out.round(2).to_string(index=False))
    log("```")
log("")

log("## 3. Guasti Mancati Residui (Deragliamento >= 6.5 kn, ma 2 Ore Consecutive >= 48%)")
fn_df = vdf[(vdf["aff_2cons_min"] >= 48.0) & (vdf["is_derail"] == 1)].sort_values("vrms_deb_hd", ascending=False).head(10)
fn_out = fn_df[["date", "ws_obs_max", "vrms_deb_hd", "bias_deb_hd", "aff_2cons_min", "aff_med_op", "dom_cause"]].copy()
fn_out.columns = ["Data", "Max_R", "VRMS_Netto", "Bias_Netto", "Aff_2Cons%", "Aff_Med%", "Causa_Dom"]
log("```text")
log(fn_out.round(2).to_string(index=False))
log("```")
log("")

SAMPLE_8 = ["2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17", "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08"]
log("## 4. Pagella sugli 8 Giorni Campione (v3.1)")
sm_df = vdf[vdf["date"].isin(SAMPLE_8)][[
    "date", "ws_obs_max", "vrms_deb_hd", "is_derail",
    "aff_min_op", "aff_roll2_min", "aff_2cons_min", "h_2cons48", "dom_cause"
]].copy()
sm_df.columns = ["Data", "Max_R", "VRMS_Netto", "Derail", "Aff_Min%", "Aff_Roll2h%", "Aff_2Cons%", "Ora_All48", "Causa_Dom"]
log("```text")
log(sm_df.round(2).to_string(index=False))
log("```")
log("")

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"[OK] Report v3.1 salvato in: {REPORT_PATH}", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=125)

thrs = np.arange(35, 75, 2)
pods, fars_tot, fars_net = [], [], []
for t in thrs:
    m = vdf["aff_2cons_min"] < t
    tp = (m & (vdf["is_derail"] == 1)).sum()
    fp_t = (m & (vdf["is_derail"] == 0)).sum()
    fp_n = (m & (vdf["vrms_deb_hd"] < 5.5)).sum()
    fn = (~m & (vdf["is_derail"] == 1)).sum()
    pods.append(100.0 * tp / max(1, tp + fn))
    fars_tot.append(100.0 * fp_t / max(1, tp + fp_t))
    fars_net.append(100.0 * fp_n / max(1, tp + fp_n))

axes[0].plot(thrs, pods, color="#10b981", lw=2.4, marker="o", ms=4, label="POD / Hit Rate (%)")
axes[0].plot(thrs, fars_tot, color="#ef4444", lw=2.2, marker="s", ms=4, label="FAR Totale (<6.5 kn) %")
axes[0].plot(thrs, fars_net, color="#f59e0b", lw=2.2, ls="--", marker="^", ms=4, label="FAR Netto (<5.5 kn, fuori zona grigia) %")
axes[0].axvline(48, color="#1d4ed8", ls=":", lw=1.3, label="Soglia 48%")
axes[0].set_title("Trade-off 2026 con Persistenza 2 Ore Consecutive", fontweight="bold")
axes[0].set_xlabel("Soglia Allarme 2 Ore Consecutive (%)")
axes[0].set_ylabel("Percentuale (%)")
axes[0].grid(True, ls="--", alpha=0.35)
axes[0].legend(fontsize=7.8)

in_bolla = vdf[vdf["vrms_deb_hd"] < 5.5]
gray_z   = vdf[vdf["is_gray"] == 1]
derail   = vdf[vdf["is_derail"] == 1]
axes[1].scatter(in_bolla["vrms_deb_hd"], in_bolla["aff_2cons_min"], alpha=0.45, s=22, color="#10b981", label="In Bolla (<5.5 kn)")
axes[1].scatter(gray_z["vrms_deb_hd"], gray_z["aff_2cons_min"], alpha=0.55, s=24, color="#f59e0b", label="Zona Grigia (5.5-6.5 kn)")
axes[1].scatter(derail["vrms_deb_hd"], derail["aff_2cons_min"], alpha=0.65, s=28, color="#ef4444", label="Deragliamenti (>=6.5 kn)")

for _, r in sm_df.iterrows():
    axes[1].scatter([r["VRMS_Netto"]], [r["Aff_2Cons%"]], color="#1e293b", s=48, zorder=6)
    axes[1].annotate(r["Data"][5:], (r["VRMS_Netto"] + 0.15, r["Aff_2Cons%"] + 1.0), fontsize=7.8, fontweight="bold")

axes[1].axvline(FAIL_THR, color="#0f172a", ls="--", lw=1.1)
axes[1].axhline(48.0, color="#dc2626", ls=":", lw=1.1)
axes[1].set_title("Validazione 2026: VRMS Netto vs 2 Ore Consecutive", fontweight="bold")
axes[1].set_xlabel("VRMS Netto 10-18h AROME HD (nodi)")
axes[1].set_ylabel("Affidabilità Minima 2h Consecutive (%)")
axes[1].set_ylim(0, 102)
axes[1].grid(True, ls="--", alpha=0.35)
axes[1].legend(fontsize=7.8, loc="upper right")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "validazione_2026_cruscotto_v31.png"), dpi=125, bbox_inches="tight")
plt.show()

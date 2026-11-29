import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(OUT_DIR, "report_stage1_anen_2026.md")
PLOT_PATH = os.path.join(OUT_DIR, "stage1_anen_cruscotto_2026.png")

# ==============================================================================
# PARAMETRI ESPLICITI (GEMINI.md: Divieto di decisioni silenziose)
# ==============================================================================
HOURS_TARGET = list(range(8, 21))       # 08:00 - 20:00 ora solare Etc/GMT-1
K_ANALOGS = 25                          # Numero di analoghi estratti per ora
K_MIN_CONE = 10                         # Minimo analoghi nel cono 925 hPa prima di allargare
CONE_925_DEG = 45.0                     # Filtro rigido cono direzionale 925 hPa (±45°)
GAMMA_IDW = 2.0                         # Esponente pesatura inverso distanza 1 / (D + eps)^gamma
EPS_DIST = 1e-3

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Stage 1 — Analog Ensemble Puro sui 4 Nodi ERA5 (Baseline Giornaliera)")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), target `08:00–20:00`.")
log("- **4 Nodi puri (zero medie spaziali):** `NE_terra`, `NW_mare`, `SE_vada`, `SW_mare`.")
log(f"- **Filtri rigidi:** stessa ora solare (`±0h`) + cono 925 hPa (`±{CONE_925_DEG:.0f}°`, fallback `±90°` se `< {K_MIN_CONE}` analoghi).")
log(f"- **Matching & Pesatura:** finestra mobile 3h `[t-1h, t, t+1h]`, distanza circolare, top `{K_ANALOGS}` analoghi pesati `1/(D+eps)^{GAMMA_IDW}`.")
log("- **Stimatore centrale:** **P50 puro** (mediana pesata) + banda **P10–P90**.")
log("- **Ottimizzazione pesi:** minimizzazione **CRPS** in Leave-One-Year-Out (**LOYO 2022–2025**), validazione cieca sul **2026**.")
log("")

# ==============================================================================
# 1. CARICAMENTO & COSTRUZIONE 7 PREDITTORI FISICI + FINESTRA 3H
# ==============================================================================
print("[1/4] Caricamento Vada_MOS_Master_2022_2026.parquet e costruzione 7 predittori...", flush=True)
df = pd.read_parquet(os.path.join(DATA_DIR, "Vada_MOS_Master_2022_2026.parquet"))
df["ts"] = pd.to_datetime(df["time_solare"])
df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
df["date"] = df["ts"].dt.strftime("%Y-%m-%d")
df["hour"] = df["ts"].dt.hour
df["year"] = df["ts"].dt.year

# 7 predittori fisici puri sui 4 nodi
df["delta_T"]       = df["t2m_c_NE_terra"] - df["t2m_c_SW_mare"]
df["delta_BLH"]     = df["blh_m_NE_terra"] - df["blh_m_SW_mare"]
df["p925_ws_vada"]  = df["p925_ws_kn_SE_vada"]
df["p925_wd_vada"]  = df["p925_wd_deg_SE_vada"]
df["p850_ws_vada"]  = df["p850_ws_kn_SE_vada"]
df["p850_wd_vada"]  = df["p850_wd_deg_SE_vada"]
df["ws10_vada"]     = df["ws10_kn_SE_vada"]

PRED_NAMES = [
    "delta_T", "delta_BLH", "p925_ws_vada", "p925_wd_vada",
    "p850_ws_vada", "p850_wd_vada", "ws10_vada"
]
IS_CIRC = [False, False, False, True, False, True, False]

# Costruiamo matrice 3h [t-1h, t, t+1h] rispettando la continuità oraria
grp_d = df.groupby("date")
for p in PRED_NAMES:
    df[f"{p}_m1"] = grp_d[p].shift(1).fillna(df[p])
    df[f"{p}_p1"] = grp_d[p].shift(-1).fillna(df[p])

df = df[df["hour"].isin(HOURS_TARGET) & df["target_ws"].notna()].reset_index(drop=True)

# Statistiche di normalizzazione calcolate SOLO sul 2022-2025 (anti-leakage)
train_mask = df["year"] <= 2025
scales = {}
for p, circ in zip(PRED_NAMES, IS_CIRC):
    scales[p] = 180.0 if circ else max(float(df.loc[train_mask, p].std()), 1e-6)

# Pre-estraiamo array numpy per velocità vettoriale
N = len(df)
X_3h = np.zeros((N, len(PRED_NAMES), 3), dtype=np.float32)
for j, p in enumerate(PRED_NAMES):
    X_3h[:, j, 0] = df[f"{p}_m1"].values
    X_3h[:, j, 1] = df[p].values
    X_3h[:, j, 2] = df[f"{p}_p1"].values

SCALES_ARR = np.array([scales[p] for p in PRED_NAMES], dtype=np.float32)
IS_CIRC_ARR = np.array(IS_CIRC, dtype=bool)
HOURS_ARR = df["hour"].values
YEARS_ARR = df["year"].values
DATES_ARR = df["date"].values
WD925_ARR = df["p925_wd_vada"].values
Y_OBS = df["target_ws"].values
WS_RAW_SE = df["ws10_vada"].values

def weighted_quantiles(values, weights, quantiles=(0.10, 0.50, 0.90)):
    idx = np.argsort(values)
    v = values[idx]
    w = weights[idx]
    cw = np.cumsum(w) / np.sum(w)
    return np.interp(quantiles, cw, v)

def crps_ensemble(obs, ens_vals, ens_weights):
    # CRPS empirico pesato: E|X - y| - 0.5 * E|X - X'|
    w = ens_weights / np.sum(ens_weights)
    term1 = np.sum(w * np.abs(ens_vals - obs))
    diff_mat = np.abs(ens_vals[:, None] - ens_vals[None, :])
    term2 = 0.5 * np.sum((w[:, None] * w[None, :]) * diff_mat)
    return term1 - term2

def run_anen_subset(val_indices, pool_mask_fn, weights_vec):
    w_norm = weights_vec / np.sum(weights_vec)
    p10_out = np.empty(len(val_indices), dtype=np.float32)
    p50_out = np.empty(len(val_indices), dtype=np.float32)
    p90_out = np.empty(len(val_indices), dtype=np.float32)
    crps_out = np.empty(len(val_indices), dtype=np.float32)

    # Pre-indicizziamo il pool per ora per velocizzare
    for idx_pos, i in enumerate(val_indices):
        hr = HOURS_ARR[i]
        pool_idx = np.where(pool_mask_fn(i, hr))[0]

        # Filtro rigido cono 925 hPa (±45°, fallback ±90° se < K_MIN_CONE)
        ang_diff = np.abs(WD925_ARR[pool_idx] - WD925_ARR[i]) % 360.0
        ang_diff = np.minimum(ang_diff, 360.0 - ang_diff)
        cone_idx = pool_idx[ang_diff <= CONE_925_DEG]
        if len(cone_idx) < K_MIN_CONE:
            cone_idx = pool_idx[ang_diff <= 90.0]
        if len(cone_idx) < K_MIN_CONE:
            cone_idx = pool_idx

        # Calcolo distanza 3h vettoriale
        diff = np.abs(X_3h[cone_idx] - X_3h[i][None, :, :])  # (M, 7, 3)
        if np.any(IS_CIRC_ARR):
            d_c = diff[:, IS_CIRC_ARR, :] % 360.0
            diff[:, IS_CIRC_ARR, :] = np.minimum(d_c, 360.0 - d_c)
        diff_norm = diff / SCALES_ARR[None, :, None]
        # Media sui 3 step temporali, poi somma pesata sui 7 predittori
        d2_per_pred = np.mean(diff_norm ** 2, axis=2)  # (M, 7)
        dist = np.sqrt(np.sum(d2_per_pred * w_norm[None, :], axis=1))

        k_take = min(K_ANALOGS, len(cone_idx))
        top_local = np.argpartition(dist, k_take - 1)[:k_take]
        sel_idx = cone_idx[top_local]
        sel_dist = dist[top_local]

        w_k = 1.0 / ((sel_dist + EPS_DIST) ** GAMMA_IDW)
        vals_k = Y_OBS[sel_idx]

        q10, q50, q90 = weighted_quantiles(vals_k, w_k, (0.10, 0.50, 0.90))
        p10_out[idx_pos] = q10
        p50_out[idx_pos] = q50
        p90_out[idx_pos] = q90
        crps_out[idx_pos] = crps_ensemble(Y_OBS[i], vals_k, w_k)

    return p10_out, p50_out, p90_out, crps_out

# ==============================================================================
# 2. OTTIMIZZAZIONE PESI CRPS IN LOYO (2022 - 2025)
# ==============================================================================
print("[2/4] Ottimizzazione pesi CRPS in Leave-One-Year-Out (2022-2025)...", flush=True)

# Sottocampioniamo 1/3 dei giorni in LOYO per rendere l'ottimizzazione veloce (~10s), poi valutiamo su tutto
loyo_all_idx = np.where(YEARS_ARR <= 2025)[0]
loyo_sub_idx = loyo_all_idx[::3]

def loyo_pool_fn(i, hr):
    return (YEARS_ARR <= 2025) & (HOURS_ARR == hr) & (YEARS_ARR != YEARS_ARR[i])

w_uniform = np.ones(len(PRED_NAMES)) / len(PRED_NAMES)
_, p50_u_sub, _, crps_u_sub = run_anen_subset(loyo_sub_idx, loyo_pool_fn, w_uniform)

def obj_crps(raw_w):
    w = np.exp(np.clip(raw_w, -5.0, 5.0))
    w = w / np.sum(w)
    _, _, _, crps_vals = run_anen_subset(loyo_sub_idx, loyo_pool_fn, w)
    return float(np.mean(crps_vals))

res = minimize(
    obj_crps,
    x0=np.zeros(len(PRED_NAMES)),
    method="Powell",
    options={"maxiter": 60, "ftol": 1e-3}
)
w_opt = np.exp(np.clip(res.x, -5.0, 5.0))
w_opt = w_opt / np.sum(w_opt)

log("## 1. Pesi Ottimizzati (LOYO 2022–2025, minimizzazione CRPS)")
log("```text")
for name, wv in zip(PRED_NAMES, w_opt):
    log(f"{name:15s}: {wv:.4f} ({100*wv:.1f}%)")
log("```")
log("")

# Valutazione completa LOYO 2022-2025 (Uniforme vs Ottimizzato)
_, p50_loyo_u, _, crps_loyo_u = run_anen_subset(loyo_all_idx, loyo_pool_fn, w_uniform)
p10_loyo_o, p50_loyo_o, p90_loyo_o, crps_loyo_o = run_anen_subset(loyo_all_idx, loyo_pool_fn, w_opt)

# ==============================================================================
# 3. VALIDAZIONE CIECA SUL 2026 (ARCHIVIO 2022-2025 -> TEST 2026)
# ==============================================================================
print("[3/4] Validazione cieca Stage 1 su tutto il 2026...", flush=True)
test26_idx = np.where(YEARS_ARR == 2026)[0]

def pool_2022_2025(i, hr):
    return (YEARS_ARR <= 2025) & (HOURS_ARR == hr)

p10_26_u, p50_26_u, p90_26_u, crps_26_u = run_anen_subset(test26_idx, pool_2022_2025, w_uniform)
p10_26_o, p50_26_o, p90_26_o, crps_26_o = run_anen_subset(test26_idx, pool_2022_2025, w_opt)

def calc_metrics(obs, pred, p10=None, p90=None, crps=None):
    mae = float(np.mean(np.abs(pred - obs)))
    rmse = float(np.sqrt(np.mean((pred - obs) ** 2)))
    bias = float(np.mean(pred - obs))
    out = {"MAE": mae, "RMSE": rmse, "Bias": bias}
    if crps is not None:
        out["CRPS"] = float(np.mean(crps))
    if p10 is not None and p90 is not None:
        out["Cov_P10_P90"] = float(100.0 * np.mean((obs >= p10) & (obs <= p90)))
    return out

m_raw_26 = calc_metrics(Y_OBS[test26_idx], WS_RAW_SE[test26_idx])
m_uni_26 = calc_metrics(Y_OBS[test26_idx], p50_26_u, p10_26_u, p90_26_u, crps_26_u)
m_opt_26 = calc_metrics(Y_OBS[test26_idx], p50_26_o, p10_26_o, p90_26_o, crps_26_o)

m_uni_loyo = calc_metrics(Y_OBS[loyo_all_idx], p50_loyo_u, crps=crps_loyo_u)
m_opt_loyo = calc_metrics(Y_OBS[loyo_all_idx], p50_loyo_o, p10_loyo_o, p90_loyo_o, crps_loyo_o)

log("## 2. Confronto Prestazioni — LOYO 2022–2025 e Test Cieco 2026 (08:00–20:00)")
log("| Dataset | Modello | MAE (kn) | RMSE (kn) | Bias (kn) | CRPS (kn) | Copertura P10–P90 |")
log("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
log(f"| LOYO 2022–2025 | AnEn Pesi Uniformi | {m_uni_loyo['MAE']:.2f} | {m_uni_loyo['RMSE']:.2f} | {m_uni_loyo['Bias']:+.2f} | {m_uni_loyo['CRPS']:.2f} | - |")
log(f"| LOYO 2022–2025 | **AnEn Pesi Ottimizzati (CRPS)** | **{m_opt_loyo['MAE']:.2f}** | **{m_opt_loyo['RMSE']:.2f}** | **{m_opt_loyo['Bias']:+.2f}** | **{m_opt_loyo['CRPS']:.2f}** | **{m_opt_loyo['Cov_P10_P90']:.1f}%** |")
log(f"| **Test Cieco 2026** | ERA5 Grezzo (`SE_vada`) | {m_raw_26['MAE']:.2f} | {m_raw_26['RMSE']:.2f} | {m_raw_26['Bias']:+.2f} | - | - |")
log(f"| **Test Cieco 2026** | AnEn Pesi Uniformi | {m_uni_26['MAE']:.2f} | {m_uni_26['RMSE']:.2f} | {m_uni_26['Bias']:+.2f} | {m_uni_26['CRPS']:.2f} | {m_uni_26['Cov_P10_P90']:.1f}% |")
log(f"| **Test Cieco 2026** | **AnEn P50 Ottimizzato (CRPS)** | **{m_opt_26['MAE']:.2f}** | **{m_opt_26['RMSE']:.2f}** | **{m_opt_26['Bias']:+.2f}** | **{m_opt_26['CRPS']:.2f}** | **{m_opt_26['Cov_P10_P90']:.1f}%** |")
log("")

# Risultati sugli 8 giorni campione nel 2026
df26 = df.iloc[test26_idx].copy()
df26["p10"] = p10_26_o
df26["p50"] = p50_26_o
df26["p90"] = p90_26_o

SAMPLES = ["2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
           "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08"]
samp_rows = []
for s in SAMPLES:
    sub = df26[df26["date"] == s]
    if len(sub) == 0:
        continue
    samp_rows.append({
        "Data": s,
        "Obs_Max": round(float(sub["target_ws"].max()), 1),
        "P50_Max": round(float(sub["p50"].max()), 1),
        "ERA5_Max": round(float(sub["ws10_vada"].max()), 1),
        "MAE_AnEn": round(float(np.mean(np.abs(sub["p50"] - sub["target_ws"]))), 2),
        "MAE_ERA5": round(float(np.mean(np.abs(sub["ws10_vada"] - sub["target_ws"]))), 2),
        "Cov_P10_P90%": round(float(100.0 * np.mean((sub["target_ws"] >= sub["p10"]) & (sub["target_ws"] <= sub["p90"]))), 0)
    })
log("## 3. Verifica sugli 8 Giorni Campione (Test Cieco 2026)")
log("```text")
log(pd.DataFrame(samp_rows).to_string(index=False))
log("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")

# ==============================================================================
# 4. CRUSCOTTO GRAFICO STAGE 1 (CURVE ORARIE SU 4 CAMPIONI CHIAVE)
# ==============================================================================
print("[4/4] Generazione cruscotto grafico Stage 1...", flush=True)
plot_days = ["2026-05-07", "2026-05-08", "2026-06-22", "2026-10-08"]
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
for ax, d_str in zip(axes.flat, plot_days):
    sub = df26[df26["date"] == d_str].sort_values("hour")
    ax.fill_between(sub["hour"], sub["p10"], sub["p90"], color="#1f77b4", alpha=0.2, label="Banda AnEn P10–P90")
    ax.plot(sub["hour"], sub["p50"], "o-", color="#1f77b4", lw=2, label="Stage 1 AnEn P50")
    ax.plot(sub["hour"], sub["ws10_vada"], "--", color="gray", lw=1.5, label="ERA5 Grezzo (SE_vada)")
    ax.plot(sub["hour"], sub["target_ws"], "s-", color="black", lw=2, label="Osservato LaMMA")
    ax.set_title(f"Stage 1 AnEn — {d_str}")
    ax.set_ylabel("Vento (kn)")
    ax.set_xlabel("Ora Solare (Etc/GMT-1)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
plt.close()

print(f"\n[OK] Report Stage 1 salvato in: {REPORT_PATH}")
print(f"[OK] Cruscotto Stage 1 salvato in: {PLOT_PATH}")

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(OUT_DIR, "report_motore_maestrale_zero_bias.md")
PLOT_PATH = os.path.join(OUT_DIR, "cruscotto_motore_maestrale_2022_2026.png")

from analyze_maestrale_engine_zero_bias import df_all, pm, pm_nw, day_full

# ==============================================================================
# APPROFONDIMENTO MULTIVARIATO E ANATOMIA DEI GIORNI CAMPIONE / GIUGNO 2026
# ==============================================================================
PURE_CAUSAL_VARS = [
    # 1. Quota 925 hPa & 850 hPa (Vento e Direzione in quota)
    "p925_ws_kn_SE_vada", "wnw_925_SE", "cross30_925_SE",
    "p850_ws_kn_SE_vada", "wnw_850_SE",
    # 2. Instabilità Termica Verticale (Lapse Rate = capacità di far scendere il vento dalla quota al suolo)
    "lapse_925_850_vada", "lapse_surf_925_terra", "lapse_surf_850_terra", "lapse_real_giglio_470m",
    # 3. Altezza e Salto dello Strato Limite (BLH)
    "blh_m_NE_terra", "blh_m_SW_mare", "dBLH_NE_terra_SW_mare",
    # 4. Contrasti Termici Orizzontali Terra-Mare
    "dT_NE_terra_SW_mare", "dT_NE_terra_NW_mare",
    # 5. Gradienti Barici Lungo-Costa (Venturi Tirrenico NW->SE) vs Trasversale (Mare->Terra)
    "dP_real_Vada_Foll", "dP_real_Vada_Gpor", "dP_real_Pian_Foll",
    "dP_era5_NWmare_SEvada", "dP_era5_SWmare_NEterra",
    # 6. Soleggiamento / Innesco radiativo
    "rad_vada", "tcc_pct_SE_vada",
]

sub_m = pm_nw[PURE_CAUSAL_VARS + ["ws_vada", "year", "date"]].copy()
X = sub_m[PURE_CAUSAL_VARS].values
y = sub_m["ws_vada"].values

tr_m = sub_m["year"] <= 2025
te_m = sub_m["year"] == 2026

mdl = HistGradientBoostingRegressor(max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=40, random_state=42)
mdl.fit(X[tr_m], y[tr_m])
r2_tr = mdl.score(X[tr_m], y[tr_m])
r2_te = mdl.score(X[te_m], y[te_m])
mae_te = float(np.mean(np.abs(mdl.predict(X[te_m]) - y[te_m])))

perm = permutation_importance(mdl, X[te_m], y[te_m], n_repeats=15, random_state=42)
imp_df = pd.DataFrame({
    "Variabile_Fisica": PURE_CAUSAL_VARS,
    "Importanza_Permutazione_2026": np.round(perm.importances_mean, 4),
    "Std": np.round(perm.importances_std, 4),
}).sort_values("Importanza_Permutazione_2026", ascending=False).reset_index(drop=True)

# Costruiamo la tabella diagnostica sugli 8 Giorni Campione + le giornate chiave di Giugno 2026
FOCUS_DAYS = [
    ("2026-05-02", "Campione 1 (Maestrale 20kn)"),
    ("2026-05-07", "Campione 2 (Termica 14kn)"),
    ("2026-05-08", "Campione 3 (Deragliamento 18kn)"),
    ("2026-05-17", "Campione 4 (Termica 15kn)"),
    ("2026-05-18", "Campione 5 (Termica 16kn)"),
    ("2026-06-01", "Giu 01 (Maestrale debole)"),
    ("2026-06-05", "Giu 05 (Maestrale discreto)"),
    ("2026-06-11", "Giu 11 (Maestrale discreto 19kn)"),
    ("2026-06-22", "Campione 6 (Maestrale ESPLOSIVO 26kn)"),
    ("2026-06-25", "Giu 25 (Crescendo -> 20kn)"),
    ("2026-06-29", "Giu 29 (Maestrale forte 18kn)"),
    ("2026-07-31", "Campione 7 (Maestrale 22kn)"),
    ("2026-10-08", "Campione 8 (Autunnale 24kn)"),
]

diag_rows = []
for dt_s, label in FOCUS_DAYS:
    g = pm[pm["date"] == dt_s]
    if g.empty:
        continue
    diag_rows.append({
        "Data": dt_s,
        "Caso": label,
        "Vada_Mean": round(float(g["ws_vada"].mean()), 1),
        "Vada_Max": round(float(g["ws_vada"].max()), 1),
        "AR25_Max": round(float(g["wind_speed_10m_meteofrance_arome_france"].max()), 1),
        "WS_925": round(float(g["p925_ws_kn_SE_vada"].mean()), 1),
        "WNW_925": round(float(g["wnw_925_SE"].mean()), 1),
        "Cross30_925": round(float(g["cross30_925_SE"].mean()), 1),
        "Lapse_925_850": round(float(g["lapse_925_850_vada"].mean()), 2),
        "BLH_Terra_m": round(float(g["blh_m_NE_terra"].mean()), 0),
        "dP_Vada_Foll": round(float(g["dP_real_Vada_Foll"].mean()), 2),
        "dP_Pian_Foll": round(float(g["dP_real_Pian_Foll"].mean()), 2),
        "dT_Terra_Mare": round(float(g["dT_NE_terra_SW_mare"].mean()), 2),
    })
diag_df = pd.DataFrame(diag_rows)

with open(REPORT_PATH, "a") as f:
    f.write("\n## 6. Importanza Multivariata Causale Pura (Senza Vento a 10m, Test Cieco 2026)\n")
    f.write(f"- Modello non-lineare addestrato SOLO sui driver fisici (`2022–2025`), valutato sul `2026` (`R2_train = {r2_tr:.2f}`, `R2_test_2026 = {r2_te:.2f}`, `MAE_2026 = {mae_te:.2f} kn`):\n")
    f.write("```text\n")
    f.write(imp_df.to_string(index=False) + "\n")
    f.write("```\n\n")
    f.write("## 7. Radiografia Fisica degli 8 Giorni Campione e Giornate Chiave Giugno 2026 (`12:00–18:00`)\n")
    f.write("```text\n")
    f.write(diag_df.to_string(index=False) + "\n")
    f.write("```\n")

print("=== IMPORTANZA MULTIVARIATA CAUSALE (TEST 2026) ===")
print(imp_df.to_string(index=False))
print("\n=== RADIOGRAFIA GIORNI CAMPIONE & GIUGNO 2026 ===")
print(diag_df.to_string(index=False))

# Creazione cruscotto grafico a 4 pannelli
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# Pannello 1: Importanza multivariata dei determinanti fisici
top_imp = imp_df.head(10).iloc[::-1]
axes[0, 0].barh(top_imp["Variabile_Fisica"], top_imp["Importanza_Permutazione_2026"], color="#1f77b4", edgecolor="black")
axes[0, 0].set_title("1. I 10 Determinanti Fisici dell'Intensità del Maestrale (Test 2026)")
axes[0, 0].set_xlabel("Importanza per Permutazione (perdita R² senza variabile)")
axes[0, 0].grid(alpha=0.3)

# Pannello 2: Effetto Accoppiamento 925 hPa x Strato Limite (BLH)
sc = axes[0, 1].scatter(
    pm_nw["p925_ws_kn_SE_vada"],
    pm_nw["lapse_925_850_vada"],
    c=pm_nw["ws_vada"],
    cmap="turbo",
    alpha=0.65,
    s=18,
    vmin=6, vmax=22
)
plt.colorbar(sc, ax=axes[0, 1], label="Vento Reale Vada (kn)")
axes[0, 1].set_title("2. Motore Verticale: Vento a 925 hPa × Gradiente Termico 925–850 hPa")
axes[0, 1].set_xlabel("Velocità Vento 925 hPa (~750m quota) [kn]")
axes[0, 1].set_ylabel("Lapse Rate 925–850 hPa (T_925 - T_850) [°C]")
axes[0, 1].grid(alpha=0.3)

# Pannello 3: Gradiente Barico Reale Lungo-Costa (Vada - Castiglione/Follonica) vs Componente Maestrale
ok_p = pm["dP_real_Pian_Foll"].notna() & pm["maestrale_comp_vada"].notna()
bins_p = pd.qcut(pm.loc[ok_p, "dP_real_Pian_Foll"], q=8, duplicates="drop")
grp_p = pm.loc[ok_p].groupby(bins_p, observed=False).agg(
    dp_mean=("dP_real_Pian_Foll", "mean"),
    nw_mean=("maestrale_comp_vada", "mean"),
    ws_mean=("ws_vada", "mean"),
)
axes[1, 0].plot(grp_p["dp_mean"], grp_p["nw_mean"], "o-", color="#d62728", lw=2.5, label="Componente Maestrale (300°)")
axes[1, 0].plot(grp_p["dp_mean"], grp_p["ws_mean"], "s--", color="#2ca02c", lw=2, label="Velocità Totale Vada (kn)")
axes[1, 0].axvline(0.0, color="gray", ls=":")
axes[1, 0].set_title("3. Pompa Barica Tirrenica: ΔP Reale Pianosa (Mare) − Follonica (Golfo SE)")
axes[1, 0].set_xlabel("ΔP Normalizzato Pianosa − Follonica [hPa]")
axes[1, 0].set_ylabel("Vento a Vada [kn]")
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# Pannello 4: Perché AROME sottostima il Maestrale? (Cross-wind 925 hPa & Gradiente Lungo-Costa)
pm_24_26 = pm_nw[pm_nw["wind_speed_10m_meteofrance_arome_france"].notna()].copy()
pm_24_26["err_under_AR25"] = pm_24_26["ws_vada"] - pm_24_26["wind_speed_10m_meteofrance_arome_france"]
bins_c = pd.qcut(pm_24_26["cross30_925_SE"], q=8, duplicates="drop")
grp_c = pm_24_26.groupby(bins_c, observed=False).agg(
    c_mean=("cross30_925_SE", "mean"),
    err_mean=("err_under_AR25", "mean"),
    obs_mean=("ws_vada", "mean"),
    ar_mean=("wind_speed_10m_meteofrance_arome_france", "mean"),
)
axes[1, 1].plot(grp_c["c_mean"], grp_c["obs_mean"], "o-", color="black", lw=2, label="Vada Osservato (kn)")
axes[1, 1].plot(grp_c["c_mean"], grp_c["ar_mean"], "s--", color="#1f77b4", lw=2, label="AROME 2.5km (kn)")
axes[1, 1].plot(grp_c["c_mean"], grp_c["err_mean"], "^-", color="#ff7f0e", lw=2, label="Sottostima AROME (Obs - AR25)")
axes[1, 1].axhline(0.0, color="gray", ls=":")
axes[1, 1].set_title("4. Perché AROME buca il Maestrale? Componente NNE (30°) a 925 hPa")
axes[1, 1].set_xlabel("Componente Trasversale 30° (NNE+ / SSW-) a 925 hPa [kn]")
axes[1, 1].set_ylabel("Nodi [kn]")
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
plt.close()
print(f"\n[OK] Cruscotto salvato in: {PLOT_PATH}")

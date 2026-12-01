import os
import glob
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(OUT_DIR, "report_concentric_89pts_vs_era5.md")
PLOT_PATH = os.path.join(OUT_DIR, "cruscotto_concentric_89pts_vs_era5.png")

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Analisi Fine sui 7 Anelli Concentrici (`89 Punti`, `2..110 km`) + Confronto Diretto 4 Angoli `ERA5 vs NWP` (2024–2026)")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`).")
log("- **Geometria Concentrica (`89 punti` centrati su Vada `43.3550° N, 10.4280° E`):**")
log("  - `R0 (0 km)`: Centro Vada (`1 punto`)")
log("  - `R1 (2 km), R2 (5 km), R3 (10 km)`: `8 punti` ogni `45°` (`N, NE, E, SE, S, SW, W, NW`)")
log("  - `R4 (20 km), R5 (40 km), R6 (70 km), R7 (110 km)`: `16 punti` ogni `22.5°` (`N, NNE, NE, ENE, E, ESE, SE, SSE, S, SSW, SW, WSW, W, WNW, NW, NNW`)")
log("- **4 Angoli Esatti ERA5 (`43.25°–43.50° N, 10.25°–10.50° E`):** confrontati punto-su-punto tra **Rianalisi ERA5 (CDS + Open-Meteo Archive)**, **AROME 2.5km** e **ICON-2I 2.2km**.")
log("")

# ==============================================================================
# 1. UNIONE DEI 6 BLOCCHI CONCENTRICI (2024_H1 .. 2026_H2) + OSSERVATO VADA
# ==============================================================================
block_files = sorted(glob.glob(os.path.join(GH_DIR, "vada_om_202*", "om_concentric_*.parquet")))
df_conc = pd.concat([pd.read_parquet(f) for f in block_files], ignore_index=True)
df_conc["dt"] = pd.to_datetime(df_conc["time_solare"])
df_conc = df_conc.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)

meta_path = os.path.join(GH_DIR, "vada_om_2024_H1", "grid_93_vada_metadata.csv")
grid_meta = pd.read_csv(meta_path)

# Carichiamo Vada osservato (15m -> media oraria centrata su HH:00)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt")
lamma["ws_obs"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
lamma["wd_obs"] = pd.to_numeric(lamma["Direzione_Prevalente_del_Vento_[deg]"], errors="coerce")
lamma["wd_obs"] = np.where((lamma["wd_obs"] <= 0) | (lamma["wd_obs"] > 360), np.nan, lamma["wd_obs"])
lamma["P_obs"]  = pd.to_numeric(lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
lamma["T_obs"]  = pd.to_numeric(lamma["Temperatura_Media_Aria_[°C]"], errors="coerce")
lamma["maestrale_comp_obs"] = lamma["ws_obs"] * np.cos(np.deg2rad(lamma["wd_obs"] - 300.0))
lamma["dt_hr"] = lamma["dt"].dt.floor("h")
obs_hr = lamma.groupby("dt_hr")[["ws_obs", "wd_obs", "P_obs", "T_obs", "maestrale_comp_obs"]].mean().reset_index().rename(columns={"dt_hr": "dt"})

df = pd.merge(obs_hr, df_conc, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
df["year"] = df["dt"].dt.year
df["month"] = df["dt"].dt.month
df["hour"] = df["dt"].dt.hour

# Pomeriggio stagione termica Aprile-Settembre (12:00 - 18:00)
pm = df[df["month"].between(4, 9) & df["hour"].between(12, 18) & df["ws_obs"].notna() & df["wd_obs"].notna()].copy().reset_index(drop=True)
pm["is_nw"] = pm["wd_obs"].between(250, 335)
pm["err_under_AR25_R0"] = pm["ws_obs"] - pm["ws10__R0_0km_C"]
pm_nw = pm[pm["is_nw"]].copy().reset_index(drop=True)

# ==============================================================================
# 2. SCANSIONE SISTEMATICA DEI 7 ANELLI CONCENTRICI: DIPOLI BARICI E TERMICI
# ==============================================================================
# Per ogni anello R1..R7 e ogni angolo theta (0..180°), calcoliamo il dipolo diametrale:
#   dP_diam(R, theta) = P(R, theta + 180°) - P(R, theta)  [es. WNW (292.5°) - ESE (112.5°)]
#   dP_rad(R, theta)  = P(R0_Vada) - P(R, theta)          [depressione nel punto (R, theta) rispetto a Vada]
#   dT_rad(R, theta)  = T(R, theta) - T(R0_Vada)          [eccesso termico nel punto (R, theta) rispetto a Vada]

rad_rows = []
c_p = pm["pmsl__R0_0km_C"].values
c_t = pm["t2m__R0_0km_C"].values
y_comp = pm["maestrale_comp_obs"].values
y_ws_nw = pm_nw["ws_obs"].values
y_err_nw = pm_nw["err_under_AR25_R0"].values

for _, row in grid_meta[grid_meta["group"] == "concentric"].iterrows():
    nid = row["node_id"]
    if nid == "R0_0km_C":
        continue
    r_km = row["radius_km"]
    ang  = row["angle_deg"]
    dname = row["dir_name"]

    # Depressione rispetto a Vada: P_Vada - P_nodo (positivo = il nodo tira aria da Vada!)
    dp_pull = pm["pmsl__R0_0km_C"] - pm[f"pmsl__{nid}"]
    # Eccesso termico rispetto a Vada: T_nodo - T_Vada (positivo = il nodo è più caldo di Vada)
    dt_hot  = pm[f"t2m__{nid}"] - pm["t2m__R0_0km_C"]

    dp_pull_nw = pm_nw["pmsl__R0_0km_C"] - pm_nw[f"pmsl__{nid}"]
    dt_hot_nw  = pm_nw[f"t2m__{nid}"] - pm_nw["t2m__R0_0km_C"]
    ws100_nw   = pm_nw[f"ws100__{nid}"]

    ok1 = np.isfinite(dp_pull) & np.isfinite(y_comp)
    ok2 = np.isfinite(dp_pull_nw) & np.isfinite(y_ws_nw)

    r_dp_comp, _ = pearsonr(dp_pull[ok1], y_comp[ok1])
    r_dt_comp, _ = pearsonr(dt_hot[ok1], y_comp[ok1])
    r_dp_ws, _   = pearsonr(dp_pull_nw[ok2], y_ws_nw[ok2])
    r_dt_ws, _   = pearsonr(dt_hot_nw[ok2], y_ws_nw[ok2])
    r_ws100, _   = pearsonr(ws100_nw[ok2], y_ws_nw[ok2])
    r_dp_err, _  = pearsonr(dp_pull_nw[ok2], y_err_nw[ok2])

    rad_rows.append({
        "Node": nid,
        "Ring": int(row["ring_idx"]),
        "R_km": r_km,
        "Angle": ang,
        "Dir": dname,
        "Lat": row["lat"],
        "Lon": row["lon"],
        "r_dP_Pull_Ingresso": round(float(r_dp_comp), 3),
        "r_dT_Hot_Ingresso": round(float(r_dt_comp), 3),
        "r_dP_Pull_Intensita": round(float(r_dp_ws), 3),
        "r_dT_Hot_Intensita": round(float(r_dt_ws), 3),
        "r_WS100m_Intensita": round(float(r_ws100), 3),
        "r_dP_Sottostima_AR25": round(float(r_dp_err), 3),
    })

rad_df = pd.DataFrame(rad_rows)

log("## 1. Mappa Concentrica Zero-Bias: Dove si trova la 'Bassa Pressione' che aspira il Maestrale (`P_Vada - P_nodo`)?")
log("Top 15 nodi concentrici il cui calo di pressione rispetto a Vada (`P_Vada - P_nodo > 0`) ha la massima correlazione con l'ingresso e la forza del Maestrale (`N = 3426` ore):")
log("```text")
log(rad_df.sort_values("r_dP_Pull_Ingresso", ascending=False)[
    ["Node", "R_km", "Angle", "Dir", "Lat", "Lon", "r_dP_Pull_Ingresso", "r_dP_Pull_Intensita", "r_dP_Sottostima_AR25"]
].head(15).to_string(index=False))
log("```")
log("")

log("## 2. Mappa Concentrica Zero-Bias: Dove si trova il 'Forno Termico' (`T_nodo - T_Vada`) più correlato col Maestrale?")
log("Top 15 nodi concentrici il cui riscaldamento rispetto a Vada (`T_nodo - T_Vada > 0`) tira il Maestrale:")
log("```text")
log(rad_df.sort_values("r_dT_Hot_Ingresso", ascending=False)[
    ["Node", "R_km", "Angle", "Dir", "Lat", "Lon", "r_dT_Hot_Ingresso", "r_dT_Hot_Intensita"]
].head(15).to_string(index=False))
log("```")
log("")

log("## 3. Mappa Concentrica Zero-Bias: Dove corre il Vento a `100m` (`ws100`) più correlato con i nodi reali a Vada nei giorni di Maestrale?")
log("```text")
log(rad_df.sort_values("r_WS100m_Intensita", ascending=False)[
    ["Node", "R_km", "Angle", "Dir", "Lat", "Lon", "r_WS100m_Intensita", "r_dP_Pull_Intensita"]
].head(15).to_string(index=False))
log("```")
log("")

# Analisi dei Dipoli Diametrali (Alta pressione sopravvento vs Bassa pressione sottovento sullo stesso anello R)
dip_rows = []
for r_idx in range(1, 8):
    sub_r = grid_meta[(grid_meta["group"] == "concentric") & (grid_meta["ring_idx"] == r_idx)]
    r_km = sub_r["radius_km"].iloc[0]
    ang_map = {round(row["angle_deg"], 1): (row["node_id"], row["dir_name"]) for _, row in sub_r.iterrows()}
    for ang, (nid1, d1) in ang_map.items():
        opp_ang = round((ang + 180.0) % 360.0, 1)
        if opp_ang in ang_map:
            nid2, d2 = ang_map[opp_ang]
            # Dipolo P(nid1) - P(nid2): aria spinta da nid1 verso nid2 passando per Vada!
            dp_d = pm[f"pmsl__{nid1}"] - pm[f"pmsl__{nid2}"]
            dp_d_nw = pm_nw[f"pmsl__{nid1}"] - pm_nw[f"pmsl__{nid2}"]
            r_c, _ = pearsonr(dp_d, y_comp)
            r_w, _ = pearsonr(dp_d_nw, y_ws_nw)
            r_e, _ = pearsonr(dp_d_nw, y_err_nw)
            if r_c > 0:
                dip_rows.append({
                    "Anello": f"R{r_idx} ({r_km:g}km)",
                    "R_km": r_km,
                    "Asse_Spinta (Alta -> Bassa)": f"{d1} ({ang:g}°) -> {d2} ({opp_ang:g}°)",
                    "r_Ingresso_Maestrale": round(float(r_c), 3),
                    "r_Intensita_Maestrale": round(float(r_w), 3),
                    "r_Sottostima_AR25": round(float(r_e), 3),
                    "Media_dP_Maestrale_hPa": round(float(dp_d_nw.mean()), 2),
                })

dip_df = pd.DataFrame(dip_rows).sort_values("r_Ingresso_Maestrale", ascending=False).reset_index(drop=True)
log("## 4. I Dipoli Diametrali Più Potenti (`P_Sopravvento - P_Sottovento`) Attraverso i 7 Anelli (`2 km -> 110 km`)")
log("Quale asse bussola e quale raggio hanno la massima correlazione con il Maestrale a Vada?")
log("```text")
log(dip_df.head(18).to_string(index=False))
log("```")
log("")

# Profilo per Raggio R1..R7 lungo l'asse ottimale WNW/NW -> ESE/SE
ring_summary = []
for r_idx in range(1, 8):
    sub_d = dip_df[dip_df["Anello"].str.startswith(f"R{r_idx} ")]
    best_in = sub_d.sort_values("r_Ingresso_Maestrale", ascending=False).iloc[0]
    best_ws = sub_d.sort_values("r_Intensita_Maestrale", ascending=False).iloc[0]
    ring_summary.append({
        "Anello": best_in["Anello"],
        "Miglior_Asse_Ingresso": best_in["Asse_Spinta (Alta -> Bassa)"],
        "r_Ingresso": best_in["r_Ingresso_Maestrale"],
        "Miglior_Asse_Intensita": best_ws["Asse_Spinta (Alta -> Bassa)"],
        "r_Intensita": best_ws["r_Intensita_Maestrale"],
        "dP_Medio_hPa": best_ws["Media_dP_Maestrale_hPa"],
    })
log("### Sintesi per Raggio Concentrico (`R1 = 2 km` fino a `R7 = 110 km`): A che distanza sta il Motore Barico?")
log("```text")
log(pd.DataFrame(ring_summary).to_string(index=False))
log("```")
log("")

# ==============================================================================
# 3. CONFRONTO DIRETTO SUI 4 ANGOLI ERA5: RIANALISI ERA5 (CDS + ARCHIVE) vs NWP (AROME & ICON-2I)
# ==============================================================================
om_corners = pd.read_parquet(os.path.join(GH_DIR, "vada_om_ERA5_CORNERS", "om_era5_corners_comparison_2024_2026.parquet"))
om_corners["dt"] = pd.to_datetime(om_corners["time_solare"])

# Uniamo con i parquet CDS ERA5 (che hanno anche 925 e 850 hPa puri di rianalisi ERA5!)
era_s = pd.read_parquet(os.path.join(DATA_DIR, "ERA5_Vada_Surface_All_RawNodes.parquet"))
era_p = pd.read_parquet(os.path.join(DATA_DIR, "ERA5_Vada_Pressure_All_RawNodes.parquet"))
era_s["dt"] = pd.to_datetime(era_s["time_solare"])
era_p["dt"] = pd.to_datetime(era_p["time_solare"])
cds_era = pd.merge(
    era_s.drop(columns=["time_utc", "time_solare"], errors="ignore").drop_duplicates("dt"),
    era_p.drop(columns=["time_utc", "time_solare"], errors="ignore").drop_duplicates("dt"),
    on="dt", how="inner"
)

cmp_df = pd.merge(obs_hr, om_corners, on="dt", how="inner")
cmp_df = pd.merge(cmp_df, cds_era, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
cmp_df["month"] = cmp_df["dt"].dt.month
cmp_df["hour"]  = cmp_df["dt"].dt.hour
cmp_df["date"]  = cmp_df["dt"].dt.strftime("%Y-%m-%d")

cmp_pm = cmp_df[cmp_df["month"].between(4, 9) & cmp_df["hour"].between(12, 18) & cmp_df["ws_obs"].notna()].copy()
cmp_nw = cmp_pm[cmp_pm["wd_obs"].between(250, 335)].copy().reset_index(drop=True)

# Confrontiamo sui 4 nodi ERA5 (NW_mare, NE_terra, SW_mare, SE_vada) durante le ore di Maestrale (N = len(cmp_nw)):
# - Vento 10m: ERA5 vs AROME vs ICON
# - Temperatura 2m: ERA5 vs AROME vs ICON
# - Vento 925 hPa: ERA5 (CDS) vs AROME vs ICON
# - Vento 850 hPa: ERA5 (CDS) vs AROME vs ICON
# - Lapse Rate 925-850 hPa e Surf-925 hPa: ERA5 vs AROME vs ICON
corner_pairs = [
    ("NW_mare",  "ERA5_NW_mare"),
    ("NE_terra", "ERA5_NE_terra"),
    ("SW_mare",  "ERA5_SW_mare"),
    ("SE_vada",  "ERA5_SE_vada"),
]

c_rows = []
for cds_tag, om_tag in corner_pairs:
    c_rows.append({
        "Angolo_ERA5": cds_tag,
        # 10m Wind Speed
        "WS10_ERA5": round(float(cmp_nw[f"ws10_kn_{cds_tag}"].mean()), 2),
        "WS10_AR25": round(float(cmp_nw[f"AR25_ws10__{om_tag}"].mean()), 2),
        "WS10_ICON": round(float(cmp_nw[f"ICON_ws10__{om_tag}"].mean()), 2),
        # 2m Temperature
        "T2m_ERA5": round(float(cmp_nw[f"t2m_c_{cds_tag}"].mean()), 2),
        "T2m_AR25": round(float(cmp_nw[f"AR25_t2m__{om_tag}"].mean()), 2),
        "T2m_ICON": round(float(cmp_nw[f"ICON_t2m__{om_tag}"].mean()), 2),
        # 925 hPa Wind Speed
        "WS925_ERA5": round(float(cmp_nw[f"p925_ws_kn_{cds_tag}"].mean()), 2),
        "WS925_AR25": round(float(cmp_nw[f"AR25_ws_925hPa__{om_tag}"].mean()), 2),
        "WS925_ICON": round(float(cmp_nw[f"ICON_ws_925hPa__{om_tag}"].mean()), 2),
        # 925 hPa Temperature
        "T925_ERA5": round(float(cmp_nw[f"p925_t_c_{cds_tag}"].mean()), 2),
        "T925_AR25": round(float(cmp_nw[f"AR25_t_925hPa__{om_tag}"].mean()), 2),
        "T925_ICON": round(float(cmp_nw[f"ICON_t_925hPa__{om_tag}"].mean()), 2),
    })

log(f"## 5. Confronto Punto-su-Punto sui 4 Angoli Esatti ERA5 (`12:00–18:00`, Ore di Maestrale `N = {len(cmp_nw)}`)")
log("Medie climatologiche nei pomeriggi di Maestrale (`Vada Reale = " + f"{cmp_nw['ws_obs'].mean():.2f} kn" + "`):")
log("```text")
log(pd.DataFrame(c_rows).to_string(index=False))
log("```")
log("")

# Confrontiamo la correlazione dei gradienti e dei livelli 925/850 calcolati su ERA5 vs calcolati su AROME vs ICON sui 4 angoli!
for m_label, ws10_se, t_ne, t_sw, p_nw, p_se, p_sw, p_ne, ws925_se, wd925_se, t925_se, t850_se in [
    (
        "ERA5_Rianalisi",
        cmp_nw["ws10_kn_SE_vada"],
        cmp_nw["t2m_c_NE_terra"], cmp_nw["t2m_c_SW_mare"],
        cmp_nw["sp_hpa_NW_mare"], cmp_nw["sp_hpa_SE_vada"], cmp_nw["sp_hpa_SW_mare"], cmp_nw["sp_hpa_NE_terra"],
        cmp_nw["p925_ws_kn_SE_vada"], cmp_nw["p925_wd_deg_SE_vada"], cmp_nw["p925_t_c_SE_vada"], cmp_nw["p850_t_c_SE_vada"]
    ),
    (
        "AROME_2.5km_t0",
        cmp_nw["AR25_ws10__ERA5_SE_vada"],
        cmp_nw["AR25_t2m__ERA5_NE_terra"], cmp_nw["AR25_t2m__ERA5_SW_mare"],
        cmp_nw["AR25_pmsl__ERA5_NW_mare"], cmp_nw["AR25_pmsl__ERA5_SE_vada"], cmp_nw["AR25_pmsl__ERA5_SW_mare"], cmp_nw["AR25_pmsl__ERA5_NE_terra"],
        cmp_nw["AR25_ws_925hPa__ERA5_SE_vada"], cmp_nw["AR25_wd_925hPa__ERA5_SE_vada"], cmp_nw["AR25_t_925hPa__ERA5_SE_vada"], cmp_nw["AR25_t_850hPa__ERA5_SE_vada"]
    ),
    (
        "ICON_2I_2.2km_t0",
        cmp_nw["ICON_ws10__ERA5_SE_vada"],
        cmp_nw["ICON_t2m__ERA5_NE_terra"], cmp_nw["ICON_t2m__ERA5_SW_mare"],
        cmp_nw["ICON_pmsl__ERA5_NW_mare"], cmp_nw["ICON_pmsl__ERA5_SE_vada"], cmp_nw["ICON_pmsl__ERA5_SW_mare"], cmp_nw["ICON_pmsl__ERA5_NE_terra"],
        cmp_nw["ICON_ws_925hPa__ERA5_SE_vada"], cmp_nw["ICON_wd_925hPa__ERA5_SE_vada"], cmp_nw["ICON_t_925hPa__ERA5_SE_vada"], cmp_nw["ICON_t_850hPa__ERA5_SE_vada"]
    ),
]:
    cmp_nw[f"{m_label}__dT_NE_SW"] = t_ne - t_sw
    cmp_nw[f"{m_label}__dP_NW_SE"] = (p_nw - p_se) - (p_nw - p_se).median()
    cmp_nw[f"{m_label}__dP_SW_NE"] = (p_sw - p_ne) - (p_sw - p_ne).median()
    cmp_nw[f"{m_label}__ws925"]    = ws925_se
    cmp_nw[f"{m_label}__wnw925"]   = ws925_se * np.cos(np.deg2rad(wd925_se - 300.0))
    cmp_nw[f"{m_label}__cross925"] = ws925_se * np.sin(np.deg2rad(wd925_se - 300.0))
    cmp_nw[f"{m_label}__lapse925_850"] = t925_se - t850_se
    cmp_nw[f"{m_label}__lapseSurf_925"] = t_ne - t925_se

comp_corr_rows = []
for feat_key, desc in [
    ("dT_NE_SW", "Contrasto Termico Terra-Mare (NE_terra - SW_mare) [°C]"),
    ("dP_NW_SE", "Gradiente Barico Lungo-Costa (NW_mare - SE_vada) [hPa]"),
    ("dP_SW_NE", "Gradiente Barico Mare-Terra (SW_mare - NE_terra) [hPa]"),
    ("ws925",    "Velocità Vento in Quota 925 hPa (~750m) [kn]"),
    ("wnw925",   "Componente Maestrale (300°) a 925 hPa [kn]"),
    ("cross925", "Componente Trasversale NNE (30°) a 925 hPa [kn]"),
    ("lapse925_850", "Instabilità Verticale 925–850 hPa (T925 - T850) [°C]"),
    ("lapseSurf_925", "Gradiente Termico Suolo–925 hPa (T_NE - T925) [°C]"),
]:
    row_d = {"Driver_Fisico_sui_4_Angoli": desc}
    for m_label in ["ERA5_Rianalisi", "AROME_2.5km_t0", "ICON_2I_2.2km_t0"]:
        s = cmp_nw[f"{m_label}__{feat_key}"]
        ok = s.notna() & cmp_nw["ws_obs"].notna()
        r_v, _ = pearsonr(s[ok], cmp_nw.loc[ok, "ws_obs"])
        row_d[f"r_{m_label}"] = round(float(r_v), 3)
        row_d[f"Mean_{m_label.split('_')[0]}"] = round(float(s[ok].mean()), 2)
    comp_corr_rows.append(row_d)

log("## 6. Chi vede meglio il Motore del Maestrale sui 4 Angoli? (`ERA5 Rianalisi` vs `AROME t0` vs `ICON-2I t0`)")
log("Correlazione ($r$ di Pearson) di ciascun driver fisico sui 4 angoli con la velocità reale del Maestrale a Vada (`ws_obs`):")
log("```text")
log(pd.DataFrame(comp_corr_rows).to_string(index=False))
log("```")
log("")

# E infine: quanto guadagniamo passando dai 4 angoli stretti ERA5 (28 km) ai 7 Anelli Concentrici Estesi (fino a 110 km)?
best_ring_feats = [
    ("Dipolo Barico R1 (2km) NW->SE",     pm_nw["pmsl__R1_2km_NW"] - pm_nw["pmsl__R1_2km_SE"]),
    ("Dipolo Barico R2 (5km) NW->SE",     pm_nw["pmsl__R2_5km_NW"] - pm_nw["pmsl__R2_5km_SE"]),
    ("Dipolo Barico R3 (10km) NW->SE",    pm_nw["pmsl__R3_10km_NW"] - pm_nw["pmsl__R3_10km_SE"]),
    ("Dipolo Barico R4 (20km) WNW->ESE",  pm_nw["pmsl__R4_20km_WNW"] - pm_nw["pmsl__R4_20km_ESE"]),
    ("Dipolo Barico R5 (40km) WNW->ESE",  pm_nw["pmsl__R5_40km_WNW"] - pm_nw["pmsl__R5_40km_ESE"]),
    ("Dipolo Barico R6 (70km) WNW->ESE (Capraia -> Siena/Follonica)", pm_nw["pmsl__R6_70km_WNW"] - pm_nw["pmsl__R6_70km_ESE"]),
    ("Dipolo Barico R7 (110km) WNW->ESE (Capo Corso -> Maremma)",     pm_nw["pmsl__R7_110km_WNW"] - pm_nw["pmsl__R7_110km_ESE"]),
    ("Dipolo Barico R7 (110km) NW->SE (Ligure -> Giglio)",            pm_nw["pmsl__R7_110km_NW"] - pm_nw["pmsl__R7_110km_SE"]),
    ("Aspirazione Termica R4 (20km) Val di Cecina (T_ESE - T_WNW)",   pm_nw["t2m__R4_20km_ESE"] - pm_nw["t2m__R4_20km_WNW"]),
    ("Aspirazione Termica R5 (40km) Volterra (T_ESE - T_WNW)",        pm_nw["t2m__R5_40km_ESE"] - pm_nw["t2m__R5_40km_WNW"]),
    ("Aspirazione Termica R6 (70km) Entroterra (T_ESE - T_WNW)",      pm_nw["t2m__R6_70km_ESE"] - pm_nw["t2m__R6_70km_WNW"]),
]
scale_rows = []
for label, s_nw in best_ring_feats:
    ok = s_nw.notna() & pm_nw["ws_obs"].notna()
    r_w, _ = pearsonr(s_nw[ok], pm_nw.loc[ok, "ws_obs"])
    r_e, _ = pearsonr(s_nw[ok], pm_nw.loc[ok, "err_under_AR25_R0"])
    scale_rows.append({
        "Scala_Spaziale_Concentrica": label,
        "r_Intensita_Maestrale": round(float(r_w), 3),
        "r_Sottostima_AROME": round(float(r_e), 3),
        "Valore_Medio": round(float(s_nw[ok].mean()), 2),
    })

log("## 7. Progressione Multi-Scala (`2 km -> 110 km`): Come cresce la correlazione allargando i cerchi da Vada?")
log("```text")
log(pd.DataFrame(scale_rows).to_string(index=False))
log("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")

# ==============================================================================
# 4. GENERAZIONE CRUSCOTTO POLARE / MULTI-SCALA (4 PANNELLI)
# ==============================================================================
fig = plt.figure(figsize=(16, 12))

# Pannello 1 (Polare): Correlazione della Depressione (P_Vada - P_nodo) con l'ingresso del Maestrale su tutti gli 88 punti
ax1 = fig.add_subplot(2, 2, 1, projection="polar")
ax1.set_theta_zero_location("N")
ax1.set_theta_direction(-1)
theta_rad = np.deg2rad(rad_df["Angle"].values)
r_log = np.log10(rad_df["R_km"].values + 1.0)
sc1 = ax1.scatter(theta_rad, r_log, c=rad_df["r_dP_Pull_Ingresso"], cmap="coolwarm", s=95, edgecolors="black", vmin=-0.55, vmax=0.55)
ax1.set_yticks(np.log10(np.array([2, 5, 10, 20, 40, 70, 110]) + 1.0))
ax1.set_yticklabels(["2km", "5km", "10km", "20km", "40km", "70km", "110km"], fontsize=8)
ax1.set_title("1. Mappa Polare Barica (89 Punti): Dove la Bassa Pressione\n(P_Vada − P_nodo) aspira il Maestrale [r Pearson]", pad=15)
plt.colorbar(sc1, ax=ax1, pad=0.1, label="Correlazione r con Maestrale")

# Pannello 2 (Polare): Correlazione del Riscaldamento (T_nodo - T_Vada) con l'ingresso del Maestrale
ax2 = fig.add_subplot(2, 2, 2, projection="polar")
ax2.set_theta_zero_location("N")
ax2.set_theta_direction(-1)
sc2 = ax2.scatter(theta_rad, r_log, c=rad_df["r_dT_Hot_Ingresso"], cmap="inferno", s=95, edgecolors="black", vmin=-0.3, vmax=0.55)
ax2.set_yticks(np.log10(np.array([2, 5, 10, 20, 40, 70, 110]) + 1.0))
ax2.set_yticklabels(["2km", "5km", "10km", "20km", "40km", "70km", "110km"], fontsize=8)
ax2.set_title("2. Mappa Polare Termica (89 Punti): Dove il Riscaldamento\n(T_nodo − T_Vada) innesca il Maestrale [r Pearson]", pad=15)
plt.colorbar(sc2, ax=ax2, pad=0.1, label="Correlazione r con Maestrale")

# Pannello 3: Curva di correlazione del Dipolo Barico in funzione del Raggio R (2 km -> 110 km)
ax3 = fig.add_subplot(2, 2, 3)
radii_num = [2, 5, 10, 20, 40, 70, 110]
r_ing_vals = [row["r_Ingresso"] for row in ring_summary]
r_int_vals = [row["r_Intensita"] for row in ring_summary]
ax3.plot(radii_num, r_ing_vals, "o-", color="#d62728", lw=2.5, markersize=8, label="Correlazione con Ingresso/Componente Maestrale")
ax3.plot(radii_num, r_int_vals, "s--", color="#1f77b4", lw=2.5, markersize=8, label="Correlazione con Intensità Maestrale Attivo (kn)")
for rx, y1, y2 in zip(radii_num, r_ing_vals, r_int_vals):
    ax3.annotate(f"{y1:.2f}", (rx, y1 + 0.018), fontsize=8, ha="center", color="#d62728")
    ax3.annotate(f"{y2:.2f}", (rx, y2 - 0.032), fontsize=8, ha="center", color="#1f77b4")
ax3.set_xscale("log")
ax3.set_xticks(radii_num)
ax3.set_xticklabels([f"{r} km" for r in radii_num])
ax3.set_ylim(0.0, 0.72)
ax3.set_xlabel("Raggio della Circonferenza Concentrica da Vada [km]")
ax3.set_ylabel("Correlazione di Pearson (r)")
ax3.set_title("3. Effetto Raggio (2 km → 110 km): A quale distanza da Vada\nil Dipolo Barico spiega davvero il Maestrale?")
ax3.grid(alpha=0.3)
ax3.legend(loc="lower right")

# Pannello 4: Confronto ERA5 vs AROME vs ICON-2I sui 4 Angoli ERA5
ax4 = fig.add_subplot(2, 2, 4)
df_cc = pd.DataFrame(comp_corr_rows)
y_pos = np.arange(len(df_cc))
h = 0.25
ax4.barh(y_pos + h, df_cc["r_ERA5_Rianalisi"], height=h, color="#2ca02c", label="ERA5 Rianalisi (28km)")
ax4.barh(y_pos,     df_cc["r_AROME_2.5km_t0"], height=h, color="#1f77b4", label="AROME 2.5km (t0)")
ax4.barh(y_pos - h, df_cc["r_ICON_2I_2.2km_t0"], height=h, color="#ff7f0e", label="ICON-2I 2.2km (t0)")
ax4.set_yticks(y_pos)
ax4.set_yticklabels([
    "ΔT Terra-Mare", "ΔP Lungo-Costa NW-SE", "ΔP Mare-Terra SW-NE",
    "Vento 925 hPa", "Comp. 300° 925 hPa", "Comp. 30° NNE 925 hPa",
    "Lapse 925-850 hPa", "Lapse Suolo-925 hPa"
], fontsize=8)
ax4.axvline(0.0, color="black", lw=0.8)
ax4.set_xlabel("Correlazione r con Intensità Reale del Maestrale a Vada")
ax4.set_title("4. Confronto sui 4 Angoli ERA5: Rianalisi ERA5 vs AROME vs ICON-2I")
ax4.legend(fontsize=8)
ax4.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
plt.close()
print(f"\n[OK] Report salvato in: {REPORT_PATH}", flush=True)
print(f"[OK] Cruscotto polare salvato in: {PLOT_PATH}", flush=True)

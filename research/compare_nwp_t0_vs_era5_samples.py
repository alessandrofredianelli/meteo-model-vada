import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(OUT_DIR, "report_fedelta_nwp_t0_vs_era5_campioni.md")

SAMPLE_DAYS = [
    ("2026-05-02", "02/05 (Maestrale 20kn)"),
    ("2026-05-07", "07/05 (Termica 14kn)"),
    ("2026-05-08", "08/05 (Deragliamento 18kn)"),
    ("2026-05-17", "17/05 (Termica 15kn)"),
    ("2026-05-18", "18/05 (Termica 16kn)"),
    ("2026-06-22", "22/06 (Esplosivo 26kn)"),
    ("2026-07-31", "31/07 (Maestrale 22kn)"),
    ("2026-10-08", "08/10 (Autunnale 24kn)"),
]

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Verifica Fedeltà NWP a $t_0$ (`AROME 2.5km` e `ICON-2I`) vs Rianalisi `ERA5` e Stazioni Reali (Escluso Vento 10m)")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), finestra pomeridiana **`12:00–18:00`**.")
log("- **Obiettivo:** Capire quanto lo stato dell'atmosfera visto a $t_0$ dai modelli NWP (`AROME` e `ICON-2I`) sia fedele alla rianalisi assimilata **ERA5** (e ai sensori reali LaMMA di pressione/temperatura) sulle variabili strutturali del motore del Maestrale:")
log("  1. **Quota `925 hPa` (`~750 m`):** Velocità del vento (`WS_925`), Direzione (`WD_925`), Componenti `WNW 300°` e `NNE 30°`, Temperatura (`T_925`).")
log("  2. **Quota `850 hPa` (`~1500 m`) e Stabilità Verticale:** Velocità (`WS_850`), Temperatura (`T_850`), **Gradiente Termico Verticale `925–850 hPa` (`T_925 - T_850`)**.")
log("  3. **Termodinamica e Barica Orizzontale sui 4 Angoli ERA5:** Temperatura a 2m (`NE_terra`, `SW_mare`), Contrasto Termico Terra-Mare (`ΔT = T_NE - T_SW`), Pressione a Vada (`P_obs` reale vs `ERA5` vs `AROME` vs `ICON`) e Gradiente Barico Lungo-Costa (`ΔP = P_NW - P_SE`).")
log("")

# 1. Load Vada Real (P, T, WS solo per riferimento)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt")
lamma["ws_obs"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
lamma["P_obs"]  = pd.to_numeric(lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
lamma["T_obs"]  = pd.to_numeric(lamma["Temperatura_Media_Aria_[°C]"], errors="coerce")
lamma["dt_hr"]  = lamma["dt"].dt.floor("h")
obs_hr = lamma.groupby("dt_hr")[["ws_obs", "P_obs", "T_obs"]].mean().reset_index().rename(columns={"dt_hr": "dt"})

# Load San Vincenzo & Giglio Castello/Porto per verifica reale termica/barica
def load_st_pt(fn, pref):
    d = pd.read_csv(os.path.join(DATA_DIR, "LAMMA", fn), na_values=[-999, "-999", -999.0])
    d["dt"] = pd.to_datetime(d.iloc[:, 0], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    d = d.dropna(subset=["dt"]).drop_duplicates("dt")
    d[f"T_{pref}"] = pd.to_numeric(d.iloc[:, 1], errors="coerce")
    d[f"P_{pref}"] = pd.to_numeric(d.iloc[:, 4], errors="coerce")
    d["dt_hr"] = d["dt"].dt.floor("h")
    return d.groupby("dt_hr")[[f"T_{pref}", f"P_{pref}"]].mean().reset_index().rename(columns={"dt_hr": "dt"})

for fn, pref in [("SAN_VINCENZO.csv", "svin"), ("FOLLONICA_(LAMMA).csv", "foll"), ("GIGLIO_PORTO.csv", "gpor"), ("GIGLIO_CASTELLO.csv", "gcas")]:
    obs_hr = pd.merge(obs_hr, load_st_pt(fn, pref), on="dt", how="left")

# 2. Load ERA5 corners comparison parquet (2024-2026) + CDS ERA5 raw nodes
om_c = pd.read_parquet(os.path.join(GH_DIR, "vada_om_ERA5_CORNERS", "om_era5_corners_comparison_2024_2026.parquet"))
om_c["dt"] = pd.to_datetime(om_c["time_solare"])

era_s = pd.read_parquet(os.path.join(DATA_DIR, "ERA5_Vada_Surface_All_RawNodes.parquet"))
era_p = pd.read_parquet(os.path.join(DATA_DIR, "ERA5_Vada_Pressure_All_RawNodes.parquet"))
era_s["dt"] = pd.to_datetime(era_s["time_solare"])
era_p["dt"] = pd.to_datetime(era_p["time_solare"])
cds_era = pd.merge(
    era_s.drop(columns=["time_utc", "time_solare"], errors="ignore").drop_duplicates("dt"),
    era_p.drop(columns=["time_utc", "time_solare"], errors="ignore").drop_duplicates("dt"),
    on="dt", how="inner"
)

df = pd.merge(obs_hr, om_c, on="dt", how="inner")
df = pd.merge(df, cds_era, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
df["hour"] = df["dt"].dt.hour
df["month"] = df["dt"].dt.month

# Calcolo grandezze derivate omogenee per ERA5, AROME (AR25) e ICON-2I (ICON)
# a) Componenti a 925 hPa su SE_vada (43.25, 10.50)
for tag, ws_c, wd_c, t925_c, ws850_c, wd850_c, t850_c, t_ne_c, t_sw_c, p_nw_c, p_se_c, p_sw_c, p_ne_c in [
    (
        "ERA5",
        "p925_ws_kn_SE_vada", "p925_wd_deg_SE_vada", "p925_t_c_SE_vada",
        "p850_ws_kn_SE_vada", "p850_wd_deg_SE_vada", "p850_t_c_SE_vada",
        "t2m_c_NE_terra", "t2m_c_SW_mare",
        "ERA5_pmsl__ERA5_NW_mare", "ERA5_pmsl__ERA5_SE_vada", "ERA5_pmsl__ERA5_SW_mare", "ERA5_pmsl__ERA5_NE_terra"
    ),
    (
        "AR25",
        "AR25_ws_925hPa__ERA5_SE_vada", "AR25_wd_925hPa__ERA5_SE_vada", "AR25_t_925hPa__ERA5_SE_vada",
        "AR25_ws_850hPa__ERA5_SE_vada", "AR25_wd_850hPa__ERA5_SE_vada", "AR25_t_850hPa__ERA5_SE_vada",
        "AR25_t2m__ERA5_NE_terra", "AR25_t2m__ERA5_SW_mare",
        "AR25_pmsl__ERA5_NW_mare", "AR25_pmsl__ERA5_SE_vada", "AR25_pmsl__ERA5_SW_mare", "AR25_pmsl__ERA5_NE_terra"
    ),
    (
        "ICON",
        "ICON_ws_925hPa__ERA5_SE_vada", "ICON_wd_925hPa__ERA5_SE_vada", "ICON_t_925hPa__ERA5_SE_vada",
        "ICON_ws_850hPa__ERA5_SE_vada", "ICON_wd_850hPa__ERA5_SE_vada", "ICON_t_850hPa__ERA5_SE_vada",
        "ICON_t2m__ERA5_NE_terra", "ICON_t2m__ERA5_SW_mare",
        "ICON_pmsl__ERA5_NW_mare", "ICON_pmsl__ERA5_SE_vada", "ICON_pmsl__ERA5_SW_mare", "ICON_pmsl__ERA5_NE_terra"
    ),
]:
    df[f"{tag}_ws925"]    = df[ws_c]
    df[f"{tag}_wd925"]    = df[wd_c]
    df[f"{tag}_wnw925"]   = df[ws_c] * np.cos(np.deg2rad(df[wd_c] - 300.0))
    df[f"{tag}_cross925"] = df[ws_c] * np.sin(np.deg2rad(df[wd_c] - 300.0))
    df[f"{tag}_t925"]     = df[t925_c]
    df[f"{tag}_ws850"]    = df[ws850_c]
    df[f"{tag}_wd850"]    = df[wd850_c]
    df[f"{tag}_t850"]     = df[t850_c]
    df[f"{tag}_lapse_925_850"] = df[t925_c] - df[t850_c]
    df[f"{tag}_T_NE"]     = df[t_ne_c]
    df[f"{tag}_T_SW"]     = df[t_sw_c]
    df[f"{tag}_dT_NE_SW"] = df[t_ne_c] - df[t_sw_c]
    df[f"{tag}_P_SE"]     = df[p_se_c]
    df[f"{tag}_dP_NW_SE"] = df[p_nw_c] - df[p_se_c]
    df[f"{tag}_dP_SW_NE"] = df[p_sw_c] - df[p_ne_c]

pm = df[df["hour"].between(12, 18)].copy().reset_index(drop=True)
pm_summer = pm[pm["month"].between(4, 9)].copy().reset_index(drop=True)

# ==============================================================================
# 1. METRICHE GLOBALI DI FEDELTÀ NWP t0 vs ERA5 (SU TUTTE LE ORE 12-18 APR-SET 2024-2026)
# ==============================================================================
global_metrics = []
for var_code, label, unit in [
    ("t925",          "Temperatura 925 hPa (~750m)", "°C"),
    ("t850",          "Temperatura 850 hPa (~1500m)", "°C"),
    ("lapse_925_850", "Lapse Rate 925–850 hPa (T925 - T850)", "°C"),
    ("ws925",         "Velocità Vento 925 hPa (~750m)", "kn"),
    ("wnw925",        "Componente Maestrale (300°) a 925 hPa", "kn"),
    ("cross925",      "Componente Trasversale NNE (30°) a 925 hPa", "kn"),
    ("ws850",         "Velocità Vento 850 hPa (~1500m)", "kn"),
    ("P_SE",          "Pressione MSL su SE_vada", "hPa"),
    ("dP_NW_SE",      "Gradiente Barico Lungo-Costa (NW_mare - SE_vada)", "hPa"),
    ("dP_SW_NE",      "Gradiente Barico Mare-Terra (SW_mare - NE_terra)", "hPa"),
    ("T_SW",          "Temperatura 2m Mare (SW_mare)", "°C"),
    ("T_NE",          "Temperatura 2m Terra (NE_terra)", "°C"),
    ("dT_NE_SW",      "Contrasto Termico Terra-Mare (NE_terra - SW_mare)", "°C"),
]:
    e_val = pm_summer[f"ERA5_{var_code}"]
    a_val = pm_summer[f"AR25_{var_code}"]
    i_val = pm_summer[f"ICON_{var_code}"]
    ok = e_val.notna() & a_val.notna() & i_val.notna()
    e_v, a_v, i_v = e_val[ok], a_val[ok], i_val[ok]

    global_metrics.append({
        "Variabile_Atmosferica": f"{label} [{unit}]",
        "MAE_AR25_vs_ERA5": round(float(np.mean(np.abs(a_v - e_v))), 2),
        "Bias_AR25_vs_ERA5": round(float(np.mean(a_v - e_v)), 2),
        "r_AR25_ERA5": round(float( np.corrcoef(a_v, e_v)[0, 1] ), 3),
        "MAE_ICON_vs_ERA5": round(float(np.mean(np.abs(i_v - e_v))), 2),
        "Bias_ICON_vs_ERA5": round(float(np.mean(i_v - e_v)), 2),
        "r_ICON_ERA5": round(float( np.corrcoef(i_v, e_v)[0, 1] ), 3),
    })

log("## 1. Fedeltà Globale NWP a $t_0$ vs Rianalisi ERA5 (`N = " + str(len(pm_summer)) + "` ore pomeridiane `12:00–18:00`, Aprile–Settembre 2024–2026)")
log("Quanto sono vicini `AROME 2.5km` e `ICON-2I` a $t_0$ rispetto alla rianalisi `ERA5` su ciascun livello atmosferico?")
log("```text")
log(pd.DataFrame(global_metrics).to_string(index=False))
log("```")
log("")

# ==============================================================================
# 2. CONFRONTO DETTAGLIATO SUGLI 8 GIORNI CAMPIONE (12:00-18:00 MEDIA POMERIDIANA)
# ==============================================================================
# Tabella 2A: Quota 925 hPa & 850 hPa (Vento in quota, Componenti 300° e 30°, Temperature e Lapse Rate 925-850)
t2a_rows = []
t2b_rows = []
t2c_rows = []

for dt_s, lbl in SAMPLE_DAYS:
    g = pm[pm["date"] == dt_s]
    if g.empty:
        continue
    # Tabella 2A: 925 hPa Wind (WS, WNW 300°, Cross 30° NNE)
    t2a_rows.append({
        "Giorno": lbl,
        "Vada_Obs": round(float(g["ws_obs"].max()), 1),
        "WS925_ERA5": round(float(g["ERA5_ws925"].mean()), 1),
        "WS925_AR25": round(float(g["AR25_ws925"].mean()), 1),
        "WS925_ICON": round(float(g["ICON_ws925"].mean()), 1),
        "WNW300_ERA5": round(float(g["ERA5_wnw925"].mean()), 1),
        "WNW300_AR25": round(float(g["AR25_wnw925"].mean()), 1),
        "WNW300_ICON": round(float(g["ICON_wnw925"].mean()), 1),
        "Cross30_ERA5": round(float(g["ERA5_cross925"].mean()), 1),
        "Cross30_AR25": round(float(g["AR25_cross925"].mean()), 1),
        "Cross30_ICON": round(float(g["ICON_cross925"].mean()), 1),
    })

    # Tabella 2B: Struttura Termica Verticale (T_925, T_850, Lapse Rate 925-850 + Giglio Reale 0-470m)
    lapse_giglio = float((g["T_gpor"] - g["T_gcas"]).mean()) if g["T_gpor"].notna().any() else np.nan
    t2b_rows.append({
        "Giorno": lbl,
        "T925_ERA5": round(float(g["ERA5_t925"].mean()), 1),
        "T925_AR25": round(float(g["AR25_t925"].mean()), 1),
        "T925_ICON": round(float(g["ICON_t925"].mean()), 1),
        "T850_ERA5": round(float(g["ERA5_t850"].mean()), 1),
        "T850_AR25": round(float(g["AR25_t850"].mean()), 1),
        "T850_ICON": round(float(g["ICON_t850"].mean()), 1),
        "Lapse_ERA5": round(float(g["ERA5_lapse_925_850"].mean()), 2),
        "Lapse_AR25": round(float(g["AR25_lapse_925_850"].mean()), 2),
        "Lapse_ICON": round(float(g["ICON_lapse_925_850"].mean()), 2),
        "Lapse_Giglio_Reale": round(lapse_giglio, 2),
    })

    # Tabella 2C: Pressione, Gradiente Barico Lungo-Costa e Contrasto Termico Terra-Mare (4 angoli ERA5 + Stazioni Reali)
    dp_real_vf = float((g["P_obs"] - g["P_foll"]).mean()) if g["P_foll"].notna().any() else np.nan
    t2c_rows.append({
        "Giorno": lbl,
        "P_Vada_Reale": round(float(g["P_obs"].mean()), 1),
        "P_SE_ERA5": round(float(g["ERA5_P_SE"].mean()), 1),
        "P_SE_AR25": round(float(g["AR25_P_SE"].mean()), 1),
        "P_SE_ICON": round(float(g["ICON_P_SE"].mean()), 1),
        "dP_NW_SE_ERA5": round(float(g["ERA5_dP_NW_SE"].mean()), 2),
        "dP_NW_SE_AR25": round(float(g["AR25_dP_NW_SE"].mean()), 2),
        "dP_NW_SE_ICON": round(float(g["ICON_dP_NW_SE"].mean()), 2),
        "dT_NE_SW_ERA5": round(float(g["ERA5_dT_NE_SW"].mean()), 2),
        "dT_NE_SW_AR25": round(float(g["AR25_dT_NE_SW"].mean()), 2),
        "dT_NE_SW_ICON": round(float(g["ICON_dT_NE_SW"].mean()), 2),
    })

log("## 2. Confronto sugli 8 Giorni Campione (`12:00–18:00` solare `Etc/GMT-1`)")
log("### 2A. Dinamica in Quota a `925 hPa` (`~750 m`): Velocità (`WS925`), Componente Maestrale (`WNW300`) e Componente NNE (`Cross30`)")
log("```text")
log(pd.DataFrame(t2a_rows).to_string(index=False))
log("```")
log("")

log("### 2B. Termodinamica in Quota (`T_925`, `T_850`) e Instabilità Verticale (`Lapse Rate 925–850 hPa` vs Sonda Reale Giglio `0–470m`)")
log("```text")
log(pd.DataFrame(t2b_rows).to_string(index=False))
log("```")
log("")

log("### 2C. Pressione al Suolo (`P_Vada Reale` vs Modelli), Gradiente Barico Lungo-Costa (`NW_mare - SE_vada`) e Contrasto Termico Terra-Mare (`NE_terra - SW_mare`)")
log("```text")
log(pd.DataFrame(t2c_rows).to_string(index=False))
log("```")
log("")

# ==============================================================================
# 3. FOCUS ORA-PER-ORA SUI 2 GIORNI DI DERAGLIAMENTO ESTREMO: 08/05/2026 e 22/06/2026
# ==============================================================================
for focus_dt, focus_title in [
    ("2026-05-08", "08/05/2026 (Deragliamento Primaverile: Vada 17.0 kn vs AROME 10.1 kn)"),
    ("2026-06-22", "22/06/2026 (Maestrale Esplosivo: Vada 24.0 kn orari / 26.4 kn 15m vs AROME 14.4 kn)"),
]:
    sub = df[(df["date"] == focus_dt) & (df["hour"].between(9, 19))].copy()
    hr_rows = []
    for _, r in sub.iterrows():
        hr_rows.append({
            "Ora": f"{int(r['hour']):02d}:00",
            "Vada_Obs": round(float(r["ws_obs"]), 1),
            "WS925_ERA5": round(float(r["ERA5_ws925"]), 1),
            "WS925_AR25": round(float(r["AR25_ws925"]), 1),
            "WS925_ICON": round(float(r["ICON_ws925"]), 1),
            "WD925_ERA5": round(float(r["ERA5_wd925"]), 0),
            "WD925_AR25": round(float(r["AR25_wd925"]), 0),
            "WD925_ICON": round(float(r["ICON_wd925"]), 0),
            "Lapse_ERA5": round(float(r["ERA5_lapse_925_850"]), 2),
            "Lapse_AR25": round(float(r["AR25_lapse_925_850"]), 2),
            "Lapse_ICON": round(float(r["ICON_lapse_925_850"]), 2),
            "dT_ERA5": round(float(r["ERA5_dT_NE_SW"]), 2),
            "dT_AR25": round(float(r["AR25_dT_NE_SW"]), 2),
            "dT_ICON": round(float(r["ICON_dT_NE_SW"]), 2),
        })
    log(f"## 3. Radiografia Ora-per-Ora (`09:00–19:00`): {focus_title}")
    log("```text")
    log(pd.DataFrame(hr_rows).to_string(index=False))
    log("```")
    log("")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"[OK] Report salvato in: {REPORT_PATH}", flush=True)

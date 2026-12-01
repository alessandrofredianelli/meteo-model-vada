import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.tree import DecisionTreeRegressor, export_text

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(OUT_DIR, "report_motore_maestrale_zero_bias.md")

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Analisi Zero-Bias del Determinante ('Motore') del Maestrale a Vada (2022–2026)")
log("- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`) su tutte le serie.")
log("- **Fonti Dati Reali & Atmosferiche Integrate (Marzo–Ottobre 2022–2026):**")
log("  1. **Osservazioni Reali LaMMA 15m (`VADA 3950` + 8 Stazioni Tirreniche/Costiere):** `SAN_VINCENZO` (29 km SSE), `FOLLONICA` (54 km SE), `PIANOSA` (89 km SSW, mare aperto), `CASTIGLIONE` (75 km SE), `MONTECRISTO` (114 km S, quota 85m), `GIGLIO_PORTO` (118 km SSE, 0m), `GIGLIO_CASTELLO` (118 km SSE, **quota 470m s.l.m.**, sonda reale in quota!).")
log("  2. **Rianalisi ERA5 3D (`ERA5_Vada_Surface_All_RawNodes` + `ERA5_Vada_Pressure_All_RawNodes`):** 4 nodi puri attorno a Vada (`NW_mare`, `NE_terra`, `SW_mare`, `SE_vada`) con superficie (`10m, T2m, P_surf, BLH, TCC`) e livelli in quota **`925 hPa` (~750m)** e **`850 hPa` (~1500m)**.")
log("  3. **Modelli NWP Alta Risoluzione a $t_0$ (`NWP_ICON2I_AROME_VADA.csv`):** `AROME 2.5km`, `AROME-HD 1.3km`, `ICON-2I 2.2km` (2024–2026).")
log("")

# ==============================================================================
# 1. CARICAMENTO STAZIONI LAMMA (ORARIO 00m + AGGREGATO GIORNALIERO)
# ==============================================================================
def load_lamma_station(path, prefix):
    df = pd.read_csv(path, na_values=[-999, "-999", -999.0])
    df["dt"] = pd.to_datetime(df.iloc[:, 0], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    t = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    rh = pd.to_numeric(df.iloc[:, 2], errors="coerce")
    rad = pd.to_numeric(df.iloc[:, 3], errors="coerce") / 900.0  # W/m2
    p = pd.to_numeric(df.iloc[:, 4], errors="coerce")
    ws = pd.to_numeric(df.iloc[:, 5], errors="coerce") * 1.94384  # m/s -> kn
    wd = pd.to_numeric(df.iloc[:, 6], errors="coerce")
    wd = np.where((wd <= 0) | (wd > 360), np.nan, wd)
    gust = pd.to_numeric(df.iloc[:, 7], errors="coerce") * 1.94384

    # Componenti zonale (u: da W verso E), meridionale (v: da S verso N) e lungo asse Maestrale 300° (wnw)
    r = np.deg2rad(wd)
    u = -ws * np.sin(r)
    v = -ws * np.cos(r)
    # Componente lungo 300° (Maestrale puro a Vada: vento che proviene da 300°)
    proj_300 = ws * np.cos(np.deg2rad(wd - 300.0))

    out = pd.DataFrame({
        "dt": df["dt"],
        f"T_{prefix}": t,
        f"RH_{prefix}": rh,
        f"rad_{prefix}": rad,
        f"P_{prefix}": p,
        f"ws_{prefix}": ws,
        f"wd_{prefix}": wd,
        f"gust_{prefix}": gust,
        f"u_{prefix}": u,
        f"v_{prefix}": v,
        f"maestrale_comp_{prefix}": proj_300,
    })
    # Aggregazione oraria centrata su HH:00 (media tra HH-45m e HH:00)
    out["dt_hr"] = out["dt"].dt.floor("h")
    hr = out.groupby("dt_hr").mean(numeric_only=True).reset_index().rename(columns={"dt_hr": "dt"})
    return hr

vada_hr = load_lamma_station(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), "vada")
st_files = [
    ("SAN_VINCENZO.csv", "svin"),
    ("FOLLONICA_(LAMMA).csv", "foll"),
    ("PIANOSA_(LAMMA).csv", "pian"),
    ("CASTIGLIONE_(LAMMA).csv", "cast"),
    ("MONTECRISTO_(LAMMA).csv", "mont"),
    ("GIGLIO_PORTO.csv", "gpor"),
    ("GIGLIO_CASTELLO.csv", "gcas"),
]
df_all = vada_hr.copy()
for fn, pref in st_files:
    p = os.path.join(DATA_DIR, "LAMMA", fn)
    if os.path.exists(p):
        st_hr = load_lamma_station(p, pref)
        df_all = pd.merge(df_all, st_hr, on="dt", how="left")

# ==============================================================================
# 2. CARICAMENTO ERA5 (SUPERFICIE + 925/850 hPa SUI 4 NODI PURI)
# ==============================================================================
era_s = pd.read_parquet(os.path.join(DATA_DIR, "ERA5_Vada_Surface_All_RawNodes.parquet"))
era_p = pd.read_parquet(os.path.join(DATA_DIR, "ERA5_Vada_Pressure_All_RawNodes.parquet"))
era_s["dt"] = pd.to_datetime(era_s["time_solare"])
era_p["dt"] = pd.to_datetime(era_p["time_solare"])
era = pd.merge(
    era_s.drop(columns=["time_utc", "time_solare"], errors="ignore").drop_duplicates("dt"),
    era_p.drop(columns=["time_utc", "time_solare"], errors="ignore").drop_duplicates("dt"),
    on="dt", how="inner"
)

df_all = pd.merge(df_all, era, on="dt", how="inner").sort_values("dt").reset_index(drop=True)

# Carichiamo anche NWP (2024-2026) per l'analisi dello scarto dei modelli
nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates("dt").sort_values("dt")
df_all = pd.merge(df_all, nwp.drop(columns=["time_solare"]), on="dt", how="left")

df_all["date"] = df_all["dt"].dt.strftime("%Y-%m-%d")
df_all["year"] = df_all["dt"].dt.year
df_all["month"] = df_all["dt"].dt.month
df_all["hour"] = df_all["dt"].dt.hour

# Filtriamo stagione termica Aprile-Settembre (mesi 4..9)
df_all = df_all[df_all["month"].between(4, 9)].copy().reset_index(drop=True)

# ==============================================================================
# 3. COSTRUZIONE FEATURE FISICHE 3D ZERO-BIAS (ERA5 + STAZIONI REALI)
# ==============================================================================
# A) Componenti proiettate lungo l'asse del Maestrale (300°) a tutte le quote ERA5
for lvl_prefix, ws_col, wd_col in [
    ("10m_SE", "ws10_kn_SE_vada", "wd10_deg_SE_vada"),
    ("10m_NW", "ws10_kn_NW_mare", "wd10_deg_NW_mare"),
    ("10m_SW", "ws10_kn_SW_mare", "wd10_deg_SW_mare"),
    ("10m_NE", "ws10_kn_NE_terra", "wd10_deg_NE_terra"),
    ("925_SE", "p925_ws_kn_SE_vada", "p925_wd_deg_SE_vada"),
    ("925_NW", "p925_ws_kn_NW_mare", "p925_wd_deg_NW_mare"),
    ("850_SE", "p850_ws_kn_SE_vada", "p850_wd_deg_SE_vada"),
]:
    df_all[f"wnw_{lvl_prefix}"] = df_all[ws_col] * np.cos(np.deg2rad(df_all[wd_col] - 300.0))
    # Componente trasversale (30°: Grecale/Tramontana + vs Libeccio -)
    df_all[f"cross30_{lvl_prefix}"] = df_all[ws_col] * np.sin(np.deg2rad(df_all[wd_col] - 300.0))

# B) Gradienti Termici Verticali (Stabilità / Instabilità colonna d'aria)
# Più T_suolo - T_925 è alto (> 6-7°C su ~750m), più la colonna è instabile (adiabatica secca) e mescola il vento da 925 hPa giù a 10m!
df_all["lapse_surf_925_terra"] = df_all["t2m_c_NE_terra"] - df_all["p925_t_c_NE_terra"]
df_all["lapse_surf_925_vada"]  = df_all["t2m_c_SE_vada"] - df_all["p925_t_c_SE_vada"]
df_all["lapse_surf_925_mare"]  = df_all["t2m_c_SW_mare"] - df_all["p925_t_c_SW_mare"]
df_all["lapse_925_850_vada"]   = df_all["p925_t_c_SE_vada"] - df_all["p850_t_c_SE_vada"]
df_all["lapse_surf_850_terra"] = df_all["t2m_c_NE_terra"] - df_all["p850_t_c_NE_terra"]

# Sonda verticale REALE nel Tirreno: Giglio Porto (0m) - Giglio Castello (470m)
df_all["lapse_real_giglio_470m"] = df_all["T_gpor"] - df_all["T_gcas"]

# C) Contrasti Termici e di Strato Limite (BLH) Terra-Mare e Lungo-Costa
df_all["dT_NE_terra_SW_mare"] = df_all["t2m_c_NE_terra"] - df_all["t2m_c_SW_mare"]
df_all["dT_SE_vada_SW_mare"]  = df_all["t2m_c_SE_vada"] - df_all["t2m_c_SW_mare"]
df_all["dT_NE_terra_NW_mare"] = df_all["t2m_c_NE_terra"] - df_all["t2m_c_NW_mare"]
df_all["dT_925_NE_SW"]        = df_all["p925_t_c_NE_terra"] - df_all["p925_t_c_SW_mare"]

df_all["dBLH_NE_terra_SW_mare"] = df_all["blh_m_NE_terra"] - df_all["blh_m_SW_mare"]
df_all["dBLH_SE_vada_SW_mare"]  = df_all["blh_m_SE_vada"] - df_all["blh_m_SW_mare"]
df_all["BLH_ratio_terra_mare"]  = df_all["blh_m_NE_terra"] / (df_all["blh_m_SW_mare"] + 50.0)

# D) Gradienti Barici Orizzontali (calibrati per rimuovere l'offset idrostatico mediano di quota)
def norm_dp(s1, s2):
    med = (s1 - s2).median()
    return (s1 - s2) - med

# ERA5 dipoli barici:
# 1. Mare -> Terra (SW_mare - NE_terra): positivo quando sulla terra c'è bassa termica rispetto al mare
df_all["dP_era5_SWmare_NEterra"] = norm_dp(df_all["sp_hpa_SW_mare"], df_all["sp_hpa_NE_terra"])
# 2. Lungo-costa NordOvest -> SudEst (NW_mare - SE_vada): positivo quando la pressione è più alta a NW (Livorno/Ligure) che a SE (Vada/Maremma)
df_all["dP_era5_NWmare_SEvada"]  = norm_dp(df_all["sp_hpa_NW_mare"], df_all["sp_hpa_SE_vada"])
# 3. Largo Ovest -> Costa Vada (SW_mare - SE_vada)
df_all["dP_era5_SWmare_SEvada"]  = norm_dp(df_all["sp_hpa_SW_mare"], df_all["sp_hpa_SE_vada"])

# Dipoli barici e termici REALI tra stazioni LaMMA lungo la costa e arcipelago
df_all["dP_real_Vada_Svin"] = norm_dp(df_all["P_vada"], df_all["P_svin"])   # Vada (N) - San Vincenzo (29km S)
df_all["dP_real_Vada_Foll"] = norm_dp(df_all["P_vada"], df_all["P_foll"])   # Vada (N) - Follonica (54km SE)
df_all["dP_real_Vada_Cast"] = norm_dp(df_all["P_vada"], df_all["P_cast"])   # Vada (N) - Castiglione (75km SE)
df_all["dP_real_Vada_Gpor"] = norm_dp(df_all["P_vada"], df_all["P_gpor"])   # Vada (N) - Giglio Porto (118km SSE)
df_all["dP_real_Pian_Foll"] = norm_dp(df_all["P_pian"], df_all["P_foll"])   # Pianosa (Mare W) - Follonica (Costa E)

# Shear verticale e indice di accoppiamento (Coupling Index)
df_all["shear_ws_925_10m"] = df_all["p925_ws_kn_SE_vada"] - df_all["ws10_kn_SE_vada"]
ang_sh = np.abs(df_all["p925_wd_deg_SE_vada"] - df_all["wd10_deg_SE_vada"]) % 360.0
df_all["shear_dir_925_10m"] = np.minimum(ang_sh, 360.0 - ang_sh)

# Tendenze temporali 3h (dinamica mattutina -> pomeridiana)
grp_d = df_all.groupby("date")
df_all["dP_3h_vada"]      = grp_d["P_vada"].diff(3)
df_all["dP_3h_NE_terra"]  = grp_d["sp_hpa_NE_terra"].diff(3)
# Differenziale di calo barico Terra vs Mare in 3h (quanto più velocemente scende la pressione a terra rispetto al mare)
df_all["ddP_3h_SWmare_NEterra"] = grp_d["dP_era5_SWmare_NEterra"].diff(3)
df_all["ddP_3h_NWmare_SEvada"]  = grp_d["dP_era5_NWmare_SEvada"].diff(3)
df_all["dBLH_3h_NE_terra"]      = grp_d["blh_m_NE_terra"].diff(3)
df_all["dT_3h_NE_terra"]        = grp_d["t2m_c_NE_terra"].diff(3)

# ==============================================================================
# 4. ANALISI 1 — CLASSIFICAZIONE DEI REGIMI GIORNALIERI DI MAESTRALE (12:00-18:00)
# ==============================================================================
pm = df_all[df_all["hour"].between(12, 18) & df_all["ws_vada"].notna() & df_all["wd_vada"].notna()].copy()
pm["is_nw_dir"] = pm["wd_vada"].between(250, 335)

# Aggregazione giornaliera (pomeriggio 12-18 vs mattina 08-11)
am = df_all[df_all["hour"].between(8, 11)].copy()

CANDIDATE_VARS = [
    # Quota 925 hPa (~750m)
    "wnw_925_SE", "wnw_925_NW", "p925_ws_kn_SE_vada", "cross30_925_SE",
    # Quota 850 hPa (~1500m)
    "wnw_850_SE", "p850_ws_kn_SE_vada",
    # Superficie ERA5 10m
    "wnw_10m_SE", "wnw_10m_NW", "wnw_10m_SW", "ws10_kn_SE_vada", "ws10_kn_NW_mare",
    # Strato Limite (BLH) e nubi/radiazione
    "blh_m_NE_terra", "blh_m_SE_vada", "blh_m_SW_mare",
    "dBLH_NE_terra_SW_mare", "dBLH_SE_vada_SW_mare", "BLH_ratio_terra_mare", "dBLH_3h_NE_terra",
    "tcc_pct_SE_vada", "rad_vada",
    # Stabilità Verticale (Lapse Rate)
    "lapse_surf_925_terra", "lapse_surf_925_vada", "lapse_surf_925_mare",
    "lapse_925_850_vada", "lapse_surf_850_terra", "lapse_real_giglio_470m",
    # Contrasti Termici Orizzontali
    "dT_NE_terra_SW_mare", "dT_SE_vada_SW_mare", "dT_NE_terra_NW_mare", "dT_925_NE_SW", "dT_3h_NE_terra",
    # Gradienti Barici Orizzontali ERA5 e Dinamica 3h
    "dP_era5_SWmare_NEterra", "dP_era5_NWmare_SEvada", "dP_era5_SWmare_SEvada",
    "ddP_3h_SWmare_NEterra", "ddP_3h_NWmare_SEvada", "dP_3h_vada", "dP_3h_NE_terra",
    # Gradienti Barici e Vento REALI Lungo-Costa / Arcipelago
    "dP_real_Vada_Svin", "dP_real_Vada_Foll", "dP_real_Vada_Cast", "dP_real_Vada_Gpor", "dP_real_Pian_Foll",
    # Shear verticale
    "shear_ws_925_10m", "shear_dir_925_10m",
]

# Ranking ORARIO istantaneo (12:00 - 18:00) su TUTTE le giornate Apr-Set (target: componente Maestrale reale a Vada e Velocità nei giorni di Maestrale)
def compute_rankings(sub_df, target_col, var_list, top_n=25):
    rows = []
    y = sub_df[target_col].values
    for v in var_list:
        if v not in sub_df.columns:
            continue
        x = sub_df[v].values
        ok = np.isfinite(x) & np.isfinite(y)
        if np.sum(ok) < 100:
            continue
        r_p, _ = pearsonr(x[ok], y[ok])
        r_s, _ = spearmanr(x[ok], y[ok])
        mi = mutual_info_regression(x[ok].reshape(-1, 1), y[ok], random_state=42)[0]
        rows.append({
            "Variabile": v,
            "Pearson_r": round(float(r_p), 3),
            "Abs_r": round(abs(float(r_p)), 3),
            "Spearman_rho": round(float(r_s), 3),
            "Mutual_Info": round(float(mi), 3),
            "N_ore": int(np.sum(ok)),
        })
    res = pd.DataFrame(rows).sort_values("Abs_r", ascending=False).reset_index(drop=True)
    return res.head(top_n)

log("## 1. Ranking Zero-Bias (Orario `12:00–18:00`, Aprile–Settembre 2022–2026)")
log("### 1A. Cosa determina l'INGRESSO e la COMPONENTE di Maestrale a Vada (`maestrale_comp_vada`, su tutte le giornate `N = " + str(len(pm)) + "` ore)?")
rk_comp = compute_rankings(pm, "maestrale_comp_vada", CANDIDATE_VARS, top_n=25)
log("```text")
log(rk_comp.to_string(index=False))
log("```")
log("")

# Ora filtriamo SOLO le ore in cui a Vada c'è effettivamente Maestrale attivo (wd_vada 250°..335°)
# Questa è la domanda più sottile: QUANDO IL MAESTRALE C'È, cosa decide se fa 9 kn, 14 kn o 24 kn?
pm_nw = pm[pm["is_nw_dir"]].copy()
log(f"### 1B. Quando il Maestrale è ATTIVO (`250°–335°`, `N = {len(pm_nw)}` ore), cosa determina la sua INTENSITÀ (`ws_vada` da 6 a 26 kn)?")
rk_ws_nw = compute_rankings(pm_nw, "ws_vada", CANDIDATE_VARS, top_n=25)
log("```text")
log(rk_ws_nw.to_string(index=False))
log("```")
log("")

# ==============================================================================
# 5. ANALISI 2 — PRECURSORI MATTUTINI (08:00-11:00) -> FORZA DEL MAESTRALE POMERIDIANO (13:00-18:00)
# ==============================================================================
pm_day = pm.groupby("date").agg(
    ws_pm_mean=("ws_vada", "mean"),
    ws_pm_max=("ws_vada", "max"),
    nw_comp_pm=("maestrale_comp_vada", "mean"),
    nw_frac_pm=("is_nw_dir", "mean"),
).reset_index()

am_agg = am.groupby("date")[CANDIDATE_VARS].mean().reset_index()
day_df = pd.merge(pm_day, am_agg, on="date", how="inner")

# Giorni con Maestrale prevalente nel pomeriggio (almeno 50% delle ore 12-18 nel settore 250-335°)
day_nw = day_df[day_df["nw_frac_pm"] >= 0.50].copy().reset_index(drop=True)

log(f"## 2. Precursori Mattutini (`08:00–11:00`) della Potenza Pomeridiana (`12:00–18:00`)")
log(f"- Totale giornate Aprile–Settembre analizzate: **`{len(day_df)}` giorni** (`2022–2026`).")
log(f"- Giornate con Maestrale pomeridiano attivo (`>=50%` ore tra `250°–335°`): **`{len(day_nw)}` giorni**.")
log("")
log("### 2A. Quali variabili misurate la MATTINA (`08:00–11:00`) predicono il PICCO/MEDIA del Maestrale nel pomeriggio?")
rk_am_nw = compute_rankings(day_nw, "ws_pm_mean", CANDIDATE_VARS, top_n=20)
log("```text")
log(rk_am_nw.to_string(index=False))
log("```")
log("")

# ==============================================================================
# 6. ANALISI 3 — CONFRONTO ANATOMICO TRA I 4 REGIMI DI MAESTRALE
# ==============================================================================
def classify_maestrale_day(row):
    if row["nw_frac_pm"] < 0.40:
        return "0_Non_Maestrale"
    m = row["ws_pm_mean"]
    mx = row["ws_pm_max"]
    if m >= 15.0 or mx >= 19.5:
        return "3_Maestrale_Forte (>=15kn medi o >=19.5kn max)"
    elif m >= 11.5:
        return "2_Maestrale_Discreto (11.5-15kn medi)"
    else:
        return "1_Maestrale_Debole (<11.5kn medi)"

# Aggregato pomeridiano di tutte le variabili fisiche per giorno
pm_vars_day = pm.groupby("date")[CANDIDATE_VARS].mean().reset_index()
day_full = pd.merge(pm_day, pm_vars_day, on="date", how="inner")
day_full["Regime"] = day_full.apply(classify_maestrale_day, axis=1)

KEY_ANATOMY = [
    "ws_pm_mean", "ws_pm_max",
    "wnw_925_SE", "p925_ws_kn_SE_vada", "wnw_850_SE",
    "blh_m_NE_terra", "dBLH_NE_terra_SW_mare",
    "lapse_surf_925_terra", "lapse_surf_925_vada", "lapse_real_giglio_470m",
    "dT_NE_terra_SW_mare",
    "dP_era5_NWmare_SEvada", "dP_era5_SWmare_NEterra",
    "dP_real_Vada_Foll", "dP_real_Vada_Gpor", "dP_real_Pian_Foll",
    "rad_vada",
]

anat_tbl = day_full.groupby("Regime")[KEY_ANATOMY].mean().round(2)
anat_cnt = day_full.groupby("Regime").size().rename("N_Giorni")
anat_out = pd.concat([anat_cnt, anat_tbl], axis=1)

log("## 3. Anatomia Fisica dei 4 Regimi Giornalieri (`12:00–18:00`, Valori Medi per Regime)")
log("```text")
log(anat_out.T.to_string())
log("```")
log("")

# ==============================================================================
# 7. ANALISI 4 — COSA SPIEGA L'ERRORE (SOTTOSTIMA) DI AROME & ICON NEI GIORNI DI MAESTRALE?
# ==============================================================================
pm_24_26 = pm_nw[pm_nw["wind_speed_10m_meteofrance_arome_france"].notna()].copy()
pm_24_26["err_under_AR25"] = pm_24_26["ws_vada"] - pm_24_26["wind_speed_10m_meteofrance_arome_france"]
pm_24_26["err_under_ICON"] = pm_24_26["ws_vada"] - pm_24_26["wind_speed_10m_italia_meteo_arpae_icon_2i"]

log("## 4. Perché i modelli NWP (AROME 2.5km e ICON-2I) a volte sottostimano il Maestrale?")
log(f"Correlazione con la sottostima di AROME (`ws_vada - ws_AR25`, `N = {len(pm_24_26)}` ore di Maestrale nel 2024–2026):")
rk_err_ar = compute_rankings(pm_24_26, "err_under_AR25", CANDIDATE_VARS, top_n=15)
log("```text")
log(rk_err_ar.to_string(index=False))
log("```")
log("")

# ==============================================================================
# 8. ALBERO DI DECISIONE FISICO INTERPRETABILE (LA "LEGGE DEL MOTORE")
# ==============================================================================
TREE_FEATS = [
    "wnw_925_SE", "p925_ws_kn_SE_vada", "blh_m_NE_terra", "dBLH_NE_terra_SW_mare",
    "lapse_surf_925_terra", "dT_NE_terra_SW_mare",
    "dP_era5_NWmare_SEvada", "dP_era5_SWmare_NEterra",
    "dP_real_Vada_Foll", "dP_real_Pian_Foll", "rad_vada"
]
tr_clean = pm_nw.dropna(subset=TREE_FEATS + ["ws_vada"]).copy()
dt_reg = DecisionTreeRegressor(max_depth=3, min_samples_leaf=120, random_state=42)
dt_reg.fit(tr_clean[TREE_FEATS], tr_clean["ws_vada"])

log("## 5. Legge Fisica ad Albero (Soglie Oggettive dell'Intensità del Maestrale `12:00–18:00`)")
log("```text")
log(export_text(dt_reg, feature_names=TREE_FEATS, decimals=2))
log("```")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"\n[OK] Report salvato in: {REPORT_PATH}", flush=True)

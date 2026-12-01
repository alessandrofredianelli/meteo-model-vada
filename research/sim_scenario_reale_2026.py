import os
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.maestrale_engine_live import run_maestrale_engine_inference, load_maestrale_engine_artifacts

DATA_DIR = os.path.join(BASE_DIR, "data_lake")
GH_DIR = os.path.join(DATA_DIR, "gh_om_artifacts")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(OUT_DIR, "report_sim_scenario_reale_2026.md")
PLOT_PATH = os.path.join(OUT_DIR, "sim_scenario_reale_2026.png")

# ==============================================================================
# 4 GIORNI SCENARIO REALE 2026 (Coprono tutti i regimi operativi di Vada)
# ==============================================================================
SCENARIO_DAYS = [
    ("2026-05-08", "08/05/2026 — Regime A: Inversione Repentina da Grecale (SFONDA 20kn, Deragliamento AROME)"),
    ("2026-06-22", "22/06/2026 — Regime B-Crescendo: Maestrale Esplosivo (30kn raffica, AROME fermo a 14kn)"),
    ("2026-05-07", "07/05/2026 — Regime B-Crescendo: Termica Debole (NO >=16kn 1h, max 15.5kn raffica)"),
    ("2026-04-22", "22/04/2026 — Regime A: Grecale Forte che NON SFONDA (0 kn Maestrale, viaggio evitato)"),
]

CHECKPOINTS_HM = [
    (8, 30), (9, 30), (10, 30), (11, 0), (11, 30), (12, 0),
    (12, 30), (13, 0), (13, 30), (14, 0), (15, 0), (16, 0), (17, 0)
]

lines = []
def log(msg=""):
    print(msg, flush=True)
    lines.append(str(msg))

log("# Simulazione Scenario Reale 2026 (Causal Replay Passo 15 min, Ora Solare `Etc/GMT-1`)")
log("- **Principio anti-leakage:** a ogni orario `t0` il sistema legge **esclusivamente** le osservazioni reali di Vada fino a `t0` (passo 15 min) + le previsioni NWP del giorno (`AROME 2.5km` + `ICON-2I` + `16 punti Motore 3D`).")
log("- **Moduli attivi in parallelo:**")
log("  1. **Motore del Maestrale v1:** classifica il regime live (`A: Grecale AM`, `B-Crescendo`, `B: Standard`), stima `P(Sfonda)`, `P(Raffica >=16kn per 1h)` e `Ora Inizio`.")
log("  2. **Correttore AI (`MM_HGBR`) + Nowcaster Stage 2 v2 (`+1h`, `+2h`):** previsione quantitativa in nodi.")
log("  3. **Detector Deragliamento v3.5 (`CUSUM` online):** controlla se AROME o ICON stanno deragliando in tempo reale.")
log("")

# 1. Load Vada 15m
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.dropna(subset=["dt"]).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
lamma["ws_kn"] = pd.to_numeric(lamma["Velocità_del_Vento_Media_[m/s]"], errors="coerce") * 1.94384
lamma["gust_kn"] = pd.to_numeric(lamma["Velocità_del_Vento_Massima_[m/s]"], errors="coerce") * 1.94384
lamma["wd_deg"] = pd.to_numeric(lamma["Direzione_Prevalente_del_Vento_[deg]"], errors="coerce")
lamma["wd_deg"] = np.where((lamma["wd_deg"] <= 0) | (lamma["wd_deg"] > 360), np.nan, lamma["wd_deg"])
lamma["rh_pct"] = pd.to_numeric(lamma["Umidità_relativa_media_[%]"], errors="coerce")
lamma["press_hpa"] = pd.to_numeric(lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"], errors="coerce")
lamma["rad_wm2"] = pd.to_numeric(lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"], errors="coerce") / 900.0
rad_l = np.deg2rad(lamma["wd_deg"])
lamma["u_obs"] = -lamma["ws_kn"] * np.sin(rad_l)
lamma["v_obs"] = -lamma["ws_kn"] * np.cos(rad_l)
lamma["date"] = lamma["dt"].dt.strftime("%Y-%m-%d")
lamma["hour_float"] = lamma["dt"].dt.hour + lamma["dt"].dt.minute / 60.0

# 2. Load Concentric + ERA5 corners for 2026
block_files = sorted(glob.glob(os.path.join(GH_DIR, "vada_om_2026_*", "om_concentric_*.parquet")))
df_conc = pd.concat([pd.read_parquet(f) for f in block_files], ignore_index=True)
df_conc["dt"] = pd.to_datetime(df_conc["time_solare"])
df_conc = df_conc.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
om_c = pd.read_parquet(os.path.join(GH_DIR, "vada_om_ERA5_CORNERS", "om_era5_corners_comparison_2024_2026.parquet"))
om_c["dt"] = pd.to_datetime(om_c["time_solare"])
om_c = om_c.drop_duplicates("dt")
conc26 = pd.merge(df_conc, om_c.drop(columns=["time_solare"], errors="ignore"), on="dt", how="inner")
conc26["date"] = conc26["dt"].dt.strftime("%Y-%m-%d")
conc26["hour"] = conc26["dt"].dt.hour

# 3. Load NWP standard + Correttore MM_HGBR + Nowcaster v2 + Detector v3.5
nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp[nwp["dt"].dt.year == 2026].drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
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

corr_art = joblib.load(os.path.join(BASE_DIR, "src", "corrector_mm_hgbr_artifacts.joblib"))
X_c = nwp[corr_art["features"]].values
nwp["mm_q50"] = np.clip(corr_art["q_models"][0.50].predict(X_c), 0.0, None)
nwp["mm_q75"] = np.clip(corr_art["q_models"][0.75].predict(X_c), 0.0, None)
d_mean = nwp.groupby("date")["mm_q50"].transform("mean").values
d_max = nwp.groupby("date")["mm_q50"].transform("max").values
w_pk = np.clip((nwp["mm_q50"].values - d_mean) / np.maximum(d_max - d_mean, 1.0), 0.0, 1.0)
alpha = float(corr_art.get("peak_blend_weight", 0.65))
nwp["ws_corr"] = np.clip((1.0 - alpha * w_pk) * nwp["mm_q50"].values + (alpha * w_pk) * nwp["mm_q75"].values, 0.0, None)

# Interp NWP to 15min
nwp15 = nwp.set_index("dt")[
    ["ws_AR25", "ws_ICON", "u_AR25", "v_AR25", "u_ICON", "v_ICON", "gust_AR25", "gust_ICON", "T_AR25", "P_AR25", "P_ICON", "rad_AR25", "rad_ICON", "cld_AR25", "cld_ICON", "ws_corr"]
].resample("15min").interpolate("time", limit=4).reset_index()

df15 = pd.merge(lamma, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df15["date"] = df15["dt"].dt.strftime("%Y-%m-%d")
df15["hour"] = df15["dt"].dt.hour
df15["hour_float"] = df15["dt"].dt.hour + df15["dt"].dt.minute / 60.0
doy = df15["dt"].dt.day_of_year
df15["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
df15["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

# Causal Nowcaster features (Solo Vada live, Sesto=NaN graceful fallback)
df15["ws_obs"] = df15["ws_kn"]
df15["RH_obs"] = df15["rh_pct"]
df15["P_obs"] = df15["press_hpa"]
df15["rad_obs"] = df15["rad_wm2"]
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
for col_s in now_art["sesto_t0_features"]:
    df15[col_s] = np.nan

for h_min in [60, 120]:
    steps = h_min // 15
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
    df15[f"now_{h_min}"] = pred
    df15[f"obs_fut_{h_min}"] = df15["ws_obs"].shift(-steps)

# Load Detector v3.5 online CUSUM per AR25
from src.detector_v35_live import evaluate_live_v35
det_art = joblib.load(os.path.join(BASE_DIR, "src", "detector_v35_artifacts.joblib"))
eng_art = load_maestrale_engine_artifacts()

def deg_to_card(deg):
    if pd.isna(deg):
        return "N/D"
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((float(deg) + 11.25) // 22.5) % 16]

# ==============================================================================
# ESECUZIONE SIMULAZIONE CAUSALE SUI 4 SCENARI + PLOTTING
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True)

for ax, (d_str, title) in zip(axes.flat, SCENARIO_DAYS):
    g15 = df15[(df15["date"] == d_str) & (df15["hour_float"].between(8.0, 20.0))].copy().reset_index(drop=True)
    g_conc_day = conc26[conc26["date"] == d_str].copy().reset_index(drop=True)

    # Calcoliamo Detector v3.5 causale passo 15m su AROME e ICON
    det_df = pd.DataFrame()
    try:
        nwp_d = nwp[nwp["date"] == d_str].copy()
        nwp_d["time_dt"] = nwp_d["dt"]
        obs_d = lamma[lamma["date"] == d_str].copy()
        obs_d["time_solare_dt"] = obs_d["dt"]
        _, det_df = evaluate_live_v35(obs_d, nwp_d, det_art)
    except Exception:
        det_df = pd.DataFrame()

    log(f"## {title}")
    rows = []
    eng_at_1130 = None
    for hh, mm in CHECKPOINTS_HM:
        hr_f = hh + mm / 60.0
        sub_now = g15[g15["hour_float"] <= hr_f]
        if sub_now.empty:
            continue
        cur = sub_now.iloc[-1]

        # Osservazioni mattutine disponibili FINO A t0 (massimo fino alle 11:45 per la classificazione AM)
        obs_am_until_t0 = g15[(g15["hour_float"] >= 8.0) & (g15["hour_float"] <= min(hr_f, 11.75))].copy()
        eng_out = run_maestrale_engine_inference(
            g_conc_day,
            df_obs_am=obs_am_until_t0 if len(obs_am_until_t0) >= 4 else None,
            artifacts=eng_art
        )
        if hh == 11 and mm == 30:
            eng_at_1130 = eng_out

        # Stato Detector AR25 a t0
        det_lbl = "-"
        if not det_df.empty and "cusum_AR25" in det_df.columns:
            ds_t = det_df[det_df["dt"] <= cur["dt"]]
            if not ds_t.empty:
                c_val = float(ds_t["cusum_AR25"].iloc[-1])
                det_lbl = f"ALLARME ({c_val:.2f})" if c_val >= 1.50 else (f"ATTENZ ({c_val:.2f})" if c_val >= 0.75 else f"OK ({c_val:.2f})")

        rows.append({
            "Ora_t0": f"{hh:02d}:{mm:02d}",
            "Obs_Vada": f"{cur['ws_kn']:4.1f}/{cur['gust_kn']:4.1f}kn {deg_to_card(cur['wd_deg']):3s}",
            "AR25_t0": f"{cur['ws_AR25']:4.1f}kn",
            "Regime_Live": eng_out["regime"].split("—")[0].strip()[:15],
            "Verdetto_Motore": f"{eng_out['semaforo']} ({int(eng_out['prob_gust16_1h']*100)}%)" + (f" Sf:{int(eng_out['prob_sfondamento']*100)}%" if eng_out["prob_sfondamento"] is not None else ""),
            "Ora_Est": eng_out["ora_inizio_stimata"],
            "Det_AR25": det_lbl,
            "Now+1h->Obs": f"{cur['now_60']:4.1f} -> {cur['obs_fut_60']:4.1f}kn",
            "Now+2h->Obs": f"{cur['now_120']:4.1f} -> {cur['obs_fut_120']:4.1f}kn",
        })

    log("```text")
    log(pd.DataFrame(rows).to_string(index=False))
    log("```")
    if eng_at_1130:
        d3 = eng_at_1130["diagnostics"]
        log(f"- **Diagnostica 3D alle 11:30:** `Cross30_925 = {d3['cross30_925_pm']:+.1f} kn` | `Lapse 925-850 = {d3['lapse_925_850_pm']:.2f} °C` | `ΔP_R4 (20km) = {d3['dP_R4_NNW_SSE_pm']:+.2f} hPa` | `WS100_5km_NW = {d3['ws100_R2_NW_max']:.1f} kn`")
    log("")

    # Plot sul pannello
    # Evidenzia zona ALLARME Detector v3.5 (AROME deragliato)
    if not det_df.empty and "cusum_AR25" in det_df.columns:
        al_mask = det_df["cusum_AR25"] >= 1.50
        if al_mask.any():
            hr_det = det_df["dt"].dt.hour + det_df["dt"].dt.minute / 60.0
            ax.fill_between(hr_det, 0, 34, where=al_mask, color="#ffcccc", alpha=0.35, label="Detector v3.5: ALLARME AR25")

    ax.plot(g15["hour_float"], g15["ws_kn"], color="black", lw=2.3, label="Vada Reale Medio (15m)")
    ax.plot(g15["hour_float"], g15["gust_kn"], color="#d62728", lw=1.3, ls=":", label="Vada Reale Raffica (15m)")
    ax.plot(g15["hour_float"], g15["ws_AR25"], color="#1f77b4", lw=1.5, ls="--", label="AROME 2.5km (10m)")
    ax.plot(g15["hour_float"], g15["ws_corr"], color="#2ca02c", lw=1.6, alpha=0.8, label="Correttore Statico (MM_HGBR)")
    # Nowcaster +1h allineato all'orario target (t0 + 1h)
    ax.plot(g15["hour_float"] + 1.0, g15["now_60"], color="#ff7f0e", lw=2.0, alpha=0.9, label="Nowcaster Live (+1h)")
    ax.axhline(16.0, color="#d62728", lw=0.8, ls="-.", alpha=0.5)

    # Freccine di direzione del vento ogni ora (08:00..19:00) in una fascia pulita in alto
    # Fascia y=30.5: Vada Reale (nero) | Fascia y=27.8: AROME (blu)
    hr_pts = g15[g15["dt"].dt.minute == 0].copy()
    if not hr_pts.empty:
        # Vettori unitari di flusso (direzione VERSO cui soffia il vento: u = -sin(wd), v = -cos(wd))
        wd_obs_rad = np.deg2rad(hr_pts["wd_deg"].values)
        u_o = -np.sin(wd_obs_rad)
        v_o = -np.cos(wd_obs_rad)
        ax.quiver(
            hr_pts["hour_float"].values, np.full(len(hr_pts), 30.8),
            u_o, v_o, color="black", scale=26, width=0.0045, headwidth=3.8, headlength=4.5, pivot="middle", zorder=6
        )
        # Direzione AROME da u_AR25, v_AR25
        ws_ar_h = np.hypot(hr_pts["u_AR25"].values, hr_pts["v_AR25"].values)
        u_a = np.where(ws_ar_h > 0.1, hr_pts["u_AR25"].values / ws_ar_h, np.nan)
        v_a = np.where(ws_ar_h > 0.1, hr_pts["v_AR25"].values / ws_ar_h, np.nan)
        ax.quiver(
            hr_pts["hour_float"].values, np.full(len(hr_pts), 28.2),
            u_a, v_a, color="#1f77b4", scale=26, width=0.0040, headwidth=3.5, headlength=4.2, pivot="middle", zorder=6
        )
        ax.text(8.08, 30.8, "Dir Reale:", fontsize=7.5, fontweight="bold", color="black", va="center", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8))
        ax.text(8.08, 28.2, "Dir AROME:", fontsize=7.5, fontweight="bold", color="#1f77b4", va="center", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8))

    if eng_at_1130:
        box_txt = (
            f"MOTORE 3D (ore 11:30): {eng_at_1130['semaforo']} — {eng_at_1130['verdict']}\n"
            f"{eng_at_1130['regime']} | P(>=16kn 1h): {int(eng_at_1130['prob_gust16_1h']*100)}% | Ora Est: {eng_at_1130['ora_inizio_stimata']}"
        )
        b_col = "#d4edda" if eng_at_1130["semaforo"] == "VERDE" else ("#fff3cd" if eng_at_1130["semaforo"] == "GIALLO" else "#f8d7da")
        ax.text(0.02, 0.03, box_txt, transform=ax.transAxes, va="bottom", ha="left", fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.35", facecolor=b_col, edgecolor="gray", alpha=0.92), zorder=7)

    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylabel("Vento (kn)")
    ax.set_xlabel("Ora Solare (Etc/GMT-1)")
    ax.set_ylim(0, 33.5)
    ax.set_xlim(8, 20)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.2, loc="center left", bbox_to_anchor=(0.01, 0.62), framealpha=0.88)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
plt.close()

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(lines) + "\n")

print(f"[OK] Report simulazione salvato in: {REPORT_PATH}", flush=True)
print(f"[OK] Grafico simulazione salvato in: {PLOT_PATH}", flush=True)

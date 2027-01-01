"""
Configurazione Esplicita T05 — Specialista R3 (Libeccio / Ponente, W-SW)
=========================================================================
Tutte le assunzioni fisiche, feature, orizzonti, pesi di training, iperparametri
e soglie sono dichiarati esplicitamente qui (GEMINI.md Regola 4: Divieto di
Decisioni Silenziose).

Vincoli operativi:
- Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`, UTC+1 fisso, mai UTC/CEST).
- Addestramento e calibrazione: rigorosamente solo sul `2025` (CV cronologica a 6 blocchi
  bimestrali OOF, zero leakage sul `2026` blind).
- Isolamento produzione: nessuna modifica a `src/` né a `cloud_run_v61/`.
- Parita live Cloud Run (`1Gi` RAM, zero nuove dipendenze, 0 nuovi Cloud Scheduler):
  - Griglia sinottica 12pt NW-Med (`icon_eu` Open-Meteo, condivisa con Layer 0 T03)
  - NWP alta risoluzione su Vada (`meteofrance_arome_france`, `italia_meteo_arpae_icon_2i`,
    gia scaricati da `cloud_run_v61/stations_live.py`, con fallback pulito a `icon_eu`)
  - Sentinelle osservative causali 15m/1h (`Vada LaMMA 3950`, `CFR Gorgona TOS11000107`,
    `CFR Cecina TOS11000002`, condivise con `research/synoptic_brain/sentinel_loader.py`).
  - Nota esplicita su Capraia: Capraia NON e presente negli archivi storici CFR 2025-2026
    su Drive ne tra le 6 stazioni CFR unificate di produzione (`docs/TASKS.md` §4.4); il
    corridoio marino W-SW e coperto da CFR Gorgona (osservato 15m) + nodi NWP marini
    `CORSICA_N` (Cap Corse), `GORGONA`, `ELBA_S` e `SARDEGNA_N`.
"""
from __future__ import annotations

import os
import sys

# Re-use synoptic_brain config
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYNOPTIC_BRAIN_DIR = os.path.join(BASE_DIR, "research", "synoptic_brain")
if SYNOPTIC_BRAIN_DIR not in sys.path:
    sys.path.insert(0, SYNOPTIC_BRAIN_DIR)

import config as t02_cfg
import router_config as t03_cfg

# ---------------------------------------------------------------------------
# 1. Percorsi Artefatti T05
# ---------------------------------------------------------------------------
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(MODULE_DIR, "output")
ARTIFACT_PATH = os.path.join(OUT_DIR, "specialist_r3_libeccio_v1.joblib")
SUMMARY_JSON_PATH = os.path.join(OUT_DIR, "t05_validation_summary.json")
SAMPLE_API_JSON_PATH = os.path.join(OUT_DIR, "t05_api_schema_example.json")
DIAGNOSTIC_PNG_PATH = os.path.join(OUT_DIR, "t05_r3_validation_2026.png")

DATA_LAKE_DIR = t02_cfg.DATA_LAKE_DIR
LIVE_DATA_DIR = t02_cfg.LIVE_DATA_DIR
TZ_SOLARE_STR = t02_cfg.TZ_SOLARE_STR  # "Etc/GMT-1"

# ---------------------------------------------------------------------------
# 2. Orizzonti & Checkpoint Operativi (allineati a Cloud Run & Layer 0 T03)
# ---------------------------------------------------------------------------
# Curva strategica oraria: 08:00..20:00 solare (13 nodi, identica a Unified v6.1)
STRATEGIC_HOURS = list(range(8, 21))
# Finestra operativa diurna per training: 06:00..20:00 solare
TRAIN_DAYTIME_HOURS = list(range(6, 21))

# 4 checkpoint operativi coerenti con T03 & Cloud Run Scheduler
CHECKPOINTS = t03_cfg.CHECKPOINTS
CHECKPOINT_ORDER = t03_cfg.CHECKPOINT_ORDER  # ["T_2200", "T_0700", "T_0830", "T_1100"]

# Orizzonti Nowcaster causale (griglia 15m compatibile Unified v6.1 Stage 3 + ore esatte +1h/+2h/+3h)
NOWCAST_HORIZONS_MIN = [15, 30, 60, 90, 120, 180, 240]
NOWCAST_PRIMARY_HOURS_MIN = [60, 120, 180]  # +1h, +2h, +3h per confronto diretto baseline
Q_MINS_DAY = list(range(6 * 60, 20 * 60 + 1, 15))  # 57 slot 15m (06:00..20:00 solare)

# Validazione cronologica interna strettamente sul 2025 (6 fold bimestrali, zero 2026)
OOF_CV_2025_FOLDS = t03_cfg.OOF_CV_2025_FOLDS

# ---------------------------------------------------------------------------
# 3. Definizione Dominio Fisico R3 (Libeccio / Ponente) & Transizioni
# ---------------------------------------------------------------------------
# Settore direzionale canonico R3 da T02: [205°, 275°)
R3_WD_MIN = t02_cfg.TAXONOMY_THRESHOLDS["r3_wd_min"]  # 205.0
R3_WD_MAX = t02_cfg.TAXONOMY_THRESHOLDS["r3_wd_max"]  # 275.0

# Settore allargato W-SW per pesatura morbida del training pool 2025 (include bordi transizione R3->R1 e R4->R3)
R3_WIDE_WD_MIN = 195.0
R3_WIDE_WD_MAX = 290.0

# Pesi campione sul 2025 (selezionati su 2025 OOF CV):
# Mantiene ampia copertura stagionale/diurna (evita overfitting sui soli 478 campioni stretti)
# focalizzando il gradiente sul regime R3 e sulle transizioni W-SW.
SAMPLE_WEIGHTS_2025 = {
    "r3_core": 4.0,          # regime_3h == R3 oppure regime_1h_smooth == R3
    "wsw_transition": 1.5,   # settore W-SW allargato [195, 290] o transizione R3->R1 / R2->R3
    "background": 0.35,      # altri regimi diurni (regolarizzazione fisica e continuità)
}

# ---------------------------------------------------------------------------
# 4. Feature Fisiche Chiave per Specialista R3
# ---------------------------------------------------------------------------
# Gruppo A: Feature puramente NWP + stagionalita (note gia a T_2200 D-1, 0 osservazioni)
STRATEGIC_NWP_FEATURES = [
    # Stagionalita fisica & ciclo diurno (Etc/GMT-1)
    "hour", "sin_hour", "cos_hour", "sin_doy", "cos_doy",
    "dT_land_sea", "day_max_dT_ls", "cloud_vada_pct", "csi_nwp",
    # Gradienti barici sinottici NW-Med & tendenze causali
    "mslp_vada", "mslp_min_grid", "mslp_grad_mag",
    "dP_NS_syn", "dP_NS_lig", "dP_EW_syn", "dP_padana_tir", "dP_nw_se",
    "dP_cors_gen", "dP_sard_gen",
    "dp3h_vada_nwp", "dp6h_vada_nwp", "dp3h_genova", "dp3h_nizza",
    # Alta risoluzione locale Vada: AROME 2.5 (gia live su Cloud Run)
    "ar25_ws", "ar25_wg", "ar25_u", "ar25_v", "ar25_ux", "ar25_uy",
    "ar25_sw235", "ar25_w260", "ar25_nw305", "ar25_gsp", "ar25_gratio",
    "ar25_dws_m1", "ar25_dws_p1", "day_max_ar25_ws",
    # Alta risoluzione locale Vada: ICON-2I (gia live su Cloud Run)
    "icon2i_ws", "icon2i_wg", "icon2i_u", "icon2i_v", "icon2i_ux", "icon2i_uy",
    "icon2i_sw235", "icon2i_w260", "icon2i_nw305", "icon2i_gsp",
    # ICON-EU locale Vada + nodi marini sopravvento W-SW (Gorgona, Corsica N, Elba S)
    "ws10_vada_nwp", "wg10_vada_nwp", "iconeu_u", "iconeu_v", "iconeu_ux", "iconeu_uy",
    "iconeu_sw235", "iconeu_w260", "iconeu_gsp",
    "ws10_kn_GORGONA", "wg10_kn_GORGONA", "gorg_ux", "gorg_uy", "gorg_sw235", "gorg_w260", "gorg_gsp",
    "ws10_kn_CORSICA_N", "wg10_kn_CORSICA_N", "cors_ux", "cors_uy", "cors_sw235", "cors_w260",
    "ws10_kn_ELBA_S", "elba_sw235",
    # Quota 925/850 hPa, stabilita verticale e shear (trasferimento momento nel Libeccio)
    "ws925_vada", "u925_vada", "v925_vada", "sw925_vada", "nw925_vada",
    "ws925_kn_GORGONA", "ws925_kn_CORSICA_N",
    "ws850_vada", "u850_vada", "v850_vada", "sw850_vada", "nw850_vada",
    "lapse_925_850", "t850_anom", "dT850_6h", "z500_anom", "z500_trough",
    "shear_925_10", "shear_850_925",
    # Fetch marino, persistenza mare formato & indicatori transizioni R3->R1 e R2->R3
    "fetch_gorg_vada_diff", "fetch_cors_vada_diff",
    "sw_persist_3h", "sw_persist_6h",
    "veering_nwp_2h", "post_frontal_precip_6h",
    "precip_vada_3h_roll", "cape_nwmed_max",
    # Consenso multimodel & incertezza NWP
    "nwp_ws_mean", "nwp_ws_max", "nwp_ws_spread",
    "nwp_wg_mean", "nwp_gsp_mean", "nwp_u_mean", "nwp_v_mean", "nwp_ux_mean", "nwp_uy_mean",
]

# Gruppo B: Feature osservative strettamente causali (<= obs_cutoff_h; tutte NaN a T_2200)
STRATEGIC_CAUSAL_OBS_FEATURES = [
    "obs_lead_hours",
    "obs_vada_ws_1h", "obs_vada_wg_1h", "obs_vada_gsp_1h",
    "obs_vada_u_1h", "obs_vada_v_1h", "obs_vada_sw_1h", "obs_vada_nw_1h",
    "obs_vada_dp3h", "obs_vada_csi_1h",
    # Innovazioni causali Obs - NWP al cut-off (bias locale in tempo reale!)
    "innov_ws_vada_cut", "innov_wg_vada_cut", "innov_u_vada_cut", "innov_v_vada_cut",
    # Sentinella marina sopravvento CFR Gorgona (TOS11000107, 45 km WNW)
    "obs_gorg_ws_1h", "obs_gorg_sw_1h", "obs_gorg_nw_1h", "obs_gorg_wshift_3h",
    "innov_ws_gorg_cut",
    # Sentinella costa CFR Cecina (TOS11000002) + gradiente termico reale
    "obs_cec_ws_1h", "obs_dT_cec_gorg_1h",
]

# Gruppo C: Feature Nowcaster causale 15-minuti (+15m .. +240m)
NOWCAST_FEATURES = [
    # Stato osservato istantaneo & trailing Vada (<= t0)
    "obs_ws_t0", "obs_ws_30m", "obs_ws_1h", "obs_ws_3h",
    "obs_wg_t0", "obs_wg_1h", "obs_gsp_t0", "obs_gsp_1h",
    "obs_u_t0", "obs_v_t0", "obs_ux_t0", "obs_uy_t0",
    "obs_sw_t0", "obs_w_t0", "obs_nw_t0",
    # Tendenze brevi causali Vada (15m, 30m, 1h, 2h, 3h)
    "dws_15m", "dws_30m", "dws_1h", "dws_2h", "dws_3h",
    "dsw_1h", "dnw_1h", "obs_p_t0", "obs_dp1h", "obs_dp3h", "obs_rh_t0", "obs_csi_t0",
    # Sentinella sopravvento CFR Gorgona 15m (<= t0) + gradiente Gorgona-Vada
    "gorg_ws_t0", "gorg_ws_1h", "gorg_dws_1h", "gorg_sw_t0", "gorg_w_t0", "gorg_nw_t0",
    "gorg_ux_t0", "gorg_uy_t0", "gorg_minus_vada_ws", "gorg_ratio_vada_ws",
    # Sentinella CFR Cecina 15m (<= t0)
    "cec_ws_t0", "cec_sw_t0", "obs_dT_cec_gorg_t0",
    # Ancoraggio curva strategica R3 (t0 e t_fut = t0 + h) & innovazione corrente
    "r3_strat_ws_t0", "r3_strat_ws_fut", "r3_strat_dws",
    "r3_strat_wg_t0", "r3_strat_wg_fut", "r3_strat_dwg",
    "r3_strat_ux_t0", "r3_strat_uy_t0", "r3_strat_ux_fut", "r3_strat_uy_fut",
    "innov_strat_ws_t0", "innov_strat_ws_1h", "innov_strat_wg_t0",
    # NWP alta risoluzione & sinottica al tempo futuro t_fut
    "ar25_ws_t0", "ar25_ws_fut", "ar25_dws_fut", "ar25_wg_fut", "ar25_ux_fut", "ar25_uy_fut",
    "icon2i_ws_fut", "icon2i_wg_fut", "icon2i_ux_fut", "icon2i_uy_fut",
    "iconeu_ws_fut", "gorg_nwp_ws_fut", "cors_nwp_ws_fut",
    "ws925_fut", "sw925_fut", "nw925_fut", "ws850_fut",
    "dP_NS_fut", "dP_EW_fut", "dT_land_sea_fut", "lapse_925_850_fut",
    "post_frontal_precip_fut", "veering_nwp_fut",
    # Geometria temporale
    "hr0", "hrf", "sin_doy", "cos_doy",
]

# ---------------------------------------------------------------------------
# 5. Iperparametri & Calibrazione Split-Conformal (ottimizzati su 2025 OOF)
# ---------------------------------------------------------------------------
HGBR_L1_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 180,
    "max_depth": 4,
    "learning_rate": 0.045,
    "min_samples_leaf": 25,
    "l2_regularization": 5.0,
    "max_bins": 128,
    "random_state": 42,
}

HGBR_L2_PARAMS = {
    "loss": "squared_error",
    "max_iter": 170,
    "max_depth": 4,
    "learning_rate": 0.045,
    "min_samples_leaf": 25,
    "l2_regularization": 6.0,
    "max_bins": 128,
    "random_state": 101,
}

RIDGE_ALPHA = 120.0

# Pesi blend ensemble residuo (HGBR L1 + HGBR L2 + Ridge), rifiniti su 2025 OOF
STRATEGIC_WS_BLEND = (0.45, 0.30, 0.25)
STRATEGIC_DIR_BLEND = (0.65, 0.35)      # HGBR L2 + Ridge su (ux, uy)
STRATEGIC_GUST_BLEND = (0.65, 0.35)     # HGBR L1 + Ridge su gust_spread >= 0

NOWCAST_HGBR_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 150,
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_samples_leaf": 35,
    "l2_regularization": 6.0,
    "max_bins": 128,
    "random_state": 42,
}

# Bande Split-Conformal eteroschedastiche:
# sigma_hat(ws_hat) = sigma_floor + sigma_slope * ws_hat (fit su residui OOF 2025 R3)
CONFORMAL_LEVELS = (0.50, 0.80)
CONFORMAL_SIGMA_FLOOR = 0.8  # nodi minimo per evitare bande collassate a vento basso

# Benchmark di riferimento (re-export da T02/GEMINI.md)
SAMPLE_DAYS_8 = t02_cfg.SAMPLE_DAYS_8
JUNE_2026_MAESTRALE_16 = t02_cfg.JUNE_2026_MAESTRALE_16
EXTRA_DIAGNOSTIC_DAYS = t02_cfg.EXTRA_DIAGNOSTIC_DAYS

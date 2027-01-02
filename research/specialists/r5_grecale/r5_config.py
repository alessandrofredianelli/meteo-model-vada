"""
Configurazione Esplicita T07 — Specialista R5 (Grecale / Tramontana Sinottica, N-NE-E)
======================================================================================
Tutte le assunzioni fisiche, i sentinelle causali, i sotto-domini di validazione, gli
iperparametri dei regressori e le formule conformal sono esplicitati qui in conformita
alla Regola 4 di GEMINI.md (Divieto di Decisioni Silenziose).

Vincoli operativi:
  - Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`, mai UTC ne CEST).
  - Isolamento produzione: nessuna modifica a `src/` o `cloud_run_v61/`.
  - Dipendenze: solo `scikit-learn`, `numpy`, `pandas`, `scipy`, `joblib` (budget Cloud Run 1Gi).
  - Integrazione Layer 0: agganciabile al peso `specialist_R5` emesso da
    `research/synoptic_brain/routing_rules.py`. Nei giorni primaverili-estivi di biforcazione
    (`route_unified_v61 == True`), `routing_rules.py` assegna `w_unified_v61 = 1.0` e
    `w_specialist_R5 = 0.0`, preservando al 100% zero regressione su R1 e biforcazioni.
"""
from __future__ import annotations

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA_LAKE_DIR = os.path.join(BASE_DIR, "data_lake")
LIVE_DATA_DIR = os.path.join(BASE_DIR, "data", "live")
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(MODULE_DIR, "output")

SYNOPTIC_BRAIN_DIR = os.path.join(BASE_DIR, "research", "synoptic_brain")
if SYNOPTIC_BRAIN_DIR not in sys.path:
    sys.path.insert(0, SYNOPTIC_BRAIN_DIR)

ARTIFACT_PATH = os.path.join(OUT_DIR, "specialist_r5_grecale_v1.joblib")
SUMMARY_JSON_PATH = os.path.join(OUT_DIR, "t07_validation_summary.json")
SCHEMA_JSON_PATH = os.path.join(OUT_DIR, "t07_api_schema_example.json")
DIAGNOSTIC_PNG_PATH = os.path.join(OUT_DIR, "t07_r5_validation_2026.png")

TZ_SOLARE_STR = "Etc/GMT-1"
MS_TO_KN = 1.9438444924406
KMH_TO_KN = 1.0 / 1.852

# ---------------------------------------------------------------------------
# 1. Definizione Fisica del Dominio R5 (Grecale / Tramontana, N-NE-E)
# ---------------------------------------------------------------------------
# Coerente al 100% con la tassonomia T02 (`research/synoptic_brain/config.py`):
#   R5 = settore direzionale (345 deg, 360 deg] U [0 deg, 115 deg), non R2, non R6.
R5_WD_MIN_WRAP = 345.0
R5_WD_MAX = 115.0

# Sotto-strati espliciti per la validazione blind 2026:
#   - R5_synoptic_aut_inv: Autunno-Inverno (SON + DJF, mesi 9..2) — core operativo sinottico
#   - R5_non_thermal: giorni fuori dal gate termico v6.1 (`is_thermal_day == False`, Nov-Mar)
#   - R5_router_active: finestre/ore in cui il router T03 attiva `w_specialist_R5 > 0`
#   - R5_strong_apennine: Grecale/Tramontana forte di caduta appenninica
#                         (ws_obs >= 12 kn OPPURE wg_obs >= 20 kn OPPURE dP_padana_tir >= 2.5 hPa)
#   - R5_prim_est: Primavera-Estate (MAM + JJA, mesi 3..8) — diagnostico confronto con v6.1
AUTUMN_WINTER_MONTHS = (9, 10, 11, 12, 1, 2)
SPRING_SUMMER_MONTHS = (3, 4, 5, 6, 7, 8)
NON_THERMAL_MONTHS = (11, 12, 1, 2, 3)

STRONG_R5_THRESHOLDS = {
    "ws_obs_kn": 12.0,
    "wg_obs_kn": 20.0,
    "dp_padana_tir_hpa": 2.5,
}

# Checkpoint causali allineati a T03 e Cloud Scheduler Cloud Run (`Etc/GMT-1`)
CHECKPOINTS = {
    "T_2200": {"label": "22:00 D-1 (Solo Sinottica + NWP)", "obs_cutoff_h": None, "uses_obs": False},
    "T_0700": {"label": "07:00 (Sinottica + Obs <= 07:00)", "obs_cutoff_h": 7.0,  "uses_obs": True},
    "T_0830": {"label": "08:30 (Sinottica + Obs <= 08:30)", "obs_cutoff_h": 8.5,  "uses_obs": True},
    "T_1100": {"label": "11:00 (Sinottica + Obs <= 11:00)", "obs_cutoff_h": 11.0, "uses_obs": True},
}
CHECKPOINT_ORDER = ["T_2200", "T_0700", "T_0830", "T_1100"]
DAYTIME_HOURS = list(range(6, 21))  # 06:00 .. 20:00 solare

# ---------------------------------------------------------------------------
# 2. Audit Esplicito Sentinelle Interne / Costiere (Regola 4 GEMINI.md)
# ---------------------------------------------------------------------------
# Sentinelle osservate con serie storica 2025-2026 completa su Drive/data_lake:
#   - Vada LaMMA 3950 (`data_lake/VADA_(LAMMA).csv` + `data/live/vada_lamma_15m.csv`)
#   - CFR Quercianella `TOS11000513` (244 m s.l.m., Colline Livornesi ~15 km N di Vada):
#       sentinella collinare sopravvento/di caduta per Tramontana/Grecale + inversione verticale!
#   - CFR Cecina `TOS11000002` (pianura costiera SE + barometro)
#   - CFR Gorgona `TOS11000107` (45 km WNW mare aperto: accelerazione marittima NE + polo termico mare)
# Sentinelle opzionali live non presenti nell'archivio storico 2025-2026 su Drive:
#   - Volterra (`TOS03001665`), Montecatini V.C. (`TOS01002131`, solo 2024 + Dic 2026), Sesto (`2395`).
#   -> I loro proxy fisici continui 2025-2026 sono coperti da Quercianella (244m), Cecina,
#      e dai nodi NWP interni `INLAND_TOS` (Valdera) e `BOLOGNA` (versante padano Appennino).
INLAND_SENTINELS_AUDIT = {
    "vada_3950":        {"available_2025_2026": True,  "role": "Target costa Vada (ws, wg, gspread, wd, p, rh, rad)"},
    "quercianella_244m": {"code": "TOS11000513", "available_2025_2026": True,  "role": "Collina sopravvento N (244m), flusso di caduta + inversione dT"},
    "cecina_cfr":       {"code": "TOS11000002", "available_2025_2026": True,  "role": "Costa/entroterra SE (ws, ne, T, barometro)"},
    "gorgona_cfr":      {"code": "TOS11000107", "available_2025_2026": True,  "role": "Mare aperto 45km WNW (accelerazione NE + T mare)"},
    "volterra_cfr":     {"code": "TOS03001665", "available_2025_2026": False, "role": "Live Cloud Run disponibile; assente archivio storico 2025-2026"},
    "montecatini_cfr":  {"code": "TOS01002131", "available_2025_2026": False, "role": "Live Cloud Run disponibile; su Drive solo 2024 + live Dic 2026"},
    "sesto_2395":       {"code": "2395",        "available_2025_2026": False, "role": "LaMMA offline dal 31/12/2026; assente archivio 2025-2026 su Drive"},
}

# ---------------------------------------------------------------------------
# 3. Feature Fisiche Specifiche di R5 (Sinottiche + NWP Locale + Causali)
# ---------------------------------------------------------------------------
SYNOPTIC_R5_FEATURES = [
    # Ciclo stagionale e diurno
    "hour", "sin_doy", "cos_doy", "sin_hour", "cos_hour", "ghi_clearsky_wm2",
    # Gradiente barico trans-appenninico & sinottico (motore primario di caduta R5)
    "mslp_vada", "mslp_min_grid", "mslp_grad_mag",
    "dP_padana_tir", "dP_bologna_vada", "dP_milano_vada", "dP_bologna_elba",
    "dP_padana_roma", "dP_NS_syn", "dP_NS_lig", "dP_EW_syn", "dP_nw_se",
    "sqrt_dP_padana", "sqrt_dP_bologna",
    "dp3h_vada_nwp", "dp6h_vada_nwp", "ddP_padana_3h", "ddP_bologna_3h",
    "dp3h_genova", "dp3h_bologna",
    # Aria fredda 850 hPa, sbarramento padano & contrasto terra-mare (dT_land_sea < 0)
    "t2m_vada", "t2m_inland", "t2m_gorgona", "dT_land_sea", "dT_vada_sea",
    "dT2m_bologna_vada", "dT850_bologna_vada",
    "t925_vada", "t850_vada", "t850_anom", "dT850_6h", "t850_adv_w",
    "lapse_925_850", "lapse_sfc_925",
    "z500_vada", "z500_anom", "dz500_NS", "dz500_EW", "z500_trough",
    # Nuvolosita / Tramontana chiara vs scura
    "cloud_vada_pct", "csi_nwp", "precip_vada_1h", "precip_nwmed_3h_roll", "cape_vada",
    # Flusso 925/850 hPa e caduta appenninica (Vada + Bologna + Entroterra + Gorgona)
    "ws925_vada", "u925_vada", "v925_vada", "ne925_vada", "n925_vada", "e925_vada",
    "ws850_vada", "u850_vada", "v850_vada", "ne850_vada", "n850_vada", "e850_vada",
    "ws925_bologna", "ne925_bologna", "ws925_inland", "ne925_inland",
    "ws925_gorgona", "ws925_genova",
    "ws10_bologna_nwp", "ne10_bologna_nwp", "ws10_inland_nwp", "ne10_inland_nwp",
    "wg10_inland_nwp", "ws10_gorgona_nwp", "ne10_gorgona_nwp",
    # Turbolenza & shear verticale (motore della rafficosita / gust spread R5)
    "shear_925_10_vada", "shear_850_10_vada", "shear_ne_925_10_vada",
    "downslope_index_r5",
    # NWP locale su Vada: ICON-EU (100% 4 stagioni) + AROME 2.5 km + ICON-2I (NaN-safe)
    "ws10_vada_nwp", "u10_vada_nwp", "v10_vada_nwp", "ne10_vada_nwp", "n10_vada_nwp", "e10_vada_nwp",
    "wg10_vada_nwp", "gspread_iconeu_vada", "gratio_iconeu_vada",
    "ws_ar25", "u_ar25", "v_ar25", "ne_ar25", "n_ar25", "e_ar25",
    "wg_ar25", "gspread_ar25", "gratio_ar25",
    "ws_icon2i", "u_icon2i", "v_icon2i", "ne_icon2i", "wg_icon2i", "gspread_icon2i",
    # Consenso e spread multi-modello (100% NWP)
    "nwp_ws_mean", "nwp_ws_std", "nwp_wg_mean", "nwp_gspread_mean",
    "nwp_u_mean", "nwp_v_mean", "nwp_ne_mean",
    "nwp_ws_ar25_minus_eu", "nwp_ws_ic2i_minus_ar25",
    # Contesto intra-giornaliero NWP (noto gia' a T_2200)
    "nwp_ws_prev1h", "nwp_ws_next1h", "nwp_ws_d1h_fwd",
    "day_mean_dP_padana_tir", "day_max_dP_padana_tir",
    "day_max_dT_land_sea", "day_min_t850_anom", "day_max_ne925_vada",
    "is_thermal_day_num",
    # Probabilita prior sinottica R5 dal Layer 0 (0 obs, se disponibile)
    "prior_P_R5", "prior_P_R2", "prior_P_R6", "prior_P_R1",
]

CAUSAL_OBS_R5_FEATURES = [
    "obs_lead_hours",         # target_hour - obs_cutoff_h (>= 0 per forecast futuro)
    "obs_is_past_or_now",     # 1.0 se target_hour <= obs_cutoff_h
    # Vada LaMMA 3950 causali (<= cutoff)
    "obs_vada_ws_1h", "obs_vada_ws_3h", "obs_vada_ws_std_3h",
    "obs_vada_wg_1h", "obs_vada_gspread_1h", "obs_vada_gspread_3h", "obs_vada_gratio_1h",
    "obs_vada_u_1h", "obs_vada_v_1h", "obs_vada_ne_1h", "obs_vada_n_1h", "obs_vada_e_1h",
    "obs_vada_dws_1h", "obs_vada_dws_3h",
    "obs_vada_p_1h", "obs_vada_dp3h", "obs_vada_dp6h",
    "obs_vada_rh_1h", "obs_vada_csi_1h",
    # Innovazioni causali (Obs - NWP al tempo di cutoff: corregge bias di corsa/intensita)
    "innov_ws_vada", "innov_wg_vada", "innov_gspread_vada",
    "innov_u_vada", "innov_v_vada", "innov_p_vada",
    # Sentinella collinare sopravvento N: CFR Quercianella (TOS11000513, 244m)
    "obs_querc_ws_1h", "obs_querc_u_1h", "obs_querc_v_1h",
    "obs_querc_ne_1h", "obs_querc_n_1h", "obs_querc_t_1h",
    "obs_dT_querc_gorg_1h", "obs_dT_querc_cec_1h", "obs_ws_diff_querc_vada_1h",
    # Sentinella costa/entroterra SE: CFR Cecina (TOS11000002)
    "obs_cec_ws_1h", "obs_cec_ne_1h", "obs_cec_t_1h", "obs_dT_cec_gorg_1h",
    # Sentinella mare aperto WNW: CFR Gorgona (TOS11000107)
    "obs_gorg_ws_1h", "obs_gorg_u_1h", "obs_gorg_v_1h",
    "obs_gorg_ne_1h", "obs_gorg_t_1h", "obs_ws_diff_gorg_vada_1h",
]

# ---------------------------------------------------------------------------
# 4. Iperparametri Modelli, CV 2025 & Calibrazione Conformal
# ---------------------------------------------------------------------------
# CV cronologica rigorosa sul solo 2025 (6 blocchi bimestrali, identica a T03)
OOF_CV_2025_FOLDS = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
]

# Selezione campioni di training nel 2025:
# Addestriamo sul bacino allargato R5 + transizioni/bordi (R5 puro peso 1.0,
# ore R6/R1/R2/R4 con direzione nel settore N-NE-E o P_prior(R5) >= 0.15 peso ridotto 0.35)
# in modo da gestire senza bruschi salti le transizioni R6 <-> R5 e R5 <-> R2/R1.
TRAINING_SAMPLE_WEIGHTS = {
    "r5_core_synoptic_aut_inv": 1.35,  # enfasi esplicita sul core autunno-invernale/puro R5
    "r5_core_spring_summer":    1.00,
    "r5_boundary_support":      0.35,  # supporto regolare su bordi/calme NE (zero extrapolazione esplosiva)
}

# Regressori compatti HistGradientBoosting (scikit-learn, NaN-nativi, < 4 MB totali compressi)
HGBR_WS_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 240,
    "max_depth": 5,
    "learning_rate": 0.04,
    "min_samples_leaf": 24,
    "l2_regularization": 3.0,
    "max_bins": 128,
    "random_state": 42,
}

HGBR_UV_PARAMS = {
    "loss": "squared_error",
    "max_iter": 200,
    "max_depth": 5,
    "learning_rate": 0.045,
    "min_samples_leaf": 24,
    "l2_regularization": 3.5,
    "max_bins": 128,
    "random_state": 42,
}

HGBR_GSPREAD_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 200,
    "max_depth": 4,
    "learning_rate": 0.04,
    "min_samples_leaf": 28,
    "l2_regularization": 4.0,
    "max_bins": 128,
    "random_state": 42,
}

# Bande Split-Conformal (50% e 80%) calibrate su 2025 OOF con scala eteroscedastica
CONFORMAL_LEVELS = (0.50, 0.80)
CONFORMAL_SCALE_FLOOR = {
    "ws": 1.25,       # kn minimo per evitare collasso intervalli su venti deboli
    "wg": 2.00,       # kn minimo per raffiche
    "gspread": 0.80,  # kn minimo per gust spread
}

"""
Configurazione Esplicita T06 — Specialista R4 (Scirocco / Ostro, SE-S)
======================================================================
Tutte le assunzioni fisiche, i settori direzionali, le feature sinottiche meridionali,
i pesi di campionamento R4/transizioni, gli iperparametri dei modelli, la calibrazione
Split-Conformal e le regole di integrazione con Layer 0 (`T03`) sono dichiarati
esplicitamente in questo modulo (GEMINI.md Regola 4: Divieto di Decisioni Silenziose).

Vincoli operativi:
- Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`, UTC+1 fisso, mai UTC o CEST).
- Isolamento produzione: nessuna modifica a `src/` o `cloud_run_v61/`.
- Addestramento e calibrazione: strettamente su `2025` (CV cronologica bimestrale OOF),
  validazione 100% blind su `2026` (zero leakage).
- Dipendenze runtime: solo `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`
  (allineato al 100% con `cloud_run_v61/requirements.txt` e budget `1Gi` RAM).
"""
from __future__ import annotations

import os
import sys

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(MODULE_DIR)))
SYNOPTIC_BRAIN_DIR = os.path.join(BASE_DIR, "research", "synoptic_brain")
DATA_LAKE_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR = os.path.join(MODULE_DIR, "output")

if SYNOPTIC_BRAIN_DIR not in sys.path:
    sys.path.insert(0, SYNOPTIC_BRAIN_DIR)

import config as t02_cfg
import router_config as t03_cfg

# ---------------------------------------------------------------------------
# 1. Percorsi Artefatti T06
# ---------------------------------------------------------------------------
ARTIFACT_PATH = os.path.join(OUT_DIR, "specialist_r4_scirocco_v1.joblib")
SUMMARY_JSON_PATH = os.path.join(OUT_DIR, "t06_validation_summary.json")
SAMPLE_API_JSON_PATH = os.path.join(OUT_DIR, "t06_api_schema_example.json")
DIAGNOSTIC_PNG_PATH = os.path.join(OUT_DIR, "t06_r4_validation_2026.png")

SCHEMA_VERSION = "specialist_r4_v1.0"
MODEL_VERSION = "specialist_r4_scirocco_v1.0"
TZ_SOLARE_STR = t02_cfg.TZ_SOLARE_STR

# ---------------------------------------------------------------------------
# 2. Fisica Esplicita di R4 (Scirocco / Ostro) a Vada
# ---------------------------------------------------------------------------
# Evidenza empirica 2025 (strictly train year):
#   - Settore direzionale R4 (T02): [115 deg, 205 deg)
#       * Sub-settore Scirocco SE [115, 155): spesso associato a richiamo prefrontale
#         o canalizzazione da ESE/SE nel Canale di Piombino.
#       * Sub-settore Ostro S [155, 205): fetch tirrenico aperto (Elba/Sardegna),
#         dove AROME 2.5km sottostima in media -1.68 kn e ICON-EU/ICON-2I -3.7..-5.2 kn.
#   - Effetto Promontorio di Piombino / Linea di Costa (NNW-SSE ~160-340 deg):
#       * Tutti e 3 i modelli NWP mostrano bias direzionale orario (+9.4..+13.5 deg):
#         prevedono flusso piu ruotato verso S/SSW rispetto al vento reale a Vada,
#         che viene leggermente canalizzato/deflesso verso SSE lungo costa/canale.
#   - Distinzione R4_dry_steady vs R4_prefrontal (R4 -> R2 entro +6h):
#       * Dry/Steady (75%): MSLP ~1016.5, dP_nw_se ~ -2.3 hPa, dp6h ~ -0.1 hPa,
#         ws925 ~ 11.5 kn, se925 ~ 8.4 kn, z500_anom ~ +27 m, wd ~ 161 deg.
#       * Prefrontal -> R2 (25%): MSLP ~1013.0, dP_nw_se ~ -3.7 hPa, dp6h ~ -1.3 hPa,
#         ws925 ~ 21.2 kn, se925 ~ 19.5 kn, z500_anom ~ -2 m, wd ~ 147 deg (piu backed),
#         ws/wg mediamente +3..+4 kn piu intensi.
R4_PHYSICS = {
    "wd_min_deg": 115.0,
    "wd_max_deg": 205.0,
    "subsector_se_split_deg": 155.0,     # [115, 155) Scirocco SE vs [155, 205) Ostro S
    "prefrontal_horizon_h": 6,           # R4 -> R2 entro le successive 6 ore solari
    "se_axis_deg": 150.0,                # Asse principale Scirocco canalizzato
    "s_axis_deg": 180.0,                 # Asse principale Ostro tirrenico aperto
    "min_gust_spread_kn": 0.5,           # Invariante fisico minimo: wg >= ws + 0.5 kn
    "max_ws_kn": 55.0,
    "max_wg_kn": 75.0,
    # Pesi base per ancora fisica multi-NWP NaN-aware (calibrati su 2025, con scala ICON-EU
    # per compensare la rugosita terra 7km di ICON-EU su Vada)
    "nwp_anchor_weights": {
        "ar25": 0.58,
        "icon2i": 0.27,
        "icon_eu_scaled": 0.15,
    },
    # Fattori di scala 2025 per degradazione pulita se AR25/ICON-2I mancano
    "icon_eu_ws_scale_r4": 1.38,
    "icon2i_ws_scale_r4": 1.24,
    "icon_eu_wg_scale_r4": 1.08,
}

# ---------------------------------------------------------------------------
# 3. Schema di Campionamento & Pesi Training (solo 2025)
# ---------------------------------------------------------------------------
# Per gestire sia R4 puro sia le transizioni morbide (R5->R4, R4->R2, soft blend T03)
# senza diluire lo specialista sul Maestrale puro (R1) o sul Grecale freddo puro (R5):
TRAIN_POOL_WEIGHTS = {
    "pure_r4": 3.0,            # regime_1h_smooth == R4 o finestra 3h == R4
    "transition_r4": 2.0,      # transizioni R5->R4, R4->R2, R4->R3, R6->R4 (±3h da R4)
    "prefrontal_se_r2": 1.5,   # R2 con vento reale SE-S [105, 215] (continuità R4->R2)
    "southern_fetch_soft": 0.5,# ore con fetch meridionale NWP (wd10 in [100, 220] o se925 >= 3 kn)
}

# Folds CV cronologica strettamente sul 2025 (identici a T03!)
OOF_CV_2025_FOLDS = t03_cfg.OOF_CV_2025_FOLDS

# Checkpoint operativi allineati a Cloud Run & T03
CHECKPOINTS = t03_cfg.CHECKPOINTS
CHECKPOINT_ORDER = t03_cfg.CHECKPOINT_ORDER
DAYTIME_HOURS = list(range(6, 21))        # 06:00..20:00 solare (15 ore)
V61_MATCH_HOURS = list(range(8, 21))      # 08:00..20:00 solare (13 ore di Unified v6.1)
NOWCAST_LEADS_H = [1, 2, 3]               # Orizzonti rolling causali (+1h, +2h, +3h)

# ---------------------------------------------------------------------------
# 4. Liste Esplicite di Feature (Sinottiche + Multi-NWP + Sentinelle Causali)
# ---------------------------------------------------------------------------
# A. Feature disponibili gia a T_2200 D-1 (0 osservazioni live)
SYNOPTIC_R4_FEATURES = [
    # Ciclo diurno e stagionalita fisica
    "hour", "sin_doy", "cos_doy", "sin_hour", "cos_hour", "ghi_clearsky_wm2",
    "is_thermal_day_num", "dT_land_sea", "dT_vada_sea", "cloud_vada_pct", "csi_nwp",
    # Ancora e consenso multi-NWP su Vada (AR25 + ICON-2I + ICON-EU, NaN-aware)
    "ws_anchor", "wg_anchor", "gspread_anchor", "u_anchor", "v_anchor", "wd_anchor_sin", "wd_anchor_cos",
    "nwp_ws_spread", "nwp_wd_spread_deg", "nwp_n_models",
    # Singoli modelli NWP locali su Vada (gestione NaN nativa HGBR)
    "ws_ar25", "wg_ar25", "gspread_ar25", "u_ar25", "v_ar25", "se_ar25", "s_ar25",
    "dws_m1_ar25", "dws_p1_ar25",
    "ws_icon2i", "wg_icon2i", "gspread_icon2i", "u_icon2i", "v_icon2i", "se_icon2i", "s_icon2i",
    "ws10_vada_nwp", "wg10_vada_nwp", "gspread_iconeu", "u10_vada_nwp", "v10_vada_nwp",
    "se10_vada_nwp", "s10_vada_nwp", "dws_m1_iconeu", "dws_p1_iconeu",
    # Fetch meridionale specifico R4: ELBA_S, ROMA_TIR, SARDEGNA_N, CORSICA_N, GORGONA
    "ws10_elba_nwp", "wg10_elba_nwp", "se10_elba_nwp", "s10_elba_nwp", "u10_elba_nwp", "v10_elba_nwp",
    "ws925_elba_nwp", "se925_elba_nwp", "dp3h_elba_nwp", "precip_elba_3h",
    "ws10_roma_nwp", "se10_roma_nwp", "ws925_roma_nwp", "dp3h_roma_nwp",
    "ws10_sard_nwp", "s10_sard_nwp", "ws925_sard_nwp", "dp3h_sard_nwp",
    "ws10_corsica_nwp", "se10_corsica_nwp", "s10_corsica_nwp",
    "ws10_gorgona_nwp", "se10_gorgona_nwp", "s10_gorgona_nwp",
    # Effetto Canale di Piombino / Promontorio (accelerazione e deflessione angolare)
    "elba_minus_vada_ws", "piombino_accel_ratio", "piombino_dir_deflection_deg",
    "elba_minus_gorg_ws", "roma_minus_vada_ws",
    # Gradienti barici sinottici e mesoscala R4
    "mslp_vada", "mslp_min_grid", "mslp_grad_mag",
    "dP_nw_se", "dP_EW_syn", "dP_NS_syn", "dP_NS_lig", "dP_padana_tir",
    "dP_roma_vada", "dP_elba_vada", "dP_sard_vada", "dP_elba_corsica", "dP_vada_genova",
    "dp3h_vada_nwp", "dp6h_vada_nwp", "dp3h_genova", "dp3h_nizza", "dp3h_marsiglia",
    "nwp_h_dp3h_fwd",
    # Low-Level Jet 925/850 hPa, stabilita verticale e forzante prefrontale R4->R2
    "ws925_vada", "u925_vada", "v925_vada", "se925_vada", "s925_vada", "sw925_vada", "ne925_vada",
    "se_vs_s_925_ratio", "shear_925_10_vada",
    "ws850_vada", "se850_vada", "sw850_vada",
    "t925_vada", "t850_vada", "lapse_925_850", "dT_vada_925", "t850_anom", "dT850_6h",
    "z500_anom", "z500_trough", "dz500_EW",
    "precip_vada_3h_roll", "precip_nwmed_3h_roll", "nwp_h_prev_precip3h", "nwp_h_next_precip3h",
    "cape_vada", "cape_nwmed_max",
    # Contesto giornaliero NWP (noto a 22:00 D-1)
    "day_max_dT_land_sea", "day_min_mslp_grid", "day_max_precip_nwmed_3h",
]

# B. Feature osservative strettamente causali (calcolate solo con dati <= obs_cutoff_h; NaN a T_2200)
CAUSAL_OBS_R4_FEATURES = [
    "obs_lead_hours",
    "obs_is_past_or_now",
    # Innovazioni causali rispetto al Prior Stage A al tempo di cut-off (chiave per persistenza R4!)
    "innov_prior_ws", "innov_prior_u", "innov_prior_v", "innov_prior_gsp",
    "prior_ramp_ws_from_cut", "prior_ramp_u_from_cut", "prior_ramp_v_from_cut", "prior_ramp_gsp_from_cut",
    # Vada LaMMA 3950 al cut-off (tendenza 1h inclusa, strettamente causale)
    "obs_vada_ws_1h", "obs_vada_dws_1h", "obs_vada_wg_1h", "obs_vada_gspread_1h",
    "obs_vada_u_1h", "obs_vada_v_1h", "obs_vada_se_1h", "obs_vada_s_1h",
    "obs_vada_ne_1h", "obs_vada_sw_1h",
    "obs_vada_p_1h", "obs_vada_dp3h", "obs_vada_dp6h",
    "obs_vada_rh_1h", "obs_vada_csi_1h", "obs_vada_wshift_3h",
    # Innovazioni causali rispetto all'ancora NWP
    "innov_ws_anchor", "innov_u_anchor", "innov_v_anchor", "innov_p_vada", "innov_csi_vada",
    # Sentinella sopravvento sud: CFR Cecina (TOS11000002, 10 km SSE di Vada)
    "obs_cec_ws_1h", "obs_cec_u_1h", "obs_cec_v_1h", "obs_cec_se_1h", "obs_cec_s_1h",
    "obs_cec_dp3h", "obs_dT_cec_gorg_1h", "obs_vada_minus_cec_ws",
    # Sentinella mare aperto: CFR Gorgona (TOS11000107, 45 km WNW — controlla shear/rotazione SW)
    "obs_gorg_ws_1h", "obs_gorg_u_1h", "obs_gorg_v_1h", "obs_gorg_se_1h", "obs_gorg_s_1h",
    "obs_gorg_sw_1h", "obs_gorg_wshift_3h", "obs_gorg_minus_vada_ws",
    # Hook opzionale METAR sud (LIRS Grosseto / LIRJ Elba / LIRF Fiumicino — NaN su storico, pronto live T08)
    "metar_south_ws_kn", "metar_south_se_kn", "metar_south_dp3h",
]

# Contesto sinottico compatto per Stage B (evita duplicazione delle 109 feature gia assorbite da Stage A!)
STAGE_B_CONTEXT_FEATURES = [
    "hour", "sin_doy", "cos_doy", "is_thermal_day_num",
    "ws_anchor", "nwp_ws_spread", "nwp_wd_spread_deg",
    "dP_nw_se", "dP_roma_vada", "dP_elba_vada",
    "dp3h_vada_nwp", "nwp_h_dp3h_fwd",
    "ws925_vada", "se925_vada", "precip_nwmed_3h_roll", "cloud_vada_pct",
]

# Prior OOF da Stage A inseriti nello Stage B (stacking causale)
STAGE_A_PRIOR_COLS = [
    "prior_ws_r4",
    "prior_u_r4",
    "prior_v_r4",
    "prior_gspread_r4",
    "prior_p_prefrontal",
]

# ---------------------------------------------------------------------------
# 5. Iperparametri Modelli Compatti (`scikit-learn` HistGradientBoosting)
# ---------------------------------------------------------------------------
# Regolarizzazione calibrata per prevenire overfitting su 2025 e restare < 3 MB compressi
HGBR_WS_L1_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 180,
    "max_depth": 4,
    "learning_rate": 0.04,
    "min_samples_leaf": 28,
    "l2_regularization": 6.0,
    "max_bins": 128,
    "random_state": 42,
}

HGBR_WS_L2_PARAMS = {
    "loss": "squared_error",
    "max_iter": 180,
    "max_depth": 4,
    "learning_rate": 0.04,
    "min_samples_leaf": 28,
    "l2_regularization": 8.0,
    "max_bins": 128,
    "random_state": 43,
}

HGBR_UV_PARAMS = {
    "loss": "squared_error",
    "max_iter": 160,
    "max_depth": 4,
    "learning_rate": 0.04,
    "min_samples_leaf": 30,
    "l2_regularization": 8.0,
    "max_bins": 128,
    "random_state": 44,
}

HGBR_GUST_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 160,
    "max_depth": 4,
    "learning_rate": 0.04,
    "min_samples_leaf": 30,
    "l2_regularization": 6.0,
    "max_bins": 128,
    "random_state": 45,
}

HGBR_PREFRONTAL_PARAMS = {
    "max_iter": 140,
    "max_depth": 4,
    "learning_rate": 0.04,
    "min_samples_leaf": 25,
    "l2_regularization": 5.0,
    "max_bins": 128,
    "random_state": 46,
}

# Iperparametri piu parsimoniosi e regolarizzati per il residuo causale Stage B (zero overfitting su OOF!)
HGBR_CAUSAL_WS_L1_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 110,
    "max_depth": 3,
    "learning_rate": 0.035,
    "min_samples_leaf": 45,
    "l2_regularization": 15.0,
    "max_bins": 128,
    "random_state": 52,
}

HGBR_CAUSAL_WS_L2_PARAMS = {
    "loss": "squared_error",
    "max_iter": 110,
    "max_depth": 3,
    "learning_rate": 0.035,
    "min_samples_leaf": 45,
    "l2_regularization": 18.0,
    "max_bins": 128,
    "random_state": 53,
}

HGBR_CAUSAL_UV_PARAMS = {
    "loss": "squared_error",
    "max_iter": 100,
    "max_depth": 3,
    "learning_rate": 0.035,
    "min_samples_leaf": 45,
    "l2_regularization": 18.0,
    "max_bins": 128,
    "random_state": 54,
}

HGBR_CAUSAL_GUST_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 100,
    "max_depth": 3,
    "learning_rate": 0.035,
    "min_samples_leaf": 45,
    "l2_regularization": 15.0,
    "max_bins": 128,
    "random_state": 55,
}

# ---------------------------------------------------------------------------
# 6. Parametri Split-Conformal (50% e 80%) & Blend Layer 0 (T03)
# ---------------------------------------------------------------------------
CONFORMAL_LEVELS = (0.50, 0.80)
# Scala heteroscedastica base (calibrata su 2025 OOF: sigma = c0 + c1*ws + c2*spread + c3*p_pref + c4*lead)
CONFORMAL_MIN_SIGMA_KN = 0.75

# Re-export benchmark GEMINI.md da T02
SAMPLE_DAYS_8 = t02_cfg.SAMPLE_DAYS_8
JUNE_2026_MAESTRALE_16 = t02_cfg.JUNE_2026_MAESTRALE_16
DAYTIME_BLOCKS = t02_cfg.DAYTIME_BLOCKS
SEASON_ORDER = t02_cfg.SEASON_ORDER

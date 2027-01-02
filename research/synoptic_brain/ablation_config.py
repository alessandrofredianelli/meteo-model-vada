"""
Configurazione Esplicita T03b — Ablazione Layer 0 (Punti Esterni + 2o Modello ECMWF IFS)
=========================================================================================
Dichiara esplicitamente coordinate, modelli Open-Meteo, gruppi di feature di ablazione,
formule di costo API Open-Meteo e criteri oggettivi di promozione (GEMINI.md Regola 4).

Vincoli operativi:
- Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`, UTC+1 fisso).
- Ground truth congelata: le etichette R1..R6 (3h e 1h), `obs_complete`, `is_thermal_day`
  e `Safety Override` restano IDENTICI a T02/T03 su tutti gli esperimenti.
- Split esatto: Train 2025 (calibrazione & soglie solo su 2025 OOF CV 6-fold) -> Blind 2026.
- Isolamento produzione: nessuna modifica a `src/` o `cloud_run_v61/`.
"""
from __future__ import annotations

import os
import config as t02_cfg
import router_config as rcfg

# ---------------------------------------------------------------------------
# 1. Percorsi Artefatti e Cache Dati T03b
# ---------------------------------------------------------------------------
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(MODULE_DIR, "output")
DATA_LAKE_DIR = t02_cfg.DATA_LAKE_DIR

ICON_BASE12_PARQUET = os.path.join(DATA_LAKE_DIR, "synoptic_nw_med_2025_2026.parquet")
ICON_EXT5_PARQUET = os.path.join(DATA_LAKE_DIR, "synoptic_ext5_icon_eu_2025_2026.parquet")
ECMWF_17PT_PARQUET = os.path.join(DATA_LAKE_DIR, "synoptic_ecmwf_ifs025_17pt_2025_2026.parquet")
PROBE_AUDIT_JSON = os.path.join(OUT_DIR, "t03b_openmeteo_audit.json")
ABLATION_SUMMARY_JSON = os.path.join(OUT_DIR, "t03b_ablation_summary.json")
ABLATION_PLOT_PNG = os.path.join(OUT_DIR, "t03b_ablation_comparison_2026.png")

# ---------------------------------------------------------------------------
# 2. Punti Sinottici Esterni Candidati (+3/4 punti rispetto ai 12 di T02)
# ---------------------------------------------------------------------------
# Scarichiamo tutti e 5 i candidati per confrontare esplicitamente ANCONA vs VENEZIA
# (oltre a testare subset +3pt / +4pt / +5pt e contributo marginale leave-one-in).
EXTERNAL_CANDIDATE_POINTS = [
    {
        "id": "ANCONA",
        "lat": 43.62,
        "lon": 13.52,
        "role": "Medio Adriatico / Marche — dipolo trans-appenninico R5 (Grecale) & canale Scirocco R4",
    },
    {
        "id": "VENEZIA",
        "lat": 45.44,
        "lon": 12.33,
        "role": "Alto Adriatico / Golfo di Venezia — Bora/NE freddo R5 & ciclogenesi sottovento alpina",
    },
    {
        "id": "MENORCA",
        "lat": 39.95,
        "lon": 4.10,
        "role": "Baleari / Med Occidentale (~650 km WSW) — fetch Libeccio R3, saccatura Scirocco R4 & fronti R2",
    },
    {
        "id": "CORSICA_W",
        "lat": 41.92,
        "lon": 8.74,
        "role": "Ajaccio / Corsica sopravvento W — flusso Libeccio/Ponente R3 non schermato & salto orografico",
    },
    {
        "id": "LIONE",
        "lat": 45.76,
        "lon": 4.84,
        "role": "Valle del Rodano / Francia CE — irruzioni NW, sbarramento alpino R5 & fronti freddi R2",
    },
]

ALL_17_GRID = list(t02_cfg.SYNOPTIC_GRID) + list(EXTERNAL_CANDIDATE_POINTS)

# ---------------------------------------------------------------------------
# 3. Modello Open-Meteo Secondario (Esperimento B)
# ---------------------------------------------------------------------------
ECMWF_MODEL = "ecmwf_ifs025"

# Stesse 16 variabili richieste a ICON-EU (il pre-flight probe verifica la copertura non-null
# reale di `ecmwf_ifs025` su historical-forecast-api 2025/2026 e live api.open-meteo.com).
ECMWF_CANDIDATE_VARS = list(t02_cfg.OPENMETEO_HOURLY_VARS)

# Formula documentata Open-Meteo per il peso delle chiamate API:
#   weight = max(1.0, n_locations * (n_days / 14.0) * (n_vars / 10.0))
# Limite gratuito standard Open-Meteo: 10,000 weighted calls/giorno, 600/min.
# Scheduler Cloud Run NWP: 4 run/giorno (07:10, 08:25, 11:25, 22:10 Etc/GMT-1), forecast_days=2.
OPENMETEO_FREE_DAILY_LIMIT = 10000.0
CLOUD_RUN_NWP_RUNS_PER_DAY = 4
CLOUD_RUN_FORECAST_DAYS = 2


def estimate_openmeteo_weighted_calls(
    n_locations: int,
    n_days: int,
    n_vars: int,
    n_models: int = 1,
) -> float:
    """
    Estimate Open-Meteo weighted API calls per single batch request.
    Empirically verified via `X-RateLimit-Remaining`:
      weight = n_locations * max(1.0, n_days / 14.0) * (n_vars / 10.0) * n_models
    """
    day_factor = max(1.0, float(n_days) / 14.0)
    raw = float(n_locations) * day_factor * (float(n_vars) / 10.0) * float(n_models)
    return round(max(1.0, raw), 2)


# ---------------------------------------------------------------------------
# 4. Gruppi di Feature Fisiche per Ablazione (Zero Esplosione Dimensionale)
# ---------------------------------------------------------------------------
# Ogni punto esterno contribuisce con un set fisico compatto (dipoli barici,
# avvezione termica / geopotenziale 500 hPa, vento 925/10m sopravvento, tendenza 3h).

EXT_POINT_FEATURES_3H = {
    "ANCONA": [
        "dP_ancona_vada",        # mslp(ANCONA) - mslp(VADA): dipolo trans-appenninico R5/R4
        "dP_ancona_corsica_n",   # mslp(ANCONA) - mslp(CORSICA_N): gradiente E-W centro Italia
        "t850_diff_ancona_vada", # t850(ANCONA) - t850(VADA): sacca fredda adriatica R5
        "ws925_ancona",
        "ne925_ancona",
        "se925_ancona",
        "dp3h_ancona",
    ],
    "VENEZIA": [
        "dP_venezia_vada",        # mslp(VENEZIA) - mslp(VADA): dipolo Bora/Grecale R5
        "dP_venezia_corsica_n",   # mslp(VENEZIA) - mslp(CORSICA_N): asse NE-SW
        "t850_diff_venezia_vada", # t850(VENEZIA) - t850(VADA): avvezione fredda NE R5
        "ws925_venezia",
        "ne925_venezia",
        "se925_venezia",
        "dp3h_venezia",
    ],
    "CORSICA_W": [
        "dP_corsica_w_vada",      # mslp(CORSICA_W) - mslp(VADA): gradiente diretto Libeccio R3
        "dP_corsica_w_corsica_n", # salto barico orografico attraverso la Corsica
        "ws10_corsica_w",
        "ws925_corsica_w",
        "sw925_corsica_w",
        "nw925_corsica_w",
        "dp3h_corsica_w",
        "precip_corsica_w_3h",
    ],
    "MENORCA": [
        "dP_menorca_vada",        # dipolo SW-NE bacino occidentale (R3/R4)
        "dP_roma_menorca",        # asse saccatura Scirocco/Libeccio
        "dz500_vada_menorca",     # >0 = saccatura su Baleari (SW/S -> R3/R4); <0 = promontorio W (NW/NE)
        "ws925_menorca",
        "sw925_menorca",
        "dp3h_menorca",
        "precip_menorca_3h",
    ],
    "LIONE": [
        "dP_lione_vada",          # dipolo Rodano-Tirreno (R2/R5)
        "dP_lione_genova",        # indice ciclogenesi sottovento Ligure
        "t850_adv_lione",         # t850(VADA) - t850(LIONE): avvezione fredda NW
        "dz500_vada_lione",       # asse saccatura NW
        "ws925_lione",
        "dp3h_lione",
    ],
}

# Cross-features abilitate quando sono presenti sia punto Adriatico che CORSICA_W/MENORCA/LIONE
EXT_CROSS_FEATURES_ANCONA_3H = [
    "dP_ancona_corsica_w",
    "mslp_min_ext_ancona",
    "mslp_grad_ext_ancona",
    "precip_ext_upstream_3h",
]

EXT_CROSS_FEATURES_VENEZIA_3H = [
    "dP_venezia_corsica_w",
    "mslp_min_ext_venezia",
    "mslp_grad_ext_venezia",
    "precip_ext_upstream_3h",
]

# Versione oraria (1h) delle feature esterne per `causal_1h`
EXT_POINT_FEATURES_1H = {
    "ANCONA": [
        "dP_ancona_vada", "dP_ancona_corsica_n", "t850_diff_ancona_vada",
        "ws925_ancona", "ne925_ancona", "se925_ancona", "dp3h_ancona",
    ],
    "VENEZIA": [
        "dP_venezia_vada", "dP_venezia_corsica_n", "t850_diff_venezia_vada",
        "ws925_venezia", "ne925_venezia", "se925_venezia", "dp3h_venezia",
    ],
    "CORSICA_W": [
        "dP_corsica_w_vada", "dP_corsica_w_corsica_n",
        "ws10_corsica_w", "ws925_corsica_w", "sw925_corsica_w", "nw925_corsica_w",
        "dp3h_corsica_w", "precip_corsica_w_3h_roll",
    ],
    "MENORCA": [
        "dP_menorca_vada", "dP_roma_menorca", "dz500_vada_menorca",
        "ws925_menorca", "sw925_menorca", "dp3h_menorca", "precip_menorca_3h_roll",
    ],
    "LIONE": [
        "dP_lione_vada", "dP_lione_genova", "t850_adv_lione",
        "dz500_vada_lione", "ws925_lione", "dp3h_lione",
    ],
}

EXT_CROSS_FEATURES_ANCONA_1H = [
    "dP_ancona_corsica_w", "mslp_min_ext_ancona", "mslp_grad_ext_ancona", "precip_ext_upstream_3h_roll",
]
EXT_CROSS_FEATURES_VENEZIA_1H = [
    "dP_venezia_corsica_w", "mslp_min_ext_venezia", "mslp_grad_ext_venezia", "precip_ext_upstream_3h_roll",
]

# ---------------------------------------------------------------------------
# 5. Feature Esperimento B — ECMWF IFS 0.25 + Spread Inter-Modello (ICON - EC)
# ---------------------------------------------------------------------------
# Nota: tutte le colonne sono filtrate dinamicamente contro le colonne realmente
# popolate (non-null) dal pre-flight audit di `ecmwf_ifs025`.

ECMWF_STATE_3H_CANDIDATES = [
    # Termico / nuvolosita
    "ec_dT_land_sea", "ec_cloud_vada_pct", "ec_csi_nwp",
    # Barica 12pt
    "ec_mslp_vada", "ec_mslp_min_grid", "ec_mslp_grad_mag",
    "ec_dP_NS_syn", "ec_dP_NS_lig", "ec_dP_EW_syn", "ec_dP_padana_tir", "ec_dP_nw_se",
    "ec_dp3h_vada", "ec_dp6h_vada",
    # Vento 10m (cruciale per R1/R3/R4/R5/R6)
    "ec_ws10_vada", "ec_nw10_vada", "ec_ne10_vada", "ec_sw10_vada", "ec_se10_vada",
    "ec_ws10_gorgona", "ec_ws10_corsica", "ec_ws10_elba",
    # Vento 925/850 hPa + struttura verticale
    "ec_ws925_vada", "ec_nw925_vada", "ec_ne925_vada", "ec_sw925_vada", "ec_se925_vada",
    "ec_ws850_vada", "ec_nw850_vada", "ec_ne850_vada", "ec_sw850_vada", "ec_se850_vada",
    "ec_t850_vada", "ec_lapse_925_850",
    "ec_z500_vada", "ec_dz500_NS", "ec_dz500_EW", "ec_z500_trough",
    # Forzante frontale
    "ec_precip_vada_3h", "ec_precip_nwmed_max_3h", "ec_cape_nwmed_max",
    # Contesto giornaliero NWP ECMWF (noto a 22:00 D-1)
    "ec_day_min_mslp_grid", "ec_day_max_precip_nwmed_3h",
    "ec_day_pm_nw_vada", "ec_day_pm_sw_vada", "ec_day_am_ne_vada",
]

ECMWF_SPREAD_3H_CANDIDATES = [
    # Differenza firmata ICON-EU - ECMWF (bias/shift di regime)
    "spr_mslp_vada", "spr_mslp_min_grid",
    "spr_dP_NS_syn", "spr_dP_EW_syn", "spr_dP_padana_tir", "spr_dP_nw_se",
    "spr_dp3h_vada",
    "spr_mslp_rmse_12pt",  # RMS spaziale su tutti i 12 punti: indice scalare di disaccordo sinottico
    "spr_dT_land_sea", "spr_cloud_vada_pct",
    "spr_ws10_vada", "spr_wd10_vada_abs",
    "spr_ws10_gorgona", "spr_ws10_corsica",
    "spr_nw925_vada", "spr_ne925_vada", "spr_sw925_vada", "spr_se925_vada", "spr_wd925_vada_abs",
    "spr_ws850_vada", "spr_nw850_vada", "spr_ne850_vada", "spr_sw850_vada", "spr_wd850_vada_abs",
    "spr_t850_vada", "spr_z500_vada", "spr_z500_trough",
    "spr_precip_vada_3h", "spr_precip_nwmed_3h",
    # Consenso multi-modello (media / max tra ICON-EU e ECMWF)
    "ens_dP_NS_syn", "ens_dP_EW_syn", "ens_dP_padana_tir", "ens_dP_nw_se",
    "ens_ws10_vada", "ens_nw10_vada", "ens_ne10_vada", "ens_sw10_vada", "ens_se10_vada",
    "ens_precip_nwmed_3h_mean", "ens_precip_nwmed_3h_max",
]

# Versione compatta (~22 feature ad alto rapporto segnale/rumore: consenso + spread chiave)
ECMWF_COMPACT_3H_CANDIDATES = [
    "ec_mslp_min_grid", "ec_dP_NS_syn", "ec_dP_EW_syn", "ec_dP_padana_tir", "ec_dP_nw_se",
    "ec_ws10_vada", "ec_nw10_vada", "ec_ne10_vada", "ec_sw10_vada", "ec_se10_vada",
    "ec_ws850_vada", "ec_sw850_vada", "ec_ne850_vada",
    "ec_precip_nwmed_max_3h", "ec_z500_trough",
    "spr_mslp_rmse_12pt", "spr_dP_padana_tir", "spr_dP_nw_se", "spr_dP_EW_syn",
    "spr_ws10_vada", "spr_wd10_vada_abs", "spr_wd850_vada_abs", "spr_precip_nwmed_3h",
    "ens_precip_nwmed_3h_mean", "ens_precip_nwmed_3h_max",
]

# Versione oraria (1h) per `causal_1h` (usa `*_3h_roll` al posto di `*_3h` per pioggia)
def map_3h_to_1h_ec_col(col: str) -> str:
    if col in ("ec_precip_vada_3h", "ec_precip_nwmed_max_3h", "spr_precip_vada_3h",
               "spr_precip_nwmed_3h", "ens_precip_nwmed_3h_mean", "ens_precip_nwmed_3h_max"):
        return col + "_roll"
    return col


# ---------------------------------------------------------------------------
# 6. Criteri Oggettivi di Promozione (Gate 3 — Regola Ferrea)
# ---------------------------------------------------------------------------
PROMOTION_GATES = {
    "min_maestrale_3cls_cov_pct": 99.0,
    "min_bif_non_cyc_cov_pct": 100.0,
    "min_june16_routed": 16,
    "max_june16_false_ft": 0,
    "max_june16_false_so": 0,
    "min_sample8_pass": 8,
    # Guadagno netto minimo robusto su Blind 2026 per giustificare complessita live extra:
    # almeno +0.005 (+0.5 pt) su Acc/Macro-F1 o +0.005 su OvR AUC R3/R4/R5 con CI 95% > 0
    # e senza regressione su ECE/Log-Loss/Brier/Front Trigger F1.
    "min_net_acc_gain": 0.005,
    "min_net_auc_gain_r345": 0.005,
    "max_ece_regression": 0.008,
    "max_ft_f1_regression": 0.005,
    "bootstrap_iters": 2000,
    "bootstrap_seed": 42,
}

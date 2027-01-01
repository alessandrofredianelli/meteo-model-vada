"""
Configurazione Esplicita T03 — Cervello Centrale (Layer 0 Router + Front Trigger + Safety Override)
====================================================================================================
Tutte le assunzioni, i checkpoint causali, le formule di routing, la decomposizione
`R1_thermal` vs `R1_cold_nw`, le soglie del `Front Trigger` e le regole del `Safety Override`
sono dichiarate esplicitamente qui (GEMINI.md Regola 4: Divieto di Decisioni Silenziose).

Vincoli operativi:
- Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`, mai UTC o CEST).
- Isolamento produzione: nessuna modifica a `src/` o `cloud_run_v61/`.
- Budget target produzione: compatibile con `cloud_run_v61` (`1Gi` RAM, scikit-learn + joblib,
  zero nuove dipendenze, 0 nuovi Cloud Scheduler).
"""
import os
import config as t02_cfg

# ---------------------------------------------------------------------------
# 1. Percorsi Artefatti T03
# ---------------------------------------------------------------------------
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(MODULE_DIR, "output")
ARTIFACT_PATH = os.path.join(OUT_DIR, "central_brain_layer0_v1.joblib")
SUMMARY_JSON_PATH = os.path.join(OUT_DIR, "t03_validation_summary.json")
SAMPLE_API_JSON_PATH = os.path.join(OUT_DIR, "t03_api_schema_example.json")
DIAGNOSTIC_PNG_PATH = os.path.join(OUT_DIR, "t03_router_validation_2026.png")

# ---------------------------------------------------------------------------
# 2. Checkpoint Sinottici & Operativi Causali (allineati allo Scheduler Cloud Run)
# ---------------------------------------------------------------------------
# Cloud Scheduler esistenti (3/3 slot Always Free, Etc/GMT-1):
#   - vada-nwp-07-22     -> 07:10 e 22:10
#   - vada-nwp-08-11     -> 08:25 e 11:25
#   - vada-stations-15m  -> ogni 15m 06:01..20:46
CHECKPOINTS = {
    "T_2200": {
        "label": "22:00 D-1 (Solo Sinottica 12pt)",
        "obs_cutoff_h": None,   # Zero osservazioni live del giorno target D
        "uses_obs": False,
        "cron_source": "vada-nwp-07-22 (22:10 D-1)",
    },
    "T_0700": {
        "label": "07:00 (Sinottica + Obs <= 07:00)",
        "obs_cutoff_h": 7.0,
        "uses_obs": True,
        "cron_source": "vada-nwp-07-22 (07:10)",
    },
    "T_0830": {
        "label": "08:30 (Sinottica + Obs <= 08:30)",
        "obs_cutoff_h": 8.5,
        "uses_obs": True,
        "cron_source": "vada-nwp-08-11 (08:25)",
    },
    "T_1100": {
        "label": "11:00 (Sinottica + Obs <= 11:00)",
        "obs_cutoff_h": 11.0,
        "uses_obs": True,
        "cron_source": "vada-nwp-08-11 (11:25)",
    },
}
CHECKPOINT_ORDER = ["T_2200", "T_0700", "T_0830", "T_1100"]

# Rolling 1h live updates during operational daytime (06:00..20:00 Etc/GMT-1)
ROLLING_1H_HOURS = list(range(6, 21))

# ---------------------------------------------------------------------------
# 3. Distinzione Esplicita `R1_thermal` vs `R1_cold_nw`
# ---------------------------------------------------------------------------
# Regola fisica concordata da T02:
#   Una giornata/finestra e' in regime termico se cade nei mesi caldi (Apr-Ott)
#   OPPURE se il contrasto termico diurno previsto terra-mare
#   max_day(dT_land_sea) = max_{06..20}(T2m(INLAND_TOS) - T2m(GORGONA)) >= 1.5 C.
#   In caso contrario (Nov-Mar senza forzante termica) qualsiasi R1 e' classificato
#   esplicitamente come `R1_cold_nw` (Maestrale freddo post-frontale invernale)
#   e NON viene instradato a `Unified v6.1`.
THERMAL_REGIME_CONFIG = {
    "warm_months": (4, 5, 6, 7, 8, 9, 10),
    "max_day_dt_land_sea_min_c": 1.5,
    # Sotto-tag espliciti emessi dal router
    "sub_thermal": "R1_thermal",
    "sub_cold_nw": "R1_cold_nw",
}

# ---------------------------------------------------------------------------
# 4. Feature Sinottiche Causali (Griglia 12pt NW-Med `icon_eu` + Stagionalita)
# ---------------------------------------------------------------------------
# 58 feature di finestra da T02 (disponibili gia' a 22:00 D-1, 0% nulli)
BASE_SYNOPTIC_3H_FEATURES = [
    "sin_doy", "cos_doy", "sin_hour", "cos_hour", "ghi_clearsky_wm2",
    "dT_land_sea", "dT_vada_sea", "cloud_vada_pct", "csi_nwp",
    "mslp_vada", "mslp_min_grid", "mslp_grad_mag",
    "dP_NS_syn", "dP_NS_lig", "dP_EW_syn", "dP_padana_tir", "dP_nw_se",
    "dp3h_vada_nwp", "dp6h_vada_nwp", "dp3h_genova", "dp3h_nizza", "dp3h_marsiglia",
    "ws10_vada_nwp", "ws10_gorgona_nwp", "ws10_corsica_nwp", "ws10_elba_nwp",
    "ws925_vada", "u925_vada", "v925_vada", "nw925_vada", "ne925_vada", "sw925_vada", "se925_vada",
    "ws925_gorgona", "ws925_genova", "ws925_marsiglia", "ws925_corsica",
    "ws850_vada", "u850_vada", "v850_vada", "nw850_vada", "ne850_vada", "sw850_vada",
    "t925_vada", "t850_vada", "lapse_925_850", "t850_adv_w", "dT850_6h", "t850_anom",
    "z500_vada", "z500_anom", "dz500_NS", "dz500_EW", "z500_trough",
    "precip_vada_3h", "precip_nwmed_max_3h", "cape_vada", "cape_nwmed_max",
]

# Feature di contesto NWP intra-giornaliero & traiettoria sinottica (100% forecast NWP, note a 22:00 D-1)
SYNOPTIC_CONTEXT_FEATURES = [
    "block_id",
    "is_thermal_day_num",
    "day_max_dT_land_sea",
    "day_min_mslp_grid",
    "day_max_precip_nwmed_3h",
    "day_max_ws925_vada",
    "day_mean_dP_padana_tir",
    "day_pm_nw925_vada",
    "day_pm_ne925_vada",
    "day_pm_sw925_vada",
    "day_pm_se925_vada",
    "day_am_ne925_vada",
    # Traiettoria NWP prevista tra finestra precedente e successiva (es. fronte in arrivo/uscita)
    "nwp_prev_precip_nwmed_3h",
    "nwp_next_precip_nwmed_3h",
    "nwp_dp3h_fwd_vada",
    "nwp_prev_mslp_vada",
    "nwp_next_mslp_vada",
    "nwp_prev_nw925_vada",
    "nwp_next_nw925_vada",
    "nwp_prev_dT_land_sea",
    "nwp_next_dT_land_sea",
]

# Feature osservative strettamente causali (calcolate solo con dati <= obs_cutoff_h; NaN a T_2200)
CAUSAL_OBS_FEATURES = [
    "obs_lead_hours",          # distanza temporale (ore) tra centro finestra target e obs_cutoff_h
    "obs_is_past_or_now",      # 1.0 se obs_cutoff_h >= inizio finestra target, 0.0 se futura
    # Vada LaMMA 3950 (1h recente fino a obs_cutoff_h + tendenze)
    "obs_vada_ws_1h",
    "obs_vada_wg_1h",
    "obs_vada_u_1h",
    "obs_vada_v_1h",
    "obs_vada_nw_1h",
    "obs_vada_ne_1h",
    "obs_vada_sw_1h",
    "obs_vada_se_1h",
    "obs_vada_p_1h",
    "obs_vada_dp3h",
    "obs_vada_dp6h",
    "obs_vada_wshift_3h",
    "obs_vada_rh_1h",
    "obs_vada_csi_1h",
    "obs_vada_ws_max_td",
    "obs_vada_ne_frac_am",
    # Innovazioni modello vs osservazione al tempo di cut-off (rileva deragliamento/anticipo NWP)
    "innov_ws_vada",
    "innov_p_vada",
    "innov_csi_vada",
    # Sentinella sopravvento mare aperto: CFR Gorgona (TOS11000107, 45 km WNW)
    "obs_gorg_ws_1h",
    "obs_gorg_nw_1h",
    "obs_gorg_ne_1h",
    "obs_gorg_sw_1h",
    "obs_gorg_se_1h",
    "obs_gorg_wshift_3h",
    # Sentinella costa/entroterra: CFR Cecina (TOS11000002) + gradiente termico reale Cecina-Gorgona
    "obs_cec_ws_1h",
    "obs_cec_nw_1h",
    "obs_cec_ne_1h",
    "obs_cec_dp3h",
    "obs_dT_cec_gorg_1h",
]

# ---------------------------------------------------------------------------
# 5. Iperparametri Modelli & Calibrazione (selezionati su 2025 OOF CV)
# ---------------------------------------------------------------------------
# Modelli leggeri scikit-learn HistGradientBoosting (nativi NaN, <3 MB totali, <50 ms inferenza)
HGBR_SYNOPTIC_PARAMS = {
    "max_iter": 220,
    "max_depth": 5,
    "learning_rate": 0.045,
    "min_samples_leaf": 28,
    "l2_regularization": 3.5,
    "max_bins": 128,
    "random_state": 42,
}

HGBR_CAUSAL_3H_PARAMS = {
    "max_iter": 220,
    "max_depth": 5,
    "learning_rate": 0.045,
    "min_samples_leaf": 30,
    "l2_regularization": 4.0,
    "max_bins": 128,
    "random_state": 42,
}

HGBR_CAUSAL_1H_PARAMS = {
    "max_iter": 200,
    "max_depth": 5,
    "learning_rate": 0.05,
    "min_samples_leaf": 40,
    "l2_regularization": 4.0,
    "max_bins": 128,
    "random_state": 42,
}

# Validazione temporale interna strettamente sul 2025 (6 blocchi bimestrali cronologici)
OOF_CV_2025_FOLDS = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)
]

# ---------------------------------------------------------------------------
# 6. Soglie di Default & Spazio di Calibrazione (calibrati su 2025 OOF CV)
# ---------------------------------------------------------------------------
# Nota: tutte le soglie operative finali sono ottimizzate esclusivamente su 2025 OOF CV
# (mai sul 2026 blind) e salvate nell'artefatto joblib + riportate in docs/handoffs/T03.md.
ROUTING_DEFAULTS = {
    # Regola Zero-Regression verso Unified v6.1 (in regime termico):
    #   route_v61 = is_thermal_day AND (
    #       max_{W3..W6} P(R1_thermal) >= thr_r1_route
    #       OR (max_{W2..W3} P(R5) >= thr_r5_am_route AND max_{W2..W6} P(R2) < thr_front_trigger)
    #   )
    "thr_r1_route": 0.25,       # soglia calibrata su 2025 OOF per >=99% copertura Maestrale
    "thr_r5_am_route": 0.35,    # soglia calibrata su 2025 OOF per 100% copertura biforcazioni non cicloniche
    # Front Trigger (accensione Front Dynamics Tracker 15m):
    "thr_front_watch": 0.20,    # pre-allerta / standby check
    "thr_front_trigger": 0.35,  # valore iniziale, ricalibrato su curva PR 2025 OOF
    "thr_front_full": 0.65,     # peso pieno specialista R2 (handover completo da v6.1)
    # Transizione morbida intra-giornaliera se nella stessa giornata entra R3 (Libeccio) o R4 (Scirocco)
    "thr_r34_blend_start": 0.45,  # sotto questa soglia Unified v6.1 resta al 100% intatto (zero-regression)
    "thr_r34_blend_full": 0.80,   # sopra questa soglia lo specialista R3/R4 assume fino all'85% del peso finestra
    "r34_max_blend_weight": 0.85,
}

# ---------------------------------------------------------------------------
# 7. Regole Esplicite Safety Override Osservativo (Causale 15m / 1h)
# ---------------------------------------------------------------------------
# Risveglia il Front Dynamics Tracker anche se P(R2) del mattino era < thr_front_trigger.
# Progettato con guardia fisica anti-termico per garantire 0 falsi override sulle
# rotazioni serene estive R5->R1 (es. 08/05, 03/07) e sui 16 giorni di Maestrale Giugno 2026.
SAFETY_OVERRIDE_THRESHOLDS = {
    # Canale A — Anomalia Barica (barometro Vada 0.1 hPa primario; CFR Cecina 1 hPa solo fallback)
    "dp3h_fall_hpa": -2.0,           # caduta barica prefrontale <= -2.0 hPa
    "dp3h_fall_p_max_hpa": 1010.0,   # contesto ciclonico basso (oppure cielo coperto CSI <= 0.40)
    "dp3h_fall_overcast_csi": 0.40,
    "dp3h_extreme_hpa": 2.8,         # shock barico |dP_3h| >= 2.8 hPa (non sereno, P <= 1012.5)
    "dp3h_extreme_p_max_hpa": 1012.5,
    "sky_not_clear_csi_max": 0.55,   # esclude cielo sereno termico (CSI > 0.55)
    "metar_dp_drop_min_stations": 2, # >=2 METAR sopravvento con dP_3h <= -1.5 hPa (da T01)

    # Canale B — Wind-Shift Sopravvento / Mesoscala con Guardia Anti-Termico
    "wshift_3h_min_deg": 55.0,       # rotazione brusca >= 55 deg su Vada o Gorgona
    "wshift_gust_min_kn": 20.0,      # raffica >= 20 kn (o ws medio >= 14 kn; Gorgona >= 15 kn)
    "wshift_ws_min_kn": 14.0,
    "wshift_gorg_ws_min_kn": 15.0,
    # Supporto frontale richiesto per distinguere fronte da rotazione termica R5->R1:
    "wshift_support_dp3h_hpa": 1.5,
    "wshift_support_overcast_csi": 0.40,
    "wshift_support_p_max_hpa": 1009.5,
    # Guardia esplicita anti-termico (esclude R5->R1 sereno Apr-Ott):
    "thermal_guard_wd_min": 270.0,
    "thermal_guard_wd_max": 350.0,
    "thermal_guard_csi_min": 0.55,
    "thermal_guard_dp3h_max_hpa": 1.5,

    # Canale C — Precipitazione / Radar DPC / Crollo Radiazione
    "radar_vmi_min_dbz": 20.0,       # da TASKS.md & T01: radar > 20 dBZ entro 150 km
    "radar_dist_max_km": 150.0,
    "radar_band_area_min_km2": 500.0,
    "metar_precip_min_stations": 2,  # >=2 METAR sopravvento con RA/TS/SH attivo
    "precip_obs_1h_min_mm": 1.0,     # pioggia misurata locale >= 1.0 mm/1h (o 1.5 mm/3h)
    "precip_obs_3h_min_mm": 1.5,
    # Crollo radiativo frontale diurno (proxy osservativo di copertura spessa/temporale)
    "csi_collapse_clearsky_min_wm2": 250.0,
    "csi_collapse_csi_max": 0.22,
    "csi_collapse_drop_2h_min": 0.35,
    "csi_collapse_p_max_hpa": 1012.5,
    "csi_collapse_ws_min_kn": 10.0,
}

# Re-export utile da T02
REGIME_ORDER = t02_cfg.REGIME_ORDER
REGIME_META = t02_cfg.REGIME_META
WINDOWS_3H = t02_cfg.WINDOWS_3H
DAYTIME_BLOCKS = t02_cfg.DAYTIME_BLOCKS
AFTERNOON_BLOCKS = t02_cfg.AFTERNOON_BLOCKS
SAMPLE_DAYS_8 = t02_cfg.SAMPLE_DAYS_8
JUNE_2026_MAESTRALE_16 = t02_cfg.JUNE_2026_MAESTRALE_16
EXTRA_DIAGNOSTIC_DAYS = t02_cfg.EXTRA_DIAGNOSTIC_DAYS

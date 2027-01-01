"""
Configurazione esplicita dello Specialista R2 (T04):
Aggancio Front Dynamics Tracker <-> Campi 2D NWP.

Tutte le assunzioni, convenzioni di segno, soglie di attivazione, scale di
penalità e parametri di griglia sono dichiarati qui (GEMINI.md Regola 4:
Divieto di Decisioni Silenziose).

Fuso orario: sempre Ora Solare Italiana (Etc/GMT-1 = UTC+1 fisso, mai CEST).
"""
from __future__ import annotations

from research.front_tracker.config import (
    DOMAIN_LAT_MAX,
    DOMAIN_LAT_MIN,
    DOMAIN_LON_MAX,
    DOMAIN_LON_MIN,
    GRID_STEP_DEG,
    TZ_SOLARE,
    VADA_LAT,
    VADA_LON,
)

# ---------------------------------------------------------------------------
# Modelli NWP 2D interrogati via Open-Meteo (batch su griglia regolare)
# ---------------------------------------------------------------------------
NWP_MODELS: dict[str, dict] = {
    "arome_25": {
        "open_meteo_id": "meteofrance_arome_france",
        "label": "AROME 2.5 km",
        "resolution_km": 2.5,
        "role": "Mesoscala alta risoluzione (copertura 6.5E-13.0E)",
    },
    "icon_2i": {
        "open_meteo_id": "italia_meteo_arpae_icon_2i",
        "label": "ICON-2I 2.2 km",
        "resolution_km": 2.2,
        "role": "Mesoscala Italia completa",
    },
    "icon_eu": {
        "open_meteo_id": "icon_eu",
        "label": "ICON-EU 7 km",
        "resolution_km": 7.0,
        "role": "Sinottico-mesoscala europeo",
    },
    "ecmwf_ifs": {
        "open_meteo_id": "ecmwf_ifs025",
        "label": "ECMWF IFS 0.25°",
        "resolution_km": 25.0,
        "role": "Riferimento sinottico globale",
    },
}

# Variabili orarie richieste a Open-Meteo per ciascun nodo 2D
NWP_HOURLY_VARS: list[str] = [
    "precipitation",
    "cloud_cover",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_10m",
]

# Endpoint Open-Meteo (forecast recente vs historical-forecast per date > 5gg)
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

# Conversione km/h (default Open-Meteo) -> nodi
KMH_TO_KN = 1.0 / 1.852

# ---------------------------------------------------------------------------
# Parametri espliciti di griglia, finestra temporale, metriche e pesi
# ---------------------------------------------------------------------------
COUPLING_PARAMS: dict = {
    # Griglia di campionamento NWP (poi rimappata bilineare su 191x267)
    # 15 lat x 20 lon = 300 punti -> passo ~0.41 deg (~45 km N-S, ~34 km E-W)
    "nwp_coarse_nlat": 15,
    "nwp_coarse_nlon": 20,
    "open_meteo_batch_size": 50,  # 6 richieste HTTP per l'intero dominio

    # Finestra temporale di accoppiamento intorno a t0
    "window_half_hours": 3,       # [t0 - 3h, t0 + 3h]
    "lag_step_min": 15,           # passo sub-orario per stima Δt_m (25 lag)
    "max_lag_min": 180,           # ±180 min

    # Regimi Front Dynamics Tracker che abilitano l'accoppiamento attivo
    "active_regimes": [
        "FRONTE_ATTIVO_PRECIPITATIVO",
        "BANDA_PRECIPITATIVA_MESOSCALA",
        "FRONTE_ASCIUTTO_O_PREFRONTALE_NUVOLOSO",
    ],
    # Soglie minime osservative anti-falso-allarme (guardia quantitativa)
    "min_radar_area_km2": 1200.0,
    "min_sat_cold_pct": 12.0,
    # Guardia dinamica per fronti asciutti (evita falsi allarmi da velature/cirri senza gradiente)
    "dry_front_min_abs_dp_ew_hpa": 2.0,
    "dry_front_min_dp_drop_stations": 5,
    "dry_front_min_wind_shift_stations": 4,

    # Soglie campi NWP e osservati per confronto strutturale
    "obs_vmi_floor_dbz": 5.0,
    "obs_vmi_band_dbz": 12.0,
    "nwp_precip_log_scale_mmh": 0.25,
    "nwp_precip_band_mmh": 0.30,
    "nwp_precip_smooth_sigma_px": 2.0,
    "nwp_vada_precip_onset_mmh": 0.35,
    "vada_box_half_deg": 0.15,    # ±15 km intorno a Vada (43.35N, 10.45E)

    # Limiti ricerca offset spaziale 2D FFT (km)
    "max_spatial_shift_km": 150.0,
    "min_valid_overlap_frac": 0.40,

    # Pesi compositi dello score di fase S_total(tau)
    # Fronte precipitativo (wet)
    "phase_w_precip_wet": 0.65,
    "phase_w_cloud_wet": 0.25,
    "phase_w_baric_wet": 0.10,
    # Fronte asciutto / prefrontale nuvoloso (dry)
    "phase_w_cloud_dry": 0.70,
    "phase_w_baric_dry": 0.30,
    # Regolarizzazione lieve anti-plateau verso lag=0 (non distorce picchi reali)
    "phase_zero_lag_reg": 0.015,
    # Peso correlazione vs Soft-IoU dentro S_precip
    "precip_corr_weight": 0.65,
    "precip_iou_weight": 0.35,
    # Scala decadimento esponenziale errore gradiente barico ΔP(E-W) [hPa]
    "baric_error_scale_hpa": 2.5,

    # Calcolo trust_weight_m (Boltzmann softmax su errore composito E_m)
    "trust_scale_time_min": 90.0,
    "trust_scale_space_km": 90.0,
    "trust_scale_baric_hpa": 3.0,
    "trust_w_time": 0.35,
    "trust_w_space": 0.30,
    "trust_w_skill": 0.25,
    "trust_w_baric": 0.10,
    "trust_temperature": 0.35,
}

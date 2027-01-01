"""
Configurazione Esplicita T02 — Griglia Sinottica NW-Med, Finestre Temporali e Soglie Regimi
===========================================================================================
Tutte le assunzioni, coordinate, finestre temporali e soglie di etichettatura empirica sono
dichiarate esplicitamente in questo modulo (GEMINI.md Regola 4: Divieto di Decisioni Silenziose).

Vincoli operativi:
- Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1` = UTC+1 fisso, mai CEST).
- Dati pesanti: salvati in `data_lake/` (escluso da Git via `.gitignore`).
- Isolamento: nessuna modifica a `src/` o `cloud_run_v61/`.
"""
import os
from datetime import timezone, timedelta

# ---------------------------------------------------------------------------
# 1. Percorsi e Costanti Temporali
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_LAKE_DIR = os.path.join(BASE_DIR, "data_lake")
LIVE_DATA_DIR = os.path.join(BASE_DIR, "data", "live")
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(MODULE_DIR, "output")

TZ_SOLARE_STR = "Etc/GMT-1"
TZ_SOLARE = timezone(timedelta(hours=1))

MS_TO_KN = 1.9438444924406
KMH_TO_KN = 1.0 / 1.852

# Intervallo dataset storico T02 (2 anni completi)
STUDY_START_DATE = "2025-01-01"
STUDY_END_DATE = "2026-12-31"

# Target Vada (LaMMA 3950)
VADA_LAT = 43.35
VADA_LON = 10.45

# ---------------------------------------------------------------------------
# 2. Definizione Finestre Temporali (Blocchi 3h non sovrapposti, Ora Solare)
# ---------------------------------------------------------------------------
# Scelta motivata:
#   - Risoluzione nativa dati: oraria (1h) su griglia Open-Meteo e Vada aggregata da 15m.
#   - Granularita primaria tassonomia: blocchi di 3 ore (8 blocchi/giorno), allineati ai
#     cicli sinottici WMO e alle fasi operative diurne di Vada:
#     filtra il rumore direzionale sub-orario nelle calme ma preserva interamente le
#     transizioni intra-giornaliere (es. R5->R1 o R4->R2->R3).
#   - Sottoinsieme operativo diurno: W2..W6 (06:00-20:59, 5 blocchi = 15h), coerente con
#     lo scheduler Cloud Run (vada-stations-15m attivo 06-20 Etc/GMT-1).
WINDOWS_3H = [
    {"id": 0, "code": "W0", "hours": (0, 1, 2),    "label": "00-03 Notte",            "is_daytime": False, "is_afternoon": False},
    {"id": 1, "code": "W1", "hours": (3, 4, 5),    "label": "03-06 Pre-alba",         "is_daytime": False, "is_afternoon": False},
    {"id": 2, "code": "W2", "hours": (6, 7, 8),    "label": "06-09 Mattino presto",   "is_daytime": True,  "is_afternoon": False},
    {"id": 3, "code": "W3", "hours": (9, 10, 11),  "label": "09-12 Tarda mattina",    "is_daytime": True,  "is_afternoon": False},
    {"id": 4, "code": "W4", "hours": (12, 13, 14), "label": "12-15 Primo pomeriggio", "is_daytime": True,  "is_afternoon": True},
    {"id": 5, "code": "W5", "hours": (15, 16, 17), "label": "15-18 Pomeriggio pieno", "is_daytime": True,  "is_afternoon": True},
    {"id": 6, "code": "W6", "hours": (18, 19, 20), "label": "18-21 Sera",             "is_daytime": True,  "is_afternoon": False},
    {"id": 7, "code": "W7", "hours": (21, 22, 23), "label": "21-24 Notte iniziale",   "is_daytime": False, "is_afternoon": False},
]
DAYTIME_BLOCKS = [2, 3, 4, 5, 6]
AFTERNOON_BLOCKS = [4, 5]
# Minimo slot osservati 15m su 12 per considerare valida una finestra 3h (>=50% copertura)
OBS_COMPLETE_MIN_SLOTS_3H = 6

SEASON_MAP = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM",  4: "MAM", 5: "MAM",
    6: "JJA",  7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}
SEASON_ORDER = ["DJF", "MAM", "JJA", "SON"]

# ---------------------------------------------------------------------------
# 3. Griglia Sinottica Leggera NW-Med (12 punti fissi via Open-Meteo, 0 EUR)
# ---------------------------------------------------------------------------
# Modello Open-Meteo: `icon_eu` (~7 km Europa, orario, 0% nulli su 2025-2026 via
# `historical-forecast-api.open-meteo.com`, 100% parita di schema con live
# `api.open-meteo.com/v1/forecast` in 1 singola chiamata batch per Cloud Run).
OPENMETEO_HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPENMETEO_LIVE_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_MODEL = "icon_eu"

SYNOPTIC_GRID = [
    {"id": "VADA",       "lat": 43.35, "lon": 10.45, "role": "Target Costa Toscana"},
    {"id": "INLAND_TOS", "lat": 43.62, "lon": 10.85, "role": "Polo Termico Entroterra Toscano (Valdera/Empolese)"},
    {"id": "GORGONA",    "lat": 43.43, "lon":  9.90, "role": "Polo Marino WNW (dT terra-mare + fetch W/NW)"},
    {"id": "GENOVA",     "lat": 44.41, "lon":  8.93, "role": "Golfo di Genova / Mar Ligure N (ciclogenesi/fronti)"},
    {"id": "MILANO",     "lat": 45.46, "lon":  9.19, "role": "Pianura Padana W (dP N-S e sbarramento freddo R5)"},
    {"id": "BOLOGNA",    "lat": 44.50, "lon": 11.35, "role": "Pianura Padana E / Appennino NE (dP trans-appenninico R5)"},
    {"id": "MARSIGLIA",  "lat": 43.30, "lon":  5.37, "role": "Golfo del Leone / Provenza (polo W dP E-W, Mistral/fronti)"},
    {"id": "NIZZA",      "lat": 43.70, "lon":  7.26, "role": "Costa Azzurra / Mar Ligure W (corridoio sopravvento 6-12h)"},
    {"id": "CORSICA_N",  "lat": 42.70, "lon":  9.45, "role": "Cap Corse / Canale di Corsica (Libeccio R3 / deviazione)"},
    {"id": "ELBA_S",     "lat": 42.75, "lon": 10.25, "role": "Canale di Piombino / Sud Elba (fetch Scirocco/Ostro R4)"},
    {"id": "SARDEGNA_N", "lat": 40.92, "lon":  9.50, "role": "Nord Sardegna / Olbia (polo S gradiente dP N-S tirrenico)"},
    {"id": "ROMA_TIR",   "lat": 41.80, "lon": 12.24, "role": "Medio Tirreno / Fiumicino (polo SE gradiente NW-SE / R4)"},
]

OPENMETEO_HOURLY_VARS = [
    "pressure_msl",
    "temperature_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "precipitation",
    "cloud_cover",
    "shortwave_radiation",
    "cape",
    "wind_speed_925hPa",
    "wind_direction_925hPa",
    "temperature_925hPa",
    "wind_speed_850hPa",
    "wind_direction_850hPa",
    "temperature_850hPa",
    "geopotential_height_500hPa",
]

# ---------------------------------------------------------------------------
# 4. Tassonomia Empirica Macro-Regimi R1..R6 (per finestra 3h)
# ---------------------------------------------------------------------------
REGIME_ORDER = ["R1", "R2", "R3", "R4", "R5", "R6"]
REGIME_META = {
    "R1": {"name": "Maestrale / Termico & Biforcazione", "route": "Unified v6.1 (intatto)"},
    "R2": {"name": "Perturbato / Fronte Attivo",         "route": "Front Dynamics Tracker (15m) + Specialista R2"},
    "R3": {"name": "Libeccio / Ponente (W-SW)",          "route": "Specialista R3 (sentinelle mare + 925/850)"},
    "R4": {"name": "Scirocco / Ostro (SE-S)",            "route": "Specialista R4 (Elba/Grosseto/Sardegna)"},
    "R5": {"name": "Grecale / Tramontana (N-NE-E)",      "route": "Specialista R5 (dP Padana-Tirreno + T850)"},
    "R6": {"name": "Alta Pressione / Calma o Brezza Deb.", "route": "Modello base leggero (tracker spento)"},
}

# Tutte le soglie fisiche ed empiriche esplicitate (zero magic numbers negli script)
TAXONOMY_THRESHOLDS = {
    # --- Priorita 1: R2 (Perturbato / Fronte Attivo) ---
    # R2a: Precipitazione attiva su Vada o fascia costiera ligure-toscana
    "r2_precip_vada_3h_strong_mm": 1.5,
    "r2_precip_vada_3h_mod_mm": 0.5,
    "r2_precip_nwmed_3h_support_mm": 3.0,
    "r2_cape_support_jkg": 200.0,
    "r2_ws_support_kn": 10.0,
    # R2b: Rapid pressure fall/rise + trough/cloud/precip
    "r2_dp3h_obs_hpa": 1.8,
    "r2_dp6h_obs_hpa": 3.5,
    "r2_mslp_trough_hpa": 1014.0,
    "r2_cloud_support_pct": 70.0,
    "r2_precip_nwmed_dp_support_mm": 1.5,
    # R2c: Wind-shift frontale brusco + raffica forte (esclude rotazioni termiche serene R5->R1)
    "r2_wind_shift_3h_deg": 50.0,
    "r2_gust_max_kn": 18.0,
    "r2_dp3h_shift_support_hpa": 1.2,
    "r2_cloud_shift_support_pct": 75.0,
    "r2_mslp_shift_support_hpa": 1012.0,
    # R2d: Minimo barico profondo sul bacino NW-Med con vento teso e copertura/pioggia
    "r2_mslp_deep_low_hpa": 1004.0,
    "r2_deep_low_ws_kn": 10.0,
    "r2_deep_low_precip_mm": 2.0,
    "r2_deep_low_cloud_pct": 80.0,

    # --- Priorita 2: R6 (Alta Pressione / Calma o Brezza Debole) ---
    # Calma generale (es. notti, mattine pre-termico, alte pressioni)
    "r6_calm_ws_mean_kn": 6.0,
    "r6_calm_ws_max_kn": 8.5,
    # Brezza debole anticiclonica invernale/senza forzante termica (non intacca Maestrale debole estivo)
    "r6_hp_ws_mean_kn": 7.0,
    "r6_hp_ws_max_kn": 9.5,
    "r6_hp_mslp_min_hpa": 1020.0,
    "r6_hp_grad_max_hpa": 3.5,
    "r6_hp_dt_land_sea_max_c": 1.0,

    # --- Priorita 3: Settori Direzionali (partizione completa ed esclusiva su 360 deg) ---
    # R1: Maestrale / Termico [275, 345]
    "r1_wd_min": 275.0,
    "r1_wd_max": 345.0,
    # R3: Libeccio / Ponente [205, 275)
    "r3_wd_min": 205.0,
    "r3_wd_max": 275.0,
    # R4: Scirocco / Ostro [115, 205)
    "r4_wd_min": 115.0,
    "r4_wd_max": 205.0,
    # R5: Grecale / Tramontana (345, 360] U [0, 115)

    # Sotto-classificazione termica di R1 (diagnostica stagionale, non cambia etichetta R1)
    "r1_warm_months": (4, 5, 6, 7, 8, 9, 10),
    "r1_thermal_dt_min_c": 1.5,
}

# ---------------------------------------------------------------------------
# 5. Benchmark di Riferimento (GEMINI.md Regola 2)
# ---------------------------------------------------------------------------
SAMPLE_DAYS_8 = [
    "2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
    "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08",
]

JUNE_2026_MAESTRALE_16 = [
    ("2026-06-01", "maestrale debole"),
    ("2026-06-04", "maestrale debole"),
    ("2026-06-05", "maestrale discreto"),
    ("2026-06-06", "maestrale debole"),
    ("2026-06-07", "maestrale debole"),
    ("2026-06-11", "maestrale discreto"),
    ("2026-06-12", "maestrale debole"),
    ("2026-06-14", "maestrale debole"),
    ("2026-06-20", "maestrale debole"),
    ("2026-06-21", "maestrale debole"),
    ("2026-06-22", "maestrale forte discontinuo"),
    ("2026-06-23", "maestrale discreto"),
    ("2026-06-25", "maestrale debole in crescendo -> discreto"),
    ("2026-06-26", "maestrale debole"),
    ("2026-06-27", "maestrale debole"),
    ("2026-06-29", "maestrale forte"),
]

# Giorni extra diagnostici citati nei report del progetto / T01
EXTRA_DIAGNOSTIC_DAYS = [
    ("2026-04-22", "no_rotazione Grecale forte puro (sim_scenario_reale)"),
    ("2026-07-03", "Regime A inversione Grecale -> Maestrale 31kn"),
    ("2026-12-31", "Fronte attivo validato T01 (Front Dynamics Tracker)"),
]

"""
Configurazione esplicita del prototipo Real-Time Front Dynamics Tracker.
Tutte le soglie, proiezioni, finestre temporali e stazioni sono dichiarate qui
(GEMINI.md Regola 4: Divieto di Decisioni Silenziose).
Fuso orario: sempre Ora Solare Italiana (Etc/GMT-1 = UTC+1, mai CEST).
"""
from datetime import timezone, timedelta

# Ora solare italiana (Etc/GMT-1 = UTC+1 fisso)
TZ_SOLARE = timezone(timedelta(hours=1))

# Target di riferimento: Vada (stazione LaMMA 3950)
VADA_LAT = 43.35
VADA_LON = 10.45

# Dominio mesoscala di analisi fronti (Mar Ligure, Corsica, Piemonte, Liguria,
# Toscana, Emilia, Alto/Medio Tirreno, Sardegna Nord, Lazio)
DOMAIN_LAT_MIN = 40.50
DOMAIN_LAT_MAX = 46.20
DOMAIN_LON_MIN = 6.50
DOMAIN_LON_MAX = 14.50
GRID_STEP_DEG = 0.03  # ~3.3 km N-S, ~2.4 km E-W -> griglia ~191 x 267

# Radar-DPC v2 API & proiezione Transverse Mercator WGS84
DPC_BASE_URL = "https://radar-api.protezionecivile.it"
DPC_HEADERS = {
    "origin": "https://radar.protezionecivile.it",
    "referer": "https://radar.protezionecivile.it/",
    "content-type": "application/json",
    "user-agent": "Mozilla/5.0 (FrontTrackerProto/0.1)",
}
DPC_TM_LAT0 = 42.0
DPC_TM_LON0 = 12.5
DPC_TM_K0 = 1.0
DPC_TM_X0 = -600000.0
DPC_TM_Y0 = 650000.0
DPC_TM_DX = 1000.0
DPC_TM_DY = -1000.0
DPC_NODATA_OUT = -9999.0
DPC_NODATA_CLEAR = -9998.0

# EUMETSAT EUMETView WMS 1.3.0
EUMETVIEW_WMS_URL = "https://view.eumetsat.int/geoserver/wms"
EUMETVIEW_LAYERS = {
    "ir108": "msg_fes:ir108",
    "clm": "msg_fes:clm",
}

# AviationWeather METAR API (stazioni strategiche sopravvento e su Toscana)
METAR_API_URL = "https://aviationweather.gov/api/data/metar"
METAR_STATIONS = [
    # Provenza / Costa Azzurra / Corsica (corridoio sopravvento W/NW/SW)
    "LFML", "LFTH", "LFMN", "LFKB", "LFKC", "LFKJ", "LFKF",
    # Piemonte / Liguria / Lombardia
    "LIMF", "LIMG", "LIMJ", "LIMC", "LIML", "LIME",
    # Emilia / Veneto / Adriatico Nord
    "LIMP", "LIPE", "LIPX", "LIPZ", "LIPR",
    # Toscana / Tirreno / Sardegna / Lazio
    "LIRP", "LIRQ", "LIRJ", "LIRS", "LIEO", "LIEA", "LIRF", "LIRE",
]

# Anello Interno Mesoscala (MeteoNetwork + CFR Toscana + LaMMA Vada/Sesto)
# Coordinate esatte e ruoli fisici sul corridoio costiero toscano (passo 15 min)
MESOSCALE_SENTINELS = {
    "3950":        {"name": "Vada (LaMMA)",         "source": "lamma",        "lat": 43.350, "lon": 10.450, "role": "Target Costa"},
    "2395":        {"name": "Sesto Fiorentino",     "source": "lamma",        "lat": 43.819, "lon": 11.201, "role": "Entroterra NE"},
    "tsc201":      {"name": "Isola di Capraia",     "source": "meteonetwork", "lat": 43.048, "lon":  9.839, "role": "Mare Aperto WSW"},
    "tsc265":      {"name": "Livorno Calignaia",    "source": "meteonetwork", "lat": 43.475, "lon": 10.340, "role": "Costa NNW"},
    "tsc275":      {"name": "Rosignano Solvay",     "source": "meteonetwork", "lat": 43.393, "lon": 10.440, "role": "Costa Locale"},
    "tsc026":      {"name": "Ponsacco Valdera",     "source": "meteonetwork", "lat": 43.622, "lon": 10.630, "role": "Polo Termico"},
    "TOS11000107": {"name": "Gorgona (CFR)",        "source": "cfr",          "lat": 43.428, "lon":  9.895, "role": "Mare Aperto WNW"},
    "TOS03001665": {"name": "Volterra (CFR)",       "source": "cfr",          "lat": 43.401, "lon": 10.861, "role": "Collina 500m E"},
    "TOS11000002": {"name": "Cecina (CFR)",         "source": "cfr",          "lat": 43.314, "lon": 10.525, "role": "Entroterra E"},
    "TOS03002016": {"name": "Castellina M.ma",      "source": "cfr",          "lat": 43.412, "lon": 10.576, "role": "Collina ENE"},
    "TOS11000010": {"name": "Santermo (CFR)",       "source": "cfr",          "lat": 43.545, "lon": 10.640, "role": "Valico NNE"},
    "TOS01002131": {"name": "Montecatini V.C.",     "source": "cfr",          "lat": 43.393, "lon": 10.749, "role": "Val di Cecina"},
}

# Mapping compatibile con le 4 chiavi v6.1 (gorg/volt/mont/cec) + 2 estensioni mesoscala
CFR_UNIFIED_KEYS = {
    "gorg": "TOS11000107",
    "volt": "TOS03001665",
    "mont": "TOS01002131",
    "cec":  "TOS11000002",
    "cast": "TOS03002016",
    "sant": "TOS11000010",
}

# Regioni MeteoNetwork per fetch bulk opzionale (se METEONETWORK_TOKEN abilita endpoint bulk)
MNW_API_BASE = "https://api.meteonetwork.it/v3"
MNW_BULK_REGIONS = ["TOS", "LIG"]

# Esri World Gray Basemap (Web Mercator, {z}/{y}/{x})
ESRI_DARK_BASE = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
ESRI_DARK_REF = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
ESRI_LIGHT_BASE = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}"
ESRI_LIGHT_REF = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}"

# Parametri espliciti di rilevamento e dinamica frontale (cadenza nativa 15 min)
FRONT_PARAMS = {
    "cadence_min": 15,
    # Passi temporali analizzati rispetto a t0 (minuti indietro, multipli esatti di 15m)
    "history_offsets_min": [60, 45, 30, 15, 0],
    # Griglia compatta campo vettoriale Optical Flow per animazione particellare 60 FPS
    "flow_grid_rows": 24,
    "flow_grid_cols": 34,
    # Smoothing Gaussiano (pixel di griglia ~2.8 km) per filtrare celle isolate
    "radar_smooth_sigma_px": 2.4,
    "ir_smooth_sigma_px": 2.0,
    "temp_smooth_sigma_px": 5.0,
    # Soglie banda precipitativa frontale (VMI dBZ su campo smussato)
    "vmi_band_thresh_dbz": 12.0,
    "vmi_core_thresh_dbz": 24.0,
    "min_radar_band_area_km2": 500.0,
    # Soglie bordo nuvoloso frontale / cime fredde (msg_fes:ir108 0..255 invertito)
    "ir_cold_band_thresh": 140.0,
    "ir_deep_conv_thresh": 185.0,
    "min_ir_band_area_km2": 4500.0,
    # Soglia gradiente termico al suolo (DPC TEMP)
    "temp_grad_thresh_c_per_100km": 3.0,
    # Soglie segnali frontali su METAR (finestra 3h) e Sentinelle 15m (finestra 1h)
    "metar_dp3h_drop_hpa": -1.5,
    "metar_dp3h_rise_hpa": 1.5,
    "metar_wind_shift_deg": 35.0,
    "metar_min_wind_kn": 6.0,
    "sentinel_wind_shift_deg": 35.0,
    "sentinel_dp1h_drop_hpa": -0.7,
    # Limiti fisici velocità avanzamento fronte (km/h)
    "min_front_speed_kmh": 3.0,
    "max_front_speed_kmh": 110.0,
}

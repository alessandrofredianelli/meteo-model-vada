"""
Configurazione Esplicita T04b — Specialista Vento R2 (Fronte / Perturbato)
==========================================================================
Tutte le assunzioni, sorgenti, feature fisiche frontali, pesi di training,
fold CV 2025, iperparametri e parametri dell'hook di time-warping T04 sono
dichiarati esplicitamente qui (GEMINI.md Regola 4: Divieto di Decisioni Silenziose).

Vincoli operativi:
- Fuso orario: sempre Ora Solare Italiana (`Etc/GMT-1` = UTC+1 fisso, mai CEST).
- Rigore walk-forward: Train + CV bimestrale + calibrazione SOLO sul `2025`;
  test 100% blind sul `2026` (inclusi `2026-10-08` e `2026-12-31`).
- Isolamento produzione: nessuna modifica a `src/` o `cloud_run_v61/`.
"""
from __future__ import annotations

import os
from datetime import timedelta, timezone

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_LAKE_DIR = os.path.join(BASE_DIR, "data_lake")
LIVE_DATA_DIR = os.path.join(BASE_DIR, "data", "live")
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(MODULE_DIR, "output")

TZ_SOLARE_STR = "Etc/GMT-1"
TZ_SOLARE = timezone(timedelta(hours=1))

MS_TO_KN = 1.9438444924406
KMH_TO_KN = 1.0 / 1.852

# Finestra diurna operativa allineata a Unified v6.1 (08:00..20:00) e Layer 0 (06:00..20:00)
HOURS_CURVE = list(range(8, 21))       # 13 nodi orari (parita esatta con Unified v6.1)
DAYTIME_HOURS = list(range(6, 21))     # 15 nodi orari (06:00..20:00, W2..W6)

# Checkpoint operativi (identici a T03 / T05 / T06 / Unified v6.1)
CHECKPOINTS: dict[str, dict] = {
    "T_2200": {"label": "22:00 D-1 (Solo NWP)", "cutoff_h": None, "has_obs": False},
    "T_0700": {"label": "07:00 Solare",         "cutoff_h": 7.0,  "has_obs": True},
    "T_0830": {"label": "08:30 Solare",         "cutoff_h": 8.5,  "has_obs": True},
    "T_1100": {"label": "11:00 Solare",         "cutoff_h": 11.0, "has_obs": True},
}

# Orizzonti nowcast rolling orari (+1h, +2h, +3h) allineati a T04 e T06
NOWCAST_HORIZONS_H = [1, 2, 3]

# CV cronologica a 6 blocchi bimestrali strettamente sul 2025 (zero leakage sul 2026)
OOF_CV_2025_FOLDS: list[tuple[int, int]] = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
]

# ---------------------------------------------------------------------------
# Ancora Fisica Multi-NWP (NaN-aware, con fallback calibrated ICON-EU)
# ---------------------------------------------------------------------------
# Su regime R2 frontale i modelli mesoscala ad alta risoluzione (AROME 2.5, ICON-2I)
# catturano meglio la struttura costiera, mentre ICON-EU sottostima il vento 10m
# a Vada per rugosita terra/mare della cella 7 km (~1.25x in regimi perturbati).
ANCHOR_WEIGHTS = {
    "ar25": 0.48,
    "icon2i": 0.37,
    "iconeu": 0.15,
}
ICONEU_WS_SCALE = 1.25
ICONEU_WG_SCALE = 1.10

# Pavimento fisico raffiche (invariante rigoroso: wg >= ws + 0.5 kn)
GUST_MIN_SPREAD_KN = 0.5

# ---------------------------------------------------------------------------
# Pesatura Pool di Training 2025 (focus R2 + transizioni frontali pre/post)
# ---------------------------------------------------------------------------
# Motivazione: includere tutto il 2025 con peso alto su R2 e medio sulle finestre
# immediatamente adiacenti (prefrontale / post-frontale) evita overfitting su
# pochi campioni R2 (~1.300 ore) e garantisce transizioni morbide ai bordi del fronte.
TRAIN_SAMPLE_WEIGHTS = {
    "r2_core": 5.0,          # finestra etichettata R2
    "r2_adjacent": 2.0,      # finestra immediatamente prima o dopo R2 (pre/post-frontale)
    "perturbed_soft": 1.0,   # non-R2 ma con precipitazione NW-Med >= 1.0 mm o |dp3h| >= 1.2 hPa
    "background": 0.25,      # resto del 2025 (regolarizzazione fisica)
}

# Iperparametri compatti HistGradientBoosting (Cloud Run 1Gi friendly, zero dipendenze extra)
HGBR_WS_L1_PARAMS = dict(
    loss="absolute_error",
    max_iter=260,
    max_depth=4,
    max_leaf_nodes=19,
    min_samples_leaf=22,
    learning_rate=0.04,
    l2_regularization=2.5,
    random_state=42,
)
HGBR_WS_L2_PARAMS = dict(
    loss="squared_error",
    max_iter=240,
    max_depth=4,
    max_leaf_nodes=19,
    min_samples_leaf=22,
    learning_rate=0.04,
    l2_regularization=3.0,
    random_state=43,
)
HGBR_UV_PARAMS = dict(
    loss="squared_error",
    max_iter=220,
    max_depth=4,
    max_leaf_nodes=17,
    min_samples_leaf=24,
    learning_rate=0.04,
    l2_regularization=3.0,
    random_state=44,
)
HGBR_GUST_PARAMS = dict(
    loss="absolute_error",
    max_iter=220,
    max_depth=4,
    max_leaf_nodes=17,
    min_samples_leaf=24,
    learning_rate=0.04,
    l2_regularization=3.0,
    random_state=45,
)

# Bande Split-Conformal heteroscedastiche (calibrate su 2025 OOF R2)
CONFORMAL_LEVELS = (0.50, 0.80)
CONFORMAL_MIN_SIGMA_KN = 0.85

# ---------------------------------------------------------------------------
# Parametri Espliciti per Valutazione Timing Rotazione Frontale (R2)
# ---------------------------------------------------------------------------
ROTATION_EVAL_PARAMS = {
    # Un evento di rotazione frontale R2 richiede uno shift osservato >= 45 deg
    # su finestra <= 3h con vento >= 8 kn prima o dopo la rotazione.
    "min_shift_deg": 45.0,
    "min_wind_kn": 8.0,
    "max_match_window_h": 4,     # finestra di ricerca ±4h intorno all'ora di shift osservata
    "model_shift_detect_deg": 30.0,
}

# ---------------------------------------------------------------------------
# Parametri Hook Live Time-Warping T04 (quando Radar+Sat sono attivi)
# ---------------------------------------------------------------------------
T04_WARP_PARAMS = {
    # Limite fisico massimo dello shift temporale applicato alle serie NWP (minuti)
    "max_abs_dt_min": 150.0,
    # Fattore di smorzamento dello shift temporale (1.0 = shift pieno T04)
    "dt_damping": 1.0,
    # Decadimento del trust_weight_m verso pesi base oltre +3h (in ore)
    "warp_horizon_decay_h": 4.0,
}

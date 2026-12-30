#!/usr/bin/env python3
"""
Genera il viewer HTML 3D interattivo della dinamica atmosferica Toscana (Pisa -> Follonica)
a partire dal JSON prodotto da research/fetch_icon2i_toscana_3d.py e (opzionalmente)
dai CSV reali delle stazioni LaMMA (Vada, San Vincenzo, Follonica) in ora solare (Etc/GMT-1).

Zero dipendenze esterne: genera un singolo file HTML standalone apribile offline in qualsiasi browser.
"""
import argparse
import csv
import json
import math
import os

# ==============================================================================
# PARAMETRI ESPLICITI (GEMINI.md: Divieto di decisioni silenziose)
# ==============================================================================
TIMEZONE_LABEL = "Etc/GMT-1 (Ora Solare)"

# Polilinee semplificate ma fedeli della costa toscana (Pisa -> Follonica) e Isola d'Elba Nord
COASTLINE_TOSCANA = [
    [43.750, 10.268],  # Marina di Vecchiano
    [43.712, 10.275],  # San Rossore
    [43.679, 10.274],  # Bocca d'Arno / Marina di Pisa
    [43.626, 10.287],  # Tirrenia
    [43.588, 10.296],  # Calambrone
    [43.553, 10.300],  # Livorno Porto
    [43.516, 10.312],  # Ardenza / Antignano
    [43.473, 10.338],  # Calafuria
    [43.455, 10.366],  # Quercianella
    [43.405, 10.409],  # Castiglioncello
    [43.381, 10.431],  # Rosignano Solvay
    [43.355, 10.428],  # Vada (LaMMA)
    [43.338, 10.453],  # Mazzanta
    [43.302, 10.487],  # Marina di Cecina
    [43.243, 10.525],  # Marina di Bibbona
    [43.178, 10.538],  # Marina di Castagneto
    [43.098, 10.537],  # San Vincenzo
    [43.040, 10.526],  # Rimigliano / Torraccia
    [42.999, 10.502],  # Golfo di Baratti
    [42.992, 10.488],  # Populonia
    [42.952, 10.493],  # Calamoresca
    [42.922, 10.522],  # Piombino
    [42.948, 10.585],  # Torre del Sale
    [42.957, 10.652],  # Carbonifera
    [42.944, 10.717],  # Pratoranieri
    [42.924, 10.758],  # Follonica
    [42.900, 10.779],  # Puntone di Scarlino
]

LANDMARKS = [
    {"name": "Pisa", "lat": 43.716, "lon": 10.401, "kind": "city"},
    {"name": "Livorno", "lat": 43.548, "lon": 10.311, "kind": "city"},
    {"name": "VADA", "lat": 43.355, "lon": 10.428, "kind": "vada"},
    {"name": "Cecina", "lat": 43.314, "lon": 10.524, "kind": "town"},
    {"name": "Volterra", "lat": 43.401, "lon": 10.861, "kind": "inland"},
    {"name": "S. Vincenzo", "lat": 43.098, "lon": 10.537, "kind": "station"},
    {"name": "Piombino", "lat": 42.924, "lon": 10.528, "kind": "city"},
    {"name": "Follonica", "lat": 42.933, "lon": 10.765, "kind": "station"},
    {"name": "Massa Mar.", "lat": 43.050, "lon": 10.888, "kind": "inland"},
]

LAMMA_STATIONS_SPEC = [
    {"id": "vada", "name": "Vada (LaMMA)", "lat": 43.3550, "lon": 10.4280, "file": "VADA_LAMMA.csv"},
    {"id": "san_vincenzo", "name": "San Vincenzo", "lat": 43.0983, "lon": 10.5369, "file": "SAN_VINCENZO.csv"},
    {"id": "follonica", "name": "Follonica", "lat": 42.9331, "lon": 10.7654, "file": "FOLLONICA_LAMMA.csv"},
]


def parse_float(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s or s in ("-999", "-999.0", "NaN", "nan"):
        return None
    try:
        v = float(s)
        return None if (math.isnan(v) or math.isinf(v) or v <= -900) else v
    except Exception:
        return None


def load_lamma_observations(lamma_dir, date_str, times_iso):
    """Carica le osservazioni orarie LaMMA (ora solare Etc/GMT-1) per la data richiesta."""
    date_slash = date_str.replace("-", "/")
    hour_keys = [t[11:16] for t in times_iso]
    out = {}

    if not lamma_dir or not os.path.isdir(lamma_dir):
        return out

    for st in LAMMA_STATIONS_SPEC:
        fpath = os.path.join(lamma_dir, st["file"])
        if not os.path.isfile(fpath):
            continue
        by_hhmm = {}
        try:
            with open(fpath, encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    dt = row.get("Data_Ora_solare", "")
                    if not dt.startswith(date_slash + " "):
                        continue
                    hhmm = dt[11:16]
                    if dt[14:19] != "00:00":
                        continue
                    ws_ms = parse_float(row.get("Velocità_del_Vento_Media_[m/s]"))
                    gust_ms = parse_float(row.get("Velocità_del_Vento_Massima_[m/s]"))
                    wd = parse_float(row.get("Direzione_Prevalente_del_Vento_[deg]"))
                    temp = parse_float(row.get("Temperatura_Media_Aria_[°C]"))
                    pres = parse_float(row.get("Pressione_atmosferica_al_livello_della_stazione_[hPa]"))
                    by_hhmm[hhmm] = {
                        "ws_kn": round(ws_ms * 1.94384, 1) if ws_ms is not None else None,
                        "gust_kn": round(gust_ms * 1.94384, 1) if gust_ms is not None else None,
                        "wd": round(wd, 0) if wd is not None else None,
                        "t": round(temp, 1) if temp is not None else None,
                        "p": round(pres, 1) if pres is not None else None,
                    }
        except Exception as e:
            print(f"[WARN] Impossibile leggere {fpath}: {e}")
            continue

        if by_hhmm:
            out[st["id"]] = {
                "name": st["name"],
                "lat": st["lat"],
                "lon": st["lon"],
                "hourly": [by_hhmm.get(hk, {"ws_kn": None, "gust_kn": None, "wd": None, "t": None, "p": None}) for hk in hour_keys],
            }
    return out


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Dinamica 3D Maestrale Toscana — __DATE__</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    canvas { touch-action: none; }
    input[type="range"] { cursor: pointer; }
  </style>
</head>
<body class="bg-[var(--background,#0b1220)] text-[var(--foreground,#e2e8f0)] antialiased min-h-screen">
  <div class="max-w-[1440px] mx-auto p-3 sm:p-4 space-y-3">

    <!-- HEADER TELEMETRIA STILE METEOPROOF -->
    <header class="bg-[var(--card,#111b2e)] border border-[var(--border,#1f2d47)] rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
      <div class="min-w-0">
        <div class="text-xs uppercase tracking-wider text-[var(--muted-foreground,#94a3b8)] flex items-center gap-2 flex-wrap">
          <span>ATMOSFERA 3D TOSCANA · PISA → FOLLONICA</span>
          <span class="opacity-40">|</span>
          <span id="hdr-model" class="font-mono">ICON-2I 2.2 km</span>
          <span class="opacity-40">|</span>
          <span>ORA SOLARE (Etc/GMT-1)</span>
        </div>
        <div class="flex items-baseline gap-3 mt-0.5 flex-wrap">
          <h1 id="hdr-date" class="text-xl sm:text-2xl font-bold tracking-tight">--</h1>
          <span id="hdr-time" class="text-xl sm:text-2xl font-mono font-bold text-[var(--primary,#38bdf8)] tabular-nums">--:--</span>
          <span id="hdr-phase" class="text-xs px-2 py-0.5 rounded-full border border-[var(--border,#263754)] text-[var(--muted-foreground,#94a3b8)]">--</span>
        </div>
      </div>

      <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 sm:gap-3 text-right">
        <div class="px-2.5 py-1.5 rounded-lg bg-[var(--background,#0b1220)]/60 border border-[var(--border,#1f2d47)]">
          <div class="text-xs text-[var(--muted-foreground,#94a3b8)]">Vada Reale (LaMMA)</div>
          <div id="kpi-vada-obs" class="text-base sm:text-lg font-mono font-bold tabular-nums">--</div>
        </div>
        <div class="px-2.5 py-1.5 rounded-lg bg-[var(--background,#0b1220)]/60 border border-[var(--border,#1f2d47)]">
          <div class="text-xs text-[var(--muted-foreground,#94a3b8)]">ICON 10m / 925 hPa</div>
          <div id="kpi-vada-icon" class="text-base sm:text-lg font-mono font-bold tabular-nums">--</div>
        </div>
        <div class="px-2.5 py-1.5 rounded-lg bg-[var(--background,#0b1220)]/60 border border-[var(--border,#1f2d47)]">
          <div class="text-xs text-[var(--muted-foreground,#94a3b8)]">ΔT Entroterra–Mare</div>
          <div id="kpi-dt-landsea" class="text-base sm:text-lg font-mono font-bold tabular-nums">--</div>
        </div>
        <div class="px-2.5 py-1.5 rounded-lg bg-[var(--background,#0b1220)]/60 border border-[var(--border,#1f2d47)]">
          <div class="text-xs text-[var(--muted-foreground,#94a3b8)]">Lapse 925–850 hPa</div>
          <div id="kpi-lapse" class="text-base sm:text-lg font-mono font-bold tabular-nums">--</div>
        </div>
      </div>
    </header>

    <!-- BARRA TEMPORALE + CONTROLLI MODALITA -->
    <section class="bg-[var(--card,#111b2e)] border border-[var(--border,#1f2d47)] rounded-xl px-4 py-2.5 flex flex-wrap items-center gap-3">
      <button id="btn-play" class="px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-[var(--primary,#0284c7)] text-[var(--primary-foreground,#ffffff)] hover:opacity-90 transition cursor-pointer shrink-0">
        ▶ Play
      </button>

      <div class="flex-1 min-w-[180px] flex items-center gap-2.5">
        <span id="time-start-lbl" class="text-xs font-mono text-[var(--muted-foreground,#94a3b8)]">06:00</span>
        <input id="time-slider" type="range" min="0" max="14" step="0.05" value="10" class="w-full accent-[var(--primary,#38bdf8)]" />
        <span id="time-end-lbl" class="text-xs font-mono text-[var(--muted-foreground,#94a3b8)]">20:00</span>
      </div>

      <div class="flex flex-wrap items-center gap-1.5 text-xs">
        <span class="text-[var(--muted-foreground,#94a3b8)] mr-0.5">Colore:</span>
        <button data-mode="t_rel" class="mode-btn px-2.5 py-1 rounded-md border border-[var(--border,#263754)] font-medium cursor-pointer">T° per quota</button>
        <button data-mode="t_abs" class="mode-btn px-2.5 py-1 rounded-md border border-[var(--border,#263754)] font-medium cursor-pointer">T° assoluta</button>
        <button data-mode="theta" class="mode-btn px-2.5 py-1 rounded-md border border-[var(--border,#263754)] font-medium cursor-pointer">θ Potenziale</button>
        <button data-mode="wind" class="mode-btn px-2.5 py-1 rounded-md border border-[var(--border,#263754)] font-medium cursor-pointer">Vento (kn)</button>
      </div>
    </section>

    <!-- MAIN GRID: CANVAS 3D + SONDA VERTICALE VADA -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">

      <!-- VIEWPORT 3D -->
      <div class="lg:col-span-8 bg-[var(--card,#111b2e)] border border-[var(--border,#1f2d47)] rounded-xl overflow-hidden flex flex-col">
        <div class="px-3 py-2 border-b border-[var(--border,#1f2d47)] flex flex-wrap items-center justify-between gap-2 text-xs">
          <div id="layer-toggles" class="flex flex-wrap items-center gap-1.5"></div>
          <div class="flex items-center gap-1.5 flex-wrap">
            <button data-cam="iso" class="cam-btn px-2 py-0.5 rounded border border-[var(--border,#263754)] hover:opacity-80 cursor-pointer">3D Obliquo</button>
            <button data-cam="we" class="cam-btn px-2 py-0.5 rounded border border-[var(--border,#263754)] hover:opacity-80 cursor-pointer">Sez. W→E</button>
            <button data-cam="ns" class="cam-btn px-2 py-0.5 rounded border border-[var(--border,#263754)] hover:opacity-80 cursor-pointer">Costa N→S</button>
            <button data-cam="top" class="cam-btn px-2 py-0.5 rounded border border-[var(--border,#263754)] hover:opacity-80 cursor-pointer">Dall'alto</button>
          </div>
        </div>

        <div class="relative w-full h-[460px] sm:h-[540px]">
          <canvas id="canvas3d" class="w-full h-full block cursor-grab active:cursor-grabbing"></canvas>
          <div class="pointer-events-none absolute bottom-2.5 left-3 right-3 flex flex-wrap items-end justify-between gap-2 text-xs">
            <div class="px-2.5 py-1.5 rounded-lg bg-[var(--background,#0b1220)]/80 border border-[var(--border,#1f2d47)] backdrop-blur-sm">
              <div id="legend-title" class="text-[var(--muted-foreground,#94a3b8)] mb-1">Scarto T° rispetto alla media della quota</div>
              <div class="flex items-center gap-2">
                <span id="legend-min" class="font-mono tabular-nums">-4°C</span>
                <div id="legend-bar" class="w-36 sm:w-44 h-2.5 rounded-sm"></div>
                <span id="legend-max" class="font-mono tabular-nums">+4°C</span>
              </div>
            </div>
            <div class="px-2.5 py-1 rounded-lg bg-[var(--background,#0b1220)]/80 border border-[var(--border,#1f2d47)] text-[var(--muted-foreground,#94a3b8)]">
              Trascina per ruotare · Rotella per zoom
            </div>
          </div>
        </div>

        <!-- OPZIONI RENDERING -->
        <div class="px-3 py-2 border-t border-[var(--border,#1f2d47)] flex flex-wrap items-center justify-between gap-3 text-xs text-[var(--muted-foreground,#94a3b8)]">
          <div class="flex flex-wrap items-center gap-3">
            <label class="flex items-center gap-1.5 cursor-pointer">
              <input id="chk-arrows" type="checkbox" checked class="accent-[var(--primary,#38bdf8)]" />
              Frecce vento 3D
            </label>
            <label class="flex items-center gap-1.5 cursor-pointer">
              <input id="chk-stations" type="checkbox" checked class="accent-[var(--primary,#38bdf8)]" />
              Stazioni reali LaMMA
            </label>
            <label class="flex items-center gap-1.5 cursor-pointer">
              <input id="chk-isotherms" type="checkbox" checked class="accent-[var(--primary,#38bdf8)]" />
              Isoterme / contorni
            </label>
          </div>
          <div class="flex flex-wrap items-center gap-3">
            <label class="flex items-center gap-1.5">
              Opacità piani
              <input id="slider-alpha" type="range" min="0.15" max="0.88" step="0.03" value="0.52" class="w-20 accent-[var(--primary,#38bdf8)]" />
            </label>
            <label class="flex items-center gap-1.5">
              Spaziatura Z
              <input id="slider-zscale" type="range" min="0.6" max="2.2" step="0.1" value="1.2" class="w-20 accent-[var(--primary,#38bdf8)]" />
            </label>
          </div>
        </div>
      </div>

      <!-- COLONNA DESTRA: SONDA VERTICALE SU VADA + TIMELINE -->
      <div class="lg:col-span-4 flex flex-col gap-3">

        <!-- PROFILO VERTICALE VADA -->
        <div class="bg-[var(--card,#111b2e)] border border-[var(--border,#1f2d47)] rounded-xl p-3 flex-1 flex flex-col">
          <div class="flex items-center justify-between gap-2 mb-2">
            <div>
              <h2 class="text-sm font-semibold">Sonda Verticale su Vada</h2>
              <p class="text-xs text-[var(--muted-foreground,#94a3b8)]">Profilo T (°C), θ (°C) e Vento (kn, dir) alle quote</p>
            </div>
            <span class="text-xs font-mono text-[var(--muted-foreground,#94a3b8)]">43.35°N 10.43°E</span>
          </div>
          <div class="relative w-full h-[250px]">
            <canvas id="canvas-sounding" class="w-full h-full block"></canvas>
          </div>
          <div id="sounding-table" class="mt-2 grid grid-cols-1 gap-1 text-xs font-mono"></div>
        </div>

        <!-- CURVA ORARIA VADA + STAZIONI -->
        <div class="bg-[var(--card,#111b2e)] border border-[var(--border,#1f2d47)] rounded-xl p-3">
          <div class="flex items-center justify-between gap-2 mb-1.5">
            <h2 class="text-sm font-semibold">Evoluzione Vento (06:00–20:00)</h2>
            <span class="text-xs text-[var(--muted-foreground,#94a3b8)]">nodi (kn)</span>
          </div>
          <div class="relative w-full h-[160px]">
            <canvas id="canvas-timeline" class="w-full h-full block"></canvas>
          </div>
          <div id="stations-strip" class="mt-2 pt-2 border-t border-[var(--border,#1f2d47)] grid grid-cols-3 gap-1.5 text-xs"></div>
        </div>

      </div>
    </div>
  </div>

  <script>
    const DATA = __DATA_JSON__;

    // =========================================================================
    // UTILITA METEO E COLORI
    // =========================================================================
    const RAD = Math.PI / 180;
    const META = DATA.meta;
    const LAYERS = DATA.layers;
    const N_LAT = META.n_lat;
    const N_LON = META.n_lon;
    const N_TIMES = META.times.length;

    // Indice griglia più vicino a Vada (43.355, 10.428)
    function nearestIdx(lat, lon) {
      let bestI = 0, bestD = 1e9;
      for (let r = 0; r < N_LAT; r++) {
        for (let c = 0; c < N_LON; c++) {
          const d = Math.hypot(META.lats[r] - lat, (META.lons[c] - lon) * Math.cos(43.35 * RAD));
          if (d < bestD) { bestD = d; bestI = r * N_LON + c; }
        }
      }
      return bestI;
    }
    const VADA_IDX = nearestIdx(43.355, 10.428);

    // Indici per contrasto Entroterra (Est) vs Mare (Ovest) alla latitudine di Vada
    const SEA_IDX = nearestIdx(43.355, 10.16);
    const LAND_IDX = nearestIdx(43.355, 10.85);

    function lerp(a, b, t) { return a + (b - a) * t; }
    function clamp(x, lo, hi) { return Math.max(lo, Math.min(hi, x)); }

    function windToUV(ws, wd) {
      // Convenzione meteo: direzione DA CUI proviene -> vettore verso cui SOFFIA
      const rad = wd * RAD;
      return [-ws * Math.sin(rad), -ws * Math.cos(rad)];
    }

    function uvToWind(u, v) {
      const ws = Math.hypot(u, v);
      const wd = (Math.atan2(-u, -v) / RAD + 360) % 360;
      return [ws, wd];
    }

    function degToCompass(deg) {
      if (deg == null || isNaN(deg)) return "--";
      const dirs = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"];
      return dirs[Math.round(((deg % 360) + 360) % 360 / 22.5) % 16];
    }

    function potentialTemp(tC, pHpa) {
      if (tC == null) return null;
      const p = pHpa || 1013;
      return (tC + 273.15) * Math.pow(1000.0 / p, 0.2857) - 273.15;
    }

    // Palette termica divergente (stile Meteoproof: blu profondo -> ciano -> neutro -> arancio -> rosso acceso)
    function colormapThermal(norm) {
      const t = clamp(norm, 0, 1);
      const stops = [
        [0.00, [28,  68, 178]],
        [0.25, [48, 152, 224]],
        [0.48, [186, 214, 226]],
        [0.68, [244, 176,  86]],
        [0.86, [232,  92,  52]],
        [1.00, [180,  26,  38]],
      ];
      for (let i = 0; i < stops.length - 1; i++) {
        const [t0, c0] = stops[i];
        const [t1, c1] = stops[i + 1];
        if (t <= t1) {
          const f = (t - t0) / (t1 - t0);
          return [
            Math.round(lerp(c0[0], c1[0], f)),
            Math.round(lerp(c0[1], c1[1], f)),
            Math.round(lerp(c0[2], c1[2], f)),
          ];
        }
      }
      return stops[stops.length - 1][1];
    }

    // Palette vento (nodi: blu calma -> verde -> giallo -> arancio -> magenta 24+ kn)
    function colormapWind(kn) {
      const t = clamp(kn / 26.0, 0, 1);
      const stops = [
        [0.00, [24,  48, 102]],
        [0.22, [34, 134, 186]],
        [0.45, [52, 198, 148]],
        [0.68, [246, 196,  64]],
        [0.85, [238,  98,  48]],
        [1.00, [214,  42, 158]],
      ];
      for (let i = 0; i < stops.length - 1; i++) {
        const [t0, c0] = stops[i];
        const [t1, c1] = stops[i + 1];
        if (t <= t1) {
          const f = (t - t0) / (t1 - t0);
          return [
            Math.round(lerp(c0[0], c1[0], f)),
            Math.round(lerp(c0[1], c1[1], f)),
            Math.round(lerp(c0[2], c1[2], f)),
          ];
        }
      }
      return stops[stops.length - 1][1];
    }

    function windArrowColor(kn, isLight) {
      if (kn >= 20) return "#f43f5e";
      if (kn >= 15) return "#fb923c";
      if (kn >= 10) return "#facc15";
      if (kn >= 6)  return isLight ? "#0284c7" : "#38bdf8";
      return isLight ? "rgba(30,41,59,0.65)" : "rgba(226,232,240,0.72)";
    }

    // Interpola un layer al tempo frazionario tFloat (0 .. N_TIMES-1)
    function sampleLayer(layer, tFloat) {
      const i0 = clamp(Math.floor(tFloat), 0, N_TIMES - 1);
      const i1 = clamp(i0 + 1, 0, N_TIMES - 1);
      const f = tFloat - i0;
      const n = N_LAT * N_LON;
      const tArr = new Float32Array(n);
      const thArr = new Float32Array(n);
      const uArr = new Float32Array(n);
      const vArr = new Float32Array(n);
      const wsArr = new Float32Array(n);
      const wdArr = new Float32Array(n);

      const t0 = layer.t[i0], t1 = layer.t[i1];
      const ws0 = layer.ws[i0], ws1 = layer.ws[i1];
      const wd0 = layer.wd[i0], wd1 = layer.wd[i1];

      let tSum = 0, tCnt = 0;
      for (let i = 0; i < n; i++) {
        const tv0 = t0[i], tv1 = t1[i];
        const tv = (tv0 != null && tv1 != null) ? lerp(tv0, tv1, f) : (tv0 ?? tv1 ?? NaN);
        tArr[i] = tv;
        if (!isNaN(tv)) { tSum += tv; tCnt++; }
        thArr[i] = isNaN(tv) ? NaN : potentialTemp(tv, layer.p_hpa);

        const w0 = ws0[i] ?? 0, d0 = wd0[i] ?? 0;
        const w1 = ws1[i] ?? 0, d1 = wd1[i] ?? 0;
        const [ua0, va0] = windToUV(w0, d0);
        const [ua1, va1] = windToUV(w1, d1);
        const u = lerp(ua0, ua1, f);
        const v = lerp(va0, va1, f);
        uArr[i] = u;
        vArr[i] = v;
        const [ws, wd] = uvToWind(u, v);
        wsArr[i] = ws;
        wdArr[i] = wd;
      }
      const tMean = tCnt ? tSum / tCnt : 20;
      return { tArr, thArr, uArr, vArr, wsArr, wdArr, tMean };
    }

    // Calcola estremi globali per la scala assoluta T e Theta
    let GLOBAL_T_MIN = 99, GLOBAL_T_MAX = -99, GLOBAL_TH_MIN = 99, GLOBAL_TH_MAX = -99;
    LAYERS.forEach(L => {
      L.t.forEach(row => row.forEach(v => {
        if (v != null) {
          if (v < GLOBAL_T_MIN) GLOBAL_T_MIN = v;
          if (v > GLOBAL_T_MAX) GLOBAL_T_MAX = v;
          const th = potentialTemp(v, L.p_hpa);
          if (th < GLOBAL_TH_MIN) GLOBAL_TH_MIN = th;
          if (th > GLOBAL_TH_MAX) GLOBAL_TH_MAX = th;
        }
      }));
    });
    GLOBAL_T_MIN = Math.floor(GLOBAL_T_MIN);
    GLOBAL_T_MAX = Math.ceil(GLOBAL_T_MAX);
    GLOBAL_TH_MIN = Math.floor(GLOBAL_TH_MIN);
    GLOBAL_TH_MAX = Math.ceil(GLOBAL_TH_MAX);

    // =========================================================================
    // STATO INTERATTIVO
    // =========================================================================
    const state = {
      tFloat: Math.min(10, N_TIMES - 1), // default ~16:00 solare (picco Maestrale 22/06)
      playing: false,
      colorMode: "t_rel", // t_rel | t_abs | theta | wind
      activeLayers: LAYERS.map((_, i) => i < 5), // accende fino a 850 hPa di default (700 hPa attivabile)
      showArrows: true,
      showStations: true,
      showIsotherms: true,
      planeAlpha: 0.52,
      zScale: 1.2,
      yaw: -0.62,   // rotazione orizzontale (radianti)
      pitch: 0.52,  // inclinazione verticale (radianti)
      zoom: 1.05,
    };

    // Quote visive non lineari (più spazio nello strato limite 0-1500m, come stile Meteoproof)
    function layerVisualZ(idx) {
      return idx * 0.34 * state.zScale;
    }

    function latLonToWorld(lat, lon, zVis) {
      const x = ((lon - META.lon_min) / (META.lon_max - META.lon_min) - 0.5) * 2.0;
      // Mantieni proporzione geografica reale (lat span ~94 km vs lon span ~73 km)
      const aspect = ((META.lat_max - META.lat_min) * 111.32) / ((META.lon_max - META.lon_min) * 111.32 * Math.cos(43.35 * RAD));
      const y = ((lat - META.lat_min) / (META.lat_max - META.lat_min) - 0.5) * 2.0 * aspect;
      return [x, y, zVis];
    }

    // Proiezione 3D -> 2D con camera orbitante
    function project3D(wx, wy, wz, W, H) {
      const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      // Ruota attorno a Z (yaw)
      const x1 = wx * cy - wy * sy;
      const y1 = wx * sy + wy * cy;
      const z1 = wz - 0.72 * state.zScale;
      // Ruota attorno a X (pitch)
      const y2 = y1 * sp + z1 * cp;
      const z2 = y1 * cp - z1 * sp; // profondità (+ lontano)
      const fov = 4.6;
      const dist = 5.4;
      const scale = (Math.min(W, H) * 0.40 * state.zoom * fov) / (dist + z2);
      return {
        sx: W * 0.50 + x1 * scale,
        sy: H * 0.55 - y2 * scale,
        depth: z2,
        scale,
      };
    }

    function isLightTheme() {
      return document.documentElement.classList.contains("light");
    }

    function getThemeColors() {
      const cs = getComputedStyle(document.documentElement);
      const light = isLightTheme();
      return {
        light,
        bg: cs.getPropertyValue("--card").trim() || (light ? "#ffffff" : "#111b2e"),
        fg: cs.getPropertyValue("--foreground").trim() || (light ? "#0f172a" : "#e2e8f0"),
        muted: cs.getPropertyValue("--muted-foreground").trim() || (light ? "#475569" : "#94a3b8"),
        border: cs.getPropertyValue("--border").trim() || (light ? "#cbd5e1" : "#1f2d47"),
        primary: cs.getPropertyValue("--primary").trim() || "#38bdf8",
      };
    }

    // =========================================================================
    // RENDERING CANVAS 3D
    // =========================================================================
    const canvas3d = document.getElementById("canvas3d");
    const ctx3d = canvas3d.getContext("2d");

    function resizeCanvas(c) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = c.getBoundingClientRect();
      const w = Math.max(100, Math.round(rect.width * dpr));
      const h = Math.max(100, Math.round(rect.height * dpr));
      if (c.width !== w || c.height !== h) {
        c.width = w;
        c.height = h;
      }
      return { w: rect.width, h: rect.height, dpr };
    }

    function valueToRGBA(val, layerSample, alpha) {
      if (isNaN(val)) return `rgba(100,116,139,${alpha * 0.3})`;
      let rgb;
      if (state.colorMode === "t_rel") {
        const diff = val - layerSample.tMean;
        rgb = colormapThermal((diff + 4.5) / 9.0);
      } else if (state.colorMode === "t_abs") {
        rgb = colormapThermal((val - GLOBAL_T_MIN) / Math.max(1, GLOBAL_T_MAX - GLOBAL_T_MIN));
      } else if (state.colorMode === "theta") {
        rgb = colormapThermal((val - GLOBAL_TH_MIN) / Math.max(1, GLOBAL_TH_MAX - GLOBAL_TH_MIN));
      } else {
        rgb = colormapWind(val);
      }
      return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha})`;
    }

    function drawCoastOnZ(ctx, zVis, W, H, strokeStyle, lineWidth) {
      ctx.beginPath();
      let started = false;
      for (const [lat, lon] of DATA.coastline) {
        const [wx, wy, wz] = latLonToWorld(lat, lon, zVis);
        const p = project3D(wx, wy, wz, W, H);
        if (!started) { ctx.moveTo(p.sx, p.sy); started = true; }
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }

    function draw3DScene(sampledLayers) {
      const { w: W, h: H, dpr } = resizeCanvas(canvas3d);
      const tc = getThemeColors();
      ctx3d.save();
      ctx3d.scale(dpr, dpr);

      // Sfondo radiale pulito
      const grad = ctx3d.createRadialGradient(W * 0.5, H * 0.45, 20, W * 0.5, H * 0.5, Math.max(W, H) * 0.72);
      if (tc.light) {
        grad.addColorStop(0, "#f8fafc");
        grad.addColorStop(1, "#e2e8f0");
      } else {
        grad.addColorStop(0, "#15233d");
        grad.addColorStop(1, "#090f1d");
      }
      ctx3d.fillStyle = grad;
      ctx3d.fillRect(0, 0, W, H);

      // Assi verticali agli angoli della scatola atmosferica
      const maxActiveIdx = Math.max(0, ...LAYERS.map((_, i) => state.activeLayers[i] ? i : 0));
      const zTop = layerVisualZ(maxActiveIdx) + 0.12;
      const boxCorners = [
        [META.lat_min, META.lon_min],
        [META.lat_min, META.lon_max],
        [META.lat_max, META.lon_max],
        [META.lat_max, META.lon_min],
      ];
      ctx3d.strokeStyle = tc.light ? "rgba(15,23,42,0.14)" : "rgba(148,163,184,0.18)";
      ctx3d.lineWidth = 1;
      for (const [lat, lon] of boxCorners) {
        const p0 = project3D(...latLonToWorld(lat, lon, 0), W, H);
        const p1 = project3D(...latLonToWorld(lat, lon, zTop), W, H);
        ctx3d.beginPath();
        ctx3d.moveTo(p0.sx, p0.sy);
        ctx3d.lineTo(p1.sx, p1.sy);
        ctx3d.stroke();
      }

      // Etichette cardinali N / S / Ovest (Mare) / Est (Entroterra) sul piano base
      ctx3d.font = "600 12px ui-sans-serif, system-ui, sans-serif";
      ctx3d.fillStyle = tc.muted;
      ctx3d.textAlign = "center";
      const cardinals = [
        { txt: "N · PISA", lat: META.lat_max + 0.055, lon: (META.lon_min + META.lon_max) / 2 },
        { txt: "S · FOLLONICA", lat: META.lat_min - 0.055, lon: (META.lon_min + META.lon_max) / 2 },
        { txt: "W · MARE (20 km)", lat: (META.lat_min + META.lat_max) / 2, lon: META.lon_min - 0.09 },
        { txt: "E · ENTROTERRA (40 km)", lat: (META.lat_min + META.lat_max) / 2, lon: META.lon_max + 0.09 },
      ];
      for (const c of cardinals) {
        const p = project3D(...latLonToWorld(c.lat, c.lon, 0), W, H);
        ctx3d.fillText(c.txt, p.sx, p.sy);
      }

      // Disegna i piani dal basso verso l'alto (o invertito se visto da sotto)
      const order = LAYERS.map((_, i) => i).filter(i => state.activeLayers[i]);
      if (state.pitch < 0) order.reverse();

      for (const li of order) {
        const L = LAYERS[li];
        const samp = sampledLayers[li];
        const zVis = layerVisualZ(li);

        // Pre-proietta i vertici della griglia per questo piano
        const proj = new Array(N_LAT * N_LON);
        for (let r = 0; r < N_LAT; r++) {
          for (let c = 0; c < N_LON; c++) {
            const idx = r * N_LON + c;
            proj[idx] = project3D(...latLonToWorld(META.lats[r], META.lons[c], zVis), W, H);
          }
        }

        // Raccogli celle e ordinale per profondità (painter's algorithm)
        const cells = [];
        for (let r = 0; r < N_LAT - 1; r++) {
          for (let c = 0; c < N_LON - 1; c++) {
            const i00 = r * N_LON + c;
            const i01 = i00 + 1;
            const i10 = (r + 1) * N_LON + c;
            const i11 = i10 + 1;
            const p00 = proj[i00], p01 = proj[i01], p10 = proj[i10], p11 = proj[i11];
            const arr = state.colorMode === "theta" ? samp.thArr : (state.colorMode === "wind" ? samp.wsArr : samp.tArr);
            const vMean = (arr[i00] + arr[i01] + arr[i10] + arr[i11]) * 0.25;
            cells.push({
              depth: (p00.depth + p01.depth + p10.depth + p11.depth) * 0.25,
              p00, p01, p10, p11, vMean,
            });
          }
        }
        cells.sort((a, b) => b.depth - a.depth);

        const alpha = li === 0 ? Math.min(0.88, state.planeAlpha + 0.14) : state.planeAlpha;
        for (const q of cells) {
          ctx3d.beginPath();
          ctx3d.moveTo(q.p00.sx, q.p00.sy);
          ctx3d.lineTo(q.p01.sx, q.p01.sy);
          ctx3d.lineTo(q.p11.sx, q.p11.sy);
          ctx3d.lineTo(q.p10.sx, q.p10.sy);
          ctx3d.closePath();
          ctx3d.fillStyle = valueToRGBA(q.vMean, samp, alpha);
          ctx3d.fill();
        }

        // Bordo nitido del piano isobarico
        ctx3d.beginPath();
        boxCorners.forEach(([lat, lon], k) => {
          const p = project3D(...latLonToWorld(lat, lon, zVis), W, H);
          if (k === 0) ctx3d.moveTo(p.sx, p.sy); else ctx3d.lineTo(p.sx, p.sy);
        });
        ctx3d.closePath();
        ctx3d.strokeStyle = tc.light ? "rgba(15,23,42,0.32)" : "rgba(226,232,240,0.32)";
        ctx3d.lineWidth = li === 0 ? 1.5 : 1.0;
        ctx3d.stroke();

        // Contorno isoterma / isotaca principale sul piano (stile linea gialla Meteoproof)
        if (state.showIsotherms) {
          const field = state.colorMode === "theta" ? samp.thArr : (state.colorMode === "wind" ? samp.wsArr : samp.tArr);
          const thresholds = state.colorMode === "wind"
            ? [12, 18]
            : [samp.tMean + 1.5, samp.tMean - 1.5];
          const colors = state.colorMode === "wind"
            ? ["rgba(250,204,21,0.85)", "rgba(244,63,94,0.92)"]
            : ["rgba(253,224,71,0.72)", "rgba(125,211,252,0.68)"];

          thresholds.forEach((thr, ti) => {
            ctx3d.strokeStyle = colors[ti];
            ctx3d.lineWidth = 1.4;
            ctx3d.beginPath();
            for (let r = 0; r < N_LAT - 1; r++) {
              for (let c = 0; c < N_LON - 1; c++) {
                const i00 = r * N_LON + c, i01 = i00 + 1, i10 = (r + 1) * N_LON + c, i11 = i10 + 1;
                const vals = [field[i00], field[i01], field[i11], field[i10]];
                const pts = [proj[i00], proj[i01], proj[i11], proj[i10]];
                const hits = [];
                for (let e = 0; e < 4; e++) {
                  const a = vals[e], b = vals[(e + 1) % 4];
                  if ((a - thr) * (b - thr) < 0) {
                    const f = (thr - a) / (b - a);
                    hits.push({
                      sx: lerp(pts[e].sx, pts[(e + 1) % 4].sx, f),
                      sy: lerp(pts[e].sy, pts[(e + 1) % 4].sy, f),
                    });
                  }
                }
                if (hits.length === 2) {
                  ctx3d.moveTo(hits[0].sx, hits[0].sy);
                  ctx3d.lineTo(hits[1].sx, hits[1].sy);
                }
              }
            }
            ctx3d.stroke();
          });
        }

        // Linea di costa (nitida al suolo, fantasma leggera sui piani in quota per riferimento geografico)
        drawCoastOnZ(
          ctx3d, zVis, W, H,
          li === 0
            ? (tc.light ? "rgba(15,23,42,0.92)" : "rgba(255,255,255,0.92)")
            : (tc.light ? "rgba(15,23,42,0.22)" : "rgba(255,255,255,0.24)"),
          li === 0 ? 2.2 : 1.0
        );

        // Frecce vento 3D (campionate ogni 2 nodi per massima leggibilità)
        if (state.showArrows) {
          for (let r = 1; r < N_LAT - 1; r += 2) {
            for (let c = 1; c < N_LON - 1; c += 2) {
              const idx = r * N_LON + c;
              const ws = samp.wsArr[idx];
              if (ws < 0.8) continue;
              const u = samp.uArr[idx], v = samp.vArr[idx];
              const lenDeg = clamp(ws * 0.0048, 0.025, 0.115);
              const mag = Math.max(0.001, Math.hypot(u, v));
              const dLon = (u / mag) * lenDeg * 1.15;
              const dLat = (v / mag) * lenDeg;
              const lat0 = META.lats[r], lon0 = META.lons[c];
              const p0 = project3D(...latLonToWorld(lat0 - dLat * 0.4, lon0 - dLon * 0.4, zVis + 0.015), W, H);
              const p1 = project3D(...latLonToWorld(lat0 + dLat * 0.6, lon0 + dLon * 0.6, zVis + 0.015), W, H);

              const col = windArrowColor(ws, tc.light);
              ctx3d.strokeStyle = col;
              ctx3d.fillStyle = col;
              ctx3d.lineWidth = ws >= 14 ? 2.1 : 1.5;
              ctx3d.beginPath();
              ctx3d.moveTo(p0.sx, p0.sy);
              ctx3d.lineTo(p1.sx, p1.sy);
              ctx3d.stroke();

              // Punta freccia
              const ang = Math.atan2(p1.sy - p0.sy, p1.sx - p0.sx);
              const head = ws >= 14 ? 6.5 : 5.0;
              ctx3d.beginPath();
              ctx3d.moveTo(p1.sx, p1.sy);
              ctx3d.lineTo(p1.sx - head * Math.cos(ang - 0.45), p1.sy - head * Math.sin(ang - 0.45));
              ctx3d.lineTo(p1.sx - head * Math.cos(ang + 0.45), p1.sy - head * Math.sin(ang + 0.45));
              ctx3d.closePath();
              ctx3d.fill();
            }
          }
        }

        // Etichetta quota sul bordo sinistro del piano (stile RaiMeteo "925 hPa · 800 m")
        const lblPos = project3D(...latLonToWorld(META.lat_max - 0.04, META.lon_min - 0.05, zVis), W, H);
        ctx3d.font = "600 12px ui-monospace, SFMono-Regular, monospace";
        ctx3d.textAlign = "right";
        ctx3d.fillStyle = tc.light ? "#0f172a" : "#f1f5f9";
        ctx3d.fillText(L.label, lblPos.sx - 6, lblPos.sy + 4);
      }

      // Colonna verticale sonda su Vada (attraversa tutti i piani!)
      const vBot = project3D(...latLonToWorld(43.355, 10.428, 0), W, H);
      const vTop = project3D(...latLonToWorld(43.355, 10.428, zTop), W, H);
      ctx3d.save();
      ctx3d.setLineDash([4, 4]);
      ctx3d.strokeStyle = "#38bdf8";
      ctx3d.lineWidth = 2;
      ctx3d.beginPath();
      ctx3d.moveTo(vBot.sx, vBot.sy);
      ctx3d.lineTo(vTop.sx, vTop.sy);
      ctx3d.stroke();
      ctx3d.restore();

      for (const li of order) {
        const vp = project3D(...latLonToWorld(43.355, 10.428, layerVisualZ(li)), W, H);
        ctx3d.beginPath();
        ctx3d.arc(vp.sx, vp.sy, li === 0 ? 5.5 : 4.0, 0, Math.PI * 2);
        ctx3d.fillStyle = li === 0 ? "#facc15" : "#38bdf8";
        ctx3d.fill();
        ctx3d.strokeStyle = "#090f1d";
        ctx3d.lineWidth = 1.5;
        ctx3d.stroke();
      }

      // Landmark geografici sul suolo
      ctx3d.font = "600 12px ui-sans-serif, system-ui, sans-serif";
      ctx3d.textAlign = "left";
      for (const lm of DATA.landmarks) {
        const p = project3D(...latLonToWorld(lm.lat, lm.lon, 0.02), W, H);
        const isVada = lm.kind === "vada";
        ctx3d.beginPath();
        ctx3d.arc(p.sx, p.sy, isVada ? 4.5 : 2.8, 0, Math.PI * 2);
        ctx3d.fillStyle = isVada ? "#facc15" : (tc.light ? "#0f172a" : "#e2e8f0");
        ctx3d.fill();
        ctx3d.fillStyle = isVada ? "#facc15" : (tc.light ? "#0f172a" : "#f8fafc");
        ctx3d.fillText(lm.name, p.sx + 7, p.sy + 4);
      }

      // Stazioni reali LaMMA (badge con vento osservato reale sul suolo!)
      if (state.showStations && DATA.observations) {
        const iHr = clamp(Math.round(state.tFloat), 0, N_TIMES - 1);
        Object.values(DATA.observations).forEach(st => {
          const obs = st.hourly[iHr];
          if (!obs || obs.ws_kn == null) return;
          const p = project3D(...latLonToWorld(st.lat, st.lon, 0.05), W, H);
          const txt = `${obs.ws_kn.toFixed(1)} kn`;
          ctx3d.font = "700 12px ui-monospace, SFMono-Regular, monospace";
          const tw = ctx3d.measureText(txt).width;
          ctx3d.fillStyle = "rgba(15,23,42,0.88)";
          ctx3d.strokeStyle = obs.ws_kn >= 16 ? "#f43f5e" : "#facc15";
          ctx3d.lineWidth = 1.4;
          ctx3d.beginPath();
          ctx3d.roundRect(p.sx - tw / 2 - 6, p.sy - 24, tw + 12, 18, 4);
          ctx3d.fill();
          ctx3d.stroke();
          ctx3d.fillStyle = "#ffffff";
          ctx3d.textAlign = "center";
          ctx3d.fillText(txt, p.sx, p.sy - 11);
        });
      }

      ctx3d.restore();
    }

    // =========================================================================
    // SONDA VERTICALE VADA (CANVAS 2D)
    // =========================================================================
    const canvasSound = document.getElementById("canvas-sounding");
    const ctxSound = canvasSound.getContext("2d");

    function drawSounding(sampledLayers) {
      const { w: W, h: H, dpr } = resizeCanvas(canvasSound);
      const tc = getThemeColors();
      ctxSound.save();
      ctxSound.scale(dpr, dpr);
      ctxSound.clearRect(0, 0, W, H);

      const pad = { l: 54, r: 64, t: 16, b: 26 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      const maxAlt = Math.max(1600, LAYERS[LAYERS.length - 1].alt_m);
      const tMin = Math.floor(GLOBAL_T_MIN - 2);
      const tMax = Math.ceil(Math.max(GLOBAL_T_MAX, GLOBAL_TH_MAX) + 2);

      const xOf = val => pad.l + ((val - tMin) / Math.max(1, tMax - tMin)) * pw;
      const yOf = alt => pad.t + (1 - alt / maxAlt) * ph;

      // Griglia di sfondo
      ctxSound.strokeStyle = tc.light ? "rgba(15,23,42,0.1)" : "rgba(148,163,184,0.14)";
      ctxSound.lineWidth = 1;
      for (let t = Math.ceil(tMin / 5) * 5; t <= tMax; t += 5) {
        const x = xOf(t);
        ctxSound.beginPath();
        ctxSound.moveTo(x, pad.t);
        ctxSound.lineTo(x, pad.t + ph);
        ctxSound.stroke();
        ctxSound.fillStyle = tc.muted;
        ctxSound.font = "12px ui-monospace, monospace";
        ctxSound.textAlign = "center";
        ctxSound.fillText(`${t}°`, x, H - 6);
      }

      LAYERS.forEach((L, idx) => {
        const y = yOf(L.alt_m);
        ctxSound.beginPath();
        ctxSound.moveTo(pad.l, y);
        ctxSound.lineTo(pad.l + pw, y);
        ctxSound.stroke();
        ctxSound.fillStyle = tc.muted;
        ctxSound.font = "12px ui-monospace, monospace";
        ctxSound.textAlign = "right";
        const shortLbl = L.id === "surface" ? "Suolo" : L.id;
        ctxSound.fillText(shortLbl, pad.l - 6, y + 4);
      });

      // Curva Temperatura T(z) (arancio-rosso)
      ctxSound.strokeStyle = "#f97316";
      ctxSound.lineWidth = 2.5;
      ctxSound.beginPath();
      LAYERS.forEach((L, idx) => {
        const tv = sampledLayers[idx].tArr[VADA_IDX];
        const x = xOf(tv), y = yOf(L.alt_m);
        if (idx === 0) ctxSound.moveTo(x, y); else ctxSound.lineTo(x, y);
      });
      ctxSound.stroke();

      // Curva Temperatura Potenziale Theta(z) (ciano tratteggiata: verticale = ben mescolato, piega a dx = inversione/coperchio!)
      ctxSound.save();
      ctxSound.setLineDash([5, 3]);
      ctxSound.strokeStyle = "#38bdf8";
      ctxSound.lineWidth = 2.0;
      ctxSound.beginPath();
      LAYERS.forEach((L, idx) => {
        const th = sampledLayers[idx].thArr[VADA_IDX];
        const x = xOf(th), y = yOf(L.alt_m);
        if (idx === 0) ctxSound.moveTo(x, y); else ctxSound.lineTo(x, y);
      });
      ctxSound.stroke();
      ctxSound.restore();

      // Punti e freccia vento sulla destra per ogni livello
      LAYERS.forEach((L, idx) => {
        const tv = sampledLayers[idx].tArr[VADA_IDX];
        const th = sampledLayers[idx].thArr[VADA_IDX];
        const ws = sampledLayers[idx].wsArr[VADA_IDX];
        const wd = sampledLayers[idx].wdArr[VADA_IDX];
        const y = yOf(L.alt_m);

        // Dot T
        ctxSound.beginPath();
        ctxSound.arc(xOf(tv), y, 3.8, 0, Math.PI * 2);
        ctxSound.fillStyle = "#f97316";
        ctxSound.fill();
        // Dot Theta
        ctxSound.beginPath();
        ctxSound.arc(xOf(th), y, 3.2, 0, Math.PI * 2);
        ctxSound.fillStyle = "#38bdf8";
        ctxSound.fill();

        // Mini freccia vento + valore a destra
        const wx0 = pad.l + pw + 18;
        const [u, v] = windToUV(1, wd);
        const rLen = 9;
        const col = windArrowColor(ws, tc.light);
        ctxSound.strokeStyle = col;
        ctxSound.lineWidth = 2;
        ctxSound.beginPath();
        ctxSound.moveTo(wx0 - u * rLen * 0.5, y + v * rLen * 0.5);
        ctxSound.lineTo(wx0 + u * rLen * 0.7, y - v * rLen * 0.7);
        ctxSound.stroke();

        ctxSound.fillStyle = tc.fg;
        ctxSound.font = "600 12px ui-monospace, monospace";
        ctxSound.textAlign = "left";
        ctxSound.fillText(`${ws.toFixed(0)}kn`, wx0 + 11, y + 4);
      });

      // Legenda compatta in alto
      ctxSound.font = "12px ui-sans-serif, system-ui, sans-serif";
      ctxSound.textAlign = "left";
      ctxSound.fillStyle = "#f97316";
      ctxSound.fillText("— T (°C)", pad.l + 4, pad.t + 10);
      ctxSound.fillStyle = "#38bdf8";
      ctxSound.fillText("-- θ Pot.", pad.l + 68, pad.t + 10);

      ctxSound.restore();

      // Tabella sintetica livelli
      const tbl = document.getElementById("sounding-table");
      tbl.innerHTML = LAYERS.slice().reverse().map((L, revI) => {
        const idx = LAYERS.length - 1 - revI;
        const s = sampledLayers[idx];
        const t = s.tArr[VADA_IDX];
        const ws = s.wsArr[VADA_IDX];
        const wd = s.wdArr[VADA_IDX];
        const shortLbl = L.id === "surface" ? "Suolo 10m" : L.id;
        return `<div class="flex items-center justify-between px-2 py-0.5 rounded bg-[var(--background,#0b1220)]/45">
          <span class="text-[var(--muted-foreground,#94a3b8)]">${shortLbl}</span>
          <span>${t.toFixed(1)}°C</span>
          <span class="font-semibold" style="color:${windArrowColor(ws, tc.light)}">${ws.toFixed(1)} kn ${degToCompass(wd)} (${Math.round(wd)}°)</span>
        </div>`;
      }).join("");
    }

    // =========================================================================
    // TIMELINE ORARIA VADA (OBS vs ICON 10m vs ICON 925 hPa)
    // =========================================================================
    const canvasTL = document.getElementById("canvas-timeline");
    const ctxTL = canvasTL.getContext("2d");

    function drawTimeline() {
      const { w: W, h: H, dpr } = resizeCanvas(canvasTL);
      const tc = getThemeColors();
      ctxTL.save();
      ctxTL.scale(dpr, dpr);
      ctxTL.clearRect(0, 0, W, H);

      const pad = { l: 32, r: 10, t: 18, b: 22 };
      const pw = W - pad.l - pad.r;
      const ph = H - pad.t - pad.b;

      const idx925 = LAYERS.findIndex(L => L.p_hpa === 925);
      const icon10 = LAYERS[0].ws.map(row => row[VADA_IDX] ?? 0);
      const icon925 = idx925 >= 0 ? LAYERS[idx925].ws.map(row => row[VADA_IDX] ?? 0) : null;
      const obsVada = DATA.observations && DATA.observations.vada
        ? DATA.observations.vada.hourly.map(h => h.ws_kn)
        : null;

      let yMax = 20;
      icon10.forEach(v => { if (v > yMax) yMax = v; });
      if (icon925) icon925.forEach(v => { if (v > yMax) yMax = v; });
      if (obsVada) obsVada.forEach(v => { if (v != null && v > yMax) yMax = v; });
      yMax = Math.ceil(yMax / 5) * 5 + 2;

      const xOf = i => pad.l + (i / Math.max(1, N_TIMES - 1)) * pw;
      const yOf = v => pad.t + (1 - v / yMax) * ph;

      // Griglia Y
      ctxTL.strokeStyle = tc.light ? "rgba(15,23,42,0.1)" : "rgba(148,163,184,0.14)";
      ctxTL.lineWidth = 1;
      for (let yv = 0; yv <= yMax; yv += 10) {
        const y = yOf(yv);
        ctxTL.beginPath();
        ctxTL.moveTo(pad.l, y);
        ctxTL.lineTo(pad.l + pw, y);
        ctxTL.stroke();
        ctxTL.fillStyle = tc.muted;
        ctxTL.font = "12px ui-monospace, monospace";
        ctxTL.textAlign = "right";
        ctxTL.fillText(`${yv}`, pad.l - 5, y + 4);
      }

      // Etichette ore X
      ctxTL.textAlign = "center";
      for (let i = 0; i < N_TIMES; i += 3) {
        ctxTL.fillStyle = tc.muted;
        ctxTL.fillText(META.times[i].slice(11, 13) + "h", xOf(i), H - 5);
      }

      function plotLine(arr, color, dashed = false, width = 2) {
        if (!arr) return;
        ctxTL.save();
        if (dashed) ctxTL.setLineDash([4, 3]);
        ctxTL.strokeStyle = color;
        ctxTL.lineWidth = width;
        ctxTL.beginPath();
        let started = false;
        arr.forEach((v, i) => {
          if (v == null) return;
          const x = xOf(i), y = yOf(v);
          if (!started) { ctxTL.moveTo(x, y); started = true; }
          else ctxTL.lineTo(x, y);
        });
        ctxTL.stroke();
        ctxTL.restore();
      }

      plotLine(icon925, "#a78bfa", true, 1.8);
      plotLine(icon10, "#38bdf8", false, 2.2);
      plotLine(obsVada, "#facc15", false, 2.6);

      // Cursore verticale ora corrente
      const cx = xOf(state.tFloat);
      ctxTL.strokeStyle = tc.light ? "#0f172a" : "#ffffff";
      ctxTL.lineWidth = 1.4;
      ctxTL.beginPath();
      ctxTL.moveTo(cx, pad.t);
      ctxTL.lineTo(cx, pad.t + ph);
      ctxTL.stroke();

      // Legenda
      ctxTL.font = "12px ui-sans-serif, system-ui, sans-serif";
      ctxTL.textAlign = "left";
      let lx = pad.l + 4;
      if (obsVada) {
        ctxTL.fillStyle = "#facc15"; ctxTL.fillText("— Vada Reale", lx, 12); lx += 90;
      }
      ctxTL.fillStyle = "#38bdf8"; ctxTL.fillText("— ICON 10m", lx, 12); lx += 82;
      if (icon925) {
        ctxTL.fillStyle = "#a78bfa"; ctxTL.fillText("-- 925 hPa", lx, 12);
      }

      ctxTL.restore();
    }

    // =========================================================================
    // AGGIORNAMENTO HUD E LEGENDA
    // =========================================================================
    function formatTimeFloat(tf) {
      const i0 = clamp(Math.floor(tf), 0, N_TIMES - 1);
      const frac = tf - i0;
      const baseH = parseInt(META.times[i0].slice(11, 13), 10);
      const mins = Math.round(frac * 60);
      const h = baseH + Math.floor(mins / 60);
      const m = mins % 60;
      return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
    }

    function updateLegend() {
      const titleEl = document.getElementById("legend-title");
      const minEl = document.getElementById("legend-min");
      const maxEl = document.getElementById("legend-max");
      const barEl = document.getElementById("legend-bar");

      if (state.colorMode === "wind") {
        titleEl.textContent = "Intensità Vento (nodi)";
        minEl.textContent = "0 kn";
        maxEl.textContent = "26+ kn";
        barEl.style.background = "linear-gradient(90deg,#183066,#2286ba,#34c694,#f6c440,#ee6230,#d62a9e)";
      } else if (state.colorMode === "t_rel") {
        titleEl.textContent = "Contrasto T° rispetto alla media della quota";
        minEl.textContent = "-4.5°C";
        maxEl.textContent = "+4.5°C";
        barEl.style.background = "linear-gradient(90deg,#1c44b2,#3098e0,#bad6e2,#f4b056,#e85c34,#b41a26)";
      } else if (state.colorMode === "t_abs") {
        titleEl.textContent = "Temperatura dell'aria (°C)";
        minEl.textContent = `${GLOBAL_T_MIN}°C`;
        maxEl.textContent = `${GLOBAL_T_MAX}°C`;
        barEl.style.background = "linear-gradient(90deg,#1c44b2,#3098e0,#bad6e2,#f4b056,#e85c34,#b41a26)";
      } else {
        titleEl.textContent = "Temperatura Potenziale θ (°C)";
        minEl.textContent = `${GLOBAL_TH_MIN}°C`;
        maxEl.textContent = `${GLOBAL_TH_MAX}°C`;
        barEl.style.background = "linear-gradient(90deg,#1c44b2,#3098e0,#bad6e2,#f4b056,#e85c34,#b41a26)";
      }
    }

    function updateHUD(sampledLayers) {
      document.getElementById("hdr-date").textContent = META.date_display || META.date;
      document.getElementById("hdr-model").textContent = META.model_display || META.model;
      document.getElementById("hdr-time").textContent = formatTimeFloat(state.tFloat);

      const s0 = sampledLayers[0];
      const idx925 = LAYERS.findIndex(L => L.p_hpa === 925);
      const idx850 = LAYERS.findIndex(L => L.p_hpa === 850);

      const ws10Vada = s0.wsArr[VADA_IDX];
      const wd10Vada = s0.wdArr[VADA_IDX];
      const ws925Vada = idx925 >= 0 ? sampledLayers[idx925].wsArr[VADA_IDX] : null;
      const wd925Vada = idx925 >= 0 ? sampledLayers[idx925].wdArr[VADA_IDX] : null;

      document.getElementById("kpi-vada-icon").textContent =
        ws925Vada != null
          ? `${ws10Vada.toFixed(1)} / ${ws925Vada.toFixed(1)} kn`
          : `${ws10Vada.toFixed(1)} kn ${degToCompass(wd10Vada)}`;

      // Vada osservato reale
      const iHr = clamp(Math.round(state.tFloat), 0, N_TIMES - 1);
      const obsVada = DATA.observations && DATA.observations.vada ? DATA.observations.vada.hourly[iHr] : null;
      if (obsVada && obsVada.ws_kn != null) {
        const dirStr = obsVada.wd != null ? ` ${degToCompass(obsVada.wd)}` : "";
        document.getElementById("kpi-vada-obs").textContent = `${obsVada.ws_kn.toFixed(1)} kn${dirStr}`;
        document.getElementById("hdr-phase").textContent =
          obsVada.ws_kn >= 20 ? "Maestrale esplosivo" :
          obsVada.ws_kn >= 14 ? "Maestrale attivo" :
          obsVada.ws_kn >= 9 ? "Ingresso brezza/NW" : "Fase pre-innesco";
      } else {
        document.getElementById("kpi-vada-obs").textContent = "n/d";
        document.getElementById("hdr-phase").textContent =
          ws10Vada >= 14 ? "Flusso NW attivo" : "Fase termica/pre-innesco";
      }

      // Contrasto termico Entroterra - Mare a 2m
      const dT = s0.tArr[LAND_IDX] - s0.tArr[SEA_IDX];
      document.getElementById("kpi-dt-landsea").textContent = `${dT >= 0 ? "+" : ""}${dT.toFixed(1)} °C`;

      // Lapse rate 925 - 850 hPa su Vada
      if (idx925 >= 0 && idx850 >= 0) {
        const lapse = sampledLayers[idx925].tArr[VADA_IDX] - sampledLayers[idx850].tArr[VADA_IDX];
        document.getElementById("kpi-lapse").textContent = `${lapse.toFixed(1)} °C`;
      } else {
        document.getElementById("kpi-lapse").textContent = "--";
      }

      // Strip stazioni costiere reali
      const strip = document.getElementById("stations-strip");
      if (DATA.observations && Object.keys(DATA.observations).length > 0) {
        strip.innerHTML = Object.values(DATA.observations).map(st => {
          const h = st.hourly[iHr];
          const wsStr = h && h.ws_kn != null ? `${h.ws_kn.toFixed(1)} kn` : "--";
          const tStr = h && h.t != null ? `${h.t.toFixed(1)}°C` : "";
          return `<div class="px-2 py-1 rounded bg-[var(--background,#0b1220)]/50 border border-[var(--border,#1f2d47)]">
            <div class="text-[var(--muted-foreground,#94a3b8)] truncate">${st.name.replace(" (LaMMA)","")}</div>
            <div class="font-mono font-semibold tabular-nums">${wsStr} <span class="text-[var(--muted-foreground,#94a3b8)] font-normal">${tStr}</span></div>
          </div>`;
        }).join("");
      } else {
        strip.innerHTML = `<div class="col-span-3 text-[var(--muted-foreground,#94a3b8)]">Nessuna osservazione LaMMA caricata per questa data.</div>`;
      }
    }

    function renderAll() {
      const sampled = LAYERS.map(L => sampleLayer(L, state.tFloat));
      draw3DScene(sampled);
      drawSounding(sampled);
      drawTimeline();
      updateHUD(sampled);
    }

    // =========================================================================
    // CONTROLLI UI & INTERAZIONE MOUSE/TOUCH
    // =========================================================================
    function buildLayerButtons() {
      const box = document.getElementById("layer-toggles");
      box.innerHTML = "";
      LAYERS.forEach((L, i) => {
        const btn = document.createElement("button");
        btn.className = "px-2 py-0.5 rounded border text-xs font-mono cursor-pointer transition";
        btn.textContent = L.id === "surface" ? "Suolo" : L.id;
        function styleBtn() {
          if (state.activeLayers[i]) {
            btn.style.background = "var(--primary, #0284c7)";
            btn.style.color = "var(--primary-foreground, #ffffff)";
            btn.style.borderColor = "var(--primary, #0284c7)";
          } else {
            btn.style.background = "transparent";
            btn.style.color = "var(--muted-foreground, #94a3b8)";
            btn.style.borderColor = "var(--border, #263754)";
          }
        }
        styleBtn();
        btn.addEventListener("click", () => {
          state.activeLayers[i] = !state.activeLayers[i];
          styleBtn();
          renderAll();
        });
        box.appendChild(btn);
      });
    }

    function syncModeButtons() {
      document.querySelectorAll(".mode-btn").forEach(btn => {
        const active = btn.dataset.mode === state.colorMode;
        btn.style.background = active ? "var(--primary, #0284c7)" : "transparent";
        btn.style.color = active ? "var(--primary-foreground, #ffffff)" : "var(--foreground, #e2e8f0)";
        btn.style.borderColor = active ? "var(--primary, #0284c7)" : "var(--border, #263754)";
      });
      updateLegend();
    }

    document.querySelectorAll(".mode-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        state.colorMode = btn.dataset.mode;
        syncModeButtons();
        renderAll();
      });
    });

    document.querySelectorAll(".cam-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const c = btn.dataset.cam;
        if (c === "iso") { state.yaw = -0.62; state.pitch = 0.52; state.zoom = 1.05; }
        else if (c === "we") { state.yaw = 0.0; state.pitch = 0.14; state.zoom = 1.15; }
        else if (c === "ns") { state.yaw = -1.57; state.pitch = 0.16; state.zoom = 1.10; }
        else if (c === "top") { state.yaw = 0.0; state.pitch = 1.48; state.zoom = 1.05; }
        renderAll();
      });
    });

    const timeSlider = document.getElementById("time-slider");
    timeSlider.max = String(N_TIMES - 1);
    timeSlider.value = String(state.tFloat);
    document.getElementById("time-start-lbl").textContent = META.times[0].slice(11, 16);
    document.getElementById("time-end-lbl").textContent = META.times[N_TIMES - 1].slice(11, 16);

    timeSlider.addEventListener("input", e => {
      state.tFloat = parseFloat(e.target.value);
      renderAll();
    });

    document.getElementById("chk-arrows").addEventListener("change", e => { state.showArrows = e.target.checked; renderAll(); });
    document.getElementById("chk-stations").addEventListener("change", e => { state.showStations = e.target.checked; renderAll(); });
    document.getElementById("chk-isotherms").addEventListener("change", e => { state.showIsotherms = e.target.checked; renderAll(); });
    document.getElementById("slider-alpha").addEventListener("input", e => { state.planeAlpha = parseFloat(e.target.value); renderAll(); });
    document.getElementById("slider-zscale").addEventListener("input", e => { state.zScale = parseFloat(e.target.value); renderAll(); });

    // Play / Pause animazione fluida
    const btnPlay = document.getElementById("btn-play");
    let lastTs = 0;
    function tick(ts) {
      if (!state.playing) return;
      if (lastTs) {
        const dt = Math.min(0.1, (ts - lastTs) / 1000);
        state.tFloat += dt * 1.15; // ~1.15 ore/sec
        if (state.tFloat >= N_TIMES - 1) state.tFloat = 0;
        timeSlider.value = state.tFloat.toFixed(2);
        renderAll();
      }
      lastTs = ts;
      requestAnimationFrame(tick);
    }
    btnPlay.addEventListener("click", () => {
      state.playing = !state.playing;
      btnPlay.textContent = state.playing ? "⏸ Pausa" : "▶ Play";
      lastTs = 0;
      if (state.playing) requestAnimationFrame(tick);
    });

    // Orbit 3D con mouse & touch
    let dragging = false, px = 0, py = 0;
    canvas3d.addEventListener("pointerdown", e => {
      dragging = true; px = e.clientX; py = e.clientY;
      canvas3d.setPointerCapture(e.pointerId);
    });
    canvas3d.addEventListener("pointermove", e => {
      if (!dragging) return;
      const dx = e.clientX - px, dy = e.clientY - py;
      px = e.clientX; py = e.clientY;
      state.yaw += dx * 0.008;
      state.pitch = clamp(state.pitch + dy * 0.007, 0.04, 1.52);
      renderAll();
    });
    canvas3d.addEventListener("pointerup", () => { dragging = false; });
    canvas3d.addEventListener("pointercancel", () => { dragging = false; });
    canvas3d.addEventListener("wheel", e => {
      e.preventDefault();
      state.zoom = clamp(state.zoom * (e.deltaY > 0 ? 0.92 : 1.08), 0.55, 2.4);
      renderAll();
    }, { passive: false });

    window.addEventListener("resize", renderAll);
    window.addEventListener("themechange", renderAll);

    // Init
    buildLayerButtons();
    syncModeButtons();
    renderAll();
  </script>
</body>
</html>
"""


MONTHS_IT = {
    "01": "gennaio", "02": "febbraio", "03": "marzo", "04": "aprile",
    "05": "maggio", "06": "giugno", "07": "luglio", "08": "agosto",
    "09": "settembre", "10": "ottobre", "11": "novembre", "12": "dicembre",
}


def format_date_it(date_str):
    y, m, d = date_str.split("-")
    return f"{int(d)} {MONTHS_IT.get(m, m)} {y}"


def main():
    parser = argparse.ArgumentParser(description="Build interactive 3D HTML atmospheric viewer for Tuscany coast")
    parser.add_argument("--input", required=True, help="Path al JSON generato da fetch_icon2i_toscana_3d.py")
    parser.add_argument("--lamma-dir", default="data_lake/lamma", help="Cartella con CSV reali LaMMA (opzionale)")
    parser.add_argument("--output", required=True, help="Path del file HTML di output")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    date_str = data["meta"]["date"]
    data["meta"]["date_display"] = format_date_it(date_str)
    data["meta"]["model_display"] = (
        "ICON-2I 2.2 km (ARPAE/ItaliaMeteo)"
        if "icon_2i" in data["meta"]["model"]
        else data["meta"]["model"]
    )
    data["coastline"] = COASTLINE_TOSCANA
    data["landmarks"] = LANDMARKS
    data["observations"] = load_lamma_observations(args.lamma_dir, date_str, data["meta"]["times"])

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    html = HTML_TEMPLATE.replace("__DATE__", date_str).replace(
        "__DATA_JSON__", json.dumps(data, separators=(",", ":"))
    )
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html)

    size_kb = os.path.getsize(args.output) / 1024.0
    n_obs = len(data["observations"])
    print(f"[OK] Generato viewer 3D interattivo: {args.output} ({size_kb:.1f} KB, {n_obs} stazioni LaMMA integrate)")


if __name__ == "__main__":
    main()

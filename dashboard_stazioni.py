import os
from datetime import datetime, timedelta, timezone
from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

from src.cfr_client import CFR_STATIONS, _deg_to_card
from src.fetch_vada_lamma_15m import SESTO_STATION_ID, STATION_ID as VADA_STATION_ID
from src.meteonetwork_client import SENTINEL_STATIONS, compute_mesoscale_diagnostics

# ==============================================================================
# CONFIGURAZIONE & SOGLIE ESPLICITE (Regola GEMINI.md §1 e §4)
# ==============================================================================
VADA_CSV = os.environ.get("VADA_LIVE_CSV", "data/live/vada_lamma_15m.csv")
SENTINELS_CSV = os.environ.get("SENTINELS_LIVE_CSV", "data/live/sentinels_15m.csv")
GITHUB_RAW_BASE = os.environ.get(
    "GITHUB_RAW_BASE",
    "https://raw.githubusercontent.com/alessandrofredianelli/meteo-model-vada/main",
).rstrip("/")
VADA_RAW_URL = f"{GITHUB_RAW_BASE}/data/live/vada_lamma_15m.csv"
SENTINELS_RAW_URL = f"{GITHUB_RAW_BASE}/data/live/sentinels_15m.csv"

# Soglie di freschezza rispetto all'ora solare corrente (Etc/GMT-1)
ONLINE_MAX_MIN = 45       # <= 45 min (3 slot 15m): Online
DELAY_MAX_MIN = 360       # 45 min .. 6h: Ritardo

# Coordinate stazioni agganciate (WGS84) per mappa e ordinamento
STATION_COORDS: dict[str, tuple[float, float]] = {
    VADA_STATION_ID: (43.350, 10.450),     # Vada (LaMMA 3950)
    SESTO_STATION_ID: (43.818, 11.201),    # Sesto Fiorentino (LaMMA 2395)
    "TOS11000002": (43.314, 10.525),       # Cecina (CFR)
    "TOS03002016": (43.412, 10.577),       # Castellina Marittima (CFR)
    "TOS11000010": (43.516, 10.608),       # Santermo (CFR)
    "TOS01002131": (43.393, 10.749),       # Montecatini Val di Cecina (CFR)
    "tsc275": (43.389, 10.435),            # Rosignano Solvay (MNW)
    "tsc265": (43.471, 10.354),            # Livorno Calignaia (MNW)
    "tsc026": (43.622, 10.629),            # Ponsacco Valdera (MNW)
    "tsc201": (43.048, 9.839),             # Isola di Capraia (MNW)
}

SOURCE_LABELS = {
    "lamma": "LaMMA",
    "cfr": "CFR Toscana",
    "meteonetwork": "MeteoNetwork",
}

SOURCE_COLORS = {
    "LaMMA": "#1f77b4",
    "CFR Toscana": "#2ca02c",
    "MeteoNetwork": "#ff7f0e",
}

NUMERIC_COLS = [
    "ws_kmh",
    "ws_kn",
    "gust_kmh",
    "gust_kn",
    "wd_deg",
    "temp_c",
    "rh_pct",
    "press_hpa",
    "rad_wm2",
]


def now_solare_naive() -> datetime:
    """Restituisce l'ora solare italiana corrente (Etc/GMT-1 = UTC+1, mai CEST)."""
    return (datetime.now(timezone.utc) + timedelta(hours=1)).replace(tzinfo=None)


def build_station_registry() -> pd.DataFrame:
    """Costruisce l'anagrafica completa delle 10 stazioni agganciate al progetto."""
    rows = [
        {
            "code": VADA_STATION_ID,
            "Stazione": "Vada (Spiagge Bianche)",
            "source": "lamma",
            "Rete": SOURCE_LABELS["lamma"],
            "Ruolo": "Target Spot (0 km)",
        },
        {
            "code": SESTO_STATION_ID,
            "Stazione": "Sesto Fiorentino",
            "source": "lamma",
            "Rete": SOURCE_LABELS["lamma"],
            "Ruolo": "Sentinella Interna NE (78 km NE)",
        },
    ]
    for meta in CFR_STATIONS:
        rows.append(
            {
                "code": str(meta["code"]),
                "Stazione": meta["short"],
                "source": "cfr",
                "Rete": SOURCE_LABELS["cfr"],
                "Ruolo": meta["role"],
            }
        )
    for meta in SENTINEL_STATIONS:
        rows.append(
            {
                "code": str(meta["code"]),
                "Stazione": meta["short"],
                "source": "meteonetwork",
                "Rete": SOURCE_LABELS["meteonetwork"],
                "Ruolo": meta["role"],
            }
        )

    reg = pd.DataFrame(rows)
    reg["lat"] = reg["code"].map(lambda c: STATION_COORDS.get(c, (np.nan, np.nan))[0])
    reg["lon"] = reg["code"].map(lambda c: STATION_COORDS.get(c, (np.nan, np.nan))[1])
    return reg


def _file_mtime(path: str) -> float:
    return os.path.getmtime(path) if os.path.exists(path) else 0.0


def _read_csv_source(raw_url: str, local_path: str, dtype: dict | None = None) -> tuple[pd.DataFrame, str]:
    try:
        resp = requests.get(raw_url, timeout=8)
        if resp.status_code == 200 and resp.text.strip():
            df = pd.read_csv(StringIO(resp.text), dtype=dtype)
            if not df.empty:
                return df, "GitHub Raw (main)"
    except Exception:
        pass

    if os.path.exists(local_path):
        df = pd.read_csv(local_path, dtype=dtype)
        if not df.empty:
            return df, "Locale (data/live/)"

    return pd.DataFrame(), "Nessuna"


@st.cache_data(ttl=900, show_spinner=False)
def load_all_stations_data(
    vada_path: str,
    sentinels_path: str,
    vada_mtime: float,
    sentinels_mtime: float,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Carica e unifica in uno schema comune i CSV live (Vada LaMMA 3950 + Sentinelle 15m),
    leggendo prioritariamente da raw.githubusercontent.com (cache 15m) con fallback locale.
    Tutti i timestamp restano in Ora Solare (Etc/GMT-1).
    """
    _ = (vada_mtime, sentinels_mtime)
    registry = build_station_registry()
    reg_by_code = registry.set_index("code").to_dict(orient="index")

    frames: list[pd.DataFrame] = []
    sources_used: list[str] = []

    df_v, src_v = _read_csv_source(VADA_RAW_URL, vada_path)
    if not df_v.empty:
        sources_used.append(src_v)
        df_v = df_v.copy()
        df_v["code"] = VADA_STATION_ID
        df_v["Stazione"] = reg_by_code[VADA_STATION_ID]["Stazione"]
        df_v["source"] = "lamma"
        df_v["gust_kmh"] = np.nan
        df_v["gust_kn"] = np.nan
        frames.append(df_v)

    df_s, src_s = _read_csv_source(SENTINELS_RAW_URL, sentinels_path, dtype={"code": str})
    if not df_s.empty:
        sources_used.append(src_s)
        frames.append(df_s.copy())

    src_label = " + ".join(dict.fromkeys(sources_used)) if sources_used else "Nessuna"

    if not frames:
        empty_cols = ["time_solare_dt", "time_solare", "code", "Stazione", "source", "Rete", "Ruolo", *NUMERIC_COLS, "fetched_at"]
        return pd.DataFrame(columns=empty_cols), registry, src_label

    df = pd.concat(frames, ignore_index=True)
    df["code"] = df["code"].astype(str).str.strip()
    df["time_solare_dt"] = pd.to_datetime(df["time_solare"], errors="coerce")
    df = df.dropna(subset=["time_solare_dt"]).copy()

    for col in NUMERIC_COLS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Calcola eventuali colonne derivate mancanti (km/h <-> kn)
    mask_kn = df["ws_kn"].isna() & df["ws_kmh"].notna()
    df.loc[mask_kn, "ws_kn"] = (df.loc[mask_kn, "ws_kmh"] / 1.852).round(2)
    mask_gkn = df["gust_kn"].isna() & df["gust_kmh"].notna()
    df.loc[mask_gkn, "gust_kn"] = (df.loc[mask_gkn, "gust_kmh"] / 1.852).round(2)

    # Aggiunge eventuali stazioni presenti nel CSV ma non ancora nell'anagrafica statica
    known_codes = set(registry["code"])
    extra_codes = [c for c in df["code"].unique() if c not in known_codes]
    if extra_codes:
        extra_rows = []
        for c in extra_codes:
            sub = df[df["code"] == c].iloc[-1]
            src = str(sub.get("source", "altro"))
            extra_rows.append(
                {
                    "code": c,
                    "Stazione": str(sub.get("Stazione", c)),
                    "source": src,
                    "Rete": SOURCE_LABELS.get(src, src.upper()),
                    "Ruolo": "Stazione rilevata da CSV",
                    "lat": np.nan,
                    "lon": np.nan,
                }
            )
        registry = pd.concat([registry, pd.DataFrame(extra_rows)], ignore_index=True)
        reg_by_code = registry.set_index("code").to_dict(orient="index")

    df["Stazione"] = df["code"].map(lambda c: reg_by_code[c]["Stazione"])
    df["source"] = df["code"].map(lambda c: reg_by_code[c]["source"])
    df["Rete"] = df["code"].map(lambda c: reg_by_code[c]["Rete"])
    df["Ruolo"] = df["code"].map(lambda c: reg_by_code[c]["Ruolo"])
    df["wd_card"] = df["wd_deg"].map(_deg_to_card)

    df = (
        df.sort_values(["time_solare_dt", "code"])
        .drop_duplicates(subset=["time_solare_dt", "code"], keep="last")
        .reset_index(drop=True)
    )
    return df, registry, src_label


def _format_age(age_min: float | None) -> str:
    if age_min is None or pd.isna(age_min):
        return "—"
    if age_min < 0:
        return "0m"
    if age_min < 60:
        return f"{int(round(age_min))}m"
    hours = int(age_min // 60)
    mins = int(round(age_min % 60))
    if hours < 48:
        return f"{hours}h {mins:02d}m"
    days = hours // 24
    rem_h = hours % 24
    return f"{days}g {rem_h}h"


def _status_badge(age_min: float | None) -> str:
    if age_min is None or pd.isna(age_min):
        return "⚪ Assente"
    if age_min <= ONLINE_MAX_MIN:
        return "🟢 Online"
    if age_min <= DELAY_MAX_MIN:
        return "🟡 Ritardo"
    return "🔴 Stale"


def build_latest_snapshot(df: pd.DataFrame, registry: pd.DataFrame, now_sol: datetime) -> pd.DataFrame:
    """Costruisce la tabella dello stato più recente per tutte le stazioni in anagrafica."""
    rows = []
    for _, meta in registry.iterrows():
        code = meta["code"]
        sub = df[df["code"] == code]
        if sub.empty:
            rows.append(
                {
                    "Stato": _status_badge(None),
                    "Rete": meta["Rete"],
                    "code": code,
                    "Stazione": meta["Stazione"],
                    "Ruolo": meta["Ruolo"],
                    "lat": meta["lat"],
                    "lon": meta["lon"],
                    "Ultimo Slot": None,
                    "age_min": np.nan,
                    "Età": "—",
                    "ws_kn": np.nan,
                    "ws_kmh": np.nan,
                    "gust_kn": np.nan,
                    "gust_kmh": np.nan,
                    "wd_deg": np.nan,
                    "wd_card": "N/D",
                    "temp_c": np.nan,
                    "rh_pct": np.nan,
                    "press_hpa": np.nan,
                    "rad_wm2": np.nan,
                    "righe_csv": 0,
                    "fetched_at": "—",
                }
            )
            continue

        last = sub.iloc[-1]
        ts = last["time_solare_dt"]
        age_min = (now_sol - ts).total_seconds() / 60.0
        rows.append(
            {
                "Stato": _status_badge(age_min),
                "Rete": meta["Rete"],
                "code": code,
                "Stazione": meta["Stazione"],
                "Ruolo": meta["Ruolo"],
                "lat": meta["lat"],
                "lon": meta["lon"],
                "Ultimo Slot": ts,
                "age_min": age_min,
                "Età": _format_age(age_min),
                "ws_kn": last["ws_kn"],
                "ws_kmh": last["ws_kmh"],
                "gust_kn": last["gust_kn"],
                "gust_kmh": last["gust_kmh"],
                "wd_deg": last["wd_deg"],
                "wd_card": _deg_to_card(last["wd_deg"]),
                "temp_c": last["temp_c"],
                "rh_pct": last["rh_pct"],
                "press_hpa": last["press_hpa"],
                "rad_wm2": last["rad_wm2"],
                "righe_csv": int(len(sub)),
                "fetched_at": str(last.get("fetched_at", "—")),
            }
        )
    return pd.DataFrame(rows)


def render_station_map(snapshot: pd.DataFrame, wind_col: str, wind_unit: str) -> go.Figure:
    """Mappa interattiva OpenStreetMap di tutte le stazioni agganciate."""
    map_df = snapshot.dropna(subset=["lat", "lon"]).copy()
    map_df["vento_plot"] = map_df[wind_col].fillna(0.0)
    map_df["marker_size"] = np.clip(map_df["vento_plot"] * 1.1 + 11.0, 11.0, 30.0)
    map_df["ultimo_str"] = map_df["Ultimo Slot"].map(
        lambda x: x.strftime("%d/%m %H:%M") if pd.notna(x) else "Nessun dato"
    )
    map_df["vento_str"] = map_df[wind_col].map(lambda v: f"{v:.1f} {wind_unit}" if pd.notna(v) else "N/D")
    gust_col = "gust_kn" if wind_col == "ws_kn" else "gust_kmh"
    map_df["raffica_str"] = map_df[gust_col].map(lambda v: f"{v:.1f} {wind_unit}" if pd.notna(v) else "N/D")
    map_df["temp_str"] = map_df["temp_c"].map(lambda v: f"{v:.1f} °C" if pd.notna(v) else "N/D")

    common_kwargs = dict(
        lat="lat",
        lon="lon",
        color="vento_plot",
        size="marker_size",
        size_max=22,
        color_continuous_scale="Turbo",
        range_color=[0, 25 if wind_unit == "kn" else 46],
        hover_name="Stazione",
        custom_data=["Rete", "code", "Ruolo", "Stato", "ultimo_str", "vento_str", "raffica_str", "wd_card", "temp_str"],
        zoom=8.0,
        center={"lat": 43.45, "lon": 10.55},
        height=440,
    )

    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(map_df, map_style="open-street-map", **common_kwargs)
    else:
        fig = px.scatter_mapbox(map_df, mapbox_style="open-street-map", **common_kwargs)

    fig.update_traces(
        hovertemplate=(
            "<b>%{hovertext}</b> (%{customdata[1]})<br>"
            "Rete: %{customdata[0]} — %{customdata[3]}<br>"
            "Ruolo: %{customdata[2]}<br>"
            "Ultimo slot (Solare): %{customdata[4]}<br>"
            "Vento: <b>%{customdata[5]}</b> (%{customdata[7]}) | Raffica: %{customdata[6]}<br>"
            "Temp: %{customdata[8]}<extra></extra>"
        )
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=8, b=0),
        coloraxis_colorbar=dict(title=f"Vento ({wind_unit})", len=0.75),
    )
    return fig


def render_wind_rose(df_st: pd.DataFrame, station_name: str, wind_col: str, wind_unit: str) -> go.Figure:
    """Rosa dei venti polare a 16 settori per una stazione nella finestra selezionata."""
    valid = df_st.dropna(subset=["wd_deg", wind_col]).copy()
    fig = go.Figure()
    if valid.empty:
        fig.add_annotation(text="Nessun dato direzione/velocità nella finestra", showarrow=False)
        fig.update_layout(height=360)
        return fig

    dirs_16 = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSO", "SO", "OSO", "O", "ONO", "NO", "NNO"]
    valid["sector"] = valid["wd_deg"].map(lambda d: dirs_16[int((float(d) + 11.25) // 22.5) % 16])

    if wind_unit == "kn":
        bins = [0, 5, 10, 15, 20, 100]
        labels = ["0–5 kn", "5–10 kn", "10–15 kn", "15–20 kn", ">20 kn"]
    else:
        bins = [0, 10, 20, 30, 40, 200]
        labels = ["0–10 km/h", "10–20 km/h", "20–30 km/h", "30–40 km/h", ">40 km/h"]

    colors = ["#9ecae1", "#4292c6", "#2ca25f", "#feb24c", "#e31a1c"]
    valid["speed_bin"] = pd.cut(valid[wind_col], bins=bins, labels=labels, include_lowest=True)
    total = len(valid)

    for lbl, col in zip(labels, colors):
        counts = valid[valid["speed_bin"] == lbl]["sector"].value_counts()
        pcts = [round(counts.get(d, 0) * 100.0 / total, 1) for d in dirs_16]
        fig.add_trace(
            go.Barpolar(
                r=pcts,
                theta=dirs_16,
                name=lbl,
                marker_color=col,
                hovertemplate="%{theta} — " + lbl + ": %{r:.1f}%<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"Rosa dei Venti — {station_name} (n={total} slot)",
        height=380,
        margin=dict(l=30, r=30, t=45, b=20),
        polar=dict(
            angularaxis=dict(direction="clockwise", rotation=90),
            radialaxis=dict(ticksuffix="%"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Dashboard Stazioni Meteo Vada — Rete Completa",
        page_icon="🌬️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.1rem; padding-bottom: 1.2rem; }
          div[data-testid="stMetricValue"] { font-size: 1.55rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    now_sol = now_solare_naive()
    df_all, registry, src_label = load_all_stations_data(
        VADA_CSV,
        SENTINELS_CSV,
        _file_mtime(VADA_CSV),
        _file_mtime(SENTINELS_CSV),
    )

    # ==========================================================================
    # HEADER
    # ==========================================================================
    col_hdr, col_btn = st.columns([4.5, 1.0], vertical_alignment="bottom")
    with col_hdr:
        st.title("Dashboard Stazioni Meteo — Rete Vada")
        last_global = df_all["time_solare_dt"].max() if not df_all.empty else None
        last_str = last_global.strftime("%d/%m/%Y %H:%M") if pd.notna(last_global) else "N/D"
        st.caption(
            f"Ora Solare corrente (`Etc/GMT-1`): **{now_sol.strftime('%d/%m/%Y %H:%M')}**  •  "
            f"Ultimo dato nei CSV: **{last_str}**  •  "
            f"Sorgente CSV: **{src_label}** (cache 15m)"
        )
    with col_btn:
        if st.button("↻ Ricarica CSV", use_container_width=True):
            load_all_stations_data.clear()
            st.rerun()

    # ==========================================================================
    # SIDEBAR FILTRI
    # ==========================================================================
    with st.sidebar:
        st.header("Filtri Dashboard")

        wind_unit = st.radio("Unità velocità vento", options=["kn", "km/h"], index=0, horizontal=True)
        wind_col = "ws_kn" if wind_unit == "kn" else "ws_kmh"
        gust_col = "gust_kn" if wind_unit == "kn" else "gust_kmh"

        all_networks = list(registry["Rete"].unique())
        sel_networks = st.multiselect("Reti", options=all_networks, default=all_networks)

        avail_stations = registry[registry["Rete"].isin(sel_networks)]["Stazione"].tolist()
        sel_stations = st.multiselect("Stazioni", options=avail_stations, default=avail_stations)

        window_opt = st.selectbox(
            "Finestra temporale grafici",
            options=["Ultime 6h", "Ultime 12h", "Ultime 24h", "Ultime 48h", "Ultimi 7 giorni", "Tutto lo storico"],
            index=2,
            help="Calcolata a ritroso rispetto all'ultimo timestamp disponibile nei CSV.",
        )

        show_gusts = st.checkbox("Sovrapponi raffiche sul grafico vento", value=True)
        ref_line_default = 12.0 if wind_unit == "kn" else 22.0
        ref_wind = st.number_input(
            f"Soglia riferimento vento ({wind_unit})",
            min_value=0.0,
            max_value=80.0,
            value=ref_line_default,
            step=1.0,
        )

        with st.expander("Soglie & Assunzioni", expanded=False):
            st.markdown(
                f"""
                - **Fuso orario**: sempre Ora Solare Italiana (`Etc/GMT-1`, mai UTC/CEST).
                - **Stato stazione** (rispetto all'ora solare corrente):
                  - 🟢 **Online**: età ≤ `{ONLINE_MAX_MIN} min`
                  - 🟡 **Ritardo**: `{ONLINE_MAX_MIN} min` – `{DELAY_MAX_MIN // 60}h`
                  - 🔴 **Stale**: > `{DELAY_MAX_MIN // 60}h`
                  - ⚪ **Assente**: nessuna riga nel CSV
                - **Sorgenti CSV**:
                  - `{VADA_CSV}`
                  - `{SENTINELS_CSV}`
                """
            )

    if df_all.empty:
        st.warning("Nessun dato trovato nei CSV `data/live/vada_lamma_15m.csv` e `data/live/sentinels_15m.csv`.")
        return

    # Snapshot completo (tutte le 10 stazioni) + filtrato per rete/stazione
    snapshot_all = build_latest_snapshot(df_all, registry, now_sol)
    snapshot = snapshot_all[snapshot_all["Stazione"].isin(sel_stations)].copy()

    # Finestra temporale ancorata all'ultimo dato presente
    max_dt = df_all["time_solare_dt"].max()
    window_map = {
        "Ultime 6h": timedelta(hours=6),
        "Ultime 12h": timedelta(hours=12),
        "Ultime 24h": timedelta(hours=24),
        "Ultime 48h": timedelta(hours=48),
        "Ultimi 7 giorni": timedelta(days=7),
    }
    if window_opt in window_map:
        min_dt = max_dt - window_map[window_opt]
        df_win = df_all[(df_all["time_solare_dt"] >= min_dt) & (df_all["Stazione"].isin(sel_stations))].copy()
    else:
        df_win = df_all[df_all["Stazione"].isin(sel_stations)].copy()

    # ==========================================================================
    # KPI RIEPILOGATIVI + DIAGNOSTICA MESOSCALA
    # ==========================================================================
    n_with_data = int((snapshot_all["righe_csv"] > 0).sum())
    n_total = len(snapshot_all)
    n_online = int((snapshot_all["Stato"] == "🟢 Online").sum())

    vada_row = snapshot_all[snapshot_all["code"] == VADA_STATION_ID].iloc[0]
    vada_ws = vada_row[wind_col]
    vada_ws_str = f"{vada_ws:.1f} {wind_unit} ({vada_row['wd_card']})" if pd.notna(vada_ws) else "N/D"
    vada_ts_str = vada_row["Ultimo Slot"].strftime("%d/%m %H:%M") if pd.notna(vada_row["Ultimo Slot"]) else "—"

    valid_ws = snapshot_all.dropna(subset=[wind_col])
    if not valid_ws.empty:
        top_row = valid_ws.loc[valid_ws[wind_col].idxmax()]
        peak_str = f"{top_row[wind_col]:.1f} {wind_unit}"
        peak_delta = f"{top_row['Stazione']} ({top_row['wd_card']})"
    else:
        peak_str, peak_delta = "N/D", "—"

    # Diagnostica mesoscala dalle sentinelle MNW (solo se letture sincronizzate entro 90 min)
    mnw_latest = snapshot_all[(snapshot_all["Rete"] == "MeteoNetwork") & snapshot_all["Ultimo Slot"].notna()].copy()
    if not mnw_latest.empty:
        mnw_max_ts = mnw_latest["Ultimo Slot"].max()
        mnw_synced = mnw_latest[(mnw_max_ts - mnw_latest["Ultimo Slot"]).dt.total_seconds() <= 90 * 60].copy()
        mnw_synced["smlp_hpa"] = mnw_synced["press_hpa"]
        meso = compute_mesoscale_diagnostics(mnw_synced)
    else:
        meso = {}

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Stazioni con dati", f"{n_with_data} / {n_total}", f"{n_online} online (≤{ONLINE_MAX_MIN}m)")
    c2.metric("Vada (3950)", vada_ws_str, f"Slot {vada_ts_str}")
    c3.metric("Picco Vento Rete", peak_str, peak_delta)
    if "delta_t_c" in meso:
        c4.metric(f"ΔT ({meso['delta_t_ref']})", f"{meso['delta_t_c']:+.1f} °C", meso["delta_t_regime"])
    else:
        c4.metric("ΔT Terra-Mare", "N/D", "MNW non sincronizzate (≤90m)")
    if "delta_p_hpa" in meso:
        c5.metric(f"ΔP ({meso['delta_p_ref']})", f"{meso['delta_p_hpa']:+.1f} hPa", meso["delta_p_regime"])
    else:
        c5.metric("ΔP Interno-Costa", "N/D", "MNW non sincronizzate (≤90m)")

    st.divider()

    # ==========================================================================
    # SEZIONE 1: TABELLA STATO ATTUALE + MAPPA
    # ==========================================================================
    col_tbl, col_map = st.columns([1.45, 1.0], gap="medium")

    with col_tbl:
        st.subheader("Stato Ultima Rilevazione (Tutte le Stazioni)")
        disp = pd.DataFrame(
            {
                "Stato": snapshot["Stato"],
                "Rete": snapshot["Rete"],
                "Codice": snapshot["code"],
                "Stazione": snapshot["Stazione"],
                "Ultimo Slot": snapshot["Ultimo Slot"].map(
                    lambda x: x.strftime("%d/%m %H:%M") if pd.notna(x) else "—"
                ),
                "Età": snapshot["Età"],
                f"Vento ({wind_unit})": snapshot[wind_col].round(1),
                f"Raffica ({wind_unit})": snapshot[gust_col].round(1),
                "Dir": snapshot.apply(
                    lambda r: f"{r['wd_card']} ({int(round(r['wd_deg']))}°)" if pd.notna(r["wd_deg"]) else "N/D",
                    axis=1,
                ),
                "Temp (°C)": snapshot["temp_c"].round(1),
                "UR (%)": snapshot["rh_pct"].round(0),
                "Press (hPa)": snapshot["press_hpa"].round(1),
                "Rad (W/m²)": snapshot["rad_wm2"].round(0),
                "Righe": snapshot["righe_csv"],
            }
        )
        st.dataframe(
            disp,
            use_container_width=True,
            hide_index=True,
            height=440,
            column_config={
                f"Vento ({wind_unit})": st.column_config.NumberColumn(format="%.1f"),
                f"Raffica ({wind_unit})": st.column_config.NumberColumn(format="%.1f"),
                "Temp (°C)": st.column_config.NumberColumn(format="%.1f"),
                "UR (%)": st.column_config.NumberColumn(format="%.0f"),
                "Press (hPa)": st.column_config.NumberColumn(format="%.1f"),
                "Rad (W/m²)": st.column_config.NumberColumn(format="%.0f"),
            },
        )

    with col_map:
        st.subheader("Mappa Stazioni Agganciate")
        st.plotly_chart(
            render_station_map(snapshot, wind_col, wind_unit),
            use_container_width=True,
        )

    st.divider()

    # ==========================================================================
    # SEZIONE 2: GRAFICI MULTI-STAZIONE (TAB)
    # ==========================================================================
    tab_wind, tab_dir, tab_meteo, tab_health = st.tabs(
        [
            "🌬️ Vento & Raffiche",
            "🧭 Direzione & Rosa dei Venti",
            "🌡️ Temp / UR / Pressione / Radiazione",
            "🩺 Copertura & Qualità CSV",
        ]
    )

    with tab_wind:
        if df_win.empty:
            st.info("Nessun dato nella finestra temporale selezionata.")
        else:
            fig_w = go.Figure()
            palette = px.colors.qualitative.Plotly
            stations_in_win = [s for s in sel_stations if s in set(df_win["Stazione"])]
            for idx, st_name in enumerate(stations_in_win):
                sub = df_win[df_win["Stazione"] == st_name].sort_values("time_solare_dt")
                color = palette[idx % len(palette)]
                is_vada = st_name.startswith("Vada")
                fig_w.add_trace(
                    go.Scatter(
                        x=sub["time_solare_dt"],
                        y=sub[wind_col],
                        mode="lines+markers" if len(sub) <= 30 else "lines",
                        name=st_name,
                        line=dict(width=3.2 if is_vada else 1.9, color=color),
                        marker=dict(size=6 if is_vada else 4),
                        hovertemplate=f"<b>{st_name}</b><br>%{{x|%d/%m %H:%M}}<br>Vento: %{{y:.1f}} {wind_unit}<extra></extra>",
                    )
                )
                if show_gusts and sub[gust_col].notna().any():
                    fig_w.add_trace(
                        go.Scatter(
                            x=sub["time_solare_dt"],
                            y=sub[gust_col],
                            mode="lines",
                            name=f"{st_name} (raffica)",
                            line=dict(width=1.2, dash="dot", color=color),
                            opacity=0.6,
                            legendgroup=st_name,
                            showlegend=False,
                            hovertemplate=f"<b>{st_name} (raffica)</b><br>%{{x|%d/%m %H:%M}}<br>Raffica: %{{y:.1f}} {wind_unit}<extra></extra>",
                        )
                    )
            if ref_wind > 0:
                fig_w.add_hline(
                    y=ref_wind,
                    line_dash="dash",
                    line_color="#d62728",
                    opacity=0.6,
                    annotation_text=f"Soglia {ref_wind:.0f} {wind_unit}",
                    annotation_position="top left",
                )
            fig_w.update_layout(
                height=430,
                hovermode="x unified",
                xaxis_title="Ora Solare (Etc/GMT-1)",
                yaxis_title=f"Velocità vento ({wind_unit})",
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_w, use_container_width=True)

    with tab_dir:
        c_dir_ts, c_dir_rose = st.columns([1.45, 1.0], gap="medium")
        with c_dir_ts:
            df_dir = df_win.dropna(subset=["wd_deg"])
            if df_dir.empty:
                st.info("Nessun dato direzione vento nella finestra selezionata.")
            else:
                fig_d = px.scatter(
                    df_dir,
                    x="time_solare_dt",
                    y="wd_deg",
                    color="Stazione",
                    hover_data={"wd_card": True, wind_col: ":.1f"},
                    height=380,
                )
                fig_d.update_traces(marker=dict(size=6, opacity=0.85))
                fig_d.update_layout(
                    xaxis_title="Ora Solare (Etc/GMT-1)",
                    yaxis_title="Direzione (°)",
                    yaxis=dict(
                        range=[-5, 365],
                        tickvals=[0, 45, 90, 135, 180, 225, 270, 315, 360],
                        ticktext=["0° N", "45° NE", "90° E", "135° SE", "180° S", "225° SO", "270° O", "315° NO", "360° N"],
                    ),
                    margin=dict(l=10, r=10, t=20, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_d, use_container_width=True)
        with c_dir_rose:
            rose_options = [s for s in sel_stations if s in set(df_win["Stazione"])]
            if rose_options:
                rose_st = st.selectbox("Stazione per Rosa dei Venti", options=rose_options, index=0)
                st.plotly_chart(
                    render_wind_rose(df_win[df_win["Stazione"] == rose_st], rose_st, wind_col, wind_unit),
                    use_container_width=True,
                )
            else:
                st.info("Seleziona almeno una stazione con dati.")

    with tab_meteo:
        m1, m2 = st.columns(2)
        with m1:
            df_t = df_win.dropna(subset=["temp_c"])
            if not df_t.empty:
                fig_t = px.line(
                    df_t,
                    x="time_solare_dt",
                    y="temp_c",
                    color="Stazione",
                    title="Temperatura (°C)",
                    height=320,
                )
                fig_t.update_layout(
                    xaxis_title="Ora Solare (Etc/GMT-1)",
                    yaxis_title="°C",
                    hovermode="x unified",
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_t, use_container_width=True)
            else:
                st.info("Nessun dato temperatura nella finestra.")

            df_p = df_win.dropna(subset=["press_hpa"])
            if not df_p.empty:
                fig_p = px.line(
                    df_p,
                    x="time_solare_dt",
                    y="press_hpa",
                    color="Stazione",
                    title="Pressione Atmosferica (hPa)",
                    height=320,
                )
                fig_p.update_layout(
                    xaxis_title="Ora Solare (Etc/GMT-1)",
                    yaxis_title="hPa",
                    hovermode="x unified",
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_p, use_container_width=True)
            else:
                st.info("Nessun dato pressione nella finestra.")

        with m2:
            df_rh = df_win.dropna(subset=["rh_pct"])
            if not df_rh.empty:
                fig_rh = px.line(
                    df_rh,
                    x="time_solare_dt",
                    y="rh_pct",
                    color="Stazione",
                    title="Umidità Relativa (%)",
                    height=320,
                )
                fig_rh.update_layout(
                    xaxis_title="Ora Solare (Etc/GMT-1)",
                    yaxis_title="%",
                    yaxis=dict(range=[0, 105]),
                    hovermode="x unified",
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_rh, use_container_width=True)
            else:
                st.info("Nessun dato umidità nella finestra.")

            df_rad = df_win.dropna(subset=["rad_wm2"])
            if not df_rad.empty:
                fig_rad = px.line(
                    df_rad,
                    x="time_solare_dt",
                    y="rad_wm2",
                    color="Stazione",
                    title="Radiazione Solare Globale (W/m²)",
                    height=320,
                )
                fig_rad.update_layout(
                    xaxis_title="Ora Solare (Etc/GMT-1)",
                    yaxis_title="W/m²",
                    hovermode="x unified",
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_rad, use_container_width=True)
            else:
                st.info("Nessun dato radiazione nella finestra.")

    with tab_health:
        st.markdown("#### Copertura Giornaliera (slot da 15m per stazione — intero archivio CSV)")
        df_cov = df_all.copy()
        df_cov["giorno"] = df_cov["time_solare_dt"].dt.strftime("%Y-%m-%d")
        piv = df_cov.pivot_table(index="Stazione", columns="giorno", values="time_solare_dt", aggfunc="count", fill_value=0)
        # Includi anche stazioni con 0 righe
        for st_name in registry["Stazione"]:
            if st_name not in piv.index:
                piv.loc[st_name] = 0
        piv = piv.reindex(registry["Stazione"])
        fig_cov = px.imshow(
            piv,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="YlGnBu",
            zmin=0,
            zmax=96,
            labels=dict(x="Giorno (Ora Solare)", y="Stazione", color="Slot / 96"),
            height=360,
        )
        fig_cov.update_layout(margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(fig_cov, use_container_width=True)

        st.markdown("#### Completezza Sensori per Stazione (% valori non nulli)")
        comp_rows = []
        for _, meta in registry.iterrows():
            sub = df_all[df_all["code"] == meta["code"]]
            rec = {
                "Rete": meta["Rete"],
                "Codice": meta["code"],
                "Stazione": meta["Stazione"],
                "Slot totali": len(sub),
                "Primo slot": sub["time_solare_dt"].min().strftime("%d/%m %H:%M") if not sub.empty else "—",
                "Ultimo slot": sub["time_solare_dt"].max().strftime("%d/%m %H:%M") if not sub.empty else "—",
            }
            for col, lbl in [
                ("ws_kn", "Vento %"),
                ("gust_kn", "Raffica %"),
                ("wd_deg", "Dir %"),
                ("temp_c", "Temp %"),
                ("rh_pct", "UR %"),
                ("press_hpa", "Press %"),
                ("rad_wm2", "Rad %"),
            ]:
                rec[lbl] = round(sub[col].notna().mean() * 100.0, 0) if not sub.empty else 0.0
            comp_rows.append(rec)
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    st.divider()

    # ==========================================================================
    # SEZIONE 3: DETTAGLIO SINGOLA STAZIONE & EXPORT
    # ==========================================================================
    st.subheader("Dettaglio Singola Stazione & Export")
    detail_opts = [s for s in sel_stations if s in set(df_all["Stazione"])]
    if detail_opts:
        sel_detail = st.selectbox("Seleziona stazione", options=detail_opts, index=0)
        sub_d = df_win[df_win["Stazione"] == sel_detail].sort_values("time_solare_dt")

        if not sub_d.empty:
            fig_det = make_subplots(specs=[[{"secondary_y": True}]])
            fig_det.add_trace(
                go.Scatter(
                    x=sub_d["time_solare_dt"],
                    y=sub_d[wind_col],
                    name=f"Vento ({wind_unit})",
                    line=dict(color="#1f77b4", width=2.4),
                ),
                secondary_y=False,
            )
            if sub_d[gust_col].notna().any():
                fig_det.add_trace(
                    go.Scatter(
                        x=sub_d["time_solare_dt"],
                        y=sub_d[gust_col],
                        name=f"Raffica ({wind_unit})",
                        line=dict(color="#ff7f0e", width=1.6, dash="dot"),
                    ),
                    secondary_y=False,
                )
            if sub_d["temp_c"].notna().any():
                fig_det.add_trace(
                    go.Scatter(
                        x=sub_d["time_solare_dt"],
                        y=sub_d["temp_c"],
                        name="Temperatura (°C)",
                        line=dict(color="#d62728", width=1.8),
                    ),
                    secondary_y=True,
                )
            fig_det.update_layout(
                height=340,
                hovermode="x unified",
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            fig_det.update_xaxes(title_text="Ora Solare (Etc/GMT-1)")
            fig_det.update_yaxes(title_text=f"Vento ({wind_unit})", secondary_y=False)
            fig_det.update_yaxes(title_text="Temperatura (°C)", secondary_y=True)
            st.plotly_chart(fig_det, use_container_width=True)

            exp_cols = [
                "time_solare",
                "Rete",
                "code",
                "Stazione",
                "ws_kn",
                "ws_kmh",
                "gust_kn",
                "gust_kmh",
                "wd_deg",
                "wd_card",
                "temp_c",
                "rh_pct",
                "press_hpa",
                "rad_wm2",
                "fetched_at",
            ]
            csv_bytes = sub_d[[c for c in exp_cols if c in sub_d.columns]].to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"⬇️ Scarica CSV ({sel_detail} — {len(sub_d)} righe)",
                data=csv_bytes,
                file_name=f"stazione_{sub_d.iloc[0]['code']}_ora_solare.csv",
                mime="text/csv",
            )
        else:
            st.info(f"Nessun dato per {sel_detail} nella finestra '{window_opt}'.")


if __name__ == "__main__":
    main()

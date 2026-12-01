from datetime import date, timedelta

import streamlit as st
import streamlit.components.v1 as components

from src.simulator_15m import (
    build_day_simulation_payload,
    now_solare_naive,
    render_simulator_html,
)

st.set_page_config(
    page_title="Vada Simulatore 15m — Maestrale 3D + Nowcaster v3",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Riduce margini superflui di Streamlit per massimizzare lo spazio del grafico
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.0rem; padding-bottom: 0.5rem; max-width: 1240px; }
      header[data-testid="stHeader"] { height: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_simulation(date_str: str) -> dict:
    return build_day_simulation_payload(date_str)


now_sol = now_solare_naive()
today_sol = now_sol.date()
default_day = today_sol if now_sol.hour >= 9 else (today_sol - timedelta(days=1))

col_title, col_date, col_btn = st.columns([3.2, 1.4, 0.8], vertical_alignment="bottom")

with col_title:
    st.markdown("### Simulatore Vada 15m × 15m (Ora Solare `Etc/GMT-1`)")

with col_date:
    selected_date = st.date_input(
        "Giorno da simulare",
        value=default_day,
        min_value=date(2024, 5, 1),
        max_value=today_sol,
        format="DD/MM/YYYY",
    )

with col_btn:
    if st.button("↻ Aggiorna", use_container_width=True):
        _cached_simulation.clear()

date_str = selected_date.strftime("%Y-%m-%d")

try:
    with st.spinner(f"Caricamento dati reali Vada 3950 + NWP 3D per il {selected_date.strftime('%d/%m/%Y')}..."):
        payload = _cached_simulation(date_str)

    st.caption(f"Sorgenti: {payload['source_info']}  •  Frame causali: {len(payload['f'])} (passo 15m)")
    html = render_simulator_html(payload)
    components.html(html, height=740, scrolling=True)
except Exception as exc:
    st.error(f"Impossibile simulare il {selected_date.strftime('%d/%m/%Y')}: {exc}")
    st.info(
        "Suggerimento: verifica che la stazione LaMMA 3950 (Vada) abbia pubblicato i dati per la data scelta "
        "o prova una giornata precedente."
    )

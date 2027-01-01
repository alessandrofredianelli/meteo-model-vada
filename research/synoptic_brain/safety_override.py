"""
Modulo Safety Override Osservativo (T03 — Risveglio Causale Front Dynamics Tracker)
====================================================================================
Valuta esclusivamente segnali osservativi causali in tempo reale (`<= t_now`, `Etc/GMT-1`)
per risvegliare il `Front Dynamics Tracker (15m)` anche quando la probabilita sinottica
`P(R2)` del mattino era inferiore alla soglia `thr_front_trigger`.

Tre canali indipendenti + guardia fisica anti-termico:
  - Canale A (`baric_dp3h`): forte variazione barica |dP_3h| (Vada LaMMA, CFR Cecina, METAR)
  - Canale B (`upwind_wind_shift`): rotazione brusca vento (>=50 deg) + vento/raffica tesi su
    Vada o sentinella sopravvento Gorgona/METAR, con guardia anti-rotazione termica serena (R5->R1)
  - Canale C (`precip_radar_sky`): Radar DPC VMI >= 20 dBZ entro 150 km (hook T01), METAR RA/TS,
    pioggia locale o crollo radiativo diurno improvviso (`CSI_obs`) in contesto barico depresso.

Tutte le soglie provengono da `router_config.SAFETY_OVERRIDE_THRESHOLDS` (Regola 4 GEMINI.md).
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

import router_config as rcfg


def _finite(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def evaluate_safety_override(
    obs: dict[str, Any],
    month: int,
    thr: dict[str, Any] = rcfg.SAFETY_OVERRIDE_THRESHOLDS,
) -> dict[str, Any]:
    """
    Evaluate strictly causal observational Safety Override at a single timestamp `t_now`.

    Expected optional keys in `obs` (any missing key is gracefully ignored):
      - Vada LaMMA: `obs_vada_ws_1h`, `obs_vada_wg_1h`, `obs_vada_wd_1h`, `obs_vada_p_1h`,
        `obs_vada_dp3h`, `obs_vada_wshift_3h`, `obs_vada_csi_1h`, `obs_vada_csi_drop_2h`,
        `ghi_clearsky_wm2`
      - CFR Gorgona (upwind WNW): `obs_gorg_ws_1h`, `obs_gorg_wd_1h`, `obs_gorg_wshift_3h`
      - CFR Cecina: `obs_cec_dp3h`, `obs_cec_p_1h`
      - Live Front Tracker / External hooks (optional):
        `radar_vmi_max_150km_dbz`, `radar_band_area_km2`, `precip_obs_1h_mm`, `precip_obs_3h_mm`,
        `metar_n_dp_drop`, `metar_n_wind_shift`, `metar_n_precip`, `metar_max_abs_dp3h`

    Returns dict:
      {
        "active": bool,
        "severity": "NONE" | "SOFT" | "HARD",
        "triggers": list[str],
        "thermal_guard_applied": bool,
        "diagnostics": dict
      }
    """
    ws_v = _finite(obs.get("obs_vada_ws_1h"))
    wg_v = _finite(obs.get("obs_vada_wg_1h"))
    wd_v = _finite(obs.get("obs_vada_wd_1h"))
    p_v = _finite(obs.get("obs_vada_p_1h"))
    p_c = _finite(obs.get("obs_cec_p_1h"))
    p_eff = p_v if p_v is not None else p_c

    dp3_v = _finite(obs.get("obs_vada_dp3h"))
    dp3_c = _finite(obs.get("obs_cec_dp3h"))
    dp3_metar = _finite(obs.get("metar_max_abs_dp3h"))
    # Primary local barometer: Vada (0.1 hPa res), fallback to Cecina (1 hPa integer) only if Vada missing
    dp3_local = dp3_v if dp3_v is not None else dp3_c
    abs_dp3_candidates = [abs(x) for x in (dp3_local, dp3_metar) if x is not None]
    max_abs_dp3 = max(abs_dp3_candidates) if abs_dp3_candidates else 0.0

    wshift_v = _finite(obs.get("obs_vada_wshift_3h")) or 0.0
    wshift_g = _finite(obs.get("obs_gorg_wshift_3h")) or 0.0
    ws_g = _finite(obs.get("obs_gorg_ws_1h"))
    wd_g = _finite(obs.get("obs_gorg_wd_1h"))

    csi = _finite(obs.get("obs_vada_csi_1h"))
    csi_drop_2h = _finite(obs.get("obs_vada_csi_drop_2h"))  # negative when sky darkens
    ghi_cs = _finite(obs.get("ghi_clearsky_wm2")) or 0.0

    radar_dbz = _finite(obs.get("radar_vmi_max_150km_dbz"))
    radar_area = _finite(obs.get("radar_band_area_km2"))
    precip_1h = _finite(obs.get("precip_obs_1h_mm"))
    precip_3h = _finite(obs.get("precip_obs_3h_mm"))
    metar_dp_n = int(obs.get("metar_n_dp_drop") or 0)
    metar_ws_n = int(obs.get("metar_n_wind_shift") or 0)
    metar_pr_n = int(obs.get("metar_n_precip") or 0)

    sky_not_clear = (csi is None) or (csi <= thr["sky_not_clear_csi_max"])
    sky_overcast = (csi is not None) and (csi <= thr["dp3h_fall_overcast_csi"])

    triggers: list[str] = []
    hard_flag = False
    thermal_guard_applied = False

    # ------------------------------------------------------------------
    # Canale A — Anomalia Barica (Caduta Prefrontale / Shock Barico Non Sereno)
    # ------------------------------------------------------------------
    if max_abs_dp3 >= thr["dp3h_extreme_hpa"] and (p_eff is None or p_eff <= thr["dp3h_extreme_p_max_hpa"]) and sky_not_clear:
        triggers.append("A_baric_shock")
        hard_flag = True
    elif dp3_local is not None and dp3_local <= thr["dp3h_fall_hpa"]:
        baric_context = (
            (p_eff is not None and p_eff <= thr["dp3h_fall_p_max_hpa"])
            or sky_overcast
            or (metar_dp_n >= thr["metar_dp_drop_min_stations"])
        )
        if baric_context:
            triggers.append("A_baric_fall")
            if p_eff is not None and p_eff <= thr["wshift_support_p_max_hpa"] and sky_not_clear:
                hard_flag = True
    elif metar_dp_n >= thr["metar_dp_drop_min_stations"] and (
        (p_eff is not None and p_eff <= thr["dp3h_extreme_p_max_hpa"])
        or metar_pr_n >= 1
    ):
        triggers.append("A_metar_baric_ring")

    # ------------------------------------------------------------------
    # Canale B — Wind-Shift Sopravvento / Mesoscala + Guardia Anti-Termico
    # ------------------------------------------------------------------
    has_strong_wind_v = (
        (wg_v is not None and wg_v >= thr["wshift_gust_min_kn"])
        or (ws_v is not None and ws_v >= thr["wshift_ws_min_kn"])
    )
    has_strong_wind_g = (ws_g is not None and ws_g >= thr["wshift_gorg_ws_min_kn"])

    vada_shift_hit = (wshift_v >= thr["wshift_3h_min_deg"]) and has_strong_wind_v
    gorg_shift_hit = (wshift_g >= thr["wshift_3h_min_deg"]) and has_strong_wind_g
    metar_shift_hit = (metar_ws_n >= 2)

    if vada_shift_hit or gorg_shift_hit or metar_shift_hit:
        # Guardia anti-rotazione termica serena (Apr-Ott R5/R6 -> R1 Maestrale sereno)
        is_warm_month = month in rcfg.THERMAL_REGIME_CONFIG["warm_months"]
        wd_now = wd_v if wd_v is not None else wd_g
        in_nw_sector = (
            wd_now is not None
            and thr["thermal_guard_wd_min"] <= wd_now <= thr["thermal_guard_wd_max"]
        )
        sky_clear = (csi is not None and csi >= thr["thermal_guard_csi_min"])
        pressure_calm = (max_abs_dp3 < thr["thermal_guard_dp3h_max_hpa"])
        no_wet = (
            (precip_1h is None or precip_1h < 0.2)
            and (precip_3h is None or precip_3h < 0.5)
            and (radar_dbz is None or radar_dbz < thr["radar_vmi_min_dbz"])
            and (metar_pr_n == 0)
        )

        if is_warm_month and in_nw_sector and sky_clear and pressure_calm and no_wet and not metar_shift_hit:
            thermal_guard_applied = True
        else:
            frontal_support = (
                (sky_not_clear and max_abs_dp3 >= thr["wshift_support_dp3h_hpa"])
                or (p_eff is not None and p_eff <= thr["wshift_support_p_max_hpa"] and sky_overcast)
                or (precip_1h is not None and precip_1h >= 0.3)
                or (radar_dbz is not None and radar_dbz >= thr["radar_vmi_min_dbz"])
                or (metar_pr_n >= 1)
            )
            if frontal_support:
                if vada_shift_hit:
                    triggers.append("B_vada_wind_shift")
                if gorg_shift_hit:
                    triggers.append("B_gorgona_upwind_shift")
                if metar_shift_hit:
                    triggers.append("B_metar_wind_shift")
                if (max_abs_dp3 >= abs(thr["dp3h_fall_hpa"])) or (precip_1h is not None and precip_1h >= 0.5):
                    hard_flag = True

    # ------------------------------------------------------------------
    # Canale C — Precipitazione / Radar DPC / Crollo Radiazione
    # ------------------------------------------------------------------
    if radar_dbz is not None and radar_dbz >= thr["radar_vmi_min_dbz"]:
        if radar_area is None or radar_area >= thr["radar_band_area_min_km2"]:
            triggers.append("C_radar_dpc_vmi")
            hard_flag = True

    if metar_pr_n >= thr["metar_precip_min_stations"]:
        triggers.append("C_metar_precip")
        hard_flag = True

    if (precip_1h is not None and precip_1h >= thr["precip_obs_1h_min_mm"]) or (
        precip_3h is not None and precip_3h >= thr["precip_obs_3h_min_mm"]
    ):
        triggers.append("C_precip_local")
        hard_flag = True

    # Proxy osservativo diurno di fronte/temporale in ingresso (crollo radiazione + pressione bassa + vento)
    if (
        ghi_cs >= thr["csi_collapse_clearsky_min_wm2"]
        and csi is not None and csi <= thr["csi_collapse_csi_max"]
        and csi_drop_2h is not None and csi_drop_2h <= -thr["csi_collapse_drop_2h_min"]
        and p_eff is not None and p_eff <= thr["csi_collapse_p_max_hpa"]
        and ws_v is not None and ws_v >= thr["csi_collapse_ws_min_kn"]
    ):
        triggers.append("C_radiation_collapse")

    active = len(triggers) > 0
    if not active:
        severity = "NONE"
    elif hard_flag or len(triggers) >= 2:
        severity = "HARD"
    else:
        severity = "SOFT"

    return {
        "active": active,
        "severity": severity,
        "triggers": triggers,
        "thermal_guard_applied": thermal_guard_applied,
        "diagnostics": {
            "dp3h_local_hpa": round(dp3_local, 2) if dp3_local is not None else None,
            "max_abs_dp3h_hpa": round(max_abs_dp3, 2),
            "vada_wshift_3h_deg": round(wshift_v, 1),
            "gorg_wshift_3h_deg": round(wshift_g, 1),
            "p_eff_hpa": round(p_eff, 1) if p_eff is not None else None,
            "csi_obs_1h": round(csi, 2) if csi is not None else None,
            "radar_vmi_dbz": round(radar_dbz, 1) if radar_dbz is not None else None,
        },
    }


def evaluate_safety_override_series(
    sent_df: pd.DataFrame,
    thr: dict[str, Any] = rcfg.SAFETY_OVERRIDE_THRESHOLDS,
) -> pd.DataFrame:
    """Batch-evaluate Safety Override over a causal sentinel dataframe (hourly/30m)."""
    months = pd.to_datetime(sent_df["dt"]).dt.month.values
    records = sent_df.to_dict(orient="records")
    out_active = []
    out_sev = []
    out_trig = []
    out_guard = []
    for rec, m in zip(records, months):
        res = evaluate_safety_override(rec, int(m), thr=thr)
        out_active.append(res["active"])
        out_sev.append(res["severity"])
        out_trig.append("+".join(res["triggers"]))
        out_guard.append(res["thermal_guard_applied"])
    res_df = pd.DataFrame({
        "dt": sent_df["dt"].values,
        "date": sent_df["date"].values,
        "hour_float": sent_df["hour_float"].values,
        "override_active": out_active,
        "override_severity": out_sev,
        "override_triggers": out_trig,
        "thermal_guard_applied": out_guard,
    })
    return res_df


def extract_override_hooks_from_t01(t01_snapshot: dict[str, Any]) -> dict[str, Any]:
    """
    Adapter plug-and-play: estrae i campi live Radar DPC + anello METAR dall'output
    di `research/front_tracker/front_engine.py` (T01) per passarli direttamente a
    `evaluate_safety_override(..., external_override_hooks=...)`.
    """
    r_sum = t01_snapshot.get("radar_summary") or {}
    m_sum = t01_snapshot.get("metar_summary") or {}
    m_st = t01_snapshot.get("metar_stations") or []
    dp_vals = [abs(float(s["dp_3h_hpa"])) for s in m_st if s.get("dp_3h_hpa") is not None]
    return {
        "radar_vmi_max_150km_dbz": r_sum.get("max_vmi_dbz"),
        "radar_band_area_km2": r_sum.get("active_area_km2"),
        "metar_n_dp_drop": m_sum.get("n_dp_drop", 0),
        "metar_n_wind_shift": m_sum.get("n_wind_shift", 0),
        "metar_n_precip": m_sum.get("n_precip", 0),
        "metar_max_abs_dp3h": max(dp_vals) if dp_vals else None,
    }


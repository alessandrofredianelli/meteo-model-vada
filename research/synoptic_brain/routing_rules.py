"""
Regole Esplicite di Routing Layer 0, Decomposizione R1_thermal/R1_cold_nw & Schema API
=======================================================================================
Implementa la logica decisionale trasparente del Cervello Centrale:
  1. Distinzione esplicita `R1_thermal` (`Apr-Ott` o `max_day(dT_land_sea) >= 1.5 C`)
     vs `R1_cold_nw` (Maestrale freddo invernale post-frontale, escluso da `Unified v6.1`).
  2. Regola Zero-Regression verso `Unified v6.1`:
       In regime termico, attiva `Unified v6.1` se:
         `max_{W3..W6} P(R1_thermal) >= thr_r1_route`
         OPPURE (`max_{W2..W3} P(R5) >= thr_r5_am_route` E `max_{W2..W6} P(R2) < thr_front_trigger`)
  3. Transizione morbida intra-giornaliera (per finestra 3h e per ora 1h):
       - Su finestre termiche pure: `w_unified_v61 = 1.0` (zero alterazione a `Unified v6.1`).
       - Su ingresso `R3`/`R4` nella stessa giornata: blending continuo proporzionale a `P(R3)+P(R4)`.
       - Su ingresso `R2` o `Safety Override`: accensione `Front Dynamics Tracker (15m)` e
         handover progressivo/immediato verso `front_specialist_R2`.
  4. Costruttore payload JSON esportabile 100% compatibile con `cloud_run_v61` (Firestore `days/{date}`).
"""
from __future__ import annotations

from typing import Any
import numpy as np

import router_config as rcfg


ENGINES = [
    "unified_v61",
    "front_specialist_R2",
    "specialist_R3",
    "specialist_R4",
    "specialist_R5",
    "base_calm_R6",
    "synoptic_nw_winter",
]


def is_thermal_day(
    month: int,
    max_day_dt_land_sea: float,
    cfg_th: dict[str, Any] = rcfg.THERMAL_REGIME_CONFIG,
) -> bool:
    """Explicit physical criterion distinguishing thermal season/forcing vs cold winter NW."""
    if int(month) in cfg_th["warm_months"]:
        return True
    if max_day_dt_land_sea is not None and np.isfinite(max_day_dt_land_sea):
        return float(max_day_dt_land_sea) >= float(cfg_th["max_day_dt_land_sea_min_c"])
    return False


def split_r1_probabilities(p_r1: float, thermal_day: bool) -> tuple[float, float, str]:
    """Decompose P(R1) into explicit P(R1_thermal) and P(R1_cold_nw)."""
    p_r1 = float(np.clip(p_r1, 0.0, 1.0))
    if thermal_day:
        return p_r1, 0.0, rcfg.THERMAL_REGIME_CONFIG["sub_thermal"]
    return 0.0, p_r1, rcfg.THERMAL_REGIME_CONFIG["sub_cold_nw"]


def compute_day_routing_gate(
    windows_probs: dict[str, dict[str, float]],
    month: int,
    max_day_dt_land_sea: float,
    safety_override_day: dict[str, Any] | None = None,
    thr: dict[str, Any] = rcfg.ROUTING_DEFAULTS,
) -> dict[str, Any]:
    """
    Evaluate the Zero-Regression day-level routing gate to `Unified v6.1` and the
    day-level `Front Trigger` state from 3h window probabilities `W2..W6`.
    """
    thermal = is_thermal_day(month, max_day_dt_land_sea)

    p_r1_w36 = max((float(windows_probs[w]["R1"]) for w in ("W3", "W4", "W5", "W6") if w in windows_probs), default=0.0)
    p_r1_th_w36 = p_r1_w36 if thermal else 0.0
    p_r5_w23 = max((float(windows_probs[w]["R5"]) for w in ("W2", "W3") if w in windows_probs), default=0.0)
    p_r2_w26 = max((float(windows_probs[w]["R2"]) for w in ("W2", "W3", "W4", "W5", "W6") if w in windows_probs), default=0.0)

    ov_active = bool(safety_override_day and safety_override_day.get("active"))
    ov_sev = str(safety_override_day.get("severity", "NONE")) if safety_override_day else "NONE"

    # Front Trigger state machine
    if ov_active and p_r2_w26 < thr["thr_front_trigger"]:
        front_status = "ACTIVE_OVERRIDE"
        front_tracker_on = True
    elif p_r2_w26 >= thr["thr_front_trigger"]:
        front_status = "ACTIVE_PROB_AND_OVERRIDE" if ov_active else "ACTIVE_PROB"
        front_tracker_on = True
    elif p_r2_w26 >= thr["thr_front_watch"]:
        front_status = "WATCH"
        front_tracker_on = False
    else:
        front_status = "OFF"
        front_tracker_on = False

    # Zero-Regression Unified v6.1 gate (T02 recommendation + T03 formal rule)
    cond_r1 = thermal and (p_r1_th_w36 >= thr["thr_r1_route"])
    cond_bif = thermal and (p_r5_w23 >= thr["thr_r5_am_route"]) and (p_r2_w26 < thr["thr_front_trigger"]) and (not ov_active)
    route_v61_day = bool(cond_r1 or cond_bif)

    reasons = []
    if not thermal:
        reasons.append("non_thermal_winter_regime")
    if cond_r1:
        reasons.append(f"max_W3_W6_P_R1_thermal({p_r1_th_w36:.2f})>=thr({thr['thr_r1_route']:.2f})")
    if cond_bif:
        reasons.append(f"am_bifurcation_P_R5({p_r5_w23:.2f})>=thr({thr['thr_r5_am_route']:.2f})_no_front")
    if front_tracker_on:
        reasons.append(f"front_tracker_{front_status}(max_P_R2={p_r2_w26:.2f})")

    return {
        "is_thermal_day": thermal,
        "r1_mode": rcfg.THERMAL_REGIME_CONFIG["sub_thermal"] if thermal else rcfg.THERMAL_REGIME_CONFIG["sub_cold_nw"],
        "max_day_dT_land_sea_c": round(float(max_day_dt_land_sea), 2) if np.isfinite(max_day_dt_land_sea) else None,
        "route_unified_v61": route_v61_day,
        "v61_gate_via_r1": bool(cond_r1),
        "v61_gate_via_bifurcation": bool(cond_bif),
        "front_tracker_on": front_tracker_on,
        "front_trigger_status": front_status,
        "safety_override_active": ov_active,
        "safety_override_severity": ov_sev,
        "metrics": {
            "max_p_r1_thermal_w3_w6": round(p_r1_th_w36, 4),
            "max_p_r5_w2_w3": round(p_r5_w23, 4),
            "max_p_r2_w2_w6": round(p_r2_w26, 4),
        },
        "reasons": reasons,
    }


def compute_window_routing_weights(
    probs: dict[str, float],
    thermal_day: bool,
    route_v61_day: bool,
    safety_override: dict[str, Any] | None = None,
    thr: dict[str, Any] = rcfg.ROUTING_DEFAULTS,
) -> dict[str, Any]:
    """
    Compute smooth normalized routing weights for a single 3h window (or 1h slot).
    Guarantees:
      - Exact zero-regression (`w['unified_v61'] == 1.0`, mode `pure_v61`) on thermal days
        when no active R2 front and competing R3+R4 mass is below `thr_r34_blend_start`.
      - Smooth transition (`soft_blend_r3_r4`) when R3/R4 dominates a sub-window of a v61 day.
      - Fast frontal handover (`frontal_handover_r2`) when P(R2) >= thr_front_trigger or Override ON.
      - Winter R1_cold_nw routed to `synoptic_nw_winter`, never `unified_v61`.
    """
    p_r1 = float(probs.get("R1", 0.0))
    p_r2 = float(probs.get("R2", 0.0))
    p_r3 = float(probs.get("R3", 0.0))
    p_r4 = float(probs.get("R4", 0.0))
    p_r5 = float(probs.get("R5", 0.0))
    p_r6 = float(probs.get("R6", 0.0))
    p_r1_th, p_r1_cold, r1_sub = split_r1_probabilities(p_r1, thermal_day)

    ov_active = bool(safety_override and safety_override.get("active"))
    ov_sev = str(safety_override.get("severity", "NONE")) if safety_override else "NONE"

    w = {k: 0.0 for k in ENGINES}

    # 1. Frontal weight (R2 handover)
    if ov_active and ov_sev == "HARD":
        w_r2 = 1.0
    elif ov_active and ov_sev == "SOFT":
        w_r2 = max(0.65, min(1.0, p_r2 / max(thr["thr_front_full"], 1e-6)))
    elif p_r2 >= thr["thr_front_trigger"]:
        span = max(thr["thr_front_full"] - thr["thr_front_trigger"], 0.05)
        frac = float(np.clip((p_r2 - thr["thr_front_trigger"]) / span, 0.0, 1.0))
        w_r2 = 0.50 + 0.50 * frac
    else:
        w_r2 = 0.0

    rem = max(0.0, 1.0 - w_r2)
    w["front_specialist_R2"] = w_r2

    if rem > 1e-9:
        if route_v61_day and thermal_day:
            # Zero-regression core + soft blend if strong R3/R4 enters this window
            p_r34 = p_r3 + p_r4
            if p_r34 < thr["thr_r34_blend_start"]:
                w["unified_v61"] = rem
                mode = "frontal_handover_r2" if w_r2 > 0 else "pure_v61"
            else:
                span34 = max(thr["thr_r34_blend_full"] - thr["thr_r34_blend_start"], 0.05)
                frac34 = float(np.clip((p_r34 - thr["thr_r34_blend_start"]) / span34, 0.0, 1.0))
                w_r34 = rem * thr["r34_max_blend_weight"] * frac34
                w["unified_v61"] = rem - w_r34
                if p_r34 > 1e-9:
                    w["specialist_R3"] = w_r34 * (p_r3 / p_r34)
                    w["specialist_R4"] = w_r34 * (p_r4 / p_r34)
                mode = "frontal_handover_r2" if w_r2 > 0 else "soft_blend_r3_r4"
        else:
            # Pure non-v61 multi-regime day (or cold winter R1_cold_nw)
            raw_other = {
                "synoptic_nw_winter": p_r1_cold,
                "unified_v61": 0.0,
                "specialist_R3": p_r3,
                "specialist_R4": p_r4,
                "specialist_R5": p_r5,
                "base_calm_R6": p_r6,
                "front_specialist_R2": p_r2 if w_r2 == 0 else 0.0,
            }
            tot_other = sum(raw_other.values())
            if tot_other > 1e-9:
                for ek, ev in raw_other.items():
                    w[ek] += rem * (ev / tot_other)
            else:
                w["base_calm_R6"] += rem
            mode = "frontal_handover_r2" if w_r2 > 0 else ("winter_cold_nw" if (not thermal_day and p_r1_cold >= 0.35) else "specialist_only")
    else:
        mode = "frontal_handover_r2"

    # Normalize cleanly to sum = 1.0
    s_w = sum(w.values())
    if s_w > 0:
        w = {k: round(v / s_w, 4) for k, v in w.items()}

    dominant_regime = max(rcfg.REGIME_ORDER, key=lambda r: float(probs.get(r, 0.0)))
    active_engine = max(ENGINES, key=lambda e: w[e])
    window_front_on = bool(ov_active or p_r2 >= thr["thr_front_trigger"])

    return {
        "dominant_regime": dominant_regime,
        "r1_sub": r1_sub,
        "p_r1_thermal": round(p_r1_th, 4),
        "p_r1_cold_nw": round(p_r1_cold, 4),
        "front_tracker_on": window_front_on,
        "safety_override_active": ov_active,
        "safety_override_severity": ov_sev,
        "transition_mode": mode,
        "active_engine": active_engine,
        "weights": w,
    }


def build_layer0_api_payload(
    date_str: str,
    checkpoint_id: str,
    now_solare_hm: str,
    day_gate: dict[str, Any],
    windows_3h: list[dict[str, Any]],
    hourly_1h: list[dict[str, Any]],
    safety_override_live: dict[str, Any],
    model_meta: dict[str, Any],
) -> dict[str, Any]:
    """
    Exportable JSON schema compatible with `cloud_run_v61` (`days/{YYYY-MM-DD}` Firestore doc
    under field `layer0_router`, and `/api/day` JSON response).
    """
    return {
        "schema_version": "layer0_router_v1.0",
        "timezone": "Etc/GMT-1",
        "date": date_str,
        "checkpoint_id": checkpoint_id,
        "issued_at_solare_hm": now_solare_hm,
        "model_meta": model_meta,
        "day_decision": day_gate,
        "safety_override_live": safety_override_live,
        "windows_3h": windows_3h,
        "hourly_1h": hourly_1h,
    }

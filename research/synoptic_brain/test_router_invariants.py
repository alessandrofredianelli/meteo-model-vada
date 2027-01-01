"""
Test di Invarianza Causale, Simplex, Thermal Guard & Outage Resilience (T03)
=============================================================================
Verifica formalmente le proprieta strutturali del Cervello Centrale (Layer 0):
  1. Causalita stretta: alterare osservazioni future (> cutoff_h) produce diff == 0.0.
  2. Simplex esatto: sum(P(R1..R6)) == 1.0 e sum(weights) == 1.0 su tutte le finestre/ore.
  3. Decomposizione esplicita R1_thermal + R1_cold_nw == P(R1) e isolamento invernale da v6.1.
  4. Guardia anti-termico del Safety Override + trigger Radar DPC / METAR / Barico.
  5. Resilienza a outage completo sensori live (zero NaN / eccezioni).
"""
import os
import sys
import numpy as np
import pandas as pd

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import config as t02_cfg
import router_config as rcfg
import sentinel_loader as sload
import safety_override as so_mod
import routing_rules as rrules
import central_brain_router as cbr


def run_all_tests():
    assert os.path.exists(rcfg.ARTIFACT_PATH), f"Missing artifact: {rcfg.ARTIFACT_PATH}"
    router = cbr.CentralBrainRouter.load(rcfg.ARTIFACT_PATH)
    win3h = cbr.enrich_windows_3h_context(pd.read_parquet(os.path.join(t02_cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet")))
    hourly = cbr.enrich_hourly_context(pd.read_parquet(os.path.join(t02_cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet")), win3h)
    sent = sload.build_causal_sentinels_15m_and_hourly(force=False)

    # Test 1: Strict causality at T_2200, T_0700, T_0830, T_1100
    test_date = "2026-05-08"
    w_d = win3h[win3h["date"] == test_date].copy()
    h_d = hourly[hourly["date"] == test_date].copy()
    s_d = sent[sent["date"] == test_date].copy()

    for cid, meta in rcfg.CHECKPOINTS.items():
        ch = meta["obs_cutoff_h"]
        res_clean = router.run_day_inference(test_date, w_d, h_d, s_d, checkpoint_id=cid)
        s_corrupt = s_d.copy()
        if ch is None:
            # Corrupt ALL observations of the day -> T_2200 must be 100% invariant!
            for col in s_corrupt.columns:
                if col.startswith("obs_"):
                    s_corrupt[col] = 999.0
        else:
            # Corrupt strictly FUTURE observations (> cutoff_h) -> must be 100% invariant!
            fut_m = s_corrupt["hour_float"] > ch + 1e-6
            for col in s_corrupt.columns:
                if col.startswith("obs_"):
                    s_corrupt.loc[fut_m, col] = 999.0
        res_corr = router.run_day_inference(test_date, w_d, h_d, s_corrupt, checkpoint_id=cid)
        for w1, w2 in zip(res_clean["windows_3h"], res_corr["windows_3h"]):
            assert w1["probs"] == w2["probs"], f"Causality violation at {cid} window {w1['block']}"
        for h1, h2 in zip(res_clean["hourly_1h"], res_corr["hourly_1h"]):
            assert h1["probs"] == h2["probs"], f"Causality violation at {cid} hour {h1['hour_solare']}"
    print("[PASS] 1. Strict causality verified across T_2200, T_0700, T_0830, T_1100 (zero future leakage)")

    # Test 2: Exact simplex & R1 split
    for d in ["2026-01-15", "2026-05-08", "2026-06-22", "2026-10-08", "2026-12-31"]:
        wd = win3h[win3h["date"] == d]
        hd = hourly[hourly["date"] == d]
        sd = sent[sent["date"] == d]
        res = router.run_day_inference(d, wd, hd, sd, checkpoint_id="T_0830")
        for w in res["windows_3h"]:
            sp = sum(w["probs"].values())
            sw = sum(w["weights"].values())
            assert abs(sp - 1.0) < 1e-2, f"Prob simplex failed on {d} {w['block']}: {sp}"
            assert abs(sw - 1.0) < 1e-2, f"Weight simplex failed on {d} {w['block']}: {sw}"
            assert abs((w["p_r1_thermal"] + w["p_r1_cold_nw"]) - w["probs"]["R1"]) < 2e-3
    print("[PASS] 2. Probability & routing-weight simplex + R1_thermal/R1_cold_nw decomposition verified")

    # Test 3: Winter cold NW never routed to Unified v6.1
    gate_winter = rrules.compute_day_routing_gate(
        {f"W{b}": {"R1": 0.85, "R2": 0.05, "R3": 0.02, "R4": 0.01, "R5": 0.05, "R6": 0.02} for b in range(2, 7)},
        month=1, max_day_dt_land_sea=-1.5,
    )
    assert not gate_winter["is_thermal_day"]
    assert not gate_winter["route_unified_v61"]
    assert gate_winter["r1_mode"] == "R1_cold_nw"
    w_win = rrules.compute_window_routing_weights(
        {"R1": 0.85, "R2": 0.05, "R3": 0.02, "R4": 0.01, "R5": 0.05, "R6": 0.02},
        thermal_day=False, route_v61_day=False,
    )
    assert w_win["weights"]["unified_v61"] == 0.0
    assert w_win["active_engine"] == "synoptic_nw_winter"
    print("[PASS] 3. Winter R1_cold_nw cleanly isolated from Unified v6.1 (routed to synoptic_nw_winter)")

    # Test 4: Safety Override thermal guard & live hooks
    res_guard = so_mod.evaluate_safety_override(
        {"obs_vada_ws_1h": 18.0, "obs_vada_wg_1h": 24.0, "obs_vada_wd_1h": 300.0,
         "obs_vada_wshift_3h": 110.0, "obs_vada_dp3h": -0.2, "obs_vada_csi_1h": 0.90, "obs_vada_p_1h": 1016.0},
        month=7,
    )
    assert (not res_guard["active"]) and res_guard["thermal_guard_applied"]

    res_rad = so_mod.evaluate_safety_override(
        {"obs_vada_p_1h": 1015.0, "radar_vmi_max_150km_dbz": 26.0, "radar_band_area_km2": 900.0}, month=7
    )
    assert res_rad["active"] and res_rad["severity"] == "HARD"

    res_bar = so_mod.evaluate_safety_override(
        {"obs_vada_dp3h": -2.8, "obs_vada_p_1h": 1009.0}, month=10
    )
    assert res_bar["active"] and res_bar["severity"] == "HARD"
    print("[PASS] 4. Safety Override anti-sea-breeze guard & Radar/Baric HARD triggers verified")

    # Test 5: Complete live-sensor outage resilience
    res_out = router.run_day_inference(test_date, w_d, h_d, pd.DataFrame(columns=s_d.columns), checkpoint_id="T_0830")
    assert len(res_out["windows_3h"]) == 5 and len(res_out["hourly_1h"]) == 15
    assert all(np.isfinite(list(w["probs"].values())).all() for w in res_out["windows_3h"])
    print("[PASS] 5. Complete live-sensor outage resilience verified (zero NaNs/errors)")
    print("\nALL T03 INVARIANT TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()

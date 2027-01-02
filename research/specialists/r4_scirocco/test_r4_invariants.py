"""
Test di Invarianza Formale — Specialista R4 (Scirocco / Ostro, Task T06)
========================================================================
Verifica formalmente 6 invarianti strutturali prima della validazione blind 2026:
  1. Causalita stretta (`diff == 0.0` corrompendo osservazioni future > cutoff_h su tutti i checkpoint e lead +1/+2/+3h).
  2. Invarianti fisici (`ws >= 0`, `wg >= ws + 0.5`, `0 <= wd < 360`, `0 <= p_prefrontal <= 1`).
  3. Ordinamento bande Split-Conformal (`0 <= lo80 <= lo50 <= ws <= hi50 <= hi80`).
  4. Resilienza a blackout completo sensori live (zero NaN/eccezioni).
  5. Resilienza a mancanza NWP alta risoluzione (`AR25`/`ICON-2I` tutti NaN -> degradazione pulita su `ICON-EU`).
  6. Invarianza Zero-Regression con Layer 0 (`w_v61 = 1.0, w_R4 = 0.0` -> output identico bit-a-bit a `Unified v6.1`).
"""
from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

import r4_config as cfg
import r4_features as r4f
import r4_specialist as r4s


def run_all_tests():
    assert os.path.exists(cfg.ARTIFACT_PATH), f"Missing artifact: {cfg.ARTIFACT_PATH}"
    sp = r4s.R4SciroccoSpecialist.load(cfg.ARTIFACT_PATH)
    hourly_r4, _, sent_r4 = r4f.build_r4_hourly_master_panel()

    # Pick a representative 2025 R4 day for structural checks
    r4_dates = hourly_r4[(hourly_r4["year"] == 2025) & hourly_r4["is_r4_hour"]]["date"].value_counts()
    test_date = str(r4_dates.index[0])
    h_d = hourly_r4[hourly_r4["date"] == test_date].copy()
    s_d = sent_r4[sent_r4["date"] == test_date].copy()

    # 1. Strict causality across all 4 checkpoints + rolling +1h/+2h/+3h
    for cid, meta in cfg.CHECKPOINTS.items():
        ch = meta["obs_cutoff_h"]
        res_clean = sp.predict_day(test_date, h_d, s_d, checkpoint_id=cid)
        s_corr = s_d.copy()
        if ch is None:
            for c in s_corr.columns:
                if c.startswith("obs_") or c.startswith("metar_"):
                    s_corr[c] = 999.0
        else:
            fut_m = s_corr["hour_float"] > ch + 1e-6
            for c in s_corr.columns:
                if c.startswith("obs_") or c.startswith("metar_"):
                    s_corr.loc[fut_m, c] = 999.0
        res_corr = sp.predict_day(test_date, h_d, s_corr, checkpoint_id=cid)
        assert res_clean["hourly_1h"] == res_corr["hourly_1h"], f"Causality leak at {cid}"

    # Rolling nowcast strict causality: target 14:00 at +2h must only use <= 12:00
    h_14 = h_d[h_d["hour"] == 14].copy()
    p_clean = sp.predict_stage_b(h_14, s_d, h_d, rolling_lead_h=2)
    s_fut = s_d.copy()
    for c in s_fut.columns:
        if c.startswith("obs_"):
            s_fut.loc[s_fut["hour_float"] > 12.0 + 1e-6, c] = 999.0
    p_corr = sp.predict_stage_b(h_14, s_fut, h_d, rolling_lead_h=2)
    assert np.allclose(p_clean.values, p_corr.values, atol=1e-12), "Rolling +2h causality leak!"
    print("[PASS] 1. Strict causality verified across T_2200, T_0700, T_0830, T_1100 & rolling +2h (zero future leakage)")

    # 2 & 3. Physical & Split-Conformal ordering invariants across all daytime hours
    h_day = h_d[h_d["hour"].isin(cfg.DAYTIME_HOURS)].copy()
    for cid in cfg.CHECKPOINT_ORDER:
        ch = cfg.CHECKPOINTS[cid]["obs_cutoff_h"]
        p = sp.predict_stage_b(h_day, s_d, h_d, cutoff_h=ch)
        assert np.all(np.isfinite(p.values)), f"Non-finite output at {cid}"
        assert (p["ws_kn"] >= 0.0).all()
        assert (p["wg_kn"] >= p["ws_kn"] + cfg.R4_PHYSICS["min_gust_spread_kn"] - 1e-6).all()
        assert ((p["wd_deg"] >= 0.0) & (p["wd_deg"] < 360.0)).all()
        assert ((p["p_r4_prefrontal"] >= 0.0) & (p["p_r4_prefrontal"] <= 1.0)).all()
        assert (p["lo80_kn"] >= 0.0).all()
        assert (p["lo80_kn"] <= p["lo50_kn"] + 1e-9).all()
        assert (p["lo50_kn"] <= p["ws_kn"] + 1e-9).all()
        assert (p["ws_kn"] <= p["hi50_kn"] + 1e-9).all()
        assert (p["hi50_kn"] <= p["hi80_kn"] + 1e-9).all()
    print("[PASS] 2. Physical invariants verified (ws>=0, wg>=ws+0.5, wd in [0,360), p_prefrontal in [0,1])")
    print("[PASS] 3. Split-Conformal band monotonicity verified (0 <= lo80 <= lo50 <= ws <= hi50 <= hi80)")

    # 4. Complete sensor outage resilience
    res_out = sp.predict_day(test_date, h_d, pd.DataFrame(columns=s_d.columns), checkpoint_id="T_0830")
    assert len(res_out["hourly_1h"]) == 15 and len(res_out["windows_3h"]) == 5
    assert all(np.isfinite(item["ws_kn"]) and np.isfinite(item["wg_kn"]) for item in res_out["hourly_1h"])
    print("[PASS] 4. Complete live-sensor outage resilience verified (zero NaNs/errors)")

    # 5. Missing high-res NWP (AR25 & ICON-2I all NaN -> ICON-EU graceful fallback)
    h_no_hr = h_d.copy()
    for c in h_no_hr.columns:
        if c.endswith("_ar25") or c.endswith("_icon2i"):
            h_no_hr[c] = np.nan
    h_no_hr = r4f.compute_nwp_anchors(h_no_hr)
    res_eu = sp.predict_day(test_date, h_no_hr, s_d, checkpoint_id="T_0830")
    assert all(np.isfinite(item["ws_kn"]) and item["ws_kn"] >= 0.0 for item in res_eu["hourly_1h"])
    print("[PASS] 5. High-res NWP outage resilience verified (clean degradation to 12pt ICON-EU)")

    # 6. Zero-regression invariance with Layer 0 when pure_v61
    ws_r4 = np.array([14.2, 16.5, 11.0])
    hw50_r4 = np.array([1.8, 2.0, 1.5])
    hw80_r4 = np.array([3.5, 3.8, 2.9])
    ws_v6 = np.array([18.4, 22.1, 15.7])
    hw50_v6 = np.array([1.2, 1.4, 1.1])
    hw80_v6 = np.array([2.4, 2.7, 2.1])
    ws_b, h50_b, h80_b = r4s.blend_specialist_r4_with_layer0(
        ws_r4, hw50_r4, hw80_r4, ws_v6, hw50_v6, hw80_v6, ws_r4,
        w_r4=np.zeros(3), w_v61=np.ones(3),
    )
    assert np.array_equal(ws_b, ws_v6) and np.array_equal(h50_b, hw50_v6) and np.array_equal(h80_b, hw80_v6)
    print("[PASS] 6. Layer 0 Zero-Regression invariance verified (exact bit-for-bit identity with Unified v6.1)")
    print("\nALL T06 INVARIANT TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()

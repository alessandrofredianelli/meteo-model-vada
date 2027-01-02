"""
Test Formali di Invarianza — Specialista R5 (Grecale / Tramontana Sinottica, T07)
=================================================================================
Verifica 5 invarianti strutturali e fisici sull'artefatto addestrato `specialist_r5_grecale_v1.joblib`:
  1. Causalita stretta: corrompere osservazioni future (> cutoff_h) produce diff ESATTO = 0.0.
  2. Monotonicita fisica & bande conformal: `wg_kn >= ws_kn >= 0`, `gspread_kn >= 0.3`,
     `hw80 >= hw50 > 0` su tutte le ore e i checkpoint.
  3. Continuita circolare direzione su taglio 360/0 deg (Tramontana N-NNE): nessuna anomalia NaN/wrap.
  4. Resilienza outage sensori & outage AR25/ICON-2I: degrada dolcemente senza NaN ne eccezioni.
  5. Contratto Zero-Regression con Layer 0 (`routing_rules.py`): sui giorni di biforcazione
     (`2026-05-08`, `2026-04-22`, `2026-07-03`) e Maestrale (`2026-06-22`), `w_specialist_R5 == 0.0`.
"""
from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import r5_config as r5cfg
import data_pipeline as dp
import model as r5mod

if r5cfg.SYNOPTIC_BRAIN_DIR not in sys.path:
    sys.path.insert(0, r5cfg.SYNOPTIC_BRAIN_DIR)
import router_config as t03_cfg
import central_brain_router as cbr


def main():
    spec = r5mod.SpecialistR5Grecale.load(r5cfg.ARTIFACT_PATH)
    master = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "r5_hourly_master_2025_2026.parquet"))
    sent = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "r5_sentinels_causal_30m_2025_2026.parquet"))

    m26 = master[master["year"] == 2026].copy()
    test_date = "2026-01-10"
    h_day = m26[(m26["date"] == test_date) & (m26["hour"].between(6, 20))].copy().reset_index(drop=True)
    s_day = sent[sent["date"] == test_date].copy().reset_index(drop=True)

    # 1. Strict causality test: corrupt all obs > cutoff_h and verify 0.0 exact diff
    for cid, ch in [("T_2200", None), ("T_0700", 7.0), ("T_0830", 8.5), ("T_1100", 11.0)]:
        s_corrupt = s_day.copy()
        if ch is None:
            future_m = np.ones(len(s_corrupt), dtype=bool)
        else:
            future_m = (s_corrupt["hour_float"].values > ch + 1e-6)
        for c in s_corrupt.columns:
            if c.startswith("obs_"):
                s_corrupt.loc[future_m, c] = 999.9
        p_clean = spec.predict_causal(h_day, s_day, m26, cutoff_h=ch, rolling_live=False)
        p_corrupt = spec.predict_causal(h_day, s_corrupt, m26, cutoff_h=ch, rolling_live=False)
        max_diff = float(np.max(np.abs(p_clean.values - p_corrupt.values)))
        assert max_diff == 0.0, f"CAUSALITY VIOLATION at {cid}: max_diff={max_diff}"
    print("[PASS 1/5] Strict causality verified (diff == 0.0 at T_2200, T_0700, T_0830, T_1100)")

    # 2. Physical monotonicity & conformal ordering across all 2026 daytime hours
    ev26 = m26[m26["hour"].between(6, 20)].copy().reset_index(drop=True)
    p_all = spec.predict_causal(ev26, sent, m26, cutoff_h=8.5, rolling_live=False)
    assert np.all(np.isfinite(p_all.values)), "Non-finite values in Specialist R5 predictions"
    assert np.all(p_all["ws_kn"].values >= 0.0), "Negative ws_kn"
    assert np.all(p_all["gspread_kn"].values >= 0.299), "Gust spread below floor"
    assert np.all(p_all["wg_kn"].values >= p_all["ws_kn"].values), "wg_kn < ws_kn violation"
    assert np.all(p_all["ws_hw80_kn"].values >= p_all["ws_hw50_kn"].values), "hw80 < hw50 violation"
    assert np.all(p_all["ws_hw50_kn"].values > 0.0), "Non-positive hw50"
    assert np.all((p_all["wd_deg"].values >= 0.0) & (p_all["wd_deg"].values < 360.0)), "wd_deg out of [0, 360)"
    print(f"[PASS 2/5] Physical monotonicity & conformal ordering verified on {len(ev26):,} 2026 hours")

    # 3. Circular wrap continuity around 360/0 deg (Tramontana)
    wd_n1 = dp.wind_dir_from_uv(np.array([0.1, -0.1, 0.0]), np.array([-10.0, -10.0, -10.0]))
    diffs = dp.angular_diff_deg(wd_n1, np.array([0.0, 0.0, 0.0]))
    assert np.all(diffs < 1.0), f"Circular wrap discontinuity: wd={wd_n1}, diffs={diffs}"
    print(f"[PASS 3/5] Circular angle continuity around 0/360 deg verified (wd={np.round(wd_n1, 2)})")

    # 4. Resilience to total sensor outage AND AR25/ICON-2I outage
    p_out = spec.predict_causal(h_day, s_day.iloc[0:0], m26, cutoff_h=8.5, rolling_live=False)
    h_eu, _ = r5mod._make_iconeu_only_dropout_copy(h_day, np.ones(len(h_day)))
    p_eu = spec.predict_synoptic(h_eu)
    assert np.all(np.isfinite(p_out.values)), "NaN in sensor-outage fallback"
    assert np.all(np.isfinite(p_eu.values)), "NaN in ICON-EU-only fallback"
    print("[PASS 4/5] Sensor-outage & AR25/ICON-2I-outage graceful fallback verified (0 NaNs)")

    # 5. Zero-regression integration contract with Layer 0 on bifurcations & Maestrale
    router = cbr.CentralBrainRouter.load(t03_cfg.ARTIFACT_PATH)
    win3h = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    hourly = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    sent_t03 = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "sentinels_causal_2025_2026.parquet"))
    win3h_ctx = cbr.enrich_windows_3h_context(win3h)
    hourly_ctx = cbr.enrich_hourly_context(hourly, win3h_ctx)

    for d in ["2026-05-08", "2026-04-22", "2026-07-03", "2026-06-22"]:
        pay_l0 = router.run_day_inference(
            d,
            win3h_ctx[win3h_ctx["date"] == d],
            hourly_ctx[hourly_ctx["date"] == d],
            sent_t03[sent_t03["date"] == d],
            checkpoint_id="T_0830",
        )
        pay_r5 = spec.run_day_inference(
            d,
            m26[m26["date"] == d],
            sent[sent["date"] == d],
            checkpoint_id="T_0830",
            layer0_payload=pay_l0,
        )
        w_r5s = [h["layer0_w_specialist_R5"] for h in pay_r5["hourly_1h"]]
        assert pay_r5["day_summary"]["layer0_route_unified_v61"] is True, f"{d} not routed to v6.1!"
        assert max(w_r5s) == 0.0, f"Non-zero specialist_R5 weight on {d}: {max(w_r5s)}"
    print("[PASS 5/5] Zero-regression Layer 0 contract verified on 08/05, 22/04, 03/07, 22/06 (w_R5 == 0.0)")
    print("\nALL 5/5 T07 INVARIANTS PASSED!")


if __name__ == "__main__":
    main()

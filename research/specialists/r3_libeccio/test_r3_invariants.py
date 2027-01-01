"""
Test Formali di Invarianza — Specialista R3 (Libeccio / Ponente, T05)
=====================================================================
Verifica in modo autonomo e ripetibile tutti e 5 gli invarianti critici
sull'artefatto esportato `specialist_r3_libeccio_v1.joblib`:
  1. Causalita stretta (`T_2200`, `T_0830`, `T_1100`, nowcast `t0`): corruzione obs future -> diff == 0.0
  2. Invarianti fisici su tutto il 2026: `wg >= ws >= 0`, `wd in [0, 360)`, `hw80 >= hw50 > 0`, zero NaN
  3. Resilienza outage sensori (sentinelle vuote -> fallback pulito `strategic_nwp`)
  4. Resilienza outage NWP locale (`AR25`/`ICON-2I` NaN -> fallback pulito `ICON-EU`)
  5. Zero-regression formale su `pure_v61` (`w_unified_v61 == 1.0` -> diff == 0.0 da `Unified v6.1`)
"""
from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

import r3_config as r3cfg
import r3_features as r3f
import r3_specialist_model as r3m
import validate_r3_2026 as val
import sentinel_loader as sload


def main() -> None:
    spec = r3m.R3LibeccioSpecialist.load(r3cfg.ARTIFACT_PATH)
    h_all = r3f.build_r3_hourly_dataset(use_cache=True)
    s_all = sload.build_causal_sentinels_15m_and_hourly(force=False)
    m15_all = r3f.build_r3_15m_panel(h_all, use_cache=True)

    h26 = h_all[h_all["year"] == 2026].copy().reset_index(drop=True)
    s26 = s_all[s_all["dt"].dt.year == 2026].copy().reset_index(drop=True)
    m15_26 = m15_all[m15_all["year"] == 2026].copy().reset_index(drop=True)

    res = val.run_invariance_tests(spec, h26, s26, m15_26)
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"[{'PASS' if v['pass'] else 'FAIL'}] {k}: {v}")
    assert res["all_passed"], f"One or more R3 invariants failed: {res}"
    print("\nALL 5/5 R3 SPECIALIST INVARIANTS PASSED.")


if __name__ == "__main__":
    main()

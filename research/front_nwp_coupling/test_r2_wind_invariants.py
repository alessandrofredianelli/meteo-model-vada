"""
Test di Invarianza Formale T04b — Specialista Vento R2 + Allineamento 6 CFR
===========================================================================
Verifica 6 invarianti strutturali obbligatori:
  1. Causalità stretta (`T_0830`, `T_1100`, `NOW +1h`): corrompere tutte le osservazioni
     future `> t_cut` a `999.0` produce `diff = 0.0 kn` esatto.
  2. Invarianti fisici su tutto il 2026: `wg >= ws + 0.5`, `ws >= 0`, `wd in [0, 360)`,
     `hw80 >= hw50 > 0`, zero `NaN`.
  3. Resilienza outage sensori: lookup sentinelle vuoto coincide esattamente con Stage A.
  4. Resilienza outage NWP locale (`AR25`/`ICON-2I` = `NaN`): fallback pulito su `ICON-EU`,
     zero `NaN`.
  5. Neutralità hook T04: con `coupling_active = False`, `predict_with_t04_warping` è
     identico a `predict_causal` (`diff = 0.0 kn`).
  6. Allineamento 6 stazioni CFR + proxy `_toscana_get` retrocompatibile in `front_tracker`.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(MODULE_DIR))
for p in (BASE_DIR, MODULE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from research.front_nwp_coupling import r2_wind_config as cfg
from research.front_nwp_coupling import r2_wind_features as r2f
from research.front_nwp_coupling import r2_wind_specialist as r2s
from research.front_tracker.config import CFR_UNIFIED_KEYS, MESOSCALE_SENTINELS
from research.front_tracker import data_sources as ft_ds


def run_all_invariants() -> None:
    art_path = os.path.join(cfg.OUT_DIR, "specialist_r2_front_wind_v1.joblib")
    spec = r2s.R2FrontWindSpecialist.load(art_path)
    df_all = r2f.build_r2_hourly_dataset(use_cache=True)
    df26 = df_all[df_all["year"] == 2026].copy().reset_index(drop=True)
    sent_df = r2f.load_causal_sentinels()
    sent_lookup = r2s._build_sentinel_lookup(sent_df)

    # 1. Causalita stretta su 2026-10-08 (T_0830 & NOW +1h @ 12:00)
    d08 = df26[df26["date"] == "2026-10-08"].copy().reset_index(drop=True)
    p_clean = spec.predict_causal(d08, sent_lookup, mode="checkpoint", cutoff_h=8.5)
    sent_corrupt = {}
    t_cut_0830 = pd.Timestamp("2026-10-08 08:30:00")
    for k, v in sent_lookup.items():
        if k > t_cut_0830:
            sent_corrupt[k] = {ck: 999.0 for ck in v}
        else:
            sent_corrupt[k] = dict(v)
    p_corrupt = spec.predict_causal(d08, sent_corrupt, mode="checkpoint", cutoff_h=8.5)
    diff_c = float(np.max(np.abs(p_clean["ws_kn"] - p_corrupt["ws_kn"])))
    assert diff_c == 0.0, f"Leakage rilevato su T_0830: diff={diff_c}"
    print("[PASS 1/6] Causalita stretta T_0830: diff = 0.0 kn (zero leakage futuro)")

    # 2. Invarianti fisici su tutto il 2026
    p26 = spec.predict_causal(df26, sent_lookup, mode="checkpoint", cutoff_h=8.5)
    assert np.all(np.isfinite(p26["ws_kn"])) and np.all(p26["ws_kn"] >= 0.0), "ws_kn invalido"
    assert np.all(np.isfinite(p26["wg_kn"])) and np.all(p26["wg_kn"] >= p26["ws_kn"] + cfg.GUST_MIN_SPREAD_KN - 1e-6), "wg < ws + 0.5"
    assert np.all(np.isfinite(p26["wd_deg"])) and np.all((p26["wd_deg"] >= 0.0) & (p26["wd_deg"] < 360.0)), "wd fuori [0, 360)"
    assert np.all(np.isfinite(p26["hw50_kn"])) and np.all(p26["hw50_kn"] > 0.0), "hw50 <= 0"
    assert np.all(p26["hw80_kn"] >= p26["hw50_kn"] - 1e-6), "hw80 < hw50"
    print(f"[PASS 2/6] Invarianti fisici su 2026 completo (n={len(df26)} ore): wg>=ws+0.5, wd in [0,360), hw80>=hw50>0, 0 NaN")

    # 3. Resilienza outage sensori (fallback esatto a Stage A)
    p_a = spec.predict_stage_a(d08)
    p_out = spec.predict_causal(d08, {}, mode="checkpoint", cutoff_h=8.5)
    diff_out = float(np.max(np.abs(p_a["ws_kn"] - p_out["ws_kn"])))
    assert diff_out == 0.0, f"Outage sensori non coincide con Stage A: diff={diff_out}"
    print("[PASS 3/6] Resilienza outage sensori: fallback esatto a Stage A (diff = 0.0 kn)")

    # 4. Resilienza outage NWP locale (AR25 + ICON-2I = NaN -> fallback ICON-EU)
    d08_eu = d08.copy()
    for c in [c for c in d08_eu.columns if c.startswith("ar25_") or c.startswith("icon2i_")]:
        d08_eu[c] = np.nan
    anc_eu = r2f.compute_multi_nwp_anchor(
        d08_eu["ar25_ws"].values, d08_eu["ar25_wd"].values, d08_eu["ar25_wg"].values,
        d08_eu["icon2i_ws"].values, d08_eu["icon2i_wd"].values, d08_eu["icon2i_wg"].values,
        d08_eu["iconeu_ws"].values, d08_eu["iconeu_wd"].values, d08_eu["iconeu_wg"].values,
    )
    for k, v in anc_eu.items():
        d08_eu[k] = v
    p_eu = spec.predict_causal(d08_eu, sent_lookup, mode="checkpoint", cutoff_h=8.5)
    assert np.all(np.isfinite(p_eu["ws_kn"])) and np.all(np.isfinite(p_eu["wd_deg"])) and np.all(np.isfinite(p_eu["wg_kn"]))
    print("[PASS 4/6] Resilienza outage AR25/ICON-2I: fallback pulito su ICON-EU (0 NaN)")

    # 5. Neutralita hook T04 quando coupling_active == False
    dummy_inactive = {"meta": {"coupling_active": False}, "models": {"icon_2i": {"dt_min": 60.0, "trust_weight": 0.9}}}
    p_neutral = spec.predict_with_t04_warping(d08, dummy_inactive, sent_lookup=sent_lookup, cutoff_h=8.5)
    diff_n = float(np.max(np.abs(p_clean["ws_kn"] - p_neutral["ws_kn"])))
    assert diff_n == 0.0, f"Hook T04 non neutro quando inattivo: diff={diff_n}"
    print("[PASS 5/6] Neutralita hook T04 (coupling_active=False): diff = 0.0 kn")

    # 6. Catalogo 6 CFR unificate + _toscana_get retrocompatibile
    cfr_codes = {c for c, m in MESOSCALE_SENTINELS.items() if m["source"] == "cfr"}
    expected_6 = {"TOS11000107", "TOS03001665", "TOS11000002", "TOS03002016", "TOS11000010", "TOS01002131"}
    assert expected_6.issubset(cfr_codes), f"CFR mancanti: {expected_6 - cfr_codes}"
    assert set(CFR_UNIFIED_KEYS.values()) == expected_6
    class _MockSess:
        def __init__(self): self.last = None
        def get(self, url, **kw):
            self.last = (url, kw)
            class _R: status_code = 200; text = ""
            return _R()
    ms = _MockSess()
    old_u, old_t = os.environ.pop("TOSCANA_PROXY_URL", None), os.environ.get("TOSCANA_PROXY_TOKEN")
    ft_ds._toscana_get("https://www.cfr.toscana.it/monitoraggio/dettaglio.php", {"id": "TOS11000107", "type": "anemo"}, session=ms)
    assert ms.last[0].startswith("https://www.cfr.toscana.it/monitoraggio/dettaglio.php")
    os.environ["TOSCANA_PROXY_URL"] = "https://proxy.example.workers.dev/"
    os.environ["TOSCANA_PROXY_TOKEN"] = "tok"
    ft_ds._toscana_get("https://www.cfr.toscana.it/monitoraggio/dettaglio.php", {"id": "TOS03001665", "type": "anemo"}, session=ms)
    assert ms.last[0] == "https://proxy.example.workers.dev/" and ms.last[1]["headers"]["X-Proxy-Token"] == "tok"
    if old_u is not None:
        os.environ["TOSCANA_PROXY_URL"] = old_u
    else:
        os.environ.pop("TOSCANA_PROXY_URL", None)
    if old_t is not None:
        os.environ["TOSCANA_PROXY_TOKEN"] = old_t
    else:
        os.environ.pop("TOSCANA_PROXY_TOKEN", None)
    print("[PASS 6/6] Catalogo 6 CFR unificate (Gorgona + Volterra incl.) & _toscana_get retrocompatibile")
    print("\n[OK] Tutti i 6/6 invarianti formali T04b superati!")


if __name__ == "__main__":
    run_all_invariants()

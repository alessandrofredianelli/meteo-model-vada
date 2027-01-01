"""
Validazione Rigorosa T05 — Specialista R3 (Libeccio / Ponente) su Blind 2026
============================================================================
Esegue addestramento stretto su 2025 (zero leakage) e validazione completa su
2026 blind (Gate `Benchmark Unico 4-Stagioni` di `docs/TASKS.md`):
  1. Curva Strategica Oraria (`08..20h`, checkpoint `T_2200`, `T_0700`, `T_0830`, `T_1100`
     + outage sensori):
     - NWP grezzi (`ICON-EU`, `AROME 2.5`, `ICON-2I`, `AROME HD`)
     - `Unified v6.1` standalone (sola lettura `cloud_run_v61/inference_v61.py`)
     - Specialista R3 standalone
     - Blend morbido Layer 0 (`T03`) + Specialista R3 + `Unified v6.1`
     - Breakdown: Tutte R3, 4 stagioni (DJF/MAM/JJA/SON), `R3->R1`, `R2->R3`, `w_r3 > 0`.
  2. Nowcaster Causale Multi-Orizzonte (`+15m..+240m`, focus `+1h/+2h/+3h`):
     - Confronto diretto su timestamp R3 blind 2026 vs Persistenza, AR25, ICON-2I e
       `Unified v6.1` Stage 3 Nowcast.
  3. Verifica Zero Regressione su `R1` (`GEMINI.md`):
     - 16 giornate Maestrale Giugno 2026 (strategico + nowcast `+1h/+2h/+3h`)
     - 8 giorni campione (`02/05, 07/05, 08/05, 17/05, 18/05, 22/06, 31/07, 08/10`)
  4. Test di invarianza formale (causalita, `wg >= ws`, `wd in [0, 360)`, outage NWP/sensori,
     zero-regression `pure_v61`).
  5. Profiling RAM (`tracemalloc` & RSS) / latenza (`1Gi` Cloud Run) + export JSON API +
     cruscotto diagnostico 4 pannelli (`t05_r3_validation_2026.png`).

Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`).
"""
from __future__ import annotations

import os
import sys
import json
import time
import tracemalloc
import resource
import warnings
from typing import Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(MODULE_DIR)))
SYN_DIR = os.path.join(BASE_DIR, "research", "synoptic_brain")
V61_DIR = os.path.join(BASE_DIR, "cloud_run_v61")

for p in (MODULE_DIR, SYN_DIR, V61_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import r3_config as r3cfg
import r3_features as r3f
import r3_specialist_model as r3m
import config as t02_cfg
import features_and_regimes as far
import sentinel_loader as sload
import central_brain_router as cbr
import routing_rules as rrules
import inference_v61 as v61


# ---------------------------------------------------------------------------
# 1. Helper Metriche
# ---------------------------------------------------------------------------
def eval_wind_metrics(
    y_ws: np.ndarray,
    p_ws: np.ndarray,
    y_wd: np.ndarray | None = None,
    p_wd: np.ndarray | None = None,
    y_wg: np.ndarray | None = None,
    p_wg: np.ndarray | None = None,
    hw50: np.ndarray | None = None,
    hw80: np.ndarray | None = None,
) -> dict[str, Any]:
    y_ws = np.asarray(y_ws, dtype=float)
    p_ws = np.asarray(p_ws, dtype=float)
    ok = np.isfinite(y_ws) & np.isfinite(p_ws)
    if ok.sum() == 0:
        return {"n": 0}
    err = p_ws[ok] - y_ws[ok]
    res: dict[str, Any] = {
        "n": int(ok.sum()),
        "ws_mae": round(float(np.mean(np.abs(err))), 3),
        "ws_rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "ws_bias": round(float(np.mean(err)), 3),
    }
    if y_wd is not None and p_wd is not None:
        yw, pw = np.asarray(y_wd, dtype=float), np.asarray(p_wd, dtype=float)
        okd = ok & np.isfinite(yw) & np.isfinite(pw)
        if okd.sum() > 0:
            ad = far.angular_diff_deg(pw[okd], yw[okd])
            sd = r3f.signed_angular_diff_deg(pw[okd], yw[okd])
            res["wd_mae_deg"] = round(float(np.mean(ad)), 1)
            res["wd_bias_deg"] = round(float(np.mean(sd)), 1)
    if y_wg is not None and p_wg is not None:
        yg, pg = np.asarray(y_wg, dtype=float), np.asarray(p_wg, dtype=float)
        okg = ok & np.isfinite(yg) & np.isfinite(pg)
        if okg.sum() > 0:
            eg = pg[okg] - yg[okg]
            res["wg_mae"] = round(float(np.mean(np.abs(eg))), 3)
            res["wg_rmse"] = round(float(np.sqrt(np.mean(eg ** 2))), 3)
            res["wg_bias"] = round(float(np.mean(eg)), 3)
    if hw50 is not None and hw80 is not None:
        h5, h8 = np.asarray(hw50, dtype=float), np.asarray(hw80, dtype=float)
        okc = ok & np.isfinite(h5) & np.isfinite(h8)
        if okc.sum() > 0:
            ae = np.abs(p_ws[okc] - y_ws[okc])
            res["cov50_pct"] = round(float(np.mean(ae <= h5[okc]) * 100.0), 1)
            res["cov80_pct"] = round(float(np.mean(ae <= h8[okc]) * 100.0), 1)
            res["hw50_mean"] = round(float(np.mean(h5[okc])), 2)
            res["hw80_mean"] = round(float(np.mean(h8[okc])), 2)
    return res


# ---------------------------------------------------------------------------
# 2. Pre-calcolo Baseline `Unified v6.1` standalone & Pesi Layer 0 (`T03`) su 2026
# ---------------------------------------------------------------------------
def run_v61_on_2026_dates(
    dates: list[str],
    obs_15m: pd.DataFrame,
    nwp_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """
    Execute read-only `cloud_run_v61/inference_v61.py` on target 2026 dates
    for strategic checkpoints (`T_2200`, `T_0700`, `T_0830`, `T_1100`) and
    Stage 3 nowcast (`+15m..+240m`, integer hours `09..19` + half-hours `08:30`).
    """
    nwp_26 = nwp_raw[nwp_raw["time_solare"].dt.year == 2026].copy()
    nwp_26["date"] = nwp_26["time_solare"].dt.strftime("%Y-%m-%d")
    nwp_by_d = {d: g for d, g in nwp_26.groupby("date")}

    o26 = obs_15m[obs_15m["dt"].dt.year == 2026].copy()
    o26["date"] = o26["dt"].dt.strftime("%Y-%m-%d")
    obs_by_d = {d: g for d, g in o26.groupby("date")}

    cfr_dir = os.path.join(r3cfg.DATA_LAKE_DIR, "cfr")
    gorg_w = sload._load_cfr_anemo([os.path.join(cfr_dir, "gorgona_anemo_2026.csv")], "gorg")
    cec_w = sload._load_cfr_anemo([os.path.join(cfr_dir, "cecina_anemo_2026.csv")], "cec")
    gorg_w["date"] = gorg_w["dt"].dt.strftime("%Y-%m-%d")
    cec_w["date"] = cec_w["dt"].dt.strftime("%Y-%m-%d")
    gorg_by_d = {d: g for d, g in gorg_w.groupby("date")}
    cec_by_d = {d: g for d, g in cec_w.groupby("date")}

    strat_rows = []
    nc_rows: dict[int, list[dict[str, Any]]] = {h: [] for h in r3cfg.NOWCAST_HORIZONS_MIN}

    cp_hours = {"T_2200": -2.0, "T_0700": 7.0, "T_0830": 8.5, "T_1100": 11.0}

    def _eval_one_day(d: str):
        if d not in nwp_by_d:
            return [], {}
        sub_n = nwp_by_d[d]
        if len(sub_n) < 12:
            return [], {}
        om_h = {"time": sub_n["time_solare"].dt.strftime("%Y-%m-%dT%H:%M").tolist()}
        for c in sub_n.columns:
            if c not in ("time_solare", "date"):
                om_h[c] = [None if pd.isna(v) else float(v) for v in sub_n[c].tolist()]

        idx_q = pd.date_range(f"{d} 06:00:00", f"{d} 20:00:00", freq="15min")
        sub_o = obs_by_d.get(d, pd.DataFrame())
        if not sub_o.empty:
            so = sub_o.drop_duplicates("dt").set_index("dt").reindex(idx_q)
            v15 = {
                "ws": [None if pd.isna(v) else float(v) for v in so["ws_kn"].tolist()],
                "wg": [None if pd.isna(v) else float(v) for v in so["wg_kn"].tolist()],
                "wd": [None if pd.isna(v) else float(v) for v in so["wd_deg"].tolist()],
                "rh": [None if pd.isna(v) else float(v) for v in so["rh_pct"].tolist()],
                "p":  [None if pd.isna(v) else float(v) for v in so["p_hpa"].tolist()],
                "rad": [None if pd.isna(v) else float(v * 900.0) for v in so["rad_wm2"].tolist()],
            }
        else:
            v15 = {k: [None] * 57 for k in ["ws", "wg", "wd", "rh", "p", "rad"]}

        sir = {}
        for skey, gmap, pref in [("gorg", gorg_by_d, "gorg"), ("cec", cec_by_d, "cec")]:
            sd = gmap.get(d, pd.DataFrame())
            if not sd.empty:
                ss = sd.drop_duplicates("dt").set_index("dt").reindex(idx_q)
                sir[skey] = {
                    "ws": [None if pd.isna(v) else float(v) for v in ss[f"{pref}_ws_kn"].tolist()],
                    "wd": [None if pd.isna(v) else float(v) for v in ss[f"{pref}_wd_deg"].tolist()],
                }

        doc = {"date": d, "openmeteo": om_h, "meteohub": {}, "v15": v15, "sir": sir}
        cp_res = {cid: v61.run_live_inference(d, doc, hr_sol) for cid, hr_sol in cp_hours.items()}
        s_rows = []
        for hi, hr in enumerate(r3cfg.STRATEGIC_HOURS):
            rec: dict[str, Any] = {"date": d, "hour": hr}
            for cid, r in cp_res.items():
                rec[f"v61_ws_{cid}"] = r["med"][hi]
                rec[f"v61_h50_{cid}"] = r["h50"][hi]
                rec[f"v61_h80_{cid}"] = r["h80"][hi]
            s_rows.append(rec)

        n_rows: dict[int, list[dict[str, Any]]] = {h: [] for h in r3cfg.NOWCAST_HORIZONS_MIN}
        for hr0 in range(9, 20):
            res_h = v61.run_live_inference(d, doc, float(hr0))
            kn = res_h.get("v6_knots")
            if kn is None:
                continue
            dt0 = pd.Timestamp(f"{d} {hr0:02d}:00:00")
            hmap = dict(zip(res_h["v6_meta"]["horizons"], kn))
            for hmin in r3cfg.NOWCAST_HORIZONS_MIN:
                val = hmap.get(hmin)
                if val is not None:
                    n_rows[hmin].append({"dt": dt0, "date": d, "v61_nc_ws": float(val)})
        return s_rows, n_rows

    from joblib import Parallel, delayed
    day_out = Parallel(n_jobs=r3m.N_JOBS_TRAIN)(delayed(_eval_one_day)(d) for d in dates)
    for s_r, n_r in day_out:
        strat_rows.extend(s_r)
        for hmin, rows in n_r.items():
            nc_rows[hmin].extend(rows)

    df_strat = pd.DataFrame(strat_rows)
    nc_dfs = {h: pd.DataFrame(rows) if rows else pd.DataFrame(columns=["dt", "date", "v61_nc_ws"]) for h, rows in nc_rows.items()}
    return df_strat, nc_dfs


def compute_layer0_weights_2026(
    router: cbr.CentralBrainRouter,
    sent_30m: pd.DataFrame,
    cutoff_h: float | None = 8.5,
) -> pd.DataFrame:
    """Compute exact T03 Layer 0 hourly weights (`w_unified_v61`, `w_specialist_R3`, `P_R3`, ...) for 2026."""
    h_raw = pd.read_parquet(os.path.join(r3cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    w_raw = pd.read_parquet(os.path.join(r3cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    w_ctx = cbr.enrich_windows_3h_context(w_raw)
    h_ctx = cbr.enrich_hourly_context(h_raw, w_ctx)

    w26 = w_ctx[(w_ctx["year"] == 2026) & w_ctx["is_daytime"]].copy().reset_index(drop=True)
    h26 = h_ctx[(h_ctx["year"] == 2026) & (h_ctx["hour"].isin(r3cfg.STRATEGIC_HOURS))].copy().reset_index(drop=True)

    p3 = router.predict_causal_3h(w26, sent_30m, h_ctx, cutoff_h=cutoff_h)
    p1 = router.predict_hourly_1h(w26, h26, sent_30m, cutoff_h=cutoff_h, rolling_live=False)

    for k, c in enumerate(cbr.CLASSES):
        w26[f"P_{c}"] = p3[:, k]
        h26[f"P1_{c}"] = p1[:, k]

    # Day gate per date from 3h windows W2..W6
    gate_by_d = {}
    for d, g in w26.groupby("date"):
        m_val = int(g["month"].iloc[0])
        max_dt = float(g["day_max_dT_land_sea"].iloc[0])
        wp = {r["block_code"]: {c: float(r[f"P_{c}"]) for c in cbr.CLASSES} for _, r in g.iterrows()}
        gate_by_d[d] = rrules.compute_day_routing_gate(wp, month=m_val, max_day_dt_land_sea=max_dt, thr=router.routing_thr)

    rows = []
    for _, r in h26.iterrows():
        d = str(r["date"])
        gate = gate_by_d.get(d)
        if gate is None:
            continue
        probs_h = {c: float(r[f"P1_{c}"]) for c in cbr.CLASSES}
        rt = rrules.compute_window_routing_weights(
            probs_h,
            thermal_day=gate["is_thermal_day"],
            route_v61_day=gate["route_unified_v61"],
            thr=router.routing_thr,
        )
        rows.append({
            "date": d,
            "hour": int(r["hour"]),
            "l0_P_R3": probs_h["R3"],
            "l0_P_R1": probs_h["R1"],
            "l0_P_R2": probs_h["R2"],
            "l0_w_v61": rt["weights"]["unified_v61"],
            "l0_w_r3": rt["weights"]["specialist_R3"],
            "l0_w_r2": rt["weights"]["front_specialist_R2"],
            "l0_active_engine": rt["active_engine"],
            "l0_transition_mode": rt["transition_mode"],
            "l0_route_v61_day": gate["route_unified_v61"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Formal Invariance Tests (5/5)
# ---------------------------------------------------------------------------
def run_invariance_tests(
    spec: r3m.R3LibeccioSpecialist,
    h26: pd.DataFrame,
    sent26: pd.DataFrame,
    m15_26: pd.DataFrame,
) -> dict[str, Any]:
    results = {}

    # Pick a strong R3 day in 2026
    r3_dates = h26[h26["regime"] == "R3"]["date"].value_counts()
    d_test = str(r3_dates.index[0])
    hd = h26[h26["date"] == d_test].copy()
    sd = sent26[sent26["date"] == d_test].copy()
    md = m15_26[m15_26["date"] == d_test].copy()

    # Test 1: Strict causality (corrupt all obs > cutoff_h -> exact 0.0 diff)
    sd_corrupt = sd.copy()
    fut_mask = sd_corrupt["hour_float"] > 8.5 + 1e-6
    for c in sd_corrupt.columns:
        if c.startswith("obs_"):
            sd_corrupt.loc[fut_mask, c] = 999.0
    md_corrupt = md.copy()
    fut_m15 = md_corrupt["hr_float"] > 11.0 + 1e-6
    for c in ("obs_ws_t0", "obs_wg_t0", "gorg_ws_t0", "cec_ws_t0"):
        if c in md_corrupt.columns:
            md_corrupt.loc[fut_m15, c] = 999.0

    p_clean = spec.run_day_inference(d_test, hd, sd, md, checkpoint_id="T_0830")
    p_corr = spec.run_day_inference(d_test, hd, sd_corrupt, md, checkpoint_id="T_0830")
    diff_strat = max(abs(a["ws_kn"] - b["ws_kn"]) for a, b in zip(p_clean["strategic_hourly_08_20"], p_corr["strategic_hourly_08_20"]))

    p_nc_clean = spec.run_day_inference(d_test, hd, sd, md, checkpoint_id="T_1100")
    p_nc_corr = spec.run_day_inference(d_test, hd, sd, md_corrupt, checkpoint_id="T_1100")
    nc_diffs = []
    if p_nc_clean["nowcast_causal"] and p_nc_corr["nowcast_causal"]:
        for a, b in zip(p_nc_clean["nowcast_causal"]["horizons"], p_nc_corr["nowcast_causal"]["horizons"]):
            if a["ws_kn"] is not None and b["ws_kn"] is not None:
                nc_diffs.append(abs(a["ws_kn"] - b["ws_kn"]))
    max_nc_diff = max(nc_diffs) if nc_diffs else 0.0
    results["1_strict_causality"] = {
        "pass": bool(diff_strat == 0.0 and max_nc_diff == 0.0),
        "max_diff_strategic_kn": float(diff_strat),
        "max_diff_nowcast_kn": float(max_nc_diff),
    }

    # Test 2: Physical bounds (wg >= ws, ws >= 0, wd in [0, 360), hw80 >= hw50 > 0) across ALL 2026
    h26_08_20 = h26[h26["hour"].isin(r3cfg.STRATEGIC_HOURS)].copy()
    pred_all = spec.predict_strategic_hourly(h26_08_20, sent26, h26, cutoff_h=8.5)
    ok_wg = bool(np.all(pred_all["wg"] >= pred_all["ws"] - 1e-6))
    ok_ws = bool(np.all(pred_all["ws"] >= 0.0) and np.all(np.isfinite(pred_all["ws"])))
    ok_wd = bool(np.all((pred_all["wd"] >= 0.0) & (pred_all["wd"] < 360.0)) and np.all(np.isfinite(pred_all["wd"])))
    ok_hw = bool(np.all(pred_all["hw80"] >= pred_all["hw50"]) and np.all(pred_all["hw50"] > 0.0))
    results["2_physical_invariants"] = {
        "pass": bool(ok_wg and ok_ws and ok_wd and ok_hw),
        "wg_ge_ws": ok_wg, "ws_nonneg_finite": ok_ws, "wd_in_0_360": ok_wd, "conformal_nested": ok_hw,
    }

    # Test 3: Sensor outage resilience (empty sent_30m -> zero NaN, graceful fallback)
    p_out_sens = spec.run_day_inference(d_test, hd, pd.DataFrame(), None, checkpoint_id="T_0830")
    ws_out = [x["ws_kn"] for x in p_out_sens["strategic_hourly_08_20"]]
    results["3_sensor_outage_resilience"] = {
        "pass": bool(len(ws_out) == 13 and all(v is not None and np.isfinite(v) for v in ws_out)),
        "stage_used": p_out_sens["stage_used"],
    }

    # Test 4: High-res NWP outage resilience (AR25 & ICON-2I NaN -> ICON-EU fallback, zero NaN)
    hd_no_hr = hd.copy()
    for c in hd_no_hr.columns:
        if c.startswith(("ar25_", "icon2i_")):
            hd_no_hr[c] = np.nan
    hd_no_hr["nwp_ws_mean"] = hd_no_hr["ws10_vada_nwp"] * 1.25
    hd_no_hr["nwp_wg_mean"] = hd_no_hr["wg10_vada_nwp"]
    hd_no_hr["nwp_u_mean"] = hd_no_hr["iconeu_u"]
    hd_no_hr["nwp_v_mean"] = hd_no_hr["iconeu_v"]
    hd_no_hr["nwp_ux_mean"] = hd_no_hr["iconeu_ux"]
    hd_no_hr["nwp_uy_mean"] = hd_no_hr["iconeu_uy"]
    p_out_nwp = spec.run_day_inference(d_test, hd_no_hr, sd, None, checkpoint_id="T_0830")
    ws_nwp = [x["ws_kn"] for x in p_out_nwp["strategic_hourly_08_20"]]
    results["4_nwp_outage_resilience"] = {
        "pass": bool(len(ws_nwp) == 13 and all(v is not None and np.isfinite(v) for v in ws_nwp)),
        "sample_peak_kn": p_out_nwp["diagnostics"]["peak_ws_kn"],
    }

    # Test 5: Exact pure_v61 zero-regression when w_unified_v61 == 1.0
    fake_l0 = {"hourly_1h": [{"hour_solare": f"{h:02d}:00", "w_unified_v61": 1.0} for h in r3cfg.STRATEGIC_HOURS]}
    fake_v61 = {"med": [10.0 + 0.5 * i for i in range(13)]}
    p_pure = spec.run_day_inference(d_test, hd, sd, None, checkpoint_id="T_0830", layer0_payload=fake_l0, v61_payload=fake_v61)
    b_vals = [x["ws_layer0_blended_kn"] for x in p_pure["strategic_hourly_08_20"]]
    max_zreg_diff = max(abs(a - b) for a, b in zip(b_vals, fake_v61["med"]))
    results["5_exact_pure_v61_zero_regression"] = {
        "pass": bool(max_zreg_diff == 0.0),
        "max_diff_kn": float(max_zreg_diff),
    }

    results["all_passed"] = all(v["pass"] for k, v in results.items() if isinstance(v, dict))
    return results


# ---------------------------------------------------------------------------
# 4. Profiling RAM / Latenza (`1Gi` Cloud Run Budget)
# ---------------------------------------------------------------------------
def profile_resources(
    artifact_path: str,
    h26: pd.DataFrame,
    sent26: pd.DataFrame,
    m15_26: pd.DataFrame,
) -> dict[str, Any]:
    size_mb = os.path.getsize(artifact_path) / (1024 * 1024)
    sample_dates = sorted(h26[h26["regime"] == "R3"]["date"].unique())[:15]

    tracemalloc.start()
    t_load0 = time.perf_counter()
    spec = r3m.R3LibeccioSpecialist.load(artifact_path)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    load_cur, load_pk = tracemalloc.get_traced_memory()

    latencies = []
    for d in sample_dates:
        hd = h26[h26["date"] == d]
        sd = sent26[sent26["date"] == d]
        md = m15_26[m15_26["date"] == d]
        t0 = time.perf_counter()
        _ = spec.run_day_inference(d, hd, sd, md, checkpoint_id="T_0830")
        latencies.append((time.perf_counter() - t0) * 1000.0)

    inf_cur, inf_pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    return {
        "artifact_size_mb": round(size_mb, 2),
        "load_time_ms": round(load_ms, 1),
        "tracemalloc_load_mb": round(load_cur / (1024 * 1024), 2),
        "tracemalloc_peak_inference_mb": round(inf_pk / (1024 * 1024), 2),
        "process_max_rss_mb": round(rss_mb, 1),
        "day_inference_mean_ms": round(float(np.mean(latencies)), 1),
        "day_inference_p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "cloud_run_budget_mb": 1024,
        "within_1gi_budget": bool((inf_pk / (1024 * 1024)) < 150.0),
    }


# ---------------------------------------------------------------------------
# 5. Grafico Diagnostico 4-Pannelli
# ---------------------------------------------------------------------------
def plot_validation_dashboard(
    summary: dict[str, Any],
    h26_r3: pd.DataFrame,
    case_study_df: pd.DataFrame,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=150)
    fig.suptitle("T05 — Specialista R3 (Libeccio / Ponente, W-SW) · Validazione Blind 2026 (Train 2025)", fontsize=14, fontweight="bold")

    # Panel A: Strategic 08-20h MAE comparison on 2026 blind R3 (overall + 4 seasons)
    ax = axes[0, 0]
    models = [
        ("ICON-EU", summary["strategic_2026_r3"]["ICON_EU_raw"]["ws_mae"], "#94a3b8"),
        ("ICON-2I", summary["strategic_2026_r3"]["ICON_2I_raw"]["ws_mae"], "#64748b"),
        ("AROME 2.5", summary["strategic_2026_r3"]["AR25_raw"]["ws_mae"], "#475569"),
        ("Unified v6.1\n(T_0830)", summary["strategic_2026_r3"]["Unified_v61_T0830"]["ws_mae"], "#f59e0b"),
        ("R3 Spec\n(T_2200)", summary["strategic_2026_r3"]["R3_Spec_T2200"]["ws_mae"], "#38bdf8"),
        ("R3 Spec\n(T_0830)", summary["strategic_2026_r3"]["R3_Spec_T0830"]["ws_mae"], "#0284c7"),
        ("R3 Spec\n(T_1100)", summary["strategic_2026_r3"]["R3_Spec_T1100"]["ws_mae"], "#0369a1"),
        ("Layer0+R3\n(T_0830)", summary["strategic_2026_r3"]["Layer0_Blend_T0830"]["ws_mae"], "#10b981"),
    ]
    labels = [m[0] for m in models]
    vals = [m[1] for m in models]
    cols = [m[2] for m in models]
    bars = ax.bar(range(len(labels)), vals, color=cols, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("MAE Vento (kn)")
    ax.set_title("A. Curva Strategica 08–20h su Blind 2026 R3 (MAE kn)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(vals) * 1.18)

    # Panel B: 4-Season Breakdown (DJF, MAM, JJA, SON) — AR25 vs Unified v6.1 vs R3 Specialist (T_0830)
    ax = axes[0, 1]
    seasons = ["DJF", "MAM", "JJA", "SON"]
    x = np.arange(len(seasons))
    w_bar = 0.25
    v_ar = [summary["seasonal_2026_r3"][s]["AR25_raw"]["ws_mae"] for s in seasons]
    v_61 = [summary["seasonal_2026_r3"][s]["Unified_v61_T0830"]["ws_mae"] for s in seasons]
    v_r3 = [summary["seasonal_2026_r3"][s]["R3_Spec_T0830"]["ws_mae"] for s in seasons]
    ax.bar(x - w_bar, v_ar, width=w_bar, label="AROME 2.5", color="#64748b")
    ax.bar(x, v_61, width=w_bar, label="Unified v6.1", color="#f59e0b")
    ax.bar(x + w_bar, v_r3, width=w_bar, label="Specialista R3 (T_0830)", color="#0284c7")
    for i in range(len(seasons)):
        ax.text(x[i] + w_bar, v_r3[i] + 0.06, f"{v_r3[i]:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0369a1")
        ax.text(x[i], v_61[i] + 0.06, f"{v_61[i]:.2f}", ha="center", va="bottom", fontsize=8, color="#b45309")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n(n={summary['seasonal_2026_r3'][s]['R3_Spec_T0830']['n']})" for s in seasons])
    ax.set_ylabel("MAE Vento (kn)")
    ax.set_title("B. Benchmark Unico 4-Stagioni su R3 Blind 2026 (T_0830)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Causal Nowcast MAE vs Horizon (+15m .. +240m) on 2026 blind R3
    ax = axes[1, 0]
    hs = r3cfg.NOWCAST_HORIZONS_MIN
    nc_r3 = [summary["nowcast_2026_r3"][str(h)]["R3_Nowcast"]["ws_mae"] for h in hs]
    nc_v61 = [summary["nowcast_2026_r3"][str(h)]["Unified_v61_Stage3"]["ws_mae"] for h in hs]
    nc_ar = [summary["nowcast_2026_r3"][str(h)]["AR25_raw"]["ws_mae"] for h in hs]
    nc_p = [summary["nowcast_2026_r3"][str(h)]["Persistence"]["ws_mae"] for h in hs]
    ax.plot(hs, nc_p, "o--", color="#94a3b8", label="Persistenza")
    ax.plot(hs, nc_ar, "s--", color="#475569", label="AROME 2.5 raw")
    ax.plot(hs, nc_v61, "^-", color="#f59e0b", linewidth=2, label="Unified v6.1 Stage 3")
    ax.plot(hs, nc_r3, "o-", color="#0284c7", linewidth=2.5, label="Specialista R3 Nowcast")
    for h_i, v_i in zip(hs, nc_r3):
        if h_i in (60, 120, 180):
            ax.annotate(f"{v_i:.2f}", (h_i, v_i), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color="#0369a1")
    ax.set_xticks(hs)
    ax.set_xticklabels([f"+{h}m" if h < 60 else f"+{h/60:g}h" for h in hs])
    ax.set_xlabel("Orizzonte Causale")
    ax.set_ylabel("MAE Vento (kn)")
    ax.set_title("C. Nowcaster Causale R3 Blind 2026 (+15m .. +4h)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel D: Case study strong R3 Libeccio day 2026 with conformal 50%/80% bands
    ax = axes[1, 1]
    if not case_study_df.empty:
        hrs = case_study_df["hour"].values
        d_title = str(case_study_df["date"].iloc[0])
        ax.fill_between(hrs, np.maximum(0, case_study_df["r3_ws_T_0830"] - case_study_df["r3_hw80_T_0830"]), case_study_df["r3_ws_T_0830"] + case_study_df["r3_hw80_T_0830"], color="#bae6fd", alpha=0.45, label="R3 Conformal 80%")
        ax.fill_between(hrs, np.maximum(0, case_study_df["r3_ws_T_0830"] - case_study_df["r3_hw50_T_0830"]), case_study_df["r3_ws_T_0830"] + case_study_df["r3_hw50_T_0830"], color="#7dd3fc", alpha=0.55, label="R3 Conformal 50%")
        ax.plot(hrs, case_study_df["ws_obs_mean"], "ko-", linewidth=2.2, label="Osservato Vada (kn)")
        ax.plot(hrs, case_study_df["r3_ws_T_0830"], "s-", color="#0284c7", linewidth=2.0, label="Specialista R3 (T_0830)")
        ax.plot(hrs, case_study_df["v61_ws_T_0830"], "^--", color="#f59e0b", linewidth=1.6, label="Unified v6.1 (T_0830)")
        ax.plot(hrs, case_study_df["ar25_ws"], ":", color="#475569", linewidth=1.5, label="AROME 2.5 raw")
        ax.plot(hrs, case_study_df["wg_obs_max"], "kx", markersize=5, alpha=0.6, label="Raffiche Obs")
        ax.plot(hrs, case_study_df["r3_wg_T_0830"], "d:", color="#0ea5e9", markersize=4, alpha=0.8, label="R3 Raffiche Pred")
        ax.set_title(f"D. Caso Studio Libeccio R3 Blind ({d_title}, T_0830)")
        ax.set_xlabel("Ora Solare (Etc/GMT-1)")
        ax.set_ylabel("Vento / Raffiche (kn)")
        ax.legend(fontsize=7.5, ncol=2)
        ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main Validation Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    print("=" * 78, flush=True)
    print("T05 — SPECIALISTA R3 (LIBECCIO / PONENTE): TRAIN 2025 -> BLIND 2026", flush=True)
    print("=" * 78, flush=True)

    # 1. Load cached datasets
    hourly_df = r3f.build_r3_hourly_dataset(use_cache=True)
    sent_30m = sload.build_causal_sentinels_15m_and_hourly(force=False)
    m15_df = r3f.build_r3_15m_panel(hourly_df, use_cache=True)
    obs_15m = far.load_vada_obs_15m()
    nwp_raw = pd.read_csv(os.path.join(r3cfg.DATA_LAKE_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp_raw["time_solare"] = pd.to_datetime(nwp_raw["time_solare"])

    # 2. Train strictly on 2025 & export .joblib (or load existing artifact with --skip-train)
    skip_train = "--skip-train" in sys.argv
    oof_cache_path = os.path.join(r3cfg.DATA_LAKE_DIR, "t05_oof_2025_cache.json")
    if skip_train and os.path.exists(r3cfg.ARTIFACT_PATH):
        print(f"[LOAD] Loading existing artifact {r3cfg.ARTIFACT_PATH} (--skip-train)...", flush=True)
        spec = r3m.R3LibeccioSpecialist.load(r3cfg.ARTIFACT_PATH)
        art = spec.art
        art_path = r3cfg.ARTIFACT_PATH
        if os.path.exists(oof_cache_path):
            with open(oof_cache_path) as f:
                oof_2025 = json.load(f)
        else:
            oof_2025 = {
                "note": "Loaded via --skip-train; conformal parameters stored inside artifact",
                "strategic_nwp_conformal": art["strategic_nwp"]["conformal"],
                "strategic_causal_conformal": art["strategic_causal"]["conformal"],
                "nowcast_conformal": {str(h): art["nowcast"][h]["conformal"] for h in art["nowcast_horizons_min"]},
            }
    else:
        art, oof_2025 = r3m.train_r3_specialist_2025(hourly_df, sent_30m, m15_df)
        spec = r3m.R3LibeccioSpecialist(art)
        art_path = spec.save(r3cfg.ARTIFACT_PATH)
        with open(oof_cache_path, "w") as f:
            json.dump(oof_2025, f, indent=2)
        print(f"\n[SAVED] {art_path} ({os.path.getsize(art_path)/1e6:.2f} MB)", flush=True)

    # 3. Prepare 2026 blind evaluation frames
    h26 = hourly_df[hourly_df["year"] == 2026].copy().reset_index(drop=True)
    h26_08_20 = h26[h26["hour"].isin(r3cfg.STRATEGIC_HOURS) & h26["ws_obs_mean"].notna()].copy().reset_index(drop=True)
    sent26 = sent_30m[sent_30m["dt"].dt.year == 2026].copy().reset_index(drop=True)
    m15_26 = m15_df[m15_df["year"] == 2026].copy().reset_index(drop=True)

    # Predict R3 Specialist across all 4 checkpoints + sensor outage on 2026 blind
    for cid, cut_h in [("T_2200", None), ("T_0700", 7.0), ("T_0830", 8.5), ("T_1100", 11.0)]:
        p = spec.predict_strategic_hourly(h26_08_20, sent26, h26, cutoff_h=cut_h)
        h26_08_20[f"r3_ws_{cid}"] = p["ws"]
        h26_08_20[f"r3_hw50_{cid}"] = p["hw50"]
        h26_08_20[f"r3_hw80_{cid}"] = p["hw80"]
        h26_08_20[f"r3_wd_{cid}"] = p["wd"]
        h26_08_20[f"r3_wg_{cid}"] = p["wg"]
    p_out = spec.predict_strategic_hourly(h26_08_20, pd.DataFrame(), h26, cutoff_h=None)
    h26_08_20["r3_ws_OUTAGE"] = p_out["ws"]

    # Attach Layer 0 (T03) weights on 2026 blind at T_0830
    print("\n[EVAL 2026] Computing Layer 0 (T03) routing weights on 2026 blind...", flush=True)
    router = cbr.CentralBrainRouter.load()
    l0_26 = compute_layer0_weights_2026(router, sent_30m, cutoff_h=8.5)
    h26_08_20 = h26_08_20.merge(l0_26, on=["date", "hour"], how="left")

    # Run Unified v6.1 standalone (read-only) on all 2026 dates with R3, R3 transitions, active w_r3>=0.10, June 16, or 8 samples
    m_r3_any = (
        (h26_08_20["regime"] == "R3")
        | ((h26_08_20["regime"] == "R1") & (h26_08_20["prev_regime"] == "R3"))
        | ((h26_08_20["regime"] == "R2") & (h26_08_20["next_regime"] == "R3"))
        | (h26_08_20["l0_w_r3"].fillna(0.0) >= 0.10)
    )
    eval_dates = sorted(
        set(h26_08_20.loc[m_r3_any, "date"].unique())
        | set(r3cfg.SAMPLE_DAYS_8)
        | set(d for d, _ in r3cfg.JUNE_2026_MAESTRALE_16)
    )
    v61_cache_p = os.path.join(r3cfg.DATA_LAKE_DIR, "t05_v61_2026_cache.joblib")
    if os.path.exists(v61_cache_p) and "--refresh-v61" not in sys.argv:
        import joblib as _jl
        v61_strat_df, v61_nc_dfs = _jl.load(v61_cache_p)
        print(f"[EVAL 2026] Loaded cached Unified v6.1 predictions ({len(v61_strat_df)} hourly rows).", flush=True)
    else:
        print(f"[EVAL 2026] Running Unified v6.1 standalone on {len(eval_dates)} blind 2026 dates...", flush=True)
        v61_strat_df, v61_nc_dfs = run_v61_on_2026_dates(eval_dates, obs_15m, nwp_raw)
        import joblib as _jl
        _jl.dump((v61_strat_df, v61_nc_dfs), v61_cache_p, compress=3)
    h26_08_20 = h26_08_20.merge(v61_strat_df, on=["date", "hour"], how="left")

    # Compute exact Layer 0 soft blend (`w_v61 * Unified_v61 + (1 - w_v61) * R3_Spec` on R3/v61 windows;
    # pure R3 when w_v61 == 0, exact pure_v61 when w_v61 == 1.0!)
    for cid in ("T_2200", "T_0700", "T_0830", "T_1100"):
        wv = h26_08_20["l0_w_v61"].fillna(0.0).values
        v6 = h26_08_20[f"v61_ws_{cid}"].values
        r3v = h26_08_20[f"r3_ws_{cid}"].values
        # Exact zero-regression: if wv >= 0.999 and v6 finite -> exact v6; else soft blend where v6 finite, else r3v
        blend = np.where(
            np.isfinite(v6),
            np.where(wv >= 0.999, v6, wv * v6 + (1.0 - wv) * r3v),
            r3v,
        )
        h26_08_20[f"blend_ws_{cid}"] = blend

    # --- 4. Strategic Evaluation Tables on Blind 2026 ---
    def eval_subset(sub: pd.DataFrame) -> dict[str, Any]:
        y_ws = sub["ws_obs_mean"].values
        y_wd = sub["wd_obs_vec"].values
        y_wg = sub["wg_obs_max"].values
        return {
            "ICON_EU_raw": eval_wind_metrics(y_ws, sub["ws10_vada_nwp"].values, y_wd, sub["wd10_vada_nwp"].values, y_wg, sub["wg10_vada_nwp"].values),
            "AR25_raw": eval_wind_metrics(y_ws, sub["ar25_ws"].values, y_wd, sub["ar25_wd"].values, y_wg, sub["ar25_wg"].values),
            "ICON_2I_raw": eval_wind_metrics(y_ws, sub["icon2i_ws"].values, y_wd, sub["icon2i_wd"].values, y_wg, sub["icon2i_wg"].values),
            "AR_HD_raw": eval_wind_metrics(y_ws, sub["arhd_ws"].values, y_wd, sub["arhd_wd"].values, y_wg, sub["arhd_wg"].values),
            "Unified_v61_T2200": eval_wind_metrics(y_ws, sub["v61_ws_T_2200"].values, hw50=sub["v61_h50_T_2200"].values, hw80=sub["v61_h80_T_2200"].values),
            "Unified_v61_T0830": eval_wind_metrics(y_ws, sub["v61_ws_T_0830"].values, hw50=sub["v61_h50_T_0830"].values, hw80=sub["v61_h80_T_0830"].values),
            "Unified_v61_T1100": eval_wind_metrics(y_ws, sub["v61_ws_T_1100"].values, hw50=sub["v61_h50_T_1100"].values, hw80=sub["v61_h80_T_1100"].values),
            "R3_Spec_T2200": eval_wind_metrics(y_ws, sub["r3_ws_T_2200"].values, y_wd, sub["r3_wd_T_2200"].values, y_wg, sub["r3_wg_T_2200"].values, sub["r3_hw50_T_2200"].values, sub["r3_hw80_T_2200"].values),
            "R3_Spec_T0700": eval_wind_metrics(y_ws, sub["r3_ws_T_0700"].values, y_wd, sub["r3_wd_T_0700"].values, y_wg, sub["r3_wg_T_0700"].values, sub["r3_hw50_T_0700"].values, sub["r3_hw80_T_0700"].values),
            "R3_Spec_T0830": eval_wind_metrics(y_ws, sub["r3_ws_T_0830"].values, y_wd, sub["r3_wd_T_0830"].values, y_wg, sub["r3_wg_T_0830"].values, sub["r3_hw50_T_0830"].values, sub["r3_hw80_T_0830"].values),
            "R3_Spec_T1100": eval_wind_metrics(y_ws, sub["r3_ws_T_1100"].values, y_wd, sub["r3_wd_T_1100"].values, y_wg, sub["r3_wg_T_1100"].values, sub["r3_hw50_T_1100"].values, sub["r3_hw80_T_1100"].values),
            "Layer0_Blend_T0830": eval_wind_metrics(y_ws, sub["blend_ws_T_0830"].values),
            "Layer0_Blend_T1100": eval_wind_metrics(y_ws, sub["blend_ws_T_1100"].values),
        }

    sub_r3 = h26_08_20[h26_08_20["regime"] == "R3"].copy()
    sub_r3_r1 = h26_08_20[((h26_08_20["regime"] == "R3") & (h26_08_20["next_regime"] == "R1")) | ((h26_08_20["regime"] == "R1") & (h26_08_20["prev_regime"] == "R3"))].copy()
    sub_r2_r3 = h26_08_20[((h26_08_20["regime"] == "R3") & (h26_08_20["prev_regime"] == "R2")) | ((h26_08_20["regime"] == "R2") & (h26_08_20["next_regime"] == "R3"))].copy()
    sub_wr3_pos = h26_08_20[(h26_08_20["l0_w_r3"].fillna(0.0) > 0.0) & h26_08_20["v61_ws_T_0830"].notna()].copy()
    sub_r3_active = h26_08_20[(h26_08_20["l0_active_engine"] == "specialist_R3") & h26_08_20["v61_ws_T_0830"].notna()].copy()

    strat_r3_metrics = eval_subset(sub_r3)
    strat_r3_r1_metrics = eval_subset(sub_r3_r1)
    strat_r2_r3_metrics = eval_subset(sub_r2_r3)
    strat_wr3_pos_metrics = eval_subset(sub_wr3_pos)
    strat_r3_active_metrics = eval_subset(sub_r3_active)

    seasonal_r3 = {s: eval_subset(sub_r3[sub_r3["season"] == s]) for s in ["DJF", "MAM", "JJA", "SON"]}

    print("\n=== STRATEGIC 08..20h ON 2026 BLIND R3 (n={}) ===".format(len(sub_r3)), flush=True)
    for k in ("ICON_EU_raw", "ICON_2I_raw", "AR25_raw", "Unified_v61_T0830", "R3_Spec_T2200", "R3_Spec_T0700", "R3_Spec_T0830", "R3_Spec_T1100", "Layer0_Blend_T0830"):
        m = strat_r3_metrics[k]
        print(f"  {k:20s}: MAE={m.get('ws_mae','-'):>5} RMSE={m.get('ws_rmse','-'):>5} Bias={m.get('ws_bias','-'):>6} | Dir={m.get('wd_mae_deg','-'):>4} | Gust={m.get('wg_mae','-'):>5} | Cov50={m.get('cov50_pct','-'):>4}% Cov80={m.get('cov80_pct','-'):>4}%", flush=True)

    print("\n=== SEASONAL 2026 BLIND R3 (T_0830 MAE kn) ===", flush=True)
    for s in ["DJF", "MAM", "JJA", "SON"]:
        ms = seasonal_r3[s]
        print(f"  {s} (n={ms['R3_Spec_T0830']['n']:3d}): AR25={ms['AR25_raw']['ws_mae']:.2f} | ICON2I={ms['ICON_2I_raw']['ws_mae']:.2f} | v6.1={ms['Unified_v61_T0830']['ws_mae']:.2f} | R3_Spec={ms['R3_Spec_T0830']['ws_mae']:.2f} | Blend={ms['Layer0_Blend_T0830']['ws_mae']:.2f}", flush=True)

    print("\n=== TRANSITIONS & LAYER-0 ROUTED WINDOWS (2026 BLIND, T_0830) ===", flush=True)
    for tag, md in [
        ("R3 -> R1 veering", strat_r3_r1_metrics),
        ("R2 -> R3 post-frontal", strat_r2_r3_metrics),
        ("Layer0 w_R3 > 0", strat_wr3_pos_metrics),
        ("Layer0 active=spec_R3", strat_r3_active_metrics),
    ]:
        print(f"  {tag:24s} (n={md['R3_Spec_T0830']['n']:3d}): AR25={md['AR25_raw']['ws_mae']:.2f} | v6.1={md['Unified_v61_T0830']['ws_mae']:.2f} | R3_Spec={md['R3_Spec_T0830']['ws_mae']:.2f} (Dir={md['R3_Spec_T0830'].get('wd_mae_deg','-')}) | Blend={md['Layer0_Blend_T0830']['ws_mae']:.2f}", flush=True)

    # --- 5. Causal Nowcaster Evaluation on Blind 2026 (+15m .. +240m) ---
    print("\n=== CAUSAL NOWCASTER ON 2026 BLIND R3 (+15m .. +240m) ===", flush=True)
    h26_train_hrs = h26[h26["hour"].isin(r3cfg.TRAIN_DAYTIME_HOURS)].copy().reset_index(drop=True)
    p_s0830_all = spec.predict_strategic_hourly(h26_train_hrs, sent26, h26, cutoff_h=8.5)
    h26_strat_df = pd.DataFrame({
        "time_solare": h26_train_hrs["time_solare"].values,
        "r3_strat_ws": p_s0830_all["ws"],
        "r3_strat_wg": p_s0830_all["wg"],
        "r3_strat_ux": p_s0830_all["ux"],
        "r3_strat_uy": p_s0830_all["uy"],
    })
    strat_15_26 = r3m._interpolate_hourly_strat_to_15m(h26_strat_df, m15_26["dt"])

    nowcast_2026_r3: dict[str, Any] = {}
    nowcast_2026_r3_all15m: dict[str, Any] = {}
    for h_min in r3cfg.NOWCAST_HORIZONS_MIN:
        hf26 = r3m.build_nowcast_horizon_frame(m15_26, strat_15_26, h_min=h_min)
        hf26 = hf26[hf26["y_ws_fut"].notna()].copy().reset_index(drop=True)
        p_nc = spec.predict_nowcast_horizon(hf26, h_min=h_min)
        hf26["r3_nc_ws"] = p_nc["ws"]
        hf26["r3_nc_hw50"] = p_nc["hw50"]
        hf26["r3_nc_hw80"] = p_nc["hw80"]
        hf26["r3_nc_wd"] = p_nc["wd"]
        hf26["r3_nc_wg"] = p_nc["wg"]

        # All 15-minute R3 target slots (08..20h)
        m_r3_15 = (hf26["regime_fut"] == "R3") & (hf26["hrf"] >= 8.0) & (hf26["hrf"] <= 20.0) & (hf26["hr0"] >= 8.5)
        s15 = hf26[m_r3_15]
        nowcast_2026_r3_all15m[str(h_min)] = {
            "Persistence": eval_wind_metrics(s15["y_ws_fut"], s15["obs_ws_t0"]),
            "AR25_raw": eval_wind_metrics(s15["y_ws_fut"], s15["ar25_ws_fut"]),
            "ICON_2I_raw": eval_wind_metrics(s15["y_ws_fut"], s15["icon2i_ws_fut"]),
            "R3_Nowcast": eval_wind_metrics(s15["y_ws_fut"], s15["r3_nc_ws"], s15["y_wd_fut"], s15["r3_nc_wd"], s15["y_wg_fut"], s15["r3_nc_wg"], s15["r3_nc_hw50"], s15["r3_nc_hw80"]),
        }

        # Exact paired comparison with Unified v6.1 Stage 3 (hourly issue marks 09..19h)
        vdf = v61_nc_dfs[h_min]
        paired = s15.merge(vdf, on=["dt", "date"], how="inner")
        # Attach Layer 0 weight at target hour
        paired["target_hr"] = np.floor(paired["hrf"]).astype(int)
        paired = paired.merge(l0_26[["date", "hour", "l0_w_v61"]].rename(columns={"hour": "target_hr"}), on=["date", "target_hr"], how="left")
        wv_nc = paired["l0_w_v61"].fillna(0.0).values
        blend_nc = np.where(wv_nc >= 0.999, paired["v61_nc_ws"].values, wv_nc * paired["v61_nc_ws"].values + (1.0 - wv_nc) * paired["r3_nc_ws"].values)

        ar_wd_fut = r3m.uv_to_wd_deg(paired["ar25_ux_fut"], paired["ar25_uy_fut"])
        ic_wd_fut = r3m.uv_to_wd_deg(paired["icon2i_ux_fut"], paired["icon2i_uy_fut"])
        nowcast_2026_r3[str(h_min)] = {
            "Persistence": eval_wind_metrics(paired["y_ws_fut"], paired["obs_ws_t0"]),
            "AR25_raw": eval_wind_metrics(paired["y_ws_fut"], paired["ar25_ws_fut"], paired["y_wd_fut"], ar_wd_fut, paired["y_wg_fut"], paired["ar25_wg_fut"]),
            "ICON_2I_raw": eval_wind_metrics(paired["y_ws_fut"], paired["icon2i_ws_fut"], paired["y_wd_fut"], ic_wd_fut, paired["y_wg_fut"], paired["icon2i_wg_fut"]),
            "Unified_v61_Stage3": eval_wind_metrics(paired["y_ws_fut"], paired["v61_nc_ws"]),
            "R3_Nowcast": eval_wind_metrics(paired["y_ws_fut"], paired["r3_nc_ws"], paired["y_wd_fut"], paired["r3_nc_wd"], paired["y_wg_fut"], paired["r3_nc_wg"], paired["r3_nc_hw50"], paired["r3_nc_hw80"]),
            "Layer0_Blend_Nowcast": eval_wind_metrics(paired["y_ws_fut"], blend_nc),
        }
        mr = nowcast_2026_r3[str(h_min)]
        print(f"  +{h_min:3d}m (n={mr['R3_Nowcast']['n']:3d}): Pers={mr['Persistence']['ws_mae']:.2f} | AR25={mr['AR25_raw']['ws_mae']:.2f} | v6.1={mr['Unified_v61_Stage3']['ws_mae']:.2f} | R3_NC={mr['R3_Nowcast']['ws_mae']:.2f} (Dir={mr['R3_Nowcast'].get('wd_mae_deg','-')} Gust={mr['R3_Nowcast'].get('wg_mae','-')} Cov50={mr['R3_Nowcast'].get('cov50_pct')}% Cov80={mr['R3_Nowcast'].get('cov80_pct')}%) | Blend={mr['Layer0_Blend_Nowcast']['ws_mae']:.2f}", flush=True)

    # --- 6. Zero-Regression Verification on R1 (GEMINI.md: June 16 + 8 Sample Days) ---
    j16_dates = [d for d, _ in r3cfg.JUNE_2026_MAESTRALE_16]
    j16_df = h26_08_20[h26_08_20["date"].isin(j16_dates)].copy()
    j16_v61 = eval_wind_metrics(j16_df["ws_obs_mean"], j16_df["v61_ws_T_0830"])
    j16_blend = eval_wind_metrics(j16_df["ws_obs_mean"], j16_df["blend_ws_T_0830"])
    j16_r3_only = eval_wind_metrics(j16_df["ws_obs_mean"], j16_df["r3_ws_T_0830"])

    # Also check June 16 nowcast +1h/+2h/+3h (v6.1 vs Layer0+R3 blend)
    j16_nc_check = {}
    for h_min in r3cfg.NOWCAST_PRIMARY_HOURS_MIN:
        hf26 = r3m.build_nowcast_horizon_frame(m15_26[m15_26["date"].isin(j16_dates)], strat_15_26, h_min=h_min)
        hf26 = hf26[hf26["y_ws_fut"].notna()].copy()
        p_nc = spec.predict_nowcast_horizon(hf26, h_min=h_min)
        hf26["r3_nc_ws"] = p_nc["ws"]
        pr = hf26.merge(v61_nc_dfs[h_min], on=["dt", "date"], how="inner")
        pr["target_hr"] = np.floor(pr["hrf"]).astype(int)
        pr = pr.merge(l0_26[["date", "hour", "l0_w_v61"]].rename(columns={"hour": "target_hr"}), on=["date", "target_hr"], how="left")
        wv = pr["l0_w_v61"].fillna(1.0).values
        bl = np.where(wv >= 0.999, pr["v61_nc_ws"].values, wv * pr["v61_nc_ws"].values + (1.0 - wv) * pr["r3_nc_ws"].values)
        j16_nc_check[f"+{h_min//60}h"] = {
            "n": int(len(pr)),
            "v61_mae": round(float(np.mean(np.abs(pr["v61_nc_ws"] - pr["y_ws_fut"]))), 3),
            "layer0_blend_mae": round(float(np.mean(np.abs(bl - pr["y_ws_fut"]))), 3),
            "delta_mae": round(float(np.mean(np.abs(bl - pr["y_ws_fut"])) - np.mean(np.abs(pr["v61_nc_ws"] - pr["y_ws_fut"]))), 4),
        }

    # Per-day June 16 & 8 Sample Days audit
    j16_per_day = []
    for d, note in r3cfg.JUNE_2026_MAESTRALE_16:
        gd = j16_df[j16_df["date"] == d]
        m_v6 = float(np.mean(np.abs(gd["v61_ws_T_0830"] - gd["ws_obs_mean"])))
        m_bl = float(np.mean(np.abs(gd["blend_ws_T_0830"] - gd["ws_obs_mean"])))
        n_blend_hrs = int((gd["l0_w_v61"] < 0.999).sum())
        j16_per_day.append({
            "date": d, "note": note, "n_blend_hrs": n_blend_hrs,
            "v61_mae": round(m_v6, 2), "blend_mae": round(m_bl, 2),
            "delta_mae": round(m_bl - m_v6, 3),
        })

    sample8_per_day = []
    for d in r3cfg.SAMPLE_DAYS_8:
        gd = h26_08_20[h26_08_20["date"] == d]
        m_v6 = float(np.mean(np.abs(gd["v61_ws_T_0830"] - gd["ws_obs_mean"])))
        m_bl = float(np.mean(np.abs(gd["blend_ws_T_0830"] - gd["ws_obs_mean"])))
        m_r3 = float(np.mean(np.abs(gd["r3_ws_T_0830"] - gd["ws_obs_mean"])))
        regs = sorted(gd["regime"].dropna().unique().tolist())
        sample8_per_day.append({
            "date": d, "regimes": regs,
            "n_blend_hrs": int((gd["l0_w_v61"] < 0.999).sum()),
            "v61_mae": round(m_v6, 2), "blend_mae": round(m_bl, 2), "r3_mae": round(m_r3, 2),
            "delta_blend_vs_v61": round(m_bl - m_v6, 3),
        })

    print("\n=== ZERO-REGRESSION AUDIT ON R1 (GEMINI.md) ===", flush=True)
    print(f"  June 16 Maestrale (T_0830 08-20h): v6.1={j16_v61['ws_mae']:.3f} kn | Layer0+R3={j16_blend['ws_mae']:.3f} kn (delta={j16_blend['ws_mae']-j16_v61['ws_mae']:+.3f} kn)", flush=True)
    print(f"  June 16 Nowcast (+1h/+2h/+3h): {j16_nc_check}", flush=True)
    for row in sample8_per_day:
        print(f"  Sample {row['date']} {str(row['regimes']):18s}: v6.1={row['v61_mae']:.2f} | Blend={row['blend_mae']:.2f} (delta={row['delta_blend_vs_v61']:+.3f}) | R3={row['r3_mae']:.2f}", flush=True)

    # --- 7. Formal Invariance Tests & Resource Profiling ---
    inv_tests = run_invariance_tests(spec, h26, sent26, m15_26)
    res_prof = profile_resources(art_path, h26, sent26, m15_26)
    print(f"\n=== INVARIANTS: all_passed={inv_tests['all_passed']} ===", flush=True)
    print(f"=== RESOURCES: joblib={res_prof['artifact_size_mb']} MB | RAM peak={res_prof['tracemalloc_peak_inference_mb']} MB | Latency={res_prof['day_inference_mean_ms']} ms (p95={res_prof['day_inference_p95_ms']} ms) ===", flush=True)

    # --- 8. Gate Verdict (`docs/TASKS.md` §4.1 Benchmark Unico 4-Stagioni) ---
    best_nwp_strat_mae = min(strat_r3_metrics["ICON_EU_raw"]["ws_mae"], strat_r3_metrics["AR25_raw"]["ws_mae"], strat_r3_metrics["ICON_2I_raw"]["ws_mae"])
    best_nwp_dir_mae = min(strat_r3_metrics["ICON_EU_raw"]["wd_mae_deg"], strat_r3_metrics["AR25_raw"]["wd_mae_deg"], strat_r3_metrics["ICON_2I_raw"]["wd_mae_deg"])
    best_nwp_wg_mae = min(strat_r3_metrics["ICON_EU_raw"]["wg_mae"], strat_r3_metrics["AR25_raw"]["wg_mae"], strat_r3_metrics["ICON_2I_raw"]["wg_mae"])
    r3_t0830 = strat_r3_metrics["R3_Spec_T0830"]
    v61_t0830 = strat_r3_metrics["Unified_v61_T0830"]

    nc_beats_all_123 = all(
        nowcast_2026_r3[str(hm)]["R3_Nowcast"]["ws_mae"] < nowcast_2026_r3[str(hm)]["Unified_v61_Stage3"]["ws_mae"]
        and nowcast_2026_r3[str(hm)]["R3_Nowcast"]["ws_mae"] < nowcast_2026_r3[str(hm)]["AR25_raw"]["ws_mae"]
        for hm in r3cfg.NOWCAST_PRIMARY_HOURS_MIN
    )
    zero_reg_j16 = (j16_blend["ws_mae"] <= j16_v61["ws_mae"] + 0.02) and all(v["delta_mae"] <= 0.02 for v in j16_nc_check.values())
    zero_reg_s8 = all(r["delta_blend_vs_v61"] <= 0.05 for r in sample8_per_day if "R2" not in r["regimes"])

    gate_checks = {
        "beats_all_raw_nwp_ws_strategic": bool(r3_t0830["ws_mae"] < best_nwp_strat_mae),
        "beats_unified_v61_ws_strategic": bool(r3_t0830["ws_mae"] < v61_t0830["ws_mae"]),
        "beats_all_raw_nwp_dir_strategic": bool(r3_t0830["wd_mae_deg"] < best_nwp_dir_mae),
        "beats_all_raw_nwp_gust_strategic": bool(r3_t0830["wg_mae"] < best_nwp_wg_mae),
        "beats_v61_and_nwp_nowcast_1h_2h_3h": bool(nc_beats_all_123),
        "zero_regression_june16_r1": bool(zero_reg_j16),
        "zero_regression_8_sample_days": bool(zero_reg_s8),
        "all_invariants_passed": bool(inv_tests["all_passed"]),
        "within_cloud_run_1gi_budget": bool(res_prof["within_1gi_budget"]),
    }
    gate_passed = all(gate_checks.values())
    print(f"\n=== PROMOTION GATE VERDICT: {'PASS' if gate_passed else 'CONDITIONAL / FAIL'} ===", flush=True)
    for gk, gv in gate_checks.items():
        print(f"  [{'PASS' if gv else 'FAIL'}] {gk}", flush=True)

    # --- 9. Export JSON Summary, Example API Payloads & Diagnostic 4-Panel PNG ---
    # Pick 4 representative 2026 days for API schema example (DJF strong Libeccio, R2->R3 post-frontal, R3->R1 veering, Sample 2026-05-02)
    r3_by_d = sub_r3.groupby("date").agg(n_r3=("hour", "count"), max_ws=("ws_obs_mean", "max"), season=("season", "first")).reset_index()
    djf_cands = r3_by_d[(r3_by_d["season"] == "DJF") & (r3_by_d["n_r3"] >= 4)].sort_values("max_ws", ascending=False)
    djf_best = str(djf_cands["date"].iloc[0]) if len(djf_cands) else str(r3_by_d.sort_values("max_ws", ascending=False)["date"].iloc[0])
    pf_cands = sub_r2_r3[sub_r2_r3["regime"] == "R3"].groupby("date")["ws_obs_mean"].max().sort_values(ascending=False)
    pf_best = str(pf_cands.index[0]) if len(pf_cands) else djf_best
    vr_cands = sub_r3_r1[sub_r3_r1["regime"] == "R3"].groupby("date").size().sort_values(ascending=False)
    vr_best = str(vr_cands.index[0]) if len(vr_cands) else "2026-05-02"

    w_raw = pd.read_parquet(os.path.join(r3cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    h_raw = pd.read_parquet(os.path.join(r3cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    w_ctx = cbr.enrich_windows_3h_context(w_raw)
    h_ctx = cbr.enrich_hourly_context(h_raw, w_ctx)

    api_examples = {}
    for d_ex in dict.fromkeys([djf_best, pf_best, vr_best, "2026-05-02"]):
        hd = h26[h26["date"] == d_ex]
        sd = sent26[sent26["date"] == d_ex]
        md = m15_26[m15_26["date"] == d_ex]
        l0_pay = router.run_day_inference(d_ex, w_ctx[w_ctx["date"] == d_ex], h_ctx[h_ctx["date"] == d_ex], sd, checkpoint_id="T_0830")
        v61_d = v61_strat_df[v61_strat_df["date"] == d_ex].sort_values("hour")
        v61_pay = {"med": v61_d["v61_ws_T_0830"].tolist()} if len(v61_d) == 13 else None
        api_examples[d_ex] = spec.run_day_inference(
            d_ex, hd, sd, md, checkpoint_id="T_0830", layer0_payload=l0_pay, v61_payload=v61_pay
        )

    summary = {
        "task": "T05_specialist_R3_libeccio",
        "timezone": r3cfg.TZ_SOLARE_STR,
        "trained_on": art["trained_on"],
        "validated_on": "2026-01-01..2026-12-31 (100% blind)",
        "oof_2025": oof_2025,
        "strategic_2026_r3": strat_r3_metrics,
        "seasonal_2026_r3": seasonal_r3,
        "transitions_2026": {
            "R3_to_R1_veering": strat_r3_r1_metrics,
            "R2_to_R3_post_frontal": strat_r2_r3_metrics,
            "Layer0_w_R3_gt_0": strat_wr3_pos_metrics,
            "Layer0_active_specialist_R3": strat_r3_active_metrics,
        },
        "nowcast_2026_r3": nowcast_2026_r3,
        "nowcast_2026_r3_all15m": nowcast_2026_r3_all15m,
        "zero_regression_r1": {
            "june_2026_16_strategic_T0830": {
                "Unified_v61": j16_v61,
                "Layer0_Blend_R3": j16_blend,
                "R3_Specialist_standalone": j16_r3_only,
                "delta_blend_vs_v61_mae": round(j16_blend["ws_mae"] - j16_v61["ws_mae"], 4),
            },
            "june_2026_16_nowcast": j16_nc_check,
            "june_2026_16_per_day": j16_per_day,
            "sample_8_days": sample8_per_day,
        },
        "invariance_tests": inv_tests,
        "resource_profile": res_prof,
        "gate_checks": gate_checks,
        "gate_passed": gate_passed,
        "case_study_date": djf_best,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }

    os.makedirs(r3cfg.OUT_DIR, exist_ok=True)
    with open(r3cfg.SUMMARY_JSON_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    with open(r3cfg.SAMPLE_API_JSON_PATH, "w") as f:
        json.dump(api_examples, f, indent=2)

    case_df = h26_08_20[h26_08_20["date"] == djf_best].sort_values("hour").copy()
    plot_validation_dashboard(summary, sub_r3, case_df, r3cfg.DIAGNOSTIC_PNG_PATH)
    print(f"\n[DONE] Validation summary -> {r3cfg.SUMMARY_JSON_PATH}", flush=True)
    print(f"[DONE] API schema example -> {r3cfg.SAMPLE_API_JSON_PATH}", flush=True)
    print(f"[DONE] Diagnostic chart   -> {r3cfg.DIAGNOSTIC_PNG_PATH}", flush=True)
    print(f"[DONE] Total elapsed: {summary['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()

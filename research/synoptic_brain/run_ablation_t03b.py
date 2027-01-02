"""
Runner Ablazione T03b — Gate 3: Punti Esterni (+3/4) + 2o Modello ECMWF IFS
===========================================================================
Esegue il test di ablazione a parita ESATTA di split (`Train 2025 -> Blind 2026`),
etichette T02 congelate, calibrazione multi-classe 2025 OOF CV 6-fold, ottimizzazione
soglie su 2025 OOF CV (zero leakage sul 2026) e Safety Override osservativo identico.

Esperimenti valutati:
  - BASE_12PT                  : T03 attuale (12pt ICON-EU, 79 feat 3h / 61 feat 1h)
  - EXP_A_ANCONA_16PT          : +4pt esterni (ANCONA, MENORCA, CORSICA_W, LIONE) su ICON-EU
  - EXP_A_VENEZIA_16PT         : +4pt esterni (VENEZIA, MENORCA, CORSICA_W, LIONE) su ICON-EU
  - EXP_A_3PT_ANCONA           : +3pt esterni (ANCONA, MENORCA, CORSICA_W — senza Lione)
  - EXP_A_3PT_VENEZIA          : +3pt esterni (VENEZIA, MENORCA, CORSICA_W — senza Lione)
  - EXP_A_ALL5_17PT            : +5pt esterni (tutti e 5)
  - EXP_B_ECMWF_FULL_12PT      : 12pt ICON-EU + 12pt ECMWF IFS 0.25 + spread (ICON - EC) + consenso
  - EXP_B_ECMWF_COMPACT_12PT   : 12pt ICON-EU + subset compatto curato ECMWF + spread (anti-overfit)
  - EXP_B_ECMWF_SPREAD_12PT    : 12pt ICON-EU + solo spread & consenso inter-modello
  - EXP_AB_ANCONA_ECMWF_COMPACT: combinato (ANCONA 16pt + ECMWF compatto)
  - EXP_AB_VENEZIA_ECMWF_COMPACT: combinato (VENEZIA 16pt + ECMWF compatto)
  - EXP_AB_ANCONA_ECMWF_FULL   : combinato (ANCONA 16pt + ECMWF full)
  + Diagnostica marginale Leave-One-In per singolo punto esterno (+ANCONA, +VENEZIA, +MENORCA, +CORSICA_W, +LIONE).

Output:
  - `research/synoptic_brain/output/t03b_ablation_summary.json`
  - `research/synoptic_brain/output/t03b_ablation_comparison_2026.png`
"""
from __future__ import annotations

import os
import sys
import json
import time
import tempfile
import tracemalloc
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import config as t02_cfg
import features_and_regimes as far
import router_config as rcfg
import sentinel_loader as sload
import safety_override as so_mod
import central_brain_router as cbr
import validate_router_2026 as val26
import ablation_config as acfg
import ablation_features as afeat


# ---------------------------------------------------------------------------
# 1. Pipeline Training Parameterizzata (100% Identica a T03 `train_central_brain_2025`)
# ---------------------------------------------------------------------------
def train_router_variant_2025(
    win3h_ctx: pd.DataFrame,
    hourly_ctx: pd.DataFrame,
    sent_30m: pd.DataFrame,
    v61_obs_by_date: dict[str, str],
    extra_3h_feats: list[str],
    extra_1h_feats: list[str],
    variant_name: str,
    train_1h: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact T03 training + 2025 6-fold OOF calibration & threshold optimization for any feature set."""
    t0 = time.time()

    syn_3h_feats = list(rcfg.BASE_SYNOPTIC_3H_FEATURES) + list(rcfg.SYNOPTIC_CONTEXT_FEATURES) + list(extra_3h_feats)
    causal_3h_feats = list(cbr.PRIOR_PROB_COLS) + syn_3h_feats + list(rcfg.CAUSAL_OBS_FEATURES)
    causal_1h_feats = list(cbr.PRIOR_PROB_COLS) + list(cbr.HOURLY_SYNOPTIC_FEATURES) + list(extra_1h_feats) + list(rcfg.CAUSAL_OBS_FEATURES)

    # Deduplicate while preserving exact order
    syn_3h_feats = list(dict.fromkeys(syn_3h_feats))
    causal_3h_feats = list(dict.fromkeys(causal_3h_feats))
    causal_1h_feats = list(dict.fromkeys(causal_1h_feats))

    w25 = win3h_ctx[(win3h_ctx["year"] == 2025) & win3h_ctx["obs_complete"] & win3h_ctx["regime"].isin(cbr.CLASSES)].copy().reset_index(drop=True)
    y25_3h = w25["regime"].map(cbr.CLASS_TO_IDX).values

    # STEP A: Pure Synoptic 3h (`T_2200` & Prior)
    oof_syn_raw = np.zeros((len(w25), cbr.N_CLASSES), dtype=float)
    for fold_months in rcfg.OOF_CV_2025_FOLDS:
        va_m = w25["month"].isin(fold_months).values
        tr_m = ~va_m
        clf = HistGradientBoostingClassifier(**rcfg.HGBR_SYNOPTIC_PARAMS)
        clf.fit(w25.loc[tr_m, syn_3h_feats], y25_3h[tr_m])
        oof_syn_raw[va_m] = clf.predict_proba(w25.loc[va_m, syn_3h_feats])

    cal_syn_temp = cbr.fit_multiclass_calibrator(oof_syn_raw, y25_3h, mode="temp_only")
    cal_syn_tb = cbr.fit_multiclass_calibrator(oof_syn_raw, y25_3h, mode="temp_bias")
    m_t = cbr.compute_calibration_metrics(y25_3h, cbr.apply_calibrator(oof_syn_raw, cal_syn_temp))
    m_tb = cbr.compute_calibration_metrics(y25_3h, cbr.apply_calibrator(oof_syn_raw, cal_syn_tb))
    cal_syn = cal_syn_tb if m_tb["brier_multiclass"] <= m_t["brier_multiclass"] else cal_syn_temp
    oof_syn_cal = cbr.apply_calibrator(oof_syn_raw, cal_syn)

    model_syn_3h = HistGradientBoostingClassifier(**rcfg.HGBR_SYNOPTIC_PARAMS)
    model_syn_3h.fit(w25[syn_3h_feats], y25_3h)

    for k, c in enumerate(cbr.CLASSES):
        w25[f"prior_P_{c}"] = oof_syn_cal[:, k]

    w25_all = win3h_ctx[win3h_ctx["year"] == 2025].copy().reset_index(drop=True)
    w25_all = w25_all.merge(w25[["date", "block_id"] + cbr.PRIOR_PROB_COLS], on=["date", "block_id"], how="left")
    miss_p = w25_all[cbr.PRIOR_PROB_COLS[0]].isna()
    if miss_p.any():
        p_fill = cbr.apply_calibrator(model_syn_3h.predict_proba(w25_all.loc[miss_p, syn_3h_feats]), cal_syn)
        for k, c in enumerate(cbr.CLASSES):
            w25_all.loc[miss_p, f"prior_P_{c}"] = p_fill[:, k]

    # STEP B: Causal Multi-Checkpoint 3h
    w25_day = w25[w25["is_daytime"]].copy().reset_index(drop=True)
    h25_nwp = hourly_ctx[hourly_ctx["year"] == 2025].copy()
    cutoffs_3h = [7.0, 8.5, 11.0, 14.0, 17.0, None]
    stacked_3h = []
    for ch in cutoffs_3h:
        part = cbr.attach_causal_obs_snapshot(
            w25_day, sent_30m, h25_nwp, cutoff_h=ch,
            target_center_col="window_center_h", target_start_col="window_start_h",
        )
        part["_cutoff_tag"] = "OUTAGE" if ch is None else f"{ch:.1f}"
        stacked_3h.append(part)
    st3 = pd.concat(stacked_3h, ignore_index=True)
    y_st3 = st3["regime"].map(cbr.CLASS_TO_IDX).values

    oof_c3_raw = np.zeros((len(st3), cbr.N_CLASSES), dtype=float)
    for fold_months in rcfg.OOF_CV_2025_FOLDS:
        va_m = st3["month"].isin(fold_months).values
        tr_m = ~va_m
        clf = HistGradientBoostingClassifier(**rcfg.HGBR_CAUSAL_3H_PARAMS)
        clf.fit(st3.loc[tr_m, causal_3h_feats], y_st3[tr_m])
        oof_c3_raw[va_m] = clf.predict_proba(st3.loc[va_m, causal_3h_feats])

    real_mask = st3["_cutoff_tag"].isin(["7.0", "8.5", "11.0", "14.0", "17.0"]).values
    cal_c3 = cbr.fit_multiclass_calibrator(oof_c3_raw[real_mask], y_st3[real_mask], mode="temp_bias")
    oof_c3_cal = cbr.apply_calibrator(oof_c3_raw, cal_c3)

    model_causal_3h = HistGradientBoostingClassifier(**rcfg.HGBR_CAUSAL_3H_PARAMS)
    model_causal_3h.fit(st3[causal_3h_feats], y_st3)

    # STEP C: Causal Rolling 1h (optional for fast 3h-only Leave-One-In diagnostics)
    model_causal_1h = None
    cal_c1 = None
    oof_1h_metrics = None
    if train_1h:
        h25_day = h25_nwp[(h25_nwp["hour"].between(6, 20)) & (h25_nwp["obs_n15"] >= 3) & h25_nwp["regime_1h_smooth"].isin(cbr.CLASSES)].copy().reset_index(drop=True)
        h25_day = cbr.interpolate_3h_priors_to_hourly(w25_all, h25_day)
        h25_day["h_center"] = h25_day["hour"].astype(float)
        h25_day["h_start"] = h25_day["hour"].astype(float)

        parts_1h = []
        for ch in [None, 7.0, 8.5, 11.0]:
            p1 = cbr.attach_causal_obs_snapshot(
                h25_day, sent_30m, h25_nwp, cutoff_h=ch,
                target_center_col="h_center", target_start_col="h_start",
            )
            p1["_mode_1h"] = "T_2200" if ch is None else f"T_{int(ch*100):04d}"
            parts_1h.append(p1)
        p1_live = cbr.attach_rolling_1h_live_obs(h25_day, sent_30m)
        p1_live["_mode_1h"] = "LIVE_1H"
        parts_1h.append(p1_live)
        st1 = pd.concat(parts_1h, ignore_index=True)
        y_st1 = st1["regime_1h_smooth"].map(cbr.CLASS_TO_IDX).values

        oof_c1_raw = np.zeros((len(st1), cbr.N_CLASSES), dtype=float)
        for fold_months in rcfg.OOF_CV_2025_FOLDS:
            va_m = st1["month"].isin(fold_months).values
            tr_m = ~va_m
            clf = HistGradientBoostingClassifier(**rcfg.HGBR_CAUSAL_1H_PARAMS)
            clf.fit(st1.loc[tr_m, causal_1h_feats], y_st1[tr_m])
            oof_c1_raw[va_m] = clf.predict_proba(st1.loc[va_m, causal_1h_feats])

        cal_c1 = cbr.fit_multiclass_calibrator(oof_c1_raw, y_st1, mode="temp_bias")
        oof_c1_cal = cbr.apply_calibrator(oof_c1_raw, cal_c1)
        live1_mask = (st1["_mode_1h"] == "LIVE_1H").values
        oof_1h_metrics = cbr.compute_classification_metrics(y_st1[live1_mask], oof_c1_cal[live1_mask])

        model_causal_1h = HistGradientBoostingClassifier(**rcfg.HGBR_CAUSAL_1H_PARAMS)
        model_causal_1h.fit(st1[causal_1h_feats], y_st1)

    # STEP D: Operational Threshold Optimization strictly on 2025 OOF
    m_0830 = (st3["_cutoff_tag"] == "8.5").values
    df_oof_0830 = st3.loc[m_0830, ["date", "month", "season", "block_id", "regime"]].copy().reset_index(drop=True)
    for k, c in enumerate(cbr.CLASSES):
        df_oof_0830[f"P_{c}"] = oof_c3_cal[m_0830, k]

    ft_opt = cbr.optimize_front_trigger_2025_oof(df_oof_0830, p_r2_col="P_R2")
    thr_front = float(ft_opt["selected"]["thr"])
    thr_watch = round(max(0.15, thr_front - 0.14), 2)
    v61_opt = cbr.optimize_v61_routing_thresholds_2025_oof(df_oof_0830, v61_obs_by_date, thr_front=thr_front)

    calibrated_routing = dict(rcfg.ROUTING_DEFAULTS)
    calibrated_routing.update({
        "thr_front_trigger": thr_front,
        "thr_front_watch": thr_watch,
        "thr_r1_route": float(v61_opt["thr_r1_route"]),
        "thr_r5_am_route": float(v61_opt["thr_r5_am_route"]),
    })

    artifact = {
        "version": f"layer0_ablation_{variant_name}",
        "trained_on": "2025-01-01..2025-12-31 (strict walk-forward blind to 2026)",
        "timezone": "Etc/GMT-1",
        "classes": cbr.CLASSES,
        "syn_3h_features": syn_3h_feats,
        "causal_3h_features": causal_3h_feats,
        "causal_1h_features": causal_1h_feats,
        "model_syn_3h": model_syn_3h,
        "cal_syn_3h": cal_syn,
        "model_causal_3h": model_causal_3h,
        "cal_causal_3h": cal_c3,
        "model_causal_1h": model_causal_1h,
        "cal_causal_1h": cal_c1,
        "routing_thresholds": calibrated_routing,
        "thermal_config": rcfg.THERMAL_REGIME_CONFIG,
        "safety_override_thresholds": rcfg.SAFETY_OVERRIDE_THRESHOLDS,
        "train_seconds": round(time.time() - t0, 1),
    }

    oof_diag = {
        "n_syn_3h_features": len(syn_3h_feats),
        "n_causal_3h_features": len(causal_3h_feats),
        "n_causal_1h_features": len(causal_1h_feats),
        "synoptic_3h_2025_oof_daytime": cbr.compute_classification_metrics(
            y25_3h[w25["is_daytime"].values], oof_syn_cal[w25["is_daytime"].values]
        ),
        "causal_3h_2025_oof_T0830": cbr.compute_classification_metrics(
            y_st3[m_0830], oof_c3_cal[m_0830]
        ),
        "causal_1h_2025_oof_live": oof_1h_metrics,
        "routing_thresholds": calibrated_routing,
    }
    return artifact, oof_diag


# ---------------------------------------------------------------------------
# 2. Valutazione Blind 2026 + Bootstrap a Blocchi Giornalieri (Significativita)
# ---------------------------------------------------------------------------
def evaluate_variant_blind_2026(
    artifact: dict[str, Any],
    w26_all: pd.DataFrame,
    w26_day: pd.DataFrame,
    h26_all: pd.DataFrame,
    h26_day: pd.DataFrame,
    sent_30m: pd.DataFrame,
    v61_obs_by_date: dict[str, str],
    so_by_db: dict[tuple[str, int], dict[str, Any]],
    ov_flags_w26: np.ndarray,
    profile_resources: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate a trained Layer 0 variant on Blind 2026 across all T03 metrics & benchmarks."""
    router = cbr.CentralBrainRouter(artifact)
    y26_day = w26_day["regime"].map(cbr.CLASS_TO_IDX).values
    y26_1h = h26_day["regime_1h_smooth"].map(cbr.CLASS_TO_IDX).values

    cp_metrics: dict[str, Any] = {}
    probs_store: dict[str, np.ndarray] = {}

    # T_2200
    p_t2200 = router.predict_synoptic_3h(w26_day)
    cp_metrics["T_2200"] = cbr.compute_classification_metrics(y26_day, p_t2200)
    probs_store["T_2200"] = p_t2200

    # T_0700, T_0830, T_1100
    for cid in ["T_0700", "T_0830", "T_1100"]:
        ch = rcfg.CHECKPOINTS[cid]["obs_cutoff_h"]
        p_cal = router.predict_causal_3h(w26_day, sent_30m, h26_all, cutoff_h=ch)
        cp_metrics[cid] = cbr.compute_classification_metrics(y26_day, p_cal)
        probs_store[cid] = p_cal

    # Rolling 1h (T_0830_1H & LIVE_1H)
    has_1h = router.art.get("model_causal_1h") is not None
    if has_1h:
        p_1h_0830 = router.predict_hourly_1h(w26_all, h26_day, sent_30m, cutoff_h=8.5, rolling_live=False)
        p_1h_live = router.predict_hourly_1h(w26_all, h26_day, sent_30m, rolling_live=True)
        cp_metrics["T_0830_1H"] = cbr.compute_classification_metrics(y26_1h, p_1h_0830)
        cp_metrics["LIVE_1H"] = cbr.compute_classification_metrics(y26_1h, p_1h_live)
        probs_store["LIVE_1H"] = p_1h_live

    # Outage fallback
    df_out = w26_day.copy()
    for k, c in enumerate(cbr.CLASSES):
        df_out[f"prior_P_{c}"] = p_t2200[:, k]
    df_out = cbr.attach_causal_obs_snapshot(
        df_out, sent_30m, h26_all, cutoff_h=None,
        target_center_col="window_center_h", target_start_col="window_start_h",
    )
    p_out = cbr.apply_calibrator(
        router.art["model_causal_3h"].predict_proba(df_out[router.art["causal_3h_features"]]),
        router.art["cal_causal_3h"],
    )
    cp_metrics["OUTAGE_FALLBACK_3H"] = cbr.compute_classification_metrics(y26_day, p_out)

    # Seasonal breakdown on T_0830 & LIVE_1H
    seasonal = {"T_0830": {}, "LIVE_1H": {}}
    for seas in t02_cfg.SEASON_ORDER:
        m3 = (w26_day["season"].values == seas)
        if m3.sum() >= 20:
            seasonal["T_0830"][seas] = cbr.compute_classification_metrics(y26_day[m3], probs_store["T_0830"][m3])
        if has_1h:
            m1 = (h26_day["season"].values == seas)
            if m1.sum() >= 50:
                seasonal["LIVE_1H"][seas] = cbr.compute_classification_metrics(y26_1h[m1], probs_store["LIVE_1H"][m1])

    # Front Trigger (prob-only & +Safety Override)
    thr_front = router.routing_thr["thr_front_trigger"]
    ft_summary = {}
    for cid in ["T_2200", "T_0830", "T_1100"]:
        r2_idx = cbr.CLASS_TO_IDX["R2"]
        ft_summary[cid] = {
            "prob_only": val26.eval_front_trigger_metrics(w26_day, probs_store[cid][:, r2_idx], thr=thr_front, override_win=None),
            "with_safety_override": val26.eval_front_trigger_metrics(w26_day, probs_store[cid][:, r2_idx], thr=thr_front, override_win=ov_flags_w26),
        }

    # Zero-Regression Unified v6.1 Coverage (Apr-Oct 2026)
    routing_cov = {}
    for cid in ["T_2200", "T_0830", "T_1100"]:
        rsum, _ = val26.eval_routing_coverage_2026(w26_day, probs_store[cid], v61_obs_by_date, router.routing_thr, so_by_date_block=None)
        routing_cov[cid] = rsum

    # 16 June 2026 Maestrale Days + 8 Sample Days + 3 Extra Days (require full 3h+1h router)
    june_routed_0830, june_routed_2200, june_ft_0830, june_pure_pm = 0, 0, 0, 0
    sample8_pass, sample8_exact_wins, sample8_tot_wins = 0, 0, 0
    sample8_detail, extra3_detail = {}, {}
    if has_1h:
        for d, _ in rcfg.JUNE_2026_MAESTRALE_16:
            w_d = w26_all[w26_all["date"] == d]
            h_d = h26_all[h26_all["date"] == d]
            s_d = sent_30m[sent_30m["date"] == d]
            r22 = router.run_day_inference(d, w_d, h_d, s_d, checkpoint_id="T_2200")
            r08 = router.run_day_inference(d, w_d, h_d, s_d, checkpoint_id="T_0830")
            june_routed_2200 += int(r22["day_decision"]["route_unified_v61"])
            june_routed_0830 += int(r08["day_decision"]["route_unified_v61"])
            june_ft_0830 += int(r08["day_decision"]["front_tracker_on"])
            w45 = [x for x in r08["windows_3h"] if x["block"] in ("W4", "W5")]
            june_pure_pm += int(all(x["transition_mode"] == "pure_v61" for x in w45))

        for d in rcfg.SAMPLE_DAYS_8:
            w_d = w26_all[w26_all["date"] == d]
            h_d = h26_all[h26_all["date"] == d]
            s_d = sent_30m[sent_30m["date"] == d]
            r08 = router.run_day_inference(d, w_d, h_d, s_d, checkpoint_id="T_0830")
            gw_t = w_d[w_d["is_daytime"]].sort_values("block_id")
            true_w = dict(zip(gw_t["block_code"], gw_t["regime"]))
            pred_w = {x["block"]: x["dominant_regime"] for x in r08["windows_3h"]}
            matches = sum(true_w.get(b) == pred_w.get(b) for b in true_w)
            sample8_exact_wins += matches
            sample8_tot_wins += len(true_w)
            if d == "2026-10-08":
                passed = (not r08["day_decision"]["route_unified_v61"]) and r08["day_decision"]["front_tracker_on"]
            else:
                passed = r08["day_decision"]["route_unified_v61"] and (not r08["day_decision"]["front_tracker_on"])
            sample8_pass += int(passed)
            sample8_detail[d] = {
                "pass": bool(passed),
                "route_v61": r08["day_decision"]["route_unified_v61"],
                "front_on": r08["day_decision"]["front_tracker_on"],
                "max_p_r2": r08["day_decision"]["metrics"]["max_p_r2_w2_w6"],
                "exact_windows": f"{matches}/{len(true_w)}",
            }

        for d, _ in rcfg.EXTRA_DIAGNOSTIC_DAYS:
            w_d = w26_all[w26_all["date"] == d]
            h_d = h26_all[h26_all["date"] == d]
            s_d = sent_30m[sent_30m["date"] == d]
            r08 = router.run_day_inference(d, w_d, h_d, s_d, checkpoint_id="T_0830")
            extra3_detail[d] = {
                "route_v61": r08["day_decision"]["route_unified_v61"],
                "front_on": r08["day_decision"]["front_tracker_on"],
                "max_p_r2": r08["day_decision"]["metrics"]["max_p_r2_w2_w6"],
                "win_dom": [x["dominant_regime"] for x in r08["windows_3h"]],
            }

    # Resource profile (artifact MB, inference ms, peak RAM)
    res_prof = {}
    if profile_resources:
        with tempfile.TemporaryDirectory() as tmpd:
            tp = os.path.join(tmpd, "model.joblib")
            joblib.dump(artifact, tp, compress=3)
            sz_mb = round(os.path.getsize(tp) / (1024.0 * 1024.0), 2)
            w_s = w26_all[w26_all["date"] == "2026-06-22"]
            h_s = h26_all[h26_all["date"] == "2026-06-22"]
            s_s = sent_30m[sent_30m["date"] == "2026-06-22"]
            tracemalloc.start()
            t_l0 = time.perf_counter()
            r_rel = cbr.CentralBrainRouter.load(tp)
            load_ms = round((time.perf_counter() - t_l0) * 1000.0, 1)
            lats = []
            for _ in range(5):
                ts = time.perf_counter()
                _ = r_rel.run_day_inference("2026-06-22", w_s, h_s, s_s, checkpoint_id="T_0830")
                lats.append((time.perf_counter() - ts) * 1000.0)
            _, pk = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            res_prof = {
                "artifact_size_mb": sz_mb,
                "load_ms": load_ms,
                "single_day_inference_ms": round(float(np.mean(lats)), 1),
                "traced_peak_mb": round(pk / (1024.0 * 1024.0), 2),
            }

    out = {
        "classification_metrics": cp_metrics,
        "seasonal_metrics": seasonal,
        "front_trigger": ft_summary,
        "v61_routing_coverage": routing_cov,
        "june_2026_16": {
            "routed_T2200": june_routed_2200,
            "routed_T0830": june_routed_0830,
            "false_front_trigger_T0830": june_ft_0830,
            "pure_v61_pm_days": june_pure_pm,
        },
        "sample_8": {
            "passed": sample8_pass,
            "exact_windows": f"{sample8_exact_wins}/{sample8_tot_wins}",
            "detail": sample8_detail,
        },
        "extra_3": extra3_detail,
        "resource_profile": res_prof,
    }
    return out, probs_store


def _fast_macro_f1(yt: np.ndarray, yp: np.ndarray, n_cls: int = cbr.N_CLASSES) -> float:
    cm = np.bincount(yt * n_cls + yp, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=1) + cm.sum(axis=0)
    f1s = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    return float(f1s.mean())


from scipy.stats import rankdata as _scipy_rankdata


def _fast_roc_auc(yk: np.ndarray, scores: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank-sum (C-speed scipy.stats.rankdata, tie-aware)."""
    n_pos = int(yk.sum())
    n_neg = len(yk) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = _scipy_rankdata(scores, method="average")
    rank_sum_pos = float(ranks[yk == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


def block_paired_bootstrap_deltas(
    dates: np.ndarray,
    y_true: np.ndarray,
    p_base: np.ndarray,
    p_cand: np.ndarray,
    n_boot: int = acfg.PROMOTION_GATES["bootstrap_iters"],
    seed: int = acfg.PROMOTION_GATES["bootstrap_seed"],
) -> dict[str, Any]:
    """
    Day-level block-paired bootstrap on Blind 2026 (accounts for intra-day autocorrelation).
    Returns delta = (candidate - baseline) with 95% CI and P(delta > 0) for every key metric.
    Note: for Log-Loss and Brier, NEGATIVE delta is better; we report both signed delta and P(improved).
    """
    rng = np.random.default_rng(seed)
    uniq_days = np.unique(dates)
    day_to_idx = {d: np.where(dates == d)[0] for d in uniq_days}
    idx_list = [day_to_idx[d] for d in uniq_days]
    n_days = len(uniq_days)

    pred_b = np.argmax(p_base, axis=1)
    pred_c = np.argmax(p_cand, axis=1)
    acc_b = (pred_b == y_true).astype(float)
    acc_c = (pred_c == y_true).astype(float)

    p_b_clip = np.clip(p_base, 1e-7, 1.0)
    p_b_clip = p_b_clip / p_b_clip.sum(axis=1, keepdims=True)
    p_c_clip = np.clip(p_cand, 1e-7, 1.0)
    p_c_clip = p_c_clip / p_c_clip.sum(axis=1, keepdims=True)

    y_oh = np.eye(cbr.N_CLASSES)[y_true]
    ll_b_row = -np.log(p_b_clip[np.arange(len(y_true)), y_true])
    ll_c_row = -np.log(p_c_clip[np.arange(len(y_true)), y_true])
    br_b_row = np.sum((p_b_clip - y_oh) ** 2, axis=1)
    br_c_row = np.sum((p_c_clip - y_oh) ** 2, axis=1)

    keys = ["accuracy", "macro_f1", "log_loss", "brier", "macro_auc", "R1_auc", "R2_auc", "R3_auc", "R4_auc", "R5_auc", "R6_auc"]
    boots = {k: [] for k in keys}

    for _ in range(n_boot):
        draw = rng.integers(0, n_days, size=n_days)
        sel = np.concatenate([idx_list[i] for i in draw])
        yt = y_true[sel]
        pb = p_b_clip[sel]
        pc = p_c_clip[sel]

        boots["accuracy"].append(float(acc_c[sel].mean() - acc_b[sel].mean()))
        boots["macro_f1"].append(_fast_macro_f1(yt, pred_c[sel]) - _fast_macro_f1(yt, pred_b[sel]))
        boots["log_loss"].append(float(ll_c_row[sel].mean() - ll_b_row[sel].mean()))
        boots["brier"].append(float(br_c_row[sel].mean() - br_b_row[sel].mean()))

        aucs_b, aucs_c = [], []
        for k, cname in enumerate(cbr.CLASSES):
            yk = (yt == k).astype(np.int8)
            ab = _fast_roc_auc(yk, pb[:, k])
            ac = _fast_roc_auc(yk, pc[:, k])
            if np.isfinite(ab) and np.isfinite(ac):
                boots[f"{cname}_auc"].append(float(ac - ab))
                aucs_b.append(ab)
                aucs_c.append(ac)
        if aucs_b:
            boots["macro_auc"].append(float(np.mean(aucs_c) - np.mean(aucs_b)))

    res = {}
    for k in keys:
        arr = np.asarray(boots[k], dtype=float)
        if len(arr) == 0:
            continue
        lower_better = k in ("log_loss", "brier")
        p_imp = float(np.mean(arr < 0.0)) if lower_better else float(np.mean(arr > 0.0))
        ci_lo, ci_hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        sig_pos = (ci_hi < 0.0) if lower_better else (ci_lo > 0.0)
        sig_neg = (ci_lo > 0.0) if lower_better else (ci_hi < 0.0)
        res[k] = {
            "delta_mean": round(float(np.mean(arr)), 4),
            "ci95_lo": round(ci_lo, 4),
            "ci95_hi": round(ci_hi, 4),
            "p_improved": round(p_imp, 3),
            "stat_sig": "GAIN" if sig_pos else ("LOSS" if sig_neg else "NS"),
        }
    return res


# ---------------------------------------------------------------------------
# 3. Costruzione Matrice Esperimenti
# ---------------------------------------------------------------------------
def build_experiment_matrix(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    avail_3h = catalog["available_3h_cols"]
    avail_1h = catalog["available_1h_cols"]

    def filt(cols: list[str], avail: set[str]) -> list[str]:
        return [c for c in cols if c in avail]

    def pts_3h(pt_names: list[str], cross: list[str] | None = None) -> list[str]:
        out = []
        for p in pt_names:
            out.extend(acfg.EXT_POINT_FEATURES_3H[p])
        if cross:
            out.extend(cross)
        return filt(out, avail_3h)

    def pts_1h(pt_names: list[str], cross: list[str] | None = None) -> list[str]:
        out = []
        for p in pt_names:
            out.extend(acfg.EXT_POINT_FEATURES_1H[p])
        if cross:
            out.extend(cross)
        return filt(out, avail_1h)

    ec_full_3h = filt(acfg.ECMWF_STATE_3H_CANDIDATES + acfg.ECMWF_SPREAD_3H_CANDIDATES, avail_3h)
    ec_full_1h = filt([acfg.map_3h_to_1h_ec_col(c) for c in (acfg.ECMWF_STATE_3H_CANDIDATES + acfg.ECMWF_SPREAD_3H_CANDIDATES)], avail_1h)

    ec_comp_3h = filt(acfg.ECMWF_COMPACT_3H_CANDIDATES, avail_3h)
    ec_comp_1h = filt([acfg.map_3h_to_1h_ec_col(c) for c in acfg.ECMWF_COMPACT_3H_CANDIDATES], avail_1h)

    ec_spr_3h = filt(acfg.ECMWF_SPREAD_3H_CANDIDATES, avail_3h)
    ec_spr_1h = filt([acfg.map_3h_to_1h_ec_col(c) for c in acfg.ECMWF_SPREAD_3H_CANDIDATES], avail_1h)

    anc4_3h = pts_3h(["ANCONA", "MENORCA", "CORSICA_W", "LIONE"], acfg.EXT_CROSS_FEATURES_ANCONA_3H)
    anc4_1h = pts_1h(["ANCONA", "MENORCA", "CORSICA_W", "LIONE"], acfg.EXT_CROSS_FEATURES_ANCONA_1H)

    ven4_3h = pts_3h(["VENEZIA", "MENORCA", "CORSICA_W", "LIONE"], acfg.EXT_CROSS_FEATURES_VENEZIA_3H)
    ven4_1h = pts_1h(["VENEZIA", "MENORCA", "CORSICA_W", "LIONE"], acfg.EXT_CROSS_FEATURES_VENEZIA_1H)

    all5_3h = pts_3h(
        ["ANCONA", "VENEZIA", "MENORCA", "CORSICA_W", "LIONE"],
        acfg.EXT_CROSS_FEATURES_ANCONA_3H + acfg.EXT_CROSS_FEATURES_VENEZIA_3H,
    )
    all5_1h = pts_1h(
        ["ANCONA", "VENEZIA", "MENORCA", "CORSICA_W", "LIONE"],
        acfg.EXT_CROSS_FEATURES_ANCONA_1H + acfg.EXT_CROSS_FEATURES_VENEZIA_1H,
    )

    return [
        {
            "id": "BASE_12PT",
            "group": "Baseline",
            "label": "T03 Baseline (12pt ICON-EU)",
            "extra_3h": [],
            "extra_1h": [],
        },
        {
            "id": "EXP_A_ANCONA_16PT",
            "group": "Exp A",
            "label": "Exp A1: +4pt ICON (ANCONA, MENORCA, CORSICA_W, LIONE)",
            "extra_3h": anc4_3h,
            "extra_1h": anc4_1h,
        },
        {
            "id": "EXP_A_VENEZIA_16PT",
            "group": "Exp A",
            "label": "Exp A2: +4pt ICON (VENEZIA, MENORCA, CORSICA_W, LIONE)",
            "extra_3h": ven4_3h,
            "extra_1h": ven4_1h,
        },
        {
            "id": "EXP_A_3PT_ANCONA",
            "group": "Exp A",
            "label": "Exp A3: +3pt ICON (ANCONA, MENORCA, CORSICA_W)",
            "extra_3h": pts_3h(["ANCONA", "MENORCA", "CORSICA_W"], ["dP_ancona_corsica_w"]),
            "extra_1h": pts_1h(["ANCONA", "MENORCA", "CORSICA_W"], ["dP_ancona_corsica_w"]),
        },
        {
            "id": "EXP_A_3PT_VENEZIA",
            "group": "Exp A",
            "label": "Exp A4: +3pt ICON (VENEZIA, MENORCA, CORSICA_W)",
            "extra_3h": pts_3h(["VENEZIA", "MENORCA", "CORSICA_W"], ["dP_venezia_corsica_w"]),
            "extra_1h": pts_1h(["VENEZIA", "MENORCA", "CORSICA_W"], ["dP_venezia_corsica_w"]),
        },
        {
            "id": "EXP_A_ALL5_17PT",
            "group": "Exp A",
            "label": "Exp A5: +5pt ICON (tutti i candidati)",
            "extra_3h": all5_3h,
            "extra_1h": all5_1h,
        },
        {
            "id": "EXP_B_ECMWF_FULL_12PT",
            "group": "Exp B",
            "label": "Exp B1: 12pt ICON + ECMWF IFS Full + Spread",
            "extra_3h": ec_full_3h,
            "extra_1h": ec_full_1h,
        },
        {
            "id": "EXP_B_ECMWF_COMPACT_12PT",
            "group": "Exp B",
            "label": "Exp B2: 12pt ICON + ECMWF IFS Compact + Spread",
            "extra_3h": ec_comp_3h,
            "extra_1h": ec_comp_1h,
        },
        {
            "id": "EXP_B_ECMWF_SPREAD_12PT",
            "group": "Exp B",
            "label": "Exp B3: 12pt ICON + Solo Spread & Consenso ECMWF",
            "extra_3h": ec_spr_3h,
            "extra_1h": ec_spr_1h,
        },
        {
            "id": "EXP_AB_ANCONA_EC_COMPACT",
            "group": "Exp A+B",
            "label": "Exp AB1: ANCONA 16pt + ECMWF Compact",
            "extra_3h": anc4_3h + ec_comp_3h,
            "extra_1h": anc4_1h + ec_comp_1h,
        },
        {
            "id": "EXP_AB_VENEZIA_EC_COMPACT",
            "group": "Exp A+B",
            "label": "Exp AB2: VENEZIA 16pt + ECMWF Compact",
            "extra_3h": ven4_3h + ec_comp_3h,
            "extra_1h": ven4_1h + ec_comp_1h,
        },
        {
            "id": "EXP_AB_ANCONA_EC_FULL",
            "group": "Exp A+B",
            "label": "Exp AB3: ANCONA 16pt + ECMWF Full",
            "extra_3h": anc4_3h + ec_full_3h,
            "extra_1h": anc4_1h + ec_full_1h,
        },
    ]


# ---------------------------------------------------------------------------
# 4. Grafico Comparativo 4 Pannelli T03b
# ---------------------------------------------------------------------------
def plot_ablation_comparison(
    results: dict[str, Any],
    boot_t0830: dict[str, Any],
    boot_live1h: dict[str, Any],
    leave_one_in: dict[str, Any],
    out_png: str,
):
    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 10.0, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), dpi=140)

    key_exps = [
        ("BASE_12PT", "Baseline\n12pt ICON", "#4e79a7"),
        ("EXP_A_ANCONA_16PT", "Exp A1\n+4pt Ancona", "#59a14f"),
        ("EXP_A_VENEZIA_16PT", "Exp A2\n+4pt Venezia", "#8cd17d"),
        ("EXP_B_ECMWF_FULL_12PT", "Exp B1\n+ECMWF Full", "#f28e2b"),
        ("EXP_B_ECMWF_COMPACT_12PT", "Exp B2\n+ECMWF Comp", "#ffbe7d"),
        ("EXP_AB_ANCONA_EC_COMPACT", "Exp AB1\nAnc+EC Comp", "#e15759"),
    ]
    key_exps = [x for x in key_exps if x[0] in results]

    # Panel A: Accuracy & Macro-F1 across T_2200, T_0830, LIVE_1H
    ax = axes[0, 0]
    x = np.arange(len(key_exps))
    w = 0.24
    for j, (cp, lbl, col) in enumerate([
        ("T_2200", "T_2200 Acc", "#4e79a7"),
        ("T_0830", "T_0830 Acc", "#f28e2b"),
        ("LIVE_1H", "LIVE_1H Acc", "#2ca02c"),
    ]):
        vals = [results[eid]["blind_2026"]["classification_metrics"][cp]["accuracy"] * 100.0 for eid, _, _ in key_exps]
        bars = ax.bar(x + (j - 1) * w, vals, width=w, label=lbl, color=col, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in key_exps], fontsize=7.8)
    ax.set_ylim(68, 82)
    ax.set_ylabel("Accuracy Blind 2026 (%)")
    ax.set_title("A. Accuracy Blind 2026 per Configurazione (T_2200 / T_0830 / LIVE_1H)")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Focus OvR ROC-AUC su R3, R4, R5 (T_0830 Blind 2026)
    ax = axes[0, 1]
    regimes_focus = ["R3", "R4", "R5", "R1", "R2", "R6"]
    xr = np.arange(len(regimes_focus))
    wb = 0.13
    for j, (eid, lbl, col) in enumerate(key_exps):
        aucs = results[eid]["blind_2026"]["classification_metrics"]["T_0830"]["ovr_roc_auc"]
        vals = [aucs[r] for r in regimes_focus]
        ax.bar(xr + (j - (len(key_exps) - 1) / 2) * wb, vals, width=wb, label=lbl.replace("\n", " "), color=col, alpha=0.92)
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes_focus)
    ax.set_ylim(0.86, 1.00)
    ax.set_ylabel("OvR ROC-AUC (T_0830 Blind 2026)")
    ax.set_title("B. OvR ROC-AUC per Regime — Focus R3 (Libeccio), R4 (Scirocco), R5 (Grecale)")
    ax.legend(loc="lower right", fontsize=7.0, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Paired Day-Block Bootstrap 95% CI vs Baseline (T_0830)
    ax = axes[1, 0]
    cand_ids = [eid for eid, _, _ in key_exps if eid != "BASE_12PT"]
    metrics_boot = [("accuracy", "Acc"), ("macro_f1", "Macro-F1"), ("R3_auc", "R3 AUC"), ("R4_auc", "R4 AUC"), ("R5_auc", "R5 AUC")]
    y_pos = np.arange(len(cand_ids))
    offsets = np.linspace(-0.26, 0.26, len(metrics_boot))
    m_cols = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#d62728"]
    for (mk, mlbl), off, col in zip(metrics_boot, offsets, m_cols):
        means = [boot_t0830[eid][mk]["delta_mean"] * 100.0 for eid in cand_ids]
        lo = [(boot_t0830[eid][mk]["delta_mean"] - boot_t0830[eid][mk]["ci95_lo"]) * 100.0 for eid in cand_ids]
        hi = [(boot_t0830[eid][mk]["ci95_hi"] - boot_t0830[eid][mk]["delta_mean"]) * 100.0 for eid in cand_ids]
        ax.errorbar(means, y_pos + off, xerr=[lo, hi], fmt="o", ms=4.5, lw=1.4, color=col, capsize=2.5, label=mlbl)
    ax.axvline(0.0, color="k", ls="--", lw=1.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([dict((e, l.replace("\n", " ")) for e, l, _ in key_exps)[eid] for eid in cand_ids], fontsize=7.8)
    ax.set_xlabel("Delta vs Baseline (punti percentuali / x100 AUC, CI 95% block-bootstrap)")
    ax.set_title("C. Significativita Statistica (Bootstrap Giornaliero B=2000, T_0830 Blind 2026)")
    ax.legend(loc="lower right", fontsize=7.5, ncol=2)
    ax.grid(axis="x", alpha=0.25)

    # Panel D: Leave-One-In Marginal Contribution of Each External Point (T_0830 Blind 2026)
    ax = axes[1, 1]
    pts = list(leave_one_in.keys())
    xp = np.arange(len(pts))
    w_p = 0.22
    base_m = results["BASE_12PT"]["blind_2026"]["classification_metrics"]["T_0830"]
    for j, (mk, mlbl, col) in enumerate([
        ("acc", "dAcc (%)", "#1f77b4"),
        ("r3", "dR3 AUC (x100)", "#ff7f0e"),
        ("r4", "dR4 AUC (x100)", "#9467bd"),
        ("r5", "dR5 AUC (x100)", "#2ca02c"),
    ]):
        dvals = []
        for p in pts:
            cm = leave_one_in[p]["T_0830"]
            if mk == "acc":
                dvals.append((cm["accuracy"] - base_m["accuracy"]) * 100.0)
            elif mk == "r3":
                dvals.append((cm["ovr_roc_auc"]["R3"] - base_m["ovr_roc_auc"]["R3"]) * 100.0)
            elif mk == "r4":
                dvals.append((cm["ovr_roc_auc"]["R4"] - base_m["ovr_roc_auc"]["R4"]) * 100.0)
            else:
                dvals.append((cm["ovr_roc_auc"]["R5"] - base_m["ovr_roc_auc"]["R5"]) * 100.0)
        ax.bar(xp + (j - 1.5) * w_p, dvals, width=w_p, label=mlbl, color=col, alpha=0.9)
    ax.axhline(0.0, color="k", ls="--", lw=1.0)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"+{p}" for p in pts], fontsize=8.2)
    ax.set_ylabel("Delta vs Baseline 12pt (x100)")
    ax.set_title("D. Contributo Marginale Singolo Punto Esterno (Leave-One-In, T_0830 Blind 2026)")
    ax.legend(loc="best", fontsize=7.6, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "T03b — Ablazione Layer 0: Punti Esterni (+3/4) + 2o Modello ECMWF IFS (Train 2025 -> Blind 2026)",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main Execution
# ---------------------------------------------------------------------------
def main():
    os.makedirs(acfg.OUT_DIR, exist_ok=True)
    cache_dir = os.path.join(acfg.DATA_LAKE_DIR, "ablation_cache")
    os.makedirs(cache_dir, exist_ok=True)
    t_start = time.time()

    only_ids = None
    for i, a in enumerate(sys.argv[1:]):
        if a == "--only" and i + 2 <= len(sys.argv) - 1:
            only_ids = set(x.strip() for x in sys.argv[i + 2].split(",") if x.strip())
    loi_only = "--loi-only" in sys.argv
    finalize_only = "--finalize" in sys.argv
    force = "--force" in sys.argv

    print("[1/5] Loading frozen T02/T03 panels + building ablation feature tables...", flush=True)
    master_h, master_w, catalog = afeat.build_master_ablation_panels()
    win3h_ctx = cbr.enrich_windows_3h_context(master_w)
    hourly_ctx = cbr.enrich_hourly_context(master_h, win3h_ctx)

    sent_30m = sload.build_causal_sentinels_15m_and_hourly(force=False)
    obs_15m = far.load_vada_obs_15m()
    v61_obs_by_date = val26.build_v61_observed_ground_truth(obs_15m)

    # Prepare frozen Blind 2026 evaluation panels & Observational Safety Override
    w26_all = win3h_ctx[win3h_ctx["year"] == 2026].copy().reset_index(drop=True)
    w26_val = w26_all[w26_all["obs_complete"] & w26_all["regime"].isin(cbr.CLASSES)].copy().reset_index(drop=True)
    w26_day = w26_val[w26_val["is_daytime"]].copy().reset_index(drop=True)
    h26_all = hourly_ctx[hourly_ctx["year"] == 2026].copy().reset_index(drop=True)
    h26_day = h26_all[(h26_all["hour"].between(6, 20)) & (h26_all["obs_n15"] >= 3) & h26_all["regime_1h_smooth"].isin(cbr.CLASSES)].copy().reset_index(drop=True)

    s26_hr = sent_30m[(sent_30m["dt"].dt.year == 2026) & (sent_30m["dt"].dt.minute == 0) & (sent_30m["dt"].dt.hour.between(6, 20))].copy()
    so_hr_df = so_mod.evaluate_safety_override_series(s26_hr, thr=rcfg.SAFETY_OVERRIDE_THRESHOLDS)
    so_hr_df["block_id"] = pd.to_datetime(so_hr_df["dt"]).dt.hour // 3
    so_by_db: dict[tuple[str, int], dict[str, Any]] = {}
    for (d, b), g in so_hr_df.groupby(["date", "block_id"]):
        act = g[g["override_active"]]
        if len(act):
            sev = "HARD" if (act["override_severity"] == "HARD").any() else "SOFT"
            trigs = sorted(set(t for s in act["override_triggers"] for t in s.split("+") if t))
            so_by_db[(d, int(b))] = {"active": True, "severity": sev, "triggers": trigs}
        else:
            so_by_db[(d, int(b))] = {"active": False, "severity": "NONE", "triggers": []}
    ov_flags_w26 = np.array([so_by_db.get((r["date"], int(r["block_id"])), {}).get("active", False) for _, r in w26_day.iterrows()], dtype=bool)

    print(f"  ECMWF 3h features available: {len(catalog['ecmwf_meta']['ecmwf_3h_features_available'])} "
          f"(dropped low-cov: {catalog['ecmwf_meta']['ecmwf_3h_features_dropped_low_cov']})", flush=True)

    experiments = build_experiment_matrix(catalog)
    results: dict[str, Any] = {}
    probs_all: dict[str, dict[str, np.ndarray]] = {}

    # 2. Run / Load Main Ablation Matrix (with per-experiment disk cache)
    if not loi_only:
        target_exps = [e for e in experiments if (only_ids is None or e["id"] in only_ids)]
        print(f"\n[2/5] Processing {len(target_exps)} ablation experiments (strict Train 2025 -> Blind 2026)...", flush=True)
        for exp in target_exps:
            eid = exp["id"]
            cpath = os.path.join(cache_dir, f"{eid}.joblib")
            if os.path.exists(cpath) and not force:
                cached = joblib.load(cpath)
                results[eid] = cached["result"]
                probs_all[eid] = cached["probs"]
                m08 = results[eid]["blind_2026"]["classification_metrics"]["T_0830"]
                m1h = results[eid]["blind_2026"]["classification_metrics"]["LIVE_1H"]
                print(f"  [CACHE] {eid:26s} | T0830 Acc={m08['accuracy']:.4f} R3={m08['ovr_roc_auc']['R3']:.4f} | LIVE1H Acc={m1h['accuracy']:.4f}", flush=True)
                continue
            if finalize_only:
                raise RuntimeError(f"Missing cached experiment {eid} during --finalize!")

            t_e = time.time()
            art, oof = train_router_variant_2025(
                win3h_ctx, hourly_ctx, sent_30m, v61_obs_by_date,
                extra_3h_feats=exp["extra_3h"], extra_1h_feats=exp["extra_1h"], variant_name=eid, train_1h=True,
            )
            b26, p_store = evaluate_variant_blind_2026(
                art, w26_all, w26_day, h26_all, h26_day, sent_30m, v61_obs_by_date, so_by_db, ov_flags_w26,
                profile_resources=True,
            )
            res_entry = {
                "meta": {k: exp[k] for k in ("id", "group", "label")},
                "n_extra_3h": len(exp["extra_3h"]),
                "n_extra_1h": len(exp["extra_1h"]),
                "train_2025_oof": oof,
                "blind_2026": b26,
                "elapsed_s": round(time.time() - t_e, 1),
            }
            p_keep = {k: p_store[k].astype("float32") for k in ("T_2200", "T_0830", "LIVE_1H") if k in p_store}
            joblib.dump({"result": res_entry, "probs": p_keep}, cpath, compress=3)
            results[eid] = res_entry
            probs_all[eid] = p_keep

            m08 = b26["classification_metrics"]["T_0830"]
            m1h = b26["classification_metrics"]["LIVE_1H"]
            ft = b26["front_trigger"]["T_0830"]["with_safety_override"]["window_all"]
            v6 = b26["v61_routing_coverage"]["T_0830"]
            print(
                f"  {eid:26s} (+{len(exp['extra_3h']):2d}f) | "
                f"T0830 Acc={m08['accuracy']:.4f} F1={m08['macro_f1']:.4f} ECE={m08['ece_top1']:.4f} "
                f"R3={m08['ovr_roc_auc']['R3']:.4f} R4={m08['ovr_roc_auc']['R4']:.4f} R5={m08['ovr_roc_auc']['R5']:.4f} | "
                f"LIVE1H Acc={m1h['accuracy']:.4f} R3={m1h['ovr_roc_auc']['R3']:.4f} | "
                f"FT_F1={ft['f1']:.4f} v61={v6['maestrale_3cls_cov_pct']:.1f}% ({time.time()-t_e:.1f}s)",
                flush=True,
            )

        if only_ids is not None:
            print(f"\n[DONE SUBSET] Completed & cached {len(target_exps)} experiments in {time.time()-t_start:.1f}s.", flush=True)
            return

    # 3. Single-Point Leave-One-In Marginal Diagnostics (External Points, fast 3h mode)
    print("\n[3/5] Running/loading single-point Leave-One-In marginal diagnostics (3h T_2200 & T_0830)...", flush=True)
    leave_one_in = {}
    for pt in ["ANCONA", "VENEZIA", "MENORCA", "CORSICA_W", "LIONE"]:
        lpath = os.path.join(cache_dir, f"LOI_{pt}.joblib")
        if os.path.exists(lpath) and not force:
            leave_one_in[pt] = joblib.load(lpath)
            print(f"  [CACHE] +{pt:10s} | T0830 Acc={leave_one_in[pt]['T_0830']['accuracy']:.4f} R3={leave_one_in[pt]['T_0830']['ovr_roc_auc']['R3']:.4f}", flush=True)
            continue
        e3 = [c for c in acfg.EXT_POINT_FEATURES_3H[pt] if c in catalog["available_3h_cols"]]
        e1 = [c for c in acfg.EXT_POINT_FEATURES_1H[pt] if c in catalog["available_1h_cols"]]
        art, oof = train_router_variant_2025(
            win3h_ctx, hourly_ctx, sent_30m, v61_obs_by_date,
            extra_3h_feats=e3, extra_1h_feats=e1, variant_name=f"LOI_{pt}", train_1h=False,
        )
        b26, _ = evaluate_variant_blind_2026(
            art, w26_all, w26_day, h26_all, h26_day, sent_30m, v61_obs_by_date, so_by_db, ov_flags_w26,
            profile_resources=False,
        )
        leave_one_in[pt] = {
            "n_extra_3h": len(e3),
            "oof_T0830": oof["causal_3h_2025_oof_T0830"],
            "T_2200": b26["classification_metrics"]["T_2200"],
            "T_0830": b26["classification_metrics"]["T_0830"],
        }
        joblib.dump(leave_one_in[pt], lpath, compress=3)
        m08 = b26["classification_metrics"]["T_0830"]
        print(
            f"  +{pt:10s} | T0830 Acc={m08['accuracy']:.4f} "
            f"R3={m08['ovr_roc_auc']['R3']:.4f} R4={m08['ovr_roc_auc']['R4']:.4f} R5={m08['ovr_roc_auc']['R5']:.4f}",
            flush=True,
        )

    if loi_only:
        print(f"\n[DONE LOI] Cached 5 leave-one-in diagnostics in {time.time()-t_start:.1f}s.", flush=True)
        return

    # Verify exact T03 baseline parity!
    with open(rcfg.SUMMARY_JSON_PATH, "r", encoding="utf-8") as f:
        t03_ref = json.load(f)
    b_m08 = results["BASE_12PT"]["blind_2026"]["classification_metrics"]["T_0830"]
    ref_m08 = t03_ref["blind_2026_classification_metrics"]["T_0830"]
    b_m1h = results["BASE_12PT"]["blind_2026"]["classification_metrics"]["LIVE_1H"]
    ref_m1h = t03_ref["blind_2026_classification_metrics"]["LIVE_1H"]
    parity = {
        "T_0830_acc_diff": round(b_m08["accuracy"] - ref_m08["accuracy"], 4),
        "LIVE_1H_acc_diff": round(b_m1h["accuracy"] - ref_m1h["accuracy"], 4),
        "T_0830_R3_auc_diff": round(b_m08["ovr_roc_auc"]["R3"] - ref_m08["ovr_roc_auc"]["R3"], 4),
        "LIVE_1H_R3_auc_diff": round(b_m1h["ovr_roc_auc"]["R3"] - ref_m1h["ovr_roc_auc"]["R3"], 4),
    }
    print(f"\n[BASELINE PARITY CHECK vs T03] {parity}", flush=True)

    # 4. Day-Level Block-Paired Bootstrap vs Baseline (B=2000)
    print("\n[4/5] Computing day-level block-paired bootstrap 95% CIs vs BASE_12PT (B=2000)...", flush=True)
    y26_day = w26_day["regime"].map(cbr.CLASS_TO_IDX).values
    y26_1h = h26_day["regime_1h_smooth"].map(cbr.CLASS_TO_IDX).values
    d26_day = w26_day["date"].values
    d26_1h = h26_day["date"].values

    boot_t2200, boot_t0830, boot_live1h = {}, {}, {}
    for exp in experiments:
        eid = exp["id"]
        if eid == "BASE_12PT":
            continue
        boot_t2200[eid] = block_paired_bootstrap_deltas(d26_day, y26_day, probs_all["BASE_12PT"]["T_2200"], probs_all[eid]["T_2200"])
        boot_t0830[eid] = block_paired_bootstrap_deltas(d26_day, y26_day, probs_all["BASE_12PT"]["T_0830"], probs_all[eid]["T_0830"])
        boot_live1h[eid] = block_paired_bootstrap_deltas(d26_1h, y26_1h, probs_all["BASE_12PT"]["LIVE_1H"], probs_all[eid]["LIVE_1H"])
        b8 = boot_t0830[eid]
        bl = boot_live1h[eid]
        print(
            f"  {eid:26s} | T0830 dAcc={b8['accuracy']['delta_mean']:+.4f} [{b8['accuracy']['ci95_lo']:+.4f},{b8['accuracy']['ci95_hi']:+.4f}] ({b8['accuracy']['stat_sig']}) "
            f"dR3={b8['R3_auc']['delta_mean']:+.4f}({b8['R3_auc']['stat_sig']}) dR4={b8['R4_auc']['delta_mean']:+.4f}({b8['R4_auc']['stat_sig']}) dR5={b8['R5_auc']['delta_mean']:+.4f}({b8['R5_auc']['stat_sig']}) | "
            f"LIVE1H dAcc={bl['accuracy']['delta_mean']:+.4f} ({bl['accuracy']['stat_sig']})",
            flush=True,
        )

    # 5. Load Open-Meteo Audit, Plot & Save JSON
    print("\n[5/5] Saving T03b summary JSON & 4-panel comparison chart...", flush=True)
    om_audit = {}
    if os.path.exists(acfg.PROBE_AUDIT_JSON):
        with open(acfg.PROBE_AUDIT_JSON, "r", encoding="utf-8") as f:
            om_audit = json.load(f)

    plot_ablation_comparison(results, boot_t0830, boot_live1h, leave_one_in, acfg.ABLATION_PLOT_PNG)
    print(f"  [SAVED PNG] {acfg.ABLATION_PLOT_PNG}", flush=True)

    summary = {
        "task": "T03b Layer 0 Ablation (External Points + ECMWF IFS 0.25)",
        "timezone": "Etc/GMT-1",
        "split": "Train 2025 (6-fold chronological OOF CV) -> Test Blind 2026",
        "baseline_parity_vs_t03": parity,
        "feature_catalog_meta": {
            "external_icon_meta": catalog["external_icon_meta"],
            "ecmwf_meta": catalog["ecmwf_meta"],
        },
        "openmeteo_audit": om_audit,
        "experiments": results,
        "leave_one_in_external_points": leave_one_in,
        "bootstrap_vs_baseline": {
            "T_2200": boot_t2200,
            "T_0830": boot_t0830,
            "LIVE_1H": boot_live1h,
        },
        "total_runtime_seconds": round(time.time() - t_start, 1),
    }
    with open(acfg.ABLATION_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  [SAVED JSON] {acfg.ABLATION_SUMMARY_JSON} (total runtime {summary['total_runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

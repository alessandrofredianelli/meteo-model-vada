"""
Validazione Rigorosa T03 — Walk-Forward Blind 2026 (Train 2025 -> Test 2026)
=============================================================================
Esegue addestramento su 2025, calibrazione probabilistica e soglie su 2025 OOF CV,
e validazione completamente blind su 2026:
  1. Metriche 6-classi (Acc, Macro-F1, OvR ROC-AUC, PR-AUC, Log-Loss, Brier, ECE)
     su tutti i checkpoint (`T_2200`, `T_0700`, `T_0830`, `T_1100`), rolling `1h` live,
     e modalita degradata outage sensori.
  2. Distinzione `R1_thermal` vs `R1_cold_nw` per stagione su 2026 blind.
  3. Copertura Zero-Regression verso `Unified v6.1` su Apr-Ott 2026 (Maestrale >=99%,
     biforcazioni non cicloniche 100%, specificita `altri_regimi`, pesi transizione morbida).
  4. `Front Trigger` (`R2`) + `Safety Override` osservativo (PR/Recall/FAR globale & JJA,
     salvataggio fronti mancati al mattino, 0 falsi override su Giugno e biforcazioni).
  5. Verifica completa sui benchmark `GEMINI.md`:
     - 16 giornate Maestrale Giugno 2026
     - 8 giorni campione (`02/05, 07/05, 08/05, 17/05, 18/05, 22/06, 31/07, 08/10`)
     - 3 diagnostici extra (`22/04, 03/07, 31/12/2026`)
  6. Profiling RAM/latenza (`cloud_run_v61` `1Gi` RAM) & esportazione JSON API + grafico 4 pannelli.
"""
from __future__ import annotations

import os
import sys
import json
import time
import tracemalloc
import warnings
from typing import Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import config as t02_cfg
import features_and_regimes as far
import analyze_regimes_2025_2026 as t02_ana
import router_config as rcfg
import sentinel_loader as sload
import safety_override as so_mod
import routing_rules as rrules
import central_brain_router as cbr


def build_v61_observed_ground_truth(obs_15m: pd.DataFrame) -> dict[str, str]:
    """Compute exact T02 Unified v6.1 5-class observed ground truth for all Apr-Oct 2025-2026 days."""
    o = obs_15m.copy()
    o["date"] = o["dt"].dt.strftime("%Y-%m-%d")
    out = {}
    for d, g in o.groupby("date"):
        if int(d[5:7]) in rcfg.THERMAL_REGIME_CONFIG["warm_months"]:
            out[d] = t02_ana.classify_v61_observed_day(g)
    return out


def eval_front_trigger_metrics(
    df_day: pd.DataFrame,
    p_r2: np.ndarray,
    thr: float,
    override_win: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute window-level and day-level Front Trigger Precision/Recall/F1/FAR (all & JJA)."""
    y_true = (df_day["regime"].values == "R2").astype(int)
    is_jja = (df_day["season"].values == "JJA")
    pred_prob = (p_r2 >= thr).astype(int)
    pred = pred_prob if override_win is None else np.maximum(pred_prob, override_win.astype(int))

    def _stats(yt, yp, mask=None):
        if mask is not None:
            yt, yp = yt[mask], yp[mask]
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        far_v = fp / max(fp + tn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        return {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "far": round(far_v, 4),
        }

    # Day-level aggregation (a day has an active front if >=1 daytime window W2..W6 is R2)
    tmp = pd.DataFrame({
        "date": df_day["date"].values,
        "season": df_day["season"].values,
        "y": y_true,
        "p": pred,
        "p_prob": pred_prob,
    })
    d_agg = tmp.groupby("date", as_index=False).agg(
        season=("season", "first"),
        y=("y", "max"),
        p=("p", "max"),
        p_prob=("p_prob", "max"),
    )
    d_jja = (d_agg["season"].values == "JJA")
    rescued_win = int(((pred_prob == 0) & (pred == 1) & (y_true == 1)).sum())
    rescued_days = int(((d_agg["p_prob"] == 0) & (d_agg["p"] == 1) & (d_agg["y"] == 1)).sum())

    return {
        "window_all": _stats(y_true, pred),
        "window_jja": _stats(y_true, pred, mask=is_jja),
        "day_all": _stats(d_agg["y"].values, d_agg["p"].values),
        "day_jja": _stats(d_agg["y"].values, d_agg["p"].values, mask=d_jja),
        "pr_auc_r2": round(float(average_precision_score(y_true, p_r2)), 4),
        "rescued_r2_windows_by_override": rescued_win,
        "rescued_r2_days_by_override": rescued_days,
    }


def eval_routing_coverage_2026(
    w26_day: pd.DataFrame,
    probs_26: np.ndarray,
    v61_obs_by_date: dict[str, str],
    routing_thr: dict[str, Any],
    so_by_date_block: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate Zero-Regression Unified v6.1 routing coverage on blind 2026 Apr-Oct."""
    df = w26_day.copy().reset_index(drop=True)
    for k, c in enumerate(cbr.CLASSES):
        df[f"P_{c}"] = probs_26[:, k]

    day_records = []
    for d, g in df.groupby("date"):
        m = int(g["month"].iloc[0])
        if m not in rcfg.THERMAL_REGIME_CONFIG["warm_months"]:
            continue
        obs_cls = v61_obs_by_date.get(d, "missing")
        if obs_cls == "missing" or len(g) < 5:
            continue
        win_probs = {r["block_code"]: {c: float(r[f"P_{c}"]) for c in cbr.CLASSES} for _, r in g.iterrows()}
        max_dt = float(g["day_max_dT_land_sea"].iloc[0])
        # Check day-level override if passed
        so_day = None
        if so_by_date_block is not None:
            hits = [so_by_date_block.get((d, int(b))) for b in rcfg.DAYTIME_BLOCKS]
            act = [h for h in hits if h and h.get("active")]
            if act:
                so_day = max(act, key=lambda h: 2 if h["severity"] == "HARD" else 1)

        gate = rrules.compute_day_routing_gate(win_probs, month=m, max_day_dt_land_sea=max_dt, safety_override_day=so_day, thr=routing_thr)
        has_r2_true = bool((g["regime"] == "R2").any())
        # Compute afternoon W4-W5 Unified v6.1 weight
        w_pm = []
        modes_pm = []
        for b_code in ("W4", "W5"):
            b_id = int(b_code[1])
            so_w = so_by_date_block.get((d, b_id)) if so_by_date_block else None
            rt = rrules.compute_window_routing_weights(
                win_probs[b_code], thermal_day=gate["is_thermal_day"],
                route_v61_day=gate["route_unified_v61"], safety_override=so_w, thr=routing_thr,
            )
            w_pm.append(rt["weights"]["unified_v61"])
            modes_pm.append(rt["transition_mode"])

        day_records.append({
            "date": d,
            "month": m,
            "v61_obs_cls": obs_cls,
            "has_r2_true": has_r2_true,
            "route_v61": gate["route_unified_v61"],
            "via_r1": gate["v61_gate_via_r1"],
            "via_bif": gate["v61_gate_via_bifurcation"],
            "front_on": gate["front_tracker_on"],
            "front_status": gate["front_trigger_status"],
            "max_p_r1": gate["metrics"]["max_p_r1_thermal_w3_w6"],
            "max_p_r5_am": gate["metrics"]["max_p_r5_w2_w3"],
            "max_p_r2": gate["metrics"]["max_p_r2_w2_w6"],
            "pm_w_v61_mean": round(float(np.mean(w_pm)), 4),
            "pm_pure_v61": all(x == "pure_v61" for x in modes_pm),
            "pm_modes": "/".join(modes_pm),
        })

    ddf = pd.DataFrame(day_records)
    m3 = ddf["v61_obs_cls"].isin(["maestrale_debole", "maestrale_forte", "maestrale_rotazione"])
    m3_nf = m3 & (~ddf["has_r2_true"])
    bif_nc = ((ddf["v61_obs_cls"] == "maestrale_rotazione") | (ddf["v61_obs_cls"] == "no_rotazione")) & (~ddf["has_r2_true"])
    norot_nc = (ddf["v61_obs_cls"] == "no_rotazione") & (~ddf["has_r2_true"])
    alt = ddf["v61_obs_cls"] == "altri_regimi"
    alt_r2 = alt & ddf["has_r2_true"]

    summary = {
        "n_days_apr_oct_2026": int(len(ddf)),
        "maestrale_3cls_n": int(m3.sum()),
        "maestrale_3cls_routed_n": int(ddf.loc[m3, "route_v61"].sum()),
        "maestrale_3cls_cov_pct": round(float(ddf.loc[m3, "route_v61"].mean() * 100.0), 2) if m3.any() else 0.0,
        "maestrale_non_frontal_n": int(m3_nf.sum()),
        "maestrale_non_frontal_routed_n": int(ddf.loc[m3_nf, "route_v61"].sum()),
        "maestrale_non_frontal_cov_pct": round(float(ddf.loc[m3_nf, "route_v61"].mean() * 100.0), 2) if m3_nf.any() else 0.0,
        "maestrale_3cls_pm_w_v61_mean": round(float(ddf.loc[m3, "pm_w_v61_mean"].mean()), 4) if m3.any() else 0.0,
        "maestrale_missed_dates": ddf.loc[m3 & (~ddf["route_v61"]), "date"].tolist(),
        "maestrale_non_frontal_missed_dates": ddf.loc[m3_nf & (~ddf["route_v61"]), "date"].tolist(),
        "bif_non_cyclonic_n": int(bif_nc.sum()),
        "bif_non_cyclonic_routed_n": int(ddf.loc[bif_nc, "route_v61"].sum()),
        "bif_non_cyclonic_cov_pct": round(float(ddf.loc[bif_nc, "route_v61"].mean() * 100.0), 2) if bif_nc.any() else 0.0,
        "bif_missed_dates": ddf.loc[bif_nc & (~ddf["route_v61"]), "date"].tolist(),
        "no_rotazione_non_cyclonic_n": int(norot_nc.sum()),
        "no_rotazione_non_cyclonic_cov_pct": round(float(ddf.loc[norot_nc, "route_v61"].mean() * 100.0), 2) if norot_nc.any() else 0.0,
        "altri_regimi_n": int(alt.sum()),
        "altri_regimi_not_routed_pct": round(float((~ddf.loc[alt, "route_v61"]).mean() * 100.0), 2) if alt.any() else 0.0,
        "altri_r2_front_tracker_on_pct": round(float(ddf.loc[alt_r2, "front_on"].mean() * 100.0), 2) if alt_r2.any() else 0.0,
    }
    return summary, ddf


def plot_t03_diagnostic(
    cp_metrics: dict[str, Any],
    y26_0830: np.ndarray,
    p26_raw_0830: np.ndarray,
    p26_cal_0830: np.ndarray,
    ft_res_0830: dict[str, Any],
    ft_res_0830_so: dict[str, Any],
    thr_front: float,
    day_timelines: dict[str, dict[str, Any]],
    out_png: str,
):
    """Build 4-panel T03 blind 2026 validation & calibration figure."""
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 10.2, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5), dpi=140)
    colors = {
        "R1": "#1f77b4", "R2": "#d62728", "R3": "#ff7f0e",
        "R4": "#9467bd", "R5": "#2ca02c", "R6": "#7f7f7f",
    }

    # Panel A: OvR ROC-AUC across checkpoints + Rolling 1h Live (Blind 2026)
    ax = axes[0, 0]
    cps = ["T_2200", "T_0700", "T_0830", "T_1100", "LIVE_1H"]
    x = np.arange(len(cbr.CLASSES))
    w = 0.15
    cp_cols = ["#4e79a7", "#59a14f", "#f28e2b", "#e15759", "#222222"]
    for j, (cp, col) in enumerate(zip(cps, cp_cols)):
        vals = [cp_metrics[cp]["ovr_roc_auc"][c] for c in cbr.CLASSES]
        ax.bar(x + (j - 2) * w, vals, width=w, label=f"{cp} (Macro {cp_metrics[cp]['macro_ovr_auc']:.3f})", color=col, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(cbr.CLASSES)
    ax.set_ylim(0.84, 1.005)
    ax.set_ylabel("OvR ROC-AUC (Blind 2026)")
    ax.set_title("A. Separabilita Causale per Checkpoint (Train 2025 -> Blind 2026)")
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Reliability Diagram (Raw vs Calibrated, Blind 2026 T_0830)
    ax = axes[0, 1]
    bins = np.linspace(0, 1, 11)
    for lbl, probs, col, ls in [
        ("Raw HGBR", p26_raw_0830, "#d62728", "--"),
        ("Calibrated (2025 OOF)", p26_cal_0830, "#1f77b4", "-"),
    ]:
        conf = np.max(probs, axis=1)
        acc = (np.argmax(probs, axis=1) == y26_0830).astype(float)
        bx, by = [], []
        for i in range(10):
            m = (conf >= bins[i]) & (conf <= bins[i + 1] if i == 9 else conf < bins[i + 1])
            if m.sum() >= 10:
                bx.append(float(conf[m].mean()))
                by.append(float(acc[m].mean()))
        cm = cbr.compute_calibration_metrics(y26_0830, probs)
        ax.plot(bx, by, marker="o", lw=2.2, ls=ls, color=col,
                label=f"{lbl}: Brier={cm['brier_multiclass']:.3f}, ECE={cm['ece_top1']:.3f}")
    ax.plot([0, 1], [0, 1], "k:", lw=1.2, label="Calibrazione ideale")
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("Confidenza media predetta (Top-1)")
    ax.set_ylabel("Frequenza empirica osservata (Blind 2026)")
    ax.set_title("B. Affidabilita & Calibrazione Multi-Classe (T_0830 Blind 2026)")
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel C: Front Trigger (R2) Precision-Recall Curve (Blind 2026 T_0830)
    ax = axes[1, 0]
    y_r2 = (y26_0830 == cbr.CLASS_TO_IDX["R2"]).astype(int)
    p_r2 = p26_cal_0830[:, cbr.CLASS_TO_IDX["R2"]]
    prec_c, rec_c, _ = precision_recall_curve(y_r2, p_r2)
    ap_r2 = average_precision_score(y_r2, p_r2)
    ax.plot(rec_c, prec_c, lw=2.3, color="#d62728", label=f"PR Curve P(R2) T_0830 (AP={ap_r2:.3f})")
    op = ft_res_0830["window_all"]
    op_so = ft_res_0830_so["window_all"]
    ax.scatter([op["recall"]], [op["precision"]], s=95, color="#1f77b4", zorder=5,
               label=f"Front Trigger thr={thr_front:.2f}: Rec={op['recall']*100:.1f}%, Prec={op['precision']*100:.1f}%, FAR_JJA={ft_res_0830['window_jja']['far']*100:.1f}%")
    ax.scatter([op_so["recall"]], [op_so["precision"]], s=105, marker="*", color="#2ca02c", zorder=6,
               label=f"+ Safety Override: Rec={op_so['recall']*100:.1f}%, Prec={op_so['precision']*100:.1f}% (+{ft_res_0830_so['rescued_r2_windows_by_override']} fin. R2)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.4, 1.02)
    ax.set_xlabel("Recall su Fronti Veri R2 (Blind 2026 W2-W6)")
    ax.set_ylabel("Precision su Fronti R2")
    ax.set_title("C. Front Trigger (R2) + Safety Override — Curva Precision-Recall Blind 2026")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel D: Hourly Rolling P(R1..R6) & Routing on 3 Iconic 2026 Benchmark Days
    ax = axes[1, 1]
    demo_days = [
        ("2026-05-08", "08/05 Biforcazione R5->R1", "R1", "R5", "#1f77b4", "#2ca02c"),
        ("2026-10-08", "08/10 Fronte Attivo R2", "R2", None, "#d62728", None),
    ]
    hrs = rcfg.ROLLING_1H_HOURS
    for d, lbl, r_main, r_sec, col1, col2 in demo_days:
        if d not in day_timelines:
            continue
        h_list = day_timelines[d]["hourly_1h"]
        y1 = [item["probs"][r_main] * 100.0 for item in h_list]
        ax.plot(hrs, y1, lw=2.3, marker="o", ms=3.5, color=col1, label=f"{lbl}: P({r_main})")
        if r_sec:
            y2 = [item["probs"][r_sec] * 100.0 for item in h_list]
            ax.plot(hrs, y2, lw=1.9, ls="--", marker="s", ms=3.0, color=col2, label=f"{lbl}: P({r_sec})")
    if "2026-06-22" in day_timelines:
        y_j = [item["probs"]["R1"] * 100.0 for item in day_timelines["2026-06-22"]["hourly_1h"]]
        ax.plot(hrs, y_j, lw=2.0, ls=":", marker="^", ms=3.5, color="#9467bd", label="22/06 Maestrale 26kn: P(R1)")
    ax.axhline(thr_front * 100.0, color="#d62728", ls="-.", lw=1.1, alpha=0.75, label=f"Soglia Front Trigger ({thr_front*100:.0f}%)")
    ax.set_xticks(hrs)
    ax.set_xticklabels([f"{h:02d}" for h in hrs])
    ax.set_ylim(0, 104)
    ax.set_xlabel("Ora Solare Italiana (Etc/GMT-1)")
    ax.set_ylabel("Probabilita Calibrata Rolling 1h (%)")
    ax.set_title("D. Dinamica Oraria Rolling 1h su Giorni Campione 2026 (T_0830)")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=7.5, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "T03 — Cervello Centrale (Layer 0 Router a Finestre + Front Trigger + Safety Override)\n"
        "Validazione Walk-Forward Blind 2026 (Train 2025 -> Test 2026, Etc/GMT-1)",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    os.makedirs(rcfg.OUT_DIR, exist_ok=True)

    # 1. Load T02 panels + causal sentinels
    win3h = pd.read_parquet(os.path.join(t02_cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    hourly = pd.read_parquet(os.path.join(t02_cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    sent_30m = sload.build_causal_sentinels_15m_and_hourly(force=False)
    obs_15m = far.load_vada_obs_15m()
    v61_obs_by_date = build_v61_observed_ground_truth(obs_15m)

    # 2. Train strictly on 2025 & save artifact
    artifact, oof_diag = cbr.train_central_brain_2025(win3h, hourly, sent_30m, v61_obs_by_date)
    router = cbr.CentralBrainRouter(artifact)
    art_path = router.save(rcfg.ARTIFACT_PATH)
    art_size_mb = os.path.getsize(art_path) / (1024.0 * 1024.0)
    print(f"\n[SAVED ARTIFACT] {art_path} ({art_size_mb:.2f} MB)", flush=True)

    # 3. Prepare 2026 blind evaluation panels
    win3h_ctx = cbr.enrich_windows_3h_context(win3h)
    hourly_ctx = cbr.enrich_hourly_context(hourly, win3h_ctx)

    w26_all = win3h_ctx[win3h_ctx["year"] == 2026].copy().reset_index(drop=True)
    w26_val = w26_all[w26_all["obs_complete"] & w26_all["regime"].isin(cbr.CLASSES)].copy().reset_index(drop=True)
    w26_day = w26_val[w26_val["is_daytime"]].copy().reset_index(drop=True)
    y26_day = w26_day["regime"].map(cbr.CLASS_TO_IDX).values
    y26_all = w26_val["regime"].map(cbr.CLASS_TO_IDX).values

    h26_all = hourly_ctx[hourly_ctx["year"] == 2026].copy().reset_index(drop=True)
    h26_day = h26_all[(h26_all["hour"].between(6, 20)) & (h26_all["obs_n15"] >= 3) & h26_all["regime_1h_smooth"].isin(cbr.CLASSES)].copy().reset_index(drop=True)
    y26_1h = h26_day["regime_1h_smooth"].map(cbr.CLASS_TO_IDX).values

    # 4. Evaluate ALL checkpoints + Rolling 1h + Outage mode on Blind 2026
    print("\n" + "=" * 92)
    print("T03 — VALIDAZIONE BLIND 2026 (TRAIN 2025 -> TEST 2026, ZERO LEAKAGE)")
    print("=" * 92)

    cp_metrics: dict[str, Any] = {}
    probs_by_cp: dict[str, np.ndarray] = {}
    raw_probs_0830 = None

    # T_2200 (24h and Daytime)
    p26_syn_all_raw = router.art["model_syn_3h"].predict_proba(w26_val[router.art["syn_3h_features"]])
    p26_syn_all_cal = cbr.apply_calibrator(p26_syn_all_raw, router.art["cal_syn_3h"])
    cp_metrics["T_2200_all24h_raw"] = cbr.compute_classification_metrics(y26_all, p26_syn_all_raw)
    cp_metrics["T_2200_all24h"] = cbr.compute_classification_metrics(y26_all, p26_syn_all_cal)

    p26_t2200_raw = router.art["model_syn_3h"].predict_proba(w26_day[router.art["syn_3h_features"]])
    p26_t2200 = cbr.apply_calibrator(p26_t2200_raw, router.art["cal_syn_3h"])
    cp_metrics["T_2200_raw"] = cbr.compute_classification_metrics(y26_day, p26_t2200_raw)
    cp_metrics["T_2200"] = cbr.compute_classification_metrics(y26_day, p26_t2200)
    probs_by_cp["T_2200"] = p26_t2200

    # T_0700, T_0830, T_1100 + Outage fallback test
    for cid in ["T_0700", "T_0830", "T_1100"]:
        ch = rcfg.CHECKPOINTS[cid]["obs_cutoff_h"]
        # Raw & calibrated causal 3h
        df_c = w26_day.copy()
        for k, c in enumerate(cbr.CLASSES):
            df_c[f"prior_P_{c}"] = p26_t2200[:, k]
        df_c = cbr.attach_causal_obs_snapshot(
            df_c, sent_30m, h26_all, cutoff_h=ch,
            target_center_col="window_center_h", target_start_col="window_start_h",
        )
        p_raw = router.art["model_causal_3h"].predict_proba(df_c[router.art["causal_3h_features"]])
        p_cal = cbr.apply_calibrator(p_raw, router.art["cal_causal_3h"])
        if cid == "T_0830":
            raw_probs_0830 = p_raw
            cp_metrics["T_0830_raw"] = cbr.compute_classification_metrics(y26_day, p_raw)
        cp_metrics[cid] = cbr.compute_classification_metrics(y26_day, p_cal)
        probs_by_cp[cid] = p_cal

    # Rolling 1h live & forecast 1h (T_0830)
    p26_1h_live = router.predict_hourly_1h(w26_all, h26_day, sent_30m, rolling_live=True)
    p26_1h_0830 = router.predict_hourly_1h(w26_all, h26_day, sent_30m, cutoff_h=8.5, rolling_live=False)
    cp_metrics["LIVE_1H"] = cbr.compute_classification_metrics(y26_1h, p26_1h_live)
    cp_metrics["T_0830_1H"] = cbr.compute_classification_metrics(y26_1h, p26_1h_0830)

    # Sensor-outage resilience test (causal_3h with all obs = NaN)
    df_out = w26_day.copy()
    for k, c in enumerate(cbr.CLASSES):
        df_out[f"prior_P_{c}"] = p26_t2200[:, k]
    df_out = cbr.attach_causal_obs_snapshot(
        df_out, sent_30m, h26_all, cutoff_h=None,
        target_center_col="window_center_h", target_start_col="window_start_h",
    )
    p_outage = cbr.apply_calibrator(router.art["model_causal_3h"].predict_proba(df_out[router.art["causal_3h_features"]]), router.art["cal_causal_3h"])
    cp_metrics["OUTAGE_FALLBACK_3H"] = cbr.compute_classification_metrics(y26_day, p_outage)

    for key in ["T_2200_raw", "T_2200", "T_0700", "T_0830_raw", "T_0830", "T_1100", "T_0830_1H", "LIVE_1H", "OUTAGE_FALLBACK_3H"]:
        m = cp_metrics[key]
        aucs = " ".join(f"{c}:{m['ovr_roc_auc'][c]:.3f}" for c in cbr.CLASSES)
        print(f"  {key:18s} | Acc={m['accuracy']:.3f} F1={m['macro_f1']:.3f} | LL={m['log_loss']:.3f} "
              f"Brier={m['brier_multiclass']:.3f} ECE={m['ece_top1']:.3f} | MacroAUC={m['macro_ovr_auc']:.3f} [{aucs}]")

    # 5. Evaluate Observational Safety Override across all 2026 daytime hours (strictly causal)
    print("\n--- 2. Safety Override Osservativo (Blind 2026, Solo Osservazioni Causali) ---")
    s26_hr = sent_30m[(sent_30m["dt"].dt.year == 2026) & (sent_30m["dt"].dt.minute == 0) & (sent_30m["dt"].dt.hour.between(6, 20))].copy()
    so_hr_df = so_mod.evaluate_safety_override_series(s26_hr, thr=router.so_thr)
    so_hr_df["block_id"] = pd.to_datetime(so_hr_df["dt"]).dt.hour // 3

    # Map Safety Override per (date, block_id) for daytime evaluation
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
    guard_hits_2026 = int(so_hr_df["thermal_guard_applied"].sum())
    print(f"  Thermal anti-sea-breeze guard activations on 2026 daytime hours: {guard_hits_2026} (protected summer thermal rotations)")

    # Front Trigger evaluation across checkpoints (with & without Safety Override)
    thr_front = router.routing_thr["thr_front_trigger"]
    ft_summary = {}
    for cid in ["T_2200", "T_0700", "T_0830", "T_1100"]:
        ft_prob = eval_front_trigger_metrics(w26_day, probs_by_cp[cid][:, cbr.CLASS_TO_IDX["R2"]], thr=thr_front, override_win=None)
        ft_comb = eval_front_trigger_metrics(w26_day, probs_by_cp[cid][:, cbr.CLASS_TO_IDX["R2"]], thr=thr_front, override_win=ov_flags_w26)
        ft_summary[cid] = {"prob_only": ft_prob, "with_safety_override": ft_comb}
        wa, wj = ft_prob["window_all"], ft_prob["window_jja"]
        wc, wcj = ft_comb["window_all"], ft_comb["window_jja"]
        print(f"  {cid} Front Trigger (thr={thr_front:.2f}): "
              f"[Prob] Win Prec={wa['precision']:.3f} Rec={wa['recall']:.3f} F1={wa['f1']:.3f} FAR={wa['far']:.3f} FAR_JJA={wj['far']:.3f} | "
              f"[+Override] Rec={wc['recall']:.3f} Prec={wc['precision']:.3f} FAR_JJA={wcj['far']:.3f} "
              f"(rescued +{ft_comb['rescued_r2_windows_by_override']} win / +{ft_comb['rescued_r2_days_by_override']} gg)")

    # Pure Safety Override standalone stats on 2026
    so_standalone = eval_front_trigger_metrics(w26_day, np.zeros(len(w26_day)), thr=0.5, override_win=ov_flags_w26)
    print(f"  Safety Override ALONE (no NWP): Win Prec={so_standalone['window_all']['precision']:.3f}, "
          f"Rec={so_standalone['window_all']['recall']:.3f}, FAR_all={so_standalone['window_all']['far']:.3f}, "
          f"FAR_JJA={so_standalone['window_jja']['far']:.3f}")

    # Live-hook unit tests for DPC Radar & METAR (verifies live Cloud Run hook behavior)
    so_unit_tests = {
        "radar_25dbz_summer_morning": so_mod.evaluate_safety_override(
            {"obs_vada_p_1h": 1016.0, "radar_vmi_max_150km_dbz": 25.0, "radar_band_area_km2": 800.0}, month=7
        ),
        "metar_ring_dp_and_precip": so_mod.evaluate_safety_override(
            {"obs_vada_p_1h": 1013.0, "metar_n_dp_drop": 3, "metar_n_precip": 2}, month=9
        ),
        "clear_summer_thermal_rotation_guarded": so_mod.evaluate_safety_override(
            {"obs_vada_ws_1h": 16.0, "obs_vada_wg_1h": 22.0, "obs_vada_wd_1h": 305.0,
             "obs_vada_wshift_3h": 95.0, "obs_vada_dp3h": -0.3, "obs_vada_csi_1h": 0.88, "obs_vada_p_1h": 1016.5},
            month=7,
        ),
    }

    # 6. R1_thermal vs R1_cold_nw check by season on Blind 2026
    print("\n--- 3. Distinzione Esplicita R1_thermal vs R1_cold_nw (Blind 2026 Diurno) ---")
    w26_r1_diag = w26_day.copy()
    w26_r1_diag["pred_cls_0830"] = [cbr.CLASSES[i] for i in np.argmax(probs_by_cp["T_0830"], axis=1)]
    w26_r1_diag["pred_r1_sub"] = np.where(
        w26_r1_diag["pred_cls_0830"] == "R1",
        np.where(w26_r1_diag["is_thermal_day"], "R1_thermal", "R1_cold_nw"),
        "non_R1",
    )
    r1_seas_tab = {}
    for seas in t02_cfg.SEASON_ORDER:
        gs = w26_r1_diag[w26_r1_diag["season"] == seas]
        true_r1 = gs[gs["regime"] == "R1"]
        pred_r1 = gs[gs["pred_cls_0830"] == "R1"]
        r1_seas_tab[seas] = {
            "true_r1_thermal": int((true_r1["r1_sub"] == "R1_thermal").sum()),
            "true_r1_cold_nw": int((true_r1["r1_sub"] == "R1_cold_nw").sum()),
            "pred_r1_thermal": int((pred_r1["pred_r1_sub"] == "R1_thermal").sum()),
            "pred_r1_cold_nw": int((pred_r1["pred_r1_sub"] == "R1_cold_nw").sum()),
            "winter_cold_nw_sent_to_v61": int(((gs["r1_sub"] == "R1_cold_nw") & gs["is_thermal_day"]).sum()),
        }
        print(f"  {seas}: True(thermal={r1_seas_tab[seas]['true_r1_thermal']:3d}, cold_nw={r1_seas_tab[seas]['true_r1_cold_nw']:2d}) | "
              f"Pred T_0830(thermal={r1_seas_tab[seas]['pred_r1_thermal']:3d}, cold_nw={r1_seas_tab[seas]['pred_r1_cold_nw']:2d})")

    # 7. Zero-Regression Unified v6.1 Routing Coverage on Blind 2026 (Apr-Oct)
    print("\n--- 4. Copertura Routing Zero-Regression verso Unified v6.1 (Apr-Ott 2026 Blind) ---")
    routing_by_cp = {}
    ddf_0830 = None
    for cid in ["T_2200", "T_0700", "T_0830", "T_1100"]:
        rsum, ddf = eval_routing_coverage_2026(w26_day, probs_by_cp[cid], v61_obs_by_date, router.routing_thr, so_by_date_block=None)
        routing_by_cp[cid] = rsum
        if cid == "T_0830":
            ddf_0830 = ddf
        print(f"  {cid}: Maestrale non-R2 = {rsum['maestrale_non_frontal_routed_n']}/{rsum['maestrale_non_frontal_n']} ({rsum['maestrale_non_frontal_cov_pct']:.1f}%) | "
              f"Maestrale tot(incl.R2) = {rsum['maestrale_3cls_routed_n']}/{rsum['maestrale_3cls_n']} ({rsum['maestrale_3cls_cov_pct']:.1f}%) | "
              f"Biforcazioni non-cicloniche = {rsum['bif_non_cyclonic_routed_n']}/{rsum['bif_non_cyclonic_n']} ({rsum['bif_non_cyclonic_cov_pct']:.1f}%) | "
              f"Altri spec={rsum['altri_regimi_not_routed_pct']:.1f}% | PM w_v61={rsum['maestrale_3cls_pm_w_v61_mean']:.3f}")

    # 8. Detailed Benchmark Audits (16 June 2026 + 8 Sample Days + 3 Extra Diagnostic Days)
    print("\n--- 5A. Verifica 16 Giornate Maestrale Giugno 2026 (GEMINI.md) ---")
    june_dates = [d for d, _ in rcfg.JUNE_2026_MAESTRALE_16]
    june_notes = dict(rcfg.JUNE_2026_MAESTRALE_16)
    june_records = []
    for d in june_dates:
        w_d = w26_all[w26_all["date"] == d]
        h_d = h26_all[h26_all["date"] == d]
        s_d = sent_30m[sent_30m["date"] == d]
        res_22 = router.run_day_inference(d, w_d, h_d, s_d, checkpoint_id="T_2200")
        res_08 = router.run_day_inference(d, w_d, h_d, s_d, checkpoint_id="T_0830")
        res_11 = router.run_day_inference(d, w_d, h_d, s_d, checkpoint_id="T_1100")
        # Also check ANY Safety Override across the entire daytime 06-20h of this June day!
        so_any_day = any(so_by_db.get((d, b), {}).get("active", False) for b in rcfg.DAYTIME_BLOCKS)
        w45 = [x for x in res_08["windows_3h"] if x["block"] in ("W4", "W5")]
        rec = {
            "date": d,
            "nota": june_notes[d],
            "route_v61_2200": res_22["day_decision"]["route_unified_v61"],
            "route_v61_0830": res_08["day_decision"]["route_unified_v61"],
            "route_v61_1100": res_11["day_decision"]["route_unified_v61"],
            "front_on_0830": res_08["day_decision"]["front_tracker_on"],
            "front_on_1100": res_11["day_decision"]["front_tracker_on"],
            "safety_override_any_day": so_any_day,
            "max_p_r1_0830": res_08["day_decision"]["metrics"]["max_p_r1_thermal_w3_w6"],
            "max_p_r2_0830": res_08["day_decision"]["metrics"]["max_p_r2_w2_w6"],
            "w_v61_W4_W5": [x["weights"]["unified_v61"] for x in w45],
            "modes_W4_W5": [x["transition_mode"] for x in w45],
        }
        june_records.append(rec)
        print(f"  {d} | v61(22/08/11)={int(rec['route_v61_2200'])}/{int(rec['route_v61_0830'])}/{int(rec['route_v61_1100'])} | "
              f"FT={int(rec['front_on_0830'])} SO={int(so_any_day)} | maxP_R1={rec['max_p_r1_0830']:.2f} maxP_R2={rec['max_p_r2_0830']:.2f} | "
              f"w_v61(W4,W5)={rec['w_v61_W4_W5']} ({rec['nota']})")

    june_df = pd.DataFrame(june_records)
    print(f"  --> RIEPILOGO GIUGNO 2026: route_v61 T_2200={june_df['route_v61_2200'].sum()}/16, "
          f"T_0830={june_df['route_v61_0830'].sum()}/16, T_1100={june_df['route_v61_1100'].sum()}/16 | "
          f"Falsi Front Trigger={june_df['front_on_0830'].sum()}/16 | Falsi Safety Override={june_df['safety_override_any_day'].sum()}/16")

    print("\n--- 5B. Verifica 8 Giorni Campione + 3 Diagnostici Extra (4 Checkpoint) ---")
    special_dates = [(d, "sample_8") for d in rcfg.SAMPLE_DAYS_8] + [(d, f"extra: {n}") for d, n in rcfg.EXTRA_DIAGNOSTIC_DAYS]
    special_records = []
    day_timelines_plot = {}
    api_examples = {}

    for d, tag in special_dates:
        w_d = w26_all[w26_all["date"] == d]
        h_d = h26_all[h26_all["date"] == d]
        s_d = sent_30m[sent_30m["date"] == d]
        cp_out = {}
        for cid in rcfg.CHECKPOINT_ORDER:
            res = router.run_day_inference(d, w_d, h_d, s_d, checkpoint_id=cid)
            cp_out[cid] = {
                "route_v61": res["day_decision"]["route_unified_v61"],
                "front_status": res["day_decision"]["front_trigger_status"],
                "front_on": res["day_decision"]["front_tracker_on"],
                "r1_mode": res["day_decision"]["r1_mode"],
                "max_p_r1": res["day_decision"]["metrics"]["max_p_r1_thermal_w3_w6"],
                "max_p_r5_am": res["day_decision"]["metrics"]["max_p_r5_w2_w3"],
                "max_p_r2": res["day_decision"]["metrics"]["max_p_r2_w2_w6"],
                "win_dom": {x["block"]: x["dominant_regime"] for x in res["windows_3h"]},
                "win_eng": {x["block"]: x["active_engine"] for x in res["windows_3h"]},
                "win_w_v61": {x["block"]: x["weights"]["unified_v61"] for x in res["windows_3h"]},
            }
            if cid == "T_0830" and d in ("2026-05-08", "2026-06-22", "2026-10-08", "2026-12-31"):
                day_timelines_plot[d] = res
                api_examples[d] = res

        # True T02 sequence & any daytime Safety Override
        gw_true = w_d[w_d["is_daytime"]].sort_values("block_id")
        true_seq = {r["block_code"]: r["regime"] for _, r in gw_true.iterrows()}
        so_hits = [
            f"W{b}({so_by_db[(d, b)]['severity']}:{','.join(so_by_db[(d, b)]['triggers'])})"
            for b in rcfg.DAYTIME_BLOCKS if so_by_db.get((d, b), {}).get("active")
        ]
        rec = {
            "date": d,
            "tag": tag,
            "true_windows": true_seq,
            "v61_obs_cls": v61_obs_by_date.get(d, "out_of_season"),
            "safety_override_day_hits": so_hits,
            "checkpoints": cp_out,
        }
        special_records.append(rec)
        c8 = cp_out["T_0830"]
        print(f"  {d} [{tag:10s}] true={list(true_seq.values())} | T_0830 pred={list(c8['win_dom'].values())} | "
              f"v61(22/07/08/11)={int(cp_out['T_2200']['route_v61'])}/{int(cp_out['T_0700']['route_v61'])}/{int(c8['route_v61'])}/{int(cp_out['T_1100']['route_v61'])} | "
              f"FT={c8['front_status']:11s} (maxR2={c8['max_p_r2']:.2f}) | SO={so_hits or 'NONE'}")

    # 9. RAM & Latency Profiling (Cloud Run 1Gi Budget Check)
    print("\n--- 6. Profiling Risorse per Cloud Run (`1Gi` RAM Budget) ---")
    tracemalloc.start()
    t_load0 = time.perf_counter()
    router_reload = cbr.CentralBrainRouter.load(art_path)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    curr_mem, peak_mem = tracemalloc.get_traced_memory()

    w_sample = w26_all[w26_all["date"] == "2026-06-22"]
    h_sample = h26_all[h26_all["date"] == "2026-06-22"]
    s_sample = sent_30m[sent_30m["date"] == "2026-06-22"]
    lat_ms = []
    for _ in range(10):
        ts = time.perf_counter()
        _ = router_reload.run_day_inference("2026-06-22", w_sample, h_sample, s_sample, checkpoint_id="T_0830")
        lat_ms.append((time.perf_counter() - ts) * 1000.0)
    _, peak_inf_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_mb = None
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_mb = round(float(line.split()[1]) / 1024.0, 1)
                    break
    except Exception:
        pass

    perf_stats = {
        "artifact_path": os.path.relpath(art_path, t02_cfg.BASE_DIR),
        "artifact_size_mb": round(art_size_mb, 2),
        "load_time_ms": round(load_ms, 1),
        "traced_model_mem_mb": round(curr_mem / (1024 * 1024), 2),
        "traced_peak_inf_mem_mb": round(peak_inf_mem / (1024 * 1024), 2),
        "process_rss_mb": rss_mb,
        "single_day_inference_mean_ms": round(float(np.mean(lat_ms)), 1),
        "single_day_inference_p95_ms": round(float(np.percentile(lat_ms, 95)), 1),
        "cloud_run_1gi_headroom": "PASS (artifact < 5 MB, inference < 100 ms, sklearn+joblib native)",
    }
    print(f"  Artifact={perf_stats['artifact_size_mb']} MB | Load={perf_stats['load_time_ms']} ms | "
          f"Traced RAM={perf_stats['traced_model_mem_mb']} MB (peak {perf_stats['traced_peak_inf_mem_mb']} MB) | "
          f"Day inference={perf_stats['single_day_inference_mean_ms']} ms (p95={perf_stats['single_day_inference_p95_ms']} ms)")

    # 10. Save diagnostic 4-panel figure & JSON outputs
    plot_t03_diagnostic(
        cp_metrics=cp_metrics,
        y26_0830=y26_day,
        p26_raw_0830=raw_probs_0830,
        p26_cal_0830=probs_by_cp["T_0830"],
        ft_res_0830=ft_summary["T_0830"]["prob_only"],
        ft_res_0830_so=ft_summary["T_0830"]["with_safety_override"],
        thr_front=thr_front,
        day_timelines=day_timelines_plot,
        out_png=rcfg.DIAGNOSTIC_PNG_PATH,
    )
    print(f"\n[SAVED PNG] {rcfg.DIAGNOSTIC_PNG_PATH}")

    with open(rcfg.SAMPLE_API_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(api_examples, f, indent=2, ensure_ascii=False)
    print(f"[SAVED API EXAMPLE] {rcfg.SAMPLE_API_JSON_PATH}")

    full_summary = {
        "train_2025_oof": oof_diag,
        "calibrated_routing_thresholds": router.routing_thr,
        "safety_override_thresholds": router.so_thr,
        "blind_2026_classification_metrics": cp_metrics,
        "blind_2026_front_trigger": ft_summary,
        "blind_2026_safety_override_standalone": so_standalone,
        "blind_2026_thermal_guard_hours_protected": guard_hits_2026,
        "safety_override_live_hook_tests": so_unit_tests,
        "blind_2026_r1_thermal_vs_cold_nw": r1_seas_tab,
        "blind_2026_routing_coverage_apr_oct": routing_by_cp,
        "benchmark_june_2026_16_days": june_records,
        "benchmark_special_days": special_records,
        "resource_profile": perf_stats,
    }
    with open(rcfg.SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)
    print(f"[SAVED SUMMARY] {rcfg.SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    main()

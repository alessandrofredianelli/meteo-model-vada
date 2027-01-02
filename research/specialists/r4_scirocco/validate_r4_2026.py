"""
Validazione Rigorosa Blind 2026 — Specialista R4 (Scirocco / Ostro, Task T06)
=============================================================================
Esegue il Gate `Benchmark Unico 4-Stagioni` (`docs/TASKS.md`) strettamente sul 2026 blind
(dopo addestramento e calibrazione 100% sul 2025):
  1. Confronto diretto su finestre/ore `R4` (06-20h, 08-20h allineate a v6.1, blocchi 3h W2-W6)
     e transizioni `R5 -> R4`, `R4 -> R2`, sub-regimi `R4_dry_steady` vs `R4_prefrontal`:
       - NWP grezzi: `ICON-EU 7km`, `ICON-2I 2.2km`, `AROME 2.5km`, `NWP Multi-Model Mean`
       - `Unified v6.1` standalone (`cloud_run_v61/inference_v61.py`, sola lettura)
       - Specialista R4 (`T_2200`, `T_0700`, `T_0830`, `T_1100`, rolling `+1h/+2h/+3h`, `OUTAGE`, `ICON-EU only`)
       - Blend morbido Layer 0 `T03` (`routing_rules.py`, peso `specialist_R4`)
  2. Metriche obbligatorie: `MAE vento (kn)`, `RMSE (kn)`, `Bias (kn)`, `MAE direzione (deg)`,
     `MAE raffiche (kn)`, copertura bande conformal `50% / 80%`, `timing onset R5->R4 (min)`,
     `ROC-AUC / PR-AUC` prefrontale `R4 -> R2`.
  3. Verifica ZERO REGRESSIONE su `R1` (`GEMINI.md`):
       - 16 giornate di Maestrale di Giugno 2026
       - 8 giorni campione (`02/05, 07/05, 08/05, 17/05, 18/05, 22/06, 31/07, 08/10`)
       - Tutte le ore `R1` del 2026 blind.
  4. Profiling RAM / latenza (budget Cloud Run `1Gi`) + export schema JSON T03 + cruscotto 4 pannelli.
"""
from __future__ import annotations

import json
import os
import sys
import time
import tracemalloc
import warnings
from typing import Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

import r4_config as cfg
import r4_features as r4f
import r4_specialist as r4s

if cfg.SYNOPTIC_BRAIN_DIR not in sys.path:
    sys.path.insert(0, cfg.SYNOPTIC_BRAIN_DIR)
CLOUD_RUN_DIR = os.path.join(cfg.BASE_DIR, "cloud_run_v61")
if CLOUD_RUN_DIR not in sys.path:
    sys.path.insert(0, CLOUD_RUN_DIR)

import router_config as t03_cfg
import routing_rules as rrules
import central_brain_router as cbr
import features_and_regimes as far
import inference_v61 as v61


# ---------------------------------------------------------------------------
# 1. Metriche Uniformi (Vento, Direzione, Raffiche, Bande Conformal)
# ---------------------------------------------------------------------------
def compute_wind_metrics(
    ws_obs: np.ndarray,
    ws_pred: np.ndarray,
    wd_obs: np.ndarray | None = None,
    wd_pred: np.ndarray | None = None,
    wg_obs: np.ndarray | None = None,
    wg_pred: np.ndarray | None = None,
    lo50: np.ndarray | None = None,
    hi50: np.ndarray | None = None,
    lo80: np.ndarray | None = None,
    hi80: np.ndarray | None = None,
) -> dict[str, Any]:
    yt = np.asarray(ws_obs, dtype=float)
    yp = np.asarray(ws_pred, dtype=float)
    ok = np.isfinite(yt) & np.isfinite(yp)
    if not ok.any():
        return {"n": 0}
    err = yp[ok] - yt[ok]
    res: dict[str, Any] = {
        "n": int(ok.sum()),
        "ws_mae_kn": round(float(np.mean(np.abs(err))), 3),
        "ws_rmse_kn": round(float(np.sqrt(np.mean(err ** 2))), 3),
        "ws_bias_kn": round(float(np.mean(err)), 3),
    }
    if wd_obs is not None and wd_pred is not None:
        wdo = np.asarray(wd_obs, dtype=float)
        wdp = np.asarray(wd_pred, dtype=float)
        okd = ok & np.isfinite(wdo) & np.isfinite(wdp)
        if okd.any():
            ad = r4f.angular_diff_deg(wdp[okd], wdo[okd])
            sd = r4f.signed_angle_diff_deg(wdp[okd], wdo[okd])
            res["wd_mae_deg"] = round(float(np.mean(ad)), 2)
            res["wd_med_bias_deg"] = round(float(np.median(sd)), 2)
    if wg_obs is not None and wg_pred is not None:
        wgo = np.asarray(wg_obs, dtype=float)
        wgp = np.asarray(wg_pred, dtype=float)
        okg = ok & np.isfinite(wgo) & np.isfinite(wgp)
        if okg.any():
            eg = wgp[okg] - wgo[okg]
            res["wg_mae_kn"] = round(float(np.mean(np.abs(eg))), 3)
            res["wg_rmse_kn"] = round(float(np.sqrt(np.mean(eg ** 2))), 3)
            res["wg_bias_kn"] = round(float(np.mean(eg)), 3)
    if lo50 is not None and hi50 is not None:
        l5 = np.asarray(lo50, dtype=float)
        h5 = np.asarray(hi50, dtype=float)
        okc = ok & np.isfinite(l5) & np.isfinite(h5)
        if okc.any():
            res["cov50_pct"] = round(float(np.mean((yt[okc] >= l5[okc]) & (yt[okc] <= h5[okc])) * 100.0), 1)
            res["hw50_mean_kn"] = round(float(np.mean(0.5 * (h5[okc] - l5[okc]))), 2)
    if lo80 is not None and hi80 is not None:
        l8 = np.asarray(lo80, dtype=float)
        h8 = np.asarray(hi80, dtype=float)
        okc = ok & np.isfinite(l8) & np.isfinite(h8)
        if okc.any():
            res["cov80_pct"] = round(float(np.mean((yt[okc] >= l8[okc]) & (yt[okc] <= h8[okc])) * 100.0), 1)
            res["hw80_mean_kn"] = round(float(np.mean(0.5 * (h8[okc] - l8[okc]))), 2)
    return res


# ---------------------------------------------------------------------------
# 2. Esecuzione `Unified v6.1` Standalone su 2026 Blind (Sola Lettura, Schema Reale)
# ---------------------------------------------------------------------------
def build_v61_predictions_2026(
    dates: list[str],
    nowcast_dates: set[str],
    obs_15m: pd.DataFrame,
    sent_r4_30m: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """
    Run `cloud_run_v61/inference_v61.py` read-only across blind 2026 dates using the exact
    live schema (`openmeteo`, `v15`, `sir`) for checkpoints `T_2200`, `T_0700`, `T_0830`, `T_1100`
    and Stage 3 nowcast horizons `+1h/+2h/+3h` (on all R4/transition/benchmark days).
    """
    nwp = pd.read_csv(os.path.join(cfg.DATA_LAKE_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp["dt"] = pd.to_datetime(nwp["time_solare"])
    nwp["date"] = nwp["dt"].dt.strftime("%Y-%m-%d")
    nwp_by_d = {d: g for d, g in nwp[nwp["dt"].dt.year == 2026].groupby("date")}

    obs26 = obs_15m[obs_15m["dt"].dt.year == 2026].copy()
    obs26["date"] = obs26["dt"].dt.strftime("%Y-%m-%d")
    obs_by_d = {d: g for d, g in obs26.groupby("date")}

    cfr_dir = os.path.join(cfg.DATA_LAKE_DIR, "cfr")
    import sentinel_loader as sload
    gorg_15 = sload._load_cfr_anemo([os.path.join(cfr_dir, "gorgona_anemo_2026.csv")], "gorg")
    cec_15 = sload._load_cfr_anemo([os.path.join(cfr_dir, "cecina_anemo_2026.csv")], "cec")
    gorg_15["date"] = gorg_15["dt"].dt.strftime("%Y-%m-%d")
    cec_15["date"] = cec_15["dt"].dt.strftime("%Y-%m-%d")
    gorg_by_d = {d: g for d, g in gorg_15.groupby("date")}
    cec_by_d = {d: g for d, g in cec_15.groupby("date")}

    cp_hours_map = {"T_2200": -2.0, "T_0700": 7.0, "T_0830": 8.5, "T_1100": 11.0}
    cp_rows: dict[str, list[dict[str, Any]]] = {cid: [] for cid in cp_hours_map}
    now_rows: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    art_v61 = v61.load_artifacts()
    h_idx_map = {h_m // 60: i for i, h_m in enumerate(art_v61["stage3_horizons"]) if h_m in (60, 120, 180)}
    c50_s3 = {h_m // 60: float(art_v61["stage3"][h_m]["c50"]) for h_m in (60, 120, 180)}
    c80_s3 = {h_m // 60: float(art_v61["stage3"][h_m]["c80"]) for h_m in (60, 120, 180)}

    for d in dates:
        sub_n = nwp_by_d.get(d)
        if sub_n is None or len(sub_n) < 18:
            continue
        om_h = {"time": sub_n["time_solare"].tolist()}
        for c in sub_n.columns:
            if c not in ("time_solare", "dt", "date"):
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
            sg = gmap.get(d)
            if sg is not None and not sg.empty:
                sgi = sg.drop_duplicates("dt").set_index("dt").reindex(idx_q)
                sir[skey] = {
                    "ws": [None if pd.isna(v) else float(v) for v in sgi[f"{pref}_ws_kn"].tolist()],
                    "wd": [None if pd.isna(v) else float(v) for v in sgi[f"{pref}_wd_deg"].tolist()],
                }
            else:
                sir[skey] = {"ws": [None] * 57, "wd": [None] * 57}

        day_doc = {"date": d, "openmeteo": om_h, "meteohub": {}, "v15": v15, "sir": sir}

        # Strategic curves (08..20h): T_0830 on ALL 2026 days, other checkpoints on R4/transition/benchmark days
        cps_to_run = cp_hours_map.items() if d in nowcast_dates else [("T_0830", 8.5)]
        for cid, hr_sol in cps_to_run:
            res = v61.run_live_inference(d, day_doc, hr_sol)
            med, h50, h80 = res["med"], res["h50"], res["h80"]
            for hi, hr in enumerate(cfg.V61_MATCH_HOURS):
                m_v = med[hi]
                if m_v is None:
                    continue
                hw5 = float(h50[hi]) if h50[hi] is not None else np.nan
                hw8 = float(h80[hi]) if h80[hi] is not None else np.nan
                cp_rows[cid].append({
                    "date": d,
                    "hour": hr,
                    "v61_ws": float(m_v),
                    "v61_hw50": hw5,
                    "v61_hw80": hw8,
                    "v61_lo50": max(0.0, float(m_v) - hw5) if np.isfinite(hw5) else np.nan,
                    "v61_hi50": float(m_v) + hw5 if np.isfinite(hw5) else np.nan,
                    "v61_lo80": max(0.0, float(m_v) - hw8) if np.isfinite(hw8) else np.nan,
                    "v61_hi80": float(m_v) + hw8 if np.isfinite(hw8) else np.nan,
                })

        # Stage 3 live nowcast at integer hours t0 in 09..19 on R4/transition/benchmark days
        if d in nowcast_dates:
            for t0_h in range(9, 20):
                res_n = v61.run_live_inference(d, day_doc, float(t0_h))
                vk = res_n.get("v6_knots")
                if not vk:
                    continue
                for lead_h in (1, 2, 3):
                    tgt_h = t0_h + lead_h
                    if tgt_h > 20:
                        continue
                    val = vk[h_idx_map[lead_h]]
                    if val is None:
                        continue
                    now_rows[lead_h].append({
                        "date": d,
                        "hour": tgt_h,
                        "v61_ws": float(val),
                        "v61_lo50": max(0.0, float(val) - c50_s3[lead_h]),
                        "v61_hi50": float(val) + c50_s3[lead_h],
                        "v61_lo80": max(0.0, float(val) - c80_s3[lead_h]),
                        "v61_hi80": float(val) + c80_s3[lead_h],
                    })

    out = {cid: pd.DataFrame(rows) for cid, rows in cp_rows.items()}
    for lead_h in (1, 2, 3):
        out[f"NOW_{lead_h}H"] = pd.DataFrame(now_rows[lead_h])
    return out


# ---------------------------------------------------------------------------
# 3. Calcolo Pesi Layer 0 (`T03`) su 2026 Blind (Vettorizzato!)
# ---------------------------------------------------------------------------
def compute_layer0_weights_2026(
    router: cbr.CentralBrainRouter,
    win3h_ctx: pd.DataFrame,
    hourly_ctx: pd.DataFrame,
    sent_30m: pd.DataFrame,
    checkpoint_id: str = "T_0830",
) -> pd.DataFrame:
    """Vectorized T03 CentralBrainRouter inference across all 2026 days (~1s total)."""
    ch = t03_cfg.CHECKPOINTS[checkpoint_id]["obs_cutoff_h"]
    w26 = win3h_ctx[win3h_ctx["year"] == 2026].sort_values(["date", "block_id"]).reset_index(drop=True).copy()
    h26 = hourly_ctx[hourly_ctx["year"] == 2026].sort_values(["date", "hour"]).reset_index(drop=True).copy()
    h26_day = h26[h26["hour"].isin(t03_cfg.ROLLING_1H_HOURS)].reset_index(drop=True).copy()
    s26 = sent_30m[sent_30m["dt"].dt.year == 2026].copy()

    p3 = router.predict_causal_3h(w26, s26, h26, cutoff_h=ch)
    p1 = router.predict_hourly_1h(w26, h26_day, s26, cutoff_h=ch, rolling_live=False)

    for k, c in enumerate(router.classes):
        w26[f"_P_{c}"] = p3[:, k]
        h26_day[f"_P_{c}"] = p1[:, k]

    # Day-level gate & 3h window weights
    day_gate_map: dict[str, tuple[bool, bool]] = {}
    win_w_map: dict[tuple[str, str], dict[str, float]] = {}
    win_p4_map: dict[tuple[str, str], float] = {}
    for d, g in w26.groupby("date"):
        m = int(g["month"].iloc[0])
        max_dt = float(g["day_max_dT_land_sea"].iloc[0])
        w_probs = {str(r["block_code"]): {c: float(r[f"_P_{c}"]) for c in router.classes} for _, r in g.iterrows()}
        gate = rrules.compute_day_routing_gate(w_probs, month=m, max_day_dt_land_sea=max_dt, safety_override_day=None, thr=router.routing_thr)
        day_gate_map[d] = (bool(gate["is_thermal_day"]), bool(gate["route_unified_v61"]))
        for bc, pdic in w_probs.items():
            rt = rrules.compute_window_routing_weights(
                pdic, thermal_day=gate["is_thermal_day"], route_v61_day=gate["route_unified_v61"],
                safety_override=None, thr=router.routing_thr,
            )
            win_w_map[(d, bc)] = rt["weights"]
            win_p4_map[(d, bc)] = float(pdic["R4"])

    rows = []
    for _, r in h26_day.iterrows():
        d = str(r["date"])
        hr = int(r["hour"])
        blk = f"W{hr // 3}"
        thermal, route_v61 = day_gate_map.get(d, (False, False))
        probs_h = {c: float(r[f"_P_{c}"]) for c in router.classes}
        rt1 = rrules.compute_window_routing_weights(
            probs_h, thermal_day=thermal, route_v61_day=route_v61,
            safety_override=None, thr=router.routing_thr,
        )
        ww3 = win_w_map.get((d, blk), {})
        rows.append({
            "date": d,
            "hour": hr,
            "block_code": blk,
            "l0_route_v61_day": route_v61,
            "l0_w_v61_1h": float(rt1["weights"]["unified_v61"]),
            "l0_w_r4_1h": float(rt1["weights"]["specialist_R4"]),
            "l0_w_r2_1h": float(rt1["weights"]["front_specialist_R2"]),
            "l0_w_v61_3h": float(ww3.get("unified_v61", 0.0)),
            "l0_w_r4_3h": float(ww3.get("specialist_R4", 0.0)),
            "l0_p_r4_1h": float(probs_h["R4"]),
            "l0_p_r2_1h": float(probs_h["R2"]),
            "l0_p_r4_3h": float(win_p4_map.get((d, blk), 0.0)),
            "l0_active_engine_1h": rt1["active_engine"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Timing di Rotazione / Onset R5 -> R4 (minuti)
# ---------------------------------------------------------------------------
def evaluate_r5_to_r4_onset_timing(df26_day: pd.DataFrame, pred_ws_col: str, pred_wd_col: str) -> dict[str, Any]:
    """
    On 2026 days that transition from R5 (morning Grecale) to R4 (Scirocco/Ostro),
    measure MAE of first daytime R4 onset hour (in minutes):
      onset = earliest daytime hour h >= 07 with wd in [115, 205) and ws >= 6.0 kn.
    """
    errs_min = []
    n_days = 0
    for d, g in df26_day.groupby("date"):
        g = g.sort_values("hour")
        if not (g["is_trans_r5_to_r4"].any() and g["is_r4_hour"].any()):
            continue
        obs_r4 = g[(g["hour"] >= 7) & (g["wd_obs_vec"].between(115.0, 204.99)) & (g["ws_obs_mean"] >= 6.0)]
        if obs_r4.empty:
            continue
        n_days += 1
        t_obs = float(obs_r4["hour"].iloc[0])
        pred_r4 = g[(g["hour"] >= 7) & (g[pred_wd_col].between(115.0, 204.99)) & (g[pred_ws_col] >= 6.0)]
        if pred_r4.empty:
            continue
        t_pred = float(pred_r4["hour"].iloc[0])
        errs_min.append((t_pred - t_obs) * 60.0)
    if not errs_min:
        return {"n_days_total": n_days, "n_detected": 0}
    ea = np.asarray(errs_min, dtype=float)
    return {
        "n_days_total": n_days,
        "n_detected": len(errs_min),
        "detect_rate_pct": round(len(errs_min) / max(n_days, 1) * 100.0, 1),
        "onset_mae_min": round(float(np.mean(np.abs(ea))), 1),
        "onset_bias_min": round(float(np.mean(ea)), 1),
    }


# ---------------------------------------------------------------------------
# 5. Grafico Diagnostico 4 Pannelli Blind 2026
# ---------------------------------------------------------------------------
def plot_t06_diagnostic(
    r4_bench_tbl: dict[str, dict[str, Any]],
    seasonal_tbl: dict[str, dict[str, Any]],
    h26_r4_eval: pd.DataFrame,
    sample_r4_days: list[tuple[str, str, pd.DataFrame]],
    out_png: str,
):
    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 10.0, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6), dpi=140)

    # Panel A: Direct Benchmark on Blind 2026 R4 (08-20h matched to v6.1) — WS MAE & WD MAE
    ax = axes[0, 0]
    models_a = [
        ("ICON-EU\n7km", "icon_eu", "#9e9e9e"),
        ("ICON-2I\n2.2km", "icon_2i", "#7b8fa1"),
        ("AROME\n2.5km", "arome_25", "#f28e2b"),
        ("Unified\nv6.1", "unified_v61_T_0830", "#e15759"),
        ("R4 Spec.\nT_2200", "r4_T2200", "#59a14f"),
        ("R4 Spec.\nT_0830", "r4_T0830", "#2ca02c"),
        ("R4 Spec.\nNOW +1h", "r4_NOW_1H", "#1f77b4"),
    ]
    labels = [m[0] for m in models_a if m[1] in r4_bench_tbl]
    vals_ws = [r4_bench_tbl[m[1]]["ws_mae_kn"] for m in models_a if m[1] in r4_bench_tbl]
    cols_a = [m[2] for m in models_a if m[1] in r4_bench_tbl]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals_ws, color=cols_a, alpha=0.92, edgecolor="#222222", linewidth=0.6)
    for b, v in zip(bars, vals_ws):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MAE Vento Medio (kn) — Blind 2026 R4")
    ax.set_ylim(0, max(vals_ws) * 1.22)
    ax.set_title("A. Benchmark Blind 2026 su R4 (08-20h): NWP vs v6.1 vs Specialista R4")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 4-Season Breakdown (DJF / MAM / JJA / SON) — AR25 vs Unified v6.1 vs R4 T_0830
    ax = axes[0, 1]
    seasons = [s for s in cfg.SEASON_ORDER if s in seasonal_tbl and seasonal_tbl[s]["n"] > 0]
    xs = np.arange(len(seasons))
    w = 0.24
    for idx_m, (mk, lbl, col) in enumerate([
        ("arome_25", "AROME 2.5km", "#f28e2b"),
        ("unified_v61_T0830", "Unified v6.1 (T_0830)", "#e15759"),
        ("r4_T0830", "Specialista R4 (T_0830)", "#2ca02c"),
    ]):
        vs = [seasonal_tbl[s][mk]["ws_mae_kn"] for s in seasons]
        ax.bar(xs + (idx_m - 1) * w, vs, width=w, label=lbl, color=col, alpha=0.92)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{s}\n(n={seasonal_tbl[s]['n']})" for s in seasons])
    ax.set_ylabel("MAE Vento (kn)")
    ax.set_title("B. Gate 4-Stagioni Blind 2026 su R4 (MAE Vento per Stagione)")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Wind Direction Error Distribution (Signed Error: Piombino Bias Correction!)
    ax = axes[1, 0]
    if not h26_r4_eval.empty:
        s_eu = r4f.signed_angle_diff_deg(h26_r4_eval["wd10_vada_nwp"].values, h26_r4_eval["wd_obs_vec"].values)
        s_ar = r4f.signed_angle_diff_deg(h26_r4_eval["wd_ar25"].values, h26_r4_eval["wd_obs_vec"].values)
        s_r4 = r4f.signed_angle_diff_deg(h26_r4_eval["r4_wd_0830"].values, h26_r4_eval["wd_obs_vec"].values)
        bins = np.linspace(-60, 60, 25)
        ax.hist(s_eu[np.isfinite(s_eu)], bins=bins, alpha=0.38, color="#7b8fa1", label=f"ICON-EU (MAE {np.nanmean(np.abs(s_eu)):.1f} deg, med {np.nanmedian(s_eu):+.1f} deg)")
        ax.hist(s_ar[np.isfinite(s_ar)], bins=bins, alpha=0.45, color="#f28e2b", label=f"AROME 2.5km (MAE {np.nanmean(np.abs(s_ar)):.1f} deg, med {np.nanmedian(s_ar):+.1f} deg)")
        ax.hist(s_r4[np.isfinite(s_r4)], bins=bins, alpha=0.62, color="#2ca02c", label=f"Spec. R4 T_0830 (MAE {np.nanmean(np.abs(s_r4)):.1f} deg, med {np.nanmedian(s_r4):+.1f} deg)")
        ax.axvline(0.0, color="k", ls="--", lw=1.2)
    ax.set_xlabel("Errore Direzionale Firmato (Pred - Obs, gradi) — Effetto Canale di Piombino")
    ax.set_ylabel("Ore R4 Blind 2026")
    ax.set_title("C. Correzione Bias Direzionale Orario (Promontorio/Canale di Piombino)")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel D: Iconic Blind 2026 R4 Case Study (Observed vs AROME vs v6.1 vs Spec R4 + Conformal 50/80%)
    ax = axes[1, 1]
    if sample_r4_days:
        d_str, d_lbl, g = sample_r4_days[0]
        hrs = g["hour"].values
        ax.fill_between(hrs, g["r4_lo80_0830"].values, g["r4_hi80_0830"].values, color="#2ca02c", alpha=0.14, label="Banda Conformal 80%")
        ax.fill_between(hrs, g["r4_lo50_0830"].values, g["r4_hi50_0830"].values, color="#2ca02c", alpha=0.28, label="Banda Conformal 50%")
        ax.plot(hrs, g["ws_obs_mean"].values, color="#111111", lw=2.5, marker="o", ms=4.5, label="Vada Osservato (ws)")
        ax.plot(hrs, g["r4_ws_0830"].values, color="#2ca02c", lw=2.3, marker="s", ms=3.8, label="Specialista R4 (T_0830)")
        ax.plot(hrs, g["ws_ar25"].values, color="#f28e2b", lw=1.6, ls="--", label="AROME 2.5km")
        if "v61_ws_0830" in g.columns and g["v61_ws_0830"].notna().any():
            ax.plot(hrs, g["v61_ws_0830"].values, color="#e15759", lw=1.6, ls=":", label="Unified v6.1 (T_0830)")
        ax.set_title(f"D. Caso Studio Blind 2026: {d_str} ({d_lbl})")
        ax.set_xlabel("Ora Solare Italiana (Etc/GMT-1)")
        ax.set_ylabel("Vento Medio Vada (kn)")
        ax.set_xticks(hrs)
        ax.set_xticklabels([f"{int(h):02d}" for h in hrs])
        ax.legend(loc="upper left", fontsize=7.5, framealpha=0.92)
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "T06 — Specialista R4 (Scirocco / Ostro, SE-S) · Validazione Walk-Forward Blind 2026\n"
        "Train & Split-Conformal solo su 2025 -> Test 100% Blind su 2026 (Etc/GMT-1)",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main End-to-End Validation Pipeline
# ---------------------------------------------------------------------------
def main():
    os.makedirs(cfg.OUT_DIR, exist_ok=True)

    # 1. Build master hourly panel & sentinels
    hourly_r4, win3h_ctx, sent_r4 = r4f.build_r4_hourly_master_panel()
    obs_15m = far.load_vada_obs_15m()

    # 2. Train strictly on 2025 (or reuse if --skip-train passed)
    if "--skip-train" in sys.argv and os.path.exists(cfg.ARTIFACT_PATH):
        sp = r4s.R4SciroccoSpecialist.load(cfg.ARTIFACT_PATH)
        oof_diag = {}
        if os.path.exists(cfg.SUMMARY_JSON_PATH):
            try:
                with open(cfg.SUMMARY_JSON_PATH, "r", encoding="utf-8") as f_prev:
                    oof_diag = json.load(f_prev).get("train_2025_oof", {})
            except Exception:
                oof_diag = {}
        print(f"[LOAD] Reused existing artifact {cfg.ARTIFACT_PATH}", flush=True)
    else:
        art, oof_diag = r4s.train_r4_specialist_2025(hourly_r4, sent_r4)
        sp = r4s.R4SciroccoSpecialist(art)
        sp.save(cfg.ARTIFACT_PATH)
    art_size_mb = os.path.getsize(cfg.ARTIFACT_PATH) / (1024.0 * 1024.0)
    print(f"[ARTIFACT] {cfg.ARTIFACT_PATH} ({art_size_mb:.2f} MB)", flush=True)

    # 3. Prepare Blind 2026 evaluation panel (valid obs, daytime 06..20h)
    h26_all = hourly_r4[hourly_r4["year"] == 2026].copy().reset_index(drop=True)
    s26 = sent_r4[sent_r4["dt"].dt.year == 2026].copy().reset_index(drop=True)
    h26_day = h26_all[
        h26_all["hour"].isin(cfg.DAYTIME_HOURS)
        & (h26_all["obs_n15"] >= 3)
        & h26_all["ws_obs_mean"].notna()
    ].copy().reset_index(drop=True)

    # 4. Run Specialist R4 predictions across ALL checkpoints & rolling leads on Blind 2026
    print("\n[BLIND 2026 1/4] Generating Specialist R4 predictions across checkpoints & rolling leads...", flush=True)
    r4_preds: dict[str, pd.DataFrame] = {}
    for cid in cfg.CHECKPOINT_ORDER:
        ch = cfg.CHECKPOINTS[cid]["obs_cutoff_h"]
        r4_preds[cid] = sp.predict_stage_b(h26_day, s26, h26_all, cutoff_h=ch)
    for lead_h in cfg.NOWCAST_LEADS_H:
        r4_preds[f"NOW_{lead_h}H"] = sp.predict_stage_b(h26_day, s26, h26_all, rolling_lead_h=lead_h)
    # Resilience tests on Blind 2026: complete sensor outage & high-res NWP outage (ICON-EU only)
    r4_preds["OUTAGE"] = sp.predict_stage_b(h26_day, pd.DataFrame(columns=s26.columns), h26_all, cutoff_h=8.5)
    h26_eu = h26_day.copy()
    for c in h26_eu.columns:
        if c.endswith("_ar25") or c.endswith("_icon2i"):
            h26_eu[c] = np.nan
    h26_eu = r4f.compute_nwp_anchors(h26_eu)
    r4_preds["ICON_EU_ONLY_T2200"] = sp.predict_stage_a(h26_eu)

    # Attach T_0830 predictions directly onto h26_day for slicing/plotting
    for k_col, dst_col in [
        ("ws_kn", "r4_ws_0830"), ("wg_kn", "r4_wg_0830"), ("wd_deg", "r4_wd_0830"),
        ("hw50_kn", "r4_hw50_0830"), ("hw80_kn", "r4_hw80_0830"),
        ("lo50_kn", "r4_lo50_0830"), ("hi50_kn", "r4_hi50_0830"),
        ("lo80_kn", "r4_lo80_0830"), ("hi80_kn", "r4_hi80_0830"),
        ("p_r4_prefrontal", "r4_p_pref_0830"),
    ]:
        h26_day[dst_col] = r4_preds["T_0830"][k_col].values

    # 5. Run Unified v6.1 standalone (read-only) & Layer 0 T03 router on Blind 2026
    print("[BLIND 2026 2/4] Running Unified v6.1 standalone & Layer 0 T03 router on 2026...", flush=True)
    router = cbr.CentralBrainRouter.load(t03_cfg.ARTIFACT_PATH)
    sent_t03 = pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "sentinels_causal_2025_2026.parquet"))
    hourly_t03 = cbr.enrich_hourly_context(
        pd.read_parquet(os.path.join(cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet")),
        win3h_ctx,
    )
    l0_df_0830 = compute_layer0_weights_2026(router, win3h_ctx, hourly_t03, sent_t03, checkpoint_id="T_0830")
    h26_day = h26_day.merge(l0_df_0830, on=["date", "hour"], how="left")

    dates_26 = sorted(h26_day["date"].unique().tolist())
    # Run full multi-checkpoint + Stage 3 hourly nowcast of Unified v6.1 on ALL R4/transition/Layer0-R4/benchmark days
    m_focus_days = (
        h26_day["is_r4_hour"]
        | h26_day["is_r4_window_hour"]
        | h26_day["is_trans_r5_to_r4"]
        | h26_day["is_trans_r4_to_r2"]
        | (h26_day["l0_w_r4_1h"].fillna(0.0) >= 0.25)
    )
    nowcast_dates = set(h26_day.loc[m_focus_days, "date"].unique().tolist()) | set(cfg.SAMPLE_DAYS_8) | set(d for d, _ in cfg.JUNE_2026_MAESTRALE_16)
    v61_by_cp = build_v61_predictions_2026(dates_26, nowcast_dates, obs_15m, s26)

    # Merge Unified v6.1 T_0830 onto h26_day
    v61_0830 = v61_by_cp["T_0830"].rename(columns={
        "v61_ws": "v61_ws_0830", "v61_hw50": "v61_hw50_0830", "v61_hw80": "v61_hw80_0830",
        "v61_lo50": "v61_lo50_0830", "v61_hi50": "v61_hi50_0830",
        "v61_lo80": "v61_lo80_0830", "v61_hi80": "v61_hi80_0830",
    })
    h26_day = h26_day.merge(v61_0830, on=["date", "hour"], how="left")
    assert len(h26_day) == len(r4_preds["T_0830"]), "Row misalignment after v6.1 / Layer 0 merge!"

    # Compute Layer 0 Soft Blend (1h weights: R4 + v6.1 + NWP anchor fallback for non-v61 non-R4 slots)
    ws_b1, h50_b1, h80_b1 = r4s.blend_specialist_r4_with_layer0(
        ws_r4=h26_day["r4_ws_0830"].values,
        hw50_r4=h26_day["r4_hw50_0830"].values,
        hw80_r4=h26_day["r4_hw80_0830"].values,
        ws_v61=h26_day["v61_ws_0830"].values,
        hw50_v61=h26_day["v61_hw50_0830"].values,
        hw80_v61=h26_day["v61_hw80_0830"].values,
        ws_fallback=h26_day["ws_anchor"].values,
        w_r4=h26_day["l0_w_r4_1h"].fillna(0.0).values,
        w_v61=h26_day["l0_w_v61_1h"].fillna(0.0).values,
    )
    h26_day["blend_l0_ws_0830"] = ws_b1
    h26_day["blend_l0_lo50_0830"] = np.maximum(0.0, ws_b1 - h50_b1)
    h26_day["blend_l0_hi50_0830"] = ws_b1 + h50_b1
    h26_day["blend_l0_lo80_0830"] = np.maximum(0.0, ws_b1 - h80_b1)
    h26_day["blend_l0_hi80_0830"] = ws_b1 + h80_b1

    # Direct drop-in incremental blend over current production (Unified v6.1 + ONLY Specialist R4)
    # (a) Official Layer 0 T03 windows_3h weight w_specialist_R4 (recommended drop-in before T05/T07 exist)
    w_r4_3h = h26_day["l0_w_r4_3h"].fillna(0.0).values
    ws_b_inc3, h50_b_inc3, h80_b_inc3 = r4s.blend_specialist_r4_with_layer0(
        ws_r4=h26_day["r4_ws_0830"].values,
        hw50_r4=h26_day["r4_hw50_0830"].values,
        hw80_r4=h26_day["r4_hw80_0830"].values,
        ws_v61=h26_day["v61_ws_0830"].values,
        hw50_v61=h26_day["v61_hw50_0830"].values,
        hw80_v61=h26_day["v61_hw80_0830"].values,
        ws_fallback=h26_day["v61_ws_0830"].values,
        w_r4=w_r4_3h,
        w_v61=1.0 - w_r4_3h,
    )
    h26_day["blend_inc_3h_v61_r4_ws_0830"] = ws_b_inc3
    h26_day["blend_inc_3h_lo50_0830"] = np.maximum(0.0, ws_b_inc3 - h50_b_inc3)
    h26_day["blend_inc_3h_hi50_0830"] = ws_b_inc3 + h50_b_inc3
    h26_day["blend_inc_3h_lo80_0830"] = np.maximum(0.0, ws_b_inc3 - h80_b_inc3)
    h26_day["blend_inc_3h_hi80_0830"] = ws_b_inc3 + h80_b_inc3

    # (b) Hourly 1h Layer 0 weight w_specialist_R4
    w_r4_1h = h26_day["l0_w_r4_1h"].fillna(0.0).values
    ws_b_inc, h50_b_inc, h80_b_inc = r4s.blend_specialist_r4_with_layer0(
        ws_r4=h26_day["r4_ws_0830"].values,
        hw50_r4=h26_day["r4_hw50_0830"].values,
        hw80_r4=h26_day["r4_hw80_0830"].values,
        ws_v61=h26_day["v61_ws_0830"].values,
        hw50_v61=h26_day["v61_hw50_0830"].values,
        hw80_v61=h26_day["v61_hw80_0830"].values,
        ws_fallback=h26_day["v61_ws_0830"].values,
        w_r4=w_r4_1h,
        w_v61=1.0 - w_r4_1h,
    )
    h26_day["blend_inc_v61_r4_ws_0830"] = ws_b_inc
    h26_day["blend_inc_lo50_0830"] = np.maximum(0.0, ws_b_inc - h50_b_inc)
    h26_day["blend_inc_hi50_0830"] = ws_b_inc + h50_b_inc
    h26_day["blend_inc_lo80_0830"] = np.maximum(0.0, ws_b_inc - h80_b_inc)
    h26_day["blend_inc_hi80_0830"] = ws_b_inc + h80_b_inc

    # Also compute pure 3h-window Layer 0 multi-regime proxy blend for comparison
    ws_b3, h50_b3, h80_b3 = r4s.blend_specialist_r4_with_layer0(
        ws_r4=h26_day["r4_ws_0830"].values,
        hw50_r4=h26_day["r4_hw50_0830"].values,
        hw80_r4=h26_day["r4_hw80_0830"].values,
        ws_v61=h26_day["v61_ws_0830"].values,
        hw50_v61=h26_day["v61_hw50_0830"].values,
        hw80_v61=h26_day["v61_hw80_0830"].values,
        ws_fallback=h26_day["ws_anchor"].values,
        w_r4=w_r4_3h,
        w_v61=h26_day["l0_w_v61_3h"].fillna(0.0).values,
    )
    h26_day["blend_l0_3h_ws_0830"] = ws_b3

    # ------------------------------------------------------------------
    # 6. Core Benchmark Tables on Blind 2026
    # ------------------------------------------------------------------
    print("\n" + "=" * 98)
    print("T06 — VALIDAZIONE BLIND 2026 (TRAIN 2025 -> TEST 2026, ZERO LEAKAGE, Etc/GMT-1)")
    print("=" * 98)

    def eval_slice(mask: np.ndarray, title: str, include_v61_matched: bool = True) -> dict[str, Any]:
        sub = h26_day[mask].copy()
        res_s: dict[str, Any] = {"n_hours": int(len(sub))}
        if sub.empty:
            return res_s

        # Raw NWP baselines
        res_s["icon_eu"] = compute_wind_metrics(
            sub["ws_obs_mean"], sub["ws10_vada_nwp"],
            sub["wd_obs_vec"], sub["wd10_vada_nwp"],
            sub["wg_obs_max"], sub["wg10_vada_nwp"],
        )
        res_s["icon_2i"] = compute_wind_metrics(
            sub["ws_obs_mean"], sub["ws_icon2i"],
            sub["wd_obs_vec"], sub["wd_icon2i"],
            sub["wg_obs_max"], sub["wg_icon2i"],
        )
        res_s["arome_25"] = compute_wind_metrics(
            sub["ws_obs_mean"], sub["ws_ar25"],
            sub["wd_obs_vec"], sub["wd_ar25"],
            sub["wg_obs_max"], sub["wg_ar25"],
        )
        res_s["nwp_raw_mean"] = compute_wind_metrics(
            sub["ws_obs_mean"], sub["ws_nwp_raw_mean"],
            sub["wd_obs_vec"], sub["wd_nwp_raw_mean"],
            sub["wg_obs_max"], sub["wg_nwp_raw_mean"],
        )

        # Unified v6.1 standalone (08..20h)
        if include_v61_matched:
            for cid in ("T_2200", "T_0700", "T_0830", "T_1100"):
                mv = sub[["date", "hour", "ws_obs_mean"]].merge(v61_by_cp[cid], on=["date", "hour"], how="inner")
                res_s[f"unified_v61_{cid}"] = compute_wind_metrics(
                    mv["ws_obs_mean"], mv["v61_ws"],
                    lo50=mv["v61_lo50"], hi50=mv["v61_hi50"],
                    lo80=mv["v61_lo80"], hi80=mv["v61_hi80"],
                )
            for lead_h in (1, 2, 3):
                mv = sub[["date", "hour", "ws_obs_mean"]].merge(v61_by_cp[f"NOW_{lead_h}H"], on=["date", "hour"], how="inner")
                res_s[f"unified_v61_NOW_{lead_h}H"] = compute_wind_metrics(
                    mv["ws_obs_mean"], mv["v61_ws"],
                    lo50=mv["v61_lo50"], hi50=mv["v61_hi50"],
                    lo80=mv["v61_lo80"], hi80=mv["v61_hi80"],
                )

        # Specialist R4 across all checkpoints, rolling leads & outage modes
        idx_s = sub.index
        for key, dst_k in [
            ("T_2200", "r4_T2200"),
            ("T_0700", "r4_T0700"),
            ("T_0830", "r4_T0830"),
            ("T_1100", "r4_T1100"),
            ("NOW_1H", "r4_NOW_1H"),
            ("NOW_2H", "r4_NOW_2H"),
            ("NOW_3H", "r4_NOW_3H"),
            ("OUTAGE", "r4_OUTAGE"),
            ("ICON_EU_ONLY_T2200", "r4_ICONEU_ONLY"),
        ]:
            p = r4_preds[key].loc[idx_s]
            res_s[dst_k] = compute_wind_metrics(
                sub["ws_obs_mean"], p["ws_kn"],
                sub["wd_obs_vec"], p["wd_deg"],
                sub["wg_obs_max"], p["wg_kn"],
                lo50=p["lo50_kn"], hi50=p["hi50_kn"],
                lo80=p["lo80_kn"], hi80=p["hi80_kn"],
            )

        # Layer 0 T03 Soft Blends (incremental drop-in 3h/1h R4-over-v6.1 & full multi-regime proxy)
        res_s["layer0_inc_3h_v61_r4_T0830"] = compute_wind_metrics(
            sub["ws_obs_mean"], sub["blend_inc_3h_v61_r4_ws_0830"],
            lo50=sub["blend_inc_3h_lo50_0830"], hi50=sub["blend_inc_3h_hi50_0830"],
            lo80=sub["blend_inc_3h_lo80_0830"], hi80=sub["blend_inc_3h_hi80_0830"],
        )
        res_s["layer0_inc_v61_r4_T0830"] = compute_wind_metrics(
            sub["ws_obs_mean"], sub["blend_inc_v61_r4_ws_0830"],
            lo50=sub["blend_inc_lo50_0830"], hi50=sub["blend_inc_hi50_0830"],
            lo80=sub["blend_inc_lo80_0830"], hi80=sub["blend_inc_hi80_0830"],
        )
        res_s["layer0_blend_1h_T0830"] = compute_wind_metrics(
            sub["ws_obs_mean"], sub["blend_l0_ws_0830"],
            sub["wd_obs_vec"], sub["r4_wd_0830"],
            sub["wg_obs_max"], sub["r4_wg_0830"],
            lo50=sub["blend_l0_lo50_0830"], hi50=sub["blend_l0_hi50_0830"],
            lo80=sub["blend_l0_lo80_0830"], hi80=sub["blend_l0_hi80_0830"],
        )
        res_s["layer0_blend_3h_T0830"] = compute_wind_metrics(
            sub["ws_obs_mean"], sub["blend_l0_3h_ws_0830"],
        )

        # Prefrontal R4->R2 classifier metrics
        y_pf = sub["y_r2_next_6h"].values.astype(int)
        if y_pf.sum() > 0 and y_pf.sum() < len(y_pf):
            res_s["prefrontal_T2200_auc"] = round(float(roc_auc_score(y_pf, r4_preds["T_2200"].loc[idx_s, "p_r4_prefrontal"])), 4)
            res_s["prefrontal_T0830_auc"] = round(float(roc_auc_score(y_pf, r4_preds["T_0830"].loc[idx_s, "p_r4_prefrontal"])), 4)
            res_s["prefrontal_T0830_ap"] = round(float(average_precision_score(y_pf, r4_preds["T_0830"].loc[idx_s, "p_r4_prefrontal"])), 4)

        print(f"\n--- {title} (n={len(sub)} ore) ---")
        for k_show in [
            "icon_eu", "icon_2i", "arome_25", "nwp_raw_mean",
            "unified_v61_T_2200", "unified_v61_T_0830", "unified_v61_NOW_1H",
            "r4_T2200", "r4_T0700", "r4_T0830", "r4_T1100",
            "r4_NOW_1H", "r4_NOW_2H", "r4_NOW_3H",
            "layer0_inc_3h_v61_r4_T0830", "layer0_inc_v61_r4_T0830",
            "layer0_blend_1h_T0830", "r4_OUTAGE", "r4_ICONEU_ONLY",
        ]:
            m = res_s.get(k_show)
            if not m or m.get("n", 0) == 0:
                continue
            wd_s = f"WD={m['wd_mae_deg']:4.1f}deg({m.get('wd_med_bias_deg',0):+5.1f})" if "wd_mae_deg" in m else "WD=  —          "
            wg_s = f"WG={m['wg_mae_kn']:4.2f}({m.get('wg_bias_kn',0):+5.2f})" if "wg_mae_kn" in m else "WG=   —        "
            cf_s = f"C50={m['cov50_pct']:4.1f}% C80={m['cov80_pct']:4.1f}%" if "cov50_pct" in m else ""
            print(
                f"  {k_show:22s} (n={m['n']:3d}) | WS MAE={m['ws_mae_kn']:.2f} RMSE={m['ws_rmse_kn']:.2f} "
                f"Bias={m['ws_bias_kn']:+.2f} | {wd_s} | {wg_s} | {cf_s}"
            )
        return res_s

    m_r4_day = h26_day["is_r4_hour"].values
    m_r4_v61h = m_r4_day & h26_day["hour"].isin(cfg.V61_MATCH_HOURS).values & h26_day["v61_ws_0830"].notna().values
    m_r4_win = h26_day["is_r4_window_hour"].values
    m_r4_dry = h26_day["is_r4_dry_steady"].values
    m_r4_pref = h26_day["is_r4_prefrontal"].values
    m_tr_54 = h26_day["is_trans_r5_to_r4"].values
    m_tr_42 = h26_day["is_trans_r4_to_r2"].values
    m_l0_r4_active = (h26_day["l0_w_r4_1h"].fillna(0.0).values >= 0.30)

    slices_res = {
        "R4_daytime_06_20": eval_slice(m_r4_day, "R4 Ore Diurne 06-20 (Tutti i 4 Stagioni Blind 2026)"),
        "R4_v61_matched_08_20": eval_slice(m_r4_v61h, "R4 Ore 08-20 Allineate 1:1 a Unified v6.1 (Blind 2026)"),
        "R4_windows_3h_W2_W6": eval_slice(m_r4_win, "Finestre 3h W2..W6 Etichettate R4 (Blind 2026)"),
        "R4_dry_steady": eval_slice(m_r4_dry, "Sotto-regime R4_dry_steady (Scirocco Sostenuto Secco)"),
        "R4_prefrontal_to_R2": eval_slice(m_r4_pref, "Sotto-regime R4_prefrontal (R4 -> R2 entro 6h)"),
        "Transition_R5_to_R4": eval_slice(m_tr_54, "Transizioni R5 -> R4 (Grecale -> Scirocco)"),
        "Transition_R4_to_R2": eval_slice(m_tr_42, "Transizioni R4 -> R2 (Scirocco -> Fronte Attivo)"),
        "Layer0_R4_active_w30": eval_slice(m_l0_r4_active, "Ore con Layer 0 T03 w_specialist_R4 >= 0.30"),
    }

    # Strictly future-only audit at T_0830 (target hour >= 09:00) and T_1100 (target hour >= 12:00) on R4
    m_r4_fut_0830 = m_r4_v61h & (h26_day["hour"].values >= 9)
    m_r4_fut_1100 = m_r4_v61h & (h26_day["hour"].values >= 12)
    future_only_audit = {
        "T_0830_h09_20_r4": {
            "arome_25": compute_wind_metrics(h26_day.loc[m_r4_fut_0830, "ws_obs_mean"], h26_day.loc[m_r4_fut_0830, "ws_ar25"], h26_day.loc[m_r4_fut_0830, "wd_obs_vec"], h26_day.loc[m_r4_fut_0830, "wd_ar25"], h26_day.loc[m_r4_fut_0830, "wg_obs_max"], h26_day.loc[m_r4_fut_0830, "wg_ar25"]),
            "unified_v61_T0830": compute_wind_metrics(h26_day.loc[m_r4_fut_0830, "ws_obs_mean"], h26_day.loc[m_r4_fut_0830, "v61_ws_0830"], lo50=h26_day.loc[m_r4_fut_0830, "v61_lo50_0830"], hi50=h26_day.loc[m_r4_fut_0830, "v61_hi50_0830"], lo80=h26_day.loc[m_r4_fut_0830, "v61_lo80_0830"], hi80=h26_day.loc[m_r4_fut_0830, "v61_hi80_0830"]),
            "r4_T0830": compute_wind_metrics(h26_day.loc[m_r4_fut_0830, "ws_obs_mean"], r4_preds["T_0830"].loc[m_r4_fut_0830, "ws_kn"], h26_day.loc[m_r4_fut_0830, "wd_obs_vec"], r4_preds["T_0830"].loc[m_r4_fut_0830, "wd_deg"], h26_day.loc[m_r4_fut_0830, "wg_obs_max"], r4_preds["T_0830"].loc[m_r4_fut_0830, "wg_kn"], lo50=r4_preds["T_0830"].loc[m_r4_fut_0830, "lo50_kn"], hi50=r4_preds["T_0830"].loc[m_r4_fut_0830, "hi50_kn"], lo80=r4_preds["T_0830"].loc[m_r4_fut_0830, "lo80_kn"], hi80=r4_preds["T_0830"].loc[m_r4_fut_0830, "hi80_kn"]),
        },
        "T_1100_h12_20_r4": {
            "arome_25": compute_wind_metrics(h26_day.loc[m_r4_fut_1100, "ws_obs_mean"], h26_day.loc[m_r4_fut_1100, "ws_ar25"]),
            "r4_T1100": compute_wind_metrics(h26_day.loc[m_r4_fut_1100, "ws_obs_mean"], r4_preds["T_1100"].loc[m_r4_fut_1100, "ws_kn"], h26_day.loc[m_r4_fut_1100, "wd_obs_vec"], r4_preds["T_1100"].loc[m_r4_fut_1100, "wd_deg"], h26_day.loc[m_r4_fut_1100, "wg_obs_max"], r4_preds["T_1100"].loc[m_r4_fut_1100, "wg_kn"], lo50=r4_preds["T_1100"].loc[m_r4_fut_1100, "lo50_kn"], hi50=r4_preds["T_1100"].loc[m_r4_fut_1100, "hi50_kn"], lo80=r4_preds["T_1100"].loc[m_r4_fut_1100, "lo80_kn"], hi80=r4_preds["T_1100"].loc[m_r4_fut_1100, "hi80_kn"]),
        },
    }

    # 4-season breakdown on R4 (08-20h matched)
    seasonal_r4: dict[str, Any] = {}
    print("\n--- Breakdown 4-Stagioni su R4 (08-20h Blind 2026) ---")
    for seas in cfg.SEASON_ORDER:
        ms = m_r4_v61h & (h26_day["season"].values == seas)
        if not ms.any():
            continue
        sub = h26_day[ms]
        seasonal_r4[seas] = {
            "n": int(len(sub)),
            "icon_eu": compute_wind_metrics(sub["ws_obs_mean"], sub["ws10_vada_nwp"], sub["wd_obs_vec"], sub["wd10_vada_nwp"], sub["wg_obs_max"], sub["wg10_vada_nwp"]),
            "icon_2i": compute_wind_metrics(sub["ws_obs_mean"], sub["ws_icon2i"], sub["wd_obs_vec"], sub["wd_icon2i"], sub["wg_obs_max"], sub["wg_icon2i"]),
            "arome_25": compute_wind_metrics(sub["ws_obs_mean"], sub["ws_ar25"], sub["wd_obs_vec"], sub["wd_ar25"], sub["wg_obs_max"], sub["wg_ar25"]),
            "unified_v61_T0830": compute_wind_metrics(sub["ws_obs_mean"], sub["v61_ws_0830"]),
            "r4_T2200": compute_wind_metrics(sub["ws_obs_mean"], r4_preds["T_2200"].loc[sub.index, "ws_kn"], sub["wd_obs_vec"], r4_preds["T_2200"].loc[sub.index, "wd_deg"], sub["wg_obs_max"], r4_preds["T_2200"].loc[sub.index, "wg_kn"]),
            "r4_T0830": compute_wind_metrics(sub["ws_obs_mean"], sub["r4_ws_0830"], sub["wd_obs_vec"], sub["r4_wd_0830"], sub["wg_obs_max"], sub["r4_wg_0830"]),
        }
        print(
            f"  {seas} (n={len(sub):3d}) | AR25={seasonal_r4[seas]['arome_25']['ws_mae_kn']:.2f} "
            f"ICON2I={seasonal_r4[seas]['icon_2i']['ws_mae_kn']:.2f} "
            f"v6.1={seasonal_r4[seas]['unified_v61_T0830']['ws_mae_kn']:.2f} -> "
            f"R4_T2200={seasonal_r4[seas]['r4_T2200']['ws_mae_kn']:.2f} | "
            f"R4_T0830={seasonal_r4[seas]['r4_T0830']['ws_mae_kn']:.2f} kn (WD {seasonal_r4[seas]['r4_T0830']['wd_mae_deg']:.1f} vs AR25 {seasonal_r4[seas]['arome_25']['wd_mae_deg']:.1f} deg)"
        )

    # Rotation/Onset timing on R5 -> R4 transitions
    onset_timing = {
        "icon_eu": evaluate_r5_to_r4_onset_timing(h26_day, "ws10_vada_nwp", "wd10_vada_nwp"),
        "icon_2i": evaluate_r5_to_r4_onset_timing(h26_day, "ws_icon2i", "wd_icon2i"),
        "arome_25": evaluate_r5_to_r4_onset_timing(h26_day, "ws_ar25", "wd_ar25"),
        "r4_T0830": evaluate_r5_to_r4_onset_timing(h26_day, "r4_ws_0830", "r4_wd_0830"),
    }
    print("\n--- Timing Onset Transizioni R5 -> R4 (Blind 2026) ---")
    for k, v in onset_timing.items():
        print(f"  {k:12s}: {v}")

    # ------------------------------------------------------------------
    # 7. ZERO-REGRESSION AUDIT SU R1 (GEMINI.md: 16 Giugno 2026 + 8 Campioni)
    # ------------------------------------------------------------------
    print("\n" + "=" * 98)
    print("VERIFICA ZERO REGRESSIONE SU R1 (GEMINI.md: 16 GIORNATE GIUGNO 2026 + 8 CAMPIONI)")
    print("=" * 98)

    june16_dates = [d for d, _ in cfg.JUNE_2026_MAESTRALE_16]
    j16_sub = h26_day[h26_day["date"].isin(june16_dates) & h26_day["hour"].isin(cfg.V61_MATCH_HOURS) & h26_day["v61_ws_0830"].notna()].copy()
    j16_pm = j16_sub[j16_sub["hour"].between(12, 19)]
    j16_r1 = j16_sub[j16_sub["regime_1h_smooth"] == "R1"]

    # Primary T06 isolation check: official Layer 0 T03 windows_3h weight w_specialist_R4 over Unified v6.1
    j16_v61_all = compute_wind_metrics(j16_sub["ws_obs_mean"], j16_sub["v61_ws_0830"])
    j16_inc3_all = compute_wind_metrics(j16_sub["ws_obs_mean"], j16_sub["blend_inc_3h_v61_r4_ws_0830"])
    j16_inc1_all = compute_wind_metrics(j16_sub["ws_obs_mean"], j16_sub["blend_inc_v61_r4_ws_0830"])
    j16_proxy_all = compute_wind_metrics(j16_sub["ws_obs_mean"], j16_sub["blend_l0_ws_0830"])

    j16_v61_pm = compute_wind_metrics(j16_pm["ws_obs_mean"], j16_pm["v61_ws_0830"])
    j16_inc3_pm = compute_wind_metrics(j16_pm["ws_obs_mean"], j16_pm["blend_inc_3h_v61_r4_ws_0830"])
    j16_inc1_pm = compute_wind_metrics(j16_pm["ws_obs_mean"], j16_pm["blend_inc_v61_r4_ws_0830"])
    j16_proxy_pm = compute_wind_metrics(j16_pm["ws_obs_mean"], j16_pm["blend_l0_ws_0830"])

    j16_v61_r1 = compute_wind_metrics(j16_r1["ws_obs_mean"], j16_r1["v61_ws_0830"])
    j16_inc3_r1 = compute_wind_metrics(j16_r1["ws_obs_mean"], j16_r1["blend_inc_3h_v61_r4_ws_0830"])
    j16_inc1_r1 = compute_wind_metrics(j16_r1["ws_obs_mean"], j16_r1["blend_inc_v61_r4_ws_0830"])
    j16_proxy_r1 = compute_wind_metrics(j16_r1["ws_obs_mean"], j16_r1["blend_l0_ws_0830"])

    max_wr4_j16_r1_3h = float(j16_r1["l0_w_r4_3h"].max()) if len(j16_r1) else 0.0
    max_wr4_j16_pm_3h = float(j16_pm["l0_w_r4_3h"].max()) if len(j16_pm) else 0.0
    max_diff_j16_r1_3h = float(np.max(np.abs(j16_r1["blend_inc_3h_v61_r4_ws_0830"].values - j16_r1["v61_ws_0830"].values))) if len(j16_r1) else 0.0

    print(f"  16 gg Giugno 2026 (08-20h, n={len(j16_sub)}): v6.1={j16_v61_all['ws_mae_kn']:.4f} | Inc_3h={j16_inc3_all['ws_mae_kn']:.4f} ({j16_inc3_all['ws_mae_kn']-j16_v61_all['ws_mae_kn']:+.4f}) | Inc_1h={j16_inc1_all['ws_mae_kn']:.4f} ({j16_inc1_all['ws_mae_kn']-j16_v61_all['ws_mae_kn']:+.4f}) | L0_proxy={j16_proxy_all['ws_mae_kn']:.4f}")
    print(f"  16 gg Giugno 2026 (PM 12-19h, n={len(j16_pm)}): v6.1={j16_v61_pm['ws_mae_kn']:.4f} | Inc_3h={j16_inc3_pm['ws_mae_kn']:.4f} ({j16_inc3_pm['ws_mae_kn']-j16_v61_pm['ws_mae_kn']:+.4f}, max w_R4_3h={max_wr4_j16_pm_3h:.4f})")
    print(f"  16 gg Giugno 2026 (ore R1, n={len(j16_r1)}): v6.1={j16_v61_r1['ws_mae_kn']:.4f} | Inc_3h={j16_inc3_r1['ws_mae_kn']:.4f} ({j16_inc3_r1['ws_mae_kn']-j16_v61_r1['ws_mae_kn']:+.4f}, max w_R4_3h={max_wr4_j16_r1_3h:.4f}, max |diff|={max_diff_j16_r1_3h:.4f} kn)")

    # All 2026 R1 daytime hours & All 2026 4-Season daytime hours
    r1_all26 = h26_day[(h26_day["regime_1h_smooth"] == "R1") & h26_day["hour"].isin(cfg.V61_MATCH_HOURS) & h26_day["v61_ws_0830"].notna()]
    r1_26_v61 = compute_wind_metrics(r1_all26["ws_obs_mean"], r1_all26["v61_ws_0830"])
    r1_26_inc3 = compute_wind_metrics(r1_all26["ws_obs_mean"], r1_all26["blend_inc_3h_v61_r4_ws_0830"])
    r1_26_inc1 = compute_wind_metrics(r1_all26["ws_obs_mean"], r1_all26["blend_inc_v61_r4_ws_0830"])
    print(f"  Tutte le ore R1 2026 (08-20h, n={len(r1_all26)}): v6.1={r1_26_v61['ws_mae_kn']:.4f} | Inc_3h={r1_26_inc3['ws_mae_kn']:.4f} ({r1_26_inc3['ws_mae_kn']-r1_26_v61['ws_mae_kn']:+.4f}) | Inc_1h={r1_26_inc1['ws_mae_kn']:.4f} ({r1_26_inc1['ws_mae_kn']-r1_26_v61['ws_mae_kn']:+.4f})")

    all26_v61_sub = h26_day[h26_day["hour"].isin(cfg.V61_MATCH_HOURS) & h26_day["v61_ws_0830"].notna()]
    all26_v61 = compute_wind_metrics(all26_v61_sub["ws_obs_mean"], all26_v61_sub["v61_ws_0830"])
    all26_inc3 = compute_wind_metrics(all26_v61_sub["ws_obs_mean"], all26_v61_sub["blend_inc_3h_v61_r4_ws_0830"])
    all26_inc1 = compute_wind_metrics(all26_v61_sub["ws_obs_mean"], all26_v61_sub["blend_inc_v61_r4_ws_0830"])
    print(f"  Tutte le ore 2026 4-Stagioni (08-20h, n={len(all26_v61_sub)}): v6.1={all26_v61['ws_mae_kn']:.4f} | Inc_3h={all26_inc3['ws_mae_kn']:.4f} ({all26_inc3['ws_mae_kn']-all26_v61['ws_mae_kn']:+.4f}) | Inc_1h={all26_inc1['ws_mae_kn']:.4f} ({all26_inc1['ws_mae_kn']-all26_v61['ws_mae_kn']:+.4f})")

    # 8 Sample Days audit (isolated T06 Inc_3h + 1h + R1-only exact check)
    sample8_audit = []
    print("\n  Audit 8 Giorni Campione (GEMINI.md — Inc_3h ufficiale Layer 0 w_R4 vs v6.1):")
    for d in cfg.SAMPLE_DAYS_8:
        g = h26_day[(h26_day["date"] == d) & h26_day["hour"].isin(cfg.V61_MATCH_HOURS) & h26_day["v61_ws_0830"].notna()]
        if g.empty:
            continue
        m_v = compute_wind_metrics(g["ws_obs_mean"], g["v61_ws_0830"])
        m_i3 = compute_wind_metrics(g["ws_obs_mean"], g["blend_inc_3h_v61_r4_ws_0830"])
        m_i1 = compute_wind_metrics(g["ws_obs_mean"], g["blend_inc_v61_r4_ws_0830"])
        g_r1 = g[g["regime_1h_smooth"] == "R1"]
        max_w_r4_r1 = float(g_r1["l0_w_r4_3h"].max()) if len(g_r1) else 0.0
        rec = {
            "date": d,
            "n_h": len(g),
            "route_v61": bool(g["l0_route_v61_day"].iloc[0]),
            "max_w_r4_3h": round(float(g["l0_w_r4_3h"].max()), 4),
            "max_w_r4_1h": round(float(g["l0_w_r4_1h"].max()), 4),
            "max_w_r4_3h_on_r1": round(max_w_r4_r1, 4),
            "v61_mae_kn": m_v["ws_mae_kn"],
            "inc3h_mae_kn": m_i3["ws_mae_kn"],
            "inc1h_mae_kn": m_i1["ws_mae_kn"],
            "delta_inc3h_kn": round(m_i3["ws_mae_kn"] - m_v["ws_mae_kn"], 4),
            "delta_inc1h_kn": round(m_i1["ws_mae_kn"] - m_v["ws_mae_kn"], 4),
        }
        sample8_audit.append(rec)
        print(f"    {d} | route_v61={int(rec['route_v61'])} | max_w_R4(3h/1h)={rec['max_w_r4_3h']:.4f}/{rec['max_w_r4_1h']:.4f} | v6.1={rec['v61_mae_kn']:.3f} vs Inc_3h={rec['inc3h_mae_kn']:.3f} (delta={rec['delta_inc3h_kn']:+.4f} kn)")

    zero_regression_audit = {
        "evaluation_mode": "isolated_t06_layer0_windows3h_w_specialist_R4_over_v61",
        "june16_all_08_20": {
            "v61": j16_v61_all,
            "layer0_inc_3h_r4": j16_inc3_all,
            "layer0_inc_1h_r4": j16_inc1_all,
            "layer0_multi_regime_proxy_note_t05_missing": j16_proxy_all,
            "delta_inc3h_kn": round(j16_inc3_all["ws_mae_kn"] - j16_v61_all["ws_mae_kn"], 4),
            "delta_inc1h_kn": round(j16_inc1_all["ws_mae_kn"] - j16_v61_all["ws_mae_kn"], 4),
        },
        "june16_pm_12_19": {
            "v61": j16_v61_pm,
            "layer0_inc_3h_r4": j16_inc3_pm,
            "layer0_inc_1h_r4": j16_inc1_pm,
            "layer0_multi_regime_proxy_note_t05_missing": j16_proxy_pm,
            "max_w_r4_3h": round(max_wr4_j16_pm_3h, 4),
            "delta_inc3h_kn": round(j16_inc3_pm["ws_mae_kn"] - j16_v61_pm["ws_mae_kn"], 4),
        },
        "june16_r1_hours": {
            "v61": j16_v61_r1,
            "layer0_inc_3h_r4": j16_inc3_r1,
            "layer0_inc_1h_r4": j16_inc1_r1,
            "layer0_multi_regime_proxy_note_t05_missing": j16_proxy_r1,
            "max_w_r4_3h": round(max_wr4_j16_r1_3h, 4),
            "max_abs_diff_3h_kn": round(max_diff_j16_r1_3h, 4),
            "delta_inc3h_kn": round(j16_inc3_r1["ws_mae_kn"] - j16_v61_r1["ws_mae_kn"], 4),
        },
        "all_2026_r1_hours": {
            "v61": r1_26_v61,
            "layer0_inc_3h_r4": r1_26_inc3,
            "layer0_inc_1h_r4": r1_26_inc1,
            "mean_w_r4_3h": round(float(r1_all26["l0_w_r4_3h"].mean()), 4),
            "delta_inc3h_kn": round(r1_26_inc3["ws_mae_kn"] - r1_26_v61["ws_mae_kn"], 4),
        },
        "all_2026_4season_08_20": {
            "v61": all26_v61,
            "layer0_inc_3h_r4": all26_inc3,
            "layer0_inc_1h_r4": all26_inc1,
            "delta_inc3h_kn": round(all26_inc3["ws_mae_kn"] - all26_v61["ws_mae_kn"], 4),
            "delta_inc1h_kn": round(all26_inc1["ws_mae_kn"] - all26_v61["ws_mae_kn"], 4),
        },
        "sample_days_8": sample8_audit,
        "zero_regression_pass": bool(
            (j16_inc3_r1["ws_mae_kn"] <= j16_v61_r1["ws_mae_kn"] + 1e-4)
            and (j16_inc3_pm["ws_mae_kn"] <= j16_v61_pm["ws_mae_kn"] + 1e-4)
            and (j16_inc3_all["ws_mae_kn"] <= j16_v61_all["ws_mae_kn"] + 1e-4)
            and (r1_26_inc3["ws_mae_kn"] <= r1_26_v61["ws_mae_kn"] + 1e-4)
            and all(r["delta_inc3h_kn"] <= 1e-4 for r in sample8_audit if r["route_v61"])
            and all(r["max_w_r4_3h_on_r1"] <= 0.01 for r in sample8_audit if r["route_v61"])
        ),
    }

    # ------------------------------------------------------------------
    # 8. Profiling Risorse (Cloud Run `1Gi` RAM) & Schema API Esempio
    # ------------------------------------------------------------------
    print("\n[BLIND 2026 3/4] Profiling RAM & latency + exporting T03-compatible JSON payloads...", flush=True)
    # Pick 3 iconic blind 2026 R4 days: (1) pure dry/steady R4, (2) prefrontal R4->R2, (3) R5->R4 transition
    r4_day_stats = h26_day.groupby("date").agg(
        n_r4=("is_r4_hour", "sum"),
        n_pref=("is_r4_prefrontal", "sum"),
        n_r54=("is_trans_r5_to_r4", "sum"),
        ws_max=("ws_obs_mean", "max"),
    ).reset_index()
    dry_cands = r4_day_stats[(r4_day_stats["n_r4"] >= 6) & (r4_day_stats["n_pref"] == 0)].sort_values("ws_max", ascending=False)
    pref_cands = r4_day_stats[(r4_day_stats["n_r4"] >= 4) & (r4_day_stats["n_pref"] >= 2)].sort_values("ws_max", ascending=False)
    tr54_cands = r4_day_stats[(r4_day_stats["n_r4"] >= 4) & (r4_day_stats["n_r54"] >= 2)].sort_values("n_r4", ascending=False)

    example_specs = []
    if not dry_cands.empty:
        example_specs.append((str(dry_cands["date"].iloc[0]), "R4_dry_steady sostenuto"))
    if not pref_cands.empty:
        example_specs.append((str(pref_cands["date"].iloc[0]), "R4_prefrontal -> R2"))
    if not tr54_cands.empty:
        d_tr = str(tr54_cands["date"].iloc[0])
        if d_tr not in [x[0] for x in example_specs]:
            example_specs.append((d_tr, "Transizione R5 -> R4"))

    api_examples: dict[str, Any] = {}
    sample_r4_days_plot = []
    for d_ex, lbl_ex in example_specs:
        hd = h26_all[h26_all["date"] == d_ex].copy()
        sd = s26[s26["date"] == d_ex].copy()
        wd_t03 = win3h_ctx[win3h_ctx["date"] == d_ex].copy()
        hd_t03 = hourly_t03[hourly_t03["date"] == d_ex].copy()
        sd_t03 = sent_t03[sent_t03["date"] == d_ex].copy()
        l0_pay = router.run_day_inference(d_ex, wd_t03, hd_t03, sd_t03, checkpoint_id="T_0830")
        r4_pay = sp.predict_day(d_ex, hd, sd, checkpoint_id="T_0830", layer0_payload=l0_pay)
        api_examples[d_ex] = {
            "case_label": lbl_ex,
            "specialist_r4": r4_pay,
            "layer0_day_decision": l0_pay["day_decision"],
        }
        g_plot = h26_day[(h26_day["date"] == d_ex) & h26_day["hour"].isin(cfg.V61_MATCH_HOURS)].sort_values("hour")
        sample_r4_days_plot.append((d_ex, lbl_ex, g_plot))

    with open(cfg.SAMPLE_API_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(api_examples, f, indent=2)

    # Measure cold load RAM + inference latency over 30 runs
    d_prof = example_specs[0][0] if example_specs else dates_26[0]
    hd_prof = h26_all[h26_all["date"] == d_prof].copy()
    sd_prof = s26[s26["date"] == d_prof].copy()

    tracemalloc.start()
    t_ld0 = time.perf_counter()
    sp_fresh = r4s.R4SciroccoSpecialist.load(cfg.ARTIFACT_PATH)
    load_ms = (time.perf_counter() - t_ld0) * 1000.0
    cur_ld, pk_ld = tracemalloc.get_traced_memory()

    latencies = []
    for _ in range(30):
        t_s = time.perf_counter()
        _ = sp_fresh.predict_day(d_prof, hd_prof, sd_prof, checkpoint_id="T_0830")
        latencies.append((time.perf_counter() - t_s) * 1000.0)
    cur_inf, pk_inf = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_mb = None
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_mb = round(int(line.split()[1]) / 1024.0, 1)
                    break
    except Exception:
        pass

    resource_profile = {
        "artifact_size_mb": round(art_size_mb, 2),
        "cold_load_ms": round(load_ms, 1),
        "load_heap_current_mb": round(cur_ld / (1024 * 1024), 2),
        "inference_heap_peak_mb": round(pk_inf / (1024 * 1024), 2),
        "process_rss_mb": rss_mb,
        "single_day_latency_mean_ms": round(float(np.mean(latencies)), 1),
        "single_day_latency_p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "cloud_run_1gi_budget_ok": bool(art_size_mb < 10.0 and (pk_inf / (1024 * 1024)) < 100.0),
    }
    print(f"  Resources: artifact={resource_profile['artifact_size_mb']} MB | "
          f"heap_peak={resource_profile['inference_heap_peak_mb']} MB | "
          f"RSS={resource_profile['process_rss_mb']} MB | "
          f"latency={resource_profile['single_day_latency_mean_ms']} ms (p95={resource_profile['single_day_latency_p95_ms']} ms)", flush=True)

    # ------------------------------------------------------------------
    # 9. Gate Evaluation (`Benchmark Unico 4-Stagioni` di `docs/TASKS.md`)
    # ------------------------------------------------------------------
    m_main = slices_res["R4_v61_matched_08_20"]
    best_raw_ws_mae = min(
        m_main["icon_eu"]["ws_mae_kn"],
        m_main["icon_2i"]["ws_mae_kn"],
        m_main["arome_25"]["ws_mae_kn"],
        m_main["nwp_raw_mean"]["ws_mae_kn"],
    )
    best_raw_wd_mae = min(
        m_main["icon_eu"]["wd_mae_deg"],
        m_main["icon_2i"]["wd_mae_deg"],
        m_main["arome_25"]["wd_mae_deg"],
        m_main["nwp_raw_mean"]["wd_mae_deg"],
    )
    best_raw_wg_mae = min(
        m_main["icon_eu"]["wg_mae_kn"],
        m_main["icon_2i"]["wg_mae_kn"],
        m_main["arome_25"]["wg_mae_kn"],
        m_main["nwp_raw_mean"]["wg_mae_kn"],
    )
    v61_ws_mae = m_main["unified_v61_T_0830"]["ws_mae_kn"]
    r4_0830_ws_mae = m_main["r4_T0830"]["ws_mae_kn"]
    r4_2200_ws_mae = m_main["r4_T2200"]["ws_mae_kn"]
    r4_0830_wd_mae = m_main["r4_T0830"]["wd_mae_deg"]
    r4_0830_wg_mae = m_main["r4_T0830"]["wg_mae_kn"]
    cov50 = m_main["r4_T0830"]["cov50_pct"]
    cov80 = m_main["r4_T0830"]["cov80_pct"]

    gate_checks = {
        "beats_all_raw_nwp_ws_T2200": bool(r4_2200_ws_mae < best_raw_ws_mae),
        "beats_all_raw_nwp_ws_T0830": bool(r4_0830_ws_mae < best_raw_ws_mae),
        "beats_unified_v61_ws_T0830": bool(r4_0830_ws_mae < v61_ws_mae),
        "beats_all_raw_nwp_wd_T0830": bool(r4_0830_wd_mae < best_raw_wd_mae),
        "beats_all_raw_nwp_wg_T0830": bool(r4_0830_wg_mae < best_raw_wg_mae),
        "conformal_50_calibrated_42_58": bool(42.0 <= cov50 <= 58.0),
        "conformal_80_calibrated_72_88": bool(72.0 <= cov80 <= 88.0),
        "zero_regression_r1_pass": zero_regression_audit["zero_regression_pass"],
        "cloud_run_1gi_budget_ok": resource_profile["cloud_run_1gi_budget_ok"],
        "summary_numbers": {
            "best_raw_nwp_ws_mae_kn": best_raw_ws_mae,
            "unified_v61_T0830_ws_mae_kn": v61_ws_mae,
            "r4_T2200_ws_mae_kn": r4_2200_ws_mae,
            "r4_T0830_ws_mae_kn": r4_0830_ws_mae,
            "r4_NOW1H_ws_mae_kn": m_main["r4_NOW_1H"]["ws_mae_kn"],
            "best_raw_nwp_wd_mae_deg": best_raw_wd_mae,
            "r4_T0830_wd_mae_deg": r4_0830_wd_mae,
            "best_raw_nwp_wg_mae_kn": best_raw_wg_mae,
            "r4_T0830_wg_mae_kn": r4_0830_wg_mae,
            "cov50_pct": cov50,
            "cov80_pct": cov80,
        },
    }
    gate_checks["PROMOTION_GATE_PASS"] = all(
        v for k, v in gate_checks.items() if isinstance(v, bool)
    )

    print("\n" + "=" * 98)
    print(f"ESITO GATE PROMOZIONE T06: {'PASS' if gate_checks['PROMOTION_GATE_PASS'] else 'REVIEW_NEEDED'}")
    for k, v in gate_checks.items():
        if isinstance(v, bool):
            print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("=" * 98)

    # 10. Plot 4-panel chart & save summary JSON
    print("[BLIND 2026 4/4] Generating 4-panel diagnostic chart & saving summary JSON...", flush=True)
    plot_t06_diagnostic(
        r4_bench_tbl=m_main,
        seasonal_tbl=seasonal_r4,
        h26_r4_eval=h26_day[m_r4_v61h],
        sample_r4_days=sample_r4_days_plot,
        out_png=cfg.DIAGNOSTIC_PNG_PATH,
    )

    summary = {
        "task": "T06 — Specialista R4 (Scirocco / Ostro, SE-S)",
        "timezone": cfg.TZ_SOLARE_STR,
        "train_period": "2025-01-01..2025-12-31",
        "test_period_blind": "2026-01-01..2026-12-31",
        "train_2025_oof": oof_diag,
        "blind_2026_slices": slices_res,
        "blind_2026_future_only_audit": future_only_audit,
        "blind_2026_seasonal_r4": seasonal_r4,
        "blind_2026_r5_to_r4_onset_timing": onset_timing,
        "zero_regression_r1_audit": zero_regression_audit,
        "resource_profile": resource_profile,
        "promotion_gate": gate_checks,
        "example_api_dates": [x[0] for x in example_specs],
    }
    with open(cfg.SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved {cfg.SUMMARY_JSON_PATH}, {cfg.SAMPLE_API_JSON_PATH}, {cfg.DIAGNOSTIC_PNG_PATH}", flush=True)


if __name__ == "__main__":
    main()

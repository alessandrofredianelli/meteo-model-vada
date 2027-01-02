"""
Validazione Rigorosa Blind 2026 — Specialista R5 (Grecale / Tramontana Sinottica, T07)
======================================================================================
Addestra `SpecialistR5Grecale` esclusivamente sul 2025 (zero leakage) ed esegue la
validazione completa sul 2026 blind secondo il Gate `Benchmark Unico 4-Stagioni` (`docs/TASKS.md`):
  1. Confronto diretto NWP grezzi (`ICON-EU`, `AROME 2.5`, `ICON-2I`, `NWP Mean`) vs
     `Unified v6.1` standalone (eseguito in sola lettura con i reali input Open-Meteo + Vada 15m)
     vs **Specialista R5** (`T_2200`, `T_0700`, `T_0830`, `T_1100`, `LIVE_1H`, `OUTAGE`, `ICON-EU only`).
  2. Stratificazione obbligatoria:
     - `R5_synoptic_aut_inv` (Autunno-Inverno SON+DJF — target primario!)
     - `R5_router_active` (ore/finestre dove Layer 0 T03 assegna `w_specialist_R5 > 0`, fuori gate v6.1)
     - `R5_strong_apennine` (vento forte di caduta appenninica: ws>=12 kn o wg>=20 kn o dP>=2.5 hPa)
     - `R5_prim_est` (Primavera-Estate MAM+JJA — confronto diretto con v6.1)
     - `R5_all` (tutte le ore diurne R5 06-20h + aggregato blocchi 3h)
  3. Metriche obbligatorie: `MAE vento (kn)`, `RMSE`, `Bias`, `MAE direzione (deg)`,
     `MAE raffiche (kn)`, `MAE gust spread (kn)`, copertura bande conformal `50%` / `80%`.
  4. Verifica ZERO REGRESSIONE su `R1`, sulle 16 giornate Maestrale Giugno 2026, sugli 8 giorni
     campione (`GEMINI.md`), e sulle biforcazioni (`08/05`, `22/04`, `03/07`).
  5. Profiling RAM/latenza (budget Cloud Run `1Gi`), export `.joblib` + schema JSON compatibile T03,
     e cruscotto diagnostico 4 pannelli (`output/t07_r5_validation_2026.png`).
"""
from __future__ import annotations

import os
import sys
import json
import time
import tracemalloc
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import r5_config as r5cfg
import data_pipeline as dp
import model as r5mod

if r5cfg.SYNOPTIC_BRAIN_DIR not in sys.path:
    sys.path.insert(0, r5cfg.SYNOPTIC_BRAIN_DIR)
import config as t02_cfg
import features_and_regimes as far
import router_config as t03_cfg
import central_brain_router as cbr
import routing_rules as rrules

CLOUD_RUN_DIR = os.path.join(r5cfg.BASE_DIR, "cloud_run_v61")
if CLOUD_RUN_DIR not in sys.path:
    sys.path.insert(0, CLOUD_RUN_DIR)
import inference_v61 as v61


def run_v61_standalone_2026(master_2026: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    """
    Execute frozen `cloud_run_v61/inference_v61.py` (READ-ONLY) on every 2026 day
    with REAL `openmeteo` (AROME 2.5 + ICON-2I from NWP CSV + late-2026 tail) and
    REAL `v15` (Vada LaMMA 15m observations) at:
      - T_2200 (-2.0h): Stage 2 strategic curve `med`, `h50`, `h80` (08..20h)
      - T_0830 (8.5h):  Stage 2 strategic curve `med`, `h50`, `h80` (08..20h)
      - LIVE_1H:        Stage 3 `+60m` causal nowcast (`v6_knots[2]`) on all R5 days (10..20h)
    Cached in `data_lake/v61_standalone_2026.parquet` (gitignored).
    """
    cache_p = os.path.join(r5cfg.DATA_LAKE_DIR, "v61_standalone_2026.parquet")
    if os.path.exists(cache_p) and not force:
        return pd.read_parquet(cache_p)

    nwp_csv = os.path.join(r5cfg.DATA_LAKE_DIR, "NWP_ICON2I_AROME_VADA.csv")
    nwp = pd.read_csv(nwp_csv)
    tail_p = os.path.join(r5cfg.DATA_LAKE_DIR, "nwp_vada_tail_20261021_20261231.parquet")
    if os.path.exists(tail_p):
        tdf = pd.read_parquet(tail_p)
        nwp = pd.concat([nwp, tdf], ignore_index=True).drop_duplicates("time_solare").sort_values("time_solare")
    nwp["dt"] = pd.to_datetime(nwp["time_solare"])
    nwp = nwp[nwp["dt"].dt.year == 2026].copy()
    nwp["date"] = nwp["dt"].dt.strftime("%Y-%m-%d")
    nwp_by_date = {d: g for d, g in nwp.groupby("date")}

    obs_15m = far.load_vada_obs_15m()
    obs_15m = obs_15m[obs_15m["dt"].dt.year == 2026].copy()
    obs_15m["date"] = obs_15m["dt"].dt.strftime("%Y-%m-%d")
    obs_by_date = {d: g for d, g in obs_15m.groupby("date")}

    art = v61.load_artifacts()
    hours_curve = art["hours_curve"]  # 8..20
    c50_60m = float(art["stage3"][60]["c50"])
    c80_60m = float(art["stage3"][60]["c80"])

    r5_h_map: dict[str, set[int]] = {}
    for _, r in master_2026.loc[(master_2026["regime"] == "R5") & (master_2026["hour"].between(10, 20)), ["date", "hour"]].iterrows():
        r5_h_map.setdefault(str(r["date"]), set()).add(int(r["hour"]))
    target_dates = sorted(master_2026["date"].unique())
    rows = []

    for d in target_dates:
        sub_n = nwp_by_date.get(d)
        if sub_n is None or len(sub_n) < 15:
            continue
        om_h = {"time": sub_n["time_solare"].tolist()}
        for c in sub_n.columns:
            if c not in ("time_solare", "dt", "date"):
                om_h[c] = [None if pd.isna(v) else float(v) for v in sub_n[c].tolist()]

        sub_o = obs_by_date.get(d, pd.DataFrame())
        idx_q = pd.date_range(f"{d} 06:00:00", f"{d} 20:00:00", freq="15min")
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

        # Key MUST be "openmeteo" (verified in cloud_run_v61/inference_v61.py line 236!)
        day_doc = {"date": d, "openmeteo": om_h, "meteohub": {}, "v15": v15, "sir": {}}
        r_2200 = v61.run_live_inference(d, day_doc, -2.0)
        r_0830 = v61.run_live_inference(d, day_doc, 8.5)

        # Stage 3 causal +60m nowcast only on actual R5 daytime hours (10..20h)
        live60_by_h: dict[int, float] = {}
        r5_hrs = r5_h_map.get(d)
        if r5_hrs and not sub_o.empty:
            for th in sorted(r5_hrs):
                res_t = v61.run_live_inference(d, day_doc, float(th - 1))
                vk = res_t.get("v6_knots")
                if vk is not None and len(vk) > 2 and vk[2] is not None:
                    live60_by_h[th] = float(vk[2])

        for hi, hr in enumerate(hours_curve):
            ts = pd.Timestamp(f"{d} {hr:02d}:00:00")
            rows.append({
                "time_solare": ts,
                "v61_ws_2200": r_2200["med"][hi],
                "v61_h50_2200": r_2200["h50"][hi],
                "v61_h80_2200": r_2200["h80"][hi],
                "v61_ws_0830": r_0830["med"][hi],
                "v61_h50_0830": r_0830["h50"][hi],
                "v61_h80_0830": r_0830["h80"][hi],
                "v61_ws_live1h": live60_by_h.get(hr, np.nan),
                "v61_h50_live1h": c50_60m if hr in live60_by_h else np.nan,
                "v61_h80_live1h": c80_60m if hr in live60_by_h else np.nan,
            })

    out_df = pd.DataFrame(rows)
    out_df.to_parquet(cache_p, index=False)
    return out_df


def compute_layer0_routing_2026(master_2026: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run frozen T03 Layer 0 Router (`central_brain_layer0_v1.joblib`) across all 2026 days at T_0830
    (vectorized batch call, mathematically identical to `run_day_inference` at `T_0830`) to obtain
    exact `route_unified_v61`, `w_unified_v61`, `w_specialist_R5`, and `active_engine` for every
    3h window and daytime hour (`06..20h`).
    """
    router = cbr.CentralBrainRouter.load(t03_cfg.ARTIFACT_PATH)
    win3h = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    hourly = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    sent_t03 = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "sentinels_causal_2025_2026.parquet"))

    win3h_ctx = cbr.enrich_windows_3h_context(win3h)
    hourly_ctx = cbr.enrich_hourly_context(hourly, win3h_ctx)

    w26 = win3h_ctx[win3h_ctx["year"] == 2026].sort_values(["date", "block_id"]).reset_index(drop=True)
    h26_all = hourly_ctx[hourly_ctx["year"] == 2026].sort_values(["date", "hour"]).reset_index(drop=True)
    h26_day = h26_all[h26_all["hour"].isin(t03_cfg.ROLLING_1H_HOURS)].reset_index(drop=True)
    s26 = sent_t03[sent_t03["dt"].dt.year == 2026].copy()

    # Batch inference at T_0830 (cutoff_h = 8.5)
    p3 = router.predict_causal_3h(w26, s26, h26_all, cutoff_h=8.5)
    p1 = router.predict_hourly_1h(w26, h26_day, s26, cutoff_h=8.5, rolling_live=False)
    for k, c in enumerate(router.classes):
        w26[f"P_{c}"] = p3[:, k]
        h26_day[f"P_{c}"] = p1[:, k]

    # Causal Safety Override at <= 08:30 per day
    import safety_override as so_mod
    s_cut = s26[s26["hour_float"] <= 8.5 + 1e-6].sort_values(["date", "hour_float"]).groupby("date", as_index=False).last()
    so_by_d: dict[str, dict[str, Any]] = {}
    for _, srow in s_cut.iterrows():
        d = str(srow["date"])
        so_by_d[d] = so_mod.evaluate_safety_override(srow.to_dict(), month=int(d[5:7]), thr=router.so_thr)

    w_by_d = {d: g for d, g in w26.groupby("date")}
    h_by_d = {d: g for d, g in h26_day.groupby("date")}

    hr_rows = []
    day_rows = []
    for d in sorted(w_by_d.keys()):
        wg = w_by_d[d]
        hg = h_by_d[d]
        month = int(wg["month"].iloc[0])
        max_dt = float(wg["day_max_dT_land_sea"].iloc[0])
        thermal = rrules.is_thermal_day(month, max_dt)
        so_live = so_by_d.get(d, {"active": False, "severity": "NONE", "triggers": []})

        win_probs = {str(r["block_code"]): {c: float(r[f"P_{c}"]) for c in router.classes} for _, r in wg.iterrows()}
        dd = rrules.compute_day_routing_gate(win_probs, month=month, max_day_dt_land_sea=max_dt, safety_override_day=so_live, thr=router.routing_thr)

        w_map = {}
        max_w_r5 = 0.0
        for _, r in wg.iterrows():
            bid = int(r["block_id"])
            if bid not in t03_cfg.DAYTIME_BLOCKS:
                continue
            bc = str(r["block_code"])
            apply_so = so_live if (so_live["active"] and (bid * 3.0 + 3.0) >= 8.5) else None
            rt = rrules.compute_window_routing_weights(
                win_probs[bc], thermal_day=thermal, route_v61_day=dd["route_unified_v61"],
                safety_override=apply_so, thr=router.routing_thr,
            )
            w_map[bc] = rt
            max_w_r5 = max(max_w_r5, float(rt["weights"]["specialist_R5"]))

        day_rows.append({
            "date": d,
            "is_thermal_day": dd["is_thermal_day"],
            "route_unified_v61": dd["route_unified_v61"],
            "front_tracker_on": dd["front_tracker_on"],
            "max_w_specialist_R5": max_w_r5,
            "max_p_r5_w2_w3": dd["metrics"]["max_p_r5_w2_w3"],
        })
        for _, r in hg.iterrows():
            hr = int(r["hour"])
            blk = f"W{hr // 3}"
            wobj = w_map.get(blk, {})
            wts = wobj.get("weights", {})
            probs_h = {c: float(r[f"P_{c}"]) for c in router.classes}
            dom_h = max(router.classes, key=lambda c: probs_h[c])
            hr_rows.append({
                "time_solare": pd.Timestamp(f"{d} {hr:02d}:00:00"),
                "l0_route_v61": dd["route_unified_v61"],
                "l0_is_thermal": dd["is_thermal_day"],
                "l0_front_on": dd["front_tracker_on"],
                "l0_dom_regime": dom_h,
                "l0_active_engine": wobj.get("active_engine", ""),
                "l0_w_v61": float(wts.get("unified_v61", 0.0)),
                "l0_w_r5": float(wts.get("specialist_R5", 0.0)),
                "l0_w_r2": float(wts.get("front_specialist_R2", 0.0)),
            })

    return pd.DataFrame(hr_rows), pd.DataFrame(day_rows)


def _eval_df(
    df: pd.DataFrame,
    ws_col: str,
    wd_col: str | None = None,
    wg_col: str | None = None,
    gsp_col: str | None = None,
    ws_h50_col: str | None = None,
    ws_h80_col: str | None = None,
    wg_h50_col: str | None = None,
    wg_h80_col: str | None = None,
) -> dict[str, Any]:
    n = len(df)
    nan_arr = np.full(n, np.nan)
    return r5mod.compute_r5_regression_metrics(
        ws_true=df["ws_obs_mean"].values,
        ws_pred=df[ws_col].values,
        wd_true=df["wd_obs_vec"].values,
        wd_pred=df[wd_col].values if wd_col else nan_arr,
        wg_true=df["wg_obs_max"].values,
        wg_pred=df[wg_col].values if wg_col else nan_arr,
        gsp_true=df["gspread_obs"].values,
        gsp_pred=df[gsp_col].values if gsp_col else nan_arr,
        ws_hw50=df[ws_h50_col].values if ws_h50_col else None,
        ws_hw80=df[ws_h80_col].values if ws_h80_col else None,
        wg_hw50=df[wg_h50_col].values if wg_h50_col else None,
        wg_hw80=df[wg_h80_col].values if wg_h80_col else None,
    )


def plot_t07_diagnostic(
    strata_results: dict[str, dict[str, Any]],
    ev26: pd.DataFrame,
    strong_case_df: pd.DataFrame,
    strong_case_date: str,
    out_png: str,
):
    """Build 4-panel T07 blind 2026 diagnostic chart."""
    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 10.0, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6), dpi=140)

    # Panel A: Wind Speed MAE across R5 strata (Raw NWP vs Unified v6.1 vs Specialist R5)
    ax = axes[0, 0]
    strata_keys = [
        ("R5_synoptic_aut_inv", "R5 Aut-Inv\n(SON+DJF)"),
        ("R5_router_active", "R5 Router\n(w_R5 > 0)"),
        ("R5_strong_apennine", "R5 Forte\nAppennino"),
        ("R5_prim_est", "R5 Prim-Est\n(MAM+JJA)"),
        ("R5_all", "R5 Tutte\n(06-20h)"),
    ]
    models_plot = [
        ("ICON-EU", "#8c564b"),
        ("AROME25", "#ff7f0e"),
        ("ICON-2I", "#9467bd"),
        ("Unified_v61_T0830", "#7f7f7f"),
        ("Spec_R5_T2200", "#1f77b4"),
        ("Spec_R5_T0830", "#2ca02c"),
        ("Spec_R5_LIVE1H", "#111111"),
    ]
    x = np.arange(len(strata_keys))
    w = 0.115
    for j, (mk, col) in enumerate(models_plot):
        vals = [strata_results[sk][mk]["ws_mae_kn"] or 0.0 for sk, _ in strata_keys]
        lbl = mk.replace("Unified_v61_T0830", "Unified v6.1 (08:30)").replace("Spec_R5_", "Spec R5 ")
        ax.bar(x + (j - 3) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in strata_keys])
    ax.set_ylabel("MAE Vento Medio (kn) — Blind 2026")
    ax.set_title("A. MAE Vento R5 per Strato: NWP Grezzi vs Unified v6.1 vs Specialista R5")
    ax.legend(loc="upper right", fontsize=7.2, ncol=2, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Bias, Gust MAE & Direction MAE on Core R5 Autunno-Inverno
    ax = axes[0, 1]
    ai = strata_results["R5_synoptic_aut_inv"]
    comp_keys = ["ICON-EU", "AROME25", "ICON-2I", "NWP_Mean", "Spec_R5_T2200", "Spec_R5_T0830", "Spec_R5_LIVE1H"]
    comp_lbls = ["ICON-EU", "AROME25", "ICON-2I", "NWP Mean", "R5 T2200", "R5 T0830", "R5 LIVE1H"]
    y_pos = np.arange(len(comp_keys))
    ws_mae = [ai[k]["ws_mae_kn"] for k in comp_keys]
    wg_mae = [ai[k]["wg_mae_kn"] for k in comp_keys]
    gsp_mae = [ai[k]["gspread_mae_kn"] for k in comp_keys]
    h = 0.25
    ax.barh(y_pos - h, ws_mae, height=h, color="#1f77b4", label="MAE Vento (kn)")
    ax.barh(y_pos, wg_mae, height=h, color="#d62728", label="MAE Raffiche (kn)")
    ax.barh(y_pos + h, gsp_mae, height=h, color="#2ca02c", label="MAE Gust Spread (kn)")
    for i, k in enumerate(comp_keys):
        b = ai[k]["ws_bias_kn"]
        wd = ai[k]["wd_mae_deg"]
        ax.text(max(ws_mae[i], wg_mae[i]) + 0.12, y_pos[i], f"Bias {b:+.2f}kn | Dir {wd:.1f}deg", va="center", fontsize=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(comp_lbls)
    ax.invert_yaxis()
    ax.set_xlim(0, max(wg_mae) + 3.6)
    ax.set_xlabel("Errore Medio Assoluto (kn) — R5 Autunno-Inverno Blind 2026")
    ax.set_title("B. Vento, Raffiche, Gust Spread, Bias & Direzione (R5 Aut-Inv Blind 2026)")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Observed vs Predicted Wind & Gust Spread Scatter + Conformal Coverage on R5 Aut-Inv
    ax = axes[1, 0]
    m_ai = (ev26["regime"] == "R5") & (ev26["month"].isin(r5cfg.AUTUMN_WINTER_MONTHS)) & (ev26["hour"].between(6, 20))
    sub = ev26[m_ai]
    ax.scatter(sub["ws_obs_mean"], sub["ws10_vada_nwp"], s=14, alpha=0.35, color="#8c564b",
               label=f"ICON-EU grezzo (Bias {ai['ICON-EU']['ws_bias_kn']:+.2f} kn)")
    ax.scatter(sub["ws_obs_mean"], sub["r5_ws_0830"], s=18, alpha=0.65, color="#1f77b4",
               label=f"Spec R5 T_0830 (MAE {ai['Spec_R5_T0830']['ws_mae_kn']:.2f} kn, Bias {ai['Spec_R5_T0830']['ws_bias_kn']:+.2f})")
    ax.scatter(sub["ws_obs_mean"], sub["r5_ws_live1h"], s=14, alpha=0.55, color="#2ca02c", marker="^",
               label=f"Spec R5 LIVE_1H (MAE {ai['Spec_R5_LIVE1H']['ws_mae_kn']:.2f} kn, Cov80={ai['Spec_R5_LIVE1H']['ws_cov80_pct']}%)")
    lim = max(28.0, float(sub["ws_obs_mean"].max()) + 2.0)
    ax.plot([0, lim], [0, lim], "k--", lw=1.2, label="Diagonale 1:1")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Vento Osservato Vada 3950 (kn)")
    ax.set_ylabel("Vento Predetto (kn)")
    ax.set_title("C. Rimozione Bias Sistematico NWP su Grecale/Tramontana Aut-Inv 2026")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel D: Iconic Strong Winter/Autumn Apennine R5 Case Study with Conformal 50%/80% Bands
    ax = axes[1, 1]
    sc = strong_case_df.sort_values("hour")
    hrs = sc["hour"].values
    ax.fill_between(hrs, np.maximum(0, sc["r5_ws_0830"] - sc["r5_wsh80_0830"]), sc["r5_ws_0830"] + sc["r5_wsh80_0830"],
                    color="#1f77b4", alpha=0.16, label="Spec R5 Banda Conformal 80%")
    ax.fill_between(hrs, np.maximum(0, sc["r5_ws_0830"] - sc["r5_wsh50_0830"]), sc["r5_ws_0830"] + sc["r5_wsh50_0830"],
                    color="#1f77b4", alpha=0.30, label="Spec R5 Banda Conformal 50%")
    ax.plot(hrs, sc["ws_obs_mean"], "ko-", lw=2.3, ms=4.5, label="Vada Obs Vento Medio")
    ax.plot(hrs, sc["wg_obs_max"], "k^--", lw=1.4, ms=4.0, alpha=0.75, label="Vada Obs Raffiche Max")
    ax.plot(hrs, sc["r5_ws_0830"], color="#1f77b4", lw=2.2, label="Spec R5 T_0830 Vento")
    ax.plot(hrs, sc["r5_wg_0830"], color="#d62728", lw=1.8, ls="--", label="Spec R5 T_0830 Raffiche")
    ax.plot(hrs, sc["ws10_vada_nwp"], color="#8c564b", lw=1.4, ls=":", label="ICON-EU grezzo")
    ax.plot(hrs, sc["ws_ar25"], color="#ff7f0e", lw=1.4, ls="-.", label="AROME 2.5 grezzo")
    ax.set_xticks(hrs)
    ax.set_xticklabels([f"{int(h):02d}" for h in hrs])
    ax.set_xlabel("Ora Solare Italiana (Etc/GMT-1)")
    ax.set_ylabel("Velocita Vento / Raffiche (kn)")
    dp_m = float(sc["dP_padana_tir"].mean())
    t850_m = float(sc["t850_anom"].min())
    ax.set_title(f"D. Caso Studio Grecale Forte Blind: {strong_case_date} (dP_Pad={dp_m:+.1f} hPa, T850_anom={t850_m:+.1f} C)")
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    fig.suptitle(
        "T07 — Specialista R5 (Grecale / Tramontana Sinottica, N-NE-E)\n"
        "Validazione Walk-Forward Blind 2026 (Train 2025 -> Test 2026, Etc/GMT-1, Zero Regressione R1/Biforcazioni)",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    os.makedirs(r5cfg.OUT_DIR, exist_ok=True)

    # 1. Load causal sentinels & hourly master panel
    sent_30m = dp.build_r5_causal_sentinels_30m(force=False)
    master = dp.build_r5_hourly_master_panel(force=False)

    # 2. Train strictly on 2025 & save compact .joblib artifact (or reuse saved if --use-saved)
    if "--use-saved" in sys.argv and os.path.exists(r5cfg.ARTIFACT_PATH):
        spec = r5mod.SpecialistR5Grecale.load(r5cfg.ARTIFACT_PATH)
        artifact = spec.art
        oof_diag = {"reused_saved_artifact": True, "conformal_params": artifact["conformal"]}
        art_path = r5cfg.ARTIFACT_PATH
        art_size_mb = os.path.getsize(art_path) / (1024.0 * 1024.0)
        print(f"\n[LOADED ARTIFACT] {art_path} ({art_size_mb:.2f} MB)", flush=True)
    else:
        artifact, oof_diag = r5mod.train_specialist_r5_2025(master, sent_30m)
        spec = r5mod.SpecialistR5Grecale(artifact)
        art_path = spec.save(r5cfg.ARTIFACT_PATH)
        art_size_mb = os.path.getsize(art_path) / (1024.0 * 1024.0)
        print(f"\n[SAVED ARTIFACT] {art_path} ({art_size_mb:.2f} MB)", flush=True)

    # 3. Prepare 2026 blind evaluation panel (daytime 06..20h with valid obs)
    m26_all = master[master["year"] == 2026].copy().reset_index(drop=True)
    ev26 = m26_all[(m26_all["hour"].between(6, 20)) & (m26_all["obs_n15"] >= 3) & m26_all["ws_obs_mean"].notna()].copy().reset_index(drop=True)

    # Attach Layer 0 (T03) routing weights & Unified v6.1 standalone predictions on 2026 blind
    print("\n[Blind 2026] Computing frozen Layer 0 (T03) routing & Unified v6.1 standalone predictions...", flush=True)
    l0_hr, l0_day = compute_layer0_routing_2026(m26_all)
    v61_hr = run_v61_standalone_2026(m26_all)

    ev26 = ev26.merge(l0_hr, on="time_solare", how="left").merge(v61_hr, on="time_solare", how="left")

    # 4. Run Specialist R5 predictions across all checkpoints & resilience modes on 2026 blind
    p_2200 = spec.predict_synoptic(ev26)
    p_0700 = spec.predict_causal(ev26, sent_30m, m26_all, cutoff_h=7.0, rolling_live=False)
    p_0830 = spec.predict_causal(ev26, sent_30m, m26_all, cutoff_h=8.5, rolling_live=False)
    p_1100 = spec.predict_causal(ev26, sent_30m, m26_all, cutoff_h=11.0, rolling_live=False)
    p_live1 = spec.predict_causal(ev26, sent_30m, m26_all, rolling_live=True, lead_hours_live=1.0)
    p_live05 = spec.predict_causal(ev26, sent_30m, m26_all, rolling_live=True, lead_hours_live=0.5)

    # Resilience modes: (a) total sensor outage -> causal_r5 with empty sentinels; (b) ICON-EU only (AR25/ICON-2I masked)
    p_outage = spec.predict_causal(ev26, sent_30m.iloc[0:0], m26_all, cutoff_h=8.5, rolling_live=False)
    ev26_eu, _ = r5mod._make_iconeu_only_dropout_copy(ev26, np.ones(len(ev26)))
    p_iconeu_only = spec.predict_synoptic(ev26_eu)

    def _attach(tag: str, pdf: pd.DataFrame):
        ev26[f"r5_ws_{tag}"] = pdf["ws_kn"].values
        ev26[f"r5_wd_{tag}"] = pdf["wd_deg"].values
        ev26[f"r5_wg_{tag}"] = pdf["wg_kn"].values
        ev26[f"r5_gsp_{tag}"] = pdf["gspread_kn"].values
        ev26[f"r5_wsh50_{tag}"] = pdf["ws_hw50_kn"].values
        ev26[f"r5_wsh80_{tag}"] = pdf["ws_hw80_kn"].values
        ev26[f"r5_wgh50_{tag}"] = pdf["wg_hw50_kn"].values
        ev26[f"r5_wgh80_{tag}"] = pdf["wg_hw80_kn"].values

    for tag, pdf in [
        ("2200", p_2200), ("0700", p_0700), ("0830", p_0830), ("1100", p_1100),
        ("live1h", p_live1), ("live05h", p_live05), ("outage", p_outage), ("eu_only", p_iconeu_only),
    ]:
        _attach(tag, pdf)

    # 5. Evaluate ALL models on ALL R5 strata (Benchmark Unico 4-Stagioni)
    is_r5 = (ev26["regime"] == "R5")
    strata_masks = {
        "R5_synoptic_aut_inv": is_r5 & ev26["month"].isin(r5cfg.AUTUMN_WINTER_MONTHS),
        "R5_non_thermal":      is_r5 & (~ev26["is_thermal_day"]),
        "R5_router_active":    is_r5 & (ev26["l0_w_r5"] > 0.0),
        "R5_strong_apennine":  is_r5 & (
            (ev26["ws_obs_mean"] >= r5cfg.STRONG_R5_THRESHOLDS["ws_obs_kn"])
            | (ev26["wg_obs_max"] >= r5cfg.STRONG_R5_THRESHOLDS["wg_obs_kn"])
            | (ev26["dP_padana_tir"] >= r5cfg.STRONG_R5_THRESHOLDS["dp_padana_tir_hpa"])
        ),
        "R5_prim_est":         is_r5 & ev26["month"].isin(r5cfg.SPRING_SUMMER_MONTHS),
        "R5_all":              is_r5,
    }

    print("\n" + "=" * 102)
    print("T07 — VALIDAZIONE BLIND 2026 (TRAIN 2025 -> TEST 2026, ZERO LEAKAGE, BENCHMARK UNICO 4-STAGIONI)")
    print("=" * 102)

    strata_results: dict[str, dict[str, Any]] = {}
    for sname, smask in strata_masks.items():
        sub = ev26[smask].copy()
        # Strict forecast-only sub-masks for morning checkpoints (>= 09h for T_0830, >= 07h for T_0700, >= 11h for T_1100)
        sub_h08 = sub[sub["hour"].between(8, 20)]
        sub_f0830 = sub[sub["hour"].between(9, 20)]
        sub_f1100 = sub[sub["hour"].between(11, 20)]

        res = {
            "n_hours": int(len(sub)),
            "n_days": int(sub["date"].nunique()),
            "obs_ws_mean_kn": round(float(sub["ws_obs_mean"].mean()), 2),
            "obs_wg_mean_kn": round(float(sub["wg_obs_max"].mean()), 2),
            "obs_gspread_mean_kn": round(float(sub["gspread_obs"].mean()), 2),
            "ICON-EU": _eval_df(sub, "ws10_vada_nwp", "wd10_vada_nwp", "wg10_vada_nwp", "gspread_iconeu_vada"),
            "AROME25": _eval_df(sub, "ws_ar25", "wd_ar25", "wg_ar25", "gspread_ar25"),
            "ICON-2I": _eval_df(sub, "ws_icon2i", "wd_icon2i", "wg_icon2i", "gspread_icon2i"),
            "NWP_Mean": _eval_df(sub, "nwp_ws_mean", "nwp_wd_mean", "nwp_wg_mean", "nwp_gspread_mean"),
            "Unified_v61_T2200": _eval_df(sub_h08, "v61_ws_2200", ws_h50_col="v61_h50_2200", ws_h80_col="v61_h80_2200"),
            "Unified_v61_T0830": _eval_df(sub_h08, "v61_ws_0830", ws_h50_col="v61_h50_0830", ws_h80_col="v61_h80_0830"),
            "Unified_v61_LIVE1H": _eval_df(sub[sub["hour"].between(10, 20)], "v61_ws_live1h", ws_h50_col="v61_h50_live1h", ws_h80_col="v61_h80_live1h"),
            "Spec_R5_T2200": _eval_df(sub, "r5_ws_2200", "r5_wd_2200", "r5_wg_2200", "r5_gsp_2200", "r5_wsh50_2200", "r5_wsh80_2200", "r5_wgh50_2200", "r5_wgh80_2200"),
            "Spec_R5_T2200_h08_20": _eval_df(sub_h08, "r5_ws_2200", "r5_wd_2200", "r5_wg_2200", "r5_gsp_2200", "r5_wsh50_2200", "r5_wsh80_2200", "r5_wgh50_2200", "r5_wgh80_2200"),
            "Spec_R5_T0700": _eval_df(sub[sub["hour"] >= 7], "r5_ws_0700", "r5_wd_0700", "r5_wg_0700", "r5_gsp_0700", "r5_wsh50_0700", "r5_wsh80_0700", "r5_wgh50_0700", "r5_wgh80_0700"),
            "Spec_R5_T0830": _eval_df(sub_f0830, "r5_ws_0830", "r5_wd_0830", "r5_wg_0830", "r5_gsp_0830", "r5_wsh50_0830", "r5_wsh80_0830", "r5_wgh50_0830", "r5_wgh80_0830"),
            "Spec_R5_T0830_h08_20": _eval_df(sub_h08, "r5_ws_0830", "r5_wd_0830", "r5_wg_0830", "r5_gsp_0830", "r5_wsh50_0830", "r5_wsh80_0830", "r5_wgh50_0830", "r5_wgh80_0830"),
            "Spec_R5_T1100": _eval_df(sub_f1100, "r5_ws_1100", "r5_wd_1100", "r5_wg_1100", "r5_gsp_1100", "r5_wsh50_1100", "r5_wsh80_1100", "r5_wgh50_1100", "r5_wgh80_1100"),
            "Spec_R5_LIVE1H": _eval_df(sub, "r5_ws_live1h", "r5_wd_live1h", "r5_wg_live1h", "r5_gsp_live1h", "r5_wsh50_live1h", "r5_wsh80_live1h", "r5_wgh50_live1h", "r5_wgh80_live1h"),
            "Spec_R5_LIVE1H_h10_20": _eval_df(sub[sub["hour"].between(10, 20)], "r5_ws_live1h", "r5_wd_live1h", "r5_wg_live1h", "r5_gsp_live1h", "r5_wsh50_live1h", "r5_wsh80_live1h", "r5_wgh50_live1h", "r5_wgh80_live1h"),
            "Spec_R5_LIVE05H": _eval_df(sub, "r5_ws_live05h", "r5_wd_live05h", "r5_wg_live05h", "r5_gsp_live05h", "r5_wsh50_live05h", "r5_wsh80_live05h", "r5_wgh50_live05h", "r5_wgh80_live05h"),
            "Spec_R5_OUTAGE": _eval_df(sub, "r5_ws_outage", "r5_wd_outage", "r5_wg_outage", "r5_gsp_outage", "r5_wsh50_outage", "r5_wsh80_outage"),
            "Spec_R5_ICONEU_ONLY": _eval_df(sub, "r5_ws_eu_only", "r5_wd_eu_only", "r5_wg_eu_only", "r5_gsp_eu_only", "r5_wsh50_eu_only", "r5_wsh80_eu_only"),
        }
        strata_results[sname] = res

        print(f"\n--- Strato: {sname} (n={res['n_hours']} ore, {res['n_days']} gg | obs ws={res['obs_ws_mean_kn']} wg={res['obs_wg_mean_kn']} gsp={res['obs_gspread_mean_kn']} kn) ---")
        for mk in ["ICON-EU", "AROME25", "ICON-2I", "NWP_Mean", "Unified_v61_T0830", "Unified_v61_LIVE1H",
                   "Spec_R5_T2200", "Spec_R5_T0830", "Spec_R5_LIVE1H", "Spec_R5_OUTAGE", "Spec_R5_ICONEU_ONLY"]:
            m = res[mk]
            cov_s = f"Cov50/80={m.get('ws_cov50_pct','-')}/{m.get('ws_cov80_pct','-')}%" if "ws_cov50_pct" in m else "Cov=-"
            wd_s = f"{m['wd_mae_deg']:5.1f}" if m["wd_mae_deg"] is not None else "    -"
            wg_s = f"{m['wg_mae_kn']:5.2f}" if m["wg_mae_kn"] is not None else "    -"
            gs_s = f"{m['gspread_mae_kn']:5.2f}" if m["gspread_mae_kn"] is not None else "    -"
            print(f"  {mk:20s} (n={m['n_ws']:3d}) | ws MAE={m['ws_mae_kn']:5.2f} RMSE={m['ws_rmse_kn']:5.2f} Bias={m['ws_bias_kn']:+5.2f} | "
                  f"Dir={wd_s} deg | wg={wg_s} gsp={gs_s} | {cov_s}")

    # 6. 3-Hour Window Aggregated Metrics on R5_synoptic_aut_inv & R5_all
    w_r5 = ev26[is_r5].groupby(["date", "block_id", "month"], as_index=False).agg(
        ws_obs=("ws_obs_mean", "mean"),
        wg_obs=("wg_obs_max", "max"),
        ws_eu=("ws10_vada_nwp", "mean"),
        ws_ar25=("ws_ar25", "mean"),
        ws_ic2i=("ws_icon2i", "mean"),
        ws_v61=("v61_ws_0830", "mean"),
        ws_r5_2200=("r5_ws_2200", "mean"),
        ws_r5_0830=("r5_ws_0830", "mean"),
        ws_r5_live1h=("r5_ws_live1h", "mean"),
        wg_r5_0830=("r5_wg_0830", "max"),
    )
    w_ai = w_r5[w_r5["month"].isin(r5cfg.AUTUMN_WINTER_MONTHS)]
    win3h_summary = {}
    for lbl, wdf in [("R5_synoptic_aut_inv_3h", w_ai), ("R5_all_3h", w_r5)]:
        win3h_summary[lbl] = {
            "n_windows": int(len(wdf)),
            "ICON-EU_ws_mae": round(float((wdf["ws_eu"] - wdf["ws_obs"]).abs().mean()), 3),
            "AROME25_ws_mae": round(float((wdf["ws_ar25"] - wdf["ws_obs"]).abs().mean()), 3),
            "ICON-2I_ws_mae": round(float((wdf["ws_ic2i"] - wdf["ws_obs"]).abs().mean()), 3),
            "Unified_v61_ws_mae": round(float((wdf["ws_v61"] - wdf["ws_obs"]).abs().mean()), 3),
            "Spec_R5_T2200_ws_mae": round(float((wdf["ws_r5_2200"] - wdf["ws_obs"]).abs().mean()), 3),
            "Spec_R5_T0830_ws_mae": round(float((wdf["ws_r5_0830"] - wdf["ws_obs"]).abs().mean()), 3),
            "Spec_R5_LIVE1H_ws_mae": round(float((wdf["ws_r5_live1h"] - wdf["ws_obs"]).abs().mean()), 3),
        }

    # 7. Zero-Regression Gate Audit (`R1`, 16 June Maestrale, 8 Sample Days, Bifurcations 08/05, 22/04, 03/07)
    print("\n--- Verifica Zero Regressione (Layer 0 T03 + Unified v6.1 + Specialista R5) ---")
    june16_dates = [d for d, _ in t02_cfg.JUNE_2026_MAESTRALE_16]
    sample8_dates = list(t02_cfg.SAMPLE_DAYS_8)
    bif_dates = ["2026-05-08", "2026-04-22", "2026-07-03"]

    def _audit_date_set(dates: list[str]) -> dict[str, Any]:
        sub_h = ev26[ev26["date"].isin(dates)]
        sub_d = l0_day[l0_day["date"].isin(dates)]
        max_w_r5 = float(sub_h["l0_w_r5"].max()) if len(sub_h) else 0.0
        # Routed blend wind speed when combining Unified v6.1 & Specialist R5 via Layer 0 weights
        # Where l0_w_r5 == 0, diff vs Unified v6.1 is identically 0.0!
        m_v61_ok = sub_h["v61_ws_0830"].notna()
        routed = sub_h.loc[m_v61_ok, "v61_ws_0830"] * (1.0 - sub_h.loc[m_v61_ok, "l0_w_r5"]) + sub_h.loc[m_v61_ok, "r5_ws_0830"] * sub_h.loc[m_v61_ok, "l0_w_r5"]
        max_abs_diff = float((routed - sub_h.loc[m_v61_ok, "v61_ws_0830"]).abs().max()) if m_v61_ok.any() else 0.0
        return {
            "n_days": int(len(sub_d)),
            "routed_v61_n": int(sub_d["route_unified_v61"].sum()),
            "max_w_specialist_R5": round(max_w_r5, 6),
            "max_abs_diff_vs_v61_kn": round(max_abs_diff, 6),
            "zero_regression_pass": bool(max_w_r5 == 0.0 and max_abs_diff == 0.0),
        }

    r1_th_26 = ev26[(ev26["regime"] == "R1") & ev26["is_thermal_day"]]
    r1_th_max_wr5 = float(r1_th_26["l0_w_r5"].max()) if len(r1_th_26) else 0.0
    # Note: check R1_thermal hours where route_v61 == True vs overall R1_thermal
    r1_th_routed_pct = float(r1_th_26["l0_route_v61"].mean() * 100.0) if len(r1_th_26) else 0.0
    r1_th_v61_mask = r1_th_26["v61_ws_0830"].notna()
    r1_routed_ws = r1_th_26.loc[r1_th_v61_mask, "v61_ws_0830"] * (1.0 - r1_th_26.loc[r1_th_v61_mask, "l0_w_r5"]) + r1_th_26.loc[r1_th_v61_mask, "r5_ws_0830"] * r1_th_26.loc[r1_th_v61_mask, "l0_w_r5"]
    r1_v61_mae = float((r1_th_26.loc[r1_th_v61_mask, "v61_ws_0830"] - r1_th_26.loc[r1_th_v61_mask, "ws_obs_mean"]).abs().mean())
    r1_routed_mae = float((r1_routed_ws - r1_th_26.loc[r1_th_v61_mask, "ws_obs_mean"]).abs().mean())

    zero_reg = {
        "june16_maestrale_2026": _audit_date_set(june16_dates),
        "sample8_gemini_md": _audit_date_set(sample8_dates),
        "bifurcations_0805_2204_0307": _audit_date_set(bif_dates),
        "all_r1_thermal_2026": {
            "n_hours": int(len(r1_th_26)),
            "routed_v61_pct": round(r1_th_routed_pct, 2),
            "max_w_specialist_R5": round(r1_th_max_wr5, 6),
            "v61_standalone_mae_kn": round(r1_v61_mae, 4),
            "routed_with_r5_mae_kn": round(r1_routed_mae, 4),
            "delta_mae_kn": round(r1_routed_mae - r1_v61_mae, 4),
            "zero_regression_pass": bool(r1_routed_mae <= r1_v61_mae + 1e-6),
        },
        "sample8_per_day": [],
    }
    for d in sample8_dates + ["2026-04-22", "2026-07-03"]:
        sd = l0_day[l0_day["date"] == d]
        sh = ev26[ev26["date"] == d]
        zero_reg["sample8_per_day"].append({
            "date": d,
            "route_v61": bool(sd["route_unified_v61"].iloc[0]) if len(sd) else None,
            "front_on": bool(sd["front_tracker_on"].iloc[0]) if len(sd) else None,
            "max_w_r5": round(float(sh["l0_w_r5"].max()), 4) if len(sh) else 0.0,
            "n_r5_hours": int((sh["regime"] == "R5").sum()),
        })

    print(f"  16 gg Giugno 2026: route_v61={zero_reg['june16_maestrale_2026']['routed_v61_n']}/16, max_w_R5={zero_reg['june16_maestrale_2026']['max_w_specialist_R5']}, max_diff={zero_reg['june16_maestrale_2026']['max_abs_diff_vs_v61_kn']} kn -> PASS={zero_reg['june16_maestrale_2026']['zero_regression_pass']}")
    print(f"  8 campioni GEMINI: max_w_R5={zero_reg['sample8_gemini_md']['max_w_specialist_R5']}, max_diff={zero_reg['sample8_gemini_md']['max_abs_diff_vs_v61_kn']} kn -> PASS={zero_reg['sample8_gemini_md']['zero_regression_pass']}")
    print(f"  Biforcazioni (08/05, 22/04, 03/07): route_v61={zero_reg['bifurcations_0805_2204_0307']['routed_v61_n']}/3, max_w_R5={zero_reg['bifurcations_0805_2204_0307']['max_w_specialist_R5']} -> PASS={zero_reg['bifurcations_0805_2204_0307']['zero_regression_pass']}")
    print(f"  All R1_thermal 2026 (n={zero_reg['all_r1_thermal_2026']['n_hours']}): v61 MAE={zero_reg['all_r1_thermal_2026']['v61_standalone_mae_kn']} vs routed MAE={zero_reg['all_r1_thermal_2026']['routed_with_r5_mae_kn']} (delta={zero_reg['all_r1_thermal_2026']['delta_mae_kn']:+.4f}) -> PASS={zero_reg['all_r1_thermal_2026']['zero_regression_pass']}")

    # 8. Gate Benchmark Unico 4-Stagioni Check (Formal Promotion Decision)
    ai = strata_results["R5_synoptic_aut_inv"]
    ra = strata_results["R5_router_active"]
    al = strata_results["R5_all"]
    best_raw_ws_ai = min(ai["ICON-EU"]["ws_mae_kn"], ai["AROME25"]["ws_mae_kn"], ai["ICON-2I"]["ws_mae_kn"], ai["NWP_Mean"]["ws_mae_kn"])
    best_raw_wd_ai = min(ai["ICON-EU"]["wd_mae_deg"], ai["AROME25"]["wd_mae_deg"], ai["ICON-2I"]["wd_mae_deg"], ai["NWP_Mean"]["wd_mae_deg"])
    best_raw_wg_ai = min(ai["ICON-EU"]["wg_mae_kn"], ai["AROME25"]["wg_mae_kn"], ai["ICON-2I"]["wg_mae_kn"], ai["NWP_Mean"]["wg_mae_kn"])
    best_raw_gsp_ai = min(ai["ICON-EU"]["gspread_mae_kn"], ai["AROME25"]["gspread_mae_kn"], ai["ICON-2I"]["gspread_mae_kn"], ai["NWP_Mean"]["gspread_mae_kn"])

    gate_checks = {
        "beats_all_raw_nwp_ws_aut_inv": bool(ai["Spec_R5_T0830"]["ws_mae_kn"] < best_raw_ws_ai and ai["Spec_R5_T2200"]["ws_mae_kn"] < best_raw_ws_ai),
        "beats_v61_standalone_ws_aut_inv": bool(ai["Spec_R5_T0830_h08_20"]["ws_mae_kn"] < ai["Unified_v61_T0830"]["ws_mae_kn"]),
        "beats_v61_standalone_ws_router_active": bool(ra["Spec_R5_T0830_h08_20"]["ws_mae_kn"] < ra["Unified_v61_T0830"]["ws_mae_kn"]),
        "beats_v61_standalone_ws_all_r5": bool(al["Spec_R5_T0830_h08_20"]["ws_mae_kn"] < al["Unified_v61_T0830"]["ws_mae_kn"]),
        "beats_all_raw_nwp_wd_aut_inv": bool(ai["Spec_R5_T0830"]["wd_mae_deg"] < best_raw_wd_ai),
        "beats_all_raw_nwp_wg_aut_inv": bool(ai["Spec_R5_T0830"]["wg_mae_kn"] < best_raw_wg_ai),
        "beats_all_raw_nwp_gspread_aut_inv": bool(ai["Spec_R5_T0830"]["gspread_mae_kn"] < best_raw_gsp_ai),
        "zero_regression_r1_and_bifurcations": bool(
            zero_reg["june16_maestrale_2026"]["zero_regression_pass"]
            and zero_reg["sample8_gemini_md"]["zero_regression_pass"]
            and zero_reg["bifurcations_0805_2204_0307"]["zero_regression_pass"]
            and zero_reg["all_r1_thermal_2026"]["zero_regression_pass"]
        ),
    }
    gate_checks["OVERALL_PROMOTION_GATE_PASS"] = all(gate_checks.values())
    print("\n--- GATE BENCHMARK UNICO 4-STAGIONI ---")
    for gk, gv in gate_checks.items():
        print(f"  {gk:42s}: {'PASS' if gv else 'FAIL'}")

    # 9. RAM & Latency Profiling (Cloud Run 1Gi Budget) + Export T03-Compatible JSON Schema Example
    router = cbr.CentralBrainRouter.load(t03_cfg.ARTIFACT_PATH)
    win3h = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet"))
    hourly = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet"))
    sent_t03 = pd.read_parquet(os.path.join(r5cfg.DATA_LAKE_DIR, "sentinels_causal_2025_2026.parquet"))
    win3h_ctx = cbr.enrich_windows_3h_context(win3h)
    hourly_ctx = cbr.enrich_hourly_context(hourly, win3h_ctx)

    # Pick strongest winter/autumn R5 blind 2026 day (with >=10 daytime R5 hours & full gust obs)
    r5_ai_days = ev26[(ev26["regime"] == "R5") & ev26["month"].isin(r5cfg.AUTUMN_WINTER_MONTHS) & ev26["wg_obs_max"].notna()]
    day_stats = r5_ai_days.groupby("date").agg(n_h=("hour", "size"), ws_max=("ws_obs_mean", "max"), wg_max=("wg_obs_max", "max"), dp=("dP_padana_tir", "mean"))
    top_strong_days = day_stats[day_stats["n_h"] >= 10].sort_values(["wg_max", "ws_max"], ascending=False)
    strong_case_date = str(top_strong_days.index[0])
    strong_case_aut = str(day_stats[(day_stats["n_h"] >= 8) & (day_stats.index.str[5:7].isin(["09", "10", "11"]))].sort_values("ws_max", ascending=False).index[0])

    schema_dates = [strong_case_date, strong_case_aut, "2026-04-22", "2026-05-08"]
    schema_examples = {}

    tracemalloc.start()
    m_before, _ = tracemalloc.get_traced_memory()
    spec_fresh = r5mod.SpecialistR5Grecale.load(art_path)
    m_after_load, _ = tracemalloc.get_traced_memory()
    load_ram_mb = (m_after_load - m_before) / (1024.0 * 1024.0)

    latencies_ms = []
    for d in schema_dates:
        w_d = win3h_ctx[win3h_ctx["date"] == d]
        h_d_l0 = hourly_ctx[hourly_ctx["date"] == d]
        s_d_l0 = sent_t03[sent_t03["date"] == d]
        l0_pay = router.run_day_inference(d, w_d, h_d_l0, s_d_l0, checkpoint_id="T_0830")

        h_d_r5 = m26_all[m26_all["date"] == d].copy()
        s_d_r5 = sent_30m[sent_30m["date"] == d].copy()
        t_s = time.perf_counter()
        pay_r5 = spec_fresh.run_day_inference(d, h_d_r5, s_d_r5, checkpoint_id="T_0830", layer0_payload=l0_pay)
        latencies_ms.append((time.perf_counter() - t_s) * 1000.0)
        schema_examples[d] = pay_r5

    # Benchmark 20 repeated days for stable mean/p95 latency
    bench_dates = sorted(r5_ai_days["date"].unique())[:20]
    for d in bench_dates:
        h_d_r5 = m26_all[m26_all["date"] == d].copy()
        s_d_r5 = sent_30m[sent_30m["date"] == d].copy()
        t_s = time.perf_counter()
        _ = spec_fresh.run_day_inference(d, h_d_r5, s_d_r5, checkpoint_id="T_0830")
        latencies_ms.append((time.perf_counter() - t_s) * 1000.0)

    _, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_ram_mb = peak_ram_bytes / (1024.0 * 1024.0)

    resource_profile = {
        "artifact_path": os.path.relpath(art_path, r5cfg.BASE_DIR),
        "artifact_size_mb": round(art_size_mb, 3),
        "load_ram_mb": round(load_ram_mb, 2),
        "peak_inference_ram_mb": round(peak_ram_mb, 2),
        "cloud_run_budget_mb": 1024.0,
        "ram_headroom_pct": round((1.0 - peak_ram_mb / 1024.0) * 100.0, 2),
        "latency_day_mean_ms": round(float(np.mean(latencies_ms)), 1),
        "latency_day_p95_ms": round(float(np.percentile(latencies_ms, 95)), 1),
    }
    print(f"\n[RESOURCE PROFILE] size={resource_profile['artifact_size_mb']} MB | "
          f"load RAM={resource_profile['load_ram_mb']} MB | peak RAM={resource_profile['peak_inference_ram_mb']} MB "
          f"(headroom {resource_profile['ram_headroom_pct']}% of 1Gi) | "
          f"latency={resource_profile['latency_day_mean_ms']} ms (p95={resource_profile['latency_day_p95_ms']} ms)")

    with open(r5cfg.SCHEMA_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(schema_examples, f, indent=2)

    # 10. Diagnostic 4-panel PNG
    plot_t07_diagnostic(
        strata_results=strata_results,
        ev26=ev26,
        strong_case_df=ev26[ev26["date"] == strong_case_date].copy(),
        strong_case_date=strong_case_date,
        out_png=r5cfg.DIAGNOSTIC_PNG_PATH,
    )
    print(f"[SAVED PLOT] {r5cfg.DIAGNOSTIC_PNG_PATH}", flush=True)

    # Save full machine-readable summary JSON
    full_summary = {
        "task": "T07",
        "version": artifact["version"],
        "timezone": r5cfg.TZ_SOLARE_STR,
        "trained_on": artifact["trained_on"],
        "evaluated_on": "2026-01-01..2026-12-31 (100% blind)",
        "strong_case_date_winter": strong_case_date,
        "strong_case_date_autumn": strong_case_aut,
        "sentinels_audit": r5cfg.INLAND_SENTINELS_AUDIT,
        "oof_2025_diagnostics": oof_diag,
        "blind_2026_strata": strata_results,
        "blind_2026_windows_3h": win3h_summary,
        "zero_regression_audit": zero_reg,
        "promotion_gate_checks": gate_checks,
        "resource_profile": resource_profile,
    }
    with open(r5cfg.SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    print(f"[SAVED SUMMARY] {r5cfg.SUMMARY_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()

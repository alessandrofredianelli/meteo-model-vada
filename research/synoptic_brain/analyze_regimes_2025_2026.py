"""
Analisi Empirica T02 — Regimi a Finestre Temporali (2025-2026) & Sovrapposizione Unified v6.1
=============================================================================================
Produce tutte le analisi richieste da T02 (riproducibili 100% da `data_lake/`):
  1. Distribuzione stagionale e diurna (W0..W7 e W2..W6) di R1..R6 su 2025-2026.
  2. Firme fisiche sinottiche (12 punti NW-Med) + test causale di separabilita (Train 2025 -> Test 2026).
  3. Frequenza giornate ibride (hybrid_any e hybrid_active), matrice di transizione Markov
     e top sequenze intra-giornaliere (es. R5->R1, R4->R2->R3, R3->R1).
  4. Sovrapposizione esatta tra R1..R6 e le 5 classi di `Unified v6.1` (eseguito in sola lettura
     da `cloud_run_v61/inference_v61.py`) su Apr-Ott 2025-2026, sulle 16 giornate di Maestrale
     di Giugno 2026, sugli 8 giorni campione (`GEMINI.md`) e su 3 giorni diagnostici extra.
  5. Test di sensibilita delle soglie (calma R6 e precipitazione R2) e coerenza 1h vs 3h.

Output:
  - `research/synoptic_brain/output/t02_summary.json`
  - `research/synoptic_brain/output/t02_regimes_overview_2025_2026.png`
"""
import os
import sys
import json
import copy
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(MODULE_DIR))
sys.path.insert(0, MODULE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "cloud_run_v61"))

import config as cfg
import features_and_regimes as far
import inference_v61 as v61


def compress_seq(seq: list[str]) -> str:
    """Collapse consecutive identical regimes: ['R6','R5','R5','R1','R1'] -> 'R6->R5->R1'."""
    out = []
    for s in seq:
        if not out or out[-1] != s:
            out.append(s)
    return "->".join(out)


def evaluate_synoptic_separability(win3h: pd.DataFrame) -> dict:
    """
    Strictly causal blind temporal test (Train 2025 -> Test 2026) using ONLY
    NW-Med 12-point synoptic + physical seasonal features (ZERO Vada observations).
    Validates readiness of the synoptic grid for T03 Central Brain Router.
    """
    syn_feats = [
        "sin_doy", "cos_doy", "sin_hour", "cos_hour", "ghi_clearsky_wm2",
        "dT_land_sea", "dT_vada_sea", "cloud_vada_pct", "csi_nwp",
        "mslp_vada", "mslp_min_grid", "mslp_grad_mag",
        "dP_NS_syn", "dP_NS_lig", "dP_EW_syn", "dP_padana_tir", "dP_nw_se",
        "dp3h_vada_nwp", "dp6h_vada_nwp", "dp3h_genova", "dp3h_nizza", "dp3h_marsiglia",
        "ws10_vada_nwp", "ws10_gorgona_nwp", "ws10_corsica_nwp", "ws10_elba_nwp",
        "ws925_vada", "u925_vada", "v925_vada", "nw925_vada", "ne925_vada", "sw925_vada", "se925_vada",
        "ws925_gorgona", "ws925_genova", "ws925_marsiglia", "ws925_corsica",
        "ws850_vada", "u850_vada", "v850_vada", "nw850_vada", "ne850_vada", "sw850_vada",
        "t925_vada", "t850_vada", "lapse_925_850", "t850_adv_w", "dT850_6h", "t850_anom",
        "z500_vada", "z500_anom", "dz500_NS", "dz500_EW", "z500_trough",
        "precip_vada_3h", "precip_nwmed_max_3h", "cape_vada", "cape_nwmed_max",
    ]
    sub = win3h[win3h["obs_complete"] & win3h["regime"].isin(cfg.REGIME_ORDER)].copy()
    tr = sub[sub["year"] == 2025]
    te = sub[sub["year"] == 2026]

    clf = HistGradientBoostingClassifier(
        max_iter=200, max_depth=5, learning_rate=0.05,
        min_samples_leaf=30, l2_regularization=3.0, random_state=42,
    )
    clf.fit(tr[syn_feats], tr["regime"])
    probs = clf.predict_proba(te[syn_feats])
    preds = clf.predict(te[syn_feats])
    classes = list(clf.classes_)

    aucs_all = {}
    for k in cfg.REGIME_ORDER:
        idx = classes.index(k)
        y_bin = (te["regime"].values == k).astype(int)
        aucs_all[k] = round(float(roc_auc_score(y_bin, probs[:, idx])), 3) if y_bin.sum() > 0 else None

    te_day_m = te["is_daytime"].values
    aucs_day = {}
    for k in cfg.REGIME_ORDER:
        idx = classes.index(k)
        y_bin = (te["regime"].values[te_day_m] == k).astype(int)
        aucs_day[k] = round(float(roc_auc_score(y_bin, probs[te_day_m, idx])), 3) if y_bin.sum() > 0 else None

    return {
        "train_n_2025": int(len(tr)),
        "test_n_2026": int(len(te)),
        "n_synoptic_features": len(syn_feats),
        "test_acc_all24h": round(float(accuracy_score(te["regime"], preds)), 3),
        "test_macro_f1_all24h": round(float(f1_score(te["regime"], preds, average="macro")), 3),
        "test_acc_daytime": round(float(accuracy_score(te["regime"].values[te_day_m], preds[te_day_m])), 3),
        "test_macro_f1_daytime": round(float(f1_score(te["regime"].values[te_day_m], preds[te_day_m], average="macro")), 3),
        "ovr_roc_auc_all24h": aucs_all,
        "ovr_roc_auc_daytime": aucs_day,
    }


def classify_v61_observed_day(sub_o: pd.DataFrame) -> str:
    """
    Transparent observed-curve ground-truth proxy for Unified v6.1's 5 classes
    (aligned with `research/extract_lotto0_and_autolabel.py` domain rules, Apr-Oct):
      - no_rotazione: strong/persistent morning Grecale (NE/E) that does NOT rotate to sustained NW in PM
      - maestrale_rotazione: morning Grecale (NE/E >= 5 kn, >= 40% slots 06-11h) that rotates to sustained NW (>= 10 kn) in PM
      - maestrale_forte: sustained PM NW (275-345 deg) reaching >= 15.0 kn mean (or >= 14.3 kn 1h roll)
      - maestrale_debole: sustained PM NW (275-345 deg, >= 35% of 11-19:45h slots) below maestrale_forte
      - altri_regimi: non-Maestrale / non-bifurcation days (Scirocco, Libeccio, fronts, calms)
    """
    if sub_o.empty or sub_o["wd_deg"].notna().mean() < 0.5:
        return "missing"
    g = sub_o.sort_values("dt").copy()
    g["h"] = g["dt"].dt.hour + g["dt"].dt.minute / 60.0
    g["ws1h"] = g["ws_kn"].rolling(5, center=True, min_periods=3).mean()

    am = g[(g["h"] >= 6.0) & (g["h"] <= 11.0)]
    pm = g[(g["h"] >= 11.0) & (g["h"] <= 19.75)]
    if len(am) < 8 or len(pm) < 12:
        return "missing"

    is_ne_am = am["wd_deg"].between(15, 120) | (am["wd_deg"] >= 350)
    is_ne_pm = pm["wd_deg"].between(15, 120) | (pm["wd_deg"] >= 346)
    is_nw_pm = pm["wd_deg"].between(275, 345)

    ne_am_frac = float(is_ne_am.mean())
    ne_am_max = float(am[is_ne_am]["ws_kn"].max()) if is_ne_am.any() else 0.0
    ne_am_mean = float(am[is_ne_am]["ws_kn"].mean()) if is_ne_am.any() else 0.0
    ne_pm_frac = float(is_ne_pm.mean())

    nw_pm = pm[is_nw_pm]
    nw_pm_frac = float(is_nw_pm.mean())
    nw_pm_max = float(nw_pm["ws_kn"].max()) if len(nw_pm) else 0.0
    nw_pm_max1h = float(nw_pm["ws1h"].max()) if len(nw_pm) and nw_pm["ws1h"].notna().any() else 0.0

    # Max contiguous NW run in PM (hours)
    max_run, cur = 0, 0
    for flag in is_nw_pm.values:
        cur = cur + 1 if flag else 0
        if cur > max_run:
            max_run = cur
    max_nw_run_h = max_run * 0.25

    # Morning Grecale / Regime A bifurcation candidate
    has_grecale_am = (ne_am_frac >= 0.45) and (ne_am_mean >= 6.0) and (ne_am_max >= 10.0)
    if has_grecale_am:
        if (ne_pm_frac >= 0.40) and (max_nw_run_h <= 2.0) and (nw_pm_frac <= 0.30):
            return "no_rotazione"
        if (max_nw_run_h >= 2.0) and (nw_pm_max >= 10.0) and (nw_pm_frac >= 0.25):
            return "maestrale_rotazione"

    # Non-rotation Maestrale (forte vs debole)
    if (nw_pm_frac >= 0.35) and (max_nw_run_h >= 2.0) and (nw_pm_max >= 8.0):
        if (nw_pm_max >= 15.2) and (nw_pm_max1h >= 14.3):
            return "maestrale_forte"
        return "maestrale_debole"

    # Strong pure afternoon Grecale even with moderate AM
    if (ne_am_max >= 15.0) and (ne_pm_frac >= 0.50) and (nw_pm_frac <= 0.08):
        return "no_rotazione"

    return "altri_regimi"


def run_unified_v61_overlap(win3h: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Compare R1..R6 window regimes against BOTH:
      1) Unified v6.1 observed-curve 5-class ground truth (Apr-Oct 2025-2026)
      2) Unified v6.1 live Stage 1 (`cloud_run_v61/inference_v61.py`, read-only OM-only mode)
         at T_0700 and T_1130 on all Apr-Oct 2025-2026 days.
    """
    nwp_path = os.path.join(cfg.DATA_LAKE_DIR, "NWP_ICON2I_AROME_VADA.csv")
    nwp = pd.read_csv(nwp_path)
    nwp["dt"] = pd.to_datetime(nwp["time_solare"])
    nwp["date"] = nwp["dt"].dt.strftime("%Y-%m-%d")
    nwp_by_date = {d: g for d, g in nwp.groupby("date")}

    obs_15m = far.load_vada_obs_15m()
    obs_15m["date"] = obs_15m["dt"].dt.strftime("%Y-%m-%d")
    obs_by_date = {d: g for d, g in obs_15m.groupby("date")}

    art = v61.load_artifacts()
    v61_classes = list(art["classes"])

    # Target Apr-Oct 2025-2026 complete daytime days
    day_w = win3h[win3h["is_daytime"] & win3h["obs_complete"] & (win3h["regime"] != "MISSING")].copy()
    valid_days = day_w.groupby("date").size()
    full_day_set = set(valid_days[valid_days == 5].index)

    target_dates = sorted(
        d for d in full_day_set
        if d in nwp_by_date and int(d[5:7]) in (4, 5, 6, 7, 8, 9, 10)
    )

    rows = []
    w_by_date = {d: g.sort_values("block_id") for d, g in day_w.groupby("date")}

    for d in target_dates:
        sub_n = nwp_by_date[d]
        if len(sub_n) < 18:
            continue
        om_h = {"time": sub_n["time_solare"].tolist()}
        for c in sub_n.columns:
            if c not in ("time_solare", "dt", "date"):
                om_h[c] = [None if pd.isna(v) else float(v) for v in sub_n[c].tolist()]

        sub_o = obs_by_date.get(d, pd.DataFrame())
        obs_v61_cls = classify_v61_observed_day(sub_o)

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

        day_doc = {"date": d, "om_hourly": om_h, "meteohub": {}, "v15": v15, "sir": {}}
        res_07 = v61.run_live_inference(d, day_doc, 7.0)
        res_11 = v61.run_live_inference(d, day_doc, 11.5)

        p07 = res_07["p"]
        p11 = res_11["p"]
        cls07 = v61_classes[int(np.argmax(p07))]
        cls11 = v61_classes[int(np.argmax(p11))]

        gw = w_by_date[d]
        reg_map = dict(zip(gw["block_code"], gw["regime"]))
        seq_list = [reg_map[f"W{b}"] for b in cfg.DAYTIME_BLOCKS]
        pm_regs = [reg_map["W4"], reg_map["W5"]]
        am_regs = [reg_map["W2"], reg_map["W3"]]

        # Primary afternoon regime (priority: R2 > R1 > R5 > R3 > R4 > R6 when tied)
        if pm_regs[0] == pm_regs[1]:
            pm_dom = pm_regs[0]
        else:
            prio = {"R2": 0, "R1": 1, "R5": 2, "R3": 3, "R4": 4, "R6": 5}
            pm_dom = sorted(pm_regs, key=lambda x: prio[x])[0]

        has_r1_pm = ("R1" in pm_regs)
        has_r1_any_day = ("R1" in seq_list)
        has_r5_am = ("R5" in am_regs)
        has_r2_day = ("R2" in seq_list)
        # Proposed Layer 0 routing trigger to Unified v6.1:
        # any daytime R1 (incl. W3-W6) OR warm-season morning R5 bifurcation regime
        route_v61_emp = has_r1_any_day or has_r5_am

        rows.append({
            "date": d,
            "year": int(d[:4]),
            "month": int(d[5:7]),
            "W2": reg_map["W2"], "W3": reg_map["W3"], "W4": reg_map["W4"], "W5": reg_map["W5"], "W6": reg_map["W6"],
            "seq_day": compress_seq(seq_list),
            "pm_dom": pm_dom,
            "has_r1_pm": has_r1_pm,
            "has_r1_any_day": has_r1_any_day,
            "has_r5_am": has_r5_am,
            "has_r2_day": has_r2_day,
            "route_v61_emp": route_v61_emp,
            "v61_obs_cls": obs_v61_cls,
            "v61_cls_07": cls07,
            "v61_cls_11": cls11,
            "v61_p_altri_11": p11[0],
            "v61_p_mdeb_11": p11[1],
            "v61_p_mfor_11": p11[2],
            "v61_p_mrot_11": p11[3],
            "v61_p_norot_11": p11[4],
            "v61_p_maes_tot_11": p11[1] + p11[2] + p11[3],
            "v61_p_v61scope_11": p11[1] + p11[2] + p11[3] + p11[4],
            "ws_pm_max": float(gw[gw["block_id"].isin([4, 5])]["ws_obs_max"].max()),
        })

    ov_df = pd.DataFrame(rows)

    # Cross-tabs: (1) Observed-curve 5-class ground truth vs PM dominant regime, (2) Live OM-only v6.1 vs PM
    ct_obs = pd.crosstab(ov_df["v61_obs_cls"], ov_df["pm_dom"]).reindex(index=v61_classes, columns=cfg.REGIME_ORDER, fill_value=0)
    ct_live = pd.crosstab(ov_df["v61_cls_11"], ov_df["pm_dom"]).reindex(index=v61_classes, columns=cfg.REGIME_ORDER, fill_value=0)

    m_classes = ["maestrale_debole", "maestrale_forte", "maestrale_rotazione"]
    sub_m_obs = ov_df[ov_df["v61_obs_cls"].isin(m_classes)]
    sub_nr_obs = ov_df[ov_df["v61_obs_cls"] == "no_rotazione"]
    sub_alt_obs = ov_df[ov_df["v61_obs_cls"] == "altri_regimi"]

    sub_m_live = ov_df[ov_df["v61_cls_11"].isin(m_classes)]

    ov_summary = {
        "n_days_apr_oct_2025_2026": int(len(ov_df)),
        "crosstab_v61_obs_vs_pm_dom": ct_obs.to_dict(orient="index"),
        "crosstab_v61_live1130_vs_pm_dom": ct_live.to_dict(orient="index"),
        "obs_maestrale_3cls_n": int(len(sub_m_obs)),
        "obs_maestrale_3cls_has_r1_pm_pct": round(float(sub_m_obs["has_r1_pm"].mean() * 100), 1) if len(sub_m_obs) else 0.0,
        "obs_maestrale_3cls_has_r1_day_pct": round(float(sub_m_obs["has_r1_any_day"].mean() * 100), 1) if len(sub_m_obs) else 0.0,
        "obs_maestrale_3cls_route_v61_pct": round(float(sub_m_obs["route_v61_emp"].mean() * 100), 1) if len(sub_m_obs) else 0.0,
        "obs_no_rotazione_n": int(len(sub_nr_obs)),
        "obs_no_rotazione_has_r5_am_pct": round(float(sub_nr_obs["has_r5_am"].mean() * 100), 1) if len(sub_nr_obs) else 0.0,
        "obs_no_rotazione_pm_r5_pct": round(float((sub_nr_obs["pm_dom"] == "R5").mean() * 100), 1) if len(sub_nr_obs) else 0.0,
        "obs_no_rotazione_route_v61_pct": round(float(sub_nr_obs["route_v61_emp"].mean() * 100), 1) if len(sub_nr_obs) else 0.0,
        "obs_altri_regimi_n": int(len(sub_alt_obs)),
        "obs_altri_regimi_pm_dist": sub_alt_obs["pm_dom"].value_counts().reindex(cfg.REGIME_ORDER, fill_value=0).to_dict(),
        "live_om_only_maestrale_3cls_n": int(len(sub_m_live)),
        "live_om_only_maestrale_3cls_has_r1_day_pct": round(float(sub_m_live["has_r1_any_day"].mean() * 100), 1) if len(sub_m_live) else 0.0,
        "live_om_only_maestrale_3cls_route_v61_pct": round(float(sub_m_live["route_v61_emp"].mean() * 100), 1) if len(sub_m_live) else 0.0,
    }
    return ov_df, ov_summary


def threshold_sensitivity_check(win3h: pd.DataFrame) -> list[dict]:
    """Perturb key R6 calm and R2 precip thresholds to quantify taxonomy robustness."""
    base_valid = win3h[win3h["obs_complete"] & win3h["regime"].isin(cfg.REGIME_ORDER)].copy()
    scenarios = [
        ("baseline", {}),
        ("r6_calm_5.0kn", {"r6_calm_ws_mean_kn": 5.0, "r6_calm_ws_max_kn": 7.5}),
        ("r6_calm_7.0kn", {"r6_calm_ws_mean_kn": 7.0, "r6_calm_ws_max_kn": 9.5}),
        ("r2_precip_1.0mm", {"r2_precip_vada_3h_strong_mm": 1.0, "r2_precip_vada_3h_mod_mm": 0.3}),
        ("r2_precip_2.5mm", {"r2_precip_vada_3h_strong_mm": 2.5, "r2_precip_vada_3h_mod_mm": 0.8}),
    ]
    out = []
    for name, overrides in scenarios:
        thr = copy.deepcopy(cfg.TAXONOMY_THRESHOLDS)
        thr.update(overrides)
        labs = [far.classify_window_row(r, thr=thr)[0] for _, r in base_valid.iterrows()]
        s = pd.Series(labs)
        shares = (s.value_counts(normalize=True).reindex(cfg.REGIME_ORDER, fill_value=0.0) * 100.0).round(1).to_dict()
        agree = round(float((s.values == base_valid["regime"].values).mean() * 100.0), 1)
        out.append({"scenario": name, "agree_with_baseline_pct": agree, "shares_pct": shares})
    return out


def make_diagnostic_figure(win3h: pd.DataFrame, ov_df: pd.DataFrame, trans_mat: pd.DataFrame, sep_res: dict, out_png: str):
    """Generate 4-panel T02 overview chart."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=140)
    colors = {
        "R1": "#1f77b4",  # Maestrale blue
        "R2": "#d62728",  # Fronte red
        "R3": "#ff7f0e",  # Libeccio orange
        "R4": "#9467bd",  # Scirocco purple
        "R5": "#2ca02c",  # Grecale green
        "R6": "#9e9e9e",  # Calma/HP gray
    }

    day_v = win3h[win3h["is_daytime"] & win3h["obs_complete"] & win3h["regime"].isin(cfg.REGIME_ORDER)]
    all_v = win3h[win3h["obs_complete"] & win3h["regime"].isin(cfg.REGIME_ORDER)]

    # Panel A: Seasonal distribution (Daytime W2..W6)
    ax = axes[0, 0]
    ct_seas = pd.crosstab(day_v["season"], day_v["regime"], normalize="index").reindex(
        index=cfg.SEASON_ORDER, columns=cfg.REGIME_ORDER, fill_value=0.0
    ) * 100.0
    bottom = np.zeros(len(cfg.SEASON_ORDER))
    x = np.arange(len(cfg.SEASON_ORDER))
    for r in cfg.REGIME_ORDER:
        vals = ct_seas[r].values
        ax.bar(x, vals, bottom=bottom, label=f"{r} ({cfg.REGIME_META[r]['name'].split('/')[0].strip()})", color=colors[r], width=0.58)
        for xi, v, b in zip(x, vals, bottom):
            if v >= 7.0:
                ax.text(xi, b + v / 2.0, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(["DJF\n(Inverno)", "MAM\n(Primavera)", "JJA\n(Estate)", "SON\n(Autunno)"])
    ax.set_ylabel("Quota finestre 3h (%)")
    ax.set_ylim(0, 105)
    ax.set_title("A. Distribuzione Stagionale R1..R6 (Diurno W2-W6, 2025-2026)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Diurnal cycle W0..W7
    ax = axes[0, 1]
    ct_blk = pd.crosstab(all_v["block_id"], all_v["regime"], normalize="index").reindex(
        index=list(range(8)), columns=cfg.REGIME_ORDER, fill_value=0.0
    ) * 100.0
    xb = np.arange(8)
    for r in cfg.REGIME_ORDER:
        ax.plot(xb, ct_blk[r].values, marker="o", lw=2.0, label=r, color=colors[r])
    ax.axvspan(1.5, 6.5, color="#e8f4fd", alpha=0.45, label="Finestra Operativa 06-21")
    ax.set_xticks(xb)
    ax.set_xticklabels([f"W{w['id']}\n{w['label'][:5]}" for w in cfg.WINDOWS_3H], fontsize=8)
    ax.set_ylabel("Frequenza (%)")
    ax.set_title("B. Ciclo Diurno R1..R6 per Blocco 3h (Etc/GMT-1)")
    ax.legend(loc="upper right", ncol=2, fontsize=8, framealpha=0.85)
    ax.grid(True, alpha=0.25)

    # Panel C: Daytime Transition Matrix P(R_{t+1} | R_t)
    ax = axes[1, 0]
    mat = trans_mat.values * 100.0
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=70)
    ax.set_xticks(range(len(cfg.REGIME_ORDER)))
    ax.set_yticks(range(len(cfg.REGIME_ORDER)))
    ax.set_xticklabels(cfg.REGIME_ORDER)
    ax.set_yticklabels(cfg.REGIME_ORDER)
    ax.set_xlabel("Regime finestra successiva t+3h")
    ax.set_ylabel("Regime finestra corrente t")
    ax.set_title("C. Transizioni Intra-Giornaliere Diurne P(R_t+1 | R_t) [%]")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > 38 else "black", fontsize=8.5, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel D: Overlap Unified v6.1 Ground-Truth 5-Class vs Afternoon Dominant Regime (W4/W5)
    ax = axes[1, 1]
    v61_cls = ["maestrale_forte", "maestrale_rotazione", "maestrale_debole", "no_rotazione", "altri_regimi"]
    ct_ov = pd.crosstab(ov_df["v61_obs_cls"], ov_df["pm_dom"]).reindex(index=v61_cls, columns=cfg.REGIME_ORDER, fill_value=0)
    ct_ov_pct = ct_ov.div(ct_ov.sum(axis=1).replace(0, 1), axis=0) * 100.0
    im2 = ax.imshow(ct_ov_pct.values, cmap="OrRd", vmin=0, vmax=95)
    ax.set_xticks(range(len(cfg.REGIME_ORDER)))
    ax.set_yticks(range(len(v61_cls)))
    ax.set_xticklabels(cfg.REGIME_ORDER)
    ax.set_yticklabels([f"{c}\n(n={int(ct_ov.loc[c].sum())})" for c in v61_cls], fontsize=8)
    ax.set_xlabel("Regime Empirico Pomeridiano Dominante (W4-W5)")
    ax.set_title("D. Sovrapposizione Classi Unified v6.1 (Obs) vs Pomeriggio R1..R6 [%]")
    for i in range(ct_ov.shape[0]):
        for j in range(ct_ov.shape[1]):
            pct = ct_ov_pct.values[i, j]
            cnt = int(ct_ov.values[i, j])
            ax.text(j, i, f"{pct:.0f}%\n({cnt})", ha="center", va="center", color="white" if pct > 45 else "black", fontsize=7.8)
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    auc_txt = " | ".join(f"{k}:{sep_res['ovr_roc_auc_daytime'][k]:.2f}" for k in cfg.REGIME_ORDER)
    fig.suptitle(
        f"T02 — Tassonomia Empirica Regimi Vada a Finestre 3h (2025-2026, Etc/GMT-1)\n"
        f"Test Blind 2026 solo Griglia Sinottica NW-Med 12pt (ROC-AUC Diurno): {auc_txt}",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    os.makedirs(cfg.OUT_DIR, exist_ok=True)
    h_path = os.path.join(cfg.DATA_LAKE_DIR, "synoptic_hourly_2025_2026.parquet")
    w_path = os.path.join(cfg.DATA_LAKE_DIR, "synoptic_windows_3h_2025_2026.parquet")
    if not (os.path.exists(h_path) and os.path.exists(w_path)):
        hourly, win3h = far.build_all_panels()
    else:
        hourly = pd.read_parquet(h_path)
        win3h = pd.read_parquet(w_path)

    valid_all = win3h[win3h["obs_complete"] & win3h["regime"].isin(cfg.REGIME_ORDER)].copy()
    valid_day = valid_all[valid_all["is_daytime"]].copy()

    print("=" * 88)
    print("T02 — ANALISI EMPIRICA REGIMI A FINESTRE TEMPORALI 3H (2025-2026, Etc/GMT-1)")
    print("=" * 88)
    print(f"Finestre 3h valide totali (24h): {len(valid_all):,} ({valid_all['date'].nunique()} giorni)")
    print(f"Finestre 3h valide diurne (W2-W6, 06-21): {len(valid_day):,}")
    for yr in [2025, 2026]:
        sub_y = valid_all[valid_all["year"] == yr]
        print(f"  Anno {yr}: {len(sub_y):,} blocchi 3h | {sub_y['date'].nunique()} giorni | mesi {sorted(sub_y['month'].unique().tolist())}")

    # 1h vs 3h agreement check
    hm = hourly.merge(win3h[["date", "block_id", "regime"]], on=["date", "block_id"], how="left")
    hm_v = hm[(hm["obs_n15"] >= 3) & hm["regime"].isin(cfg.REGIME_ORDER) & hm["regime_1h_smooth"].isin(cfg.REGIME_ORDER)]
    agree_1h_3h = round(float((hm_v["regime"] == hm_v["regime_1h_smooth"]).mean() * 100.0), 1)
    print(f"Coerenza etichetta 3h vs 1h rolling-3h (n={len(hm_v):,} ore): {agree_1h_3h}%")

    # 1. Seasonal distribution (All 24h and Daytime W2..W6)
    seas_all_cnt = pd.crosstab(valid_all["season"], valid_all["regime"]).reindex(index=cfg.SEASON_ORDER, columns=cfg.REGIME_ORDER, fill_value=0)
    seas_all_pct = (seas_all_cnt.div(seas_all_cnt.sum(axis=1), axis=0) * 100.0).round(1)
    seas_day_cnt = pd.crosstab(valid_day["season"], valid_day["regime"]).reindex(index=cfg.SEASON_ORDER, columns=cfg.REGIME_ORDER, fill_value=0)
    seas_day_pct = (seas_day_cnt.div(seas_day_cnt.sum(axis=1), axis=0) * 100.0).round(1)
    diurnal_pct = (pd.crosstab(valid_all["block_code"], valid_all["regime"], normalize="index").reindex(
        index=[f"W{i}" for i in range(8)], columns=cfg.REGIME_ORDER, fill_value=0.0
    ) * 100.0).round(1)

    print("\n--- 1A. Distribuzione Stagionale R1..R6 — Diurno Operativo W2..W6 (06-21) [%] ---")
    print(seas_day_pct.assign(N_win=seas_day_cnt.sum(axis=1)).to_string())
    print("\n--- 1B. Distribuzione Stagionale R1..R6 — Tutte le 24h W0..W7 [%] ---")
    print(seas_all_pct.assign(N_win=seas_all_cnt.sum(axis=1)).to_string())
    print("\n--- 1C. Ciclo Diurno per Blocco 3h (W0..W7) [%] ---")
    print(diurnal_pct.to_string())

    # R1 thermal vs cold NW & R2 phases
    r1_sub = valid_day[valid_day["regime"] == "R1"]
    r1_split = pd.crosstab(r1_sub["season"], r1_sub["r1_sub"]).reindex(index=cfg.SEASON_ORDER, fill_value=0)
    r2_sub = valid_all[valid_all["regime"] == "R2"]
    r2_phases = r2_sub["r2_phase"].value_counts().to_dict()
    r2_trigs = {
        k: int(r2_sub["r2_triggers"].str.contains(k).sum())
        for k in ["R2a_precip", "R2b_baric", "R2c_shift", "R2d_low"]
    }
    print("\n--- 1D. Sotto-diagnostica R1 (termico vs freddo NW diurno) & R2 (fasi e trigger) ---")
    print(r1_split.to_string())
    print(f"  R2 fasi (24h, n={len(r2_sub)}): {r2_phases}")
    print(f"  R2 trigger (non esclusivi): {r2_trigs}")

    # 2. Physical Synoptic Signatures by Regime (Daytime W2..W6)
    sig_cols = [
        "ws_obs_mean", "wd_obs_vec", "mslp_vada", "dP_NS_syn", "dP_EW_syn",
        "dP_padana_tir", "dP_nw_se", "dT_land_sea", "ws925_vada", "t850_anom",
        "lapse_925_850", "z500_anom", "precip_vada_3h", "cape_nwmed_max", "csi_obs",
    ]
    sig_med = valid_day.groupby("regime")[sig_cols].median().reindex(cfg.REGIME_ORDER).round(2)
    print("\n--- 2. Firme Sinottiche Mediane per Regime (Diurno W2..W6) ---")
    print(sig_med.to_string())

    # Causal 2025->2026 blind synoptic separability check
    sep_res = evaluate_synoptic_separability(win3h)
    print("\n--- 2B. Test Causale Blind (Train 2025 -> Test 2026, SOLO Griglia Sinottica NW-Med 12pt) ---")
    print(f"  Acc 24h={sep_res['test_acc_all24h']:.3f} (Macro-F1={sep_res['test_macro_f1_all24h']:.3f}) | "
          f"Acc Diurno={sep_res['test_acc_daytime']:.3f} (Macro-F1={sep_res['test_macro_f1_daytime']:.3f})")
    print(f"  OvR ROC-AUC Diurno: {sep_res['ovr_roc_auc_daytime']}")

    # 3. Hybrid Days & Intra-Day Transitions (Daytime W2..W6, full 5-block days)
    day_counts = valid_day.groupby("date").size()
    full_dates = sorted(day_counts[day_counts == 5].index)
    fd = valid_day[valid_day["date"].isin(full_dates)].sort_values(["date", "block_id"])

    hyb_rows = []
    trans_counts = pd.DataFrame(0, index=cfg.REGIME_ORDER, columns=cfg.REGIME_ORDER)
    for d, g in fd.groupby("date"):
        regs = g["regime"].tolist()
        for a, b in zip(regs[:-1], regs[1:]):
            trans_counts.loc[a, b] += 1
        uniq_all = set(regs)
        uniq_act = uniq_all - {"R6"}
        seq = compress_seq(regs)
        hyb_rows.append({
            "date": d,
            "season": g["season"].iloc[0],
            "year": int(g["year"].iloc[0]),
            "n_uniq_all": len(uniq_all),
            "n_uniq_active": len(uniq_act),
            "hybrid_any": len(uniq_all) >= 2,
            "hybrid_active": len(uniq_act) >= 2,
            "has_r2": "R2" in uniq_all,
            "seq": seq,
            "seq_active": compress_seq([x for x in regs if x != "R6"]) or "R6_only",
        })
    hyb_df = pd.DataFrame(hyb_rows)
    trans_mat = trans_counts.div(trans_counts.sum(axis=1).replace(0, 1), axis=0)

    hyb_by_seas = hyb_df.groupby("season").agg(
        n_days=("date", "count"),
        hybrid_any_pct=("hybrid_any", lambda s: round(s.mean() * 100.0, 1)),
        hybrid_active_pct=("hybrid_active", lambda s: round(s.mean() * 100.0, 1)),
        days_with_r2_pct=("has_r2", lambda s: round(s.mean() * 100.0, 1)),
        mean_regimes_day=("n_uniq_all", lambda s: round(s.mean(), 2)),
    ).reindex(cfg.SEASON_ORDER)

    print("\n--- 3A. Frequenza Giornate Ibride Diurne (W2..W6, n={} giorni completi) ---".format(len(hyb_df)))
    print(f"  Globale: hybrid_any (>=2 regimi incl. R6) = {hyb_df['hybrid_any'].mean()*100:.1f}% ({hyb_df['hybrid_any'].sum()}/{len(hyb_df)}) | "
          f"hybrid_active (>=2 regimi attivi non-R6) = {hyb_df['hybrid_active'].mean()*100:.1f}% ({hyb_df['hybrid_active'].sum()}/{len(hyb_df)})")
    print(hyb_by_seas.to_string())

    print("\n--- 3B. Top 15 Sequenze Diurne Compresse (attivi non-R6) ---")
    top_seq_act = hyb_df["seq_active"].value_counts().head(15)
    for seq_k, cnt in top_seq_act.items():
        print(f"  {seq_k:26s}: {cnt:3d} giorni ({cnt/len(hyb_df)*100:4.1f}%)")

    # Notable multi-regime frontal chains
    frontal_chains = hyb_df[hyb_df["has_r2"] & hyb_df["hybrid_active"]]["seq_active"].value_counts().head(12)
    print("\n--- 3C. Top Sequenze Frontali Ibride (contenenti R2) ---")
    for seq_k, cnt in frontal_chains.items():
        print(f"  {seq_k:26s}: {cnt:3d} giorni")

    # 4. Overlap Unified v6.1 vs R1..R6
    ov_df, ov_summary = run_unified_v61_overlap(win3h)
    print("\n--- 4A-1. Sovrapposizione Classi Osservate Unified v6.1 vs Pomeriggio W4-W5 (Apr-Ott 2025-2026, n={}) ---".format(len(ov_df)))
    ct_obs = pd.DataFrame(ov_summary["crosstab_v61_obs_vs_pm_dom"]).T
    print(ct_obs.to_string())
    print(f"  [Obs GT] Maestrale 3 classi (n={ov_summary['obs_maestrale_3cls_n']}): "
          f"R1 pomeridiano = {ov_summary['obs_maestrale_3cls_has_r1_pm_pct']}% | "
          f"R1 diurno (W2-W6) = {ov_summary['obs_maestrale_3cls_has_r1_day_pct']}% | "
          f"Copertura routing (R1_day o R5_AM) = {ov_summary['obs_maestrale_3cls_route_v61_pct']}%")
    print(f"  [Obs GT] No Rotazione (n={ov_summary['obs_no_rotazione_n']}): "
          f"R5 mattutino = {ov_summary['obs_no_rotazione_has_r5_am_pct']}% | "
          f"R5 pomeridiano = {ov_summary['obs_no_rotazione_pm_r5_pct']}% | "
          f"Copertura routing (R1_day o R5_AM) = {ov_summary['obs_no_rotazione_route_v61_pct']}%")

    print("\n--- 4A-2. Sovrapposizione Unified v6.1 Live Stage 1 (11:30, OM-only senza MeteoHub) vs W4-W5 ---")
    ct_live = pd.DataFrame(ov_summary["crosstab_v61_live1130_vs_pm_dom"]).T
    print(ct_live.to_string())

    # Detailed tables for 16 June 2026 Maestrale days & 8 Sample days & Extra diagnostic days
    june_notes = dict(cfg.JUNE_2026_MAESTRALE_16)
    june_dates = [d for d, _ in cfg.JUNE_2026_MAESTRALE_16]
    ov_june = ov_df[ov_df["date"].isin(june_dates)].copy()
    ov_june["nota"] = ov_june["date"].map(june_notes)
    print(f"\n--- 4B. Dettaglio 16 Giornate Maestrale Giugno 2026 (trovate {len(ov_june)}/16) ---")
    cols_show = ["date", "W2", "W3", "W4", "W5", "W6", "v61_obs_cls", "v61_cls_11", "v61_p_maes_tot_11", "ws_pm_max", "nota"]
    print(ov_june[cols_show].to_string(index=False))

    ov_samp = ov_df[ov_df["date"].isin(cfg.SAMPLE_DAYS_8)].copy()
    print(f"\n--- 4C. Dettaglio 8 Giorni Campione (GEMINI.md, trovati {len(ov_samp)}/8) ---")
    cols_samp = ["date", "W2", "W3", "W4", "W5", "W6", "seq_day", "v61_obs_cls", "v61_cls_11", "v61_p_v61scope_11", "ws_pm_max"]
    print(ov_samp[cols_samp].to_string(index=False))

    print("\n--- 4D. Dettaglio 3 Giorni Diagnostici Extra (incl. Fronte 31/12/2026 T01) ---")
    extra_records = []
    for d, note in cfg.EXTRA_DIAGNOSTIC_DAYS:
        gw = win3h[(win3h["date"] == d) & (win3h["is_daytime"])].sort_values("block_id")
        regs_d = {r["block_code"]: f"{r['regime']}({r['r2_phase'] or r['r1_sub'] or ''})".rstrip("()") for _, r in gw.iterrows()}
        ov_row = ov_df[ov_df["date"] == d]
        v61_o = ov_row["v61_obs_cls"].iloc[0] if len(ov_row) else "out_of_season/live"
        v61_l = ov_row["v61_cls_11"].iloc[0] if len(ov_row) else "out_of_season/live"
        extra_records.append({"date": d, "note": note, "windows": regs_d, "v61_obs_cls": v61_o, "v61_cls_11": v61_l})
        print(f"  {d} | {regs_d} | obs_v61={v61_o} | live_om={v61_l} | {note}")

    # 5. Threshold sensitivity check
    sens = threshold_sensitivity_check(win3h)
    print("\n--- 5. Sensibilita Soglie (24h complete windows) ---")
    for s in sens:
        print(f"  {s['scenario']:18s} | agree={s['agree_with_baseline_pct']:5.1f}% | {s['shares_pct']}")

    # Plot 4-panel figure
    png_path = os.path.join(cfg.OUT_DIR, "t02_regimes_overview_2025_2026.png")
    make_diagnostic_figure(win3h, ov_df, trans_mat, sep_res, png_path)
    print(f"\n[SAVED] {png_path}")

    # Save machine-readable JSON summary
    summary = {
        "coverage": {
            "n_windows_3h_all24h": int(len(valid_all)),
            "n_windows_3h_daytime": int(len(valid_day)),
            "n_days_valid_any": int(valid_all["date"].nunique()),
            "n_days_complete_daytime": int(len(hyb_df)),
            "agree_1h_vs_3h_pct": agree_1h_3h,
        },
        "seasonal_daytime_pct": seas_day_pct.to_dict(orient="index"),
        "seasonal_all24h_pct": seas_all_pct.to_dict(orient="index"),
        "diurnal_pct": diurnal_pct.to_dict(orient="index"),
        "r1_thermal_vs_cold_daytime": r1_split.to_dict(orient="index"),
        "r2_phases_24h": r2_phases,
        "r2_triggers_24h": r2_trigs,
        "synoptic_signatures_daytime_median": sig_med.to_dict(orient="index"),
        "synoptic_separability_blind_2026": sep_res,
        "hybrid_days": {
            "n_days_complete_daytime": int(len(hyb_df)),
            "hybrid_any_pct": round(float(hyb_df["hybrid_any"].mean() * 100.0), 1),
            "hybrid_active_pct": round(float(hyb_df["hybrid_active"].mean() * 100.0), 1),
            "by_season": hyb_by_seas.to_dict(orient="index"),
            "top_sequences_active": top_seq_act.to_dict(),
            "top_frontal_chains": frontal_chains.to_dict(),
            "transition_matrix_daytime_pct": (trans_mat * 100.0).round(1).to_dict(orient="index"),
        },
        "unified_v61_overlap": ov_summary,
        "june_2026_16_days": ov_june[cols_show].to_dict(orient="records"),
        "sample_days_8": ov_samp[cols_samp].to_dict(orient="records"),
        "extra_diagnostic_days": extra_records,
        "threshold_sensitivity": sens,
    }
    json_path = os.path.join(cfg.OUT_DIR, "t02_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[SAVED] {json_path}")


if __name__ == "__main__":
    main()

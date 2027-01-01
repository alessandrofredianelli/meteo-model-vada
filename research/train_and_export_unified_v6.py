"""
Unified Strategic + Short-Term HGBR Nowcaster v6.1 — Training, Benchmark & Export
=================================================================================
Upgrades v6.0 by adding the leak-free 2-year `MM_HGBR` corrector (`ws_corr_fut`) as a
4th explicit candidate in the fold-internal L1 simplex alongside:
  - Short (`+15m, +30m, +60m`): `[Delta-Obs HGBR, Strategic-Residual HGBR, Strategic Base, MM_HGBR]`
  - Medium (`+90m, +120m, +180m, +240m`): `[Strategic-Residual HGBR, Direct-Level HGBR, Strategic Base, MM_HGBR]`
Weights for `same-airmass` vs `cross-front / pre-rotation` and split-conformal band
factors `(c50, c80)` are learned strictly inside each training fold (inner 3-fold GroupKFold).

Exports 100% Out-of-Fold 2026 predictions (`research/output/unified_v61_2026_oof.joblib`)
for direct integration into the real-time 15-minute operational simulator.
"""
import os
import sys
import time
import joblib
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, "research", "output")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unified_strategic_nowcaster_v6 as u6
import short_term_hgbr_engine as eng
import build_realtime_simulator_2026 as sim

HORIZONS_MIN = eng.HORIZONS_MIN      # [15, 30, 60, 90, 120, 180, 240]
SHORT_HORIZONS = eng.SHORT_HORIZONS  # {15, 30, 60}


def fit_simplex_l1_k4(P_cols: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact grid (step 0.10) + Nelder-Mead polish over 4-simplex minimizing MAE."""
    best_w = np.array([0.25, 0.25, 0.25, 0.25])
    best_mae = float(np.mean(np.abs(P_cols @ best_w - y)))
    for i in range(11):
        w0 = i * 0.10
        for j in range(11 - i):
            w1 = j * 0.10
            for k in range(11 - i - j):
                w2 = k * 0.10
                w3 = max(0.0, 1.0 - w0 - w1 - w2)
                w = np.array([w0, w1, w2, w3])
                mae = float(np.mean(np.abs(P_cols @ w - y)))
                if mae < best_mae:
                    best_mae = mae
                    best_w = w
    # Polish around best_w in log-simplex space
    z0 = np.log(np.clip(best_w, 1e-3, 1.0))
    def obj(z):
        e = np.exp(z - np.max(z))
        w = e / np.sum(e)
        return float(np.mean(np.abs(P_cols @ w - y)))
    res = minimize(obj, z0, method="Nelder-Mead", options={"maxiter": 250})
    e = np.exp(res.x - np.max(res.x))
    w_pol = e / np.sum(e)
    return w_pol if float(np.mean(np.abs(P_cols @ w_pol - y))) < best_mae else best_w


class UnifiedV61HorizonModel:
    """4-anchor hybrid HGBR model per horizon with regime-aware simplex & split-conformal bands."""
    def __init__(self, h_min: int, feat_idx: list[int]):
        self.h_min = h_min
        self.is_short = h_min in SHORT_HORIZONS
        self.feat_idx = feat_idx
        self.m1 = None
        self.m2 = None
        self.w_same = np.array([0.35, 0.35, 0.15, 0.15])
        self.w_cross = np.array([0.20, 0.40, 0.25, 0.15])
        self.c50 = 1.0
        self.c80 = 1.0

    def _make_pair(self):
        params = u6.HGBR_PARAMS_SHORT if self.is_short else u6.HGBR_PARAMS_MED
        return HistGradientBoostingRegressor(**params), HistGradientBoostingRegressor(**params)

    def _fit_pair_and_predict(self, X_tr, ws_t0_tr, strat_tr, y_tr, X_va, ws_t0_va, strat_va):
        m1, m2 = self._make_pair()
        if self.is_short:
            m1.fit(X_tr, y_tr - ws_t0_tr)
            m2.fit(X_tr, y_tr - strat_tr)
            p1 = np.clip(ws_t0_va + m1.predict(X_va), 0.0, None)
            p2 = np.clip(strat_va + m2.predict(X_va), 0.0, None)
        else:
            m1.fit(X_tr, y_tr - strat_tr)
            m2.fit(X_tr, y_tr)
            p1 = np.clip(strat_va + m1.predict(X_va), 0.0, None)
            p2 = np.clip(m2.predict(X_va), 0.0, None)
        return m1, m2, p1, p2

    def fit(self, X_all: np.ndarray, meta_df: pd.DataFrame, corr_fut: np.ndarray):
        X = X_all[:, self.feat_idx]
        y = meta_df["ws_fut"].values
        ws_t0 = meta_df["ws_t0"].values
        strat_f = meta_df["ws_strat_fut"].values
        corr_safe = np.where(np.isfinite(corr_fut), corr_fut, strat_f)
        groups = meta_df["date"].values
        w_same_arr = meta_df["w_same"].values
        cross_arr = meta_df["cross_rot"].values

        gkf = GroupKFold(n_splits=3)
        p1_oof = np.zeros(len(y))
        p2_oof = np.zeros(len(y))
        for itr, iva in gkf.split(X, y, groups):
            _, _, p1_v, p2_v = self._fit_pair_and_predict(
                X[itr], ws_t0[itr], strat_f[itr], y[itr],
                X[iva], ws_t0[iva], strat_f[iva]
            )
            p1_oof[iva] = p1_v
            p2_oof[iva] = p2_v

        P_cand = np.column_stack([p1_oof, p2_oof, strat_f, corr_safe])
        same_mask = (w_same_arr >= 0.50) & (cross_arr == 0.0)
        cross_mask = ~same_mask
        self.w_same = fit_simplex_l1_k4(P_cand[same_mask], y[same_mask]) if same_mask.sum() >= 100 else fit_simplex_l1_k4(P_cand, y)
        self.w_cross = fit_simplex_l1_k4(P_cand[cross_mask], y[cross_mask]) if cross_mask.sum() >= 100 else self.w_same.copy()

        g_same = np.where(cross_arr == 1.0, 0.0, np.clip(w_same_arr, 0.0, 1.0))[:, None]
        w_eff = g_same * self.w_same[None, :] + (1.0 - g_same) * self.w_cross[None, :]
        pred_oof = np.sum(P_cand * w_eff, axis=1)

        res_abs = np.abs(y - pred_oof)
        hw50_b = np.maximum(meta_df["hw50_base"].values, 0.5)
        hw80_b = np.maximum(meta_df["hw80_base"].values, 0.8)
        self.c50 = float(np.clip(np.nanquantile(res_abs / hw50_b, 0.50), 0.25, 1.15))
        self.c80 = float(np.clip(np.nanquantile(res_abs / hw80_b, 0.80), 0.25, 1.15))

        self.m1, self.m2 = self._make_pair()
        if self.is_short:
            self.m1.fit(X, y - ws_t0)
            self.m2.fit(X, y - strat_f)
        else:
            self.m1.fit(X, y - strat_f)
            self.m2.fit(X, y)
        return self

    def predict(self, X_all: np.ndarray, meta_df: pd.DataFrame, corr_fut: np.ndarray):
        X = X_all[:, self.feat_idx]
        ws_t0 = meta_df["ws_t0"].values
        strat_f = meta_df["ws_strat_fut"].values
        corr_safe = np.where(np.isfinite(corr_fut), corr_fut, strat_f)
        w_same_arr = meta_df["w_same"].values
        cross_arr = meta_df["cross_rot"].values

        if self.is_short:
            p1 = np.clip(ws_t0 + self.m1.predict(X), 0.0, None)
            p2 = np.clip(strat_f + self.m2.predict(X), 0.0, None)
        else:
            p1 = np.clip(strat_f + self.m1.predict(X), 0.0, None)
            p2 = np.clip(self.m2.predict(X), 0.0, None)

        P_cand = np.column_stack([p1, p2, strat_f, corr_safe])
        g_same = np.where(cross_arr == 1.0, 0.0, np.clip(w_same_arr, 0.0, 1.0))[:, None]
        w_eff = g_same * self.w_same[None, :] + (1.0 - g_same) * self.w_cross[None, :]
        med = np.sum(P_cand * w_eff, axis=1)
        hw50 = np.maximum(meta_df["hw50_base"].values * self.c50, 0.35)
        hw80 = np.maximum(meta_df["hw80_base"].values * self.c80, hw50 + 0.25)
        return med, hw50, hw80


def main():
    t0_wall = time.time()
    df, folds, curves, ic12_curves, wrf12_curves, series_15m, sir_15m, oof_by_cp = u6.build_or_load_strategic_oof()
    alphas_same, alphas_cross, shrinks = sim.calibrate_regime_aware_nowcast(df, curves, series_15m, oof_by_cp)
    nwp15_map = eng.compute_leakfree_corrector_15m(set(df["date"]))
    day_packs, cp_for_q, cp_interp = eng.build_15m_panel(
        df, folds, curves, wrf12_curves, series_15m, sir_15m, oof_by_cp, nwp15_map
    )

    all_feat_names = eng.CORE_FEATURES + eng.EXTRA_2026_SIR_WRF_FEATURES
    full_idx = list(range(len(all_feat_names)))
    idx_corr_fut = eng.CORE_FEATURES.index("ws_corr_fut")

    print(f"\n[Unified v6.1] Running 5-Fold Day-Grouped OOF across {len(HORIZONS_MIN)} horizons (4-anchor simplex)...", flush=True)
    results_by_h = {}
    c50_by_h, c80_by_h = {}, {}
    weights_log = {}

    # Also store per-(date, q0) 2026 OOF predictions for simulator integration
    # q0 in [10 (08:30)] + range(12, 49) (09:00..18:00 every 15m)
    sim_q0_set = {10} | set(range(12, 49))
    preds_2026_sim = {}  # date -> q0 -> dict(h_min -> round(val, 1))

    for h_min in HORIZONS_MIN:
        th = time.time()
        X, meta = eng.extract_horizon_dataset(day_packs, cp_for_q, cp_interp, h_min)
        corr_fut = X[:, idx_corr_fut]
        dt_hr = h_min / 60.0

        p_static = meta["ws_strat_fut"].values
        a_s = eng.interp_alpha(alphas_same, dt_hr)
        a_c = eng.interp_alpha(alphas_cross, dt_hr)
        a_eff = meta["w_same"].values * a_s + (1.0 - meta["w_same"].values) * a_c
        p_persist = np.clip(p_static + a_eff * meta["e0_30m"].values, 0.0, None)

        p_v61 = np.zeros(len(meta))
        hw50_v61 = np.zeros(len(meta))
        hw80_v61 = np.zeros(len(meta))
        fold_c50, fold_c80, fold_ws, fold_wc = [], [], [], []

        for f in range(5):
            tr_m = (meta["fold"].values != f)
            te_m = (meta["fold"].values == f)
            mdl = UnifiedV61HorizonModel(h_min, full_idx).fit(
                X[tr_m], meta.loc[tr_m].reset_index(drop=True), corr_fut[tr_m]
            )
            pm, h50, h80 = mdl.predict(
                X[te_m], meta.loc[te_m].reset_index(drop=True), corr_fut[te_m]
            )
            p_v61[te_m] = pm
            hw50_v61[te_m] = h50
            hw80_v61[te_m] = h80
            fold_c50.append(mdl.c50)
            fold_c80.append(mdl.c80)
            fold_ws.append(mdl.w_same)
            fold_wc.append(mdl.w_cross)

        c50_by_h[h_min] = round(float(np.mean(fold_c50)), 3)
        c80_by_h[h_min] = round(float(np.mean(fold_c80)), 3)
        weights_log[h_min] = {
            "w_same": [round(float(x), 2) for x in np.mean(fold_ws, axis=0)],
            "w_cross": [round(float(x), 2) for x in np.mean(fold_wc, axis=0)],
        }

        meta_out = meta.copy()
        meta_out["p_static"]  = p_static
        meta_out["p_persist"] = p_persist
        meta_out["p_v61"]     = p_v61
        meta_out["hw50_v61"]  = hw50_v61
        meta_out["hw80_v61"]  = hw80_v61
        results_by_h[h_min] = meta_out

        # Populate simulator lookup for 2026
        m26_sim = meta_out[(meta_out["year"] == 2026) & (meta_out["q0"].isin(sim_q0_set))]
        for d_str, q0_v, pv in zip(m26_sim["date"].values, m26_sim["q0"].values, m26_sim["p_v61"].values):
            preds_2026_sim.setdefault(d_str, {}).setdefault(int(q0_v), {})[h_min] = round(float(pv), 1)

        m26 = meta_out[meta_out["year"] == 2026]
        y26 = m26["ws_fut"].values
        st_m = (y26 >= 15.0)
        rot_m = (m26["regime"].values == "maestrale_rotazione")
        j16_vals = [float(np.mean(np.abs(g["p_v61"] - g["ws_fut"]))) for _, g in m26[m26["date"].isin(u6.JUNE_DATES)].groupby("date")]
        s8_vals  = [float(np.mean(np.abs(g["p_v61"] - g["ws_fut"]))) for _, g in m26[m26["date"].isin(u6.SAMPLE_DAYS)].groupby("date")]
        cov50 = float(np.mean(np.abs(y26 - m26["p_v61"].values) <= m26["hw50_v61"].values) * 100)
        cov80 = float(np.mean(np.abs(y26 - m26["p_v61"].values) <= m26["hw80_v61"].values) * 100)
        print(
            f"  +{h_min:3d}m | All26:{np.mean(np.abs(m26['p_v61']-y26)):.2f} | Forti:{np.mean(np.abs(m26.loc[st_m,'p_v61']-y26[st_m])):.2f} | "
            f"Rot18:{np.mean(np.abs(m26.loc[rot_m,'p_v61']-y26[rot_m])):.2f} | Jun16:{np.mean(j16_vals):.2f} | 8Samp:{np.mean(s8_vals):.2f} | "
            f"Cov={cov50:.0f}%/{cov80:.0f}% | wS={weights_log[h_min]['w_same']} wC={weights_log[h_min]['w_cross']} ({time.time()-th:.1f}s)",
            flush=True,
        )

    # Build clean summary tables
    gh_v5_ref = {
        60:  {"All26": 1.68, "Forti": 2.04, "Jun16": 1.66, "8Samp": 1.57},
        120: {"All26": 1.91, "Forti": 2.41, "Jun16": 2.05, "8Samp": 1.84},
        180: {"All26": 1.99, "Forti": 2.63, "Jun16": 2.19, "8Samp": 2.08},
        240: {"All26": 2.01, "Forti": 2.66, "Jun16": 2.21, "8Samp": 2.14},
    }
    rows = []
    for h_min in HORIZONS_MIN:
        m26 = results_by_h[h_min]
        m26 = m26[m26["year"] == 2026]
        y = m26["ws_fut"].values
        strong = y >= 15.0
        is_rot = (m26["regime"].values == "maestrale_rotazione")
        is_cross = is_rot & (m26["cross_rot"].values == 1.0)
        def davg(dlist, col):
            vs = [float(np.mean(np.abs(g[col] - g["ws_fut"]))) for _, g in m26[m26["date"].isin(dlist)].groupby("date")]
            return round(float(np.mean(vs)), 2) if vs else np.nan
        for lbl, col in [("Strat_Static", "p_static"), ("Strat_Persist", "p_persist"), ("Unified_v6.1_OOF", "p_v61")]:
            ae = np.abs(m26[col].values - y)
            rows.append({
                "Lead": f"+{h_min}m", "Modello": lbl,
                "All26": round(float(np.mean(ae)), 2),
                "Forti>=15": round(float(np.mean(ae[strong])), 2),
                "Rot18": round(float(np.mean(ae[is_rot])), 2),
                "Rot_Cross": round(float(np.mean(ae[is_cross])), 2) if is_cross.any() else np.nan,
                "Jun16": davg(u6.JUNE_DATES, col),
                "8Samp": davg(u6.SAMPLE_DAYS, col),
            })
        if h_min in gh_v5_ref:
            r = gh_v5_ref[h_min]
            rows.append({
                "Lead": f"+{h_min}m", "Modello": "GitHub_v5_ref*",
                "All26": r["All26"], "Forti>=15": r["Forti"],
                "Rot18": np.nan, "Rot_Cross": np.nan,
                "Jun16": r["Jun16"], "8Samp": r["8Samp"],
            })
    sum_df = pd.DataFrame(rows)

    # Per-day tables for 8 Sample Days + 03/07 and 16 June Days
    s8_rows = []
    for d_str in u6.SAMPLE_DAYS + ["2026-07-03"]:
        r = {"Data": d_str}
        for h_m, tag in [(60, "+1h"), (120, "+2h"), (180, "+3h")]:
            sd = results_by_h[h_m]
            sd = sd[sd["date"] == d_str]
            r[f"Per_{tag}"] = round(float(np.mean(np.abs(sd["p_persist"] - sd["ws_fut"]))), 2)
            r[f"v61_{tag}"] = round(float(np.mean(np.abs(sd["p_v61"] - sd["ws_fut"]))), 2)
        s8_rows.append(r)
    s8_df = pd.DataFrame(s8_rows)

    j16_rows = []
    for d_str, nota in u6.JUNE_MAESTRALE_DAYS:
        r = {"Data": d_str, "Nota": nota[:22]}
        for h_m, tag in [(60, "+1h"), (120, "+2h"), (180, "+3h")]:
            sd = results_by_h[h_m]
            sd = sd[sd["date"] == d_str]
            r[f"Per_{tag}"] = round(float(np.mean(np.abs(sd["p_persist"] - sd["ws_fut"]))), 2)
            r[f"v61_{tag}"] = round(float(np.mean(np.abs(sd["p_v61"] - sd["ws_fut"]))), 2)
        j16_rows.append(r)
    j16_df = pd.DataFrame(j16_rows)

    print("\n================ CONFRONTO FINALE UNIFIED v6.1 ================")
    print(sum_df.to_string(index=False))
    print("\n--- 8 GIORNI CAMPIONE + 03/07 (Persist vs Unified v6.1) ---")
    print(s8_df.to_string(index=False))

    out_jb = os.path.join(OUT_DIR, "unified_v61_2026_oof.joblib")
    joblib.dump({
        "horizons": HORIZONS_MIN,
        "preds_2026_sim": preds_2026_sim,
        "c50_by_h": c50_by_h,
        "c80_by_h": c80_by_h,
        "weights_log": weights_log,
        "sum_df": sum_df,
        "s8_df": s8_df,
        "j16_df": j16_df,
    }, out_jb)
    sum_df.to_csv(os.path.join(OUT_DIR, "unified_v61_benchmark_2026.csv"), index=False)
    print(f"\n[OK] Exported Unified v6.1 OOF payload to {out_jb} in {time.time()-t0_wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()

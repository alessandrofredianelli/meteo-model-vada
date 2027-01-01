"""
Unified Strategic + Short-Term Nowcaster (v6 Prototype — Exploratory Research)
==============================================================================
Fuses:
  1) Strategic Multi-Model Brain (5 user regimes, WRF 1.5 + MOLOCH + AROME + ICON
     + ICON-2I-EPS 20m + ICON-2I-ASSIM 3D + Vada + 4 SIR sentinels, 3-class hourly
     direction P(NW)/P(NE), dedicated timing t_rotazione / t_win_start / t_win_end)
  2) v5-style Non-Linear Short-Term Nowcaster (HistGradientBoostingRegressor at 15-min
     cadence across horizons +15m, +30m, +60m, +90m, +120m, +180m, +240m, fading
     smoothly back onto the strategic curve at +300m).

Explicit Rules & Parameters (GEMINI.md Rule 1 & Rule 4):
  - Timezone: strictly Italian solar time (`Etc/GMT-1`, UTC+1, never CEST).
  - Grid: 15-minute steps, daytime window `08:00 -> 20:00` (`49` slots/day).
  - Horizons: `HORIZONS_MIN = [15, 30, 60, 90, 120, 180, 240]`, `FADE_END_MIN = 300`.
  - Hybrid Branching per Horizon:
      * Short (`+15m, +30m, +60m`): convex blend of `Delta-Obs` HGBR (`y_fut - ws_t0`)
        and `Strategic-Residual` HGBR (`y_fut - ws_strat_fut`).
      * Medium (`+90m, +120m, +180m, +240m`): convex blend of `Strategic-Residual` HGBR
        and `Direct-Level Regime-Clock` HGBR (`y_fut`, preventing pre-rotation lull drag).
      * Convex blend weights & split-conformal quantile scales (`c50, c80`) are learned
        strictly inside each training fold (zero test leakage).
  - Validation Protocols:
      * Protocol A (5-Fold Stratified Day-Grouped OOF across 415 days of 2025+2026):
        exact same 5 day-folds across Stage 1, Stage 2, and Stage 3 -> 100% OOF.
      * Protocol B (Strict Temporal Blind Split: Train 2025 ONLY -> Test 2026 Blind)
        to verify zero year-overfitting and compare head-to-head with GitHub `Nowcaster v5`
        on All 2026, Strong >= 15 kn, 16 June 2026 Maestrale days, 8 Sample days,
        and 18 `maestrale_rotazione` days (pre-rotation vs post-rotation).
"""
import os
import sys
import json
import time
import glob
import joblib
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR  = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profiler_v2_2025_2026 as p2
import build_realtime_simulator_2026 as sim
import validate_timing_direction_lull as td

CACHE_STRAT_NPZ = os.path.join(OUT_DIR, "strategic_oof_2025_2026.npz")

# Explicit hyperparameters & horizons (GEMINI.md Rule 4)
HORIZONS_MIN = [15, 30, 60, 90, 120, 180, 240]
SHORT_HORIZONS = {15, 30, 60}
FADE_END_MIN = 300

HGBR_PARAMS_SHORT = dict(
    loss="squared_error",
    max_iter=220,
    max_depth=4,
    learning_rate=0.045,
    min_samples_leaf=45,
    l2_regularization=4.0,
    random_state=42,
)
HGBR_PARAMS_MED = dict(
    loss="squared_error",
    max_iter=240,
    max_depth=4,
    learning_rate=0.04,
    min_samples_leaf=50,
    l2_regularization=5.0,
    random_state=42,
)
HGBR_PARAMS_Q60 = dict(
    loss="quantile",
    quantile=0.58,
    max_iter=240,
    max_depth=4,
    learning_rate=0.04,
    min_samples_leaf=50,
    l2_regularization=5.0,
    random_state=42,
)

SAMPLE_DAYS = [
    "2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
    "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08",
]
JUNE_MAESTRALE_DAYS = [
    ("2026-06-01", "maestrale debole"),
    ("2026-06-04", "maestrale debole"),
    ("2026-06-05", "maestrale discreto"),
    ("2026-06-06", "maestrale debole"),
    ("2026-06-07", "maestrale debole"),
    ("2026-06-11", "maestrale discreto"),
    ("2026-06-12", "maestrale debole"),
    ("2026-06-14", "maestrale debole"),
    ("2026-06-20", "maestrale debole"),
    ("2026-06-21", "maestrale debole"),
    ("2026-06-22", "maestrale forte discontinuo"),
    ("2026-06-23", "maestrale discreto"),
    ("2026-06-25", "maestrale debole in crescendo -> discreto"),
    ("2026-06-26", "maestrale debole"),
    ("2026-06-27", "maestrale debole"),
    ("2026-06-29", "maestrale forte"),
]
JUNE_DATES = [d for d, _ in JUNE_MAESTRALE_DAYS]


CACHE_INPUTS_JOBLIB = os.path.join(OUT_DIR, "strategic_inputs_2025_2026.joblib")


def build_or_load_strategic_oof():
    """
    Build or load the 100% Out-of-Fold Strategic Brain predictions across ALL 415 days
    (2025 + 2026) and all 14 operational checkpoints, using the exact 5 stratified folds.
    """
    t0_wall = time.time()
    if os.path.exists(CACHE_INPUTS_JOBLIB):
        inp = joblib.load(CACHE_INPUTS_JOBLIB)
        df = inp["df"]
        folds = inp["folds"]
        curves = inp["curves"]
        ic12_curves = inp["ic12_curves"]
        wrf12_curves = inp["wrf12_curves"]
        series_15m = inp["series_15m"]
        sir_15m = inp["sir_15m"]
        dir_hourly = inp["dir_hourly"]
    else:
        df, curves = p2.build_causal_dataset_v2()
        eve_df, ic12_curves, wrf12_curves = sim.load_12z_evening_runs()
        df = df.merge(eve_df, on="date", how="left")

        dates_all = set(df["date"])
        dates_2026 = set(df[df["year"] == 2026]["date"])
        v_grp, series_15m, cs_by_hr = sim.load_vada_15m_series(dates_all)
        sir_grp, sir_15m = sim.load_sir_15m_2026(dates_2026)
        df = sim.extract_causal_obs_features(df, v_grp, cs_by_hr, sir_grp)

        tdf, dir_hourly = td.load_nwp_hourly_direction_and_timing(dates_all)
        df = df.merge(tdf, on="date", how="left")
        df["doy"] = pd.to_datetime(df["date"]).dt.dayofyear
        df["cos_solstice"] = np.cos(2 * np.pi * (df["doy"] - 172) / 365.0)
        df["t_rot_h"] = df["t_rotazione"].map(td.hm_to_hr)
        df["t_ws_h"]  = df["t_win_start"].map(td.hm_to_hr)
        df["t_we_h"]  = df["t_win_end"].map(td.hm_to_hr)

        n_tmp = len(df)
        folds = np.zeros(n_tmp, dtype=int)
        for (yr, k), idxs in df.groupby(["year", "y_idx"]).groups.items():
            for j, idx in enumerate(sorted(idxs)):
                folds[idx] = j % 5

        joblib.dump({
            "df": df, "folds": folds, "curves": curves,
            "ic12_curves": ic12_curves, "wrf12_curves": wrf12_curves,
            "series_15m": series_15m, "sir_15m": sir_15m, "dir_hourly": dir_hourly,
        }, CACHE_INPUTS_JOBLIB)

    n = len(df)
    y_all = df["y_idx"].values
    m26 = (df["year"].values == 2026)

    if os.path.exists(CACHE_STRAT_NPZ):
        z = np.load(CACHE_STRAT_NPZ, allow_pickle=True)
        cached_dates = list(z["dates"])
        if cached_dates == df["date"].tolist():
            oof_by_cp = {}
            for cp in sim.CHECKPOINTS:
                cid = cp["id"]
                oof_by_cp[cid] = {
                    k: z[f"{cid}__{k}"]
                    for k in ["P", "med", "hw50", "hw80", "nw", "ne", "tr", "tws", "twe"]
                }
            print(f"[Cache] Loaded strategic OOF for {n} days x 14 checkpoints in {time.time()-t0_wall:.1f}s", flush=True)
            return df, folds, curves, ic12_curves, wrf12_curves, series_15m, sir_15m, oof_by_cp

    print(f"[Strategic OOF] Computing 5-Fold OOF across {n} days x {len(sim.CHECKPOINTS)} checkpoints...", flush=True)
    oof_by_cp = {}
    save_dict = {"dates": np.array(df["date"].tolist()), "folds": folds}

    for cp in sim.CHECKPOINTS:
        cid = cp["id"]
        f_comm, f_26_extra, f_bif = sim.get_checkpoint_features(cp)
        f_comm = [c for c in f_comm if c in df.columns]
        f_26   = f_comm + [c for c in f_26_extra if c in df.columns]
        f_bif  = [c for c in f_bif if c in df.columns]

        P_oof  = np.zeros((n, len(p2.CLASSES)))
        med_o  = np.zeros((n, len(p2.HOURS_CURVE)))
        hw50_o = np.zeros((n, len(p2.HOURS_CURVE)))
        hw80_o = np.zeros((n, len(p2.HOURS_CURVE)))
        nw_o   = np.zeros((n, len(p2.HOURS_CURVE)))
        ne_o   = np.zeros((n, len(p2.HOURS_CURVE)))
        trot_o = np.zeros(n)
        tws_o  = np.zeros(n)
        twe_o  = np.zeros(n)

        for f in range(5):
            tr = folds != f
            te = folds == f
            df_tr = df.loc[tr].reset_index(drop=True)
            df_te = df.loc[te].reset_index(drop=True)
            y_tr  = y_all[tr]

            clf_pool = p2.RegularizedSoftmaxClassifier(l2=5.0, class_power=0.45).fit(df_tr[f_comm].values, y_tr)
            P_te_pool = clf_pool.predict_proba(df_te[f_comm].values)

            tr26 = tr & m26
            te26_local = (df_te["year"].values == 2026)
            if tr26.sum() >= 50 and te26_local.any() and len(f_26) > len(f_comm):
                clf_26 = p2.RegularizedSoftmaxClassifier(l2=6.0, class_power=0.35).fit(df.loc[tr26, f_26].values, y_all[tr26])
                P_te_26 = clf_26.predict_proba(df_te[f_26].values)
                P_te_base = P_te_pool.copy()
                P_te_base[te26_local] = 0.45 * P_te_pool[te26_local] + 0.55 * P_te_26[te26_local]
                P_te_base[te26_local, 4] = np.maximum(P_te_base[te26_local, 4], 0.85 * P_te_pool[te26_local, 4])
                P_te_base[te26_local] /= P_te_base[te26_local].sum(axis=1, keepdims=True)
            else:
                P_te_base = P_te_pool

            bif_tr = np.isin(y_tr, [3, 4])
            P_te = p2.apply_bifurcation_specialist(
                P_te_base, df_tr.loc[bif_tr, f_bif].values, (y_tr[bif_tr] == 4).astype(int), df_te[f_bif].values,
                blend_w=0.70 if cp["has_eps"] else 0.50, mass_gate=0.12
            )
            P_oof[te] = P_te

            P_tr_oof = p2.compute_inner_oof_proba(df_tr, f_comm, f_bif, y_tr, n_inner=3, use_specialist=True)
            s2 = p2.CalibratedTwoStageCurveModel(alpha=20.0).fit(df_tr, P_tr_oof, curves)
            m_, l25_, h75_, l10_, h90_, _ = s2.predict(df_te, P_te, curves)
            med_o[te]  = m_
            hw50_o[te] = 0.5 * (h75_ - l25_)
            hw80_o[te] = 0.5 * (h90_ - l10_)

            dmod = td.HourlyDirectionClassifier(l2=6.0).fit(df_tr, P_tr_oof, curves, dir_hourly, cid, cp["has_eps"])
            nw_f, ne_f = dmod.predict_proba(df_te, P_te, dir_hourly, cid, cp["has_eps"])
            nw_o[te], ne_o[te] = nw_f, ne_f

            tmod = td.TimingModelSuite().fit(df_tr, cp)
            tr_f, tws_f, twe_f = tmod.predict(df_te)
            trot_o[te], tws_o[te], twe_o[te] = tr_f, tws_f, twe_f

        oof_by_cp[cid] = {
            "P": P_oof, "med": med_o, "hw50": hw50_o, "hw80": hw80_o,
            "nw": nw_o, "ne": ne_o, "tr": trot_o, "tws": tws_o, "twe": twe_o,
        }
        for k, arr in oof_by_cp[cid].items():
            save_dict[f"{cid}__{k}"] = arr
        print(f"  Done {cid} ({time.time()-t0_wall:.1f}s)", flush=True)

    np.savez_compressed(CACHE_STRAT_NPZ, **save_dict)
    print(f"[Strategic OOF] Saved cache to {CACHE_STRAT_NPZ}", flush=True)
    return df, folds, curves, ic12_curves, wrf12_curves, series_15m, sir_15m, oof_by_cp


if __name__ == "__main__":
    build_or_load_strategic_oof()

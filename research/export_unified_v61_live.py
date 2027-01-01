"""
Export Frozen Production Artifacts for `Unified v6.1` (Cloud Run Live Service)
==============================================================================
Trains Stage 1 (5-regime + bifurcation specialist), Stage 2 (curve, 3-class direction,
timing suite, split-conformal bands), Stage 3 (7-horizon Hybrid HGBR + 4-anchor simplex),
and a clean version-matched `MM_HGBR` corrector on the full validated dataset, serializing
ONLY plain Python dicts/arrays + standard `sklearn` estimators (zero dependency on `research/`).

Output:
  - `cloud_run_v61/models/unified_v61_artifacts.joblib`
"""
import os
import sys
import time
import joblib
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_MODELS_DIR = os.path.join(BASE_DIR, "cloud_run_v61", "models")
os.makedirs(OUT_MODELS_DIR, exist_ok=True)
OUT_ARTIFACT = os.path.join(OUT_MODELS_DIR, "unified_v61_artifacts.joblib")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profiler_v2_2025_2026 as p2
import build_realtime_simulator_2026 as sim
import validate_timing_direction_lull as td
import unified_strategic_nowcaster_v6 as u6
import short_term_hgbr_engine as eng
import train_and_export_unified_v6 as v61


def _pack_softmax(clf):
    return {"med": clf.med, "mu": clf.mu, "sd": clf.sd, "W": clf.W, "b": clf.b}


def _pack_binary(clf):
    return {"med": clf.med, "mu": clf.mu, "sd": clf.sd, "w": clf.w, "b": clf.b}


def _pack_ridge(mdl):
    return {"med": mdl.med, "mu": mdl.mu, "sd": mdl.sd, "coef": mdl.coef, "intercept": float(mdl.intercept)}


def fit_clean_mm_hgbr_corrector():
    """Refit MM_HGBR corrector on 2024-2025 with current sklearn version (zero ABI warning)."""
    old_art = joblib.load(os.path.join(BASE_DIR, "src", "corrector_mm_hgbr_artifacts.joblib"))
    mm_feats = list(old_art["features"])
    alpha_pk = float(old_art.get("peak_blend_weight", 0.65))

    nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp["dt"] = pd.to_datetime(nwp["time_solare"])
    nwp = nwp.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    for tag, suf in [("AR25", "meteofrance_arome_france"), ("ICON", "italia_meteo_arpae_icon_2i")]:
        rr = np.deg2rad(nwp[f"wind_direction_10m_{suf}"])
        nwp[f"ws_{tag}"] = nwp[f"wind_speed_10m_{suf}"]
        nwp[f"u_{tag}"]  = -nwp[f"ws_{tag}"] * np.sin(rr)
        nwp[f"v_{tag}"]  = -nwp[f"ws_{tag}"] * np.cos(rr)
        nwp[f"gust_{tag}"] = nwp[f"wind_gusts_10m_{suf}"]
        nwp[f"T_{tag}"]  = nwp[f"temperature_2m_{suf}"]
        nwp[f"P_{tag}"]  = nwp[f"pressure_msl_{suf}"]
        nwp[f"rad_{tag}"] = nwp[f"shortwave_radiation_{suf}"]
        nwp[f"cld_{tag}"] = nwp[f"cloud_cover_{suf}"]

    nwp["date"] = nwp["dt"].dt.strftime("%Y-%m-%d")
    nwp["year"] = nwp["dt"].dt.year
    nwp["hour"] = nwp["dt"].dt.hour
    doy = nwp["dt"].dt.day_of_year
    nwp["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    nwp["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    gh = nwp.groupby("date")
    for tag in ["AR25", "ICON"]:
        nwp[f"gust_ratio_{tag}"] = nwp[f"gust_{tag}"] / (nwp[f"ws_{tag}"] + 1.0)
        nwp[f"ws_m1_{tag}"] = gh[f"ws_{tag}"].shift(1).fillna(nwp[f"ws_{tag}"])
        nwp[f"ws_p1_{tag}"] = gh[f"ws_{tag}"].shift(-1).fillna(nwp[f"ws_{tag}"])
        nwp[f"dws_m1_{tag}"] = nwp[f"ws_{tag}"] - nwp[f"ws_m1_{tag}"]
        nwp[f"dws_p1_{tag}"] = nwp[f"ws_p1_{tag}"] - nwp[f"ws_{tag}"]
        nwp[f"dP_3h_{tag}"] = gh[f"P_{tag}"].diff(3).fillna(0.0)

    obs = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999", -999.0])
    obs["dt"] = pd.to_datetime(obs["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    c_ws = next(c for c in obs.columns if "Vento_Media" in c)
    obs["ws_obs"] = pd.to_numeric(obs[c_ws], errors="coerce") * p2.MS_TO_KN
    obs_hr = obs[obs["dt"].dt.minute == 0][["dt", "ws_obs"]].drop_duplicates("dt")
    nwp = nwp.merge(obs_hr, on="dt", how="left")
    tr = nwp[(nwp["year"] < 2026) & nwp["ws_obs"].notna() & nwp["ws_AR25"].notna() & nwp["ws_ICON"].notna()]

    q_models = {}
    for q in [0.50, 0.75]:
        m = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=250, max_depth=5,
            learning_rate=0.05, min_samples_leaf=40, random_state=42
        )
        m.fit(tr[mm_feats].values, tr["ws_obs"].values)
        q_models[q] = m
    return {"features": mm_feats, "q_models": q_models, "peak_blend_weight": alpha_pk}


def main():
    t0 = time.time()
    print("[1/4] Loading cached 2025+2026 master tables & OOF predictions...", flush=True)
    df, folds, curves, ic12_curves, wrf12_curves, series_15m, sir_15m, oof_by_cp = u6.build_or_load_strategic_oof()
    inp = joblib.load(u6.CACHE_INPUTS_JOBLIB)
    dir_hourly = inp["dir_hourly"]

    # Compute clear-sky radiation 95th percentile lookup table by checkpoint hour & DOY
    _, _, cs_by_hr = sim.load_vada_15m_series(set(df["date"]))
    alphas_same, alphas_cross, shrinks = sim.calibrate_regime_aware_nowcast(df, curves, series_15m, oof_by_cp)

    print("[2/4] Fitting Stage-1 & Stage-2 Strategic Brain across all 14 checkpoints (full 2025+2026)...", flush=True)
    y_all = df["y_idx"].values
    m26 = (df["year"].values == 2026)
    checkpoints_pack = {}

    for cp in sim.CHECKPOINTS:
        cid = cp["id"]
        f_comm, f_26_extra, f_bif = sim.get_checkpoint_features(cp)
        f_comm = [c for c in f_comm if c in df.columns]
        f_26   = f_comm + [c for c in f_26_extra if c in df.columns]
        f_bif  = [c for c in f_bif if c in df.columns]

        clf_pool = p2.RegularizedSoftmaxClassifier(l2=5.0, class_power=0.45).fit(df[f_comm].values, y_all)
        clf_26_pack = None
        if len(f_26) > len(f_comm) and m26.sum() >= 50:
            clf_26 = p2.RegularizedSoftmaxClassifier(l2=6.0, class_power=0.35).fit(df.loc[m26, f_26].values, y_all[m26])
            clf_26_pack = _pack_softmax(clf_26)

        bif_mask = np.isin(y_all, [3, 4])
        clf_bif = p2.BinaryBifurcationClassifier(l2=3.0).fit(df.loc[bif_mask, f_bif].values, (y_all[bif_mask] == 4).astype(int))

        # Fit Stage-2 using exact OOF Stage-1 probabilities so Stage-2 & conformal scales match live generalization!
        P_oof = oof_by_cp[cid]["P"]
        s2 = p2.CalibratedTwoStageCurveModel(alpha=20.0).fit(df, P_oof, curves)
        dmod = td.HourlyDirectionClassifier(l2=6.0).fit(df, P_oof, curves, dir_hourly, cid, cp["has_eps"])
        tmod = td.TimingModelSuite().fit(df, cp)

        checkpoints_pack[cid] = {
            "meta": cp,
            "f_comm": f_comm,
            "f_26": f_26,
            "f_bif": f_bif,
            "clf_pool": _pack_softmax(clf_pool),
            "clf_26": clf_26_pack,
            "clf_bif": _pack_binary(clf_bif),
            "bif_blend_w": 0.70 if cp["has_eps"] else 0.50,
            "bif_mass_gate": 0.12,
            "s2": {
                "proto_med": {k: v.astype(float) for k, v in s2.proto_med.items()},
                "proto_nw":  {k: v.astype(float) for k, v in s2.proto_nw.items()},
                "hour_models": {h_i: _pack_ridge(m) for h_i, m in s2.hour_models.items()},
                "reg_res_iqr": {k: v.astype(float) for k, v in s2.reg_res_iqr.items()},
                "c50": float(s2.c50),
                "c80": float(s2.c80),
            },
            "dir_models": dmod.models,
            "timing": {
                "f_rot": tmod.f_rot, "f_ws": tmod.f_ws, "f_we": tmod.f_we,
                "m_rot": _pack_ridge(tmod.m_rot),
                "m_ws":  _pack_ridge(tmod.m_ws),
                "m_we":  _pack_ridge(tmod.m_we),
            },
        }
        print(f"  Exported checkpoint {cid} (f_comm={len(f_comm)}, f_26={len(f_26)}, f_bif={len(f_bif)})", flush=True)

    print("[3/4] Fitting Stage-3 Unified v6.1 HGBR across 7 horizons (+15m .. +240m)...", flush=True)
    nwp15_map = eng.compute_leakfree_corrector_15m(set(df["date"]))
    day_packs, cp_for_q, cp_interp = eng.build_15m_panel(
        df, folds, curves, wrf12_curves, series_15m, sir_15m, oof_by_cp, nwp15_map
    )
    all_feat_names = eng.CORE_FEATURES + eng.EXTRA_2026_SIR_WRF_FEATURES
    full_idx = list(range(len(all_feat_names)))
    idx_corr_fut = eng.CORE_FEATURES.index("ws_corr_fut")

    stage3_pack = {}
    for h_min in v61.HORIZONS_MIN:
        th = time.time()
        X, meta = eng.extract_horizon_dataset(day_packs, cp_for_q, cp_interp, h_min)
        corr_fut = X[:, idx_corr_fut]
        mdl = v61.UnifiedV61HorizonModel(h_min, full_idx).fit(X, meta, corr_fut)
        stage3_pack[h_min] = {
            "h_min": h_min,
            "is_short": mdl.is_short,
            "m1": mdl.m1,
            "m2": mdl.m2,
            "w_same": mdl.w_same.astype(float),
            "w_cross": mdl.w_cross.astype(float),
            "c50": float(mdl.c50),
            "c80": float(mdl.c80),
        }
        print(f"  Exported Stage-3 +{h_min:3d}m | c50={mdl.c50:.3f} c80={mdl.c80:.3f} ({time.time()-th:.1f}s)", flush=True)

    print("[4/4] Fitting version-matched MM_HGBR corrector & saving unified artifact...", flush=True)
    corr_pack = fit_clean_mm_hgbr_corrector()

    artifact = {
        "version": "unified_v61_live",
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "classes": p2.CLASSES,
        "hours_curve": p2.HOURS_CURVE,
        "q_mins": sim.Q_MINS,
        "checkpoints_order": [c["id"] for c in sim.CHECKPOINTS],
        "checkpoints": checkpoints_pack,
        "alphas_same": alphas_same,
        "alphas_cross": alphas_cross,
        "shrinks": shrinks,
        "cs_by_hr": cs_by_hr,
        "stage3_features": all_feat_names,
        "stage3_horizons": v61.HORIZONS_MIN,
        "stage3_fade_end_min": eng.FADE_END_MIN,
        "stage3": stage3_pack,
        "corrector_mm_hgbr": corr_pack,
    }
    joblib.dump(artifact, OUT_ARTIFACT, compress=3)
    size_mb = os.path.getsize(OUT_ARTIFACT) / (1024 * 1024)
    print(f"[OK] Saved {OUT_ARTIFACT} ({size_mb:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

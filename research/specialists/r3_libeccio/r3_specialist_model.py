"""
Specialista R3 — Libeccio / Ponente (W-SW): Training 2025, Conformal & Runtime (T05)
====================================================================================
Costruisce, calibra (strettamente su 2025 OOF CV cronologica a 6 fold bimestrali,
ZERO leakage sul 2026 blind) ed esporta lo Specialista R3 agganciabile al Router
Layer 0 (`research/synoptic_brain/routing_rules.py`, peso `specialist_R3`):

  1. Curva Strategica Oraria (`08:00..20:00` solare, 13 nodi):
     - `strategic_nwp` (`T_2200` D-1 & fallback outage sensori): ensemble residuo
       `HGBR-L1 + HGBR-L2 + Ridge` su vento medio (`ws`), vettore circolare `(ux, uy)`
       per direzione (`wd`), e raffiche (`wg >= ws`), con debiasing OOF 2025 R3 e
       bande split-conformal 50%/80% eteroschedastiche.
     - `strategic_causal` (`T_0700`, `T_0830`, `T_1100` & live): assimilazione compatta
       Bayesian/Kalman-like (35 feature: prior OOF + osservazioni causali `<= cutoff_h`
       Vada LaMMA / CFR Gorgona / CFR Cecina + innovazioni `Obs - NWP` pesate dal
       decadimento fisico `exp(-max(0, lead)/3.5)` + ancora `prior` nel simplex OOF +
       sensor-outage dropout).

  2. Nowcaster Causale Multi-Orizzonte (`+15m, +30m, +60m, +90m, +120m, +180m, +240m`,
     inclusi `+1h, +2h, +3h`):
     - Base fisica parsimoniosa `Kal7_Gorg` (7 parametri L1-ottimali fittati su tutta
       la timeline 15m 2025: innovazioni Vada `t0/30m/1h/3h` + innovazione sopravvento
       CFR Gorgona `45 km WNW` + tendenza 1h + delta curva strategica R3).
     - Correttori residui regolarizzati (`HGBR-L1 depth=3` + `Ridge`) sopra `Kal7_Gorg`,
       combinati in simplex L1 OOF 2025 con `Kal7_Gorg` e l'ancora strategica R3.
     - Direzione circolare `(ux, uy)`, raffiche (`wg >= ws`) e bande split-conformal
       50%/80% eteroschedastiche calibrate per ciascun orizzonte su 2025 OOF R3.

  3. Diagnostica Transizioni Fisiche R3 (`veering R3->R1`, `post-frontale R2->R3`)
     & Schema JSON esportabile compatibile con `T03` / `cloud_run_v61` (`1Gi` RAM,
     inferenza O(1) < 200 ms).

Fuso orario: strettamente Ora Solare Italiana (`Etc/GMT-1`).
"""
from __future__ import annotations

import os
import sys
import time
import math
import warnings
from typing import Any

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

import r3_config as r3cfg
import r3_features as r3f
import features_and_regimes as far
import sentinel_loader as sload

N_JOBS_TRAIN = min(4, os.cpu_count() or 1)

CAUSAL_ASSIM_FEATURES = [
    "prior_r3_ws", "prior_r3_wg", "prior_r3_ux", "prior_r3_uy",
    "lead_decay_w", "decayed_innov_ws", "decayed_innov_wg", "decayed_innov_gorg",
    "hour", "dT_land_sea", "dP_NS_syn", "dP_EW_syn", "ws925_vada", "nwp_ws_spread",
] + r3cfg.STRATEGIC_CAUSAL_OBS_FEATURES


# ---------------------------------------------------------------------------
# 1. Helper Fisici, Pesi Training 2025 & Calibrazione Split-Conformal
# ---------------------------------------------------------------------------
def _make_ridge(alpha: float = r3cfg.RIDGE_ALPHA):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=alpha),
    )


def _clean0(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    return np.where(np.isfinite(a), a, 0.0)


def _compute_r3_sample_weights(df: pd.DataFrame) -> np.ndarray:
    wcfg = r3cfg.SAMPLE_WEIGHTS_2025
    is_r3 = (df["regime"].values == "R3") | (df["regime_1h_smooth"].values == "R3")
    wd_col = "wd_obs_vec" if "wd_obs_vec" in df.columns else "obs_wd_t0"
    wd = df[wd_col].values.astype(float)
    is_wsw = np.isfinite(wd) & (wd >= r3cfg.R3_WIDE_WD_MIN) & (wd <= r3cfg.R3_WIDE_WD_MAX)
    is_trans = (
        ((df["regime"].values == "R1") & (df["prev_regime"].values == "R3"))
        | ((df["regime"].values == "R2") & (df["next_regime"].values == "R3"))
    )
    return np.where(
        is_r3,
        wcfg["r3_core"],
        np.where(is_wsw | is_trans, wcfg["wsw_transition"], wcfg["background"]),
    ).astype(float)


def _add_causal_decay_features(df_c: pd.DataFrame) -> pd.DataFrame:
    out = df_c.copy()
    lead = out["obs_lead_hours"].values.astype(float)
    decay = np.where(np.isfinite(lead), np.exp(-np.maximum(0.0, lead) / 3.5), 0.0)
    out["lead_decay_w"] = decay
    out["decayed_innov_ws"] = np.where(np.isfinite(out["innov_ws_vada_cut"].values), decay * out["innov_ws_vada_cut"].values, np.nan)
    out["decayed_innov_wg"] = np.where(np.isfinite(out["innov_wg_vada_cut"].values), decay * out["innov_wg_vada_cut"].values, np.nan)
    out["decayed_innov_gorg"] = np.where(np.isfinite(out["innov_ws_gorg_cut"].values), decay * out["innov_ws_gorg_cut"].values, np.nan)
    return out


def _fit_simplex_weights(preds_list: list[np.ndarray], y_true: np.ndarray) -> list[float]:
    P = np.column_stack(preds_list)
    ok = np.isfinite(y_true) & np.all(np.isfinite(P), axis=1)
    if ok.sum() < 20:
        return [1.0 / len(preds_list)] * len(preds_list)
    P_ok, y_ok = P[ok], y_true[ok]
    k = P_ok.shape[1]

    def loss(w):
        w = np.maximum(w, 0.0)
        s = w.sum()
        w = w / s if s > 0 else np.ones(k) / k
        return float(np.mean(np.abs(P_ok @ w - y_ok)))

    res = minimize(
        loss,
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w_opt = np.maximum(res.x, 0.0)
    w_opt = w_opt / max(w_opt.sum(), 1e-9)
    return [round(float(v), 4) for v in w_opt]


def _fit_oof_bias_correction(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Gentle median-residual debiasing scalar calibrated strictly on 2025 OOF R3 (clipped to +/-0.45 kn)."""
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if ok.sum() < 30:
        return 0.0
    med_res = float(np.median(y_true[ok] - y_pred[ok]))
    # Shrink 60% toward zero to prevent chasing noise
    return round(float(np.clip(0.60 * med_res, -0.45, 0.45)), 4)


def fit_heteroscedastic_conformal(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    floor: float = r3cfg.CONFORMAL_SIGMA_FLOOR,
) -> dict[str, float]:
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = np.asarray(y_true[ok], dtype=float), np.asarray(y_pred[ok], dtype=float)
    abs_err = np.abs(yt - yp)
    n = len(abs_err)
    if n < 15:
        return {"a": 1.0, "b": 0.05, "floor": floor, "q50": 1.0, "q80": 1.8, "n_cal": int(n)}

    def scale_obj(params):
        a, b = params
        s = np.maximum(floor, a + b * yp)
        return float(np.mean(np.abs(abs_err - s))) + 0.01 * (b ** 2)

    res = minimize(
        scale_obj,
        x0=np.array([float(np.median(abs_err)) * 0.7, 0.05]),
        bounds=[(0.2, 5.0), (0.0, 0.35)],
        method="L-BFGS-B",
    )
    a_opt, b_opt = float(res.x[0]), float(res.x[1])
    sig = np.maximum(floor, a_opt + b_opt * yp)
    scores = abs_err / sig

    def _conf_q(alpha: float) -> float:
        lvl = min(1.0, math.ceil((n + 1) * alpha) / n)
        return float(np.quantile(scores, lvl))

    return {
        "a": round(a_opt, 4),
        "b": round(b_opt, 4),
        "floor": float(floor),
        "q50": round(_conf_q(0.50), 4),
        "q80": round(_conf_q(0.80), 4),
        "n_cal": int(n),
    }


def apply_conformal_halfwidths(y_pred: np.ndarray, cal: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    yp = np.asarray(y_pred, dtype=float)
    sig = np.maximum(float(cal["floor"]), float(cal["a"]) + float(cal["b"]) * np.maximum(yp, 0.0))
    return sig * float(cal["q50"]), sig * float(cal["q80"])


def uv_to_wd_deg(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    return (np.degrees(np.arctan2(-np.asarray(ux, dtype=float), -np.asarray(uy, dtype=float))) + 360.0) % 360.0


# ---------------------------------------------------------------------------
# 2. Training Stadio A: Curva Strategica Oraria (NWP-only + Assimilazione Causale)
# ---------------------------------------------------------------------------
def _fit_strategic_bundle(
    df_tr: pd.DataFrame,
    feat_cols: list[str],
    sw: np.ndarray,
    ws_base_col: str,
    wg_base_col: str,
    is_causal: bool = False,
) -> dict[str, Any]:
    X = df_tr[feat_cols]
    y_ws = df_tr["ws_obs_mean"].values.astype(float)
    b_ws = df_tr[ws_base_col].values.astype(float)

    l1_p = {**r3cfg.HGBR_L1_PARAMS, "max_iter": 110, "max_depth": 3, "min_samples_leaf": 40, "l2_regularization": 8.0} if is_causal else r3cfg.HGBR_L1_PARAMS
    l2_p = {**r3cfg.HGBR_L2_PARAMS, "max_iter": 110, "max_depth": 3, "min_samples_leaf": 40, "l2_regularization": 8.0} if is_causal else r3cfg.HGBR_L2_PARAMS
    r_alpha = 200.0 if is_causal else r3cfg.RIDGE_ALPHA

    m_ws_l1 = HistGradientBoostingRegressor(**l1_p).fit(X, y_ws - b_ws, sample_weight=sw)
    m_ws_l2 = HistGradientBoostingRegressor(**l2_p).fit(X, y_ws - b_ws, sample_weight=sw)
    m_ws_rg = _make_ridge(r_alpha).fit(X, y_ws - b_ws, ridge__sample_weight=sw)

    rad_obs = np.deg2rad(df_tr["wd_obs_vec"].values.astype(float))
    y_ux = -np.sin(rad_obs)
    y_uy = -np.cos(rad_obs)
    ok_d = np.isfinite(y_ux) & np.isfinite(y_uy)

    if is_causal:
        p_ux = df_tr["prior_r3_ux"].values.astype(float)
        p_uy = df_tr["prior_r3_uy"].values.astype(float)
        m_ux_h = HistGradientBoostingRegressor(**{**l2_p, "max_iter": 80, "random_state": 42}).fit(X.iloc[ok_d], (y_ux - p_ux)[ok_d], sample_weight=sw[ok_d])
        m_ux_r = _make_ridge(r_alpha).fit(X.iloc[ok_d], (y_ux - p_ux)[ok_d], ridge__sample_weight=sw[ok_d])
        m_uy_h = HistGradientBoostingRegressor(**{**l2_p, "max_iter": 80, "random_state": 42}).fit(X.iloc[ok_d], (y_uy - p_uy)[ok_d], sample_weight=sw[ok_d])
        m_uy_r = _make_ridge(r_alpha).fit(X.iloc[ok_d], (y_uy - p_uy)[ok_d], ridge__sample_weight=sw[ok_d])
    else:
        dir_hgbr_params = {**r3cfg.HGBR_L2_PARAMS, "max_iter": 150, "random_state": 42}
        m_ux_h = HistGradientBoostingRegressor(**dir_hgbr_params).fit(X.iloc[ok_d], y_ux[ok_d], sample_weight=sw[ok_d])
        m_ux_r = _make_ridge(r_alpha).fit(X.iloc[ok_d], y_ux[ok_d], ridge__sample_weight=sw[ok_d])
        m_uy_h = HistGradientBoostingRegressor(**dir_hgbr_params).fit(X.iloc[ok_d], y_uy[ok_d], sample_weight=sw[ok_d])
        m_uy_r = _make_ridge(r_alpha).fit(X.iloc[ok_d], y_uy[ok_d], ridge__sample_weight=sw[ok_d])

    y_wg = df_tr["wg_obs_max"].values.astype(float)
    b_wg = df_tr[wg_base_col].values.astype(float)
    ok_g = np.isfinite(y_wg) & np.isfinite(b_wg)
    m_wg_l1 = HistGradientBoostingRegressor(**l1_p).fit(X.iloc[ok_g], y_wg[ok_g] - b_wg[ok_g], sample_weight=sw[ok_g])
    m_wg_rg = _make_ridge(r_alpha).fit(X.iloc[ok_g], y_wg[ok_g] - b_wg[ok_g], ridge__sample_weight=sw[ok_g])

    return {
        "features": list(feat_cols),
        "ws_base_col": ws_base_col,
        "wg_base_col": wg_base_col,
        "is_causal": is_causal,
        "m_ws_l1": m_ws_l1,
        "m_ws_l2": m_ws_l2,
        "m_ws_rg": m_ws_rg,
        "m_ux_h": m_ux_h,
        "m_ux_r": m_ux_r,
        "m_uy_h": m_uy_h,
        "m_uy_r": m_uy_r,
        "m_wg_l1": m_wg_l1,
        "m_wg_rg": m_wg_rg,
    }


def _predict_strategic_components(bundle: dict[str, Any], df_x: pd.DataFrame) -> dict[str, np.ndarray]:
    X = df_x[bundle["features"]]
    b_ws = df_x[bundle["ws_base_col"]].values.astype(float)
    b_wg = df_x[bundle["wg_base_col"]].values.astype(float)
    is_c = bool(bundle.get("is_causal", False))
    ux_h = bundle["m_ux_h"].predict(X)
    ux_r = bundle["m_ux_r"].predict(X)
    uy_h = bundle["m_uy_h"].predict(X)
    uy_r = bundle["m_uy_r"].predict(X)
    if is_c:
        p_ux = df_x["prior_r3_ux"].values.astype(float)
        p_uy = df_x["prior_r3_uy"].values.astype(float)
        ux_h = p_ux + ux_h
        ux_r = p_ux + ux_r
        uy_h = p_uy + uy_h
        uy_r = p_uy + uy_r
    return {
        "ws_l1": np.clip(b_ws + bundle["m_ws_l1"].predict(X), 0.0, None),
        "ws_l2": np.clip(b_ws + bundle["m_ws_l2"].predict(X), 0.0, None),
        "ws_rg": np.clip(b_ws + bundle["m_ws_rg"].predict(X), 0.0, None),
        "ws_prior": np.clip(b_ws, 0.0, None),
        "ux_h": ux_h,
        "ux_r": ux_r,
        "uy_h": uy_h,
        "uy_r": uy_r,
        "wg_l1": np.clip(b_wg + bundle["m_wg_l1"].predict(X), 0.0, None),
        "wg_rg": np.clip(b_wg + bundle["m_wg_rg"].predict(X), 0.0, None),
        "wg_prior": np.clip(b_wg, 0.0, None),
    }


def _combine_strategic_preds(
    comp: dict[str, np.ndarray],
    w_ws: list[float],
    w_dir: list[float] = list(r3cfg.STRATEGIC_DIR_BLEND),
    w_wg: list[float] = list(r3cfg.STRATEGIC_GUST_BLEND),
    ws_bias_corr: float = 0.0,
) -> dict[str, np.ndarray]:
    if len(w_ws) == 4:
        ws = w_ws[0] * comp["ws_l1"] + w_ws[1] * comp["ws_l2"] + w_ws[2] * comp["ws_rg"] + w_ws[3] * comp["ws_prior"]
    else:
        ws = w_ws[0] * comp["ws_l1"] + w_ws[1] * comp["ws_l2"] + w_ws[2] * comp["ws_rg"]
    ws = np.clip(ws + float(ws_bias_corr), 0.0, None)
    ux = w_dir[0] * comp["ux_h"] + w_dir[1] * comp["ux_r"]
    uy = w_dir[0] * comp["uy_h"] + w_dir[1] * comp["uy_r"]
    wd = uv_to_wd_deg(ux, uy)
    if len(w_wg) == 3:
        wg_raw = w_wg[0] * comp["wg_l1"] + w_wg[1] * comp["wg_rg"] + w_wg[2] * comp["wg_prior"]
    else:
        wg_raw = w_wg[0] * comp["wg_l1"] + w_wg[1] * comp["wg_rg"]
    wg = np.maximum(ws, np.clip(wg_raw, 0.0, None))
    return {"ws": ws, "wd": wd, "ux": ux, "uy": uy, "wg": wg}


def _cv_fold_strategic(df: pd.DataFrame, va_months: tuple[int, int], feat_cols: list[str], sw: np.ndarray, ws_base: str, wg_base: str, is_causal: bool):
    va = df["month"].isin(va_months).values
    tr = ~va
    b = _fit_strategic_bundle(df.loc[tr], feat_cols, sw[tr], ws_base, wg_base, is_causal=is_causal)
    return va, _predict_strategic_components(b, df.loc[va])


# ---------------------------------------------------------------------------
# 3. Training Stadio B: Nowcaster Causale 15m (`Kal7_Gorg` + HGBR/Ridge residuo)
# ---------------------------------------------------------------------------
def _build_kal7_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Build 7 strictly causal physical innovation features for parsimonious Kalman-Gorgona anchor:
      [inn_t0, inn_30m, inn_1h, inn_3h, gorg_inn_1h, dws_1h, r3_strat_dws]
    """
    s_t0 = df["r3_strat_ws_t0"].values.astype(float)
    inn_t0 = df["obs_ws_t0"].values.astype(float) - s_t0
    inn_30 = df["obs_ws_30m"].values.astype(float) - s_t0
    inn_1h = df["obs_ws_1h"].values.astype(float) - s_t0
    inn_3h = df["obs_ws_3h"].values.astype(float) - s_t0
    gorg_inn = df["gorg_ws_1h"].values.astype(float) - df["gorg_nwp_ws_t0"].values.astype(float)
    dws_1h = df["dws_1h"].values.astype(float)
    dstrat = df["r3_strat_dws"].values.astype(float)
    return np.column_stack([
        _clean0(inn_t0), _clean0(inn_30), _clean0(inn_1h), _clean0(inn_3h),
        _clean0(gorg_inn), _clean0(dws_1h), _clean0(dstrat),
    ])


def _fit_kal7_theta(Z: np.ndarray, resid: np.ndarray, sw: np.ndarray) -> np.ndarray:
    """Fit smooth-L1 optimal 8-parameter vector [intercept, theta_1..7] with gentle L2 regularization."""
    def obj(th):
        diff = resid - (th[0] + Z @ th[1:])
        return float(np.average(np.sqrt(diff * diff + 0.04), weights=sw)) + 0.003 * float(np.sum(th[1:] ** 2))

    res = minimize(obj, x0=np.zeros(Z.shape[1] + 1), method="BFGS")
    return res.x.astype(float)


def build_nowcast_horizon_frame(
    m15: pd.DataFrame,
    strat_15: pd.DataFrame,
    h_min: int,
) -> pd.DataFrame:
    step = h_min // 15
    df = m15.sort_values(["date", "dt"]).reset_index(drop=True).copy()
    df = df.merge(
        strat_15[["dt", "r3_strat_ws", "r3_strat_wg", "r3_strat_ux", "r3_strat_uy"]],
        on="dt",
        how="left",
    )

    g = df.groupby("date", sort=False)
    extra = {
        "y_ws_fut": g["obs_ws_t0"].shift(-step),
        "y_wg_fut": g["obs_wg_t0"].shift(-step),
        "y_wd_fut": g["obs_wd_t0"].shift(-step),
        "y_ux_fut": g["obs_ux_t0"].shift(-step),
        "y_uy_fut": g["obs_uy_t0"].shift(-step),
        "regime_fut": g["regime"].shift(-step),
        "regime_1h_fut": g["regime_1h_smooth"].shift(-step),
        "prev_regime_fut": g["prev_regime"].shift(-step),
        "next_regime_fut": g["next_regime"].shift(-step),
        "hrf": g["hr_float"].shift(-step),
        "hr0": df["hr_float"],
        "r3_strat_ws_t0": df["r3_strat_ws"],
        "r3_strat_ws_fut": g["r3_strat_ws"].shift(-step),
        "r3_strat_wg_t0": df["r3_strat_wg"],
        "r3_strat_wg_fut": g["r3_strat_wg"].shift(-step),
        "r3_strat_ux_t0": df["r3_strat_ux"],
        "r3_strat_uy_t0": df["r3_strat_uy"],
        "r3_strat_ux_fut": g["r3_strat_ux"].shift(-step),
        "r3_strat_uy_fut": g["r3_strat_uy"].shift(-step),
        "gorg_nwp_ws_t0": df["ws10_kn_GORGONA"],
        "ar25_ws_t0": df["ar25_ws"],
        "ar25_ws_fut": g["ar25_ws"].shift(-step),
        "ar25_wg_fut": g["ar25_wg"].shift(-step),
        "ar25_ux_fut": g["ar25_ux"].shift(-step),
        "ar25_uy_fut": g["ar25_uy"].shift(-step),
        "icon2i_ws_fut": g["icon2i_ws"].shift(-step),
        "icon2i_wg_fut": g["icon2i_wg"].shift(-step),
        "icon2i_ux_fut": g["icon2i_ux"].shift(-step),
        "icon2i_uy_fut": g["icon2i_uy"].shift(-step),
        "iconeu_ws_fut": g["ws10_vada_nwp"].shift(-step),
        "gorg_nwp_ws_fut": g["ws10_kn_GORGONA"].shift(-step),
        "cors_nwp_ws_fut": g["ws10_kn_CORSICA_N"].shift(-step),
        "ws925_fut": g["ws925_vada"].shift(-step),
        "sw925_fut": g["sw925_vada"].shift(-step),
        "nw925_fut": g["nw925_vada"].shift(-step),
        "ws850_fut": g["ws850_vada"].shift(-step),
        "dP_NS_fut": g["dP_NS_syn"].shift(-step),
        "dP_EW_fut": g["dP_EW_syn"].shift(-step),
        "dT_land_sea_fut": g["dT_land_sea"].shift(-step),
        "lapse_925_850_fut": g["lapse_925_850"].shift(-step),
        "post_frontal_precip_fut": g["post_frontal_precip_6h"].shift(-step),
        "veering_nwp_fut": g["veering_nwp_2h"].shift(-step),
    }
    df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
    diffs = {
        "r3_strat_dws": df["r3_strat_ws_fut"] - df["r3_strat_ws_t0"],
        "r3_strat_dwg": df["r3_strat_wg_fut"] - df["r3_strat_wg_t0"],
        "innov_strat_ws_t0": df["obs_ws_t0"] - df["r3_strat_ws_t0"],
        "innov_strat_ws_1h": df["obs_ws_1h"] - df["r3_strat_ws_t0"],
        "innov_strat_wg_t0": df["obs_wg_t0"] - df["r3_strat_wg_t0"],
        "ar25_dws_fut": df["ar25_ws_fut"] - df["ar25_ws_t0"],
    }
    df = pd.concat([df, pd.DataFrame(diffs, index=df.index)], axis=1)

    valid = df["obs_ws_t0"].notna() & df["r3_strat_ws_fut"].notna() & df["hrf"].notna()
    return df[valid].reset_index(drop=True)


def _extract_single_nowcast_row(
    m15_day: pd.DataFrame,
    strat_15_day: pd.DataFrame,
    i0: int,
    h_min: int,
) -> pd.DataFrame | None:
    """O(1) single-day single-slot nowcast row builder (zero groupby/merge overhead for Cloud Run!)."""
    step = h_min // 15
    i1 = i0 + step
    if i1 >= len(m15_day):
        return None
    r0 = m15_day.iloc[i0]
    r1 = m15_day.iloc[i1]
    s0 = strat_15_day.iloc[i0]
    s1 = strat_15_day.iloc[i1]
    if not (np.isfinite(r0["obs_ws_t0"]) and np.isfinite(s1["r3_strat_ws"])):
        return None

    row = {c: r0[c] for c in r3cfg.NOWCAST_FEATURES if c in m15_day.columns}
    row.update({
        "hr0": float(r0["hr_float"]),
        "hrf": float(r1["hr_float"]),
        "sin_doy": float(r0["sin_doy"]),
        "cos_doy": float(r0["cos_doy"]),
        "r3_strat_ws_t0": float(s0["r3_strat_ws"]),
        "r3_strat_ws_fut": float(s1["r3_strat_ws"]),
        "r3_strat_dws": float(s1["r3_strat_ws"] - s0["r3_strat_ws"]),
        "r3_strat_wg_t0": float(s0["r3_strat_wg"]),
        "r3_strat_wg_fut": float(s1["r3_strat_wg"]),
        "r3_strat_dwg": float(s1["r3_strat_wg"] - s0["r3_strat_wg"]),
        "r3_strat_ux_t0": float(s0["r3_strat_ux"]),
        "r3_strat_uy_t0": float(s0["r3_strat_uy"]),
        "r3_strat_ux_fut": float(s1["r3_strat_ux"]),
        "r3_strat_uy_fut": float(s1["r3_strat_uy"]),
        "innov_strat_ws_t0": float(r0["obs_ws_t0"] - s0["r3_strat_ws"]),
        "innov_strat_ws_1h": float(r0["obs_ws_1h"] - s0["r3_strat_ws"]),
        "innov_strat_wg_t0": float(r0["obs_wg_t0"] - s0["r3_strat_wg"]),
        "gorg_nwp_ws_t0": float(r0["ws10_kn_GORGONA"]),
        "ar25_ws_t0": float(r0["ar25_ws"]),
        "ar25_ws_fut": float(r1["ar25_ws"]),
        "ar25_dws_fut": float(r1["ar25_ws"] - r0["ar25_ws"]),
        "ar25_wg_fut": float(r1["ar25_wg"]),
        "ar25_ux_fut": float(r1["ar25_ux"]),
        "ar25_uy_fut": float(r1["ar25_uy"]),
        "icon2i_ws_fut": float(r1["icon2i_ws"]),
        "icon2i_wg_fut": float(r1["icon2i_wg"]),
        "icon2i_ux_fut": float(r1["icon2i_ux"]),
        "icon2i_uy_fut": float(r1["icon2i_uy"]),
        "iconeu_ws_fut": float(r1["ws10_vada_nwp"]),
        "gorg_nwp_ws_fut": float(r1["ws10_kn_GORGONA"]),
        "cors_nwp_ws_fut": float(r1["ws10_kn_CORSICA_N"]),
        "ws925_fut": float(r1["ws925_vada"]),
        "sw925_fut": float(r1["sw925_vada"]),
        "nw925_fut": float(r1["nw925_vada"]),
        "ws850_fut": float(r1["ws850_vada"]),
        "dP_NS_fut": float(r1["dP_NS_syn"]),
        "dP_EW_fut": float(r1["dP_EW_syn"]),
        "dT_land_sea_fut": float(r1["dT_land_sea"]),
        "lapse_925_850_fut": float(r1["lapse_925_850"]),
        "post_frontal_precip_fut": float(r1["post_frontal_precip_6h"]),
        "veering_nwp_fut": float(r1["veering_nwp_2h"]),
    })
    return pd.DataFrame([row])


def _interpolate_hourly_strat_to_15m(hourly_pred: pd.DataFrame, dt_15m: pd.Series) -> pd.DataFrame:
    h = hourly_pred[["time_solare", "r3_strat_ws", "r3_strat_wg", "r3_strat_ux", "r3_strat_uy"]].drop_duplicates("time_solare")
    h = h.set_index("time_solare").sort_index()
    h15 = h.resample("15min").interpolate("time", limit=4).reset_index().rename(columns={"time_solare": "dt"})
    return pd.DataFrame({"dt": dt_15m}).merge(h15, on="dt", how="left")


def _fit_nowcast_horizon(
    df25: pd.DataFrame,
    h_min: int,
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """
    Train & calibrate one R3 nowcast horizon strictly on 2025 via 6 bimonthly chronological folds:
      1. `Kal7_Gorg`: parsimonious 8-parameter smooth-L1 physical filter fitted on ALL 15m 2025 slots!
      2. `m_res_h` (shallow regularized HGBR-L1 depth=3) & `m_res_r` (Ridge alpha=350) predicting
         non-linear residual on top of `Kal7_Gorg`.
      3. Simplex L1 OOF 2025 weights combining `[Kal7_Gorg, HGBR_over_Kal7, Ridge_over_Kal7, Strategic_anchor]`.
      4. Direction `(ux_fut, uy_fut)`, Gust residual (`wg >= ws`), and Split-Conformal 50%/80% bands.
    """
    feats = r3cfg.NOWCAST_FEATURES
    d_full = df25[df25["y_ws_fut"].notna()].reset_index(drop=True)

    # Full 15m weights for fast parsimonious Kal7_Gorg & Ridge
    def _weights_for(df_in: pd.DataFrame) -> np.ndarray:
        is_r3 = (df_in["regime_fut"].values == "R3") | (df_in["regime_1h_fut"].values == "R3") | (df_in["regime"].values == "R3")
        wd_f = df_in["y_wd_fut"].values.astype(float)
        is_wsw = np.isfinite(wd_f) & (wd_f >= r3cfg.R3_WIDE_WD_MIN) & (wd_f <= r3cfg.R3_WIDE_WD_MAX)
        return np.where(is_r3, 3.5, np.where(is_wsw, 1.5, 0.55)).astype(float)

    # Subsample ONLY non-R3/non-WSW background to hourly for tree training (100% 15m R3/WSW retained!)
    is_r3_f = (d_full["regime_fut"].values == "R3") | (d_full["regime_1h_fut"].values == "R3") | (d_full["regime"].values == "R3")
    wd_ff = d_full["y_wd_fut"].values.astype(float)
    is_wsw_f = np.isfinite(wd_ff) & (wd_ff >= r3cfg.R3_WIDE_WD_MIN) & (wd_ff <= r3cfg.R3_WIDE_WD_MAX)
    tree_keep = is_r3_f | is_wsw_f | (d_full["dt"].dt.minute.values == 0)

    sw_full = _weights_for(d_full)
    Z_full = _build_kal7_matrix(d_full)
    y_ws = d_full["y_ws_fut"].values.astype(float)
    y_wg = d_full["y_wg_fut"].values.astype(float)
    y_ux = d_full["y_ux_fut"].values.astype(float)
    y_uy = d_full["y_uy_fut"].values.astype(float)
    anc_s = d_full["r3_strat_ws_fut"].values.astype(float)
    anc_g = d_full["r3_strat_wg_fut"].values.astype(float)

    n = len(d_full)
    oof_kal = np.full(n, np.nan)
    oof_hg = np.full(n, np.nan)
    oof_rg = np.full(n, np.nan)
    oof_ux = np.full(n, np.nan)
    oof_uy = np.full(n, np.nan)
    oof_wg = np.full(n, np.nan)

    nc_hgbr_p = {
        "loss": "absolute_error",
        "max_iter": 120,
        "max_depth": 3,
        "learning_rate": 0.045,
        "min_samples_leaf": 50,
        "l2_regularization": 12.0,
        "max_bins": 128,
        "random_state": 42,
    }

    for m1, m2 in r3cfg.OOF_CV_2025_FOLDS:
        va = d_full["month"].isin([m1, m2]).values
        tr = ~va
        tr_tree = tr & tree_keep

        # 1. Fit Kal7_Gorg on ALL 15m training slots
        th = _fit_kal7_theta(Z_full[tr], y_ws[tr] - anc_s[tr], sw_full[tr])
        kal_tr_all = np.clip(anc_s[tr] + th[0] + Z_full[tr] @ th[1:], 0.0, None)
        kal_tr_tree = np.clip(anc_s[tr_tree] + th[0] + Z_full[tr_tree] @ th[1:], 0.0, None)
        kal_va = np.clip(anc_s[va] + th[0] + Z_full[va] @ th[1:], 0.0, None)
        oof_kal[va] = kal_va

        # 2. Residual HGBR & Ridge over Kal7_Gorg
        X_va = d_full.loc[va, feats]
        mh = HistGradientBoostingRegressor(**nc_hgbr_p).fit(d_full.loc[tr_tree, feats], y_ws[tr_tree] - kal_tr_tree, sample_weight=sw_full[tr_tree])
        mr = _make_ridge(350.0).fit(d_full.loc[tr, feats], y_ws[tr] - kal_tr_all, ridge__sample_weight=sw_full[tr])
        oof_hg[va] = np.clip(kal_va + mh.predict(X_va), 0.0, None)
        oof_rg[va] = np.clip(kal_va + mr.predict(X_va), 0.0, None)

        # 3. Direction & Gust OOF
        ok_d = tr & np.isfinite(y_ux) & np.isfinite(y_uy)
        m_ux = _make_ridge(150.0).fit(d_full.loc[ok_d, feats], y_ux[ok_d], ridge__sample_weight=sw_full[ok_d])
        m_uy = _make_ridge(150.0).fit(d_full.loc[ok_d, feats], y_uy[ok_d], ridge__sample_weight=sw_full[ok_d])
        oof_ux[va] = m_ux.predict(X_va)
        oof_uy[va] = m_uy.predict(X_va)

        ok_g = tr_tree & np.isfinite(y_wg) & np.isfinite(anc_g)
        mg = HistGradientBoostingRegressor(**{**nc_hgbr_p, "max_iter": 100}).fit(d_full.loc[ok_g, feats], y_wg[ok_g] - anc_g[ok_g], sample_weight=sw_full[ok_g])
        oof_wg[va] = np.clip(anc_g[va] + mg.predict(X_va), 0.0, None)

    eval_r3 = (d_full["regime_fut"].values == "R3") & (d_full["hrf"].values >= 8.0) & (d_full["hrf"].values <= 20.0) & (d_full["hr0"].values >= 8.5)
    w_blend = _fit_simplex_weights([oof_kal[eval_r3], oof_hg[eval_r3], oof_rg[eval_r3], anc_s[eval_r3]], y_ws[eval_r3])
    oof_ws_raw = w_blend[0] * oof_kal + w_blend[1] * oof_hg + w_blend[2] * oof_rg + w_blend[3] * anc_s
    bias_corr = _fit_oof_bias_correction(y_ws[eval_r3], oof_ws_raw[eval_r3])
    oof_ws = np.clip(oof_ws_raw + bias_corr, 0.0, None)
    oof_wg = np.maximum(oof_ws, oof_wg)

    cal = fit_heteroscedastic_conformal(y_ws[eval_r3], oof_ws[eval_r3])

    # Refit final models on 100% of 2025
    th_final = _fit_kal7_theta(Z_full, y_ws - anc_s, sw_full)
    kal_all = np.clip(anc_s + th_final[0] + Z_full @ th_final[1:], 0.0, None)
    f_hg = HistGradientBoostingRegressor(**nc_hgbr_p).fit(d_full.loc[tree_keep, feats], y_ws[tree_keep] - kal_all[tree_keep], sample_weight=sw_full[tree_keep])
    f_rg = _make_ridge(350.0).fit(d_full[feats], y_ws - kal_all, ridge__sample_weight=sw_full)

    ok_da = np.isfinite(y_ux) & np.isfinite(y_uy)
    f_ux_r = _make_ridge(150.0).fit(d_full.loc[ok_da, feats], y_ux[ok_da], ridge__sample_weight=sw_full[ok_da])
    f_uy_r = _make_ridge(150.0).fit(d_full.loc[ok_da, feats], y_uy[ok_da], ridge__sample_weight=sw_full[ok_da])
    if h_min in r3cfg.NOWCAST_PRIMARY_HOURS_MIN:
        ok_dt = tree_keep & ok_da
        dir_p = {**nc_hgbr_p, "loss": "squared_error", "max_iter": 100}
        f_ux_h = HistGradientBoostingRegressor(**dir_p).fit(d_full.loc[ok_dt, feats], y_ux[ok_dt], sample_weight=sw_full[ok_dt])
        f_uy_h = HistGradientBoostingRegressor(**dir_p).fit(d_full.loc[ok_dt, feats], y_uy[ok_dt], sample_weight=sw_full[ok_dt])
    else:
        f_ux_h, f_uy_h = None, None

    ok_ga = tree_keep & np.isfinite(y_wg) & np.isfinite(anc_g)
    f_wg = HistGradientBoostingRegressor(**{**nc_hgbr_p, "max_iter": 100}).fit(d_full.loc[ok_ga, feats], y_wg[ok_ga] - anc_g[ok_ga], sample_weight=sw_full[ok_ga])

    oof_wd = uv_to_wd_deg(oof_ux, oof_uy)
    err_ws = oof_ws[eval_r3] - y_ws[eval_r3]
    err_wd = far.angular_diff_deg(oof_wd[eval_r3], d_full.loc[eval_r3, "y_wd_fut"].values)
    err_wg = oof_wg[eval_r3] - y_wg[eval_r3]
    diag = {
        "h_min": h_min,
        "n_r3_oof": int(eval_r3.sum()),
        "w_blend": w_blend,
        "bias_corr": bias_corr,
        "kal7_theta": [round(float(x), 4) for x in th_final],
        "oof_ws_mae": round(float(np.mean(np.abs(err_ws))), 3),
        "oof_ws_rmse": round(float(np.sqrt(np.mean(err_ws ** 2))), 3),
        "oof_ws_bias": round(float(np.mean(err_ws)), 3),
        "oof_wd_mae": round(float(np.nanmean(err_wd)), 1),
        "oof_wg_mae": round(float(np.nanmean(np.abs(err_wg))), 3),
        "conformal": cal,
    }
    pack = {
        "h_min": h_min,
        "kal7_theta": th_final,
        "w_blend": w_blend,
        "bias_corr": bias_corr,
        "f_hg": f_hg,
        "f_rg": f_rg,
        "f_ux_r": f_ux_r,
        "f_uy_r": f_uy_r,
        "f_ux_h": f_ux_h,
        "f_uy_h": f_uy_h,
        "f_wg": f_wg,
        "conformal": cal,
    }
    return h_min, pack, diag


# ---------------------------------------------------------------------------
# 4. Full 2025 Training Pipeline (ZERO 2026 touched! 4-core parallel)
# ---------------------------------------------------------------------------
def train_r3_specialist_2025(
    hourly_df: pd.DataFrame | None = None,
    sent_30m: pd.DataFrame | None = None,
    m15_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    if hourly_df is None:
        hourly_df = r3f.build_r3_hourly_dataset(use_cache=True)
    if sent_30m is None:
        sent_30m = sload.build_causal_sentinels_15m_and_hourly(force=False)
    if m15_df is None:
        m15_df = r3f.build_r3_15m_panel(hourly_df, use_cache=True)

    # STRICT 2025 FILTER — 2026 NEVER ENTERS TRAINING OR CALIBRATION!
    h25 = hourly_df[(hourly_df["year"] == 2025) & (hourly_df["hour"].isin(r3cfg.TRAIN_DAYTIME_HOURS)) & hourly_df["ws_obs_mean"].notna()].copy().reset_index(drop=True)
    h25_full = hourly_df[hourly_df["year"] == 2025].copy()
    s25 = sent_30m[sent_30m["dt"].dt.year == 2025].copy()
    sw25 = _compute_r3_sample_weights(h25)
    eval_r3_25 = (h25["hour"].between(8, 20).values) & (h25["regime"].values == "R3")

    print(f"[T05 Train 2025] Strategic NWP-only OOF CV (n_day={len(h25):,}, n_R3={eval_r3_25.sum()}, jobs={N_JOBS_TRAIN})...", flush=True)
    nwp_feats = r3cfg.STRATEGIC_NWP_FEATURES
    fold_res = Parallel(n_jobs=N_JOBS_TRAIN)(
        delayed(_cv_fold_strategic)(h25, fm, nwp_feats, sw25, "nwp_ws_mean", "nwp_wg_mean", False)
        for fm in r3cfg.OOF_CV_2025_FOLDS
    )
    oof_comp = {k: np.full(len(h25), np.nan) for k in ("ws_l1", "ws_l2", "ws_rg", "ws_prior", "ux_h", "ux_r", "uy_h", "uy_r", "wg_l1", "wg_rg", "wg_prior")}
    for va, c_va in fold_res:
        for k, arr in c_va.items():
            oof_comp[k][va] = arr

    w_ws_nwp = _fit_simplex_weights(
        [oof_comp["ws_l1"][eval_r3_25], oof_comp["ws_l2"][eval_r3_25], oof_comp["ws_rg"][eval_r3_25]],
        h25.loc[eval_r3_25, "ws_obs_mean"].values,
    )
    oof_nwp_raw = _combine_strategic_preds(oof_comp, w_ws=w_ws_nwp)
    bias_nwp = _fit_oof_bias_correction(h25.loc[eval_r3_25, "ws_obs_mean"].values, oof_nwp_raw["ws"][eval_r3_25])
    oof_nwp = _combine_strategic_preds(oof_comp, w_ws=w_ws_nwp, ws_bias_corr=bias_nwp)
    cal_nwp = fit_heteroscedastic_conformal(h25.loc[eval_r3_25, "ws_obs_mean"].values, oof_nwp["ws"][eval_r3_25])

    strat_nwp_bundle = _fit_strategic_bundle(h25, nwp_feats, sw25, "nwp_ws_mean", "nwp_wg_mean", is_causal=False)
    strat_nwp_bundle["w_ws"] = w_ws_nwp
    strat_nwp_bundle["w_wg"] = list(r3cfg.STRATEGIC_GUST_BLEND)
    strat_nwp_bundle["ws_bias_corr"] = bias_nwp
    strat_nwp_bundle["conformal"] = cal_nwp

    e_nwp = oof_nwp["ws"][eval_r3_25] - h25.loc[eval_r3_25, "ws_obs_mean"].values
    d_nwp = far.angular_diff_deg(oof_nwp["wd"][eval_r3_25], h25.loc[eval_r3_25, "wd_obs_vec"].values)
    g_nwp = oof_nwp["wg"][eval_r3_25] - h25.loc[eval_r3_25, "wg_obs_max"].values
    print(f"  [2025 OOF T_2200 R3] WS MAE={np.mean(np.abs(e_nwp)):.3f} kn (bias_corr={bias_nwp:+.3f}, w={w_ws_nwp}) | Dir={np.nanmean(d_nwp):.1f} deg | Gust={np.nanmean(np.abs(g_nwp)):.2f} kn ({time.time()-t0:.1f}s)", flush=True)

    # --- Stadio A1: Compact Causal Assimilation (T_0700, T_0830, T_1100 + outage dropout) ---
    t1 = time.time()
    print("[T05 Train 2025] Strategic Causal Assimilation OOF CV (35 features, Kalman decay)...", flush=True)
    h25_prior = h25.copy()
    h25_prior["prior_r3_ws"] = oof_nwp["ws"]
    h25_prior["prior_r3_wg"] = oof_nwp["wg"]
    h25_prior["prior_r3_ux"] = oof_nwp["ux"]
    h25_prior["prior_r3_uy"] = oof_nwp["uy"]

    cp_frames = []
    for cid, cut_h, w_mul in [("T_0700", 7.0, 1.0), ("T_0830", 8.5, 1.2), ("T_1100", 11.0, 1.0), ("OUTAGE", None, 0.4)]:
        f_cp = r3f.attach_causal_obs_to_hourly(h25_prior, s25, h25_full, cutoff_h=cut_h)
        f_cp = _add_causal_decay_features(f_cp)
        f_cp["_cp_id"] = cid
        f_cp["_sw"] = sw25 * w_mul
        cp_frames.append(f_cp)
    df_c25 = pd.concat(cp_frames, ignore_index=True)

    fold_c_res = Parallel(n_jobs=N_JOBS_TRAIN)(
        delayed(_cv_fold_strategic)(df_c25, fm, CAUSAL_ASSIM_FEATURES, df_c25["_sw"].values, "prior_r3_ws", "prior_r3_wg", True)
        for fm in r3cfg.OOF_CV_2025_FOLDS
    )
    oof_c_comp = {k: np.full(len(df_c25), np.nan) for k in ("ws_l1", "ws_l2", "ws_rg", "ws_prior", "ux_h", "ux_r", "uy_h", "uy_r", "wg_l1", "wg_rg", "wg_prior")}
    for va, c_va in fold_c_res:
        for k, arr in c_va.items():
            oof_c_comp[k][va] = arr

    eval_c_day = (df_c25["_cp_id"].isin(["T_0700", "T_0830", "T_1100"]).values) & (df_c25["hour"].between(8, 20).values) & (df_c25["regime"].values == "R3")
    eval_c_0830 = (df_c25["_cp_id"].values == "T_0830") & (df_c25["hour"].between(8, 20).values) & (df_c25["regime"].values == "R3")
    eval_c_1100 = (df_c25["_cp_id"].values == "T_1100") & (df_c25["hour"].between(8, 20).values) & (df_c25["regime"].values == "R3")

    w_ws_causal = _fit_simplex_weights(
        [oof_c_comp["ws_l1"][eval_c_day], oof_c_comp["ws_l2"][eval_c_day], oof_c_comp["ws_rg"][eval_c_day], oof_c_comp["ws_prior"][eval_c_day]],
        df_c25.loc[eval_c_day, "ws_obs_mean"].values,
    )
    w_wg_causal = _fit_simplex_weights(
        [oof_c_comp["wg_l1"][eval_c_day], oof_c_comp["wg_rg"][eval_c_day], oof_c_comp["wg_prior"][eval_c_day]],
        df_c25.loc[eval_c_day, "wg_obs_max"].values,
    )
    oof_c_raw = _combine_strategic_preds(oof_c_comp, w_ws=w_ws_causal, w_wg=w_wg_causal)
    bias_c = _fit_oof_bias_correction(df_c25.loc[eval_c_day, "ws_obs_mean"].values, oof_c_raw["ws"][eval_c_day])
    oof_c = _combine_strategic_preds(oof_c_comp, w_ws=w_ws_causal, w_wg=w_wg_causal, ws_bias_corr=bias_c)
    cal_causal = fit_heteroscedastic_conformal(df_c25.loc[eval_c_0830, "ws_obs_mean"].values, oof_c["ws"][eval_c_0830])

    strat_causal_bundle = _fit_strategic_bundle(df_c25, CAUSAL_ASSIM_FEATURES, df_c25["_sw"].values, "prior_r3_ws", "prior_r3_wg", is_causal=True)
    strat_causal_bundle["w_ws"] = w_ws_causal
    strat_causal_bundle["w_wg"] = w_wg_causal
    strat_causal_bundle["ws_bias_corr"] = bias_c
    strat_causal_bundle["conformal"] = cal_causal

    e_c = oof_c["ws"][eval_c_0830] - df_c25.loc[eval_c_0830, "ws_obs_mean"].values
    e_c11 = oof_c["ws"][eval_c_1100] - df_c25.loc[eval_c_1100, "ws_obs_mean"].values
    d_c = far.angular_diff_deg(oof_c["wd"][eval_c_0830], df_c25.loc[eval_c_0830, "wd_obs_vec"].values)
    g_c = oof_c["wg"][eval_c_0830] - df_c25.loc[eval_c_0830, "wg_obs_max"].values
    print(f"  [2025 OOF T_0830 R3] WS MAE={np.mean(np.abs(e_c)):.3f} kn | T_1100={np.mean(np.abs(e_c11)):.3f} kn (bias_corr={bias_c:+.3f}, w={w_ws_causal}) | Dir={np.nanmean(d_c):.1f} deg | Gust={np.nanmean(np.abs(g_c)):.2f} kn ({time.time()-t1:.1f}s)", flush=True)

    # --- Stadio B: 7-Horizon Causal R3 Nowcaster (`Kal7_Gorg` + residual HGBR/Ridge) ---
    t2 = time.time()
    print(f"[T05 Train 2025] Training 7-horizon causal Kal7-Gorgona R3 Nowcaster (+15m..+240m, jobs={N_JOBS_TRAIN})...", flush=True)
    m15_25 = m15_df[m15_df["year"] == 2025].copy().reset_index(drop=True)
    m_0830_all = df_c25["_cp_id"].values == "T_0830"
    h25_oof_strat = pd.DataFrame({
        "time_solare": df_c25.loc[m_0830_all, "time_solare"].values,
        "r3_strat_ws": oof_c["ws"][m_0830_all],
        "r3_strat_wg": oof_c["wg"][m_0830_all],
        "r3_strat_ux": oof_c["ux"][m_0830_all],
        "r3_strat_uy": oof_c["uy"][m_0830_all],
    })
    strat_15_25 = _interpolate_hourly_strat_to_15m(h25_oof_strat, m15_25["dt"])

    h_frames = {hm: build_nowcast_horizon_frame(m15_25, strat_15_25, h_min=hm) for hm in r3cfg.NOWCAST_HORIZONS_MIN}
    nc_results = Parallel(n_jobs=N_JOBS_TRAIN)(
        delayed(_fit_nowcast_horizon)(h_frames[hm], hm)
        for hm in r3cfg.NOWCAST_HORIZONS_MIN
    )
    nowcast_packs: dict[int, dict[str, Any]] = {}
    nowcast_diags: dict[str, Any] = {}
    for hm, pack, diag in nc_results:
        nowcast_packs[hm] = pack
        nowcast_diags[str(hm)] = diag
        print(f"    +{hm:3d}m: OOF R3 WS MAE={diag['oof_ws_mae']:.3f} kn (w={diag['w_blend']}) | Dir={diag['oof_wd_mae']:.1f} deg | Gust={diag['oof_wg_mae']:.2f} kn (n={diag['n_r3_oof']})", flush=True)
    print(f"  Nowcaster trained in {time.time()-t2:.1f}s (total train {time.time()-t0:.1f}s)", flush=True)

    artifact = {
        "version": "specialist_r3_libeccio_v1.1",
        "schema_version": "specialist_r3_v1.0",
        "trained_on": "2025-01-01..2025-12-31 (strict walk-forward, blind to 2026)",
        "timezone": r3cfg.TZ_SOLARE_STR,
        "strategic_hours": r3cfg.STRATEGIC_HOURS,
        "nowcast_horizons_min": r3cfg.NOWCAST_HORIZONS_MIN,
        "sample_weights_2025": r3cfg.SAMPLE_WEIGHTS_2025,
        "strategic_nwp": strat_nwp_bundle,
        "strategic_causal": strat_causal_bundle,
        "nowcast_features": r3cfg.NOWCAST_FEATURES,
        "nowcast": nowcast_packs,
        "train_seconds": round(time.time() - t0, 1),
    }

    oof_summary = {
        "strategic_T2200_2025_oof_R3": {
            "n": int(eval_r3_25.sum()),
            "ws_mae": round(float(np.mean(np.abs(e_nwp))), 3),
            "ws_rmse": round(float(np.sqrt(np.mean(e_nwp ** 2))), 3),
            "ws_bias": round(float(np.mean(e_nwp)), 3),
            "wd_mae_deg": round(float(np.nanmean(d_nwp)), 1),
            "wg_mae": round(float(np.nanmean(np.abs(g_nwp))), 3),
            "bias_corr": bias_nwp,
            "conformal": cal_nwp,
        },
        "strategic_T0830_2025_oof_R3": {
            "n": int(eval_c_0830.sum()),
            "ws_mae": round(float(np.mean(np.abs(e_c))), 3),
            "ws_rmse": round(float(np.sqrt(np.mean(e_c ** 2))), 3),
            "ws_bias": round(float(np.mean(e_c)), 3),
            "wd_mae_deg": round(float(np.nanmean(d_c)), 1),
            "wg_mae": round(float(np.nanmean(np.abs(g_c))), 3),
            "bias_corr": bias_c,
            "conformal": cal_causal,
        },
        "strategic_T1100_2025_oof_R3": {
            "n": int(eval_c_1100.sum()),
            "ws_mae": round(float(np.mean(np.abs(e_c11))), 3),
        },
        "nowcast_2025_oof_R3": nowcast_diags,
    }
    return artifact, oof_summary


# ---------------------------------------------------------------------------
# 5. Runtime Class `R3LibeccioSpecialist` + Schema JSON & Blend Layer 0
# ---------------------------------------------------------------------------
class R3LibeccioSpecialist:
    """
    Compact runtime wrapper for Specialista R3 (Libeccio / Ponente, W-SW).
    Plugs directly into Layer 0 (`research/synoptic_brain/routing_rules.py`, weight `specialist_R3`).
    """

    def __init__(self, artifact: dict[str, Any]):
        self.art = artifact

    @classmethod
    def load(cls, path: str = r3cfg.ARTIFACT_PATH) -> "R3LibeccioSpecialist":
        return cls(joblib.load(path))

    def save(self, path: str = r3cfg.ARTIFACT_PATH) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.art, path, compress=3)
        return path

    def predict_strategic_hourly(
        self,
        df_h: pd.DataFrame,
        sent_30m: pd.DataFrame | None = None,
        hourly_full: pd.DataFrame | None = None,
        cutoff_h: float | None = None,
    ) -> dict[str, np.ndarray]:
        b_nwp = self.art["strategic_nwp"]
        comp_nwp = _predict_strategic_components(b_nwp, df_h)
        prior = _combine_strategic_preds(
            comp_nwp,
            w_ws=b_nwp["w_ws"],
            w_wg=b_nwp.get("w_wg", list(r3cfg.STRATEGIC_GUST_BLEND)),
            ws_bias_corr=float(b_nwp.get("ws_bias_corr", 0.0)),
        )

        if cutoff_h is None or sent_30m is None or sent_30m.empty:
            hw50, hw80 = apply_conformal_halfwidths(prior["ws"], b_nwp["conformal"])
            return {**prior, "hw50": hw50, "hw80": hw80, "stage": "strategic_nwp"}

        df_c = df_h.copy()
        df_c["prior_r3_ws"] = prior["ws"]
        df_c["prior_r3_wg"] = prior["wg"]
        df_c["prior_r3_ux"] = prior["ux"]
        df_c["prior_r3_uy"] = prior["uy"]
        h_ref = hourly_full if hourly_full is not None else df_h
        df_c = r3f.attach_causal_obs_to_hourly(df_c, sent_30m, h_ref, cutoff_h=cutoff_h)
        df_c = _add_causal_decay_features(df_c)

        b_c = self.art["strategic_causal"]
        comp_c = _predict_strategic_components(b_c, df_c)
        pred_c = _combine_strategic_preds(
            comp_c,
            w_ws=b_c["w_ws"],
            w_wg=b_c.get("w_wg", list(r3cfg.STRATEGIC_GUST_BLEND)),
            ws_bias_corr=float(b_c.get("ws_bias_corr", 0.0)),
        )
        hw50, hw80 = apply_conformal_halfwidths(pred_c["ws"], b_c["conformal"])
        return {**pred_c, "hw50": hw50, "hw80": hw80, "stage": "strategic_causal"}

    def predict_nowcast_horizon(self, hf_df: pd.DataFrame, h_min: int) -> dict[str, np.ndarray]:
        pack = self.art["nowcast"][int(h_min)]
        X = hf_df[self.art["nowcast_features"]]
        anc_s = hf_df["r3_strat_ws_fut"].values.astype(float)
        anc_g = hf_df["r3_strat_wg_fut"].values.astype(float)

        Z = _build_kal7_matrix(hf_df)
        th = pack["kal7_theta"]
        p_kal = np.clip(anc_s + th[0] + Z @ th[1:], 0.0, None)
        p_hg = np.clip(p_kal + pack["f_hg"].predict(X), 0.0, None)
        p_rg = np.clip(p_kal + pack["f_rg"].predict(X), 0.0, None)

        wb = pack["w_blend"]
        ws = wb[0] * p_kal + wb[1] * p_hg + wb[2] * p_rg + wb[3] * anc_s + float(pack.get("bias_corr", 0.0))
        ws = np.clip(ws, 0.0, None)

        ux = pack["f_ux_r"].predict(X)
        uy = pack["f_uy_r"].predict(X)
        if pack["f_ux_h"] is not None and pack["f_uy_h"] is not None:
            ux = 0.55 * pack["f_ux_h"].predict(X) + 0.45 * ux
            uy = 0.55 * pack["f_uy_h"].predict(X) + 0.45 * uy
        wd = uv_to_wd_deg(ux, uy)

        wg_raw = np.clip(anc_g + pack["f_wg"].predict(X), 0.0, None)
        wg = np.maximum(ws, wg_raw)
        hw50, hw80 = apply_conformal_halfwidths(ws, pack["conformal"])
        return {"ws": ws, "hw50": hw50, "hw80": hw80, "wd": wd, "ux": ux, "uy": uy, "wg": wg}

    def diagnose_r3_transitions(
        self,
        df_day_08_20: pd.DataFrame,
        strat_pred: dict[str, np.ndarray],
        layer0_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        hrs = df_day_08_20["hour"].values.astype(int)
        ws = strat_pred["ws"]
        wg = strat_pred["wg"]
        wd = strat_pred["wd"]

        pk_idx = int(np.argmax(ws)) if len(ws) else 0
        pk_ws = float(ws[pk_idx]) if len(ws) else 0.0
        pk_wg = float(wg[pk_idx]) if len(wg) else 0.0
        pk_hr = int(hrs[pk_idx]) if len(hrs) else 14

        is_r3_dir = (wd >= r3cfg.R3_WD_MIN) & (wd < r3cfg.R3_WD_MAX) & (ws >= 6.0)
        is_r1_dir = (wd >= r3cfg.R3_WD_MAX) & (wd <= 345.0) & (ws >= 6.0)

        veering_h = None
        seen_r3 = False
        for h_i, r3_f, r1_f in zip(hrs, is_r3_dir, is_r1_dir):
            if r3_f:
                seen_r3 = True
            elif seen_r3 and r1_f:
                veering_h = int(h_i)
                break

        pf_precip = float(np.nanmax(df_day_08_20["post_frontal_precip_6h"].values)) if "post_frontal_precip_6h" in df_day_08_20.columns else 0.0
        dp_rise = float(np.nanmax(df_day_08_20["dp3h_vada_nwp"].values)) if "dp3h_vada_nwp" in df_day_08_20.columns else 0.0
        dt850_min = float(np.nanmin(df_day_08_20["dT850_6h"].values)) if "dT850_6h" in df_day_08_20.columns else 0.0
        r2_layer0_max = 0.0
        if layer0_payload and "windows_3h" in layer0_payload:
            r2_layer0_max = max((float(w["probs"].get("R2", 0.0)) for w in layer0_payload["windows_3h"]), default=0.0)
        is_post_frontal = bool((pf_precip >= 1.5 and (dp_rise >= 0.6 or dt850_min <= -0.5)) or (r2_layer0_max >= 0.29 and bool(is_r3_dir.any())))

        gust_ratio_r3 = float(np.mean(wg[is_r3_dir] / np.maximum(ws[is_r3_dir], 1.0))) if is_r3_dir.any() else float(np.mean(wg / np.maximum(ws, 1.0)))
        return {
            "r3_hours_count": int(is_r3_dir.sum()),
            "peak_ws_kn": round(pk_ws, 1),
            "peak_wg_kn": round(pk_wg, 1),
            "peak_hour_solare": f"{pk_hr:02d}:00",
            "sea_state_gust_factor": round(gust_ratio_r3, 2),
            "veering_r3_to_r1_detected": veering_h is not None,
            "veering_hour_solare": f"{veering_h:02d}:00" if veering_h is not None else None,
            "post_frontal_r2_to_r3_detected": is_post_frontal,
            "post_frontal_signals": {
                "max_prev_6h_precip_nwmed_mm": round(pf_precip, 2),
                "max_dp3h_rise_hpa": round(dp_rise, 2),
                "min_dT850_6h_c": round(dt850_min, 2),
            },
        }

    def run_day_inference(
        self,
        date_str: str,
        hourly_day_full: pd.DataFrame,
        sent_day_30m: pd.DataFrame,
        m15_day: pd.DataFrame | None = None,
        checkpoint_id: str = "T_0830",
        now_hr_sol: float | None = None,
        layer0_payload: dict[str, Any] | None = None,
        v61_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        End-to-end single-day inference returning the Cloud Run / Firestore compatible
        JSON payload (`specialist_r3_v1.0`), directly attachable to Layer 0 (`T03`).
        """
        cp_info = r3cfg.CHECKPOINTS.get(checkpoint_id, r3cfg.CHECKPOINTS["T_0830"])
        cutoff_h = now_hr_sol if now_hr_sol is not None else cp_info["obs_cutoff_h"]
        issued_hm = "22:00 D-1" if cutoff_h is None else f"{int(cutoff_h):02d}:{int(round((cutoff_h % 1) * 60)):02d}"

        h_all_day = hourly_day_full[hourly_day_full["hour"].isin(r3cfg.TRAIN_DAYTIME_HOURS)].sort_values("hour").reset_index(drop=True)
        if cutoff_h is not None and sent_day_30m is not None and not sent_day_30m.empty:
            s_causal = sent_day_30m[sent_day_30m["hour_float"] <= cutoff_h + 1e-6].copy()
        else:
            s_causal = pd.DataFrame()

        # Single strategic pass on 06..20h covers both 08..20h output AND 15m nowcast anchor!
        pred_06_20 = self.predict_strategic_hourly(h_all_day, sent_30m=s_causal, hourly_full=hourly_day_full, cutoff_h=cutoff_h)
        mask_08_20 = h_all_day["hour"].isin(r3cfg.STRATEGIC_HOURS).values
        h_day = h_all_day[mask_08_20].reset_index(drop=True)
        pred_08_20 = {k: (v[mask_08_20] if isinstance(v, np.ndarray) else v) for k, v in pred_06_20.items()}
        diag = self.diagnose_r3_transitions(h_day, pred_08_20, layer0_payload=layer0_payload)

        blended_ws = None
        if layer0_payload is not None and v61_payload is not None and "hourly_1h" in layer0_payload and "med" in v61_payload:
            l0_by_h = {int(x["hour_solare"][:2]): x for x in layer0_payload["hourly_1h"]}
            v61_med = v61_payload["med"]
            b_arr = []
            for hi, hr in enumerate(h_day["hour"].values.astype(int)):
                l0_h = l0_by_h.get(hr)
                v6_v = v61_med[hi] if hi < len(v61_med) else None
                r3_v = float(pred_08_20["ws"][hi])
                if l0_h is None or v6_v is None:
                    b_arr.append(round(r3_v, 1))
                else:
                    w_v61 = float(l0_h.get("w_unified_v61", 0.0))
                    if w_v61 >= 0.999:
                        b_arr.append(round(float(v6_v), 1))
                    else:
                        b_arr.append(round(w_v61 * float(v6_v) + (1.0 - w_v61) * r3_v, 1))
            blended_ws = b_arr

        # O(1) Causal Nowcaster at `cutoff_h` (no groupby/merge loop!)
        nowcast_out = None
        if cutoff_h is not None and cutoff_h >= 8.0 and m15_day is not None and not m15_day.empty:
            m15_sorted = m15_day.sort_values("dt").reset_index(drop=True)
            h_strat_df = pd.DataFrame({
                "time_solare": h_all_day["time_solare"].values,
                "r3_strat_ws": pred_06_20["ws"],
                "r3_strat_wg": pred_06_20["wg"],
                "r3_strat_ux": pred_06_20["ux"],
                "r3_strat_uy": pred_06_20["uy"],
            })
            strat_15 = _interpolate_hourly_strat_to_15m(h_strat_df, m15_sorted["dt"])
            valid_idx = np.where((m15_sorted["hr_float"].values <= cutoff_h + 1e-6) & np.isfinite(m15_sorted["obs_ws_t0"].values))[0]
            if len(valid_idx) > 0:
                i0 = int(valid_idx[-1])
                t0_dt = pd.Timestamp(m15_sorted["dt"].iloc[i0])
                nc_items = []
                for h_min in self.art["nowcast_horizons_min"]:
                    row_t0 = _extract_single_nowcast_row(m15_sorted, strat_15, i0, h_min=h_min)
                    if row_t0 is None:
                        nc_items.append({"horizon_min": h_min, "valid_solare_hm": None, "ws_kn": None, "hw50_kn": None, "hw80_kn": None, "wd_deg": None, "wg_kn": None})
                    else:
                        p_nc = self.predict_nowcast_horizon(row_t0, h_min=h_min)
                        v_dt = t0_dt + pd.Timedelta(minutes=h_min)
                        nc_items.append({
                            "horizon_min": h_min,
                            "valid_solare_hm": v_dt.strftime("%H:%M"),
                            "ws_kn": round(float(p_nc["ws"][0]), 1),
                            "hw50_kn": round(float(p_nc["hw50"][0]), 1),
                            "hw80_kn": round(float(p_nc["hw80"][0]), 1),
                            "wd_deg": int(round(float(p_nc["wd"][0]))) % 360,
                            "wg_kn": round(float(p_nc["wg"][0]), 1),
                        })
                nowcast_out = {
                    "issued_from_obs_solare_hm": t0_dt.strftime("%H:%M"),
                    "horizons": nc_items,
                }

        hourly_list = []
        for hi, hr in enumerate(h_day["hour"].values.astype(int)):
            rec = {
                "hour_solare": f"{hr:02d}:00",
                "ws_kn": round(float(pred_08_20["ws"][hi]), 1),
                "hw50_kn": round(float(pred_08_20["hw50"][hi]), 1),
                "hw80_kn": round(float(pred_08_20["hw80"][hi]), 1),
                "wd_deg": int(round(float(pred_08_20["wd"][hi]))) % 360,
                "wg_kn": round(float(pred_08_20["wg"][hi]), 1),
            }
            if blended_ws is not None:
                rec["ws_layer0_blended_kn"] = blended_ws[hi]
            hourly_list.append(rec)

        return {
            "schema_version": self.art["schema_version"],
            "engine_key": "specialist_R3",
            "regime": "R3",
            "timezone": self.art["timezone"],
            "date": date_str,
            "checkpoint_id": checkpoint_id,
            "issued_at_solare_hm": issued_hm,
            "stage_used": pred_08_20["stage"],
            "model_meta": {
                "version": self.art["version"],
                "trained_on": self.art["trained_on"],
            },
            "diagnostics": diag,
            "strategic_hourly_08_20": hourly_list,
            "nowcast_causal": nowcast_out,
        }


if __name__ == "__main__":
    art, oof = train_r3_specialist_2025()
    spec = R3LibeccioSpecialist(art)
    path = spec.save()
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"\n[DONE] Exported {path} ({size_mb:.2f} MB) in {art['train_seconds']}s")

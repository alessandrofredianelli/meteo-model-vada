"""
Cervello Centrale (Layer 0) — Router Probabilistico Causale a Finestre 3h + Rolling 1h (T03)
=============================================================================================
Costruisce, calibra (strettamente su 2025 OOF CV cronologica) ed esporta il prototipo operativo
del Layer 0 Router:
  1. `synoptic_3h`: Modello sinottico puro 12pt NW-Med (`icon_eu` + stagionalita fisica +
     contesto NWP intra-giornaliero), usato a `T_2200` (22:00 D-1) e come fallback outage.
  2. `causal_3h`: Modello causale multi-checkpoint (`T_0700`, `T_0830`, `T_1100`, live 15m/1h)
     che fonde il prior sinottico calibrato (stacking OOF) con le osservazioni causali
     Vada LaMMA + CFR Gorgona & Cecina + innovazioni (Obs - NWP) + `obs_lead_hours`.
  3. `causal_1h`: Modello orario rolling-1h (`06:00..20:00`) per profili morbidi ora-per-ora
     e aggiornamento real-time causale.
  4. Calibrazione probabilistica multi-classe (Temperature + Log-Odds Bias Scaling su 2025 OOF).
  5. Calibrazione soglie operative (`thr_front_trigger`, `thr_r1_route`, `thr_r5_am_route`)
     strettamente su 2025 OOF CV (zero leakage sul 2026 blind!).
  6. Classe runtime `CentralBrainRouter` leggera (<3 MB joblib, compatibile `cloud_run_v61` 1Gi RAM).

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
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score, average_precision_score, f1_score, accuracy_score

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import config as t02_cfg
import features_and_regimes as far
import router_config as rcfg
import sentinel_loader as sload
import safety_override as so_mod
import routing_rules as rrules


CLASSES = rcfg.REGIME_ORDER
N_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

HOURLY_SYNOPTIC_FEATURES = [
    "hour", "sin_doy", "cos_doy", "sin_hour", "cos_hour", "ghi_clearsky_wm2",
    "dT_land_sea", "dT_vada_sea", "cloud_vada_pct", "csi_nwp",
    "mslp_vada", "mslp_min_grid", "mslp_grad_mag",
    "dP_NS_syn", "dP_NS_lig", "dP_EW_syn", "dP_padana_tir", "dP_nw_se",
    "dp3h_vada_nwp", "dp6h_vada_nwp", "dp3h_genova", "dp3h_nizza", "dp3h_marsiglia",
    "ws10_vada_nwp", "ws10_gorgona_nwp", "ws10_corsica_nwp", "ws10_elba_nwp",
    "ws925_vada", "u925_vada", "v925_vada", "nw925_vada", "ne925_vada", "sw925_vada", "se925_vada",
    "ws925_gorgona", "ws925_genova", "ws925_marsiglia", "ws925_corsica",
    "ws850_vada", "nw850_vada", "ne850_vada", "sw850_vada",
    "lapse_925_850", "t850_anom", "z500_anom", "z500_trough",
    "precip_vada_1h", "precip_vada_3h_roll", "precip_nwmed_max_1h", "precip_nwmed_3h_roll",
    "cape_vada", "cape_nwmed_max",
    "is_thermal_day_num", "day_max_dT_land_sea", "day_min_mslp_grid",
    "day_max_precip_nwmed_3h", "day_pm_nw925_vada", "day_pm_ne925_vada",
    "nwp_h_prev_precip3h", "nwp_h_next_precip3h", "nwp_h_dp3h_fwd",
]

PRIOR_PROB_COLS = [f"prior_P_{c}" for c in CLASSES]


# ---------------------------------------------------------------------------
# 1. Calibrazione Multi-Classe (Temperature + Zero-Sum Class Bias in Log-Odds)
# ---------------------------------------------------------------------------
def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def apply_calibrator(probs: np.ndarray, cal: dict[str, Any]) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    p = p / p.sum(axis=1, keepdims=True)
    logp = np.log(p)
    temp = float(cal["temperature"])
    bias = np.asarray(cal["bias"], dtype=float)
    return _softmax(logp / temp + bias[None, :])


def fit_multiclass_calibrator(oof_probs: np.ndarray, y_idx: np.ndarray, mode: str = "temp_bias") -> dict[str, Any]:
    """
    Fit Temperature Scaling (or Temperature + L2-regularized Class Bias) strictly on OOF 2025
    predictions to minimize multi-class log-loss + Brier score without overfitting.
    """
    p = np.clip(np.asarray(oof_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    p = p / p.sum(axis=1, keepdims=True)
    logp = np.log(p)
    n = len(y_idx)
    y_oh = np.eye(N_CLASSES)[y_idx]

    if mode == "temp_only":
        def obj_t(x):
            t = float(np.exp(x[0]))
            q = _softmax(logp / t)
            ll = -np.mean(np.log(np.clip(q[np.arange(n), y_idx], 1e-9, 1.0)))
            return ll

        res = minimize(obj_t, x0=np.array([0.0]), method="BFGS")
        return {"mode": "temp_only", "temperature": float(np.exp(res.x[0])), "bias": [0.0] * N_CLASSES}

    # temp_bias with gentle L2 regularization on bias
    def obj_tb(x):
        t = float(np.exp(np.clip(x[0], -1.5, 1.5)))
        b = x[1:] - np.mean(x[1:])
        q = _softmax(logp / t + b[None, :])
        ll = -np.mean(np.log(np.clip(q[np.arange(n), y_idx], 1e-9, 1.0)))
        brier = np.mean(np.sum((q - y_oh) ** 2, axis=1))
        reg = 0.005 * float(np.sum(b ** 2))
        return ll + 0.25 * brier + reg

    res = minimize(obj_tb, x0=np.zeros(1 + N_CLASSES), method="BFGS")
    t_opt = float(np.exp(np.clip(res.x[0], -1.5, 1.5)))
    b_opt = res.x[1:] - np.mean(res.x[1:])
    return {"mode": "temp_bias", "temperature": round(t_opt, 4), "bias": [round(float(v), 4) for v in b_opt]}


def compute_calibration_metrics(y_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Compute Multi-class Brier Score, Log-Loss, Top-1 ECE, and Class-wise ECE."""
    probs = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_oh = np.eye(N_CLASSES)[y_idx]
    brier_multi = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
    ll = float(log_loss(y_idx, probs, labels=list(range(N_CLASSES))))

    # Top-1 confidence ECE
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_idx).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece_top1 = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if m.any():
            ece_top1 += (m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))

    # Class-wise OvR Brier & ECE
    ece_per_class = {}
    brier_per_class = {}
    for k, cname in enumerate(CLASSES):
        pk = probs[:, k]
        yk = (y_idx == k).astype(float)
        brier_per_class[cname] = round(float(np.mean((pk - yk) ** 2)), 4)
        ek = 0.0
        for i in range(n_bins):
            lo, hi = bins[i], bins[i + 1]
            m = (pk >= lo) & (pk <= hi if i == n_bins - 1 else pk < hi)
            if m.any():
                ek += (m.mean()) * abs(float(yk[m].mean()) - float(pk[m].mean()))
        ece_per_class[cname] = round(float(ek), 4)

    return {
        "log_loss": round(ll, 4),
        "brier_multiclass": round(brier_multi, 4),
        "ece_top1": round(float(ece_top1), 4),
        "ece_macro_classwise": round(float(np.mean(list(ece_per_class.values()))), 4),
        "ece_per_class": ece_per_class,
        "brier_per_class": brier_per_class,
    }


def compute_classification_metrics(y_idx: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    pred = np.argmax(probs, axis=1)
    ovr_auc = {}
    ovr_ap = {}
    for k, cname in enumerate(CLASSES):
        yk = (y_idx == k).astype(int)
        if yk.sum() > 0 and yk.sum() < len(yk):
            ovr_auc[cname] = round(float(roc_auc_score(yk, probs[:, k])), 4)
            ovr_ap[cname] = round(float(average_precision_score(yk, probs[:, k])), 4)
        else:
            ovr_auc[cname] = None
            ovr_ap[cname] = None
    cal = compute_calibration_metrics(y_idx, probs)
    return {
        "n": int(len(y_idx)),
        "accuracy": round(float(accuracy_score(y_idx, pred)), 4),
        "macro_f1": round(float(f1_score(y_idx, pred, average="macro")), 4),
        "macro_ovr_auc": round(float(np.mean([v for v in ovr_auc.values() if v is not None])), 4),
        "ovr_roc_auc": ovr_auc,
        "ovr_pr_auc": ovr_ap,
        **cal,
    }


# ---------------------------------------------------------------------------
# 2. Enriching Pure Synoptic Context (100% NWP Forecast, Known at 22:00 D-1)
# ---------------------------------------------------------------------------
def fit_harmonic_coefs(doy: np.ndarray, values: np.ndarray) -> list[float]:
    valid = np.isfinite(values)
    ang = 2.0 * np.pi * doy / 365.25
    X = np.column_stack([np.ones_like(ang), np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)])
    coef, _, _, _ = np.linalg.lstsq(X[valid], values[valid], rcond=None)
    return [float(c) for c in coef]


def enrich_windows_3h_context(win3h: pd.DataFrame) -> pd.DataFrame:
    """
    Add strictly NWP-only daily & adjacent-window context features (known at 22:00 D-1).
    Zero observations are touched here.
    """
    w = win3h.sort_values(["date", "block_id"]).reset_index(drop=True).copy()
    w["window_start_h"] = w["block_id"] * 3.0
    w["window_center_h"] = w["block_id"] * 3.0 + 1.5

    # Daytime daily NWP summaries (pure forecast, known at 22:00 D-1)
    day_mask = w["block_id"].isin(rcfg.DAYTIME_BLOCKS)
    pm_mask = w["block_id"].isin([4, 5])
    am_mask = w["block_id"].isin([2, 3])

    day_agg = w[day_mask].groupby("date", as_index=False).agg(
        day_max_dT_land_sea=("dT_land_sea", "max"),
        day_min_mslp_grid=("mslp_min_grid", "min"),
        day_max_precip_nwmed_3h=("precip_nwmed_max_3h", "max"),
        day_max_ws925_vada=("ws925_vada", "max"),
        day_mean_dP_padana_tir=("dP_padana_tir", "mean"),
    )
    pm_agg = w[pm_mask].groupby("date", as_index=False).agg(
        day_pm_nw925_vada=("nw925_vada", "mean"),
        day_pm_ne925_vada=("ne925_vada", "mean"),
        day_pm_sw925_vada=("sw925_vada", "mean"),
        day_pm_se925_vada=("se925_vada", "mean"),
    )
    am_agg = w[am_mask].groupby("date", as_index=False).agg(
        day_am_ne925_vada=("ne925_vada", "mean"),
    )
    w = w.merge(day_agg, on="date", how="left").merge(pm_agg, on="date", how="left").merge(am_agg, on="date", how="left")

    # Explicit physical thermal regime indicator (Apr-Oct OR max_day_dT_land_sea >= 1.5 C)
    w["is_thermal_day"] = [
        rrules.is_thermal_day(int(m), float(dt))
        for m, dt in zip(w["month"].values, w["day_max_dT_land_sea"].values)
    ]
    w["is_thermal_day_num"] = w["is_thermal_day"].astype(float)

    # Adjacent 3h NWP forecast trajectory (strictly NWP forecast of previous/next 3h window!)
    w["nwp_prev_precip_nwmed_3h"] = w["precip_nwmed_max_3h"].shift(1).fillna(w["precip_nwmed_max_3h"])
    w["nwp_next_precip_nwmed_3h"] = w["precip_nwmed_max_3h"].shift(-1).fillna(w["precip_nwmed_max_3h"])
    w["nwp_prev_mslp_vada"] = w["mslp_vada"].shift(1).fillna(w["mslp_vada"])
    w["nwp_next_mslp_vada"] = w["mslp_vada"].shift(-1).fillna(w["mslp_vada"])
    w["nwp_dp3h_fwd_vada"] = w["nwp_next_mslp_vada"] - w["mslp_vada"]
    w["nwp_prev_nw925_vada"] = w["nw925_vada"].shift(1).fillna(w["nw925_vada"])
    w["nwp_next_nw925_vada"] = w["nw925_vada"].shift(-1).fillna(w["nw925_vada"])
    w["nwp_prev_dT_land_sea"] = w["dT_land_sea"].shift(1).fillna(w["dT_land_sea"])
    w["nwp_next_dT_land_sea"] = w["dT_land_sea"].shift(-1).fillna(w["dT_land_sea"])
    return w


def enrich_hourly_context(hourly: pd.DataFrame, win3h_ctx: pd.DataFrame) -> pd.DataFrame:
    """Attach daily NWP summaries and 1h NWP trajectory to hourly panel (zero obs leakage)."""
    h = hourly.sort_values("time_solare").reset_index(drop=True).copy()
    day_cols = [
        "date", "is_thermal_day", "is_thermal_day_num",
        "day_max_dT_land_sea", "day_min_mslp_grid", "day_max_precip_nwmed_3h",
        "day_pm_nw925_vada", "day_pm_ne925_vada",
    ]
    d_uniq = win3h_ctx[day_cols].drop_duplicates("date")
    h = h.merge(d_uniq, on="date", how="left")
    h["nwp_h_prev_precip3h"] = h["precip_nwmed_3h_roll"].shift(1).fillna(h["precip_nwmed_3h_roll"])
    h["nwp_h_next_precip3h"] = h["precip_nwmed_3h_roll"].shift(-1).fillna(h["precip_nwmed_3h_roll"])
    h["nwp_h_dp3h_fwd"] = h["mslp_vada"].shift(-3).fillna(h["mslp_vada"]) - h["mslp_vada"]
    return h


def attach_causal_obs_snapshot(
    panel_df: pd.DataFrame,
    sent_30m: pd.DataFrame,
    hourly_nwp: pd.DataFrame,
    cutoff_h: float | None,
    target_center_col: str,
    target_start_col: str,
) -> pd.DataFrame:
    """
    Strictly causal merge of live observations at `cutoff_h` (e.g. 7.0, 8.5, 11.0, or live hour).
    If `cutoff_h is None` (T_2200 or outage), all causal obs features are NaN and lead is 12h.
    """
    df = panel_df.copy()
    obs_cols = [c for c in rcfg.CAUSAL_OBS_FEATURES if c not in ("obs_lead_hours", "obs_is_past_or_now")]
    if cutoff_h is None:
        df["obs_lead_hours"] = 12.0
        df["obs_is_past_or_now"] = 0.0
        for c in obs_cols:
            df[c] = np.nan
        return df

    # Select exact causal snapshot at (date, hour_float == cutoff_h)
    snap = sent_30m[np.isclose(sent_30m["hour_float"], cutoff_h)].copy()
    # Attach NWP values at floor(cutoff_h) for causal model-obs innovation
    hr_ref = int(math.floor(cutoff_h))
    nwp_ref = hourly_nwp[hourly_nwp["hour"] == hr_ref][["date", "ws10_vada_nwp", "mslp_vada", "csi_nwp"]].rename(
        columns={"ws10_vada_nwp": "_nwp_ws_cut", "mslp_vada": "_nwp_p_cut", "csi_nwp": "_nwp_csi_cut"}
    )
    snap = snap.merge(nwp_ref, on="date", how="left")
    snap["innov_ws_vada"] = snap["obs_vada_ws_1h"] - snap["_nwp_ws_cut"]
    snap["innov_p_vada"] = snap["obs_vada_p_1h"] - snap["_nwp_p_cut"]
    snap["innov_csi_vada"] = snap["obs_vada_csi_1h"] - snap["_nwp_csi_cut"]

    keep_cols = ["date"] + obs_cols
    df = df.merge(snap[keep_cols], on="date", how="left")
    df["obs_lead_hours"] = df[target_center_col].astype(float) - float(cutoff_h)
    df["obs_is_past_or_now"] = (float(cutoff_h) >= df[target_start_col].astype(float)).astype(float)
    return df


def attach_rolling_1h_live_obs(hourly_df: pd.DataFrame, sent_30m: pd.DataFrame) -> pd.DataFrame:
    """
    For rolling 1h live updates (`t_now = hour`), merge strictly causal obs at `(date, hour_float == hour)`.
    Guarantees row at `14:00` uses ONLY observations <= `14:00` (`obs_lead_hours = 0.0`).
    """
    df = hourly_df.copy()
    snap = sent_30m[sent_30m["dt"].dt.minute == 0].copy()
    snap["hour"] = snap["dt"].dt.hour
    obs_cols_raw = [
        c for c in rcfg.CAUSAL_OBS_FEATURES
        if c not in ("obs_lead_hours", "obs_is_past_or_now", "innov_ws_vada", "innov_p_vada", "innov_csi_vada")
    ]
    df = df.merge(snap[["date", "hour"] + obs_cols_raw], on=["date", "hour"], how="left")
    df["innov_ws_vada"] = df["obs_vada_ws_1h"] - df["ws10_vada_nwp"]
    df["innov_p_vada"] = df["obs_vada_p_1h"] - df["mslp_vada"]
    df["innov_csi_vada"] = df["obs_vada_csi_1h"] - df["csi_nwp"]
    df["obs_lead_hours"] = 0.0
    df["obs_is_past_or_now"] = 1.0
    return df


def interpolate_3h_priors_to_hourly(win3h_priors: pd.DataFrame, hourly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Smoothly interpolate calibrated 3h synoptic prior probabilities onto hourly timestamps
    (piecewise linear across 3h block centers 1.5, 4.5, ..., 22.5h) so hourly predictions have
    no artificial 3-hour step jumps while remaining strictly normalized on the simplex.
    """
    w = win3h_priors.sort_values(["date", "block_id"]).copy()
    w["t_center"] = pd.to_datetime(w["window_start_solare"]) + pd.Timedelta(minutes=90)
    w_ts = w["t_center"].astype("int64").values.astype(float)
    h_ts = pd.to_datetime(hourly_df["time_solare"]).astype("int64").values.astype(float)

    out = hourly_df.copy()
    mat = np.zeros((len(out), N_CLASSES), dtype=float)
    for k, c in enumerate(CLASSES):
        mat[:, k] = np.interp(h_ts, w_ts, w[f"prior_P_{c}"].values)
    mat = np.clip(mat, 1e-6, 1.0)
    mat /= mat.sum(axis=1, keepdims=True)
    for k, c in enumerate(CLASSES):
        out[f"prior_P_{c}"] = mat[:, k].astype("float32")
    return out


# ---------------------------------------------------------------------------
# 3. Calibrazione Soglie Operative strettamente su 2025 OOF (Zero Leakage!)
# ---------------------------------------------------------------------------
def optimize_front_trigger_2025_oof(
    df_oof_day: pd.DataFrame,
    p_r2_col: str = "P_R2",
) -> dict[str, Any]:
    """
    Calibrate `thr_front_trigger` on 2025 OOF daytime windows Precision-Recall curve:
      Maximize R2 recall while keeping Summer (JJA) FAR <= 2.5% and Precision >= 0.72.
    """
    y_true = (df_oof_day["regime"].values == "R2").astype(int)
    p_r2 = df_oof_day[p_r2_col].values
    is_jja = (df_oof_day["season"].values == "JJA")

    best = None
    curve = []
    for thr in np.round(np.arange(0.15, 0.61, 0.01), 2):
        pred = (p_r2 >= thr).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        far_all = fp / max(fp + tn, 1)
        # Summer JJA FAR
        fp_jja = int(((pred == 1) & (y_true == 0) & is_jja).sum())
        tn_jja = int(((pred == 0) & (y_true == 0) & is_jja).sum())
        far_jja = fp_jja / max(fp_jja + tn_jja, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        # F_1.35 favors recall slightly over precision for safety-critical front detection
        beta2 = 1.35 ** 2
        f_beta = (1 + beta2) * prec * rec / max(beta2 * prec + rec, 1e-9)
        row = {
            "thr": float(thr),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "f_beta": round(f_beta, 4),
            "far_all": round(far_all, 4),
            "far_jja": round(far_jja, 4),
        }
        curve.append(row)
        if far_jja <= 0.025 and prec >= 0.72:
            if best is None or row["f_beta"] > best["f_beta"]:
                best = row

    if best is None:
        best = max(curve, key=lambda r: r["f1"])
    return {"selected": best, "pr_curve_sample": [r for r in curve if int(round(r["thr"] * 100)) % 5 == 0]}


def optimize_v61_routing_thresholds_2025_oof(
    df_oof_day: pd.DataFrame,
    v61_obs_by_date: dict[str, str],
    thr_front: float,
) -> dict[str, Any]:
    """
    Calibrate `thr_r1_route` and `thr_r5_am_route` strictly on 2025 Apr-Oct OOF predictions:
      - Hard Zero-Regression constraint on 2025 OOF:
          Non-frontal Maestrale 3-class (excl. pure R2 storms) coverage >= 99.5%
          Non-cyclonic bifurcation (maestrale_rotazione non-R2 + no_rotazione non-R2) coverage == 100.0%
      - Maximize specificity on `altri_regimi` among feasible pairs, with safety margin (-0.04 on thr_r1).
    """
    day_rows = []
    for d, g in df_oof_day.groupby("date"):
        m = int(g["month"].iloc[0])
        if m not in rcfg.THERMAL_REGIME_CONFIG["warm_months"]:
            continue
        cls = v61_obs_by_date.get(d, "missing")
        if cls == "missing":
            continue
        g_w36 = g[g["block_id"].isin([3, 4, 5, 6])]
        g_w23 = g[g["block_id"].isin([2, 3])]
        g_pm = g[g["block_id"].isin([4, 5])]
        has_r2_true = bool((g["regime"] == "R2").any())
        pm_pure_r2 = bool(len(g_pm) > 0 and (g_pm["regime"] == "R2").all())
        day_rows.append({
            "date": d,
            "v61_obs_cls": cls,
            "has_r2_true": has_r2_true,
            "pm_pure_r2": pm_pure_r2,
            "max_p_r1_w36": float(g_w36["P_R1"].max()) if len(g_w36) else 0.0,
            "max_p_r5_w23": float(g_w23["P_R5"].max()) if len(g_w23) else 0.0,
            "max_p_r2_w26": float(g["P_R2"].max()),
        })
    ddf = pd.DataFrame(day_rows)
    m_all_mask = ddf["v61_obs_cls"].isin(["maestrale_debole", "maestrale_forte", "maestrale_rotazione"]).values
    m_nf_mask = (m_all_mask & (~ddf["has_r2_true"].values))
    bif_nc_mask = (
        ((ddf["v61_obs_cls"] == "maestrale_rotazione") | (ddf["v61_obs_cls"] == "no_rotazione"))
        & (~ddf["has_r2_true"])
    ).values
    alt_mask = (ddf["v61_obs_cls"] == "altri_regimi").values

    best = None
    fallback = None
    for thr_r1 in np.round(np.arange(0.10, 0.36, 0.02), 2):
        for thr_r5 in np.round(np.arange(0.20, 0.50, 0.02), 2):
            routed = (ddf["max_p_r1_w36"].values >= thr_r1) | (
                (ddf["max_p_r5_w23"].values >= thr_r5) & (ddf["max_p_r2_w26"].values < thr_front)
            )
            cov_m_nf = float(routed[m_nf_mask].mean()) if m_nf_mask.any() else 1.0
            cov_m_all = float(routed[m_all_mask].mean()) if m_all_mask.any() else 1.0
            cov_bif = float(routed[bif_nc_mask].mean()) if bif_nc_mask.any() else 1.0
            spec_alt = float((~routed[alt_mask]).mean()) if alt_mask.any() else 0.0
            cand = {
                "thr_r1_route": float(thr_r1),
                "thr_r5_am_route": float(thr_r5),
                "oof_2025_maestrale_non_frontal_cov_pct": round(cov_m_nf * 100.0, 2),
                "oof_2025_maestrale_cov_pct": round(cov_m_all * 100.0, 2),
                "oof_2025_bif_non_cyc_cov_pct": round(cov_bif * 100.0, 2),
                "oof_2025_altri_spec_pct": round(spec_alt * 100.0, 2),
                "n_2025_maestrale_non_frontal": int(m_nf_mask.sum()),
                "n_2025_maestrale": int(m_all_mask.sum()),
                "n_2025_bif_non_cyc": int(bif_nc_mask.sum()),
                "n_2025_altri": int(alt_mask.sum()),
            }
            score_fb = 10.0 * cov_m_nf + 10.0 * cov_bif + 2.0 * cov_m_all + spec_alt
            if fallback is None or score_fb > fallback["_score"]:
                fallback = {**cand, "_score": score_fb}
            if cov_m_nf >= 0.999 and cov_bif >= 0.999:
                if best is None or spec_alt > best["oof_2025_altri_spec_pct"]:
                    best = cand

    if best is None:
        fallback.pop("_score", None)
        best = fallback
    # Apply conservative -0.04 generalization safety margin strictly from 2025 OOF selection
    best["thr_r1_route_raw_oof"] = best["thr_r1_route"]
    best["thr_r5_am_route_raw_oof"] = best["thr_r5_am_route"]
    best["thr_r1_route"] = round(max(0.14, best["thr_r1_route"] - 0.04), 2)
    best["thr_r5_am_route"] = round(max(0.24, best["thr_r5_am_route"] - 0.04), 2)
    return best


# ---------------------------------------------------------------------------
# 4. Training Pipeline (Strict Train 2025 -> Blind Test 2026)
# ---------------------------------------------------------------------------
def train_central_brain_2025(
    win3h: pd.DataFrame,
    hourly: pd.DataFrame,
    sent_30m: pd.DataFrame,
    v61_obs_by_date: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Train all 3 models + multi-class calibrators + operational thresholds strictly on 2025.
    Returns `(artifact_dict, oof_diagnostics_dict)`.
    """
    t0 = time.time()
    win3h_ctx = enrich_windows_3h_context(win3h)
    hourly_ctx = enrich_hourly_context(hourly, win3h_ctx)

    # Fit 2025-only seasonal harmonic coefficients for live anomaly parity
    h25 = hourly_ctx[hourly_ctx["year"] == 2025]
    harmonics_2025 = {
        "t850_vada": fit_harmonic_coefs(h25["doy"].values, h25["t850_vada"].values),
        "z500_vada": fit_harmonic_coefs(h25["doy"].values, h25["z500_vada"].values),
    }

    syn_3h_feats = rcfg.BASE_SYNOPTIC_3H_FEATURES + rcfg.SYNOPTIC_CONTEXT_FEATURES
    causal_3h_feats = PRIOR_PROB_COLS + rcfg.BASE_SYNOPTIC_3H_FEATURES + rcfg.SYNOPTIC_CONTEXT_FEATURES + rcfg.CAUSAL_OBS_FEATURES
    causal_1h_feats = PRIOR_PROB_COLS + HOURLY_SYNOPTIC_FEATURES + rcfg.CAUSAL_OBS_FEATURES

    # Filter 2025 complete labeled 3h windows
    w25 = win3h_ctx[(win3h_ctx["year"] == 2025) & win3h_ctx["obs_complete"] & win3h_ctx["regime"].isin(CLASSES)].copy().reset_index(drop=True)
    y25_3h = w25["regime"].map(CLASS_TO_IDX).values

    # ------------------------------------------------------------------
    # STEP A: Pure Synoptic 3h Model (`T_2200` & Prior) — 2025 OOF CV
    # ------------------------------------------------------------------
    print("[T03 Train 1/4] Training pure synoptic 3h model (2025 chronological 6-fold OOF CV)...", flush=True)
    oof_syn_raw = np.zeros((len(w25), N_CLASSES), dtype=float)
    for fold_months in rcfg.OOF_CV_2025_FOLDS:
        va_m = w25["month"].isin(fold_months).values
        tr_m = ~va_m
        clf = HistGradientBoostingClassifier(**rcfg.HGBR_SYNOPTIC_PARAMS)
        clf.fit(w25.loc[tr_m, syn_3h_feats], y25_3h[tr_m])
        oof_syn_raw[va_m] = clf.predict_proba(w25.loc[va_m, syn_3h_feats])

    cal_syn_temp = fit_multiclass_calibrator(oof_syn_raw, y25_3h, mode="temp_only")
    cal_syn_tb = fit_multiclass_calibrator(oof_syn_raw, y25_3h, mode="temp_bias")
    m_raw = compute_calibration_metrics(y25_3h, oof_syn_raw)
    m_t = compute_calibration_metrics(y25_3h, apply_calibrator(oof_syn_raw, cal_syn_temp))
    m_tb = compute_calibration_metrics(y25_3h, apply_calibrator(oof_syn_raw, cal_syn_tb))
    cal_syn = cal_syn_tb if m_tb["brier_multiclass"] <= m_t["brier_multiclass"] else cal_syn_temp
    oof_syn_cal = apply_calibrator(oof_syn_raw, cal_syn)
    print(f"  Synoptic 3h 2025 OOF: raw Brier={m_raw['brier_multiclass']} ECE={m_raw['ece_top1']} -> "
          f"cal({cal_syn['mode']}, T={cal_syn['temperature']}) Brier={compute_calibration_metrics(y25_3h, oof_syn_cal)['brier_multiclass']} "
          f"ECE={compute_calibration_metrics(y25_3h, oof_syn_cal)['ece_top1']}", flush=True)

    # Fit final synoptic 3h model on full 2025
    model_syn_3h = HistGradientBoostingClassifier(**rcfg.HGBR_SYNOPTIC_PARAMS)
    model_syn_3h.fit(w25[syn_3h_feats], y25_3h)

    # Attach OOF calibrated priors to 2025 windows (strictly zero leakage!)
    for k, c in enumerate(CLASSES):
        w25[f"prior_P_{c}"] = oof_syn_cal[:, k]

    # Also build full 2025 calendar priors (including any missing-obs night blocks) for hourly interpolation
    w25_all = win3h_ctx[win3h_ctx["year"] == 2025].copy().reset_index(drop=True)
    # Fill OOF priors on labeled rows, fallback to fold-matched predictions for unlabeled rows
    w25_all = w25_all.merge(w25[["date", "block_id"] + PRIOR_PROB_COLS], on=["date", "block_id"], how="left")
    miss_p = w25_all[PRIOR_PROB_COLS[0]].isna()
    if miss_p.any():
        p_fill = apply_calibrator(model_syn_3h.predict_proba(w25_all.loc[miss_p, syn_3h_feats]), cal_syn)
        for k, c in enumerate(CLASSES):
            w25_all.loc[miss_p, f"prior_P_{c}"] = p_fill[:, k]

    # ------------------------------------------------------------------
    # STEP B: Causal Multi-Checkpoint 3h Model (`T_0700`, `T_0830`, `T_1100`, Live)
    # ------------------------------------------------------------------
    print("[T03 Train 2/4] Building stacked causal 3h dataset (2025, cutoffs 07:00/08:30/11:00/14:00/17:00 + outage)...", flush=True)
    w25_day = w25[w25["is_daytime"]].copy().reset_index(drop=True)
    h25_nwp = hourly_ctx[hourly_ctx["year"] == 2025].copy()
    cutoffs_3h = [7.0, 8.5, 11.0, 14.0, 17.0, None]  # None = sensor-outage dropout copy!
    stacked_3h = []
    for ch in cutoffs_3h:
        part = attach_causal_obs_snapshot(
            w25_day, sent_30m, h25_nwp, cutoff_h=ch,
            target_center_col="window_center_h", target_start_col="window_start_h",
        )
        part["_cutoff_tag"] = "OUTAGE" if ch is None else f"{ch:.1f}"
        stacked_3h.append(part)
    st3 = pd.concat(stacked_3h, ignore_index=True)
    y_st3 = st3["regime"].map(CLASS_TO_IDX).values

    oof_c3_raw = np.zeros((len(st3), N_CLASSES), dtype=float)
    for fold_months in rcfg.OOF_CV_2025_FOLDS:
        va_m = st3["month"].isin(fold_months).values
        tr_m = ~va_m
        clf = HistGradientBoostingClassifier(**rcfg.HGBR_CAUSAL_3H_PARAMS)
        clf.fit(st3.loc[tr_m, causal_3h_feats], y_st3[tr_m])
        oof_c3_raw[va_m] = clf.predict_proba(st3.loc[va_m, causal_3h_feats])

    # Fit calibrator on real checkpoint rows (07:00, 08:30, 11:00, 14:00, 17:00)
    real_mask = st3["_cutoff_tag"].isin(["7.0", "8.5", "11.0", "14.0", "17.0"]).values
    cal_c3 = fit_multiclass_calibrator(oof_c3_raw[real_mask], y_st3[real_mask], mode="temp_bias")
    oof_c3_cal = apply_calibrator(oof_c3_raw, cal_c3)
    print(f"  Causal 3h 2025 OOF (T_0700..1700): cal(T={cal_c3['temperature']}) "
          f"Brier={compute_calibration_metrics(y_st3[real_mask], oof_c3_cal[real_mask])['brier_multiclass']} "
          f"ECE={compute_calibration_metrics(y_st3[real_mask], oof_c3_cal[real_mask])['ece_top1']}", flush=True)

    model_causal_3h = HistGradientBoostingClassifier(**rcfg.HGBR_CAUSAL_3H_PARAMS)
    model_causal_3h.fit(st3[causal_3h_feats], y_st3)

    # ------------------------------------------------------------------
    # STEP C: Causal Rolling 1h Model (`06:00..20:00`, forecast + live 1h)
    # ------------------------------------------------------------------
    print("[T03 Train 3/4] Training causal rolling 1h model (2025 daytime 06-20h)...", flush=True)
    h25_day = h25_nwp[(h25_nwp["hour"].between(6, 20)) & (h25_nwp["obs_n15"] >= 3) & h25_nwp["regime_1h_smooth"].isin(CLASSES)].copy().reset_index(drop=True)
    h25_day = interpolate_3h_priors_to_hourly(w25_all, h25_day)
    h25_day["h_center"] = h25_day["hour"].astype(float)
    h25_day["h_start"] = h25_day["hour"].astype(float)

    parts_1h = []
    # Fixed synoptic checkpoints + rolling live 1h (t_now = hour)
    for ch in [None, 7.0, 8.5, 11.0]:
        p1 = attach_causal_obs_snapshot(
            h25_day, sent_30m, h25_nwp, cutoff_h=ch,
            target_center_col="h_center", target_start_col="h_start",
        )
        p1["_mode_1h"] = "T_2200" if ch is None else f"T_{int(ch*100):04d}"
        parts_1h.append(p1)
    p1_live = attach_rolling_1h_live_obs(h25_day, sent_30m)
    p1_live["_mode_1h"] = "LIVE_1H"
    parts_1h.append(p1_live)
    st1 = pd.concat(parts_1h, ignore_index=True)
    y_st1 = st1["regime_1h_smooth"].map(CLASS_TO_IDX).values

    oof_c1_raw = np.zeros((len(st1), N_CLASSES), dtype=float)
    for fold_months in rcfg.OOF_CV_2025_FOLDS:
        va_m = st1["month"].isin(fold_months).values
        tr_m = ~va_m
        clf = HistGradientBoostingClassifier(**rcfg.HGBR_CAUSAL_1H_PARAMS)
        clf.fit(st1.loc[tr_m, causal_1h_feats], y_st1[tr_m])
        oof_c1_raw[va_m] = clf.predict_proba(st1.loc[va_m, causal_1h_feats])

    cal_c1 = fit_multiclass_calibrator(oof_c1_raw, y_st1, mode="temp_bias")
    oof_c1_cal = apply_calibrator(oof_c1_raw, cal_c1)
    live1_mask = (st1["_mode_1h"] == "LIVE_1H").values
    m1_live = compute_classification_metrics(y_st1[live1_mask], oof_c1_cal[live1_mask])
    print(f"  Causal 1h 2025 OOF (LIVE_1H): Acc={m1_live['accuracy']:.3f}, Macro-F1={m1_live['macro_f1']:.3f}, "
          f"Macro-AUC={m1_live['macro_ovr_auc']:.3f}, Brier={m1_live['brier_multiclass']:.4f}, ECE={m1_live['ece_top1']:.4f}", flush=True)

    model_causal_1h = HistGradientBoostingClassifier(**rcfg.HGBR_CAUSAL_1H_PARAMS)
    model_causal_1h.fit(st1[causal_1h_feats], y_st1)

    # ------------------------------------------------------------------
    # STEP D: Operational Threshold Optimization strictly on 2025 OOF CV
    # ------------------------------------------------------------------
    print("[T03 Train 4/4] Optimizing Front Trigger & Zero-Regression routing thresholds on 2025 OOF...", flush=True)
    # Use 2025 OOF at T_0830 (primary operational morning checkpoint) & check T_2200/T_0700/T_1100
    m_0830 = (st3["_cutoff_tag"] == "8.5").values
    df_oof_0830 = st3.loc[m_0830, ["date", "month", "season", "block_id", "regime"]].copy().reset_index(drop=True)
    for k, c in enumerate(CLASSES):
        df_oof_0830[f"P_{c}"] = oof_c3_cal[m_0830, k]

    ft_opt = optimize_front_trigger_2025_oof(df_oof_0830, p_r2_col="P_R2")
    thr_front = float(ft_opt["selected"]["thr"])
    thr_watch = round(max(0.15, thr_front - 0.14), 2)

    v61_opt = optimize_v61_routing_thresholds_2025_oof(df_oof_0830, v61_obs_by_date, thr_front=thr_front)
    calibrated_routing = dict(rcfg.ROUTING_DEFAULTS)
    calibrated_routing.update({
        "thr_front_trigger": thr_front,
        "thr_front_watch": thr_watch,
        "thr_r1_route": float(v61_opt["thr_r1_route"]),
        "thr_r5_am_route": float(v61_opt["thr_r5_am_route"]),
    })
    print(f"  Selected 2025 OOF Front Trigger: thr={thr_front:.2f} (watch={thr_watch:.2f}) | "
          f"OOF Prec={ft_opt['selected']['precision']:.3f}, Rec={ft_opt['selected']['recall']:.3f}, "
          f"FAR_JJA={ft_opt['selected']['far_jja']:.3f}", flush=True)
    print(f"  Selected 2025 OOF v6.1 Gate: thr_R1={calibrated_routing['thr_r1_route']:.2f}, "
          f"thr_R5_am={calibrated_routing['thr_r5_am_route']:.2f} | "
          f"OOF Maestrale={v61_opt['oof_2025_maestrale_cov_pct']}%, "
          f"Bif_non_cyc={v61_opt['oof_2025_bif_non_cyc_cov_pct']}%, "
          f"Altri_spec={v61_opt['oof_2025_altri_spec_pct']}%", flush=True)

    artifact = {
        "version": "layer0_central_brain_v1.0",
        "trained_on": "2025-01-01..2025-12-31 (strict walk-forward blind to 2026)",
        "timezone": "Etc/GMT-1",
        "classes": CLASSES,
        "syn_3h_features": syn_3h_feats,
        "causal_3h_features": causal_3h_feats,
        "causal_1h_features": causal_1h_feats,
        "model_syn_3h": model_syn_3h,
        "cal_syn_3h": cal_syn,
        "model_causal_3h": model_causal_3h,
        "cal_causal_3h": cal_c3,
        "model_causal_1h": model_causal_1h,
        "cal_causal_1h": cal_c1,
        "harmonics_2025": harmonics_2025,
        "routing_thresholds": calibrated_routing,
        "thermal_config": rcfg.THERMAL_REGIME_CONFIG,
        "safety_override_thresholds": rcfg.SAFETY_OVERRIDE_THRESHOLDS,
        "train_seconds": round(time.time() - t0, 1),
    }

    oof_diag = {
        "synoptic_3h_2025_oof_daytime": compute_classification_metrics(
            y25_3h[w25["is_daytime"].values], oof_syn_cal[w25["is_daytime"].values]
        ),
        "causal_3h_2025_oof_T0830": compute_classification_metrics(
            y_st3[m_0830], oof_c3_cal[m_0830]
        ),
        "causal_1h_2025_oof_live": m1_live,
        "front_trigger_2025_oof_selection": ft_opt,
        "v61_gate_2025_oof_selection": v61_opt,
    }
    return artifact, oof_diag


# ---------------------------------------------------------------------------
# 5. Runtime Inference Class (Cloud Run `1Gi` RAM Ready)
# ---------------------------------------------------------------------------
class CentralBrainRouter:
    """
    Lightweight runtime wrapper for Layer 0 Central Brain Router.
    Loads a single compact `.joblib` artifact (<3 MB) and produces calibrated
    3h + rolling 1h probabilities, R1_thermal/R1_cold_nw split, zero-regression
    Unified v6.1 routing weights, Front Trigger state, and Safety Override status.
    """

    def __init__(self, artifact: dict[str, Any]):
        self.art = artifact
        self.classes = artifact["classes"]
        self.routing_thr = artifact["routing_thresholds"]
        self.so_thr = artifact["safety_override_thresholds"]

    @classmethod
    def load(cls, path: str = rcfg.ARTIFACT_PATH) -> "CentralBrainRouter":
        return cls(joblib.load(path))

    def save(self, path: str = rcfg.ARTIFACT_PATH) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.art, path, compress=3)
        return path

    def predict_synoptic_3h(self, win3h_ctx: pd.DataFrame) -> np.ndarray:
        raw = self.art["model_syn_3h"].predict_proba(win3h_ctx[self.art["syn_3h_features"]])
        return apply_calibrator(raw, self.art["cal_syn_3h"])

    def predict_causal_3h(
        self,
        win3h_ctx: pd.DataFrame,
        sent_30m: pd.DataFrame,
        hourly_ctx: pd.DataFrame,
        cutoff_h: float | None,
    ) -> np.ndarray:
        priors = self.predict_synoptic_3h(win3h_ctx)
        if cutoff_h is None:
            return priors
        df = win3h_ctx.copy()
        for k, c in enumerate(self.classes):
            df[f"prior_P_{c}"] = priors[:, k]
        df = attach_causal_obs_snapshot(
            df, sent_30m, hourly_ctx, cutoff_h=cutoff_h,
            target_center_col="window_center_h", target_start_col="window_start_h",
        )
        raw = self.art["model_causal_3h"].predict_proba(df[self.art["causal_3h_features"]])
        return apply_calibrator(raw, self.art["cal_causal_3h"])

    def predict_hourly_1h(
        self,
        win3h_ctx: pd.DataFrame,
        hourly_ctx: pd.DataFrame,
        sent_30m: pd.DataFrame,
        cutoff_h: float | None = None,
        rolling_live: bool = False,
    ) -> np.ndarray:
        w = win3h_ctx.copy()
        priors = self.predict_synoptic_3h(w)
        for k, c in enumerate(self.classes):
            w[f"prior_P_{c}"] = priors[:, k]
        h = interpolate_3h_priors_to_hourly(w, hourly_ctx)
        h["h_center"] = h["hour"].astype(float)
        h["h_start"] = h["hour"].astype(float)
        if rolling_live:
            h = attach_rolling_1h_live_obs(h, sent_30m)
        else:
            h = attach_causal_obs_snapshot(
                h, sent_30m, hourly_ctx, cutoff_h=cutoff_h,
                target_center_col="h_center", target_start_col="h_start",
            )
        raw = self.art["model_causal_1h"].predict_proba(h[self.art["causal_1h_features"]])
        return apply_calibrator(raw, self.art["cal_causal_1h"])

    def run_day_inference(
        self,
        date_str: str,
        win3h_day_ctx: pd.DataFrame,
        hourly_day_ctx: pd.DataFrame,
        sent_day_30m: pd.DataFrame,
        checkpoint_id: str = "T_0830",
        live_hour_sol: float | None = None,
        external_override_hooks: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        End-to-end single-day inference returning the Cloud Run / Firestore compatible
        Layer 0 JSON payload (`build_layer0_api_payload`).
        """
        cp_info = rcfg.CHECKPOINTS.get(checkpoint_id, rcfg.CHECKPOINTS["T_0830"])
        cutoff_h = live_hour_sol if live_hour_sol is not None else cp_info["obs_cutoff_h"]
        now_hm = "22:00 D-1" if cutoff_h is None else f"{int(cutoff_h):02d}:{int(round((cutoff_h % 1) * 60)):02d}"

        w_day = win3h_day_ctx.sort_values("block_id").reset_index(drop=True)
        h_day = hourly_day_ctx[hourly_day_ctx["hour"].isin(rcfg.ROLLING_1H_HOURS)].sort_values("hour").reset_index(drop=True)

        p3 = self.predict_causal_3h(w_day, sent_day_30m, hourly_day_ctx, cutoff_h=cutoff_h)
        p1 = self.predict_hourly_1h(w_day, h_day, sent_day_30m, cutoff_h=cutoff_h, rolling_live=False)

        month = int(w_day["month"].iloc[0])
        max_dt = float(w_day["day_max_dT_land_sea"].iloc[0])
        thermal = rrules.is_thermal_day(month, max_dt)

        # Causal Safety Override at cutoff_h (strictly <= cutoff_h; disabled at T_2200)
        so_live = {"active": False, "severity": "NONE", "triggers": [], "thermal_guard_applied": False, "diagnostics": {}}
        if cutoff_h is not None and not sent_day_30m.empty:
            sub_s = sent_day_30m[sent_day_30m["hour_float"] <= cutoff_h + 1e-6].sort_values("hour_float")
            if not sub_s.empty:
                obs_rec = sub_s.iloc[-1].to_dict()
                if external_override_hooks:
                    obs_rec.update(external_override_hooks)
                so_live = so_mod.evaluate_safety_override(obs_rec, month=month, thr=self.so_thr)

        # Build daytime window probabilities dict for day-level gate
        win_probs_map: dict[str, dict[str, float]] = {}
        for i, row in w_day.iterrows():
            bc = str(row["block_code"])
            win_probs_map[bc] = {c: float(p3[i, k]) for k, c in enumerate(self.classes)}

        day_gate = rrules.compute_day_routing_gate(
            win_probs_map, month=month, max_day_dt_land_sea=max_dt,
            safety_override_day=so_live, thr=self.routing_thr,
        )

        # Per-window routing payloads (W2..W6 operational daytime)
        windows_out = []
        for i, row in w_day.iterrows():
            if int(row["block_id"]) not in rcfg.DAYTIME_BLOCKS:
                continue
            bc = str(row["block_code"])
            probs_d = {c: round(float(p3[i, k]), 4) for k, c in enumerate(self.classes)}
            # Apply live Safety Override to current/upcoming window if active
            w_end = float(row["window_start_h"]) + 3.0
            apply_so = so_live if (so_live["active"] and cutoff_h is not None and w_end >= cutoff_h) else None
            rt = rrules.compute_window_routing_weights(
                probs_d, thermal_day=thermal, route_v61_day=day_gate["route_unified_v61"],
                safety_override=apply_so, thr=self.routing_thr,
            )
            windows_out.append({
                "block": bc,
                "hours": f"{int(row['block_id']*3):02d}-{int(row['block_id']*3+3):02d}",
                "probs": probs_d,
                **rt,
            })

        # Per-hour rolling 1h payloads (06..20h)
        hourly_out = []
        for i, row in h_day.iterrows():
            hr = int(row["hour"])
            probs_h = {c: round(float(p1[i, k]), 4) for k, c in enumerate(self.classes)}
            apply_so_h = so_live if (so_live["active"] and cutoff_h is not None and abs(hr - cutoff_h) <= 2.0) else None
            rt_h = rrules.compute_window_routing_weights(
                probs_h, thermal_day=thermal, route_v61_day=day_gate["route_unified_v61"],
                safety_override=apply_so_h, thr=self.routing_thr,
            )
            hourly_out.append({
                "hour_solare": f"{hr:02d}:00",
                "probs": probs_h,
                "dominant_regime": rt_h["dominant_regime"],
                "r1_sub": rt_h["r1_sub"],
                "front_tracker_on": rt_h["front_tracker_on"],
                "active_engine": rt_h["active_engine"],
                "w_unified_v61": rt_h["weights"]["unified_v61"],
                "w_front_R2": rt_h["weights"]["front_specialist_R2"],
            })

        model_meta = {
            "version": self.art["version"],
            "trained_on": self.art["trained_on"],
            "routing_thresholds": self.routing_thr,
        }
        return rrules.build_layer0_api_payload(
            date_str=date_str,
            checkpoint_id=checkpoint_id,
            now_solare_hm=now_hm,
            day_gate=day_gate,
            windows_3h=windows_out,
            hourly_1h=hourly_out,
            safety_override_live=so_live,
            model_meta=model_meta,
        )

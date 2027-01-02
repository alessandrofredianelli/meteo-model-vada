"""
Specialista R4 (Scirocco / Ostro, SE-S) — Training 2025, Calibrazione OOF & Runtime (T06)
=========================================================================================
Architettura causale a 2 stadi + Split-Conformal heteroscedastico, compatibile con
`cloud_run_v61` (`1Gi` RAM, zero dipendenze extra, artefatto `< 3 MB`) e agganciabile
al Router Layer 0 (`research/synoptic_brain/routing_rules.py`, peso `specialist_R4`):

  - Stage A (`synoptic_r4`): attivo a `T_2200` D-1 e come fallback outage sensori.
    Usa solo feature sinottiche 12pt NW-Med (`ELBA_S`, `ROMA_TIR`, `SARDEGNA_N`,
    `CORSICA_N`, `GORGONA`, `VADA`) + fusione multi-NWP (`AR25`, `ICON-2I`, `ICON-EU`).
  - Stage B (`causal_r4`): attivo a `T_0700`, `T_0830`, `T_1100` e rolling live `+1h..+3h`.
    Fonde i prior OOF di Stage A con osservazioni strettamente causali Vada 3950,
    CFR Cecina (sopravvento SSE), CFR Gorgona (offshore) + innovazioni `Obs - NWP`
    + `obs_lead_hours` (addestrato con dropout outage per degradazione morbida).
  - Teste multi-target:
      1. Vento medio `ws_kn` (residuo su ancora fisica multi-NWP, blend L1+L2 su 2025 OOF)
      2. Direzione continua `wd_deg` via residui vettoriali `(u, v)` (zero discontinuita 0/360)
      3. Raffica `wg_kn` via gust-spread non negativo (`wg >= ws + 0.5 kn` garantito)
      4. Sotto-regime `R4_prefrontal` (`R4 -> R2` entro +6h) vs `R4_dry_steady` calibrato
      5. Bande Split-Conformal 50% / 80% heteroscedastiche calibrate su 2025 OOF.

Addestramento e calibrazione: strettamente sul `2025` (CV cronologica bimestrale OOF).
Validazione: 100% blind sul `2026`.
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

import r4_config as cfg
import r4_features as r4f


# ---------------------------------------------------------------------------
# 1. Calibrazione Binaria (Temperature + Bias) & Split-Conformal Heteroscedastico
# ---------------------------------------------------------------------------
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def fit_binary_calibrator(oof_probs: np.ndarray, y_bin: np.ndarray) -> dict[str, float]:
    """Fit Platt-like temperature + bias calibration in logit space on 2025 OOF."""
    p = np.clip(np.asarray(oof_probs, dtype=float), 1e-5, 1.0 - 1e-5)
    y = np.asarray(y_bin, dtype=float)
    logit = np.log(p / (1.0 - p))

    def obj(x):
        a = float(np.exp(np.clip(x[0], -2.0, 2.0)))
        b = float(x[1])
        q = np.clip(_sigmoid(a * logit + b), 1e-7, 1.0 - 1e-7)
        ll = -np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q))
        reg = 0.005 * (x[0] ** 2 + b ** 2)
        return ll + reg

    res = minimize(obj, x0=np.array([0.0, 0.0]), method="BFGS")
    return {
        "scale": round(float(np.exp(np.clip(res.x[0], -2.0, 2.0))), 4),
        "bias": round(float(res.x[1]), 4),
    }


def apply_binary_calibrator(probs: np.ndarray, cal: dict[str, float]) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-5, 1.0 - 1e-5)
    logit = np.log(p / (1.0 - p))
    return _sigmoid(float(cal["scale"]) * logit + float(cal["bias"]))


def _conformal_scale_design(
    ws_pred: np.ndarray,
    nwp_spread: np.ndarray,
    p_prefrontal: np.ndarray,
    lead_h: np.ndarray,
) -> np.ndarray:
    ws_s = np.clip(np.asarray(ws_pred, dtype=float), 0.0, 45.0) / 10.0
    sp_s = np.clip(np.asarray(nwp_spread, dtype=float), 0.0, 15.0) / 3.0
    pf_s = np.clip(np.asarray(p_prefrontal, dtype=float), 0.0, 1.0)
    ld_s = np.clip(np.asarray(lead_h, dtype=float), 0.0, 12.0) / 6.0
    return np.column_stack([np.ones(len(ws_s)), ws_s, sp_s, pf_s, ld_s])


def fit_heteroscedastic_conformal(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ws_pred: np.ndarray,
    nwp_spread: np.ndarray,
    p_prefrontal: np.ndarray,
    lead_h: np.ndarray,
    levels: tuple[float, float] = cfg.CONFORMAL_LEVELS,
) -> dict[str, Any]:
    """
    Fit non-negative heteroscedastic local scale `sigma_hat(x)` + finite-sample
    Split-Conformal quantiles strictly on 2025 OOF R4 residuals.
    """
    abs_err = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    X = _conformal_scale_design(ws_pred, nwp_spread, p_prefrontal, lead_h)
    valid = np.isfinite(abs_err) & np.all(np.isfinite(X), axis=1)
    abs_err = abs_err[valid]
    X = X[valid]

    # Fit smooth non-negative linear scale via bounded least-squares (avoids extreme weights)
    def loss_fn(c):
        sig = np.maximum(cfg.CONFORMAL_MIN_SIGMA_KN, X @ c)
        return float(np.mean((abs_err - sig) ** 2)) + 0.05 * float(np.sum(c[1:] ** 2))

    init = np.array([max(1.0, float(np.median(abs_err))), 0.25, 0.20, 0.25, 0.15])
    bounds = [(0.5, 6.0), (0.0, 2.5), (0.0, 2.5), (0.0, 2.5), (0.0, 2.5)]
    res = minimize(loss_fn, x0=init, method="L-BFGS-B", bounds=bounds)
    coefs = [round(float(v), 5) for v in res.x]

    sigma_hat = np.maximum(cfg.CONFORMAL_MIN_SIGMA_KN, X @ np.asarray(coefs, dtype=float))
    scores = abs_err / sigma_hat
    n = len(scores)
    q_map = {}
    for alpha in levels:
        # Finite-sample conformal quantile: ceil((n + 1) * alpha) / n
        k_level = min(1.0, float(np.ceil((n + 1) * alpha) / max(n, 1)))
        q_map[f"q{int(round(alpha * 100))}"] = round(float(np.quantile(scores, k_level)), 4)

    return {
        "coefs": coefs,
        "min_sigma_kn": cfg.CONFORMAL_MIN_SIGMA_KN,
        "n_cal": int(n),
        **q_map,
    }


def apply_heteroscedastic_conformal(
    ws_pred: np.ndarray,
    nwp_spread: np.ndarray,
    p_prefrontal: np.ndarray,
    lead_h: np.ndarray,
    conf_art: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(hw50_kn, hw80_kn)` half-widths for each sample."""
    X = _conformal_scale_design(ws_pred, nwp_spread, p_prefrontal, lead_h)
    coefs = np.asarray(conf_art["coefs"], dtype=float)
    sigma = np.maximum(float(conf_art["min_sigma_kn"]), X @ coefs)
    hw50 = sigma * float(conf_art["q50"])
    hw80 = np.maximum(hw50, sigma * float(conf_art["q80"]))
    return hw50, hw80


# ---------------------------------------------------------------------------
# 2. Training Pipeline Strettamente su 2025 (CV Cronologica Bimestrale OOF)
# ---------------------------------------------------------------------------
def _fit_kalman_decay_1d(
    y_true: np.ndarray,
    prior: np.ndarray,
    innov: np.ndarray,
    lead_h: np.ndarray,
    sw: np.ndarray,
    metric: str = "mae",
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> dict[str, float]:
    """
    Fit 2-parameter Ornstein-Uhlenbeck / Kalman exponential innovation decay
      `y_hat = prior + g0 * exp(-abs(lead_h) / tau) * innov`
    strictly on 2025 OOF residuals (`g0 in [0, 0.95]`, `tau in [0.4, 12.0] h`).
    Zero overfitting, exact monotone lead decay, exact fallback to Stage A when `innov` is NaN!
    """
    ok = np.isfinite(y_true) & np.isfinite(prior) & np.isfinite(innov) & np.isfinite(lead_h) & (sw > 0)
    yt = y_true[ok]
    pr = prior[ok]
    inn = innov[ok]
    dt = np.abs(lead_h[ok])
    w = sw[ok] / np.mean(sw[ok])

    def obj(x):
        g0 = float(x[0])
        tau = float(x[1])
        pred = pr + g0 * np.exp(-dt / tau) * inn
        if clip_min is not None or clip_max is not None:
            pred = np.clip(pred, clip_min if clip_min is not None else -1e9, clip_max if clip_max is not None else 1e9)
        if metric == "rmse":
            return float(np.mean(w * ((yt - pred) ** 2)))
        return float(np.mean(w * np.abs(yt - pred))) + 0.05 * float(np.sqrt(np.mean(w * ((yt - pred) ** 2))))

    res = minimize(obj, x0=np.array([0.55, 2.5]), method="L-BFGS-B", bounds=[(0.0, 0.95), (0.4, 12.0)])
    return {"g0": round(float(res.x[0]), 4), "tau_h": round(float(res.x[1]), 3)}


def _fit_kalman_decay_uv(
    u_true: np.ndarray,
    v_true: np.ndarray,
    u_prior: np.ndarray,
    v_prior: np.ndarray,
    inn_u: np.ndarray,
    inn_v: np.ndarray,
    lead_h: np.ndarray,
    sw: np.ndarray,
) -> dict[str, float]:
    """Fit shared isotropic 2-parameter Kalman decay for vector wind `(u, v)` on 2025 OOF."""
    ok = (
        np.isfinite(u_true) & np.isfinite(v_true)
        & np.isfinite(u_prior) & np.isfinite(v_prior)
        & np.isfinite(inn_u) & np.isfinite(inn_v)
        & np.isfinite(lead_h) & (sw > 0)
    )
    ut, vt = u_true[ok], v_true[ok]
    up, vp = u_prior[ok], v_prior[ok]
    iu, iv = inn_u[ok], inn_v[ok]
    wd_t = r4f.uv_to_wd_deg(ut, vt)
    dt = np.abs(lead_h[ok])
    w = sw[ok] / np.mean(sw[ok])

    def obj(x):
        g = float(x[0]) * np.exp(-dt / float(x[1]))
        uk = up + g * iu
        vk = vp + g * iv
        wd_k = r4f.uv_to_wd_deg(uk, vk)
        ang_loss = float(np.mean(w * r4f.angular_diff_deg(wd_k, wd_t)))
        vec_loss = float(np.mean(w * np.hypot(uk - ut, vk - vt)))
        return ang_loss + 2.0 * vec_loss

    res = minimize(obj, x0=np.array([0.55, 2.5]), method="L-BFGS-B", bounds=[(0.0, 0.95), (0.4, 12.0)])
    return {"g0": round(float(res.x[0]), 4), "tau_h": round(float(res.x[1]), 3)}


def _apply_kalman_1d(
    prior: np.ndarray,
    innov: np.ndarray,
    lead_h: np.ndarray,
    k_params: dict[str, float],
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
    pr = np.asarray(prior, dtype=float)
    inn = np.asarray(innov, dtype=float)
    dt = np.abs(np.asarray(lead_h, dtype=float))
    gain = float(k_params["g0"]) * np.exp(-dt / max(float(k_params["tau_h"]), 0.1))
    delta = np.where(np.isfinite(inn) & np.isfinite(dt), gain * inn, 0.0)
    out = pr + delta
    if clip_min is not None or clip_max is not None:
        out = np.clip(out, clip_min if clip_min is not None else -1e9, clip_max if clip_max is not None else 1e9)
    return out


def _fit_ws_pair(X: pd.DataFrame, y_res: np.ndarray, sw: np.ndarray, causal: bool = False):
    p_l1 = cfg.HGBR_CAUSAL_WS_L1_PARAMS if causal else cfg.HGBR_WS_L1_PARAMS
    p_l2 = cfg.HGBR_CAUSAL_WS_L2_PARAMS if causal else cfg.HGBR_WS_L2_PARAMS
    m_l1 = HistGradientBoostingRegressor(**p_l1)
    m_l2 = HistGradientBoostingRegressor(**p_l2)
    m_l1.fit(X, y_res, sample_weight=sw)
    m_l2.fit(X, y_res, sample_weight=sw)
    return m_l1, m_l2


def _tune_l1_weight_oof(y_true: np.ndarray, p_l1: np.ndarray, p_l2: np.ndarray, mask: np.ndarray) -> float:
    """Choose L1/L2 blend weight strictly on 2025 OOF R4 MAE + gentle RMSE balance."""
    best_w, best_score = 0.5, 1e9
    yt = y_true[mask]
    a1, a2 = p_l1[mask], p_l2[mask]
    for w in np.round(np.arange(0.0, 1.01, 0.05), 2):
        pred = np.clip(w * a1 + (1.0 - w) * a2, 0.0, cfg.R4_PHYSICS["max_ws_kn"])
        mae = float(np.mean(np.abs(yt - pred)))
        rmse = float(np.sqrt(np.mean((yt - pred) ** 2)))
        score = mae + 0.15 * rmse
        if score < best_score:
            best_score = score
            best_w = float(w)
    return best_w


def _build_stage_b_training_frame(
    df25_pool: pd.DataFrame,
    h25_full_with_oof_priors: pd.DataFrame,
    sent25: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build strictly causal multi-lead Stage B training frame on 2025:
      - Morning operational checkpoints: T_0700 (7.0), T_0830 (8.5), T_1100 (11.0)
      - Rolling short-range nowcast leads: +1h, +2h, +3h
      - Outage dropout copy (all obs = NaN, weight * 0.45) for blackout resilience!
    `h25_full_with_oof_priors` holds Stage A OOF priors for ALL 2025 hours so causal
    innovations `obs(t_cut) - prior(t_cut)` are populated even across R5->R4 transitions.
    """
    frames = []

    day_pool = df25_pool[df25_pool["hour"].isin(cfg.DAYTIME_HOURS)].copy()
    for cid, ch, w_mult in [("T_0700", 7.0, 0.70), ("T_0830", 8.5, 0.90), ("T_1100", 11.0, 0.70)]:
        f = r4f.attach_causal_obs_r4_checkpoint(day_pool, sent25, h25_full_with_oof_priors, cutoff_h=ch)
        f["_train_w"] = f["_base_w"] * w_mult
        f["_bucket"] = "checkpoint"
        f["_tag"] = cid
        frames.append(f)

    for lead_h, w_mult in [(1, 1.00), (2, 0.95), (3, 0.90)]:
        f = r4f.attach_causal_obs_r4_rolling_lead(day_pool, sent25, h25_full_with_oof_priors, lead_h=lead_h)
        f["_train_w"] = f["_base_w"] * w_mult
        f["_bucket"] = "nowcast"
        f["_tag"] = f"NOW_{lead_h}H"
        frames.append(f)

    f_out = r4f.attach_causal_obs_r4_checkpoint(day_pool, sent25, h25_full_with_oof_priors, cutoff_h=None)
    f_out["_train_w"] = f_out["_base_w"] * 0.45
    f_out["_bucket"] = "outage"
    f_out["_tag"] = "OUTAGE"
    frames.append(f_out)

    return pd.concat(frames, ignore_index=True)


def train_r4_specialist_2025(
    hourly_r4: pd.DataFrame,
    sent_r4_30m: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Train & calibrate the complete T06 R4 Scirocco/Ostro Specialist STRICTLY on 2025.
    All hyperparameters, L1/L2 blend weights, Kalman exponential innovation gains,
    prefrontal probability calibration, and Split-Conformal quantiles come strictly
    from 2025 6-fold bimestrial chronological CV. Zero rows from 2026 are ever read here!
    """
    t0 = time.time()
    h25 = hourly_r4[hourly_r4["year"] == 2025].copy().reset_index(drop=True)
    sent25 = sent_r4_30m[sent_r4_30m["dt"].dt.year == 2025].copy().reset_index(drop=True)

    base_w = r4f.compute_r4_train_weights(h25)
    h25["_base_w"] = base_w
    pool_idx = np.where(base_w > 0.0)[0]
    pool = h25.iloc[pool_idx].copy().reset_index(drop=True)

    syn_feats = list(cfg.SYNOPTIC_R4_FEATURES)
    causal_feats = list(cfg.STAGE_A_PRIOR_COLS) + list(cfg.STAGE_B_CONTEXT_FEATURES) + list(cfg.CAUSAL_OBS_R4_FEATURES)

    print(
        f"[T06 Train 1/4] 2025 R4 weighted training pool: {len(pool):,} hours "
        f"(pure R4={int(pool['is_r4_hour'].sum())}, R4_day={int((pool['is_r4_hour'] & pool['hour'].isin(cfg.DAYTIME_HOURS)).sum())}, "
        f"R4->R2={int(pool['is_r4_prefrontal'].sum())}) | StageA={len(syn_feats)} feats, StageB=Kalman+CausalPref({len(causal_feats)})",
        flush=True,
    )

    y_ws = pool["ws_obs_mean"].values.astype(float)
    y_ws_res = y_ws - pool["ws_anchor"].values.astype(float)
    y_u = pool["u_obs"].values.astype(float)
    y_v = pool["v_obs"].values.astype(float)
    y_u_res = y_u - pool["u_anchor"].values.astype(float)
    y_v_res = y_v - pool["v_anchor"].values.astype(float)
    y_gsp = pool["gspread_obs"].values.astype(float)
    y_gsp_res = y_gsp - pool["gspread_anchor"].values.astype(float)
    y_pref = pool["y_r2_next_6h"].values.astype(int)
    sw_pool = pool["_base_w"].values.astype(float)
    months = pool["month"].values
    months_h25 = h25["month"].values

    # ------------------------------------------------------------------
    # STEP A: Stage A (`synoptic_r4`, 0 obs) — 6-fold 2025 OOF CV
    # ------------------------------------------------------------------
    print("[T06 Train 2/4] Running 6-fold chronological 2025 OOF CV for Stage A (synoptic_r4)...", flush=True)
    n_all = len(h25)
    oof_all_ws_l1 = np.zeros(n_all)
    oof_all_ws_l2 = np.zeros(n_all)
    oof_all_u = np.zeros(n_all)
    oof_all_v = np.zeros(n_all)
    oof_all_gsp = np.zeros(n_all)
    oof_all_pref_raw = np.zeros(n_all)

    m_pref_pool = (pool["is_r4_hour"] | pool["is_r4_window_hour"] | pool["is_near_r4"] | (pool["_base_w"] >= 1.5)).values

    for m1, m2 in cfg.OOF_CV_2025_FOLDS:
        val_p = np.isin(months, [m1, m2])
        tr_p = ~val_p
        val_all = np.isin(months_h25, [m1, m2])

        X_tr = pool.loc[tr_p, syn_feats]
        X_va_all = h25.loc[val_all, syn_feats]
        sw_tr = sw_pool[tr_p]

        ml1, ml2 = _fit_ws_pair(X_tr, y_ws_res[tr_p], sw_tr, causal=False)
        ws_anc_va = h25.loc[val_all, "ws_anchor"].values
        oof_all_ws_l1[val_all] = np.clip(ws_anc_va + ml1.predict(X_va_all), 0.0, cfg.R4_PHYSICS["max_ws_kn"])
        oof_all_ws_l2[val_all] = np.clip(ws_anc_va + ml2.predict(X_va_all), 0.0, cfg.R4_PHYSICS["max_ws_kn"])

        mu = HistGradientBoostingRegressor(**cfg.HGBR_UV_PARAMS).fit(X_tr, y_u_res[tr_p], sample_weight=sw_tr)
        mv = HistGradientBoostingRegressor(**cfg.HGBR_UV_PARAMS).fit(X_tr, y_v_res[tr_p], sample_weight=sw_tr)
        oof_all_u[val_all] = h25.loc[val_all, "u_anchor"].values + mu.predict(X_va_all)
        oof_all_v[val_all] = h25.loc[val_all, "v_anchor"].values + mv.predict(X_va_all)

        mg_ok = tr_p & np.isfinite(y_gsp_res)
        mg = HistGradientBoostingRegressor(**cfg.HGBR_GUST_PARAMS).fit(
            pool.loc[mg_ok, syn_feats], y_gsp_res[mg_ok], sample_weight=sw_pool[mg_ok]
        )
        oof_all_gsp[val_all] = np.maximum(
            cfg.R4_PHYSICS["min_gust_spread_kn"],
            h25.loc[val_all, "gspread_anchor"].values + mg.predict(X_va_all),
        )

        mp_tr = tr_p & m_pref_pool
        clf_p = HistGradientBoostingClassifier(**cfg.HGBR_PREFRONTAL_PARAMS).fit(
            pool.loc[mp_tr, syn_feats], y_pref[mp_tr], sample_weight=sw_pool[mp_tr]
        )
        oof_all_pref_raw[val_all] = clf_p.predict_proba(X_va_all)[:, 1]

    oof_ws_l1 = oof_all_ws_l1[pool_idx]
    oof_ws_l2 = oof_all_ws_l2[pool_idx]
    oof_u = oof_all_u[pool_idx]
    oof_v = oof_all_v[pool_idx]
    oof_gsp = oof_all_gsp[pool_idx]
    oof_pref_raw = oof_all_pref_raw[pool_idx]

    r4_day_mask = (pool["is_r4_hour"] & pool["hour"].isin(cfg.DAYTIME_HOURS)).values
    alpha_l1_syn = _tune_l1_weight_oof(y_ws, oof_ws_l1, oof_ws_l2, r4_day_mask)
    oof_all_ws_syn = np.clip(alpha_l1_syn * oof_all_ws_l1 + (1.0 - alpha_l1_syn) * oof_all_ws_l2, 0.0, cfg.R4_PHYSICS["max_ws_kn"])
    oof_ws_syn = oof_all_ws_syn[pool_idx]

    cal_pref_syn = fit_binary_calibrator(oof_pref_raw[m_pref_pool], y_pref[m_pref_pool])
    oof_all_pref_syn = apply_binary_calibrator(oof_all_pref_raw, cal_pref_syn)
    oof_pref_syn = oof_all_pref_syn[pool_idx]

    conf_syn = fit_heteroscedastic_conformal(
        y_true=y_ws[r4_day_mask],
        y_pred=oof_ws_syn[r4_day_mask],
        ws_pred=oof_ws_syn[r4_day_mask],
        nwp_spread=pool.loc[r4_day_mask, "nwp_ws_spread"].values,
        p_prefrontal=oof_pref_syn[r4_day_mask],
        lead_h=np.full(int(r4_day_mask.sum()), 12.0),
    )

    oof_wd_syn = r4f.uv_to_wd_deg(oof_u, oof_v)
    oof_wg_syn = np.minimum(cfg.R4_PHYSICS["max_wg_kn"], oof_ws_syn + oof_gsp)
    print(
        f"  Stage A 2025 OOF R4 daytime (n={int(r4_day_mask.sum())}): "
        f"WS MAE={np.mean(np.abs(y_ws[r4_day_mask] - oof_ws_syn[r4_day_mask])):.2f} kn (alpha_l1={alpha_l1_syn:.2f}) | "
        f"WD MAE={np.mean(r4f.angular_diff_deg(oof_wd_syn[r4_day_mask], pool.loc[r4_day_mask, 'wd_obs_vec'].values)):.1f} deg | "
        f"WG MAE={np.nanmean(np.abs(pool.loc[r4_day_mask, 'wg_obs_max'].values - oof_wg_syn[r4_day_mask])):.2f} kn | "
        f"Prefrontal AUC={roc_auc_score(y_pref[r4_day_mask], oof_pref_syn[r4_day_mask]):.3f}",
        flush=True,
    )

    # Fit final Stage A models on ALL 2025 pool
    syn_ws_l1, syn_ws_l2 = _fit_ws_pair(pool[syn_feats], y_ws_res, sw_pool, causal=False)
    syn_u = HistGradientBoostingRegressor(**cfg.HGBR_UV_PARAMS).fit(pool[syn_feats], y_u_res, sample_weight=sw_pool)
    syn_v = HistGradientBoostingRegressor(**cfg.HGBR_UV_PARAMS).fit(pool[syn_feats], y_v_res, sample_weight=sw_pool)
    mg_all = np.isfinite(y_gsp_res)
    syn_gsp = HistGradientBoostingRegressor(**cfg.HGBR_GUST_PARAMS).fit(
        pool.loc[mg_all, syn_feats], y_gsp_res[mg_all], sample_weight=sw_pool[mg_all]
    )
    syn_pref = HistGradientBoostingClassifier(**cfg.HGBR_PREFRONTAL_PARAMS).fit(
        pool.loc[m_pref_pool, syn_feats], y_pref[m_pref_pool], sample_weight=sw_pool[m_pref_pool]
    )

    # ------------------------------------------------------------------
    # STEP B: Stage B (`causal_r4`) — Physics-Informed Kalman Innovation
    # Propagator (2-param exponential decay per target, OOF CV calibrated)
    # + Causal Prefrontal Classifier (`R4 -> R2` with baric/CSI obs)
    # ------------------------------------------------------------------
    print("[T06 Train 3/4] Fitting Physics-Informed Kalman Innovation Stage B on 2025 OOF CV...", flush=True)
    h25["prior_ws_r4"] = oof_all_ws_syn
    h25["prior_u_r4"] = oof_all_u
    h25["prior_v_r4"] = oof_all_v
    h25["prior_gspread_r4"] = oof_all_gsp
    h25["prior_p_prefrontal"] = oof_all_pref_syn
    pool = h25.iloc[pool_idx].copy().reset_index(drop=True)

    st_b = _build_stage_b_training_frame(pool, h25, sent25)
    nb = len(st_b)
    yb_ws = st_b["ws_obs_mean"].values.astype(float)
    yb_u = st_b["u_obs"].values.astype(float)
    yb_v = st_b["v_obs"].values.astype(float)
    yb_gsp = st_b["gspread_obs"].values.astype(float)
    yb_pref = st_b["y_r2_next_6h"].values.astype(int)
    sw_b = st_b["_train_w"].values.astype(float)
    months_b = st_b["month"].values
    m_pref_b = (st_b["is_r4_hour"] | st_b["is_r4_window_hour"] | st_b["is_near_r4"] | (st_b["_base_w"] >= 1.5)).values
    m_active_obs = (st_b["_bucket"].values != "outage") & (st_b["obs_lead_hours"].values >= -0.01)

    oof_b_ws = np.zeros(nb)
    oof_b_u = np.zeros(nb)
    oof_b_v = np.zeros(nb)
    oof_b_gsp = np.zeros(nb)
    oof_b_pref_raw = np.zeros(nb)

    for m1, m2 in cfg.OOF_CV_2025_FOLDS:
        val_m = np.isin(months_b, [m1, m2])
        tr_m = (~val_m) & m_active_obs

        k_ws_f = _fit_kalman_decay_1d(
            yb_ws[tr_m], st_b.loc[tr_m, "prior_ws_r4"].values,
            st_b.loc[tr_m, "innov_prior_ws"].values, st_b.loc[tr_m, "obs_lead_hours"].values,
            sw_b[tr_m], metric="mae", clip_min=0.0, clip_max=cfg.R4_PHYSICS["max_ws_kn"],
        )
        k_uv_f = _fit_kalman_decay_uv(
            yb_u[tr_m], yb_v[tr_m],
            st_b.loc[tr_m, "prior_u_r4"].values, st_b.loc[tr_m, "prior_v_r4"].values,
            st_b.loc[tr_m, "innov_prior_u"].values, st_b.loc[tr_m, "innov_prior_v"].values,
            st_b.loc[tr_m, "obs_lead_hours"].values, sw_b[tr_m],
        )
        k_gsp_f = _fit_kalman_decay_1d(
            yb_gsp[tr_m], st_b.loc[tr_m, "prior_gspread_r4"].values,
            st_b.loc[tr_m, "innov_prior_gsp"].values, st_b.loc[tr_m, "obs_lead_hours"].values,
            sw_b[tr_m], metric="mae", clip_min=cfg.R4_PHYSICS["min_gust_spread_kn"], clip_max=35.0,
        )

        oof_b_ws[val_m] = _apply_kalman_1d(
            st_b.loc[val_m, "prior_ws_r4"].values, st_b.loc[val_m, "innov_prior_ws"].values,
            st_b.loc[val_m, "obs_lead_hours"].values, k_ws_f, clip_min=0.0, clip_max=cfg.R4_PHYSICS["max_ws_kn"],
        )
        oof_b_u[val_m] = _apply_kalman_1d(
            st_b.loc[val_m, "prior_u_r4"].values, st_b.loc[val_m, "innov_prior_u"].values,
            st_b.loc[val_m, "obs_lead_hours"].values, k_uv_f,
        )
        oof_b_v[val_m] = _apply_kalman_1d(
            st_b.loc[val_m, "prior_v_r4"].values, st_b.loc[val_m, "innov_prior_v"].values,
            st_b.loc[val_m, "obs_lead_hours"].values, k_uv_f,
        )
        oof_b_gsp[val_m] = _apply_kalman_1d(
            st_b.loc[val_m, "prior_gspread_r4"].values, st_b.loc[val_m, "innov_prior_gsp"].values,
            st_b.loc[val_m, "obs_lead_hours"].values, k_gsp_f,
            clip_min=cfg.R4_PHYSICS["min_gust_spread_kn"], clip_max=35.0,
        )

        mp_tr = (~val_m) & m_pref_b
        clf_p = HistGradientBoostingClassifier(**cfg.HGBR_PREFRONTAL_PARAMS).fit(
            st_b.loc[mp_tr, causal_feats], yb_pref[mp_tr], sample_weight=sw_b[mp_tr]
        )
        oof_b_pref_raw[val_m] = clf_p.predict_proba(st_b.loc[val_m, causal_feats])[:, 1]

    m_r4_cp = (st_b["is_r4_hour"].values) & (st_b["_bucket"].values == "checkpoint") & (st_b["obs_lead_hours"].values >= -0.01)
    m_r4_now = (st_b["is_r4_hour"].values) & (st_b["_bucket"].values == "nowcast")

    cal_pref_causal = fit_binary_calibrator(oof_b_pref_raw[m_pref_b], yb_pref[m_pref_b])
    oof_b_pref = apply_binary_calibrator(oof_b_pref_raw, cal_pref_causal)

    conf_cp = fit_heteroscedastic_conformal(
        y_true=yb_ws[m_r4_cp],
        y_pred=oof_b_ws[m_r4_cp],
        ws_pred=oof_b_ws[m_r4_cp],
        nwp_spread=st_b.loc[m_r4_cp, "nwp_ws_spread"].values,
        p_prefrontal=oof_b_pref[m_r4_cp],
        lead_h=np.maximum(0.0, st_b.loc[m_r4_cp, "obs_lead_hours"].values),
    )
    conf_now = fit_heteroscedastic_conformal(
        y_true=yb_ws[m_r4_now],
        y_pred=oof_b_ws[m_r4_now],
        ws_pred=oof_b_ws[m_r4_now],
        nwp_spread=st_b.loc[m_r4_now, "nwp_ws_spread"].values,
        p_prefrontal=oof_b_pref[m_r4_now],
        lead_h=np.maximum(0.0, st_b.loc[m_r4_now, "obs_lead_hours"].values),
    )

    oof_b_summary = {}
    for tag_nm in ["T_0700", "T_0830", "T_1100", "NOW_1H", "NOW_2H", "NOW_3H", "OUTAGE"]:
        mt = (st_b["is_r4_hour"].values) & (st_b["_tag"].values == tag_nm)
        if tag_nm in ("T_0700", "T_0830", "T_1100"):
            mt = mt & (st_b["obs_lead_hours"].values >= -0.01)
        wd_p = r4f.uv_to_wd_deg(oof_b_u[mt], oof_b_v[mt])
        wg_p = np.minimum(cfg.R4_PHYSICS["max_wg_kn"], oof_b_ws[mt] + oof_b_gsp[mt])
        ws_m = float(np.mean(np.abs(yb_ws[mt] - oof_b_ws[mt])))
        wd_m = float(np.mean(r4f.angular_diff_deg(wd_p, st_b.loc[mt, "wd_obs_vec"].values)))
        wg_m = float(np.nanmean(np.abs(st_b.loc[mt, "wg_obs_max"].values - wg_p)))
        oof_b_summary[tag_nm] = {"n": int(mt.sum()), "ws_mae_kn": round(ws_m, 3), "wd_mae_deg": round(wd_m, 2), "wg_mae_kn": round(wg_m, 3)}
        print(
            f"  Stage B Kalman 2025 OOF R4 {tag_nm:6s} (n={int(mt.sum()):3d}): "
            f"WS MAE={ws_m:.2f} kn | WD MAE={wd_m:.1f} deg | WG MAE={wg_m:.2f} kn",
            flush=True,
        )

    # Fit final Kalman parameters & causal prefrontal classifier on ALL 2025 OOF Stage B frame
    print("[T06 Train 4/4] Fitting final Kalman parameters & causal prefrontal model on full 2025...", flush=True)
    k_ws = _fit_kalman_decay_1d(
        yb_ws[m_active_obs], st_b.loc[m_active_obs, "prior_ws_r4"].values,
        st_b.loc[m_active_obs, "innov_prior_ws"].values, st_b.loc[m_active_obs, "obs_lead_hours"].values,
        sw_b[m_active_obs], metric="mae", clip_min=0.0, clip_max=cfg.R4_PHYSICS["max_ws_kn"],
    )
    k_uv = _fit_kalman_decay_uv(
        yb_u[m_active_obs], yb_v[m_active_obs],
        st_b.loc[m_active_obs, "prior_u_r4"].values, st_b.loc[m_active_obs, "prior_v_r4"].values,
        st_b.loc[m_active_obs, "innov_prior_u"].values, st_b.loc[m_active_obs, "innov_prior_v"].values,
        st_b.loc[m_active_obs, "obs_lead_hours"].values, sw_b[m_active_obs],
    )
    k_gsp = _fit_kalman_decay_1d(
        yb_gsp[m_active_obs], st_b.loc[m_active_obs, "prior_gspread_r4"].values,
        st_b.loc[m_active_obs, "innov_prior_gsp"].values, st_b.loc[m_active_obs, "obs_lead_hours"].values,
        sw_b[m_active_obs], metric="mae", clip_min=cfg.R4_PHYSICS["min_gust_spread_kn"], clip_max=35.0,
    )
    print(f"  Learned 2025 OOF Kalman gains: ws={k_ws}, uv={k_uv}, gspread={k_gsp}", flush=True)

    cau_pref = HistGradientBoostingClassifier(**cfg.HGBR_PREFRONTAL_PARAMS).fit(
        st_b.loc[m_pref_b, causal_feats], yb_pref[m_pref_b], sample_weight=sw_b[m_pref_b]
    )

    artifact = {
        "version": cfg.MODEL_VERSION,
        "schema_version": cfg.SCHEMA_VERSION,
        "trained_on": "2025-01-01..2025-12-31 (strict walk-forward blind to 2026)",
        "timezone": cfg.TZ_SOLARE_STR,
        "physics": cfg.R4_PHYSICS,
        "train_pool_weights": cfg.TRAIN_POOL_WEIGHTS,
        "syn_features": syn_feats,
        "causal_features": causal_feats,
        "stage_a": {
            "ws_l1": syn_ws_l1,
            "ws_l2": syn_ws_l2,
            "alpha_l1": round(alpha_l1_syn, 3),
            "u_res": syn_u,
            "v_res": syn_v,
            "gspread_res": syn_gsp,
            "prefrontal_clf": syn_pref,
            "cal_prefrontal": cal_pref_syn,
        },
        "stage_b": {
            "kalman_ws": k_ws,
            "kalman_uv": k_uv,
            "kalman_gspread": k_gsp,
            "prefrontal_clf": cau_pref,
            "cal_prefrontal": cal_pref_causal,
        },
        "conformal": {
            "synoptic": conf_syn,
            "checkpoint": conf_cp,
            "nowcast": conf_now,
        },
        "train_seconds": round(time.time() - t0, 1),
    }

    oof_diag = {
        "n_2025_pool_hours": int(len(pool)),
        "n_2025_r4_daytime_hours": int(r4_day_mask.sum()),
        "alpha_l1_syn": round(alpha_l1_syn, 3),
        "kalman_gains_2025_oof": {"ws": k_ws, "uv": k_uv, "gspread": k_gsp},
        "stage_a_2025_oof_r4_daytime": {
            "ws_mae_kn": round(float(np.mean(np.abs(y_ws[r4_day_mask] - oof_ws_syn[r4_day_mask]))), 3),
            "ws_rmse_kn": round(float(np.sqrt(np.mean((y_ws[r4_day_mask] - oof_ws_syn[r4_day_mask]) ** 2))), 3),
            "ws_bias_kn": round(float(np.mean(oof_ws_syn[r4_day_mask] - y_ws[r4_day_mask])), 3),
            "wd_mae_deg": round(float(np.mean(r4f.angular_diff_deg(oof_wd_syn[r4_day_mask], pool.loc[r4_day_mask, "wd_obs_vec"].values))), 2),
            "wg_mae_kn": round(float(np.nanmean(np.abs(pool.loc[r4_day_mask, "wg_obs_max"].values - oof_wg_syn[r4_day_mask]))), 3),
            "prefrontal_roc_auc": round(float(roc_auc_score(y_pref[r4_day_mask], oof_pref_syn[r4_day_mask])), 4),
            "prefrontal_pr_auc": round(float(average_precision_score(y_pref[r4_day_mask], oof_pref_syn[r4_day_mask])), 4),
        },
        "stage_b_2025_oof_r4": oof_b_summary,
        "conformal_2025_oof": artifact["conformal"],
    }
    return artifact, oof_diag


# ---------------------------------------------------------------------------
# 3. Classe Runtime `R4SciroccoSpecialist` (Cloud Run `1Gi` & Schema T03)
# ---------------------------------------------------------------------------
class R4SciroccoSpecialist:
    """
    Lightweight runtime wrapper for Specialist R4 (Scirocco / Ostro, SE-S).
    Plugs directly into Layer 0 (`research/synoptic_brain/routing_rules.py`, weight `specialist_R4`).
    """

    def __init__(self, artifact: dict[str, Any]):
        self.art = artifact
        self.syn_feats = artifact["syn_features"]
        self.causal_feats = artifact["causal_features"]

    @classmethod
    def load(cls, path: str = cfg.ARTIFACT_PATH) -> "R4SciroccoSpecialist":
        return cls(joblib.load(path))

    def save(self, path: str = cfg.ARTIFACT_PATH) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.art, path, compress=3)
        return path

    def predict_stage_a(self, df_hourly: pd.DataFrame) -> pd.DataFrame:
        """Pure synoptic + multi-NWP forecast (T_2200 D-1 / sensor outage fallback)."""
        sa = self.art["stage_a"]
        X = df_hourly[self.syn_feats]
        ws_anc = df_hourly["ws_anchor"].values.astype(float)
        u_anc = df_hourly["u_anchor"].values.astype(float)
        v_anc = df_hourly["v_anchor"].values.astype(float)
        gsp_anc = df_hourly["gspread_anchor"].values.astype(float)

        a1 = float(sa["alpha_l1"])
        ws_p = np.clip(
            ws_anc + a1 * sa["ws_l1"].predict(X) + (1.0 - a1) * sa["ws_l2"].predict(X),
            0.0,
            cfg.R4_PHYSICS["max_ws_kn"],
        )
        u_p = u_anc + sa["u_res"].predict(X)
        v_p = v_anc + sa["v_res"].predict(X)
        wd_p = r4f.uv_to_wd_deg(u_p, v_p)
        gsp_p = np.maximum(cfg.R4_PHYSICS["min_gust_spread_kn"], gsp_anc + sa["gspread_res"].predict(X))
        wg_p = np.minimum(cfg.R4_PHYSICS["max_wg_kn"], ws_p + gsp_p)
        p_pref = apply_binary_calibrator(sa["prefrontal_clf"].predict_proba(X)[:, 1], sa["cal_prefrontal"])

        hw50, hw80 = apply_heteroscedastic_conformal(
            ws_p, df_hourly["nwp_ws_spread"].values, p_pref,
            np.full(len(df_hourly), 12.0), self.art["conformal"]["synoptic"],
        )
        return pd.DataFrame({
            "ws_kn": ws_p,
            "wg_kn": wg_p,
            "gspread_kn": gsp_p,
            "u_kn": u_p,
            "v_kn": v_p,
            "wd_deg": wd_p,
            "p_r4_prefrontal": p_pref,
            "hw50_kn": hw50,
            "hw80_kn": hw80,
            "lo50_kn": np.maximum(0.0, ws_p - hw50),
            "hi50_kn": ws_p + hw50,
            "lo80_kn": np.maximum(0.0, ws_p - hw80),
            "hi80_kn": ws_p + hw80,
        }, index=df_hourly.index)

    def predict_stage_b(
        self,
        df_hourly: pd.DataFrame,
        sent_r4_30m: pd.DataFrame | None,
        hourly_nwp_ref: pd.DataFrame,
        cutoff_h: float | None = None,
        rolling_lead_h: int | None = None,
        external_metar_south: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """
        Causal prediction at fixed checkpoint `cutoff_h` OR rolling nowcast `rolling_lead_h`.
        Applies Physics-Informed Kalman Exponential Innovation Propagator over Stage A prior:
          - Monotone lead improvement (`+1h < +2h < +3h < T_1100 < T_0830 <= T_2200`)
          - Exact graceful fallback to Stage A in complete sensor outage!
        """
        prior = self.predict_stage_a(df_hourly)
        if cutoff_h is None and rolling_lead_h is None:
            return prior
        if sent_r4_30m is None or sent_r4_30m.empty:
            return prior

        ref_with_prior = hourly_nwp_ref.copy()
        if not all(c in ref_with_prior.columns for c in ("prior_ws_r4", "prior_u_r4", "prior_v_r4", "prior_gspread_r4")):
            ref_pr = self.predict_stage_a(ref_with_prior)
            ref_with_prior["prior_ws_r4"] = ref_pr["ws_kn"].values
            ref_with_prior["prior_u_r4"] = ref_pr["u_kn"].values
            ref_with_prior["prior_v_r4"] = ref_pr["v_kn"].values
            ref_with_prior["prior_gspread_r4"] = ref_pr["gspread_kn"].values

        work = df_hourly.copy()
        work["prior_ws_r4"] = prior["ws_kn"].values
        work["prior_u_r4"] = prior["u_kn"].values
        work["prior_v_r4"] = prior["v_kn"].values
        work["prior_gspread_r4"] = prior["gspread_kn"].values
        work["prior_p_prefrontal"] = prior["p_r4_prefrontal"].values

        if rolling_lead_h is not None:
            work = r4f.attach_causal_obs_r4_rolling_lead(work, sent_r4_30m, ref_with_prior, lead_h=int(rolling_lead_h))
            conf_key = "nowcast"
        else:
            work = r4f.attach_causal_obs_r4_checkpoint(
                work, sent_r4_30m, ref_with_prior, cutoff_h=cutoff_h,
                external_metar_south=external_metar_south,
            )
            conf_key = "checkpoint"

        sb = self.art["stage_b"]
        leads_raw = work["obs_lead_hours"].values.astype(float)
        ws_p = _apply_kalman_1d(
            work["prior_ws_r4"].values, work["innov_prior_ws"].values, leads_raw,
            sb["kalman_ws"], clip_min=0.0, clip_max=cfg.R4_PHYSICS["max_ws_kn"],
        )
        u_p = _apply_kalman_1d(work["prior_u_r4"].values, work["innov_prior_u"].values, leads_raw, sb["kalman_uv"])
        v_p = _apply_kalman_1d(work["prior_v_r4"].values, work["innov_prior_v"].values, leads_raw, sb["kalman_uv"])
        wd_p = r4f.uv_to_wd_deg(u_p, v_p)
        gsp_p = _apply_kalman_1d(
            work["prior_gspread_r4"].values, work["innov_prior_gsp"].values, leads_raw,
            sb["kalman_gspread"], clip_min=cfg.R4_PHYSICS["min_gust_spread_kn"], clip_max=35.0,
        )
        wg_p = np.minimum(cfg.R4_PHYSICS["max_wg_kn"], ws_p + gsp_p)

        X = work[self.causal_feats]
        p_pref = apply_binary_calibrator(sb["prefrontal_clf"].predict_proba(X)[:, 1], sb["cal_prefrontal"])

        leads = np.maximum(0.0, leads_raw)
        hw50_cp, hw80_cp = apply_heteroscedastic_conformal(
            ws_p, work["nwp_ws_spread"].values, p_pref, leads, self.art["conformal"]["checkpoint"]
        )
        if conf_key == "nowcast":
            hw50, hw80 = apply_heteroscedastic_conformal(
                ws_p, work["nwp_ws_spread"].values, p_pref, leads, self.art["conformal"]["nowcast"]
            )
        else:
            has_obs = np.isfinite(work["obs_vada_ws_1h"].values)
            use_now = has_obs & (leads >= 0.0) & (leads <= 3.0)
            hw50_n, hw80_n = apply_heteroscedastic_conformal(
                ws_p, work["nwp_ws_spread"].values, p_pref, leads, self.art["conformal"]["nowcast"]
            )
            hw50 = np.where(use_now, hw50_n, hw50_cp)
            hw80 = np.where(use_now, hw80_n, hw80_cp)

        return pd.DataFrame({
            "ws_kn": ws_p,
            "wg_kn": wg_p,
            "gspread_kn": gsp_p,
            "u_kn": u_p,
            "v_kn": v_p,
            "wd_deg": wd_p,
            "p_r4_prefrontal": p_pref,
            "hw50_kn": hw50,
            "hw80_kn": hw80,
            "lo50_kn": np.maximum(0.0, ws_p - hw50),
            "hi50_kn": ws_p + hw50,
            "lo80_kn": np.maximum(0.0, ws_p - hw80),
            "hi80_kn": ws_p + hw80,
        }, index=df_hourly.index)

    def predict_day(
        self,
        date_str: str,
        hourly_day_r4: pd.DataFrame,
        sent_day_30m: pd.DataFrame | None,
        checkpoint_id: str = "T_0830",
        live_hour_sol: float | None = None,
        layer0_payload: dict[str, Any] | None = None,
        external_metar_south: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """
        End-to-end single-day inference returning a Cloud Run / T03-compatible JSON payload
        (`specialist_r4_v1.0`), ready to attach to Firestore `days/{YYYY-MM-DD}`.
        """
        cp_info = cfg.CHECKPOINTS.get(checkpoint_id, cfg.CHECKPOINTS["T_0830"])
        cutoff_h = live_hour_sol if live_hour_sol is not None else cp_info["obs_cutoff_h"]
        now_hm = "22:00 D-1" if cutoff_h is None else f"{int(cutoff_h):02d}:{int(round((cutoff_h % 1) * 60)):02d}"

        h_day = hourly_day_r4[hourly_day_r4["hour"].isin(cfg.DAYTIME_HOURS)].sort_values("hour").reset_index(drop=True)
        preds = self.predict_stage_b(
            h_day, sent_day_30m, hourly_day_r4,
            cutoff_h=cutoff_h, external_metar_south=external_metar_south,
        )

        # Optional Layer 0 weight lookup (from T03 payload)
        w_by_block: dict[str, float] = {}
        if layer0_payload and "windows_3h" in layer0_payload:
            for item in layer0_payload["windows_3h"]:
                w_by_block[item["block"]] = float(item.get("weights", {}).get("specialist_R4", 0.0))

        hourly_out = []
        for i, row in h_day.iterrows():
            hr = int(row["hour"])
            blk = f"W{hr // 3}"
            p_pf = float(preds.loc[i, "p_r4_prefrontal"])
            subtype = "R4_prefrontal" if p_pf >= 0.40 else "R4_dry_steady"
            rec = {
                "hour_solare": f"{hr:02d}:00",
                "block": blk,
                "ws_kn": round(float(preds.loc[i, "ws_kn"]), 1),
                "wg_kn": round(float(preds.loc[i, "wg_kn"]), 1),
                "wd_deg": int(round(float(preds.loc[i, "wd_deg"]))) % 360,
                "h50_kn": round(float(preds.loc[i, "hw50_kn"]), 1),
                "h80_kn": round(float(preds.loc[i, "hw80_kn"]), 1),
                "lo50_kn": round(float(preds.loc[i, "lo50_kn"]), 1),
                "hi50_kn": round(float(preds.loc[i, "hi50_kn"]), 1),
                "lo80_kn": round(float(preds.loc[i, "lo80_kn"]), 1),
                "hi80_kn": round(float(preds.loc[i, "hi80_kn"]), 1),
                "p_r4_prefrontal": round(p_pf, 3),
                "r4_subtype": subtype,
            }
            if blk in w_by_block:
                rec["layer0_w_specialist_R4"] = round(w_by_block[blk], 4)
            hourly_out.append(rec)

        # 3h window summaries aligned to T02/T03 W2..W6
        windows_out = []
        h_join = pd.concat([h_day[["block_id"]].reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
        for bid in cfg.DAYTIME_BLOCKS:
            sub = h_join[h_join["block_id"] == bid]
            if sub.empty:
                continue
            bc = f"W{bid}"
            u_m, v_m = float(sub["u_kn"].mean()), float(sub["v_kn"].mean())
            wd_m = float(r4f.uv_to_wd_deg(np.array([u_m]), np.array([v_m]))[0])
            p_pf_max = float(sub["p_r4_prefrontal"].max())
            w_rec = {
                "block": bc,
                "hours": f"{bid*3:02d}-{bid*3+3:02d}",
                "ws_mean_kn": round(float(sub["ws_kn"].mean()), 1),
                "wg_max_kn": round(float(sub["wg_kn"].max()), 1),
                "wd_vec_deg": int(round(wd_m)) % 360,
                "h50_mean_kn": round(float(sub["hw50_kn"].mean()), 1),
                "h80_mean_kn": round(float(sub["hw80_kn"].mean()), 1),
                "p_r4_prefrontal_max": round(p_pf_max, 3),
                "r4_subtype": "R4_prefrontal" if p_pf_max >= 0.40 else "R4_dry_steady",
            }
            if bc in w_by_block:
                w_rec["layer0_w_specialist_R4"] = round(w_by_block[bc], 4)
            windows_out.append(w_rec)

        max_pf = float(preds["p_r4_prefrontal"].max())
        return {
            "schema_version": self.art["schema_version"],
            "engine_key": "specialist_R4",
            "timezone": self.art["timezone"],
            "date": date_str,
            "checkpoint_id": checkpoint_id,
            "issued_at_solare_hm": now_hm,
            "model_meta": {
                "version": self.art["version"],
                "trained_on": self.art["trained_on"],
                "conformal_levels": list(cfg.CONFORMAL_LEVELS),
            },
            "day_summary": {
                "r4_subtype_day": "R4_prefrontal" if max_pf >= 0.40 else "R4_dry_steady",
                "max_p_r4_prefrontal": round(max_pf, 3),
                "peak_ws_kn": round(float(preds["ws_kn"].max()), 1),
                "peak_wg_kn": round(float(preds["wg_kn"].max()), 1),
                "mean_wd_deg": int(round(float(r4f.uv_to_wd_deg(
                    np.array([preds["u_kn"].mean()]), np.array([preds["v_kn"].mean()])
                )[0]))) % 360,
                "layer0_max_w_specialist_R4": round(max(w_by_block.values()), 4) if w_by_block else None,
            },
            "windows_3h": windows_out,
            "hourly_1h": hourly_out,
        }


def blend_specialist_r4_with_layer0(
    ws_r4: np.ndarray,
    hw50_r4: np.ndarray,
    hw80_r4: np.ndarray,
    ws_v61: np.ndarray,
    hw50_v61: np.ndarray,
    hw80_v61: np.ndarray,
    ws_fallback: np.ndarray,
    w_r4: np.ndarray,
    w_v61: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Soft blend driven strictly by Layer 0 (`T03`, `routing_rules.py`) weights:
      - When `w_v61 == 1.0` and `w_r4 == 0.0` (pure R1 Maestrale): returns EXACTLY `ws_v61`
        (guarantees bit-for-bit ZERO REGRESSION on GEMINI.md R1 benchmarks!).
      - When `w_r4 > 0.0` and `w_v61 > 0.0` (`soft_blend_r3_r4`): smooth linear blend.
      - On non-v61 days (`w_v61 == 0.0`): blends Specialist R4 (`w_r4`) with `ws_fallback`
        (`1 - w_r4`, e.g., other specialists or NWP consensus until T05/T07 are live).
    """
    wr4 = np.clip(np.asarray(w_r4, dtype=float), 0.0, 1.0)
    wv6 = np.clip(np.asarray(w_v61, dtype=float), 0.0, 1.0)
    woth = np.clip(1.0 - wr4 - wv6, 0.0, 1.0)

    # Exact zero-regression short-circuit when pure v6.1
    pure_v6 = (wr4 <= 1e-9) & (wv6 >= 1.0 - 1e-9)

    ws_v6_safe = np.where(np.isfinite(ws_v61), ws_v61, ws_fallback)
    h50_v6_safe = np.where(np.isfinite(hw50_v61), hw50_v61, hw50_r4)
    h80_v6_safe = np.where(np.isfinite(hw80_v61), hw80_v61, hw80_r4)

    ws_b = np.where(pure_v6, ws_v61, wr4 * ws_r4 + wv6 * ws_v6_safe + woth * ws_fallback)
    h50_b = np.where(pure_v6, hw50_v61, wr4 * hw50_r4 + wv6 * h50_v6_safe + woth * hw50_r4)
    h80_b = np.where(pure_v6, hw80_v61, wr4 * hw80_r4 + wv6 * h80_v6_safe + woth * hw80_r4)
    return ws_b, h50_b, h80_b

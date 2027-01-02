"""
Specialista Vento R2 (Fronte / Perturbato, T04b) — Training 2025, Calibrazione OOF & Runtime
============================================================================================
Architettura causale a 2 stadi + Split-Conformal heteroscedastico + Hook Time-Warping T04,
compatibile con `cloud_run_v61` (`1Gi` RAM, zero nuove dipendenze, artefatto `< 3 MB`):

  - Stage A (`synoptic_r2`, `T_2200` D-1 & fallback outage):
      1. Ancora fisica Multi-NWP NaN-aware (`AROME 2.5`, `ICON-2I`, `ICON-EU` calibrato).
      2. Residuo vento medio `ws_kn` via blend `HGBR-L1 + HGBR-L2` ottimizzato su 2025 OOF.
      3. Direzione continua `wd_deg` via residui vettoriali `(u_res, v_res)` su `(u_anc, v_anc)`
         (zero discontinuità 0°/360°).
      4. Raffica `wg_kn` via residuo gust-spread (`wg - ws`) con pavimento fisico `wg >= ws + 0.5 kn`.
      5. Bande Split-Conformal heteroscedastiche 50%/80% (calibrato su 2025 OOF R2).

  - Stage B (`causal_r2`, `T_0700`, `T_0830`, `T_1100` e rolling live `+1h/+2h/+3h`):
      - Physics-Informed Dual-Channel Kalman Exponential Innovation Propagator (Vada +
        sentinella sopravvento CFR Gorgona), stimato strettamente su 2025 OOF:
          y_hat(t) = y_StageA(t)
                     + g_vada * exp(-lead / tau_vada) * (obs_vada(t_cut) - prior(t_cut))
                     + g_gorg * exp(-lead / tau_gorg) * (obs_gorg(t_cut) - nwp_gorg(t_cut))
        con attenuazione fisica sul canale Vada quando è previsto un forte wind-shift
        frontale tra `t_cut` e `t` (evita di persistere il vento prefrontale dopo il fronte),
        e degradazione esatta a Stage A in caso di blackout sensori.

  - Hook Live Time-Warping T04 (`predict_with_t04_coupling`):
      - Quando il Front Dynamics Tracker + Coupling T04 è attivo (`coupling_active=True`),
        shifta ciascun modello NWP locale di `+dt_m` (clamped a ±150 min) e applica i
        `trust_weight_m` (con decadimento morbido oltre +3h) sia sull'ancora fisica
        sia sulle feature locali NWP prima di sommare il residuo calibrato dello Specialista R2!
      - Quando `coupling_active=False`, è rigorosamente identico allo Specialista R2 base.

Addestramento e calibrazione: strettamente sul `2025` (CV cronologica bimestrale OOF).
Validazione: 100% blind sul `2026`.
"""
from __future__ import annotations

import os
import sys
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

import r2_wind_config as cfg
import r2_wind_features as r2f


# ---------------------------------------------------------------------------
# 1. Split-Conformal Heteroscedastico (2025 OOF R2)
# ---------------------------------------------------------------------------
def _conformal_design(
    ws_pred: np.ndarray,
    nwp_spread: np.ndarray,
    precip_3h: np.ndarray,
    lead_h: np.ndarray,
) -> np.ndarray:
    ws_s = np.clip(np.nan_to_num(np.asarray(ws_pred, dtype=float), nan=10.0), 0.0, 45.0) / 10.0
    sp_s = np.clip(np.nan_to_num(np.asarray(nwp_spread, dtype=float), nan=2.0), 0.0, 15.0) / 3.0
    pr_s = np.log1p(np.clip(np.nan_to_num(np.asarray(precip_3h, dtype=float), nan=0.0), 0.0, 60.0)) / 3.0
    ld_s = np.clip(np.nan_to_num(np.asarray(lead_h, dtype=float), nan=6.0), 0.0, 12.0) / 6.0
    return np.column_stack([np.ones(len(ws_s)), ws_s, sp_s, pr_s, ld_s])


def fit_heteroscedastic_conformal(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ws_pred: np.ndarray,
    nwp_spread: np.ndarray,
    precip_3h: np.ndarray,
    lead_h: np.ndarray,
    levels: tuple[float, float] = cfg.CONFORMAL_LEVELS,
) -> dict[str, Any]:
    abs_err = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))
    X = _conformal_design(ws_pred, nwp_spread, precip_3h, lead_h)
    ok = np.isfinite(abs_err) & np.all(np.isfinite(X), axis=1)
    abs_err = abs_err[ok]
    X = X[ok]

    def loss_fn(c):
        sig = np.maximum(cfg.CONFORMAL_MIN_SIGMA_KN, X @ c)
        return float(np.mean((abs_err - sig) ** 2)) + 0.05 * float(np.sum(c[1:] ** 2))

    init = np.array([max(1.2, float(np.median(abs_err))), 0.30, 0.25, 0.20, 0.15])
    bounds = [(0.5, 8.0), (0.0, 3.0), (0.0, 3.0), (0.0, 3.0), (0.0, 3.0)]
    res = minimize(loss_fn, x0=init, method="L-BFGS-B", bounds=bounds)
    coefs = [round(float(v), 5) for v in res.x]

    sigma_hat = np.maximum(cfg.CONFORMAL_MIN_SIGMA_KN, X @ np.asarray(coefs, dtype=float))
    scores = abs_err / sigma_hat
    n = len(scores)
    q_map = {}
    for alpha in levels:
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
    precip_3h: np.ndarray,
    lead_h: np.ndarray,
    conf_art: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    X = _conformal_design(ws_pred, nwp_spread, precip_3h, lead_h)
    sigma = np.maximum(float(conf_art["min_sigma_kn"]), X @ np.asarray(conf_art["coefs"], dtype=float))
    hw50 = sigma * float(conf_art["q50"])
    hw80 = np.maximum(hw50, sigma * float(conf_art["q80"]))
    return hw50, hw80


# ---------------------------------------------------------------------------
# 2. Pesatura Campioni Training 2025
# ---------------------------------------------------------------------------
def compute_training_weights_2025(df25: pd.DataFrame) -> np.ndarray:
    w = np.full(len(df25), cfg.TRAIN_SAMPLE_WEIGHTS["background"], dtype=float)
    is_r2 = (df25["regime"] == "R2").values
    is_adj = ((df25["prev_regime"] == "R2") | (df25["next_regime"] == "R2")).values & (~is_r2)
    p_nw = pd.to_numeric(df25.get("precip_nwmed_3h_roll", 0.0), errors="coerce").fillna(0.0).values
    dp3 = pd.to_numeric(df25.get("dp3h_vada_nwp", 0.0), errors="coerce").fillna(0.0).abs().values
    is_soft = (~is_r2) & (~is_adj) & ((p_nw >= 1.0) | (dp3 >= 1.2))
    w[is_soft] = cfg.TRAIN_SAMPLE_WEIGHTS["perturbed_soft"]
    w[is_adj] = cfg.TRAIN_SAMPLE_WEIGHTS["r2_adjacent"]
    w[is_r2] = cfg.TRAIN_SAMPLE_WEIGHTS["r2_core"]
    return w


# ---------------------------------------------------------------------------
# 3. Physics-Informed Kalman Innovation Propagator (Vada + CFR Gorgona)
# ---------------------------------------------------------------------------
def _fit_kalman_1d_dual(
    prior: np.ndarray,
    y_true: np.ndarray,
    innov_vada: np.ndarray,
    innov_gorg: np.ndarray,
    lead_h: np.ndarray,
    sample_w: np.ndarray,
    shift_flag: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Stima (g_vada, tau_vada, g_gorg, tau_gorg, shift_damp) su 2025 OOF R2
    minimizzando L1 pesato con leggera regolarizzazione L2.
    """
    ok = np.isfinite(prior) & np.isfinite(y_true) & np.isfinite(lead_h) & (lead_h >= 0.0)
    p = prior[ok]
    y = y_true[ok]
    iv = np.nan_to_num(innov_vada[ok], nan=0.0)
    ig = np.nan_to_num(innov_gorg[ok], nan=0.0)
    ld = lead_h[ok]
    sw = sample_w[ok]
    sf = np.zeros_like(p) if shift_flag is None else np.nan_to_num(shift_flag[ok], nan=0.0)

    def obj(params):
        gv, tv, gg, tg, damp = params
        decay_v = np.exp(-ld / max(tv, 0.2)) * (1.0 - damp * sf)
        decay_g = np.exp(-ld / max(tg, 0.2))
        pred = p + gv * decay_v * iv + gg * decay_g * ig
        mae = float(np.sum(sw * np.abs(pred - y)) / max(np.sum(sw), 1e-6))
        reg = 0.015 * (gv ** 2 + gg ** 2 + damp ** 2)
        return mae + reg

    best_res = None
    for init in ([0.55, 2.0, 0.10, 2.5, 0.25], [0.40, 1.5, 0.0, 2.0, 0.0]):
        res = minimize(
            obj,
            x0=np.array(init, dtype=float),
            method="L-BFGS-B",
            bounds=[(0.0, 0.90), (0.3, 8.0), (0.0, 0.45), (0.3, 8.0), (0.0, 0.70)],
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    gv, tv, gg, tg, damp = best_res.x
    return {
        "g_vada": round(float(gv), 4),
        "tau_vada": round(float(tv), 4),
        "g_gorg": round(float(gg), 4),
        "tau_gorg": round(float(tg), 4),
        "shift_damp": round(float(damp), 4),
    }


def _apply_kalman_1d_dual(
    prior: np.ndarray,
    innov_vada: np.ndarray,
    innov_gorg: np.ndarray,
    lead_h: np.ndarray,
    params: dict[str, float],
    shift_flag: np.ndarray | None = None,
) -> np.ndarray:
    p = np.asarray(prior, dtype=float)
    iv = np.where(np.isfinite(innov_vada), innov_vada, 0.0)
    ig = np.where(np.isfinite(innov_gorg), innov_gorg, 0.0)
    ld = np.asarray(lead_h, dtype=float)
    sf = np.zeros_like(p) if shift_flag is None else np.where(np.isfinite(shift_flag), shift_flag, 0.0)

    active = np.isfinite(ld) & (ld >= 0.0)
    ld_pos = np.where(active, ld, 0.0)
    decay_v = np.where(active, np.exp(-ld_pos / max(float(params["tau_vada"]), 0.2)) * (1.0 - float(params["shift_damp"]) * sf), 0.0)
    decay_g = np.where(active, np.exp(-ld_pos / max(float(params["tau_gorg"]), 0.2)), 0.0)
    return p + float(params["g_vada"]) * decay_v * iv + float(params["g_gorg"]) * decay_g * ig


def _build_sentinel_lookup(sentinels_df: pd.DataFrame) -> dict[pd.Timestamp, dict[str, float]]:
    """Indicizza le osservazioni causali 1h (Vada + CFR Gorgona) per timestamp."""
    cols = [
        "obs_vada_ws_1h", "obs_vada_wg_1h", "obs_vada_u_1h", "obs_vada_v_1h",
        "obs_gorg_ws_1h", "obs_gorg_u_1h", "obs_gorg_v_1h",
    ]
    avail = [c for c in cols if c in sentinels_df.columns]
    sub = sentinels_df[["dt"] + avail].dropna(subset=["dt"]).copy()
    sub["dt"] = pd.to_datetime(sub["dt"])
    return sub.set_index("dt")[avail].to_dict(orient="index")


def _extract_causal_innovations_for_df(
    df: pd.DataFrame,
    prior_ws: np.ndarray,
    prior_u: np.ndarray,
    prior_v: np.ndarray,
    prior_gsp: np.ndarray,
    sent_lookup: dict[pd.Timestamp, dict[str, float]],
    mode: str,
    cutoff_h: float | None = None,
    lead_h_fixed: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Estrae in modo strettamente causale (t_obs <= t_cut) le innovazioni:
      - Vada: obs_vada(t_cut) - prior(t_cut)
      - CFR Gorgona: obs_gorg(t_cut) - nwp_gorg(t_cut)
      - shift_flag: 1 se tra t_cut e t il modello prevede una rotazione >= 45 deg
    mode = "checkpoint" (uses fixed `cutoff_h` per day) oppure "rolling" (`t_cut = t - lead_h_fixed`).
    """
    n = len(df)
    iv_ws = np.full(n, np.nan)
    iv_u = np.full(n, np.nan)
    iv_v = np.full(n, np.nan)
    iv_gsp = np.full(n, np.nan)
    ig_ws = np.full(n, np.nan)
    ig_u = np.full(n, np.nan)
    ig_v = np.full(n, np.nan)
    lead = np.full(n, np.nan)
    sflag = np.zeros(n, dtype=float)

    # Mappa timestamp -> indice riga in df per leggere prior(t_cut) e nwp_gorg(t_cut)
    ts_arr = pd.to_datetime(df["time_solare"]).values
    ts_to_idx = {pd.Timestamp(t): i for i, t in enumerate(ts_arr)}
    gorg_ws_nwp = df["ws10_kn_GORGONA"].values.astype(float) if "ws10_kn_GORGONA" in df.columns else np.full(n, np.nan)
    gorg_u_nwp = df["gorg_u"].values.astype(float) if "gorg_u" in df.columns else np.full(n, np.nan)
    gorg_v_nwp = df["gorg_v"].values.astype(float) if "gorg_v" in df.columns else np.full(n, np.nan)
    anc_wd = df["anchor_wd"].values.astype(float)

    for i in range(n):
        t = pd.Timestamp(ts_arr[i])
        if mode == "checkpoint":
            if cutoff_h is None:
                continue
            cut_min = int(round(cutoff_h * 60))
            t_cut = pd.Timestamp(t.strftime("%Y-%m-%d")) + pd.Timedelta(minutes=cut_min)
            dt_h = (t - t_cut).total_seconds() / 3600.0
            if dt_h < -1e-6:
                # Per ore passate rispetto al checkpoint, lead=0 (o osservato)
                continue
        else:
            assert lead_h_fixed is not None
            t_cut = t - pd.Timedelta(hours=int(lead_h_fixed))
            dt_h = float(lead_h_fixed)

        lead[i] = dt_h
        srec = sent_lookup.get(t_cut)
        if srec is None:
            continue

        # Trova prior(t_cut): se t_cut è mezz'ora (es. 08:30), interpola tra 08:00 e 09:00
        t_fl = t_cut.floor("h")
        t_ce = t_cut.ceil("h")
        idx_fl = ts_to_idx.get(t_fl)
        idx_ce = ts_to_idx.get(t_ce)
        if idx_fl is None:
            continue
        if idx_ce is None or idx_ce == idx_fl:
            alpha = 0.0
            idx_ce = idx_fl
        else:
            alpha = (t_cut - t_fl).total_seconds() / 3600.0

        p_ws_c = (1.0 - alpha) * prior_ws[idx_fl] + alpha * prior_ws[idx_ce]
        p_u_c = (1.0 - alpha) * prior_u[idx_fl] + alpha * prior_u[idx_ce]
        p_v_c = (1.0 - alpha) * prior_v[idx_fl] + alpha * prior_v[idx_ce]
        p_gsp_c = (1.0 - alpha) * prior_gsp[idx_fl] + alpha * prior_gsp[idx_ce]
        g_ws_c = (1.0 - alpha) * gorg_ws_nwp[idx_fl] + alpha * gorg_ws_nwp[idx_ce]
        g_u_c = (1.0 - alpha) * gorg_u_nwp[idx_fl] + alpha * gorg_u_nwp[idx_ce]
        g_v_c = (1.0 - alpha) * gorg_v_nwp[idx_fl] + alpha * gorg_v_nwp[idx_ce]

        obs_ws = srec.get("obs_vada_ws_1h", np.nan)
        obs_wg = srec.get("obs_vada_wg_1h", np.nan)
        obs_u = srec.get("obs_vada_u_1h", np.nan)
        obs_v = srec.get("obs_vada_v_1h", np.nan)
        if np.isfinite(obs_ws) and np.isfinite(p_ws_c):
            iv_ws[i] = float(np.clip(obs_ws - p_ws_c, -18.0, 18.0))
        if np.isfinite(obs_u) and np.isfinite(p_u_c):
            iv_u[i] = float(np.clip(obs_u - p_u_c, -20.0, 20.0))
        if np.isfinite(obs_v) and np.isfinite(p_v_c):
            iv_v[i] = float(np.clip(obs_v - p_v_c, -20.0, 20.0))
        if np.isfinite(obs_wg) and np.isfinite(obs_ws) and np.isfinite(p_gsp_c):
            iv_gsp[i] = float(np.clip(max(0.0, obs_wg - obs_ws) - p_gsp_c, -15.0, 15.0))

        obs_g_ws = srec.get("obs_gorg_ws_1h", np.nan)
        obs_g_u = srec.get("obs_gorg_u_1h", np.nan)
        obs_g_v = srec.get("obs_gorg_v_1h", np.nan)
        if np.isfinite(obs_g_ws) and np.isfinite(g_ws_c):
            ig_ws[i] = float(np.clip(obs_g_ws - g_ws_c, -20.0, 20.0))
        if np.isfinite(obs_g_u) and np.isfinite(g_u_c):
            ig_u[i] = float(np.clip(obs_g_u - g_u_c, -22.0, 22.0))
        if np.isfinite(obs_g_v) and np.isfinite(g_v_c):
            ig_v[i] = float(np.clip(obs_g_v - g_v_c, -22.0, 22.0))

        # Flag di attraversamento wind-shift frontale tra t_cut e t
        wd_c = anc_wd[idx_fl]
        wd_t = anc_wd[i]
        if np.isfinite(wd_c) and np.isfinite(wd_t):
            d_ang = abs((wd_t - wd_c + 180.0) % 360.0 - 180.0)
            sflag[i] = float(np.clip((d_ang - 30.0) / 45.0, 0.0, 1.0))

    return {
        "iv_ws": iv_ws, "iv_u": iv_u, "iv_v": iv_v, "iv_gsp": iv_gsp,
        "ig_ws": ig_ws, "ig_u": ig_u, "ig_v": ig_v,
        "lead_h": lead, "shift_flag": sflag,
    }


# ---------------------------------------------------------------------------
# 4. Training Pipeline Strettamente su 2025 (CV Cronologica Bimestrale OOF)
# ---------------------------------------------------------------------------
def train_r2_wind_specialist(
    df_all: pd.DataFrame,
    sentinels_df: pd.DataFrame,
    save_path: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Addestra e calibra lo Specialista Vento R2 esclusivamente sui dati 2025
    tramite CV cronologica a 6 blocchi bimestrali. Zero uso di dati 2026!
    """
    feats = r2f.get_available_stage_a_features(df_all)
    df25 = df_all[(df_all["year"] == 2025) & df_all["ws_obs_mean"].notna()].copy().reset_index(drop=True)
    sw25 = compute_training_weights_2025(df25)

    X25 = df25[feats].values.astype(float)
    y_ws = df25["ws_obs_mean"].values.astype(float)
    anc_ws = df25["anchor_ws"].values.astype(float)
    y_ws_res = y_ws - anc_ws

    y_u = df25["u_obs"].values.astype(float)
    y_v = df25["v_obs"].values.astype(float)
    anc_u = df25["anchor_u"].values.astype(float)
    anc_v = df25["anchor_v"].values.astype(float)
    y_u_res = y_u - anc_u
    y_v_res = y_v - anc_v

    y_gsp = df25["gsp_obs"].values.astype(float)
    anc_gsp = df25["anchor_gsp"].values.astype(float)
    y_gsp_res = y_gsp - anc_gsp

    # 1. OOF CV cronologica a 6 blocchi bimestrali su 2025
    oof_ws_l1 = np.full(len(df25), np.nan)
    oof_ws_l2 = np.full(len(df25), np.nan)
    oof_u = np.full(len(df25), np.nan)
    oof_v = np.full(len(df25), np.nan)
    oof_gsp = np.full(len(df25), np.nan)

    for m1, m2 in cfg.OOF_CV_2025_FOLDS:
        val_m = df25["month"].isin([m1, m2]).values
        tr_m = ~val_m

        # WS L1 & L2
        ok_ws = tr_m & np.isfinite(y_ws_res)
        m_l1 = HistGradientBoostingRegressor(**cfg.HGBR_WS_L1_PARAMS)
        m_l1.fit(X25[ok_ws], y_ws_res[ok_ws], sample_weight=sw25[ok_ws])
        oof_ws_l1[val_m] = np.clip(anc_ws[val_m] + m_l1.predict(X25[val_m]), 0.0, 60.0)

        m_l2 = HistGradientBoostingRegressor(**cfg.HGBR_WS_L2_PARAMS)
        m_l2.fit(X25[ok_ws], y_ws_res[ok_ws], sample_weight=sw25[ok_ws])
        oof_ws_l2[val_m] = np.clip(anc_ws[val_m] + m_l2.predict(X25[val_m]), 0.0, 60.0)

        # Direction vector residuals (u, v)
        ok_uv = tr_m & np.isfinite(y_u_res) & np.isfinite(y_v_res)
        m_u = HistGradientBoostingRegressor(**cfg.HGBR_UV_PARAMS)
        m_u.fit(X25[ok_uv], y_u_res[ok_uv], sample_weight=sw25[ok_uv])
        oof_u[val_m] = anc_u[val_m] + m_u.predict(X25[val_m])

        m_v = HistGradientBoostingRegressor(**cfg.HGBR_UV_PARAMS)
        m_v.fit(X25[ok_uv], y_v_res[ok_uv], sample_weight=sw25[ok_uv])
        oof_v[val_m] = anc_v[val_m] + m_v.predict(X25[val_m])

        # Gust spread residual
        ok_g = tr_m & np.isfinite(y_gsp_res)
        m_g = HistGradientBoostingRegressor(**cfg.HGBR_GUST_PARAMS)
        m_g.fit(X25[ok_g], y_gsp_res[ok_g], sample_weight=sw25[ok_g])
        oof_gsp[val_m] = np.clip(anc_gsp[val_m] + m_g.predict(X25[val_m]), cfg.GUST_MIN_SPREAD_KN, 35.0)

    # 2. Ottimizza peso blend L1/L2 + debias scalare su 2025 OOF R2 diurno
    r2_day_m = (df25["regime"] == "R2").values & df25["hour"].isin(cfg.DAYTIME_HOURS).values
    best_alpha, best_mae = 0.5, 1e9
    for a in np.linspace(0.0, 1.0, 21):
        p = a * oof_ws_l1[r2_day_m] + (1.0 - a) * oof_ws_l2[r2_day_m]
        mae = float(np.nanmean(np.abs(p - y_ws[r2_day_m])))
        if mae < best_mae:
            best_mae = mae
            best_alpha = float(a)

    oof_ws = best_alpha * oof_ws_l1 + (1.0 - best_alpha) * oof_ws_l2
    ws_bias_corr = float(np.nanmedian(y_ws[r2_day_m] - oof_ws[r2_day_m]))
    ws_bias_corr = float(np.clip(ws_bias_corr, -1.0, 1.0))
    oof_ws = np.clip(oof_ws + ws_bias_corr, 0.0, 60.0)
    _, oof_wd = r2f.uv_to_ws_wd(oof_u, oof_v)
    oof_wg = oof_ws + oof_gsp

    # 3. Fit Physics-Informed Kalman Innovation Propagator su 2025 OOF R2 (+ adiacenti)
    sent_lookup = _build_sentinel_lookup(sentinels_df)
    kal_mask = (df25["regime"] == "R2").values & df25["hour"].isin(cfg.DAYTIME_HOURS).values

    # Raccogli pool multi-lead (+1h, +2h, +3h + T_0830 checkpoint) su 2025 OOF
    kal_ws_list, kal_u_list, kal_v_list, kal_gsp_list = [], [], [], []
    kal_yws, kal_yu, kal_yv, kal_ygsp = [], [], [], []
    kal_iv_ws, kal_iv_u, kal_iv_v, kal_iv_gsp = [], [], [], []
    kal_ig_ws, kal_ig_u, kal_ig_v = [], [], []
    kal_lead, kal_sf, kal_w = [], [], []

    for mode, ch, lh, w_m in [
        ("rolling", None, 1, 1.0),
        ("rolling", None, 2, 1.0),
        ("rolling", None, 3, 1.0),
        ("checkpoint", 8.5, None, 0.8),
    ]:
        inn = _extract_causal_innovations_for_df(
            df25, oof_ws, oof_u, oof_v, oof_gsp, sent_lookup, mode=mode, cutoff_h=ch, lead_h_fixed=lh
        )
        m = kal_mask & np.isfinite(inn["lead_h"])
        kal_ws_list.append(oof_ws[m])
        kal_u_list.append(oof_u[m])
        kal_v_list.append(oof_v[m])
        kal_gsp_list.append(oof_gsp[m])
        kal_yws.append(y_ws[m])
        kal_yu.append(y_u[m])
        kal_yv.append(y_v[m])
        kal_ygsp.append(y_gsp[m])
        kal_iv_ws.append(inn["iv_ws"][m])
        kal_iv_u.append(inn["iv_u"][m])
        kal_iv_v.append(inn["iv_v"][m])
        kal_iv_gsp.append(inn["iv_gsp"][m])
        kal_ig_ws.append(inn["ig_ws"][m])
        kal_ig_u.append(inn["ig_u"][m])
        kal_ig_v.append(inn["ig_v"][m])
        kal_lead.append(inn["lead_h"][m])
        kal_sf.append(inn["shift_flag"][m])
        kal_w.append(np.full(int(m.sum()), w_m, dtype=float))

    cat = lambda lst: np.concatenate(lst)
    kal_params_ws = _fit_kalman_1d_dual(
        cat(kal_ws_list), cat(kal_yws), cat(kal_iv_ws), cat(kal_ig_ws), cat(kal_lead), cat(kal_w), cat(kal_sf)
    )
    kal_params_u = _fit_kalman_1d_dual(
        cat(kal_u_list), cat(kal_yu), cat(kal_iv_u), cat(kal_ig_u), cat(kal_lead), cat(kal_w), cat(kal_sf)
    )
    kal_params_v = _fit_kalman_1d_dual(
        cat(kal_v_list), cat(kal_yv), cat(kal_iv_v), cat(kal_ig_v), cat(kal_lead), cat(kal_w), cat(kal_sf)
    )
    kal_params_gsp = _fit_kalman_1d_dual(
        cat(kal_gsp_list), cat(kal_ygsp), cat(kal_iv_gsp), np.zeros_like(cat(kal_ig_ws)), cat(kal_lead), cat(kal_w), cat(kal_sf)
    )

    # 4. Calibrazione Bande Split-Conformal (Synoptic, Checkpoint T_0830, Nowcast +1h..+3h) su 2025 OOF R2
    sp25 = df25["nwp_ws_spread"].values.astype(float)
    pr25 = df25["precip_nwmed_3h_roll"].values.astype(float) if "precip_nwmed_3h_roll" in df25.columns else np.zeros(len(df25))

    conf_syn = fit_heteroscedastic_conformal(
        y_ws[r2_day_m], oof_ws[r2_day_m], oof_ws[r2_day_m], sp25[r2_day_m], pr25[r2_day_m], np.full(int(r2_day_m.sum()), 12.0)
    )

    inn_0830 = _extract_causal_innovations_for_df(
        df25, oof_ws, oof_u, oof_v, oof_gsp, sent_lookup, mode="checkpoint", cutoff_h=8.5
    )
    oof_ws_0830 = np.clip(
        _apply_kalman_1d_dual(oof_ws, inn_0830["iv_ws"], inn_0830["ig_ws"], inn_0830["lead_h"], kal_params_ws, inn_0830["shift_flag"]),
        0.0, 60.0,
    )
    m_cp = r2_day_m & (df25["hour"].values >= 8)
    ld_cp = np.where(np.isfinite(inn_0830["lead_h"][m_cp]), inn_0830["lead_h"][m_cp], 6.0)
    conf_cp = fit_heteroscedastic_conformal(
        y_ws[m_cp], oof_ws_0830[m_cp], oof_ws_0830[m_cp], sp25[m_cp], pr25[m_cp], ld_cp
    )

    # Nowcast conformal su +1h/+2h/+3h
    nc_y, nc_p, nc_sp, nc_pr, nc_ld = [], [], [], [], []
    for lh in cfg.NOWCAST_HORIZONS_H:
        inn_nc = _extract_causal_innovations_for_df(
            df25, oof_ws, oof_u, oof_v, oof_gsp, sent_lookup, mode="rolling", lead_h_fixed=lh
        )
        p_nc = np.clip(
            _apply_kalman_1d_dual(oof_ws, inn_nc["iv_ws"], inn_nc["ig_ws"], inn_nc["lead_h"], kal_params_ws, inn_nc["shift_flag"]),
            0.0, 60.0,
        )
        nc_y.append(y_ws[r2_day_m])
        nc_p.append(p_nc[r2_day_m])
        nc_sp.append(sp25[r2_day_m])
        nc_pr.append(pr25[r2_day_m])
        nc_ld.append(np.full(int(r2_day_m.sum()), float(lh)))
    conf_nc = fit_heteroscedastic_conformal(cat(nc_y), cat(nc_p), cat(nc_p), cat(nc_sp), cat(nc_pr), cat(nc_ld))

    # 5. Fit finale sull'intero 2025 (ancora 0 dati 2026!)
    ok_ws_all = np.isfinite(y_ws_res)
    m_ws_l1 = HistGradientBoostingRegressor(**cfg.HGBR_WS_L1_PARAMS).fit(X25[ok_ws_all], y_ws_res[ok_ws_all], sample_weight=sw25[ok_ws_all])
    m_ws_l2 = HistGradientBoostingRegressor(**cfg.HGBR_WS_L2_PARAMS).fit(X25[ok_ws_all], y_ws_res[ok_ws_all], sample_weight=sw25[ok_ws_all])
    ok_uv_all = np.isfinite(y_u_res) & np.isfinite(y_v_res)
    m_u_fin = HistGradientBoostingRegressor(**cfg.HGBR_UV_PARAMS).fit(X25[ok_uv_all], y_u_res[ok_uv_all], sample_weight=sw25[ok_uv_all])
    m_v_fin = HistGradientBoostingRegressor(**cfg.HGBR_UV_PARAMS).fit(X25[ok_uv_all], y_v_res[ok_uv_all], sample_weight=sw25[ok_uv_all])
    ok_g_all = np.isfinite(y_gsp_res)
    m_gsp_fin = HistGradientBoostingRegressor(**cfg.HGBR_GUST_PARAMS).fit(X25[ok_g_all], y_gsp_res[ok_g_all], sample_weight=sw25[ok_g_all])

    artifact: dict[str, Any] = {
        "version": "specialist_r2_front_wind_v1.0",
        "trained_on": "2025-01-01..2025-12-31 (strictly walk-forward, 0 rows from 2026)",
        "timezone": cfg.TZ_SOLARE_STR,
        "features": feats,
        "anchor_weights": dict(cfg.ANCHOR_WEIGHTS),
        "iconeu_ws_scale": cfg.ICONEU_WS_SCALE,
        "iconeu_wg_scale": cfg.ICONEU_WG_SCALE,
        "gust_min_spread_kn": cfg.GUST_MIN_SPREAD_KN,
        "ws_alpha_l1": round(best_alpha, 4),
        "ws_bias_corr": round(ws_bias_corr, 4),
        "model_ws_l1": m_ws_l1,
        "model_ws_l2": m_ws_l2,
        "model_u_res": m_u_fin,
        "model_v_res": m_v_fin,
        "model_gsp_res": m_gsp_fin,
        "kalman_ws": kal_params_ws,
        "kalman_u": kal_params_u,
        "kalman_v": kal_params_v,
        "kalman_gsp": kal_params_gsp,
        "conformal_synoptic": conf_syn,
        "conformal_checkpoint": conf_cp,
        "conformal_nowcast": conf_nc,
    }

    oof_diag = {
        "n_r2_day_2025": int(r2_day_m.sum()),
        "oof_ar25_mae": round(float(np.nanmean(np.abs(df25.loc[r2_day_m, "ar25_ws"] - y_ws[r2_day_m]))), 3),
        "oof_anchor_mae": round(float(np.nanmean(np.abs(anc_ws[r2_day_m] - y_ws[r2_day_m]))), 3),
        "oof_stageA_ws_mae": round(float(np.nanmean(np.abs(oof_ws[r2_day_m] - y_ws[r2_day_m]))), 3),
        "oof_stageA_wd_mae": round(float(np.nanmean(r2f.circular_abs_diff_deg(oof_wd[r2_day_m], df25.loc[r2_day_m, "wd_obs_vec"].values))), 1),
        "oof_stageA_wg_mae": round(float(np.nanmean(np.abs(oof_wg[r2_day_m] - df25.loc[r2_day_m, "wg_obs_max"].values))), 3),
        "oof_T0830_ws_mae": round(float(np.nanmean(np.abs(oof_ws_0830[r2_day_m] - y_ws[r2_day_m]))), 3),
        "ws_alpha_l1": round(best_alpha, 4),
        "ws_bias_corr": round(ws_bias_corr, 4),
        "kalman_ws": kal_params_ws,
        "kalman_u": kal_params_u,
        "kalman_v": kal_params_v,
        "kalman_gsp": kal_params_gsp,
    }

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        joblib.dump(artifact, save_path, compress=3)

    return artifact, oof_diag


# ---------------------------------------------------------------------------
# 5. Classe Runtime `R2FrontWindSpecialist` (con Hook Live Time-Warping T04)
# ---------------------------------------------------------------------------
class R2FrontWindSpecialist:
    """
    Runtime compatto dello Specialista Vento R2 (compatibile Cloud Run 1Gi):
      - `predict_stage_a(df)`: previsione sinottica `T_2200` / outage sensori.
      - `predict_causal(df, sent_lookup, mode, cutoff_h, lead_h)`: Stage B causale.
      - `predict_with_t04_warping(df_day, t04_coupling_res, ...)`: combina i
        residui calibrati R2 con lo shift temporale `Δt_m` e i `trust_weight_m`
        stimati live da Radar+Sat (`T04`).
    """

    def __init__(self, artifact: dict[str, Any]):
        self.art = artifact
        self.feats = artifact["features"]

    @classmethod
    def load(cls, path: str) -> "R2FrontWindSpecialist":
        return cls(joblib.load(path))

    def predict_stage_a(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        X = df[self.feats].values.astype(float)
        anc_ws = df["anchor_ws"].values.astype(float)
        anc_u = df["anchor_u"].values.astype(float)
        anc_v = df["anchor_v"].values.astype(float)
        anc_gsp = df["anchor_gsp"].values.astype(float)

        a1 = float(self.art["ws_alpha_l1"])
        b_corr = float(self.art["ws_bias_corr"])
        r1 = self.art["model_ws_l1"].predict(X)
        r2 = self.art["model_ws_l2"].predict(X)
        ws = np.clip(anc_ws + a1 * r1 + (1.0 - a1) * r2 + b_corr, 0.0, 60.0)

        u = anc_u + self.art["model_u_res"].predict(X)
        v = anc_v + self.art["model_v_res"].predict(X)
        _, wd = r2f.uv_to_ws_wd(u, v)

        gsp = np.clip(anc_gsp + self.art["model_gsp_res"].predict(X), float(self.art["gust_min_spread_kn"]), 35.0)
        wg = ws + gsp

        sp = df["nwp_ws_spread"].values.astype(float) if "nwp_ws_spread" in df.columns else np.full(len(df), 2.0)
        pr = df["precip_nwmed_3h_roll"].values.astype(float) if "precip_nwmed_3h_roll" in df.columns else np.zeros(len(df))
        hw50, hw80 = apply_heteroscedastic_conformal(ws, sp, pr, np.full(len(df), 12.0), self.art["conformal_synoptic"])

        return {
            "ws_kn": ws, "u_kn": u, "v_kn": v, "wd_deg": wd,
            "gsp_kn": gsp, "wg_kn": wg, "hw50_kn": hw50, "hw80_kn": hw80,
        }

    def predict_causal(
        self,
        df: pd.DataFrame,
        sent_lookup: dict[pd.Timestamp, dict[str, float]] | None,
        mode: str = "checkpoint",
        cutoff_h: float | None = 8.5,
        lead_h_fixed: int | None = None,
    ) -> dict[str, np.ndarray]:
        base = self.predict_stage_a(df)
        if not sent_lookup or (mode == "checkpoint" and cutoff_h is None):
            return base

        inn = _extract_causal_innovations_for_df(
            df, base["ws_kn"], base["u_kn"], base["v_kn"], base["gsp_kn"],
            sent_lookup, mode=mode, cutoff_h=cutoff_h, lead_h_fixed=lead_h_fixed,
        )
        ws = np.clip(
            _apply_kalman_1d_dual(base["ws_kn"], inn["iv_ws"], inn["ig_ws"], inn["lead_h"], self.art["kalman_ws"], inn["shift_flag"]),
            0.0, 60.0,
        )
        u = _apply_kalman_1d_dual(base["u_kn"], inn["iv_u"], inn["ig_u"], inn["lead_h"], self.art["kalman_u"], inn["shift_flag"])
        v = _apply_kalman_1d_dual(base["v_kn"], inn["iv_v"], inn["ig_v"], inn["lead_h"], self.art["kalman_v"], inn["shift_flag"])
        _, wd = r2f.uv_to_ws_wd(u, v)

        gsp = np.clip(
            _apply_kalman_1d_dual(base["gsp_kn"], inn["iv_gsp"], np.zeros_like(inn["ig_ws"]), inn["lead_h"], self.art["kalman_gsp"], inn["shift_flag"]),
            float(self.art["gust_min_spread_kn"]), 35.0,
        )
        wg = ws + gsp

        sp = df["nwp_ws_spread"].values.astype(float) if "nwp_ws_spread" in df.columns else np.full(len(df), 2.0)
        pr = df["precip_nwmed_3h_roll"].values.astype(float) if "precip_nwmed_3h_roll" in df.columns else np.zeros(len(df))
        ld_eff = np.where(np.isfinite(inn["lead_h"]), inn["lead_h"], 6.0)
        conf_key = "conformal_nowcast" if mode == "rolling" else "conformal_checkpoint"
        hw50, hw80 = apply_heteroscedastic_conformal(ws, sp, pr, ld_eff, self.art[conf_key])

        return {
            "ws_kn": ws, "u_kn": u, "v_kn": v, "wd_deg": wd,
            "gsp_kn": gsp, "wg_kn": wg, "hw50_kn": hw50, "hw80_kn": hw80,
        }

    def predict_with_t04_warping(
        self,
        df_day: pd.DataFrame,
        t04_coupling_res: dict[str, Any] | None,
        sent_lookup: dict[pd.Timestamp, dict[str, float]] | None = None,
        cutoff_h: float | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Combina lo Specialista Vento R2 con il phase-shift temporale live `Δt_m`
        e i `trust_weight_m` prodotti da T04 (`run_front_nwp_coupling`).
        Se `t04_coupling_res` è None o `coupling_active=False`, restituisce in modo
        strettamente neutro la previsione standard dello Specialista R2.
        """
        if not t04_coupling_res or not t04_coupling_res.get("meta", {}).get("coupling_active", False):
            return self.predict_causal(df_day, sent_lookup, mode="checkpoint", cutoff_h=cutoff_h)

        d_warp = df_day.copy().reset_index(drop=True)
        hrs = d_warp["hour"].values.astype(float)
        mods = t04_coupling_res.get("models", {})
        max_dt = float(cfg.T04_WARP_PARAMS["max_abs_dt_min"])
        damp = float(cfg.T04_WARP_PARAMS["dt_damping"])

        def _shift_series(vals: np.ndarray, dt_min: float) -> np.ndarray:
            dt_h = float(np.clip(dt_min * damp, -max_dt, max_dt)) / 60.0
            ok = np.isfinite(vals)
            if ok.sum() < 2 or abs(dt_h) < 1e-3:
                return vals
            return np.interp(hrs + dt_h, hrs[ok], vals[ok])

        # Shifta ciascun modello locale (AR25, ICON-2I, ICON-EU) di +dt_m
        mapping = [
            ("ar25", "arome_25"),
            ("icon2i", "icon_2i"),
            ("iconeu", "icon_eu"),
        ]
        t04_w_raw = {}
        for pref, t04_k in mapping:
            if t04_k not in mods:
                continue
            dt_m = float(mods[t04_k].get("dt_min", 0.0))
            t04_w_raw[pref] = max(0.05, float(mods[t04_k].get("trust_weight", 0.25)))
            for col in (f"{pref}_ws", f"{pref}_u", f"{pref}_v", f"{pref}_wg"):
                if col in d_warp.columns:
                    d_warp[col] = _shift_series(d_warp[col].values.astype(float), dt_m)
            if f"{pref}_u" in d_warp.columns and f"{pref}_v" in d_warp.columns:
                _, wd_s = r2f.uv_to_ws_wd(d_warp[f"{pref}_u"].values, d_warp[f"{pref}_v"].values)
                d_warp[f"{pref}_wd"] = wd_s
            if f"{pref}_wg" in d_warp.columns and f"{pref}_ws" in d_warp.columns:
                d_warp[f"{pref}_gsp"] = np.maximum(0.0, d_warp[f"{pref}_wg"].values - d_warp[f"{pref}_ws"].values)

        # Ricalcola l'ancora fisica Multi-NWP combinando i pesi fisici base con trust_weight_m di T04
        w_eff = {}
        for pref, base_w in cfg.ANCHOR_WEIGHTS.items():
            w_eff[pref] = base_w * t04_w_raw.get(pref, 0.25)
        tot_w = sum(w_eff.values())
        if tot_w > 0:
            w_eff = {k: v / tot_w for k, v in w_eff.items()}
        else:
            w_eff = dict(cfg.ANCHOR_WEIGHTS)

        anc = r2f.compute_multi_nwp_anchor(
            d_warp["ar25_ws"].values, d_warp["ar25_wd"].values, d_warp["ar25_wg"].values,
            d_warp["icon2i_ws"].values, d_warp["icon2i_wd"].values, d_warp["icon2i_wg"].values,
            d_warp["iconeu_ws"].values, d_warp["iconeu_wd"].values, d_warp["iconeu_wg"].values,
            weights_override=w_eff,
        )
        for k, v in anc.items():
            d_warp[k] = v

        return self.predict_causal(d_warp, sent_lookup, mode="checkpoint", cutoff_h=cutoff_h)

"""
Specialista R5 (Grecale / Tramontana Sinottica, N-NE-E) — Modello Causale & Conformal (T07)
===========================================================================================
Architettura compatta a 2 stadi + 2 rami causali (`scikit-learn` HistGradientBoosting + `joblib`,
budget Cloud Run `1Gi`, zero nuove dipendenze):

  - Stage A (`synoptic_r5`, 0 obs, noto a `T_2200` e fallback outage):
      Corregge i forti bias negativi degli NWP grezzi su Grecale/Tramontana (-2.2..-4.8 kn)
      sfruttando la fisica specifica R5: gradiente trans-appenninico (`dP_padana_tir`,
      `dP_bologna_vada`, `sqrt_dP`), aria fredda 850 hPa (`t850_anom`, `dT_land_sea < 0`,
      `dT850_bologna_vada`), flusso 925/850 hPa, shear verticale e consenso multi-modello NWP.
      * Vento medio (`ws_kn`): residuale sull'ancora multi-modello `nwp_ws_mean`
        (estrapola fisicamente su eventi estremi di caduta appenninica > 25 kn).
      * Direzione circolare (`wd_deg`): residuale vettoriale `(du, dv)` rispetto a
        `(nwp_u_mean, nwp_v_mean)` -> zero discontinuita sul taglio 360/0 deg (Tramontana).
      * Raffiche & Gust Spread (`wg_kn`, `gust_spread_kn`): predice il residuale del gust spread
        e impone `wg = ws + max(0.3, gust_spread)` (monotonicita fisica `wg >= ws >= 0`).

  - Stage B1 (`morning_r5`, checkpoint fissi `T_0700`, `T_0830`, `T_1100`):
      Corregge lo Stage A usando le **innovazioni live dello Stage A stesso** al cut-off
      (`obs_vada - syn_pred_at_cutoff`) + sentinelle causali (Vada 3950, CFR Quercianella 244m,
      CFR Cecina, CFR Gorgona) con decadimento regolare in funzione di `obs_lead_hours`
      (nessuna duplicazione delle 32 feature sinottiche statiche -> zero overfitting!).

  - Stage B2 (`live_nowcast_r5`, rolling causale `+0.5h .. +3.0h`):
      Nowcaster dedicato a breve termine che aggiorna vento medio, vettore direzionale `(u, v)`
      e gust spread a partire dalle innovazioni reali di Vada + Quercianella 244m (`dT_querc_cec`,
      flusso collinare sopravvento) + Cecina + Gorgona, strettamente causale (`t_obs < target_hour`).

  - Bande Split-Conformal Eteroscedastiche (`50%` e `80%`):
      Calibrate rigorosamente sui soli residui OOF cronologici del 2025 (6 blocchi bimestrali),
      separate per orizzonte (`synoptic`, `morning`, `live_1h`) e per target (`ws`, `wg`, `gspread`).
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
from sklearn.ensemble import HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODULE_DIR)

import r5_config as r5cfg
import data_pipeline as dp


STAGE_A_PRIOR_COLS = [
    "syn_ws_pred",
    "syn_u_pred",
    "syn_v_pred",
    "syn_gspread_pred",
    "syn_wg_pred",
]

# Compact, physically focused causal feature set for Stage B1 (morning) & Stage B2 (live nowcast).
# Deliberately excludes redundant static synoptic features already absorbed into Stage A!
CAUSAL_STAGE_B_FEATURES = [
    # Stage A target-hour prior + horizon geometry
    "syn_ws_pred", "syn_u_pred", "syn_v_pred", "syn_gspread_pred",
    "hour", "obs_lead_hours", "nwp_ws_std",
    "dP_padana_tir", "ne925_vada", "dT_land_sea", "is_thermal_day_num",
    # Direct Stage A causal innovations at cutoff/snapshot time (Obs - Stage A at cutoff!)
    "innov_syn_ws", "innov_syn_u", "innov_syn_v", "innov_syn_gspread",
    "syn_ws_delta_from_cut",  # syn_ws_pred(target) - syn_ws_pred(cutoff)
    # Vada LaMMA 3950 strictly causal trailing obs
    "obs_vada_ws_1h", "obs_vada_ws_3h", "obs_vada_ws_std_3h",
    "obs_vada_wg_1h", "obs_vada_gspread_1h", "obs_vada_gspread_3h", "obs_vada_gratio_1h",
    "obs_vada_u_1h", "obs_vada_v_1h", "obs_vada_ne_1h", "obs_vada_n_1h", "obs_vada_e_1h",
    "obs_vada_dws_1h", "obs_vada_dws_3h",
    "obs_vada_dp3h", "obs_vada_dp6h", "obs_vada_rh_1h", "obs_vada_csi_1h",
    # CFR Quercianella 244m (Colline Livornesi N — upwind hill sentinel & vertical lapse)
    "obs_querc_ws_1h", "obs_querc_u_1h", "obs_querc_v_1h", "obs_querc_ne_1h", "obs_querc_n_1h",
    "obs_dT_querc_cec_1h", "obs_dT_querc_gorg_1h", "obs_ws_diff_querc_vada_1h",
    # CFR Cecina & CFR Gorgona
    "obs_cec_ws_1h", "obs_cec_ne_1h", "obs_dT_cec_gorg_1h",
    "obs_gorg_ws_1h", "obs_gorg_ne_1h", "obs_ws_diff_gorg_vada_1h",
]


def _select_2025_training_pool(df25: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Build the 2025 R5 training pool with explicit sample weights (GEMINI.md Regola 4):
      - Core R5 windows/hours: weight 1.35 in autumn-winter, 1.00 in spring-summer.
      - Support boundary hours (N-NE-E observed wind or prior_P_R5 >= 0.20, non-R5): weight 0.35.
    """
    base = df25[(df25["obs_n15"] >= 3) & df25["ws_obs_mean"].notna() & df25["wd_obs_vec"].notna()].copy()
    is_r5_core = (base["regime"] == "R5") | (base["regime_1h_smooth"] == "R5")
    is_ne_dir = dp.is_r5_direction(base["wd_obs_vec"].values)
    is_r5_prior = base["prior_P_R5"].fillna(0.0) >= 0.20
    is_support = (~is_r5_core) & (is_ne_dir | is_r5_prior)

    pool = base[is_r5_core | is_support].copy().reset_index(drop=True)
    is_core_p = ((pool["regime"] == "R5") | (pool["regime_1h_smooth"] == "R5")).values
    is_aut_inv = pool["month"].isin(r5cfg.AUTUMN_WINTER_MONTHS).values
    is_day = pool["hour"].between(6, 20).values

    w = np.where(
        is_core_p & is_aut_inv,
        r5cfg.TRAINING_SAMPLE_WEIGHTS["r5_core_synoptic_aut_inv"],
        np.where(
            is_core_p,
            r5cfg.TRAINING_SAMPLE_WEIGHTS["r5_core_spring_summer"],
            r5cfg.TRAINING_SAMPLE_WEIGHTS["r5_boundary_support"],
        ),
    )
    w = w * np.where(is_day, 1.15, 0.70)
    return pool, w


def _make_iconeu_only_dropout_copy(df: pd.DataFrame, weights: np.ndarray, scale: float = 0.20) -> tuple[pd.DataFrame, np.ndarray]:
    """Create a lightweight AR25/ICON-2I dropout copy so Stage A degrades gracefully to ICON-EU only."""
    drop = df.copy()
    mask_cols = [
        "ws_ar25", "u_ar25", "v_ar25", "ne_ar25", "n_ar25", "e_ar25",
        "wg_ar25", "gspread_ar25", "gratio_ar25",
        "ws_icon2i", "u_icon2i", "v_icon2i", "ne_icon2i", "wg_icon2i", "gspread_icon2i",
        "nwp_ws_ar25_minus_eu", "nwp_ws_ic2i_minus_ar25",
    ]
    for c in mask_cols:
        if c in drop.columns:
            drop[c] = np.nan
    drop["nwp_ws_mean"] = drop["ws10_vada_nwp"]
    drop["nwp_ws_std"] = 0.0
    drop["nwp_wg_mean"] = drop["wg10_vada_nwp"]
    drop["nwp_gspread_mean"] = drop["gspread_iconeu_vada"]
    drop["nwp_u_mean"] = drop["u10_vada_nwp"]
    drop["nwp_v_mean"] = drop["v10_vada_nwp"]
    drop["nwp_ne_mean"] = drop["ne10_vada_nwp"]
    return drop, weights * scale


def _fit_heteroscedastic_conformal(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scale_features: dict[str, np.ndarray],
    target_key: str,
) -> dict[str, Any]:
    """
    Fit an explicit positive linear heteroscedastic scale model on 2025 OOF absolute residuals
    and compute finite-sample Split-Conformal quantiles (50% and 80%) of `|y - y_hat| / sigma`.
    """
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = np.asarray(y_true, dtype=float)[valid]
    yp = np.asarray(y_pred, dtype=float)[valid]
    abs_err = np.abs(yt - yp)

    floor_v = float(r5cfg.CONFORMAL_SCALE_FLOOR[target_key])
    f_ws = np.nan_to_num(np.asarray(scale_features["ws_pred"], dtype=float)[valid], nan=8.0)
    f_std = np.nan_to_num(np.asarray(scale_features["nwp_ws_std"], dtype=float)[valid], nan=1.0)
    f_gsp = np.nan_to_num(np.asarray(scale_features["gspread_pred"], dtype=float)[valid], nan=4.0)

    X_s = np.column_stack([np.ones(len(yt)), np.clip(f_ws, 0.0, 40.0), np.clip(f_std, 0.0, 12.0), np.clip(f_gsp, 0.0, 20.0)])
    reg = np.diag([0.0, 50.0, 50.0, 50.0])
    coef = np.linalg.solve(X_s.T @ X_s + reg, X_s.T @ abs_err)
    coef[0] = max(floor_v * 0.5, float(coef[0]))
    coef[1:] = np.maximum(0.0, coef[1:])

    sigma = np.maximum(floor_v, X_s @ coef)
    scores = abs_err / sigma
    n = len(scores)
    q_map = {}
    for lvl in r5cfg.CONFORMAL_LEVELS:
        q_idx = min(1.0, np.ceil((n + 1) * lvl) / max(n, 1))
        q_map[f"q{int(round(lvl * 100))}"] = round(float(np.quantile(scores, q_idx)), 4)

    return {
        "target": target_key,
        "n_cal": int(n),
        "floor": floor_v,
        "scale_coef": [round(float(c), 5) for c in coef],
        **q_map,
    }


def apply_heteroscedastic_conformal(
    y_pred: np.ndarray,
    ws_pred: np.ndarray,
    nwp_ws_std: np.ndarray,
    gspread_pred: np.ndarray,
    cal: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(hw50, hw80)` heteroscedastic conformal half-widths in knots."""
    f_ws = np.nan_to_num(np.asarray(ws_pred, dtype=float), nan=8.0)
    f_std = np.nan_to_num(np.asarray(nwp_ws_std, dtype=float), nan=1.0)
    f_gsp = np.nan_to_num(np.asarray(gspread_pred, dtype=float), nan=4.0)
    coef = np.asarray(cal["scale_coef"], dtype=float)
    sigma = np.maximum(
        float(cal["floor"]),
        coef[0] + coef[1] * np.clip(f_ws, 0.0, 40.0) + coef[2] * np.clip(f_std, 0.0, 12.0) + coef[3] * np.clip(f_gsp, 0.0, 20.0),
    )
    return sigma * float(cal["q50"]), sigma * float(cal["q80"])


def _fit_stage_a_models(df_tr: pd.DataFrame, w_tr: np.ndarray, syn_feats: list[str]) -> dict[str, Any]:
    """Fit Stage A residual HGBR models for ws, (u, v), and gust_spread."""
    drop_df, drop_w = _make_iconeu_only_dropout_copy(df_tr, w_tr, scale=0.20)
    tr = pd.concat([df_tr, drop_df], ignore_index=True)
    wt = np.concatenate([w_tr, drop_w])

    X = tr[syn_feats]
    y_dws = (tr["ws_obs_mean"] - tr["nwp_ws_mean"]).values
    y_du = (tr["u_obs"] - tr["nwp_u_mean"]).values
    y_dv = (tr["v_obs"] - tr["nwp_v_mean"]).values

    m_ws = HistGradientBoostingRegressor(**r5cfg.HGBR_WS_PARAMS)
    m_ws.fit(X, y_dws, sample_weight=wt)

    m_u = HistGradientBoostingRegressor(**r5cfg.HGBR_UV_PARAMS)
    m_u.fit(X, y_du, sample_weight=wt)

    m_v = HistGradientBoostingRegressor(**r5cfg.HGBR_UV_PARAMS)
    m_v.fit(X, y_dv, sample_weight=wt)

    mg = tr["gspread_obs"].notna().values
    y_dgsp = (tr.loc[mg, "gspread_obs"] - tr.loc[mg, "nwp_gspread_mean"]).values
    m_gsp = HistGradientBoostingRegressor(**r5cfg.HGBR_GSPREAD_PARAMS)
    m_gsp.fit(X.loc[mg], y_dgsp, sample_weight=wt[mg])

    return {"m_ws": m_ws, "m_u": m_u, "m_v": m_v, "m_gsp": m_gsp}


def _predict_stage_a(models: dict[str, Any], df: pd.DataFrame, syn_feats: list[str]) -> dict[str, np.ndarray]:
    X = df[syn_feats]
    ws_p = np.clip(df["nwp_ws_mean"].values + models["m_ws"].predict(X), 0.0, 55.0)
    u_p = df["nwp_u_mean"].values + models["m_u"].predict(X)
    v_p = df["nwp_v_mean"].values + models["m_v"].predict(X)
    gsp_p = np.clip(df["nwp_gspread_mean"].values + models["m_gsp"].predict(X), 0.3, 30.0)
    wg_p = ws_p + gsp_p
    wd_p = dp.wind_dir_from_uv(u_p, v_p)
    return {
        "syn_ws_pred": ws_p,
        "syn_u_pred": u_p,
        "syn_v_pred": v_p,
        "syn_wd_pred": wd_p,
        "syn_gspread_pred": gsp_p,
        "syn_wg_pred": wg_p,
    }


def _attach_stage_a_innovations(
    df_with_obs: pd.DataFrame,
    stage_a_hourly_lookup: pd.DataFrame,
    cutoff_h: float | None = None,
    rolling_live: bool = False,
    lead_hours_live: float = 1.0,
) -> pd.DataFrame:
    """
    Compute strictly causal Stage A live innovations: `obs_vada(cutoff) - syn_pred(cutoff)`.
    This gives Stage B the EXACT current bias of Stage A right at the observation cutoff!
    """
    df = df_with_obs.copy()
    lu = stage_a_hourly_lookup[["time_solare", "date", "hour", "syn_ws_pred", "syn_u_pred", "syn_v_pred", "syn_gspread_pred"]].copy()

    if rolling_live:
        eff_lag = max(float(lead_hours_live), 0.5)
        df["_snap_hr"] = (pd.to_datetime(df["time_solare"]) - pd.to_timedelta(eff_lag, unit="h")).dt.floor("h")
        lu_s = lu[["time_solare", "syn_ws_pred", "syn_u_pred", "syn_v_pred", "syn_gspread_pred"]].drop_duplicates("time_solare").rename(
            columns={
                "time_solare": "_snap_hr",
                "syn_ws_pred": "_syn_ws_cut",
                "syn_u_pred": "_syn_u_cut",
                "syn_v_pred": "_syn_v_cut",
                "syn_gspread_pred": "_syn_gsp_cut",
            }
        )
        df = df.merge(lu_s, on="_snap_hr", how="left").drop(columns=["_snap_hr"])
    elif cutoff_h is not None:
        cut_hr = int(np.floor(float(cutoff_h)))
        lu_c = lu[lu["hour"] == cut_hr][["date", "syn_ws_pred", "syn_u_pred", "syn_v_pred", "syn_gspread_pred"]].drop_duplicates("date").rename(
            columns={
                "syn_ws_pred": "_syn_ws_cut",
                "syn_u_pred": "_syn_u_cut",
                "syn_v_pred": "_syn_v_cut",
                "syn_gspread_pred": "_syn_gsp_cut",
            }
        )
        df = df.merge(lu_c, on="date", how="left")
    else:
        df["_syn_ws_cut"] = np.nan
        df["_syn_u_cut"] = np.nan
        df["_syn_v_cut"] = np.nan
        df["_syn_gsp_cut"] = np.nan

    df["innov_syn_ws"] = df["obs_vada_ws_1h"] - df["_syn_ws_cut"]
    df["innov_syn_u"] = df["obs_vada_u_1h"] - df["_syn_u_cut"]
    df["innov_syn_v"] = df["obs_vada_v_1h"] - df["_syn_v_cut"]
    df["innov_syn_gspread"] = df["obs_vada_gspread_1h"] - df["_syn_gsp_cut"]
    df["syn_ws_delta_from_cut"] = df["syn_ws_pred"] - df["_syn_ws_cut"]
    return df.drop(columns=["_syn_ws_cut", "_syn_u_cut", "_syn_v_cut", "_syn_gsp_cut"])


def _fit_stage_b_branch(
    df_tr: pd.DataFrame,
    w_tr: np.ndarray,
    b_feats: list[str],
    branch_kind: str,
) -> dict[str, Any]:
    """Fit regularized residual HGBR models for Stage B1 (`morning`) or Stage B2 (`live`)."""
    if branch_kind == "morning":
        p_ws = {"loss": "absolute_error", "max_iter": 110, "max_depth": 3, "learning_rate": 0.03, "min_samples_leaf": 65, "l2_regularization": 15.0, "max_bins": 128, "random_state": 42}
        p_uv = {"loss": "squared_error",  "max_iter": 90,  "max_depth": 3, "learning_rate": 0.03, "min_samples_leaf": 65, "l2_regularization": 18.0, "max_bins": 128, "random_state": 42}
        p_gs = {"loss": "absolute_error", "max_iter": 90,  "max_depth": 3, "learning_rate": 0.03, "min_samples_leaf": 65, "l2_regularization": 15.0, "max_bins": 128, "random_state": 42}
    else:  # live_nowcast (+0.5h..+3h)
        p_ws = {"loss": "absolute_error", "max_iter": 160, "max_depth": 4, "learning_rate": 0.035, "min_samples_leaf": 45, "l2_regularization": 8.0, "max_bins": 128, "random_state": 42}
        p_uv = {"loss": "squared_error",  "max_iter": 140, "max_depth": 4, "learning_rate": 0.035, "min_samples_leaf": 45, "l2_regularization": 10.0, "max_bins": 128, "random_state": 42}
        p_gs = {"loss": "absolute_error", "max_iter": 130, "max_depth": 3, "learning_rate": 0.035, "min_samples_leaf": 45, "l2_regularization": 10.0, "max_bins": 128, "random_state": 42}

    X = df_tr[b_feats]
    y_dws = (df_tr["ws_obs_mean"] - df_tr["syn_ws_pred"]).values
    y_du = (df_tr["u_obs"] - df_tr["syn_u_pred"]).values
    y_dv = (df_tr["v_obs"] - df_tr["syn_v_pred"]).values

    m_ws = HistGradientBoostingRegressor(**p_ws).fit(X, y_dws, sample_weight=w_tr)
    m_u = HistGradientBoostingRegressor(**p_uv).fit(X, y_du, sample_weight=w_tr)
    m_v = HistGradientBoostingRegressor(**p_uv).fit(X, y_dv, sample_weight=w_tr)

    mg = df_tr["gspread_obs"].notna().values
    y_dgsp = (df_tr.loc[mg, "gspread_obs"] - df_tr.loc[mg, "syn_gspread_pred"]).values
    m_gsp = HistGradientBoostingRegressor(**p_gs).fit(X.loc[mg], y_dgsp, sample_weight=w_tr[mg])
    return {"m_ws": m_ws, "m_u": m_u, "m_v": m_v, "m_gsp": m_gsp}


def _predict_stage_b_branch(
    models: dict[str, Any],
    df_b: pd.DataFrame,
    b_feats: list[str],
    apply_outage_gate: bool = True,
) -> dict[str, np.ndarray]:
    """
    Predict causal correction over Stage A prior.
    When ALL primary sentinel observations are NaN (sensor outage), explicitly gates delta -> 0.0
    for exact zero-degradation fallback to Stage A!
    """
    X = df_b[b_feats]
    has_obs = (
        df_b["obs_vada_ws_1h"].notna()
        | df_b["obs_querc_ws_1h"].notna()
        | df_b["obs_cec_ws_1h"].notna()
        | df_b["obs_gorg_ws_1h"].notna()
    ).values.astype(float)
    gate = has_obs if apply_outage_gate else np.ones(len(df_b), dtype=float)

    d_ws = gate * models["m_ws"].predict(X)
    d_u = gate * models["m_u"].predict(X)
    d_v = gate * models["m_v"].predict(X)
    d_gsp = gate * models["m_gsp"].predict(X)

    ws_p = np.clip(df_b["syn_ws_pred"].values + d_ws, 0.0, 55.0)
    u_p = df_b["syn_u_pred"].values + d_u
    v_p = df_b["syn_v_pred"].values + d_v
    gsp_p = np.clip(df_b["syn_gspread_pred"].values + d_gsp, 0.3, 30.0)
    wg_p = ws_p + gsp_p
    wd_p = dp.wind_dir_from_uv(u_p, v_p)
    return {
        "ws_pred": ws_p,
        "u_pred": u_p,
        "v_pred": v_p,
        "wd_pred": wd_p,
        "gspread_pred": gsp_p,
        "wg_pred": wg_p,
    }


def compute_r5_regression_metrics(
    ws_true: np.ndarray,
    ws_pred: np.ndarray,
    wd_true: np.ndarray,
    wd_pred: np.ndarray,
    wg_true: np.ndarray,
    wg_pred: np.ndarray,
    gsp_true: np.ndarray,
    gsp_pred: np.ndarray,
    ws_hw50: np.ndarray | None = None,
    ws_hw80: np.ndarray | None = None,
    wg_hw50: np.ndarray | None = None,
    wg_hw80: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all mandatory T07 metrics on a given R5 evaluation slice."""
    ws_t, ws_p = np.asarray(ws_true, dtype=float), np.asarray(ws_pred, dtype=float)
    wd_t, wd_p = np.asarray(wd_true, dtype=float), np.asarray(wd_pred, dtype=float)
    wg_t, wg_p = np.asarray(wg_true, dtype=float), np.asarray(wg_pred, dtype=float)
    gs_t, gs_p = np.asarray(gsp_true, dtype=float), np.asarray(gsp_pred, dtype=float)

    m_ws = np.isfinite(ws_t) & np.isfinite(ws_p)
    m_wd = np.isfinite(wd_t) & np.isfinite(wd_p)
    m_wg = np.isfinite(wg_t) & np.isfinite(wg_p)
    m_gs = np.isfinite(gs_t) & np.isfinite(gs_p)

    err_ws = ws_p[m_ws] - ws_t[m_ws]
    err_wd = dp.angular_diff_deg(wd_p[m_wd], wd_t[m_wd])
    err_wg = wg_p[m_wg] - wg_t[m_wg]
    err_gs = gs_p[m_gs] - gs_t[m_gs]

    out: dict[str, Any] = {
        "n_ws": int(m_ws.sum()),
        "n_wg": int(m_wg.sum()),
        "ws_mae_kn": round(float(np.mean(np.abs(err_ws))), 3) if m_ws.any() else None,
        "ws_rmse_kn": round(float(np.sqrt(np.mean(err_ws ** 2))), 3) if m_ws.any() else None,
        "ws_bias_kn": round(float(np.mean(err_ws)), 3) if m_ws.any() else None,
        "wd_mae_deg": round(float(np.mean(err_wd)), 2) if m_wd.any() else None,
        "wg_mae_kn": round(float(np.mean(np.abs(err_wg))), 3) if m_wg.any() else None,
        "wg_rmse_kn": round(float(np.sqrt(np.mean(err_wg ** 2))), 3) if m_wg.any() else None,
        "wg_bias_kn": round(float(np.mean(err_wg)), 3) if m_wg.any() else None,
        "gspread_mae_kn": round(float(np.mean(np.abs(err_gs))), 3) if m_gs.any() else None,
        "gspread_bias_kn": round(float(np.mean(err_gs)), 3) if m_gs.any() else None,
    }

    if ws_hw50 is not None and ws_hw80 is not None and m_ws.any():
        h50 = np.asarray(ws_hw50, dtype=float)[m_ws]
        h80 = np.asarray(ws_hw80, dtype=float)[m_ws]
        lo50, hi50 = np.maximum(0.0, ws_p[m_ws] - h50), ws_p[m_ws] + h50
        lo80, hi80 = np.maximum(0.0, ws_p[m_ws] - h80), ws_p[m_ws] + h80
        out["ws_cov50_pct"] = round(float(np.mean((ws_t[m_ws] >= lo50) & (ws_t[m_ws] <= hi50)) * 100.0), 1)
        out["ws_cov80_pct"] = round(float(np.mean((ws_t[m_ws] >= lo80) & (ws_t[m_ws] <= hi80)) * 100.0), 1)
        out["ws_hw50_mean_kn"] = round(float(np.mean(h50)), 2)
        out["ws_hw80_mean_kn"] = round(float(np.mean(h80)), 2)

    if wg_hw50 is not None and wg_hw80 is not None and m_wg.any():
        g50 = np.asarray(wg_hw50, dtype=float)[m_wg]
        g80 = np.asarray(wg_hw80, dtype=float)[m_wg]
        glo50, ghi50 = np.maximum(0.0, wg_p[m_wg] - g50), wg_p[m_wg] + g50
        glo80, ghi80 = np.maximum(0.0, wg_p[m_wg] - g80), wg_p[m_wg] + g80
        out["wg_cov50_pct"] = round(float(np.mean((wg_t[m_wg] >= glo50) & (wg_t[m_wg] <= ghi50)) * 100.0), 1)
        out["wg_cov80_pct"] = round(float(np.mean((wg_t[m_wg] >= glo80) & (wg_t[m_wg] <= ghi80)) * 100.0), 1)
        out["wg_hw50_mean_kn"] = round(float(np.mean(g50)), 2)
        out["wg_hw80_mean_kn"] = round(float(np.mean(g80)), 2)

    return out


def train_specialist_r5_2025(
    master_df: pd.DataFrame,
    sent_30m: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Train Specialist R5 strictly on 2025 (`2025-01-01 .. 2025-12-31`, 100% blind to 2026!)
    with clean 6-fold chronological bimonthly OOF CV for Stage A -> Stage B1/B2 stacking and
    Split-Conformal calibration.
    """
    t0 = time.time()
    m25_all = master_df[master_df["year"] == 2025].copy().reset_index(drop=True)
    pool25, w25 = _select_2025_training_pool(m25_all)

    syn_feats = list(r5cfg.SYNOPTIC_R5_FEATURES)
    b_feats = list(CAUSAL_STAGE_B_FEATURES)

    print(f"[T07 Train 1/4] Stage A Synoptic R5 (2025 pool n={len(pool25):,}, R5 core={(pool25['regime']=='R5').sum():,})...", flush=True)

    # 1. Stage A 6-fold chronological OOF CV on ALL 2025 hours (so cutoff-hour Stage A predictions are ALSO strictly OOF!)
    oof_a_all = {k: np.full(len(m25_all), np.nan, dtype=float) for k in STAGE_A_PRIOR_COLS + ["syn_wd_pred"]}
    oof_a_pool = {k: np.full(len(pool25), np.nan, dtype=float) for k in STAGE_A_PRIOR_COLS + ["syn_wd_pred"]}

    for fold_months in r5cfg.OOF_CV_2025_FOLDS:
        va_p = pool25["month"].isin(fold_months).values
        tr_p = ~va_p
        mods = _fit_stage_a_models(pool25.loc[tr_p], w25[tr_p], syn_feats)
        preds_p = _predict_stage_a(mods, pool25.loc[va_p], syn_feats)
        for k, v in preds_p.items():
            oof_a_pool[k][va_p] = v
        va_all = m25_all["month"].isin(fold_months).values
        preds_all = _predict_stage_a(mods, m25_all.loc[va_all], syn_feats)
        for k, v in preds_all.items():
            oof_a_all[k][va_all] = v

    r5_day25 = ((pool25["regime"] == "R5") & pool25["hour"].between(6, 20)).values
    m_a_oof = compute_r5_regression_metrics(
        pool25.loc[r5_day25, "ws_obs_mean"], oof_a_pool["syn_ws_pred"][r5_day25],
        pool25.loc[r5_day25, "wd_obs_vec"], oof_a_pool["syn_wd_pred"][r5_day25],
        pool25.loc[r5_day25, "wg_obs_max"], oof_a_pool["syn_wg_pred"][r5_day25],
        pool25.loc[r5_day25, "gspread_obs"], oof_a_pool["syn_gspread_pred"][r5_day25],
    )
    print(f"  2025 OOF Stage A  (Daytime R5 n={m_a_oof['n_ws']}): ws MAE={m_a_oof['ws_mae_kn']} Bias={m_a_oof['ws_bias_kn']:+.2f} | "
          f"wd MAE={m_a_oof['wd_mae_deg']} deg | wg MAE={m_a_oof['wg_mae_kn']} | gsp MAE={m_a_oof['gspread_mae_kn']}", flush=True)

    # Fit final Stage A on full 2025
    stage_a_final = _fit_stage_a_models(pool25, w25, syn_feats)

    # Attach OOF Stage A predictions onto pool25 and m25_all (lookup table for cutoff innovations!)
    pool_sa = pool25.copy()
    for k in STAGE_A_PRIOR_COLS:
        pool_sa[k] = oof_a_pool[k]
    pool_sa["_base_w"] = w25

    lu_25_oof = m25_all[["time_solare", "date", "hour"]].copy()
    for k in STAGE_A_PRIOR_COLS:
        lu_25_oof[k] = oof_a_all[k]

    # 2. Stage B1: Dedicated Morning Checkpoint Model (T_0700, T_0830, T_1100; forecast hours >= cutoff)
    print("[T07 Train 2/4] Stage B1 Morning Causal R5 (T_0700 / T_0830 / T_1100, OOF Stage A innovations)...", flush=True)
    morn_parts = []
    for ch, ctag, w_mul in [(7.0, "T_0700", 0.90), (8.5, "T_0830", 1.00), (11.0, "T_1100", 0.90)]:
        sub = pool_sa[pool_sa["hour"] >= int(np.floor(ch))].copy().reset_index(drop=True)
        p = dp.attach_causal_obs_r5(sub, sent_30m, m25_all, cutoff_h=ch, rolling_live=False)
        p = _attach_stage_a_innovations(p, lu_25_oof, cutoff_h=ch, rolling_live=False)
        p["_tag"] = ctag
        p["_sample_w"] = p["_base_w"].values * w_mul
        morn_parts.append(p)
    st_morn = pd.concat(morn_parts, ignore_index=True)
    w_morn = st_morn["_sample_w"].values

    oof_morn = {k: np.full(len(st_morn), np.nan, dtype=float) for k in ("ws_pred", "u_pred", "v_pred", "wd_pred", "gspread_pred", "wg_pred")}
    for fold_months in r5cfg.OOF_CV_2025_FOLDS:
        va_m = st_morn["month"].isin(fold_months).values
        tr_m = ~va_m
        mods = _fit_stage_b_branch(st_morn.loc[tr_m], w_morn[tr_m], b_feats, branch_kind="morning")
        preds = _predict_stage_b_branch(mods, st_morn.loc[va_m], b_feats)
        for k, v in preds.items():
            oof_morn[k][va_m] = v

    m_0830 = ((st_morn["_tag"] == "T_0830") & (st_morn["regime"] == "R5") & st_morn["hour"].between(9, 20)).values
    mt_0830 = compute_r5_regression_metrics(
        st_morn.loc[m_0830, "ws_obs_mean"], oof_morn["ws_pred"][m_0830],
        st_morn.loc[m_0830, "wd_obs_vec"], oof_morn["wd_pred"][m_0830],
        st_morn.loc[m_0830, "wg_obs_max"], oof_morn["wg_pred"][m_0830],
        st_morn.loc[m_0830, "gspread_obs"], oof_morn["gspread_pred"][m_0830],
    )
    print(f"  2025 OOF Stage B1 (T_0830    R5 n={mt_0830['n_ws']}): ws MAE={mt_0830['ws_mae_kn']} Bias={mt_0830['ws_bias_kn']:+.2f} | "
          f"wd MAE={mt_0830['wd_mae_deg']} deg | wg MAE={mt_0830['wg_mae_kn']} | gsp MAE={mt_0830['gspread_mae_kn']}", flush=True)
    stage_b_morning_final = _fit_stage_b_branch(st_morn, w_morn, b_feats, branch_kind="morning")

    # 3. Stage B2: Dedicated Live Rolling Causal Nowcaster (+0.5h, +1.0h, +2.0h, +3.0h)
    print("[T07 Train 3/4] Stage B2 Live Rolling Causal Nowcaster (+0.5h..+3h, Vada + Quercianella 244m)...", flush=True)
    live_parts = []
    for lag_h, w_mul in [(0.5, 0.90), (1.0, 1.00), (2.0, 0.80), (3.0, 0.65)]:
        p = dp.attach_causal_obs_r5(pool_sa, sent_30m, m25_all, rolling_live=True, lead_hours_live=lag_h)
        p = _attach_stage_a_innovations(p, lu_25_oof, rolling_live=True, lead_hours_live=lag_h)
        p["_tag"] = f"LIVE_{lag_h:.1f}h"
        p["_sample_w"] = p["_base_w"].values * w_mul
        live_parts.append(p)
    st_live = pd.concat(live_parts, ignore_index=True)
    w_live = st_live["_sample_w"].values

    oof_live = {k: np.full(len(st_live), np.nan, dtype=float) for k in ("ws_pred", "u_pred", "v_pred", "wd_pred", "gspread_pred", "wg_pred")}
    for fold_months in r5cfg.OOF_CV_2025_FOLDS:
        va_m = st_live["month"].isin(fold_months).values
        tr_m = ~va_m
        mods = _fit_stage_b_branch(st_live.loc[tr_m], w_live[tr_m], b_feats, branch_kind="live")
        preds = _predict_stage_b_branch(mods, st_live.loc[va_m], b_feats)
        for k, v in preds.items():
            oof_live[k][va_m] = v

    m_l1 = ((st_live["_tag"] == "LIVE_1.0h") & (st_live["regime"] == "R5") & st_live["hour"].between(6, 20)).values
    mt_l1 = compute_r5_regression_metrics(
        st_live.loc[m_l1, "ws_obs_mean"], oof_live["ws_pred"][m_l1],
        st_live.loc[m_l1, "wd_obs_vec"], oof_live["wd_pred"][m_l1],
        st_live.loc[m_l1, "wg_obs_max"], oof_live["wg_pred"][m_l1],
        st_live.loc[m_l1, "gspread_obs"], oof_live["gspread_pred"][m_l1],
    )
    print(f"  2025 OOF Stage B2 (LIVE_1.0h R5 n={mt_l1['n_ws']}): ws MAE={mt_l1['ws_mae_kn']} Bias={mt_l1['ws_bias_kn']:+.2f} | "
          f"wd MAE={mt_l1['wd_mae_deg']} deg | wg MAE={mt_l1['wg_mae_kn']} | gsp MAE={mt_l1['gspread_mae_kn']}", flush=True)
    stage_b_live_final = _fit_stage_b_branch(st_live, w_live, b_feats, branch_kind="live")

    # 4. Heteroscedastic Split-Conformal Calibration strictly on 2025 OOF R5 residuals!
    print("[T07 Train 4/4] Calibrating Heteroscedastic Split-Conformal Bands (50% / 80%) on 2025 OOF...", flush=True)
    conformal: dict[str, dict[str, Any]] = {}

    sf_syn = {
        "ws_pred": oof_a_pool["syn_ws_pred"][r5_day25],
        "nwp_ws_std": pool25.loc[r5_day25, "nwp_ws_std"].values,
        "gspread_pred": oof_a_pool["syn_gspread_pred"][r5_day25],
    }
    conformal["synoptic"] = {
        "ws": _fit_heteroscedastic_conformal(pool25.loc[r5_day25, "ws_obs_mean"].values, oof_a_pool["syn_ws_pred"][r5_day25], sf_syn, "ws"),
        "wg": _fit_heteroscedastic_conformal(pool25.loc[r5_day25, "wg_obs_max"].values, oof_a_pool["syn_wg_pred"][r5_day25], sf_syn, "wg"),
        "gspread": _fit_heteroscedastic_conformal(pool25.loc[r5_day25, "gspread_obs"].values, oof_a_pool["syn_gspread_pred"][r5_day25], sf_syn, "gspread"),
    }

    m_morn_cal = ((st_morn["obs_lead_hours"] >= 0.5) & (st_morn["regime"] == "R5") & st_morn["hour"].between(6, 20)).values
    sf_morn = {
        "ws_pred": oof_morn["ws_pred"][m_morn_cal],
        "nwp_ws_std": st_morn.loc[m_morn_cal, "nwp_ws_std"].values,
        "gspread_pred": oof_morn["gspread_pred"][m_morn_cal],
    }
    conformal["morning"] = {
        "ws": _fit_heteroscedastic_conformal(st_morn.loc[m_morn_cal, "ws_obs_mean"].values, oof_morn["ws_pred"][m_morn_cal], sf_morn, "ws"),
        "wg": _fit_heteroscedastic_conformal(st_morn.loc[m_morn_cal, "wg_obs_max"].values, oof_morn["wg_pred"][m_morn_cal], sf_morn, "wg"),
        "gspread": _fit_heteroscedastic_conformal(st_morn.loc[m_morn_cal, "gspread_obs"].values, oof_morn["gspread_pred"][m_morn_cal], sf_morn, "gspread"),
    }

    m_live_cal = ((st_live["_tag"].isin(["LIVE_0.5h", "LIVE_1.0h"])) & (st_live["regime"] == "R5") & st_live["hour"].between(6, 20)).values
    sf_live = {
        "ws_pred": oof_live["ws_pred"][m_live_cal],
        "nwp_ws_std": st_live.loc[m_live_cal, "nwp_ws_std"].values,
        "gspread_pred": oof_live["gspread_pred"][m_live_cal],
    }
    conformal["live_1h"] = {
        "ws": _fit_heteroscedastic_conformal(st_live.loc[m_live_cal, "ws_obs_mean"].values, oof_live["ws_pred"][m_live_cal], sf_live, "ws"),
        "wg": _fit_heteroscedastic_conformal(st_live.loc[m_live_cal, "wg_obs_max"].values, oof_live["wg_pred"][m_live_cal], sf_live, "wg"),
        "gspread": _fit_heteroscedastic_conformal(st_live.loc[m_live_cal, "gspread_obs"].values, oof_live["gspread_pred"][m_live_cal], sf_live, "gspread"),
    }

    artifact = {
        "version": "specialist_r5_grecale_v1.0",
        "regime": "R5",
        "engine_key": "specialist_R5",
        "trained_on": "2025-01-01..2025-12-31 (strict walk-forward blind to 2026)",
        "timezone": r5cfg.TZ_SOLARE_STR,
        "syn_features": syn_feats,
        "causal_features": b_feats,
        "stage_a": stage_a_final,
        "stage_b_morning": stage_b_morning_final,
        "stage_b_live": stage_b_live_final,
        "conformal": conformal,
        "sentinels_audit": r5cfg.INLAND_SENTINELS_AUDIT,
        "train_seconds": round(time.time() - t0, 1),
    }

    oof_diag = {
        "stage_a_2025_oof_r5_daytime": m_a_oof,
        "stage_b_morning_T0830_2025_oof": mt_0830,
        "stage_b_live_1h_2025_oof": mt_l1,
        "conformal_params": conformal,
    }
    return artifact, oof_diag


# ---------------------------------------------------------------------------
# Runtime Inference Wrapper (`Cloud Run 1Gi` Ready, T03-Compatible Schema)
# ---------------------------------------------------------------------------
class SpecialistR5Grecale:
    """
    Lightweight runtime wrapper for Specialist R5 (Grecale / Tramontana Sinottica).
    Plugs directly into Layer 0 (`research/synoptic_brain/routing_rules.py`, engine key `specialist_R5`).
    """

    def __init__(self, artifact: dict[str, Any]):
        self.art = artifact
        self.syn_features = artifact["syn_features"]
        self.causal_features = artifact["causal_features"]
        self.conformal = artifact["conformal"]

    @classmethod
    def load(cls, path: str = r5cfg.ARTIFACT_PATH) -> "SpecialistR5Grecale":
        return cls(joblib.load(path))

    def save(self, path: str = r5cfg.ARTIFACT_PATH) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.art, path, compress=3)
        return path

    def predict_synoptic(self, hourly_df: pd.DataFrame) -> pd.DataFrame:
        """Stage A pure synoptic/NWP R5 prediction (T_2200 or outage fallback)."""
        preds = _predict_stage_a(self.art["stage_a"], hourly_df, self.syn_features)
        cal = self.conformal["synoptic"]
        nwp_std = hourly_df["nwp_ws_std"].values
        ws_h50, ws_h80 = apply_heteroscedastic_conformal(preds["syn_ws_pred"], preds["syn_ws_pred"], nwp_std, preds["syn_gspread_pred"], cal["ws"])
        wg_h50, wg_h80 = apply_heteroscedastic_conformal(preds["syn_wg_pred"], preds["syn_ws_pred"], nwp_std, preds["syn_gspread_pred"], cal["wg"])
        gs_h50, gs_h80 = apply_heteroscedastic_conformal(preds["syn_gspread_pred"], preds["syn_ws_pred"], nwp_std, preds["syn_gspread_pred"], cal["gspread"])
        return pd.DataFrame({
            "ws_kn": preds["syn_ws_pred"],
            "u_kn": preds["syn_u_pred"],
            "v_kn": preds["syn_v_pred"],
            "wd_deg": preds["syn_wd_pred"],
            "wg_kn": preds["syn_wg_pred"],
            "gspread_kn": preds["syn_gspread_pred"],
            "ws_hw50_kn": ws_h50,
            "ws_hw80_kn": ws_h80,
            "wg_hw50_kn": wg_h50,
            "wg_hw80_kn": wg_h80,
            "gspread_hw50_kn": gs_h50,
            "gspread_hw80_kn": gs_h80,
        }, index=hourly_df.index)

    def predict_causal(
        self,
        hourly_df: pd.DataFrame,
        sent_30m: pd.DataFrame,
        master_hourly: pd.DataFrame,
        cutoff_h: float | None = None,
        rolling_live: bool = False,
        lead_hours_live: float = 1.0,
    ) -> pd.DataFrame:
        """
        Full Stage A + Stage B1/B2 strictly causal R5 prediction with conformal intervals.
        If `cutoff_h is None` and not `rolling_live`, returns Stage A (T_2200).
        """
        if cutoff_h is None and not rolling_live:
            return self.predict_synoptic(hourly_df)

        pa_target = _predict_stage_a(self.art["stage_a"], hourly_df, self.syn_features)
        pa_master = _predict_stage_a(self.art["stage_a"], master_hourly, self.syn_features)

        lu_master = master_hourly[["time_solare", "date", "hour"]].copy().reset_index(drop=True)
        for k in STAGE_A_PRIOR_COLS:
            lu_master[k] = pa_master[k]

        df_b = hourly_df.copy().reset_index(drop=True)
        for k in STAGE_A_PRIOR_COLS:
            df_b[k] = pa_target[k]

        df_b = dp.attach_causal_obs_r5(
            df_b, sent_30m, master_hourly,
            cutoff_h=cutoff_h, rolling_live=rolling_live, lead_hours_live=lead_hours_live,
        )
        df_b = _attach_stage_a_innovations(
            df_b, lu_master,
            cutoff_h=cutoff_h, rolling_live=rolling_live, lead_hours_live=lead_hours_live,
        )

        branch_models = self.art["stage_b_live"] if rolling_live else self.art["stage_b_morning"]
        pb = _predict_stage_b_branch(branch_models, df_b, self.causal_features, apply_outage_gate=True)

        cal_key = "live_1h" if (rolling_live and lead_hours_live <= 1.0) else "morning"
        cal = self.conformal[cal_key]
        nwp_std = df_b["nwp_ws_std"].values

        ws_h50, ws_h80 = apply_heteroscedastic_conformal(pb["ws_pred"], pb["ws_pred"], nwp_std, pb["gspread_pred"], cal["ws"])
        wg_h50, wg_h80 = apply_heteroscedastic_conformal(pb["wg_pred"], pb["ws_pred"], nwp_std, pb["gspread_pred"], cal["wg"])
        gs_h50, gs_h80 = apply_heteroscedastic_conformal(pb["gspread_pred"], pb["ws_pred"], nwp_std, pb["gspread_pred"], cal["gspread"])

        return pd.DataFrame({
            "ws_kn": pb["ws_pred"],
            "u_kn": pb["u_pred"],
            "v_kn": pb["v_pred"],
            "wd_deg": pb["wd_pred"],
            "wg_kn": pb["wg_pred"],
            "gspread_kn": pb["gspread_pred"],
            "ws_hw50_kn": ws_h50,
            "ws_hw80_kn": ws_h80,
            "wg_hw50_kn": wg_h50,
            "wg_hw80_kn": wg_h80,
            "gspread_hw50_kn": gs_h50,
            "gspread_hw80_kn": gs_h80,
        }, index=hourly_df.index)

    def run_day_inference(
        self,
        date_str: str,
        hourly_day_df: pd.DataFrame,
        sent_day_30m: pd.DataFrame,
        checkpoint_id: str = "T_0830",
        live_hour_sol: float | None = None,
        layer0_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Produce a T03-compatible JSON payload for a single day (`06:00..20:00` Etc/GMT-1),
        ready to attach under `days/{YYYY-MM-DD}` field `specialists.R5` and blend with
        `routing_rules.py` weights (`specialist_R5`).
        """
        cp_info = r5cfg.CHECKPOINTS.get(checkpoint_id, r5cfg.CHECKPOINTS["T_0830"])
        cutoff_h = live_hour_sol if live_hour_sol is not None else cp_info["obs_cutoff_h"]
        now_hm = "22:00 D-1" if cutoff_h is None else f"{int(cutoff_h):02d}:{int(round((cutoff_h % 1) * 60)):02d}"

        h_day = hourly_day_df[hourly_day_df["hour"].isin(r5cfg.DAYTIME_HOURS)].sort_values("hour").reset_index(drop=True)
        preds = self.predict_causal(h_day, sent_day_30m, hourly_day_df, cutoff_h=cutoff_h, rolling_live=False)

        l0_w_by_h: dict[int, float] = {}
        l0_route_v61 = None
        if layer0_payload:
            l0_route_v61 = bool(layer0_payload.get("day_decision", {}).get("route_unified_v61", False))
            for wobj in layer0_payload.get("windows_3h", []):
                w_r5 = float(wobj.get("weights", {}).get("specialist_R5", 0.0))
                h0, h1 = [int(x) for x in wobj["hours"].split("-")]
                for hh in range(h0, h1):
                    l0_w_by_h[hh] = w_r5

        hourly_out = []
        for i, row in h_day.iterrows():
            hr = int(row["hour"])
            p = preds.iloc[i]
            ws = float(p["ws_kn"])
            wg = float(p["wg_kn"])
            gsp = float(p["gspread_kn"])
            wd = float(p["wd_deg"])
            h50, h80 = float(p["ws_hw50_kn"]), float(p["ws_hw80_kn"])
            gh50, gh80 = float(p["wg_hw50_kn"]), float(p["wg_hw80_kn"])

            rec = {
                "hour_solare": f"{hr:02d}:00",
                "ws_kn": round(ws, 1),
                "ws_band50_kn": [round(max(0.0, ws - h50), 1), round(ws + h50, 1)],
                "ws_band80_kn": [round(max(0.0, ws - h80), 1), round(ws + h80, 1)],
                "wd_deg": int(round(wd)) % 360,
                "wg_kn": round(wg, 1),
                "wg_band50_kn": [round(max(ws, wg - gh50), 1), round(wg + gh50, 1)],
                "wg_band80_kn": [round(max(ws, wg - gh80), 1), round(wg + gh80, 1)],
                "gust_spread_kn": round(gsp, 1),
                "r5_physics": {
                    "dP_padana_tir_hpa": round(float(row["dP_padana_tir"]), 2),
                    "dP_bologna_vada_hpa": round(float(row["dP_bologna_vada"]), 2),
                    "t850_anom_c": round(float(row["t850_anom"]), 2),
                    "dT_land_sea_c": round(float(row["dT_land_sea"]), 2),
                    "ne925_vada_kn": round(float(row["ne925_vada"]), 1),
                    "downslope_index": round(float(row["downslope_index_r5"]), 1),
                },
            }
            if l0_w_by_h:
                rec["layer0_w_specialist_R5"] = round(l0_w_by_h.get(hr, 0.0), 4)
            hourly_out.append(rec)

        day_dp = float(h_day["dP_padana_tir"].mean())
        day_dt = float(h_day["dT_land_sea"].max())
        day_t850 = float(h_day["t850_anom"].min())
        is_syn_cold = (not bool(h_day["is_thermal_day"].iloc[0])) or (day_dp >= 2.5 and day_t850 <= -1.0)

        return {
            "schema_version": "specialist_r5_v1.0",
            "engine_key": "specialist_R5",
            "timezone": r5cfg.TZ_SOLARE_STR,
            "date": date_str,
            "checkpoint_id": checkpoint_id,
            "issued_at_solare_hm": now_hm,
            "model_meta": {
                "version": self.art["version"],
                "trained_on": self.art["trained_on"],
                "compatible_router_schema": "layer0_router_v1.0",
            },
            "day_summary": {
                "r5_context": "synoptic_cold_apennine" if is_syn_cold else "thermal_or_mixed_r5",
                "layer0_route_unified_v61": l0_route_v61,
                "ws_peak_kn": round(float(preds["ws_kn"].max()), 1),
                "wg_peak_kn": round(float(preds["wg_kn"].max()), 1),
                "gust_spread_max_kn": round(float(preds["gspread_kn"].max()), 1),
                "mean_dP_padana_tir_hpa": round(day_dp, 2),
                "min_t850_anom_c": round(day_t850, 2),
                "max_dT_land_sea_c": round(day_dt, 2),
            },
            "hourly_1h": hourly_out,
        }

import os
import glob
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
NWP_DIR  = os.path.join(DATA_DIR, "meteohub_nwp_full")
OUT_DIR  = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

MS_TO_KN = 1.9438444924406
CLASSES = ["altri_regimi", "maestrale_debole", "maestrale_forte", "maestrale_rotazione", "no_rotazione"]
CLS_IDX = {c: i for i, c in enumerate(CLASSES)}
HOURS_CURVE = list(range(8, 21))  # 08:00 -> 20:00 Italian solar time (Etc/GMT-1)


def uv_to_ws_wd(u, v):
    ws = np.hypot(u, v) * MS_TO_KN
    wd = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return ws, wd


def safe_auc(y_bin, scores):
    df = pd.DataFrame({"y": y_bin, "s": scores}).dropna()
    if df["y"].nunique() < 2 or len(df) < 6:
        return np.nan
    pos = df[df["y"] == 1]["s"].values
    neg = df[df["y"] == 0]["s"].values
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


# ==============================================================================
# 1. MODELS: MULTINOMIAL LOGISTIC, BINARY BIFURCATION LOGISTIC, CONFORMAL RIDGE
# ==============================================================================
class RegularizedSoftmaxClassifier:
    def __init__(self, l2=4.5, class_power=0.40):
        self.l2 = l2
        self.class_power = class_power

    def _transform(self, X):
        X = np.asarray(X, dtype=float)
        X_imp = np.where(np.isnan(X), self.med, X)
        return np.clip((X_imp - self.mu) / self.sd, -5.0, 5.0)

    def fit(self, X, y_idx):
        X = np.asarray(X, dtype=float)
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        X_imp = np.where(np.isnan(X), self.med, X)
        self.mu = np.mean(X_imp, axis=0)
        self.sd = np.where(np.std(X_imp, axis=0) < 1e-6, 1.0, np.std(X_imp, axis=0))
        Z = np.clip((X_imp - self.mu) / self.sd, -5.0, 5.0)

        n, d = Z.shape
        K = len(CLASSES)
        Y = np.zeros((n, K))
        Y[np.arange(n), y_idx] = 1.0

        counts = np.bincount(y_idx, minlength=K).astype(float)
        cw = np.where(counts > 0, (n / (K * np.maximum(counts, 1.0))) ** self.class_power, 0.0)
        sw = cw[y_idx]
        sw = sw / sw.mean()

        def loss_grad(theta):
            W = theta[: d * K].reshape(d, K)
            b = theta[d * K :]
            P = softmax(Z @ W + b)
            nll = -np.sum(sw[:, None] * Y * np.log(np.clip(P, 1e-12, 1.0))) / n
            reg = 0.5 * self.l2 * np.sum(W * W) / n
            diff = (sw[:, None] * (P - Y)) / n
            gW = Z.T @ diff + (self.l2 / n) * W
            gb = np.sum(diff, axis=0)
            return nll + reg, np.concatenate([gW.ravel(), gb])

        res = minimize(loss_grad, np.zeros(d * K + K), method="L-BFGS-B", jac=True, options={"maxiter": 500})
        self.W = res.x[: d * K].reshape(d, K)
        self.b = res.x[d * K :]
        return self

    def predict_proba(self, X):
        return softmax(self._transform(X) @ self.W + self.b)


class BinaryBifurcationClassifier:
    """Dedicated L2 binary logistic specialist for No_Rotazione (y=1) vs Maestrale_Rotazione (y=0)."""
    def __init__(self, l2=3.0):
        self.l2 = l2

    def _transform(self, X):
        X = np.asarray(X, dtype=float)
        X_imp = np.where(np.isnan(X), self.med, X)
        return np.clip((X_imp - self.mu) / self.sd, -5.0, 5.0)

    def fit(self, X, y_bin):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y_bin, dtype=float)
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        X_imp = np.where(np.isnan(X), self.med, X)
        self.mu = np.mean(X_imp, axis=0)
        self.sd = np.where(np.std(X_imp, axis=0) < 1e-6, 1.0, np.std(X_imp, axis=0))
        Z = np.clip((X_imp - self.mu) / self.sd, -5.0, 5.0)

        n, d = Z.shape
        n1 = max(y.sum(), 1.0)
        n0 = max((1.0 - y).sum(), 1.0)
        sw = np.where(y == 1.0, n / (2.0 * n1), n / (2.0 * n0))
        sw = sw / sw.mean()

        def loss_grad(theta):
            w, b = theta[:d], theta[d]
            p = sigmoid(Z @ w + b)
            nll = -np.sum(sw * (y * np.log(np.clip(p, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1.0)))) / n
            reg = 0.5 * self.l2 * np.sum(w * w) / n
            diff = (sw * (p - y)) / n
            gw = Z.T @ diff + (self.l2 / n) * w
            gb = np.sum(diff)
            return nll + reg, np.append(gw, gb)

        res = minimize(loss_grad, np.zeros(d + 1), method="L-BFGS-B", jac=True, options={"maxiter": 400})
        self.w = res.x[:d]
        self.b = res.x[d]
        return self

    def predict_proba(self, X):
        return sigmoid(self._transform(X) @ self.w + self.b)


class SimpleRidge:
    def __init__(self, alpha=20.0):
        self.alpha = alpha

    def _transform(self, X):
        X = np.asarray(X, dtype=float)
        X_imp = np.where(np.isnan(X), self.med, X)
        return np.clip((X_imp - self.mu) / self.sd, -5.0, 5.0)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        X_imp = np.where(np.isnan(X), self.med, X)
        self.mu = np.mean(X_imp, axis=0)
        self.sd = np.where(np.std(X_imp, axis=0) < 1e-6, 1.0, np.std(X_imp, axis=0))
        Z = np.clip((X_imp - self.mu) / self.sd, -5.0, 5.0)
        self.intercept = float(np.mean(y))
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.coef = np.linalg.solve(A, Z.T @ (y - self.intercept))
        return self

    def predict(self, X):
        return np.clip(self.intercept + self._transform(X) @ self.coef, 0.0, 40.0)


# ==============================================================================
# 2. LOAD ALL 2025 + 2026 CAUSAL DATA INCLUDING FULL 2025+2026 ICON-2I-EPS!
# ==============================================================================
def load_all_eps_2025_2026() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(NWP_DIR, "l4_eps_*.parquet"))) + sorted(glob.glob(os.path.join(NWP_DIR, "l5_eps25_*.parquet")))
    if not files:
        return pd.DataFrame()
    eps = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    eps["dt_solare"] = pd.to_datetime(eps["dt_solare"])
    eps["date"] = eps["dt_solare"].dt.strftime("%Y-%m-%d")
    eps["hour"] = eps["dt_solare"].dt.hour

    # Vada 10m wind across all 20 perturbed + 1 control members
    uv = eps[(eps["point"] == "vada") & (eps["level_val"] == 10) & (eps["param"].isin(["u", "v"]))].pivot_table(
        index=["date", "hour", "member"], columns="param", values="value", aggfunc="mean"
    ).reset_index()
    uv["ws"], uv["wd"] = uv_to_ws_wd(uv["u"].values, uv["v"].values)
    uv["ene"] = uv["ws"] * np.cos(np.deg2rad(uv["wd"] - 60.0))
    uv["nw"]  = uv["ws"] * np.cos(np.deg2rad(uv["wd"] - 300.0))

    # Also Gorgona - Vada MSLP dipole across ensemble mean!
    mslp = eps[eps["param"] == "mslp"].pivot_table(index=["date", "hour", "member"], columns="point", values="value", aggfunc="mean") / 100.0
    dp_e = (mslp["gorgona"] - mslp["vada"]).groupby(["date", "hour"]).mean() if ("gorgona" in mslp.columns and "vada" in mslp.columns) else pd.Series(dtype=float)

    rows = []
    for (d, hr), g in uv.groupby(["date", "hour"]):
        is_nw = g["wd"].between(265, 345)
        is_ne = g["wd"].between(10, 120)
        rows.append({
            "date": d, "hour": hr, "n_mem": len(g),
            "eps_ws_mean": float(g["ws"].mean()),
            "eps_ws_std":  float(g["ws"].std()),
            "eps_spread":  float(g["ws"].quantile(0.90) - g["ws"].quantile(0.10)),
            "eps_ene_mean": float(g["ene"].mean()),
            "eps_nw_mean":  float(g["nw"].mean()),
            "eps_nw_frac": float(is_nw.mean()),
            "eps_ne_frac": float(is_ne.mean()),
            "eps_bimodal": float(min(is_nw.mean(), is_ne.mean()) * 2.0),
            "eps_dp_gv":   float(dp_e.get((d, hr), np.nan)),
        })
    edf = pd.DataFrame(rows)
    out = pd.DataFrame({"date": sorted(edf["date"].unique())})
    for hr, tag in [(12, "12h"), (15, "15h")]:
        sub = edf[edf["hour"] == hr].drop(columns=["hour", "n_mem"])
        sub.columns = ["date"] + [f"{c}_{tag}" for c in sub.columns[1:]]
        out = out.merge(sub, on="date", how="left")
    print(f"  Loaded 2025+2026 ICON-2I-EPS: {len(out)} unique days across {len(files)} parquets", flush=True)
    return out


def build_causal_dataset_v2():
    # Reuse base loader from profiler_v1 and enrich with:
    # (a) 2025+2026 EPS, (b) directional morning Vada wind (vada_ene_am vs vada_sw_am) to fix 08/05!
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import profiler_v1_2025_2026 as p1

    df, curves = p1.build_causal_dataset()
    # Drop old partial 2026-only eps columns before merging full 2025+2026 EPS
    old_eps = [c for c in df.columns if c.startswith("eps_")]
    if old_eps:
        df = df.drop(columns=old_eps)
    eps_all = load_all_eps_2025_2026()
    df = df.merge(eps_all, on="date", how="left")
    df["has_eps"] = df["eps_nw_frac_15h"].notna().astype(float)

    # Add explicit directional morning Vada wind components (06:00-10:00): ENE (Grecale) vs SW/S (Libeccio/Scirocco)!
    obs = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
    obs["dt"] = pd.to_datetime(obs["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    c_ws = next(c for c in obs.columns if "Vento_Media" in c)
    c_wd = next(c for c in obs.columns if "Direzione" in c)
    obs["ws"] = pd.to_numeric(obs[c_ws], errors="coerce") * MS_TO_KN
    obs["wd"] = pd.to_numeric(obs[c_wd], errors="coerce")
    obs["date"] = obs["dt"].dt.strftime("%Y-%m-%d")
    obs["h"] = obs["dt"].dt.hour + obs["dt"].dt.minute / 60.0
    am = obs[obs["date"].isin(set(df["date"])) & obs["h"].between(6.0, 10.0)].copy()
    am["ene"] = am["ws"] * np.cos(np.deg2rad(am["wd"] - 60.0))
    am["sw"]  = np.where(am["wd"].between(135, 260), am["ws"], 0.0)
    am_g = am.groupby("date").agg(
        vada_ene_am=("ene", "mean"),
        vada_sw_am=("sw", "mean"),
        vada_ene_am_max=("ene", "max"),
    ).reset_index()
    df = df.merge(am_g, on="date", how="left")
    return df, curves


# ==============================================================================
# 3. CALIBRATED CONFORMAL STAGE-2 CURVE MODEL (EXACT 50% IQR & 80% p10-p90!)
# ==============================================================================
class CalibratedTwoStageCurveModel:
    """
    Stage 2 with split-conformal residual band calibration strictly fit on training data:
    - Mean curve: regime-conditioned Ridge debiasing of AR25 + ICON + MOLOCH + regime prototypes
    - Uncalibrated heteroscedastic width s(i,h): combines within-regime residual std + between-regime spread
    - Conformal scale factors (c50, c80) learned strictly on inner training OOF residuals so test coverage hits ~50% & ~80%!
    """
    def __init__(self, alpha=20.0):
        self.alpha = alpha
        self.proto_med = {}
        self.proto_nw  = {}
        self.hour_models = {}
        self.reg_res_iqr = {}  # regime -> empirical half-IQR of Ridge residuals per hour
        self.c50 = 1.0
        self.c80 = 1.65

    def _build_hour_X(self, h_idx, dates, P_reg, df_sub, curves):
        rows = []
        for i, d in enumerate(dates):
            ar_c = curves["AR25"].get(d, np.full(len(HOURS_CURVE), np.nan))
            ic_c = curves["ICON"].get(d, np.full(len(HOURS_CURVE), np.nan))
            ar_h = ar_c[h_idx]
            ic_h = ic_c[h_idx]
            ar_pk = np.nanmax(ar_c[3:12]) if np.isfinite(ar_c[3:12]).any() else np.nan
            ic_pk = np.nanmax(ic_c[3:12]) if np.isfinite(ic_c[3:12]).any() else np.nan
            p = P_reg[i]
            proto_h = sum(p[k] * self.proto_med[CLASSES[k]][h_idx] for k in range(len(CLASSES)))
            mol_pk = df_sub.iloc[i]["mol_ws_pk"] if "mol_ws_pk" in df_sub.columns else np.nan
            ar_safe = ar_h if np.isfinite(ar_h) else 12.0
            rows.append([
                ar_h, ic_h, ar_pk, ic_pk, mol_pk, proto_h,
                p[0], p[1], p[2], p[3], p[4],
                p[2] * ar_safe, p[3] * ar_safe, p[4] * ar_safe,
            ])
        return np.array(rows, dtype=float)

    def _compute_raw_scale(self, P_mat):
        n = len(P_mat)
        H = len(HOURS_CURVE)
        s = np.zeros((n, H))
        for i in range(n):
            p = P_mat[i]
            mu_mix = sum(p[k] * self.proto_med[CLASSES[k]] for k in range(len(CLASSES)))
            within = sum(p[k] * self.reg_res_iqr[CLASSES[k]] for k in range(len(CLASSES)))
            var_bet = sum(p[k] * ((self.proto_med[CLASSES[k]] - mu_mix) ** 2) for k in range(len(CLASSES)))
            s[i] = np.maximum(np.hypot(within, 0.50 * np.sqrt(var_bet)), 0.5)
        return s

    def fit(self, df_tr, P_tr, curves):
        n = len(df_tr)
        H = len(HOURS_CURVE)
        dates = df_tr["date"].tolist()
        y_mat = np.array([curves["obs"].get(d, np.full(H, np.nan)) for d in dates])

        # 1. Regime prototype curves & NW probabilities
        for reg in CLASSES:
            d_reg = df_tr[df_tr["regime"] == reg]["date"].tolist()
            mat = np.array([curves["obs"][d] for d in d_reg if d in curves["obs"]])
            wmat = np.array([curves["wd"][d] for d in d_reg if d in curves["wd"]])
            if len(mat) >= 2:
                self.proto_med[reg] = np.nanmedian(mat, axis=0)
                self.proto_nw[reg]  = np.nanmean((wmat >= 280) & (wmat <= 345), axis=0)
            else:
                self.proto_med[reg] = np.full(H, 10.0)
                self.proto_nw[reg]  = np.full(H, 0.3)

        # 2. Inner 4-fold OOF Ridge predictions on training fold for EXACT unbiased conformal calibration!
        oof_pred = np.zeros((n, H))
        inner_folds = np.arange(n) % 4
        for h_idx in range(H):
            X_h = self._build_hour_X(h_idx, dates, P_tr, df_tr, curves)
            y_h = y_mat[:, h_idx]
            for f in range(4):
                itr, ite = inner_folds != f, inner_folds == f
                oof_pred[ite, h_idx] = SimpleRidge(alpha=self.alpha).fit(X_h[itr], y_h[itr]).predict(X_h[ite])
            # Final fit on full training fold
            self.hour_models[h_idx] = SimpleRidge(alpha=self.alpha).fit(X_h, y_h)

        # 3. Within-regime empirical residual half-IQR (from inner OOF residuals!)
        res_abs = np.abs(y_mat - oof_pred)
        for reg in CLASSES:
            mask = (df_tr["regime"].values == reg)
            if mask.sum() >= 3:
                self.reg_res_iqr[reg] = np.nanmedian(res_abs[mask], axis=0)
                self.reg_res_iqr[reg] = np.where(np.isnan(self.reg_res_iqr[reg]), 1.5, np.maximum(self.reg_res_iqr[reg], 0.5))
            else:
                self.reg_res_iqr[reg] = np.full(H, 2.0)

        # 4. Split-conformal scaling constants (c50, c80) on afternoon hours 11..19 (indices 3..11)
        s_tr = self._compute_raw_scale(P_tr)
        pm = slice(3, 12)
        z = (res_abs[:, pm] / s_tr[:, pm]).ravel()
        z = z[np.isfinite(z)]
        if len(z) >= 20:
            self.c50 = float(np.quantile(z, 0.50))
            self.c80 = float(np.quantile(z, 0.80))
        return self

    def predict(self, df_te, P_te, curves):
        dates = df_te["date"].tolist()
        n = len(dates)
        H = len(HOURS_CURVE)
        pred_med = np.zeros((n, H))
        for h_idx in range(H):
            X_h = self._build_hour_X(h_idx, dates, P_te, df_te, curves)
            pred_med[:, h_idx] = self.hour_models[h_idx].predict(X_h)

        s_te = self._compute_raw_scale(P_te)
        pred_p25 = np.clip(pred_med - self.c50 * s_te, 0.0, 40.0)
        pred_p75 = np.clip(pred_med + self.c50 * s_te, 0.0, 40.0)
        pred_p10 = np.clip(pred_med - self.c80 * s_te, 0.0, 40.0)
        pred_p90 = np.clip(pred_med + self.c80 * s_te, 0.0, 40.0)
        pred_nw  = np.array([sum(P_te[i, k] * self.proto_nw[CLASSES[k]] for k in range(len(CLASSES))) for i in range(n)])
        return pred_med, pred_p25, pred_p75, pred_p10, pred_p90, pred_nw


# ==============================================================================
# 4. POOLED 2025+2026 + EPS BIFURCATION PIPELINE (100% OUT-OF-FOLD!)
# ==============================================================================
def apply_bifurcation_specialist(P_base, X_bif_tr, y_bif_tr, X_bif_te, blend_w=0.70, mass_gate=0.12):
    """
    Strictly leak-free specialist for No_Rotazione (idx 4) vs Maestrale_Rotazione (idx 3).
    - Trained ONLY on training-fold bifurcation days (classes 3 and 4).
    - Gated ONLY on physical Stage-1 probability mass `mass_ene = P[3] + P[4] >= mass_gate`.
    - NEVER uses `has_eps` as a trigger and NEVER steals mass from other classes (0, 1, 2).
    """
    P_out = P_base.copy()
    if len(y_bif_tr) < 6 or len(np.unique(y_bif_tr)) < 2:
        return P_out
    spec = BinaryBifurcationClassifier(l2=2.5).fit(X_bif_tr, y_bif_tr)
    p_norot_given_ene = spec.predict_proba(X_bif_te)

    for i in range(len(P_out)):
        mass_ene = P_out[i, 3] + P_out[i, 4]
        if mass_ene >= mass_gate:
            p_nr_base = P_out[i, 4] / max(mass_ene, 1e-6)
            p_nr_new = blend_w * p_norot_given_ene[i] + (1.0 - blend_w) * p_nr_base
            P_out[i, 4] = mass_ene * p_nr_new
            P_out[i, 3] = mass_ene * (1.0 - p_nr_new)
    return P_out


def eval_stage1(y_true, P, label):
    y_pred = np.argmax(P, axis=1)
    acc = float((y_pred == y_true).mean())
    f1s = []
    for k in range(len(CLASSES)):
        tp = ((y_pred == k) & (y_true == k)).sum()
        fp = ((y_pred == k) & (y_true != k)).sum()
        fn = ((y_pred != k) & (y_true == k)).sum()
        if (y_true == k).sum() > 0:
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    macro_f1 = float(np.mean(f1s))

    p_maest = P[:, 1] + P[:, 2] + P[:, 3]
    p_strong = P[:, 2] + P[:, 3]
    p_rot_cond = P[:, 3] / np.clip(P[:, 2] + P[:, 3], 1e-6, None)
    p_norot_cond = P[:, 4] / np.clip(P[:, 3] + P[:, 4], 1e-6, None)

    m_ma = np.isin(y_true, [0, 1, 2, 3])
    auc_ma = safe_auc((y_true[m_ma] != 0).astype(int), p_maest[m_ma])
    m_fd = np.isin(y_true, [1, 2, 3])
    auc_fd = safe_auc(np.isin(y_true[m_fd], [2, 3]).astype(int), p_strong[m_fd])
    m_rf = np.isin(y_true, [2, 3])
    auc_rf = safe_auc((y_true[m_rf] == 3).astype(int), p_rot_cond[m_rf])
    m_nr = np.isin(y_true, [3, 4])
    auc_nr = safe_auc((y_true[m_nr] == 4).astype(int), p_norot_cond[m_nr])

    rec_rot = float((y_pred[y_true == 3] == 3).mean()) if (y_true == 3).any() else np.nan
    rec_nr  = float((y_pred[y_true == 4] == 4).mean()) if (y_true == 4).any() else np.nan
    fp_nr   = int(((y_pred == 4) & (y_true != 4)).sum())
    print(f"  [{label:30s}] Acc={acc*100:5.1f}% | MacF1={macro_f1:.3f} | Ma/Al={auc_ma:.3f} | F+R/D={auc_fd:.3f} | R/F={auc_rf:.3f} | NR/R={auc_nr:.3f} | RecRot={rec_rot*100:4.0f}% RecNR={rec_nr*100:4.0f}% (FP_NR={fp_nr})", flush=True)
    return {"label": label, "acc": acc, "macro_f1": macro_f1, "auc_ma": auc_ma, "auc_fd": auc_fd, "auc_rf": auc_rf, "auc_nr": auc_nr, "rec_rot": rec_rot, "rec_nr": rec_nr, "fp_nr": fp_nr}


def eval_stage2(df_te, pred_med, pred_p25, pred_p75, pred_p10, pred_p90, curves, label):
    idx_pm = slice(3, 12)
    dates = df_te["date"].tolist()
    regs  = df_te["regime"].values
    m_all   = np.ones(len(regs), dtype=bool)
    m_maest = np.isin(regs, ["maestrale_debole", "maestrale_forte", "maestrale_rotazione"])
    m_frot  = np.isin(regs, ["maestrale_forte", "maestrale_rotazione"])
    m_rot   = (regs == "maestrale_rotazione")

    def score(mat, mask):
        errs, pks = [], []
        for i in np.where(mask)[0]:
            obs = curves["obs"].get(dates[i])
            if obs is None: continue
            o, p = obs[idx_pm], mat[i, idx_pm]
            ok = np.isfinite(o) & np.isfinite(p)
            if ok.sum() >= 3:
                errs.append(p[ok] - o[ok])
                pks.append(np.nanmax(p[ok]) - np.nanmax(o[ok]))
        if not errs: return np.nan, np.nan, np.nan
        ea = np.concatenate(errs)
        return float(np.mean(np.abs(ea))), float(np.mean(ea)), float(np.mean(np.abs(pks)))

    def calib(mask):
        in50, in80, w50, w80 = [], [], [], []
        for i in np.where(mask)[0]:
            obs = curves["obs"].get(dates[i])
            if obs is None: continue
            o = obs[idx_pm]
            ok = np.isfinite(o)
            lo25, hi75 = pred_p25[i, idx_pm][ok], pred_p75[i, idx_pm][ok]
            lo10, hi90 = pred_p10[i, idx_pm][ok], pred_p90[i, idx_pm][ok]
            in50.append((o[ok] >= lo25) & (o[ok] <= hi75))
            in80.append((o[ok] >= lo10) & (o[ok] <= hi90))
            w50.append(hi75 - lo25)
            w80.append(hi90 - lo10)
        return (
            float(np.concatenate(in50).mean() * 100),
            float(np.concatenate(w50).mean()),
            float(np.concatenate(in80).mean() * 100),
            float(np.concatenate(w80).mean()),
        )

    cov50, wid50, cov80, wid80 = calib(m_maest)
    cov50_all, _, cov80_all, _ = calib(m_all)
    m1, b1, p1 = score(pred_med, m_maest)
    m2, b2, p2 = score(pred_med, m_frot)
    m3, b3, p3 = score(pred_med, m_rot)
    print(f"    -> Curve ({label}): Maest MAE={m1:.2f} (Bias={b1:+.2f}) | Forte+Rot MAE={m2:.2f} (Bias={b2:+.2f}, Pk={p2:.2f}) | Rot MAE={m3:.2f} | Calib Maest IQR={cov50:.1f}% (w={wid50:.1f}kn) p10-90={cov80:.1f}% (w={wid80:.1f}kn) | All={cov50_all:.1f}%/{cov80_all:.1f}%", flush=True)
    return {"label": label, "mae_maest": m1, "bias_maest": b1, "mae_frot": m2, "bias_frot": b2, "pk_frot": p2, "mae_rot": m3, "cov50": cov50, "wid50": wid50, "cov80": cov80, "wid80": wid80, "cov50_all": cov50_all, "cov80_all": cov80_all}


def compute_inner_oof_proba(df_tr, f_common, f_bif, y_tr, n_inner=4, use_specialist=True):
    """True inner-OOF Stage-1 probabilities on training fold so conformal calibration sees realistic Stage-1 errors."""
    n = len(df_tr)
    P_oof = np.zeros((n, len(CLASSES)))
    in_folds = np.zeros(n, dtype=int)
    for k in range(len(CLASSES)):
        idxs = np.where(y_tr == k)[0]
        for j, idx in enumerate(idxs):
            in_folds[idx] = j % n_inner
    for fi in range(n_inner):
        itr = in_folds != fi
        ite = in_folds == fi
        clf = RegularizedSoftmaxClassifier(l2=5.0, class_power=0.45).fit(df_tr.loc[itr, f_common].values, y_tr[itr])
        P_te = clf.predict_proba(df_tr.loc[ite, f_common].values)
        if use_specialist and f_bif:
            bif_tr = itr & np.isin(y_tr, [3, 4])
            P_te = apply_bifurcation_specialist(P_te, df_tr.loc[bif_tr, f_bif].values, (y_tr[bif_tr] == 4).astype(int), df_tr.loc[ite, f_bif].values)
        P_oof[ite] = P_te
    return P_oof


def main():
    print("[1/5] Loading causal 2025+2026 dataset + FULL 2025+2026 ICON-2I-EPS (20 members)...", flush=True)
    df, curves = build_causal_dataset_v2()

    # Check 2025 + 2026 EPS summary across ALL 27 bifurcation days!
    eps_sub = df[df["has_eps"] > 0.5].copy()
    print(f"\n[2/5] FULL 2025+2026 ICON-2I-EPS (21Z D-1) DIAGNOSTICS (n={len(eps_sub)} days):")
    print(eps_sub.groupby("regime")[["eps_ws_mean_15h", "eps_spread_15h", "eps_nw_frac_15h", "eps_ne_frac_15h", "eps_bimodal_15h", "eps_ene_mean_15h"]].agg(["count", "median"]).round(2).to_string())

    bif_eps = eps_sub[eps_sub["regime"].isin(["maestrale_rotazione", "no_rotazione"])]
    y_b = (bif_eps["regime"] == "no_rotazione").astype(int).values
    print(f"\n  2025+2026 EPS Univariate AUC on NO_ROTAZIONE (n={(y_b==1).sum()}) vs ROTAZIONE (n={(y_b==0).sum()}):")
    for c in ["eps_nw_frac_15h", "eps_ne_frac_15h", "eps_ene_mean_15h", "eps_ws_mean_15h", "eps_spread_15h", "eps_bimodal_15h", "eps_ws_mean_12h", "as07_ene_300m_off", "as07_ene_700m_off", "vada_ene_am", "vada_gspread_10_1130"]:
        a = safe_auc(y_b, bif_eps[c].values)
        d = "↑" if a >= 0.5 else "↓"
        print(f"    AUC={max(a, 1-a):.3f} ({d}) | {c:22s} | NoRot med={bif_eps[y_b==1][c].median():6.2f} vs Rot med={bif_eps[y_b==0][c].median():6.2f}")

    # ==========================================================================
    # CAUSAL FEATURE SETS v2 (explicit directional vada_ene_am & vada_sw_am)
    # ==========================================================================
    F_H0 = [
        "ar25_ws_pk", "ar25_gust_pk", "ar25_gspread_pk", "ar25_nw_pm", "ar25_ene_am",
        "ar25_ws_am", "ar25_dt_diurn", "ar25_rad_am", "ar25_cld_am", "ar25_dmslp_07_15",
        "icon_ws_pk", "icon_nw_pm", "icon_ws_am", "icon_dt_diurn", "icon_rad_am",
        "mol_ws_pk", "mol_nw_pm",
    ]
    F_H1 = F_H0 + [
        "as07_ws_300m_off", "as07_ene_300m_off", "as07_ws_700m_off", "as07_ene_700m_off",
        "as07_ws_10m_gorg", "as07_inv300_vada", "as07_dp_gorg_vada", "as07_lapse_2m_850", "as07_ene_850",
        "vada_ene_am", "vada_sw_am", "vada_ene_am_max", "vada_ne_am_frac", "vada_nw_am_frac",
        "vada_rh_09h", "vada_gspread_07_10", "vada_dp_06_09", "vada_rad_07_10_cs",
    ]
    F_H2 = F_H1 + [
        "vada_rh_11h", "vada_gspread_10_1130", "vada_ws_10_1130",
        "vada_ne_10_1130", "vada_nw_10_1130", "vada_rad_07_1130_cs",
    ]
    F_26_EXTRA = {
        "H0": ["pk_WRF15", "wrf12z_ws_pk", "wrf12z_nw_mean", "wrf_hpbl_inl_13h", "wrf_dt_inl_sst_13h", "wrf_dp_gorg_vada_13h", "wrf_swdown_vada_13h"],
        "H1": ["pk_WRF15", "wrf12z_nw_mean", "wrf_hpbl_inl_13h", "wrf_dp_gorg_vada_13h",
               "as10_ws_300m_off", "as10_ene_300m_off", "as10_ene_10m_vada", "as10_nw_10m_vada", "as10_dt_land_sea",
               "sir_gorgona_ws_09", "sir_gorgona_ene_09", "sir_volterra_ene_09", "sir_montecat_ws_07",
               "sir_montecat_ene_09", "sir_santermo_ene_07", "sir_quercia_ws_09", "sir_dp_gorg_cec_09", "mnw_inland_rad_am"],
        "H2": ["pk_WRF15", "wrf12z_nw_mean", "wrf_hpbl_inl_13h", "wrf_dp_gorg_vada_13h",
               "as10_ws_300m_off", "as10_ene_300m_off", "as10_ene_10m_vada", "as10_nw_10m_vada",
               "sir_gorgona_ws_09", "sir_gorgona_ene_09", "sir_volterra_ene_09", "sir_montecat_ws_07",
               "sir_montecat_ene_09", "sir_santermo_ene_07", "sir_quercia_ws_09", "sir_dp_gorg_cec_09", "mnw_inland_rad_am"],
    }

    # Bifurcation Specialist feature sets: (A) WITHOUT EPS (ablation baseline) and (B) WITH ICON-2I-EPS
    F_BIF_NOEPS = {
        "H0": ["ar25_ene_am", "ar25_nw_pm", "icon_nw_pm", "ar25_dmslp_07_15", "ar25_dt_diurn"],
        "H1": ["as07_ene_300m_off", "as07_ene_700m_off", "as07_ene_850", "as07_dp_gorg_vada", "vada_ene_am", "vada_ene_am_max", "ar25_nw_pm"],
        "H2": ["as07_ene_300m_off", "as07_ene_700m_off", "vada_ene_am", "vada_gspread_10_1130", "vada_ne_10_1130", "vada_rh_11h", "ar25_nw_pm"],
    }
    EPS_FEATS = ["eps_nw_frac_15h", "eps_ne_frac_15h", "eps_ene_mean_15h", "eps_ws_mean_15h", "eps_spread_15h", "eps_bimodal_15h"]
    F_BIF_EPS = {k: EPS_FEATS + v for k, v in F_BIF_NOEPS.items()}

    # ==========================================================================
    # [3A/5] STRICT CROSS-YEAR BLIND VALIDATION (Train 2025 -> Blind 2026 & vv.)
    # ==========================================================================
    print("\n[3A/5] STRICT CROSS-YEAR BLIND VALIDATION (with Leak-Free Bifurcation Specialist + Conformal Bands):", flush=True)
    df25 = df[df["year"] == 2025].reset_index(drop=True)
    df26 = df[df["year"] == 2026].reset_index(drop=True)
    s1_rows, s2_rows = [], []

    for tr_name, te_name, d_tr, d_te in [("2025", "BLIND 2026", df25, df26), ("2026", "BLIND 2025", df26, df25)]:
        y_tr, y_te = d_tr["y_idx"].values, d_te["y_idx"].values
        for hcode, f_common in [("H0", F_H0), ("H1", F_H1), ("H2", F_H2)]:
            f_bif = F_BIF_EPS[hcode]
            clf = RegularizedSoftmaxClassifier(l2=5.0, class_power=0.45).fit(d_tr[f_common].values, y_tr)
            P_te_base = clf.predict_proba(d_te[f_common].values)
            bif_tr = np.isin(y_tr, [3, 4])
            P_te = apply_bifurcation_specialist(P_te_base, d_tr.loc[bif_tr, f_bif].values, (y_tr[bif_tr] == 4).astype(int), d_te[f_bif].values)
            s1_rows.append(eval_stage1(y_te, P_te, f"{te_name} | {hcode}"))
            if hcode == "H1":
                P_tr_oof = compute_inner_oof_proba(d_tr, f_common, f_bif, y_tr)
                s2 = CalibratedTwoStageCurveModel(alpha=20.0).fit(d_tr, P_tr_oof, curves)
                m_, l25_, h75_, l10_, h90_, _ = s2.predict(d_te, P_te, curves)
                s2_rows.append(eval_stage2(d_te, m_, l25_, h75_, l10_, h90_, curves, f"{te_name} | {hcode} (c50={s2.c50:.2f},c80={s2.c80:.2f})"))

    # ==========================================================================
    # [3B/5] POOLED 2025+2026 STRATIFIED 5-FOLD OOF CV (No-EPS Ablation vs +EPS)
    # ==========================================================================
    print("\n[3B/5] POOLED 2025+2026 (n=415) STRATIFIED 5-FOLD OOF CV (+ 2026 FULL-STACK BLEND + CONFORMAL):", flush=True)
    n = len(df)
    y_all = df["y_idx"].values
    folds = np.zeros(n, dtype=int)
    for (yr, k), idxs in df.groupby(["year", "y_idx"]).groups.items():
        for j, idx in enumerate(sorted(idxs)):
            folds[idx] = j % 5

    oof_store = {}  # horizon -> (P, med, p25, p75, p10, p90, nw)
    oof_noeps = {}

    for hcode, f_common in [("H0", F_H0), ("H1", F_H1), ("H2", F_H2)]:
        f_bif_eps   = F_BIF_EPS[hcode]
        f_bif_noeps = F_BIF_NOEPS[hcode]
        f_26 = f_common + F_26_EXTRA[hcode]

        P_oof       = np.zeros((n, len(CLASSES)))
        P_oof_noeps = np.zeros((n, len(CLASSES)))
        med_o = np.zeros((n, len(HOURS_CURVE)))
        p25_o = np.zeros((n, len(HOURS_CURVE)))
        p75_o = np.zeros((n, len(HOURS_CURVE)))
        p10_o = np.zeros((n, len(HOURS_CURVE)))
        p90_o = np.zeros((n, len(HOURS_CURVE)))
        nw_o  = np.zeros((n, len(HOURS_CURVE)))

        c50s, c80s = [], []
        for f in range(5):
            tr = folds != f
            te = folds == f
            df_tr = df.loc[tr].reset_index(drop=True)
            df_te = df.loc[te].reset_index(drop=True)
            y_tr  = y_all[tr]

            # 1) Pooled 2025+2026 5-class classifier (sees 7-8 no_rotazione + 14-15 rotazione in EVERY fold!)
            clf_pool = RegularizedSoftmaxClassifier(l2=5.0, class_power=0.45).fit(df_tr[f_common].values, y_tr)
            P_te_pool = clf_pool.predict_proba(df_te[f_common].values)

            # 2) For 2026 test rows, blend pooled model (0.45) + 2026 full-stack SIR/WRF/ASSIM10h model (0.55)
            tr26 = tr & (df["year"].values == 2026)
            te26_local = (df_te["year"].values == 2026)
            if tr26.sum() >= 50 and te26_local.any():
                clf_26 = RegularizedSoftmaxClassifier(l2=6.0, class_power=0.35).fit(df.loc[tr26, f_26].values, y_all[tr26])
                P_te_26 = clf_26.predict_proba(df_te[f_26].values)
                P_te_base = P_te_pool.copy()
                P_te_base[te26_local] = 0.45 * P_te_pool[te26_local] + 0.55 * P_te_26[te26_local]
                # Preserve pooled no_rotazione anchor (2026-only has only 1-2 training examples)
                P_te_base[te26_local, 4] = np.maximum(P_te_base[te26_local, 4], 0.85 * P_te_pool[te26_local, 4])
                P_te_base[te26_local] /= P_te_base[te26_local].sum(axis=1, keepdims=True)
            else:
                P_te_base = P_te_pool

            # 3) Leak-free Bifurcation Specialist: (A) ablation without EPS vs (B) with 2025+2026 EPS
            bif_tr = np.isin(y_tr, [3, 4])
            P_te_noeps = apply_bifurcation_specialist(P_te_base, df_tr.loc[bif_tr, f_bif_noeps].values, (y_tr[bif_tr] == 4).astype(int), df_te[f_bif_noeps].values)
            P_te_eps   = apply_bifurcation_specialist(P_te_base, df_tr.loc[bif_tr, f_bif_eps].values,   (y_tr[bif_tr] == 4).astype(int), df_te[f_bif_eps].values)
            P_oof_noeps[te] = P_te_noeps
            P_oof[te]       = P_te_eps

            # 4) Stage 2 Conformal Calibrated Curve Model (fit strictly on training fold with true inner-OOF P_tr!)
            P_tr_oof = compute_inner_oof_proba(df_tr, f_common, f_bif_eps, y_tr, n_inner=4, use_specialist=True)
            s2 = CalibratedTwoStageCurveModel(alpha=20.0).fit(df_tr, P_tr_oof, curves)
            c50s.append(s2.c50); c80s.append(s2.c80)
            m_, l25_, h75_, l10_, h90_, nw_ = s2.predict(df_te, P_te_eps, curves)
            med_o[te], p25_o[te], p75_o[te], p10_o[te], p90_o[te], nw_o[te] = m_, l25_, h75_, l10_, h90_, nw_

        oof_store[hcode] = (P_oof, med_o, p25_o, p75_o, p10_o, p90_o, nw_o)
        oof_noeps[hcode] = P_oof_noeps

        print(f"\n  === HORIZON {hcode} (conformal scales c50={np.mean(c50s):.2f}, c80={np.mean(c80s):.2f}) ===", flush=True)
        s1_rows.append(eval_stage1(y_all, P_oof_noeps, f"POOL NO-EPS (415) | {hcode}"))
        s1_rows.append(eval_stage1(y_all, P_oof,       f"POOL 25+26+EPS(415) | {hcode}"))
        s2_rows.append(eval_stage2(df, med_o, p25_o, p75_o, p10_o, p90_o, curves, f"POOL 25+26 | {hcode}"))
        m26 = (df["year"].values == 2026)
        m25 = (df["year"].values == 2025)
        s1_rows.append(eval_stage1(y_all[m26], P_oof[m26], f"2026 GOLD  (201) | {hcode}"))
        s2_rows.append(eval_stage2(df[m26].reset_index(drop=True), med_o[m26], p25_o[m26], p75_o[m26], p10_o[m26], p90_o[m26], curves, f"2026 GOLD  | {hcode}"))
        s1_rows.append(eval_stage1(y_all[m25], P_oof[m25], f"2025 POOL  (214) | {hcode}"))
        s2_rows.append(eval_stage2(df[m25].reset_index(drop=True), med_o[m25], p25_o[m25], p75_o[m25], p10_o[m25], p90_o[m25], curves, f"2025 POOL  | {hcode}"))

    # Check false alarms specifically on non-bifurcation days that HAVE EPS (June 2026 control days!)
    ctrl_eps = (df["has_eps"] > 0.5) & (~df["regime"].isin(["maestrale_rotazione", "no_rotazione"]))
    if ctrl_eps.any():
        p_ctrl = oof_store["H1"][0][ctrl_eps]
        fp_ctrl = int((np.argmax(p_ctrl, axis=1) == 4).sum())
        print(f"\n  [ANTI-LEAKAGE CHECK] Non-bifurcation control days with EPS (n={int(ctrl_eps.sum())}): False NoRot alarms = {fp_ctrl}/{int(ctrl_eps.sum())}", flush=True)

    # Print Confusion Matrices for Pooled 2025+2026 H1 & H2 AND 2026 Gold H1 & H2
    for hcode in ["H1", "H2"]:
        P_o = oof_store[hcode][0]
        pred_c = pd.Series([CLASSES[i] for i in np.argmax(P_o, axis=1)], name="pred")
        print(f"\n  Confusion Matrix POOLED 2025+2026 OOF ({hcode}, n=415):")
        print(pd.crosstab(df["regime"], pred_c, margins=True).to_string())
        m26 = (df["year"].values == 2026)
        print(f"\n  Confusion Matrix 2026 GOLD OOF ({hcode}, n=201):")
        print(pd.crosstab(df.loc[m26, "regime"].values, pred_c[m26].values, rownames=["true"], colnames=["pred"], margins=True).to_string())

    # Spot-check on all key 2025 + 2026 diagnostic days
    print("\n  === SPOT-CHECK ON KEY 2025+2026 DIAGNOSTIC DAYS (v2 OOF) ===")
    for sd in ["2026-04-30", "2026-05-01", "2026-05-08", "2026-07-22", "2026-06-22", "2025-04-01", "2025-05-16", "2025-06-17", "2025-06-18", "2025-10-01"]:
        idxs = df.index[df["date"] == sd].tolist()
        if not idxs: continue
        i = idxs[0]
        r = df.iloc[i]
        p_h0 = oof_store["H0"][0][i]
        p_h1 = oof_store["H1"][0][i]
        p_h2 = oof_store["H2"][0][i]
        fmt = lambda p: f"{CLASSES[int(np.argmax(p))].replace('maestrale_','M.')}({p.max()*100:.0f}%) [Rot={p[3]*100:.0f}%,NR={p[4]*100:.0f}%]"
        print(f"    {sd} (true={r['regime']:19s}) | H0: {fmt(p_h0):34s} | H1: {fmt(p_h1):34s} | H2: {fmt(p_h2)}")

    # ==========================================================================
    # [4/5] GENERATE v2 BENCHMARK + CALIBRATION + CASE STUDIES FIGURES
    # ==========================================================================
    print("\n[4/5] Generating v2 figures & updated Explorer...", flush=True)
    s1_df = pd.DataFrame(s1_rows)
    s2_df = pd.DataFrame(s2_rows)
    s1_df.to_csv(os.path.join(OUT_DIR, "profiler_v2_stage1_metrics.csv"), index=False)
    s2_df.to_csv(os.path.join(OUT_DIR, "profiler_v2_stage2_metrics.csv"), index=False)

    # FIGURE 1: v1 vs v2 Comparison (2025+2026 EPS Separation, Band Calibration, Rare-Class Recall)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: 2025+2026 ICON-2I-EPS Separation on ALL Bifurcation Days
    ax = axes[0]
    b_rot = bif_eps[bif_eps["regime"] == "maestrale_rotazione"]
    b_nr  = bif_eps[bif_eps["regime"] == "no_rotazione"]
    ax.scatter(b_rot["eps_nw_frac_15h"] * 100, b_rot["eps_ene_mean_15h"], c="#9333ea", s=85, marker="o", edgecolors="white", lw=0.6, label=f"Maestrale Rotazione (n={len(b_rot)})")
    ax.scatter(b_nr["eps_nw_frac_15h"] * 100,  b_nr["eps_ene_mean_15h"],  c="#dc2626", s=110, marker="X", edgecolors="white", lw=0.6, label=f"No Rotazione (n={len(b_nr)})")
    for sd, dx, dy in [("2026-04-30", 2.0, 0.4), ("2026-05-01", 2.0, -1.1), ("2025-06-17", 2.0, 0.4), ("2025-06-18", -14.0, 0.6)]:
        row = bif_eps[bif_eps["date"] == sd]
        if len(row):
            ax.annotate(sd[2:], (row["eps_nw_frac_15h"].iloc[0]*100 + dx, row["eps_ene_mean_15h"].iloc[0] + dy), fontsize=7.5, fontweight="bold")
    ax.axhline(6.0, color="#dc2626", ls="--", lw=1, alpha=0.55)
    ax.axvline(15.0, color="#9333ea", ls="--", lw=1, alpha=0.55)
    ax.set_xlabel("% Membri ICON-2I-EPS (20m) con vento NW alle 15:00")
    ax.set_ylabel("Media Ensemble ENE a Vada alle 15:00 (kn)")
    ax.set_title(f"A) ICON-2I-EPS (21Z D-1) su 2025+2026 (n={len(bif_eps)} gg)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25); ax.legend(fontsize=8)

    # Panel B: Band Calibration v1 (uncalibrated) vs v2 (conformal)
    ax = axes[1]
    h1_26 = s2_df[s2_df["label"] == "2026 GOLD  | H1"].iloc[0]
    h1_pl = s2_df[s2_df["label"] == "POOL 25+26 | H1"].iloc[0]
    cats = ["IQR Coverage\n(Target 50%)", "p10–p90 Coverage\n(Target 80%)"]
    v1_vals = [76.0, 95.0]
    v2_26   = [h1_26["cov50"], h1_26["cov80"]]
    v2_pl   = [h1_pl["cov50"], h1_pl["cov80"]]
    xs = np.arange(2); w = 0.25
    ax.bar(xs - w, v1_vals, w, color="#94a3b8", label="v1 (non calibrato)")
    ax.bar(xs,     v2_pl,   w, color="#7c3aed", label=f"v2 Conformal 25+26 (w={h1_pl['wid50']:.1f}/{h1_pl['wid80']:.1f} kn)")
    ax.bar(xs + w, v2_26,   w, color="#059669", label=f"v2 Conformal 2026 (w={h1_26['wid50']:.1f}/{h1_26['wid80']:.1f} kn)")
    ax.axhline(50, color="#0f172a", ls=":", lw=1.2)
    ax.axhline(80, color="#0f172a", ls="--", lw=1.2)
    for j, vals in enumerate([v1_vals, v2_pl, v2_26]):
        for xi, v in zip(xs + (j - 1) * w, vals):
            ax.text(xi, v + 1.8, f"{v:.0f}%", ha="center", fontsize=8, fontweight="bold" if j > 0 else "normal")
    ax.set_xticks(xs); ax.set_xticklabels(cats)
    ax.set_ylim(0, 126); ax.set_ylabel("% Ore Reali Vada dentro la Banda")
    ax.set_title("B) Calibrazione Bande Conformal (Orizzonte H1)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25); ax.legend(fontsize=7.3, loc="upper left", framealpha=0.92)

    # Panel C: Rare-Class Recall & Accuracy (v1 2026-only vs v2 Pooled 2025+2026 + EPS)
    ax = axes[2]
    s1_h1_26 = s1_df[s1_df["label"] == "2026 GOLD  (201) | H1"].iloc[0]
    s1_h1_pl = s1_df[s1_df["label"] == "POOL 25+26+EPS(415) | H1"].iloc[0]
    metrics = ["Acc. 5 cl.", "Recall Rot.", "Recall NoRot", "AUC NR/Rot"]
    v1_m   = [75.6, 75.0, 0.0, 93.8]
    v2_mpl = [s1_h1_pl["acc"]*100, s1_h1_pl["rec_rot"]*100, s1_h1_pl["rec_nr"]*100, s1_h1_pl["auc_nr"]*100]
    v2_m26 = [s1_h1_26["acc"]*100, s1_h1_26["rec_rot"]*100, s1_h1_26["rec_nr"]*100, s1_h1_26["auc_nr"]*100]
    xs = np.arange(4); w = 0.27
    ax.bar(xs - w, v1_m,   w, color="#94a3b8", label="v1 (solo 2026)")
    ax.bar(xs,     v2_mpl, w, color="#7c3aed", label="v2 Pooled 25+26+EPS")
    ax.bar(xs + w, v2_m26, w, color="#059669", label="v2 su 2026 Gold")
    for j, vals in enumerate([v1_m, v2_mpl, v2_m26]):
        for xi, v in zip(xs + (j - 1) * w, vals):
            y_off = 4.2 if (j == 1 and v >= 99.5) else 1.8
            ax.text(xi, v + y_off, f"{v:.0f}%", ha="center", fontsize=7.0, fontweight="bold" if j > 0 else "normal")
    ax.set_xticks(xs); ax.set_xticklabels(metrics, fontsize=8.5)
    ax.set_ylim(0, 128); ax.set_ylabel("%")
    ax.set_title("C) Salto su Regimi Rari (Orizzonte H1 09:30 OOF)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25); ax.legend(fontsize=7.3, loc="upper left", ncol=2, framealpha=0.92)

    fig.suptitle("Prototipo v2: Ramo No-Rotazione Pooled 2025+2026 + ICON-2I-EPS + Bande Conformal", fontsize=12.2, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "fig_profiler_v2_upgrades.png"), dpi=150)
    plt.close()

    # FIGURE 2: 6 Case Studies showing v2 upgrades on key 2025+2026 bifurcation days + tighter conformal bands
    sample_days = [
        ("2026-05-08", "Rotazione (08/05/26)"),
        ("2026-07-22", "Rotazione (22/07/26)"),
        ("2026-04-30", "No Rotazione (30/04/26)"),
        ("2026-05-01", "No Rotazione (01/05/26)"),
        ("2025-06-17", "No Rotazione (17/06/25)"),
        ("2025-06-18", "Rotazione (18/06/25)"),
    ]
    P_h1, m_h1, l25_h1, h75_h1, l10_h1, h90_h1, _ = oof_store["H1"]
    d_to_i = {d: i for i, d in enumerate(df["date"])}
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True, sharey=True)
    for ax, (sd, stitle) in zip(axes.flat, sample_days):
        if sd not in d_to_i: continue
        i = d_to_i[sd]
        obs_c = curves["obs"].get(sd, np.full(len(HOURS_CURVE), np.nan))
        ar_c  = curves["AR25"].get(sd, np.full(len(HOURS_CURVE), np.nan))
        ic_c  = curves["ICON"].get(sd, np.full(len(HOURS_CURVE), np.nan))
        ax.fill_between(HOURS_CURVE, l10_h1[i], h90_h1[i], color="#7c3aed", alpha=0.12, label="p10–p90 (80% cal.)")
        ax.fill_between(HOURS_CURVE, l25_h1[i], h75_h1[i], color="#7c3aed", alpha=0.28, label="IQR (50% cal.)")
        ax.plot(HOURS_CURVE, m_h1[i], color="#7c3aed", lw=2.6, label="Profilatore v2 (H1 09:30)")
        ax.plot(HOURS_CURVE, obs_c, "o-", color="#0f172a", lw=2.4, ms=4, label="Vada REALE (1h roll)")
        ax.plot(HOURS_CURVE, ar_c, "--", color="#0284c7", lw=1.4, alpha=0.85, label="AROME 2.5 nudo")
        ax.plot(HOURS_CURVE, ic_c, ":", color="#64748b", lw=1.3, alpha=0.85, label="ICON-2I nudo")
        p = P_h1[i]
        top_r = CLASSES[int(np.argmax(p))].replace("maestrale_", "M.")
        ax.set_title(f"{stitle} | v2 H1: {top_r} ({p.max()*100:.0f}%)", fontsize=9.8, fontweight="bold")
        ax.set_xlim(8, 20); ax.set_ylim(0, 28); ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7.3, loc="upper left")
    for ax in axes[1, :]: ax.set_xlabel("Ora solare italiana (Etc/GMT-1)")
    for ax in axes[:, 0]: ax.set_ylabel("Vento medio (kn)")
    fig.suptitle("Prototipo v2 (Orizzonte H1 09:30, Out-of-Fold 2025+2026) — Biforcazione Rotazione/No-Rotazione & Bande Calibrate", fontsize=12.2, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(OUT_DIR, "fig_profiler_v2_cases.png"), dpi=150)
    plt.close()

    # ==========================================================================
    # [5/5] REBUILD INTERACTIVE EXPLORER HTML WITH v2 POOLED+EPS+CONFORMAL DATA
    # ==========================================================================
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import profiler_v1_2025_2026 as p1

    def r1(arr): return [None if (v is None or not np.isfinite(v)) else round(float(v), 1) for v in arr]
    def rp(arr): return [round(float(v) * 100, 1) for v in arr]
    def rv(val): return None if (val is None or pd.isna(val) or not np.isfinite(val)) else round(float(val), 2)

    payload_days = []
    for i, row in df.iterrows():
        d = row["date"]
        yr = int(row["year"])
        horizons = {}
        for hcode in ["H0", "H1", "H2"]:
            P_, m_, l25_, h75_, l10_, h90_, nw_ = oof_store[hcode]
            horizons[hcode] = {
                "p": rp(P_[i]), "med": r1(m_[i]),
                "p25": r1(l25_[i]), "p75": r1(h75_[i]),
                "p10": r1(l10_[i]), "p90": r1(h90_[i]), "nw": rp(nw_[i]),
            }
        sig = {
            "ar25_pk": rv(row.get("ar25_ws_pk")),
            "wrf_pk":  rv(row.get("pk_WRF15")),
            "mol_pk":  rv(row.get("mol_ws_pk")),
            "as07_300": rv(row.get("as07_ene_300m_off")),
            "as10_300": rv(row.get("as10_ene_300m_off")),
            "as07_dp":  rv(row.get("as07_dp_gorg_vada")),
            "wrf_hpbl": rv(row.get("wrf_hpbl_inl_13h")),
            "sir_gorg": rv(row.get("sir_gorgona_ene_09")),
            "sir_volt": rv(row.get("sir_volterra_ene_09")),
            "sir_mont": rv(row.get("sir_montecat_ene_09")),
            "vada_rh":  rv(row.get("vada_rh_11h")),
            "vada_gsp": rv(row.get("vada_gspread_10_1130")),
            "eps_nw":   rv(row.get("eps_nw_frac_15h")),
            "eps_std":  rv(row.get("eps_ws_std_15h")),
        }
        payload_days.append({
            "d": d, "yr": yr, "reg": row["regime"],
            "tag": f"v2 OOF Pooled+EPS ({yr})",
            "t_rot": "" if pd.isna(row.get("t_rotazione")) else str(row.get("t_rotazione")),
            "t_ws":  "" if pd.isna(row.get("t_win_start")) else str(row.get("t_win_start")),
            "t_we":  "" if pd.isna(row.get("t_win_end")) else str(row.get("t_win_end")),
            "obs": r1(curves["obs"].get(d, np.full(len(HOURS_CURVE), np.nan))),
            "wd":  r1(curves["wd"].get(d, np.full(len(HOURS_CURVE), np.nan))),
            "ar25": r1(curves["AR25"].get(d, np.full(len(HOURS_CURVE), np.nan))),
            "icon": r1(curves["ICON"].get(d, np.full(len(HOURS_CURVE), np.nan))),
            "wrf":  r1(curves["WRF15"].get(d, np.full(len(HOURS_CURVE), np.nan))),
            "mol":  r1(curves["MOLOCH"].get(d, np.full(len(HOURS_CURVE), np.nan))),
            "h": horizons, "sig": sig,
        })

    payload_days.sort(key=lambda x: (-x["yr"], x["d"]))
    html = p1.build_explorer_html(payload_days, s1_df, s2_df)
    html = html.replace("Profilatore Vento Vada v1", "Profilatore Vento Vada v2")
    html = html.replace(
        "2026 OOF 5-Fold Full-Stack (NWP + ASSIM 3D + 6 SIR/MNW) · 2025 Blind Test (addestrato solo su 2026)",
        "Pooled 2025+2026 OOF 5-Fold · Ramo No-Rotazione + ICON-2I-EPS (20 membri) · Bande Conformal (50% / 80%)"
    )
    html = html.replace("2026 (OOF Full-Stack)", "2026 Gold (v2 Pooled+SIR+EPS)")
    html = html.replace("2025 (Blind Test)", "2025 (v2 Pooled+EPS)")
    html = html.replace("Profilatore v1 (p50 + IQR / p10-90)", "Profilatore v2 (p50 + IQR 50% / p10-90 80% Conformal)")
    html = html.replace(
        '<option value="maestrale_rotazione" selected>Solo Rotazione</option>',
        '<option value="bif" selected>Biforcazione (Rot + NoRot · 27 gg)</option>\n      <option value="maestrale_rotazione">Solo Rotazione</option>'
    )
    html = html.replace(
        '(rg === "all" || x.reg === rg)',
        '(rg === "all" || (rg === "bif" ? (x.reg === "maestrale_rotazione" || x.reg === "no_rotazione") : x.reg === rg))'
    )
    html = html.replace('<option value="2026" selected>', '<option value="2026">')
    html = html.replace('<option value="all">2025 + 2026 (415 gg)</option>', '<option value="all" selected>2025 + 2026 (415 gg)</option>')
    out_html = os.path.join(OUT_DIR, "vada_profilatore_v2_explorer.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Saved {out_html} ({os.path.getsize(out_html)/1024:.0f} KB)", flush=True)


if __name__ == "__main__":
    main()

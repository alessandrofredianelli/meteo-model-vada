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
HOURS_CURVE = list(range(8, 21))  # 08:00 -> 20:00 solar (Etc/GMT-1)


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


# ==============================================================================
# 1. PURE NUMPY/SCIPY REGULARIZED MULTINOMIAL LOGISTIC REGRESSION & RIDGE
# ==============================================================================
class RegularizedSoftmaxClassifier:
    """L2-regularized multinomial logistic regression with median imputation & z-score scaling inside fit()."""
    def __init__(self, l2=3.0, class_power=0.35):
        self.l2 = l2
        self.class_power = class_power
        self.med = None
        self.mu = None
        self.sd = None
        self.W = None
        self.b = None

    def _transform(self, X):
        X = np.asarray(X, dtype=float)
        X_imp = np.where(np.isnan(X), self.med, X)
        Z = (X_imp - self.mu) / self.sd
        return np.clip(Z, -5.0, 5.0)

    def fit(self, X, y_idx):
        X = np.asarray(X, dtype=float)
        self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        X_imp = np.where(np.isnan(X), self.med, X)
        self.mu = np.mean(X_imp, axis=0)
        self.sd = np.std(X_imp, axis=0)
        self.sd = np.where(self.sd < 1e-6, 1.0, self.sd)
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
            # Weighted cross-entropy + L2 on W only
            nll = -np.sum(sw[:, None] * Y * np.log(np.clip(P, 1e-12, 1.0))) / n
            reg = 0.5 * self.l2 * np.sum(W * W) / n
            diff = (sw[:, None] * (P - Y)) / n
            gW = Z.T @ diff + (self.l2 / n) * W
            gb = np.sum(diff, axis=0)
            return nll + reg, np.concatenate([gW.ravel(), gb])

        res = minimize(loss_grad, np.zeros(d * K + K), method="L-BFGS-B", jac=True, options={"maxiter": 400})
        self.W = res.x[: d * K].reshape(d, K)
        self.b = res.x[d * K :]
        return self

    def predict_proba(self, X):
        Z = self._transform(X)
        return softmax(Z @ self.W + self.b)


class SimpleRidge:
    """L2-regularized linear regression with median imputation & z-score scaling inside fit()."""
    def __init__(self, alpha=15.0):
        self.alpha = alpha
        self.med = None
        self.mu = None
        self.sd = None
        self.coef = None
        self.intercept = 0.0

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
        self.sd = np.std(X_imp, axis=0)
        self.sd = np.where(self.sd < 1e-6, 1.0, self.sd)
        Z = np.clip((X_imp - self.mu) / self.sd, -5.0, 5.0)
        self.intercept = float(np.mean(y))
        yc = y - self.intercept
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.coef = np.linalg.solve(A, Z.T @ yc)
        return self

    def predict(self, X):
        Z = self._transform(X)
        return np.clip(self.intercept + Z @ self.coef, 0.0, 40.0)


# ==============================================================================
# 2. BUILD STRICTLY CAUSAL UNIFIED 2025 + 2026 DATASET
# ==============================================================================
def build_causal_dataset():
    print("[1/5] Building strictly causal 2025+2026 multi-horizon dataset (Etc/GMT-1)...", flush=True)
    db = pd.read_csv(os.path.join(DATA_DIR, "vada_lamma_regimes_db_2022_2026_auto.csv"))
    db = db[db["year"].isin([2025, 2026]) & db["regime"].isin(CLASSES)].copy().sort_values("date").reset_index(drop=True)
    dates_set = set(db["date"])

    # --- A. VADA LaMMA 15-min (strictly causal windows + hourly ground truth) ---
    obs = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
    obs["dt"] = pd.to_datetime(obs["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    c_ws = next(c for c in obs.columns if "Vento_Media" in c)
    c_wg = next(c for c in obs.columns if "Vento_Massima" in c)
    c_wd = next(c for c in obs.columns if "Direzione" in c)
    c_p  = next(c for c in obs.columns if "Pressione" in c)
    c_rh = next(c for c in obs.columns if "Umidit" in c)
    c_r  = next(c for c in obs.columns if "Radiazione" in c)

    vdf = pd.DataFrame({
        "dt": obs["dt"],
        "ws": pd.to_numeric(obs[c_ws], errors="coerce") * MS_TO_KN,
        "wg": pd.to_numeric(obs[c_wg], errors="coerce") * MS_TO_KN,
        "wd": pd.to_numeric(obs[c_wd], errors="coerce"),
        "p":  pd.to_numeric(obs[c_p], errors="coerce"),
        "rh": pd.to_numeric(obs[c_rh], errors="coerce"),
        "rad": pd.to_numeric(obs[c_r], errors="coerce"),
    }).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    vdf["date"] = vdf["dt"].dt.strftime("%Y-%m-%d")
    vdf["doy"] = vdf["dt"].dt.dayofyear
    vdf["h"] = vdf["dt"].dt.hour + vdf["dt"].dt.minute / 60.0
    vdf["gsp"] = vdf["wg"] - vdf["ws"]
    vdf["ws1h"] = vdf["ws"].rolling(5, center=True, min_periods=3).mean()

    # Empirical clear-sky envelopes strictly for 07-10h and 07-11:30h across 2022-2026
    r07_10 = vdf[vdf["h"].between(7.0, 10.0)].groupby(["date", "doy"])["rad"].sum().reset_index(name="r")
    r07_113 = vdf[vdf["h"].between(7.0, 11.5)].groupby(["date", "doy"])["rad"].sum().reset_index(name="r")
    cs10, cs113 = {}, {}
    for doy in range(1, 367):
        s1 = r07_10[r07_10["doy"].between(doy - 10, doy + 10)]["r"]
        s2 = r07_113[r07_113["doy"].between(doy - 10, doy + 10)]["r"]
        cs10[doy]  = float(s1.quantile(0.95)) if len(s1) >= 5 else np.nan
        cs113[doy] = float(s2.quantile(0.95)) if len(s2) >= 5 else np.nan

    vsub = vdf[vdf["date"].isin(dates_set)].copy()
    v_grp = {d: g for d, g in vsub.groupby("date")}

    # --- B. Open-Meteo AR25 & ICON-2I (100% of 2025 + 2026) ---
    nwp_om = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp_om["dt"] = pd.to_datetime(nwp_om["time_solare"])
    nwp_om = nwp_om[(nwp_om["dt"] >= "2025-04-01") & (nwp_om["dt"] <= "2026-10-20")].drop_duplicates("dt").copy()
    nwp_om["date"] = nwp_om["dt"].dt.strftime("%Y-%m-%d")
    nwp_om["hour"] = nwp_om["dt"].dt.hour
    om_grp = {d: g for d, g in nwp_om[nwp_om["date"].isin(dates_set)].groupby("date")}

    # --- C. ICON-2I-ASSIM 07h (2025+2026) + 10h (2026) + MOLOCH 1.2km (2025+2026) + WRF 1.5km (2026) ---
    # Load all ICON-ASSIM ML 07h (2025 + 2026)
    ml07_files = (
        sorted(glob.glob(os.path.join(DATA_DIR, "meteohub_mj2026", "10_icon_assim_ml_*.parquet")))
        + sorted(glob.glob(os.path.join(DATA_DIR, "meteohub_2026_rest", "1*_assim_ml_*.parquet")))
        + sorted(glob.glob(os.path.join(NWP_DIR, "l5_assim_ml07_*.parquet")))
    )
    ml07_dfs = []
    for f in ml07_files:
        d0 = pd.read_parquet(f)
        if "dt_solare" in d0.columns:
            d0["dt"] = pd.to_datetime(d0["dt_solare"])
        else:
            sm = np.where(d0["step_min"] > 1440, d0["step_min"] // 60, d0["step_min"]).astype(int)
            d0["dt"] = pd.to_datetime(d0["reftime_utc"]) + pd.to_timedelta(sm, unit="m") + pd.Timedelta(hours=1)
        d0["date"] = d0["dt"].dt.strftime("%Y-%m-%d")
        ml07_dfs.append(d0[["date", "point", "level_val", "param", "value"]])
    ml07 = pd.concat(ml07_dfs, ignore_index=True)
    uv_ml07 = ml07[ml07["param"].isin(["u", "v"])].pivot_table(index=["date", "point", "level_val"], columns="param", values="value", aggfunc="mean").reset_index()
    uv_ml07["ws"], uv_ml07["wd"] = uv_to_ws_wd(uv_ml07["u"].values, uv_ml07["v"].values)
    uv_ml07["ene"] = uv_ml07["ws"] * np.cos(np.deg2rad(uv_ml07["wd"] - 60.0))
    uv_ml07["nw"]  = uv_ml07["ws"] * np.cos(np.deg2rad(uv_ml07["wd"] - 300.0))
    t_ml07 = ml07[ml07["param"] == "t"].pivot_table(index=["date", "point"], columns="level_val", values="value", aggfunc="mean")

    # Load all ICON-ASSIM SURF 07h (strictly 07:00 solar! MSLP, RH2m, T2m, 850hPa) for 2025 + 2026
    sf07_files = sorted(glob.glob(os.path.join(NWP_DIR, "l2_assim_sf_mslp850_*.parquet"))) + sorted(glob.glob(os.path.join(NWP_DIR, "l5_assim_sf_*.parquet")))
    sf_all = pd.concat([pd.read_parquet(f) for f in sf07_files], ignore_index=True)
    sf_all["dt"] = pd.to_datetime(sf_all["dt_solare"])
    sf_all["date"] = sf_all["dt"].dt.strftime("%Y-%m-%d")
    sf_all["hour"] = sf_all["dt"].dt.hour
    sf07 = sf_all[sf_all["hour"] == 7]
    mslp07 = sf07[sf07["param"] == "mslp"].pivot_table(index="date", columns="point", values="value", aggfunc="mean") / 100.0
    rh07   = sf07[(sf07["param"] == "rh") & (sf07["level_val"] == 2)].pivot_table(index="date", columns="point", values="value", aggfunc="mean")
    t2_07  = sf07[(sf07["param"] == "t") & (sf07["level_val"] == 2)].pivot_table(index="date", columns="point", values="value", aggfunc="mean") - 273.15
    t85_07 = sf07[(sf07["param"] == "t") & (sf07["level_val"] == 850)].pivot_table(index="date", columns="point", values="value", aggfunc="mean") - 273.15
    uv85_07 = sf07[(sf07["level_val"] == 850) & (sf07["param"].isin(["u", "v"]))].pivot_table(index=["date", "point"], columns="param", values="value", aggfunc="mean").reset_index()
    uv85_07["ws"], uv85_07["wd"] = uv_to_ws_wd(uv85_07["u"].values, uv85_07["v"].values)
    uv85_07["ene"] = uv85_07["ws"] * np.cos(np.deg2rad(uv85_07["wd"] - 60.0))

    # Load MOLOCH 1.2 km (2025 + 2026) — 03Z forecast!
    mol_files = (
        sorted(glob.glob(os.path.join(DATA_DIR, "meteohub_mj2026", "0*_moloch_*.parquet")))
        + sorted(glob.glob(os.path.join(NWP_DIR, "l3_moloch12_*.parquet")))
        + sorted(glob.glob(os.path.join(NWP_DIR, "l5_moloch12_*.parquet")))
    )
    mol_dfs = []
    for f in mol_files:
        d0 = pd.read_parquet(f)
        if "dt_solare" in d0.columns:
            d0["dt"] = pd.to_datetime(d0["dt_solare"])
        else:
            sm = np.where(d0["step_min"] > 1440, d0["step_min"] // 60, d0["step_min"]).astype(int)
            d0["dt"] = pd.to_datetime(d0["reftime_utc"]) + pd.to_timedelta(sm, unit="m") + pd.Timedelta(hours=1)
        d0["date"] = d0["dt"].dt.strftime("%Y-%m-%d")
        d0["hour"] = d0["dt"].dt.hour
        mol_dfs.append(d0[(d0["point"] == "vada") & (d0["level_val"] == 10) & (d0["param"].isin(["u", "v"]))][["date", "hour", "param", "value"]])
    mol_uv = pd.concat(mol_dfs, ignore_index=True).pivot_table(index=["date", "hour"], columns="param", values="value", aggfunc="mean").reset_index()
    mol_uv["ws"], mol_uv["wd"] = uv_to_ws_wd(mol_uv["u"].values, mol_uv["v"].values)
    mol_uv["nw"] = mol_uv["ws"] * np.cos(np.deg2rad(mol_uv["wd"] - 300.0))
    mol_day = mol_uv[mol_uv["hour"].between(11, 18)].groupby("date").agg(mol_ws_pk=("ws", "max"), mol_nw_pm=("nw", "mean"))
    mol_hr  = mol_uv.pivot_table(index="date", columns="hour", values="ws", aggfunc="mean")

    # Load WRF 1.5 km 00Z (2026) hourly curve for comparison & 2026 H0+
    wrf_files = sorted(glob.glob(os.path.join(DATA_DIR, "meteohub_mj2026", "0*_wrf_15km_*.parquet"))) + sorted(glob.glob(os.path.join(DATA_DIR, "meteohub_2026_rest", "1*_wrf15_*.parquet")))
    wdfs = []
    for f in wrf_files:
        d0 = pd.read_parquet(f)
        sm = np.where(d0["step_min"] > 1440, d0["step_min"] // 60, d0["step_min"]).astype(int)
        d0["dt"] = pd.to_datetime(d0["reftime_utc"]) + pd.to_timedelta(sm, unit="m") + pd.Timedelta(hours=1)
        d0["date"] = d0["dt"].dt.strftime("%Y-%m-%d")
        d0["hour"] = d0["dt"].dt.hour
        wdfs.append(d0[(d0["point"] == "vada") & (d0["level_val"] == 10) & (d0["param"].isin(["u", "v"]))][["date", "hour", "param", "value"]])
    wrf_uv = pd.concat(wdfs, ignore_index=True).pivot_table(index=["date", "hour"], columns="param", values="value", aggfunc="mean").reset_index()
    wrf_uv["ws"], wrf_uv["wd"] = uv_to_ws_wd(wrf_uv["u"].values, wrf_uv["v"].values)
    wrf_hr = wrf_uv.pivot_table(index="date", columns="hour", values="ws", aggfunc="mean")

    # Load 2026 full-stack extras (SIR/MNW stations, ASSIM 10h, WRF phys, EPS) from master 2026
    m26_full = pd.read_parquet(os.path.join(DATA_DIR, "vada_master_full_2026.parquet")).set_index("date")

    # Assemble row per day (415 days: 2025 + 2026) + hourly targets & raw NWP curves
    rows = []
    curve_obs = {}
    curve_wd  = {}
    curve_ar25 = {}
    curve_icon = {}
    curve_wrf  = {}
    curve_mol  = {}

    uv_ml07_idx = uv_ml07.set_index(["date", "point", "level_val"])
    uv85_07_idx = uv85_07.set_index(["date", "point"])

    for _, r in db.iterrows():
        d = r["date"]
        yr = int(r["year"])
        rec = {
            "date": d, "year": yr, "regime": r["regime"],
            "y_idx": CLS_IDX[r["regime"]],
            "t_rotazione": r.get("t_rotazione", ""),
            "t_win_start": r.get("t_win_start", ""),
            "t_win_end":   r.get("t_win_end", ""),
        }

        # Ground truth hourly curve (08..20 solar, centered 1h rolling) + daily peak 11-19h
        g = v_grp.get(d)
        if g is not None and not g.empty:
            doy = int(g["doy"].iloc[0])
            oh = g[g["dt"].dt.minute == 0].copy()
            oh = oh.set_index(oh["dt"].dt.hour)
            arr_ws = np.array([float(oh.loc[h, "ws1h"]) if h in oh.index else np.nan for h in HOURS_CURVE])
            arr_wd = np.array([float(oh.loc[h, "wd"]) if h in oh.index else np.nan for h in HOURS_CURVE])
            curve_obs[d] = arr_ws
            curve_wd[d]  = arr_wd
            pm_ws = arr_ws[3:12]  # 11..19h
            rec["obs_pk_11_19"] = float(np.nanmax(pm_ws)) if np.isfinite(pm_ws).any() else np.nan

            # Strictly causal Vada H1 (06:00-10:00)
            def vm(col, h0, h1):
                s = g[g["h"].between(h0, h1)][col].dropna()
                return float(s.mean()) if len(s) else np.nan
            am = g[g["h"].between(6.0, 10.0)]
            rec["vada_ws_am"]      = vm("ws", 6.0, 10.0)
            rec["vada_ws_09_10"]   = vm("ws", 9.0, 10.0)
            rec["vada_ne_am_frac"] = float(am["wd"].between(15, 115).mean()) if len(am) else np.nan
            rec["vada_nw_am_frac"] = float(am["wd"].between(275, 345).mean()) if len(am) else np.nan
            rec["vada_rh_09h"]     = vm("rh", 8.5, 9.5)
            rec["vada_gspread_07_10"] = vm("gsp", 7.0, 10.0)
            rec["vada_dp_06_09"]   = vm("p", 8.5, 9.5) - vm("p", 5.5, 6.5)
            r10 = float(g[g["h"].between(7.0, 10.0)]["rad"].sum())
            rec["vada_rad_07_10_cs"] = r10 / cs10[doy] if cs10.get(doy, 0) > 0 else np.nan

            # Strictly causal Vada H2 (10:00-11:30)
            m11 = g[g["h"].between(10.0, 11.5)]
            rec["vada_rh_11h"]          = vm("rh", 10.5, 11.5)
            rec["vada_gspread_10_1130"] = vm("gsp", 10.0, 11.5)
            rec["vada_ws_10_1130"]      = vm("ws", 10.0, 11.5)
            rec["vada_ne_10_1130"]      = float(m11["wd"].between(15, 115).mean()) if len(m11) else np.nan
            rec["vada_nw_10_1130"]      = float(m11["wd"].between(275, 345).mean()) if len(m11) else np.nan
            r113 = float(g[g["h"].between(7.0, 11.5)]["rad"].sum())
            rec["vada_rad_07_1130_cs"]  = r113 / cs113[doy] if cs113.get(doy, 0) > 0 else np.nan

        # Open-Meteo AR25 & ICON (H0 forecast)
        n = om_grp.get(d)
        if n is not None and not n.empty:
            n_idx = n.set_index("hour")
            ar_c = "wind_speed_10m_meteofrance_arome_france"
            ad_c = "wind_direction_10m_meteofrance_arome_france"
            ag_c = "wind_gusts_10m_meteofrance_arome_france"
            at_c = "temperature_2m_meteofrance_arome_france"
            ap_c = "pressure_msl_meteofrance_arome_france"
            arad_c = "shortwave_radiation_meteofrance_arome_france"
            acld_c = "cloud_cover_meteofrance_arome_france"
            ic_c = "wind_speed_10m_italia_meteo_arpae_icon_2i"
            id_c = "wind_direction_10m_italia_meteo_arpae_icon_2i"
            it_c = "temperature_2m_italia_meteo_arpae_icon_2i"
            irad_c = "shortwave_radiation_italia_meteo_arpae_icon_2i"

            curve_ar25[d] = np.array([float(n_idx.loc[h, ar_c]) if h in n_idx.index else np.nan for h in HOURS_CURVE])
            curve_icon[d] = np.array([float(n_idx.loc[h, ic_c]) if h in n_idx.index else np.nan for h in HOURS_CURVE])

            pm = n[n["hour"].between(11, 19)]
            am_n = n[n["hour"].between(6, 10)]
            rec["ar25_ws_pk"]      = float(pm[ar_c].max())
            rec["ar25_gust_pk"]    = float(pm[ag_c].max())
            rec["ar25_gspread_pk"] = rec["ar25_gust_pk"] - rec["ar25_ws_pk"]
            rec["ar25_nw_pm"]      = float((pm[ar_c] * np.cos(np.deg2rad(pm[ad_c] - 300.0))).mean())
            rec["ar25_ene_am"]     = float((am_n[ar_c] * np.cos(np.deg2rad(am_n[ad_c] - 60.0))).mean())
            rec["ar25_ws_am"]      = float(am_n[ar_c].mean())
            rec["ar25_dt_diurn"]   = float(n[n["hour"].between(13, 15)][at_c].mean() - n[n["hour"].between(6, 8)][at_c].mean())
            rec["ar25_rad_am"]     = float(n[n["hour"].between(7, 12)][arad_c].mean())
            rec["ar25_cld_am"]     = float(n[n["hour"].between(7, 12)][acld_c].mean())
            rec["ar25_dmslp_07_15"]= float(n[n["hour"].between(14, 16)][ap_c].mean() - n[n["hour"].between(6, 8)][ap_c].mean())

            rec["icon_ws_pk"]      = float(pm[ic_c].max())
            rec["icon_nw_pm"]      = float((pm[ic_c] * np.cos(np.deg2rad(pm[id_c] - 300.0))).mean())
            rec["icon_ws_am"]      = float(am_n[ic_c].mean())
            rec["icon_dt_diurn"]   = float(n[n["hour"].between(13, 15)][it_c].mean() - n[n["hour"].between(6, 8)][it_c].mean())
            rec["icon_rad_am"]     = float(n[n["hour"].between(7, 12)][irad_c].mean())

        # MOLOCH 1.2 km (H0 forecast)
        if d in mol_day.index:
            rec["mol_ws_pk"] = float(mol_day.loc[d, "mol_ws_pk"])
            rec["mol_nw_pm"] = float(mol_day.loc[d, "mol_nw_pm"])
        if d in mol_hr.index:
            curve_mol[d] = np.array([float(mol_hr.loc[d, h]) if h in mol_hr.columns else np.nan for h in HOURS_CURVE])
        if d in wrf_hr.index:
            curve_wrf[d] = np.array([float(wrf_hr.loc[d, h]) if h in wrf_hr.columns else np.nan for h in HOURS_CURVE])

        # ICON-2I-ASSIM 07h (H1 strictly causal, available in BOTH 2025 & 2026!)
        for pt, lv, cname in [
            ("off_10w", 59, "as07_ws_300m_off"),
            ("off_10w", 55, "as07_ws_700m_off"),
            ("gorgona", 65, "as07_ws_10m_gorg"),
        ]:
            if (d, pt, lv) in uv_ml07_idx.index:
                rec[cname] = float(uv_ml07_idx.loc[(d, pt, lv), "ws"])
                rec[cname.replace("_ws_", "_ene_")] = float(uv_ml07_idx.loc[(d, pt, lv), "ene"])
        if (d, "vada") in t_ml07.index and 59 in t_ml07.columns and 65 in t_ml07.columns:
            rec["as07_inv300_vada"] = float(t_ml07.loc[(d, "vada"), 59] - t_ml07.loc[(d, "vada"), 65])
        if d in mslp07.index and "gorgona" in mslp07.columns and "vada" in mslp07.columns:
            rec["as07_dp_gorg_vada"] = float(mslp07.loc[d, "gorgona"] - mslp07.loc[d, "vada"])
        if d in rh07.index and "vada" in rh07.columns:
            rec["as07_rh2_vada"] = float(rh07.loc[d, "vada"])
        if d in t2_07.index and d in t85_07.index and "vada" in t2_07.columns and "vada" in t85_07.columns:
            rec["as07_lapse_2m_850"] = float(t2_07.loc[d, "vada"] - t85_07.loc[d, "vada"])
        if (d, "vada") in uv85_07_idx.index:
            rec["as07_ene_850"] = float(uv85_07_idx.loc[(d, "vada"), "ene"])

        # 2026-only full-stack causal extras (WRF forecast, ASSIM 10h, 6 SIR/MNW sentinels, EPS 21Z)
        if d in m26_full.index:
            mr = m26_full.loc[d]
            for c in [
                "pk_WRF15", "wrf12z_ws_pk", "wrf12z_nw_mean", "wrf_hpbl_inl_13h", "wrf_dt_inl_sst_13h", "wrf_dp_gorg_vada_13h", "wrf_swdown_vada_13h",
                "as10_ws_300m_off", "as10_ene_300m_off", "as10_ene_10m_vada", "as10_nw_10m_vada", "as10_dt_land_sea",
                "sir_gorgona_ws_09", "sir_gorgona_ene_09", "sir_volterra_ene_09", "sir_montecat_ws_07", "sir_montecat_ene_09",
                "sir_santermo_ene_07", "sir_quercia_ws_09", "sir_dp_gorg_cec_09", "sir_inv_volt_cec_07", "mnw_inland_rad_am",
                "eps_nw_frac_15h", "eps_ne_frac_15h", "eps_ws_std_15h", "eps_bimodal_15h",
            ]:
                if c in mr.index:
                    rec[c] = mr[c]

        rows.append(rec)

    df = pd.DataFrame(rows)
    curves = {"obs": curve_obs, "wd": curve_wd, "AR25": curve_ar25, "ICON": curve_icon, "WRF15": curve_wrf, "MOLOCH": curve_mol}
    print(f"  Built causal table: {len(df)} days (2025={(df.year==2025).sum()}, 2026={(df.year==2026).sum()}), {len(df.columns)} cols", flush=True)
    return df, curves


# ==============================================================================
# 3. STAGE 2 CURVE GENERATOR (CONDITIONED ON STAGE 1 PROBABILITIES)
# ==============================================================================
class TwoStageWindCurveModel:
    """
    Stage 1 outputs P(regime | features_H).
    Stage 2 constructs the expected hourly wind curve (08..20 solar) + empirical IQR band [p25, p75]
    by combining regime prototype shapes with regime-conditioned Ridge debiasing of AR25+ICON(+WRF/MOL).
    """
    def __init__(self, alpha=20.0):
        self.alpha = alpha
        self.proto_med = {}   # regime -> array(13)
        self.proto_p25 = {}
        self.proto_p75 = {}
        self.proto_p10 = {}
        self.proto_p90 = {}
        self.proto_nw  = {}
        self.hour_models = {} # hour_idx -> SimpleRidge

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
            # Prototype mixture value at hour h_idx
            proto_h = sum(p[k] * self.proto_med[CLASSES[k]][h_idx] for k in range(len(CLASSES)))
            # Interactions: regime prob * AR25_h (allows regime-specific scaling/bias!)
            mol_pk = df_sub.iloc[i]["mol_ws_pk"] if "mol_ws_pk" in df_sub.columns else np.nan
            rows.append([
                ar_h, ic_h, ar_pk, ic_pk, mol_pk, proto_h,
                p[0], p[1], p[2], p[3], p[4],
                p[2] * (ar_h if np.isfinite(ar_h) else 12.0),
                p[3] * (ar_h if np.isfinite(ar_h) else 12.0),
            ])
        return np.array(rows, dtype=float)

    def fit(self, df_tr, P_tr, curves):
        # 1. Learn strictly from training fold the regime prototype curves & quantile spreads
        for reg in CLASSES:
            d_reg = df_tr[df_tr["regime"] == reg]["date"].tolist()
            mat = np.array([curves["obs"][d] for d in d_reg if d in curves["obs"]])
            wmat = np.array([curves["wd"][d] for d in d_reg if d in curves["wd"]])
            if len(mat) >= 2:
                self.proto_med[reg] = np.nanmedian(mat, axis=0)
                self.proto_p25[reg] = np.nanpercentile(mat, 25, axis=0)
                self.proto_p75[reg] = np.nanpercentile(mat, 75, axis=0)
                self.proto_p10[reg] = np.nanpercentile(mat, 10, axis=0)
                self.proto_p90[reg] = np.nanpercentile(mat, 90, axis=0)
                self.proto_nw[reg]  = np.nanmean((wmat >= 280) & (wmat <= 345), axis=0)
            else:
                self.proto_med[reg] = np.full(len(HOURS_CURVE), 10.0)
                self.proto_p25[reg] = np.full(len(HOURS_CURVE), 7.0)
                self.proto_p75[reg] = np.full(len(HOURS_CURVE), 13.0)
                self.proto_p10[reg] = np.full(len(HOURS_CURVE), 5.0)
                self.proto_p90[reg] = np.full(len(HOURS_CURVE), 16.0)
                self.proto_nw[reg]  = np.full(len(HOURS_CURVE), 0.3)

        dates = df_tr["date"].tolist()
        for h_idx in range(len(HOURS_CURVE)):
            X_h = self._build_hour_X(h_idx, dates, P_tr, df_tr, curves)
            y_h = np.array([curves["obs"].get(d, np.full(len(HOURS_CURVE), np.nan))[h_idx] for d in dates])
            self.hour_models[h_idx] = SimpleRidge(alpha=self.alpha).fit(X_h, y_h)
        return self

    def predict(self, df_te, P_te, curves):
        dates = df_te["date"].tolist()
        n = len(dates)
        H = len(HOURS_CURVE)
        pred_med = np.zeros((n, H))
        pred_p25 = np.zeros((n, H))
        pred_p75 = np.zeros((n, H))
        pred_p10 = np.zeros((n, H))
        pred_p90 = np.zeros((n, H))
        pred_nw  = np.zeros((n, H))

        for h_idx in range(H):
            X_h = self._build_hour_X(h_idx, dates, P_te, df_te, curves)
            pred_med[:, h_idx] = self.hour_models[h_idx].predict(X_h)

        # Build calibrated uncertainty bands around pred_med combining within-regime spread + between-regime variance!
        for i in range(n):
            p = P_te[i]
            mu_mix = sum(p[k] * self.proto_med[CLASSES[k]] for k in range(len(CLASSES)))
            # Within-regime IQR half-width + between-regime std
            iqr_lo = sum(p[k] * (self.proto_med[CLASSES[k]] - self.proto_p25[CLASSES[k]]) for k in range(len(CLASSES)))
            iqr_hi = sum(p[k] * (self.proto_p75[CLASSES[k]] - self.proto_med[CLASSES[k]]) for k in range(len(CLASSES)))
            p10_lo = sum(p[k] * (self.proto_med[CLASSES[k]] - self.proto_p10[CLASSES[k]]) for k in range(len(CLASSES)))
            p90_hi = sum(p[k] * (self.proto_p90[CLASSES[k]] - self.proto_med[CLASSES[k]]) for k in range(len(CLASSES)))
            var_bet = sum(p[k] * ((self.proto_med[CLASSES[k]] - mu_mix) ** 2) for k in range(len(CLASSES)))
            sd_bet = np.sqrt(var_bet)
            pred_p25[i] = np.clip(pred_med[i] - np.hypot(iqr_lo, 0.67 * sd_bet), 0.0, 40.0)
            pred_p75[i] = np.clip(pred_med[i] + np.hypot(iqr_hi, 0.67 * sd_bet), 0.0, 40.0)
            pred_p10[i] = np.clip(pred_med[i] - np.hypot(p10_lo, 1.28 * sd_bet), 0.0, 40.0)
            pred_p90[i] = np.clip(pred_med[i] + np.hypot(p90_hi, 1.28 * sd_bet), 0.0, 40.0)
            pred_nw[i]  = sum(p[k] * self.proto_nw[CLASSES[k]] for k in range(len(CLASSES)))

        return pred_med, pred_p25, pred_p75, pred_p10, pred_p90, pred_nw


def eval_stage1(y_true, P, label):
    y_pred = np.argmax(P, axis=1)
    acc = float((y_pred == y_true).mean())
    # Macro-F1 across present classes
    f1s = []
    for k in range(len(CLASSES)):
        tp = ((y_pred == k) & (y_true == k)).sum()
        fp = ((y_pred == k) & (y_true != k)).sum()
        fn = ((y_pred != k) & (y_true == k)).sum()
        if (y_true == k).sum() > 0:
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    macro_f1 = float(np.mean(f1s))

    # Pairwise physical AUCs from predicted probabilities
    p_maest = P[:, 1] + P[:, 2] + P[:, 3]
    p_strong = P[:, 2] + P[:, 3]
    # Conditional P(rot | rot or forte)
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

    print(f"  [{label:24s}] Acc={acc*100:5.1f}% | MacroF1={macro_f1:.3f} | AUC Maest/Altri={auc_ma:.3f} | Forte+Rot/Deb={auc_fd:.3f} | Rot/Forte={auc_rf:.3f} | NoRot/Rot={auc_nr:.3f}", flush=True)
    return {"label": label, "acc": acc, "macro_f1": macro_f1, "auc_ma": auc_ma, "auc_fd": auc_fd, "auc_rf": auc_rf, "auc_nr": auc_nr}


def eval_stage2(df_te, pred_med, pred_p25, pred_p75, pred_p10, pred_p90, curves, label):
    # Evaluate strictly on afternoon core window 11:00..19:00 solar (indices 3..11)
    idx_pm = slice(3, 12)
    dates = df_te["date"].tolist()
    regs  = df_te["regime"].values

    def score_curve(pred_mat, subset_mask, name):
        errs, pk_errs = [], []
        for i in np.where(subset_mask)[0]:
            d = dates[i]
            obs = curves["obs"].get(d)
            if obs is None:
                continue
            o_pm = obs[idx_pm]
            p_pm = pred_mat[i, idx_pm]
            ok = np.isfinite(o_pm) & np.isfinite(p_pm)
            if ok.sum() >= 3:
                errs.append(p_pm[ok] - o_pm[ok])
                pk_errs.append(np.nanmax(p_pm[ok]) - np.nanmax(o_pm[ok]))
        if not errs:
            return np.nan, np.nan, np.nan, np.nan
        ea = np.concatenate(errs)
        pe = np.array(pk_errs)
        return float(np.mean(np.abs(ea))), float(np.mean(ea)), float(np.mean(np.abs(pe))), float(np.mean(pe))

    ar_mat  = np.array([curves["AR25"].get(d, np.full(len(HOURS_CURVE), np.nan)) for d in dates])
    ic_mat  = np.array([curves["ICON"].get(d, np.full(len(HOURS_CURVE), np.nan)) for d in dates])
    wrf_mat = np.array([curves["WRF15"].get(d, np.full(len(HOURS_CURVE), np.nan)) for d in dates])
    mol_mat = np.array([curves["MOLOCH"].get(d, np.full(len(HOURS_CURVE), np.nan)) for d in dates])

    m_all   = np.ones(len(df_te), dtype=bool)
    m_maest = np.isin(regs, ["maestrale_debole", "maestrale_forte", "maestrale_rotazione"])
    m_frot  = np.isin(regs, ["maestrale_forte", "maestrale_rotazione"])
    m_rot   = (regs == "maestrale_rotazione")

    # Band coverage (calibration) on all Maestrale hours
    in50, in80 = [], []
    for i in np.where(m_maest)[0]:
        obs = curves["obs"].get(dates[i])
        if obs is None: continue
        o_pm = obs[idx_pm]
        ok = np.isfinite(o_pm)
        in50.append((o_pm[ok] >= pred_p25[i, idx_pm][ok]) & (o_pm[ok] <= pred_p75[i, idx_pm][ok]))
        in80.append((o_pm[ok] >= pred_p10[i, idx_pm][ok]) & (o_pm[ok] <= pred_p90[i, idx_pm][ok]))
    cov50 = float(np.concatenate(in50).mean() * 100) if in50 else np.nan
    cov80 = float(np.concatenate(in80).mean() * 100) if in80 else np.nan

    print(f"\n  --- Stage 2 Curve Benchmark ({label}) | Band calibration: IQR={cov50:.0f}% (ideal 50%), p10-90={cov80:.0f}% (ideal 80%) ---", flush=True)
    res_rows = []
    for sname, smask in [("ALL DAYS", m_all), ("ALL MAESTRALE", m_maest), ("FORTE+ROT", m_frot), ("ROTAZIONE", m_rot)]:
        for mname, mat in [("Profilatore v1", pred_med), ("AROME 2.5", ar_mat), ("ICON-2I", ic_mat), ("WRF 1.5km", wrf_mat), ("MOLOCH 1.2", mol_mat)]:
            mae_h, bias_h, mae_pk, bias_pk = score_curve(mat, smask, mname)
            if np.isfinite(mae_h):
                res_rows.append({"split": label, "subset": sname, "model": mname, "mae_11_19": mae_h, "bias_11_19": bias_h, "mae_pk": mae_pk, "bias_pk": bias_pk})
                if sname in ("ALL MAESTRALE", "FORTE+ROT", "ROTAZIONE"):
                    print(f"    {sname:14s} | {mname:15s} -> Curve MAE={mae_h:4.2f} kn (Bias={bias_h:+5.2f}) | Peak MAE={mae_pk:4.2f} kn (Bias={bias_pk:+5.2f})")
    return pd.DataFrame(res_rows), cov50, cov80


def run_stratified_cv(df, feat_cols, curves, n_splits=5, l2=4.0):
    """Stratified k-fold CV strictly out-of-fold for both Stage 1 & Stage 2."""
    n = len(df)
    y = df["y_idx"].values
    folds = np.zeros(n, dtype=int)
    for k in range(len(CLASSES)):
        idxs = np.where(y == k)[0]
        for j, idx in enumerate(idxs):
            folds[idx] = j % n_splits

    P_oof = np.zeros((n, len(CLASSES)))
    med_oof = np.zeros((n, len(HOURS_CURVE)))
    p25_oof = np.zeros((n, len(HOURS_CURVE)))
    p75_oof = np.zeros((n, len(HOURS_CURVE)))
    p10_oof = np.zeros((n, len(HOURS_CURVE)))
    p90_oof = np.zeros((n, len(HOURS_CURVE)))
    nw_oof  = np.zeros((n, len(HOURS_CURVE)))

    X_all = df[feat_cols].values.astype(float)
    for f in range(n_splits):
        tr = folds != f
        te = folds == f
        clf = RegularizedSoftmaxClassifier(l2=l2).fit(X_all[tr], y[tr])
        P_tr = clf.predict_proba(X_all[tr])
        P_te = clf.predict_proba(X_all[te])
        P_oof[te] = P_te

        s2 = TwoStageWindCurveModel(alpha=20.0).fit(df.iloc[tr], P_tr, curves)
        m_, l25, h75, l10, h90, nw_ = s2.predict(df.iloc[te], P_te, curves)
        med_oof[te], p25_oof[te], p75_oof[te], p10_oof[te], p90_oof[te], nw_oof[te] = m_, l25, h75, l10, h90, nw_

    return P_oof, med_oof, p25_oof, p75_oof, p10_oof, p90_oof, nw_oof


def main():
    df, curves = build_causal_dataset()

    # ==========================================================================
    # EXPLICIT CAUSAL FEATURE SETS (Documented & Zero Leakage!)
    # ==========================================================================
    F_H0_COMMON = [
        "ar25_ws_pk", "ar25_gust_pk", "ar25_gspread_pk", "ar25_nw_pm", "ar25_ene_am",
        "ar25_ws_am", "ar25_dt_diurn", "ar25_rad_am", "ar25_cld_am", "ar25_dmslp_07_15",
        "icon_ws_pk", "icon_nw_pm", "icon_ws_am", "icon_dt_diurn", "icon_rad_am",
        "mol_ws_pk", "mol_nw_pm",
    ]
    F_H1_COMMON = F_H0_COMMON + [
        "as07_ws_300m_off", "as07_ene_300m_off", "as07_ws_700m_off", "as07_ene_700m_off",
        "as07_ws_10m_gorg", "as07_inv300_vada", "as07_dp_gorg_vada", "as07_lapse_2m_850", "as07_ene_850",
        "vada_ws_am", "vada_ws_09_10", "vada_ne_am_frac", "vada_nw_am_frac",
        "vada_rh_09h", "vada_gspread_07_10", "vada_dp_06_09", "vada_rad_07_10_cs",
    ]
    F_H2_COMMON = F_H1_COMMON + [
        "vada_rh_11h", "vada_gspread_10_1130", "vada_ws_10_1130",
        "vada_ne_10_1130", "vada_nw_10_1130", "vada_rad_07_1130_cs",
    ]

    # 2026 Full-Stack causal feature sets (adds WRF 1.5km forecast + ASSIM 10h + 6 real SIR/MNW stations!)
    F_H0_2026 = F_H0_COMMON + ["pk_WRF15", "wrf12z_ws_pk", "wrf12z_nw_mean", "wrf_hpbl_inl_13h", "wrf_dt_inl_sst_13h", "wrf_dp_gorg_vada_13h", "wrf_swdown_vada_13h"]
    F_H1_2026 = F_H1_COMMON + [
        "pk_WRF15", "wrf12z_nw_mean", "wrf_hpbl_inl_13h", "wrf_dp_gorg_vada_13h",
        "as10_ws_300m_off", "as10_ene_300m_off", "as10_ene_10m_vada", "as10_nw_10m_vada", "as10_dt_land_sea",
        "sir_gorgona_ws_09", "sir_gorgona_ene_09", "sir_volterra_ene_09", "sir_montecat_ws_07",
        "sir_montecat_ene_09", "sir_santermo_ene_07", "sir_quercia_ws_09", "sir_dp_gorg_cec_09", "mnw_inland_rad_am",
    ]
    F_H2_2026 = F_H1_2026 + [
        "vada_rh_11h", "vada_gspread_10_1130", "vada_ws_10_1130",
        "vada_ne_10_1130", "vada_nw_10_1130", "vada_rad_07_1130_cs",
    ]

    df25 = df[df["year"] == 2025].reset_index(drop=True)
    df26 = df[df["year"] == 2026].reset_index(drop=True)

    # ==========================================================================
    # [2/5] STRICT CROSS-YEAR BLIND VALIDATION (2026 -> 2025 AND 2025 -> 2026)
    # ==========================================================================
    print("\n[2/5] STRICT CROSS-YEAR BLIND VALIDATION (Train 1 year -> Test other year):", flush=True)
    s1_rows = []
    s2_tables = []
    preds_store = {}  # (year, horizon) -> dict of arrays

    for hname, fcols in [("H0_Sera/07h_NWP", F_H0_COMMON), ("H1_Mattina_0930", F_H1_COMMON), ("H2_Innesco_1130", F_H2_COMMON)]:
        # A) Train 2026 -> Blind Test 2025
        clf_26 = RegularizedSoftmaxClassifier(l2=5.0).fit(df26[fcols].values, df26["y_idx"].values)
        P25 = clf_26.predict_proba(df25[fcols].values)
        s1_rows.append(eval_stage1(df25["y_idx"].values, P25, f"BLIND 2025 | {hname}"))
        s2_26 = TwoStageWindCurveModel(alpha=20.0).fit(df26, clf_26.predict_proba(df26[fcols].values), curves)
        m25, l25, h75, l10, h90, nw25 = s2_26.predict(df25, P25, curves)
        preds_store[(2025, hname)] = (P25, m25, l25, h75, l10, h90, nw25)
        if hname in ("H0_Sera/07h_NWP", "H1_Mattina_0930", "H2_Innesco_1130"):
            t25, c50, c80 = eval_stage2(df25, m25, l25, h75, l10, h90, curves, f"BLIND 2025 | {hname}")
            s2_tables.append(t25)

        # B) Train 2025 -> Blind Test 2026
        clf_25 = RegularizedSoftmaxClassifier(l2=5.0).fit(df25[fcols].values, df25["y_idx"].values)
        P26 = clf_25.predict_proba(df26[fcols].values)
        s1_rows.append(eval_stage1(df26["y_idx"].values, P26, f"BLIND 2026 | {hname}"))
        s2_25 = TwoStageWindCurveModel(alpha=20.0).fit(df25, clf_25.predict_proba(df25[fcols].values), curves)
        m26, l25_6, h75_6, l10_6, h90_6, nw26 = s2_25.predict(df26, P26, curves)
        preds_store[(2026, hname)] = (P26, m26, l25_6, h75_6, l10_6, h90_6, nw26)
        if hname == "H1_Mattina_0930":
            t26, _, _ = eval_stage2(df26, m26, l25_6, h75_6, l10_6, h90_6, curves, f"BLIND 2026 | {hname}")
            s2_tables.append(t26)

    # ==========================================================================
    # [3/5] 2026 FULL-STACK 5-FOLD CV (adding WRF 1.5km + ASSIM 10h + 6 SIR/MNW)
    # ==========================================================================
    print("\n[3/5] 2026 FULL-STACK 5-FOLD OOF CV (with WRF 1.5km + ASSIM 10h + 6 SIR/MNW stations):", flush=True)
    for hname, fcols in [("H0+_Full26_NWP", F_H0_2026), ("H1+_Full26_SIR3D", F_H1_2026), ("H2+_Full26_Live1130", F_H2_2026)]:
        P_oof, m_o, l25_o, h75_o, l10_o, h90_o, nw_o = run_stratified_cv(df26, fcols, curves, n_splits=5, l2=6.0)
        s1_rows.append(eval_stage1(df26["y_idx"].values, P_oof, f"CV26 FULL | {hname}"))
        t_o, _, _ = eval_stage2(df26, m_o, l25_o, h75_o, l10_o, h90_o, curves, f"CV26 FULL | {hname}")
        s2_tables.append(t_o)
        preds_store[(2026, hname)] = (P_oof, m_o, l25_o, h75_o, l10_o, h90_o, nw_o)

    # Print Confusion Matrix for 2026 Full-Stack H1+ (09:30-10:00) and H2+ (11:30)
    for hname in ["H1+_Full26_SIR3D", "H2+_Full26_Live1130"]:
        P_o = preds_store[(2026, hname)][0]
        pred_c = [CLASSES[i] for i in np.argmax(P_o, axis=1)]
        print(f"\n  Confusion Matrix 2026 OOF ({hname}):")
        print(pd.crosstab(df26["regime"], pd.Series(pred_c, name="pred"), margins=True).to_string())

    # ==========================================================================
    # [4/5] BENCHMARK VISUALIZATIONS (2 Figures)
    # ==========================================================================
    print("\n[4/5] Generating benchmark figures & interactive Explorer...", flush=True)
    s2_all = pd.concat(s2_tables, ignore_index=True)
    s1_df  = pd.DataFrame(s1_rows)
    s1_df.to_csv(os.path.join(OUT_DIR, "profiler_v1_stage1_metrics.csv"), index=False)
    s2_all.to_csv(os.path.join(OUT_DIR, "profiler_v1_stage2_metrics.csv"), index=False)

    # FIGURE 1: Horizon progression (Stage 1 AUCs + Stage 2 MAE vs raw NWP)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    # Panel A: Stage 1 AUC progression H0 -> H1 -> H2 (Blind 2025 vs CV26 Full)
    ax = axes[0]
    x = np.arange(3)
    b25 = [s1_df[s1_df["label"] == f"BLIND 2025 | {h}"].iloc[0] for h in ["H0_Sera/07h_NWP", "H1_Mattina_0930", "H2_Innesco_1130"]]
    c26 = [s1_df[s1_df["label"] == f"CV26 FULL | {h}"].iloc[0] for h in ["H0+_Full26_NWP", "H1+_Full26_SIR3D", "H2+_Full26_Live1130"]]
    ax.plot(x, [r["auc_ma"] for r in c26], "o-", color="#0284c7", lw=2.3, label="2026 Full: Maestrale vs Altri")
    ax.plot(x, [r["auc_fd"] for r in c26], "s-", color="#059669", lw=2.3, label="2026 Full: Forte+Rot vs Debole")
    ax.plot(x, [r["auc_rf"] for r in c26], "^-", color="#9333ea", lw=2.5, label="2026 Full: Rotazione vs Forte")
    ax.plot(x, [r["auc_fd"] for r in b25], "s--", color="#059669", alpha=0.55, lw=1.6, label="2025 Cieco: Forte+Rot vs Debole")
    ax.plot(x, [r["auc_rf"] for r in b25], "^--", color="#9333ea", alpha=0.55, lw=1.6, label="2025 Cieco: Rotazione vs Forte")
    ax.set_xticks(x)
    ax.set_xticklabels(["H0: Sera / 07:00\n(solo NWP)", "H1: Mattina 09:30\n(+ 3D ASSIM + 6 SIR)", "H2: Innesco 11:30\n(+ Vada RH/gust)"])
    ax.set_ylim(0.65, 1.02)
    ax.set_ylabel("ROC-AUC Out-of-Sample")
    ax.set_title("Stadio 1: Accuratezza di Regime per Orizzonte (Out-of-Sample)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25); ax.legend(fontsize=7.8, loc="lower right")

    # Panel B: Stage 2 Curve MAE (11-19h) vs raw NWP on 2026 Full H1+ (09:30)
    ax = axes[1]
    sub_b = s2_all[s2_all["split"] == "CV26 FULL | H1+_Full26_SIR3D"]
    subsets = ["ALL MAESTRALE", "FORTE+ROT", "ROTAZIONE"]
    models_b = ["Profilatore v1", "AROME 2.5", "WRF 1.5km", "MOLOCH 1.2", "ICON-2I"]
    cols_b   = ["#7c3aed", "#0284c7", "#059669", "#d97706", "#94a3b8"]
    w = 0.15
    xs = np.arange(len(subsets))
    for j, (mn, col) in enumerate(zip(models_b, cols_b)):
        vals = []
        for sn in subsets:
            r = sub_b[(sub_b["subset"] == sn) & (sub_b["model"] == mn)]
            vals.append(float(r["mae_11_19"].iloc[0]) if len(r) else np.nan)
        bars = ax.bar(xs + (j - 2) * w, vals, width=w, color=col, label=mn, edgecolor="white", lw=0.5)
        for bx, bv in zip(xs + (j - 2) * w, vals):
            if np.isfinite(bv):
                ax.text(bx, bv + 0.08, f"{bv:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if j == 0 else "normal")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Tutti i Maestrali\n(n=121)", "Forte + Rotazione\n(n=40)", "Solo Rotazione\n(n=8)"])
    ax.set_ylabel("MAE Curva Oraria 11:00–19:00 (kn)")
    ax.set_title("Stadio 2 (H1 Mattina 09:30): Curva Profilatore v1 vs Modelli Nudi", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 6.8)
    ax.grid(True, axis="y", alpha=0.25); ax.legend(fontsize=8)
    plt.tight_layout()
    fig1 = os.path.join(OUT_DIR, "fig_profiler_v1_benchmark.png")
    plt.savefig(fig1, dpi=150)
    plt.close()

    # FIGURE 2: 6 emblematic out-of-sample case studies from 2026 (2 Rotazione, 2 Forte, 1 No Rotazione, 1 Debole)
    sample_days = [
        ("2026-05-08", "Rotazione (08/05)"),
        ("2026-07-22", "Rotazione (22/07)"),
        ("2026-06-22", "Forte (22/06)"),
        ("2026-05-18", "Forte (18/05)"),
        ("2026-04-30", "No Rotazione (30/04)"),
        ("2026-06-14", "Debole (14/06)"),
    ]
    P26_h1, m26_h1, l25_h1, h75_h1, l10_h1, h90_h1, nw26_h1 = preds_store[(2026, "H1+_Full26_SIR3D")]
    d26_to_i = {d: i for i, d in enumerate(df26["date"])}
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True, sharey=True)
    for ax, (sd, stitle) in zip(axes.flat, sample_days):
        if sd not in d26_to_i: continue
        i = d26_to_i[sd]
        obs_c = curves["obs"].get(sd, np.full(len(HOURS_CURVE), np.nan))
        ar_c  = curves["AR25"].get(sd, np.full(len(HOURS_CURVE), np.nan))
        ic_c  = curves["ICON"].get(sd, np.full(len(HOURS_CURVE), np.nan))
        ax.fill_between(HOURS_CURVE, l10_h1[i], h90_h1[i], color="#7c3aed", alpha=0.10, label="p10–p90")
        ax.fill_between(HOURS_CURVE, l25_h1[i], h75_h1[i], color="#7c3aed", alpha=0.25, label="IQR p25–p75")
        ax.plot(HOURS_CURVE, m26_h1[i], color="#7c3aed", lw=2.6, label="Profilatore v1 (H1 09:30)")
        ax.plot(HOURS_CURVE, obs_c, "o-", color="#0f172a", lw=2.4, ms=4, label="Vada REALE (1h roll)")
        ax.plot(HOURS_CURVE, ar_c, "--", color="#0284c7", lw=1.5, alpha=0.85, label="AROME 2.5 nudo")
        ax.plot(HOURS_CURVE, ic_c, ":", color="#64748b", lw=1.4, alpha=0.85, label="ICON-2I nudo")
        p = P26_h1[i]
        top_r = CLASSES[int(np.argmax(p))].replace("maestrale_", "M.")
        ax.set_title(f"{stitle} | Pred H1: {top_r} ({p.max()*100:.0f}%)", fontsize=9.8, fontweight="bold")
        ax.set_xlim(8, 20); ax.set_ylim(0, 28); ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=7.3, loc="upper left")
    for ax in axes[1, :]: ax.set_xlabel("Ora solare italiana (Etc/GMT-1)")
    for ax in axes[:, 0]: ax.set_ylabel("Vento medio (kn)")
    fig.suptitle("Prototipo v1 (Orizzonte H1 Mattina 09:30, Out-of-Fold 2026) — Curve Previste vs Vento Reale Vada", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig2 = os.path.join(OUT_DIR, "fig_profiler_v1_cases_2026.png")
    plt.savefig(fig2, dpi=150)
    plt.close()

    # ==========================================================================
    # [5/5] BUILD INTERACTIVE HTML EXPLORER (ALL 415 DAYS 2025 + 2026!)
    # ==========================================================================
    print("[5/5] Building interactive HTML Explorer (415 days 2025+2026, 3 causal horizons)...", flush=True)
    payload_days = []
    # Pack 2026 (using OOF Full-Stack H0+/H1+/H2+) and 2025 (using STRICT BLIND H0/H1/H2 trained on 2026!)
    def r1(arr):
        return [None if (v is None or not np.isfinite(v)) else round(float(v), 1) for v in arr]
    def rp(arr):
        return [round(float(v) * 100, 1) for v in arr]
    def rv(val):
        return None if (val is None or pd.isna(val) or not np.isfinite(val)) else round(float(val), 2)

    for yr, df_y, h_keys, eval_tag in [
        (2026, df26, ["H0+_Full26_NWP", "H1+_Full26_SIR3D", "H2+_Full26_Live1130"], "2026 OOF Full-Stack"),
        (2025, df25, ["H0_Sera/07h_NWP", "H1_Mattina_0930", "H2_Innesco_1130"], "2025 Blind (train 2026)"),
    ]:
        h_packs = [preds_store[(yr, hk)] for hk in h_keys]
        for i, row in df_y.iterrows():
            d = row["date"]
            horizons = {}
            for h_idx, hcode in enumerate(["H0", "H1", "H2"]):
                P_, m_, l25_, h75_, l10_, h90_, nw_ = h_packs[h_idx]
                horizons[hcode] = {
                    "p": rp(P_[i]),
                    "med": r1(m_[i]),
                    "p25": r1(l25_[i]),
                    "p75": r1(h75_[i]),
                    "p10": r1(l10_[i]),
                    "p90": r1(h90_[i]),
                    "nw":  rp(nw_[i]),
                }
            # Key physical signals for the diagnostic cards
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
                "d": d, "yr": yr, "reg": row["regime"], "tag": eval_tag,
                "t_rot": "" if pd.isna(row.get("t_rotazione")) else str(row.get("t_rotazione")),
                "t_ws":  "" if pd.isna(row.get("t_win_start")) else str(row.get("t_win_start")),
                "t_we":  "" if pd.isna(row.get("t_win_end")) else str(row.get("t_win_end")),
                "obs": r1(curves["obs"].get(d, np.full(len(HOURS_CURVE), np.nan))),
                "wd":  r1(curves["wd"].get(d, np.full(len(HOURS_CURVE), np.nan))),
                "ar25": r1(curves["AR25"].get(d, np.full(len(HOURS_CURVE), np.nan))),
                "icon": r1(curves["ICON"].get(d, np.full(len(HOURS_CURVE), np.nan))),
                "wrf":  r1(curves["WRF15"].get(d, np.full(len(HOURS_CURVE), np.nan))),
                "mol":  r1(curves["MOLOCH"].get(d, np.full(len(HOURS_CURVE), np.nan))),
                "h": horizons,
                "sig": sig,
            })

    html = build_explorer_html(payload_days, s1_df, s2_all)
    out_html_repo = os.path.join(OUT_DIR, "vada_profilatore_v1_explorer.html")
    with open(out_html_repo, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Saved {out_html_repo} ({os.path.getsize(out_html_repo)/1024:.0f} KB)", flush=True)


def build_explorer_html(days_data, s1_df, s2_all):
    data_json = json.dumps({"hours": HOURS_CURVE, "classes": CLASSES, "days": days_data}, separators=(",", ":"))
    return f'''<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Profilatore Vento Vada v1 — Explorer 2025–2026</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    :root {{
      --bg: #f8fafc; --card: #ffffff; --fg: #0f172a; --muted: #64748b; --border: #e2e8f0;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0b1120; --card: #111827; --fg: #f1f5f9; --muted: #94a3b8; --border: #1e293b;
      }}
    }}
    body {{ background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, sans-serif; }}
    canvas {{ display: block; width: 100%; }}
  </style>
</head>
<body class="p-3 sm:p-5 max-w-6xl mx-auto space-y-4">
  <header class="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] pb-3">
    <div>
      <h1 class="text-lg sm:text-xl font-bold">Profilatore Vento Vada v1 <span class="text-xs font-mono px-2 py-0.5 rounded bg-violet-600 text-white ml-1">Out-of-Sample 2025–2026</span></h1>
      <p class="text-xs text-[var(--muted)]">Ora solare italiana (Etc/GMT-1) · 2026 OOF 5-Fold Full-Stack (NWP + ASSIM 3D + 6 SIR/MNW) · 2025 Blind Test (addestrato solo su 2026)</p>
    </div>
    <div class="flex flex-wrap items-center gap-1.5 text-xs">
      <button onclick="setHorizon('H0')" id="btnH0" class="px-2.5 py-1.5 rounded-lg border border-[var(--border)] font-semibold">H0 · Sera/07h (NWP)</button>
      <button onclick="setHorizon('H1')" id="btnH1" class="px-2.5 py-1.5 rounded-lg bg-violet-600 text-white font-semibold">H1 · Mattina 09:30 (+3D/SIR)</button>
      <button onclick="setHorizon('H2')" id="btnH2" class="px-2.5 py-1.5 rounded-lg border border-[var(--border)] font-semibold">H2 · Innesco 11:30 (+Vada)</button>
    </div>
  </header>

  <!-- Filters & Day Selector -->
  <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 flex flex-wrap items-center gap-2 text-xs">
    <button onclick="stepDay(-1)" class="px-2.5 py-1.5 rounded-lg border border-[var(--border)] font-bold hover:opacity-80">←</button>
    <select id="selDay" class="bg-[var(--bg)] border border-[var(--border)] rounded-lg px-2.5 py-1.5 font-mono font-semibold min-w-[230px]"></select>
    <button onclick="stepDay(1)" class="px-2.5 py-1.5 rounded-lg border border-[var(--border)] font-bold hover:opacity-80">→</button>
    <select id="fltYr" class="bg-[var(--bg)] border border-[var(--border)] rounded-lg px-2 py-1.5">
      <option value="2026" selected>2026 (OOF Full-Stack)</option>
      <option value="2025">2025 (Blind Test)</option>
      <option value="all">2025 + 2026 (415 gg)</option>
    </select>
    <select id="fltReg" class="bg-[var(--bg)] border border-[var(--border)] rounded-lg px-2 py-1.5">
      <option value="all">Tutti i regimi</option>
      <option value="maestrale_rotazione" selected>Solo Rotazione</option>
      <option value="maestrale_forte">Solo Forte</option>
      <option value="no_rotazione">Solo No Rotazione</option>
      <option value="maestrale_debole">Solo Debole</option>
      <option value="altri_regimi">Solo Altri regimi</option>
    </select>
    <span id="lblCount" class="ml-auto font-mono text-[var(--muted)]"></span>
  </div>

  <!-- Main Grid: Chart + Regime Probabilities -->
  <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
    <div class="lg:col-span-2 bg-[var(--card)] border border-[var(--border)] rounded-xl p-3.5 space-y-2">
      <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div id="chartHeader" class="font-bold text-sm"></div>
        <div id="chartMetrics" class="font-mono text-[var(--muted)]"></div>
      </div>
      <div class="relative">
        <canvas id="cvMain" height="310"></canvas>
        <div id="tip" class="hidden pointer-events-none absolute top-2 right-2 bg-[var(--card)] border border-[var(--border)] rounded-lg px-2.5 py-2 text-[11px] font-mono shadow-lg"></div>
      </div>
      <div class="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-[var(--muted)] pt-1">
        <span><b class="text-slate-900 dark:text-white">● Nero:</b> Vada REALE (1h roll)</span>
        <span><b class="text-violet-600">━ Viola + banda:</b> Profilatore v1 (p50 + IQR / p10-90)</span>
        <span><b class="text-sky-500">╌ Blu:</b> AROME 2.5</span>
        <span><b class="text-emerald-500">╌ Verde:</b> WRF 1.5</span>
        <span><b class="text-amber-500">╌ Ambra:</b> MOLOCH 1.2</span>
        <span><b class="text-slate-400">⋯ Grigio:</b> ICON-2I</span>
      </div>
    </div>

    <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3.5 space-y-3">
      <div>
        <div class="text-xs font-bold uppercase tracking-wider text-[var(--muted)]">Stadio 1 — Probabilità Regimi</div>
        <div id="trueRegBadge" class="mt-1 text-xs font-mono"></div>
      </div>
      <div id="probBars" class="space-y-2 text-xs"></div>
      <div class="border-t border-[var(--border)] pt-2.5">
        <div class="text-xs font-bold uppercase tracking-wider text-[var(--muted)] mb-1.5">P(Maestrale NW) oraria stimata</div>
        <div id="nwStrip" class="grid grid-cols-13 gap-0.5 text-[10px] font-mono text-center"></div>
      </div>
    </div>
  </div>

  <!-- Physical Drivers Panel -->
  <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3.5 space-y-2">
    <div class="text-xs font-bold uppercase tracking-wider text-[var(--muted)]">Driver Fisici del Giorno (3D + Stazioni Reali + NWP)</div>
    <div id="sigGrid" class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2 text-xs font-mono"></div>
  </div>

  <script>
    const DATA = {data_json};
    const HOURS = DATA.hours;
    const REG_META = {{
      maestrale_rotazione: {{ label: "Maestrale Rotazione", col: "#9333ea" }},
      maestrale_forte:     {{ label: "Maestrale Forte",     col: "#059669" }},
      maestrale_debole:    {{ label: "Maestrale Debole",    col: "#0284c7" }},
      no_rotazione:        {{ label: "No Rotazione (NE)",   col: "#dc2626" }},
      altri_regimi:        {{ label: "Altri Regimi",        col: "#64748b" }},
    }};
    const st = {{ horizon: "H1", filtered: [], idx: 0, hoverH: null }};

    function applyFilter() {{
      const yr = document.getElementById("fltYr").value;
      const rg = document.getElementById("fltReg").value;
      st.filtered = DATA.days.filter(x => (yr === "all" || String(x.yr) === yr) && (rg === "all" || x.reg === rg));
      const sel = document.getElementById("selDay");
      sel.innerHTML = "";
      st.filtered.forEach((x, i) => {{
        const o = document.createElement("option");
        o.value = i;
        const p = x.h[st.horizon].p;
        const maxI = p.indexOf(Math.max(...p));
        const predName = DATA.classes[maxI].replace("maestrale_", "M.");
        const ok = DATA.classes[maxI] === x.reg ? "✓" : "✗";
        o.textContent = `${{x.d}} | ${{ok}} ${{x.reg.replace("maestrale_","M.")}} → ${{predName}} (${{p[maxI]}}%)`;
        sel.appendChild(o);
      }});
      document.getElementById("lblCount").textContent = `${{st.filtered.length}} giorni`;
      st.idx = 0;
      render();
    }}

    window.setHorizon = function(h) {{
      st.horizon = h;
      ["H0","H1","H2"].forEach(k => {{
        const b = document.getElementById("btn" + k);
        b.className = k === h
          ? "px-2.5 py-1.5 rounded-lg bg-violet-600 text-white font-semibold"
          : "px-2.5 py-1.5 rounded-lg border border-[var(--border)] font-semibold";
      }});
      const prevD = st.filtered[st.idx]?.d;
      applyFilter();
      const ni = st.filtered.findIndex(x => x.d === prevD);
      if (ni >= 0) {{ st.idx = ni; document.getElementById("selDay").value = ni; render(); }}
    }};

    window.stepDay = function(delta) {{
      if (!st.filtered.length) return;
      st.idx = (st.idx + delta + st.filtered.length) % st.filtered.length;
      document.getElementById("selDay").value = st.idx;
      render();
    }};

    function maePm(a, b) {{
      let s = 0, n = 0;
      for (let i = 3; i <= 11; i++) {{
        if (a[i] !== null && b[i] !== null) {{ s += Math.abs(a[i] - b[i]); n++; }}
      }}
      return n >= 3 ? (s / n).toFixed(1) : "—";
    }}

    function render() {{
      const day = st.filtered[st.idx];
      if (!day) return;
      const hd = day.h[st.horizon];
      const rm = REG_META[day.reg];
      document.getElementById("chartHeader").innerHTML = `${{day.d}} · <span style="color:${{rm.col}}">${{rm.label}}</span> <span class="text-xs font-normal text-[var(--muted)]">(${{day.tag}})</span>`;
      const mProf = maePm(hd.med, day.obs), mAr = maePm(day.ar25, day.obs), mIc = maePm(day.icon, day.obs);
      document.getElementById("chartMetrics").textContent = `MAE 11–19h: Prof=${{mProf}} kn | AR25=${{mAr}} | ICON=${{mIc}}` + (day.t_rot ? ` · Rot=${{day.t_rot}}` : "") + (day.t_ws ? ` · Win=${{day.t_ws}}–${{day.t_we}}` : "");

      const maxI = hd.p.indexOf(Math.max(...hd.p));
      const ok = DATA.classes[maxI] === day.reg;
      document.getElementById("trueRegBadge").innerHTML = `Reale: <b style="color:${{rm.col}}">${{rm.label}}</b> · Predetto (${{st.horizon}}): <b class="${{ok ? 'text-emerald-500' : 'text-amber-500'}}">${{REG_META[DATA.classes[maxI]].label}} (${{hd.p[maxI]}}%)</b>`;

      const order = ["maestrale_rotazione","maestrale_forte","maestrale_debole","no_rotazione","altri_regimi"];
      document.getElementById("probBars").innerHTML = order.map(c => {{
        const ci = DATA.classes.indexOf(c);
        const pct = hd.p[ci];
        const col = REG_META[c].col;
        return `<div>
          <div class="flex justify-between mb-0.5"><span>${{REG_META[c].label}}</span><span class="font-mono font-bold">${{pct.toFixed(0)}}%</span></div>
          <div class="w-full h-2.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
            <div class="h-full rounded-full" style="width:${{pct}}%;background:${{col}}"></div>
          </div>
        </div>`;
      }}).join("");

      document.getElementById("nwStrip").innerHTML = HOURS.map((hr, i) => {{
        const v = hd.nw[i];
        const bg = `rgba(16,185,129,${{(v/100)*0.75 + 0.05}})`;
        return `<div class="rounded p-1 border border-[var(--border)]" style="background:${{bg}}"><div>${{String(hr).padStart(2,'0')}}</div><div class="font-bold">${{Math.round(v)}}</div></div>`;
      }}).join("");

      const s = day.sig;
      const cards = [
        ["AR25 picco", s.ar25_pk, "kn"],
        ["WRF 1.5 picco", s.wrf_pk, "kn"],
        ["MOLOCH picco", s.mol_pk, "kn"],
        ["300m ENE 07h", s.as07_300, "kn"],
        ["300m ENE 10h", s.as10_300, "kn"],
        ["ΔP Gorg-Vada 07h", s.as07_dp, "hPa"],
        ["WRF HPBL 13h", s.wrf_hpbl, "m"],
        ["SIR Gorgona 09h", s.sir_gorg, "kn"],
        ["SIR Volterra 09h", s.sir_volt, "kn"],
        ["SIR Montecat 09h", s.sir_mont, "kn"],
        ["Vada RH 11h", s.vada_rh, "%"],
        ["Vada gspread 10-11:30", s.vada_gsp, "kn"],
        ["EPS %NW 15h", s.eps_nw !== null ? Math.round(s.eps_nw*100) : null, "%"],
        ["EPS std 15h", s.eps_std, "kn"],
      ];
      document.getElementById("sigGrid").innerHTML = cards.map(([lb, val, u]) => `
        <div class="bg-[var(--bg)] border border-[var(--border)] rounded-lg px-2.5 py-1.5">
          <div class="text-[10px] text-[var(--muted)] truncate">${{lb}}</div>
          <div class="text-sm font-bold">${{val !== null && val !== undefined ? val + " " + u : "—"}}</div>
        </div>
      `).join("");

      drawChart(day);
    }}

    function drawChart(day) {{
      const cv = document.getElementById("cvMain");
      const dpr = window.devicePixelRatio || 1;
      const W = cv.parentElement.clientWidth || 700;
      const H = Number(cv.dataset.logicalH || 310);
      cv.dataset.logicalH = H;
      cv.width = Math.round(W * dpr);
      cv.height = Math.round(H * dpr);
      cv.style.width = W + "px";
      cv.style.height = H + "px";
      const ctx = cv.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      const pad = {{ l: 38, r: 16, t: 14, b: 28 }};
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const hd = day.h[st.horizon];
      const allV = [...day.obs, ...hd.p90, ...day.ar25, ...day.wrf, ...day.mol].filter(v => v !== null);
      const yMax = Math.max(24, Math.ceil((Math.max(18, ...allV) + 2) / 5) * 5);
      const xOf = i => pad.l + (i / (HOURS.length - 1)) * pw;
      const yOf = v => pad.t + ph * (1 - v / yMax);

      // Grid
      ctx.strokeStyle = "rgba(148,163,184,0.22)";
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px monospace";
      for (let y = 0; y <= yMax; y += 5) {{
        const py = yOf(y);
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
        ctx.fillText(y + " kn", 4, py + 3);
      }}
      [12, 15].forEach((thr, idx) => {{
        const py = yOf(thr);
        ctx.save(); ctx.setLineDash([4, 4]);
        ctx.strokeStyle = idx === 0 ? "rgba(148,163,184,0.5)" : "rgba(245,158,11,0.6)";
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
        ctx.restore();
      }});
      HOURS.forEach((hr, i) => {{
        const px = xOf(i);
        ctx.fillText(String(hr).padStart(2, "0") + "h", px - 9, H - 8);
      }});

      // Bands p10-p90 & p25-p75
      function drawBand(lo, hi, fill) {{
        ctx.beginPath();
        HOURS.forEach((_, i) => {{ i === 0 ? ctx.moveTo(xOf(i), yOf(hi[i])) : ctx.lineTo(xOf(i), yOf(hi[i])); }});
        for (let i = HOURS.length - 1; i >= 0; i--) ctx.lineTo(xOf(i), yOf(lo[i]));
        ctx.closePath(); ctx.fillStyle = fill; ctx.fill();
      }}
      drawBand(hd.p10, hd.p90, "rgba(124,58,237,0.10)");
      drawBand(hd.p25, hd.p75, "rgba(124,58,237,0.24)");

      function drawLine(arr, col, lw, dash=[]) {{
        ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash);
        ctx.beginPath();
        let started = false;
        arr.forEach((v, i) => {{
          if (v === null) {{ started = false; return; }}
          if (!started) {{ ctx.moveTo(xOf(i), yOf(v)); started = true; }} else ctx.lineTo(xOf(i), yOf(v));
        }});
        ctx.stroke(); ctx.restore();
      }}
      drawLine(day.icon, "#94a3b8", 1.3, [2, 3]);
      drawLine(day.mol,  "#f59e0b", 1.5, [5, 3]);
      drawLine(day.wrf,  "#10b981", 1.5, [5, 3]);
      drawLine(day.ar25, "#0284c7", 1.7, [6, 3]);
      drawLine(hd.med,   "#7c3aed", 2.8, []);
      drawLine(day.obs,  "#0f172a", 2.6, []);

      // Real dots
      ctx.fillStyle = "#0f172a";
      day.obs.forEach((v, i) => {{
        if (v !== null) {{ ctx.beginPath(); ctx.arc(xOf(i), yOf(v), 3.2, 0, Math.PI * 2); ctx.fill(); }}
      }});

      if (st.hoverH !== null) {{
        const px = xOf(st.hoverH);
        ctx.save(); ctx.strokeStyle = "rgba(124,58,237,0.6)"; ctx.setLineDash([3,3]);
        ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
        ctx.restore();
      }}
    }}

    const cv = document.getElementById("cvMain");
    cv.addEventListener("mousemove", e => {{
      const rect = cv.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const i = Math.max(0, Math.min(HOURS.length - 1, Math.round(((x - 38) / (rect.width - 54)) * (HOURS.length - 1))));
      st.hoverH = i;
      const day = st.filtered[st.idx];
      if (!day) return;
      const hd = day.h[st.horizon];
      const tip = document.getElementById("tip");
      tip.classList.remove("hidden");
      tip.innerHTML = `<div class="font-bold">${{String(HOURS[i]).padStart(2,'0')}}:00 sol.</div>
        <div>Reale: <b>${{day.obs[i] ?? "—"}} kn</b> (${{day.wd[i] !== null ? Math.round(day.wd[i]) + "°" : "—"}})</div>
        <div class="text-violet-500">Prof: <b>${{hd.med[i]}} kn</b> [${{hd.p25[i]}}–${{hd.p75[i]}}]</div>
        <div>AR25: ${{day.ar25[i] ?? "—"}} | WRF: ${{day.wrf[i] ?? "—"}} | MOL: ${{day.mol[i] ?? "—"}}</div>`;
      drawChart(day);
    }});
    cv.addEventListener("mouseleave", () => {{
      st.hoverH = null;
      document.getElementById("tip").classList.add("hidden");
      if (st.filtered[st.idx]) drawChart(st.filtered[st.idx]);
    }});

    document.getElementById("fltYr").onchange = applyFilter;
    document.getElementById("fltReg").onchange = applyFilter;
    document.getElementById("selDay").onchange = e => {{ st.idx = Number(e.target.value); render(); }};
    window.addEventListener("keydown", e => {{ if (e.key === "ArrowLeft") stepDay(-1); if (e.key === "ArrowRight") stepDay(1); }});
    window.addEventListener("resize", () => {{ if (st.filtered[st.idx]) drawChart(st.filtered[st.idx]); }});
    applyFilter();
  </script>
</body>
</html>'''


if __name__ == "__main__":
    main()

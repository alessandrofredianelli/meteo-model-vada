import os
import glob
import math
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
MH_DIR = os.path.join(DATA_DIR, "meteohub_mj2026")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

MS_TO_KN = 1.9438444924406

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def uv_to_ws_wd(u, v):
    """Meteorological wind speed (kn) and direction FROM (deg) from earth-relative u,v (m/s)."""
    ws = np.hypot(u, v) * MS_TO_KN
    wd = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return ws, wd


def circ_diff_deg(mod_deg, obs_deg):
    """Signed circular difference mod - obs in [-180, 180]."""
    d = (mod_deg - obs_deg + 180.0) % 360.0 - 180.0
    return d


def sector_label(deg):
    if pd.isna(deg):
        return "NA"
    if 292.5 <= deg < 337.5:
        return "NW (Maestrale)"
    if 247.5 <= deg < 292.5:
        return "W (Ponente/Brezza)"
    if 157.5 <= deg < 247.5:
        return "S/SW (Ostro-Libeccio)"
    if 22.5 <= deg < 157.5:
        return "NE/E/SE (Terra)"
    return "N (Tramontana)"


def load_vada_obs():
    """Load VADA_(LAMMA).csv (15m, Etc/GMT-1) for May-June 2026 + rolling 60m & peak."""
    df = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
    df["dt"] = pd.to_datetime(df["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    # Keep 2026-04-30 to 2026-07-01 for clean rolling boundaries
    df = df[(df["dt"] >= "2026-04-30 22:00:00") & (df["dt"] <= "2026-07-01 02:00:00")].copy()
    ws_c = next(c for c in df.columns if "Vento_Media" in c)
    wd_c = next(c for c in df.columns if "Direzione" in c)
    wg_c = next(c for c in df.columns if "Vento_Massima" in c)
    pr_c = next(c for c in df.columns if "Pressione" in c)
    rh_c = next(c for c in df.columns if "Umidit" in c)
    rad_c = next(c for c in df.columns if "Radiazione" in c)

    df["ws_15m"] = pd.to_numeric(df[ws_c], errors="coerce") * MS_TO_KN
    df["wg_15m"] = pd.to_numeric(df[wg_c], errors="coerce") * MS_TO_KN
    df["wd_15m"] = pd.to_numeric(df[wd_c], errors="coerce")
    df["pres_hpa"] = pd.to_numeric(df[pr_c], errors="coerce")
    df["rh_pct"] = pd.to_numeric(df[rh_c], errors="coerce")
    df["rad"] = pd.to_numeric(df[rad_c], errors="coerce")

    rad_ang = np.deg2rad(df["wd_15m"])
    df["u_15m"] = -df["ws_15m"] * np.sin(rad_ang)
    df["v_15m"] = -df["ws_15m"] * np.cos(rad_ang)

    # Regular 15-min grid for clean centered rolling mean (5 points = +/-30 min, 60-min window)
    full_idx = pd.date_range("2026-04-30 22:00:00", "2026-07-01 02:00:00", freq="15min")
    df = df.drop_duplicates("dt").set_index("dt").reindex(full_idx)

    df["ws_roll1h"] = df["ws_15m"].rolling(5, center=True, min_periods=3).mean()
    df["ws_max1h"]  = df["ws_15m"].rolling(5, center=True, min_periods=3).max()
    df["wg_max1h"]  = df["wg_15m"].rolling(5, center=True, min_periods=3).max()
    df["u_roll1h"]  = df["u_15m"].rolling(5, center=True, min_periods=3).mean()
    df["v_roll1h"]  = df["v_15m"].rolling(5, center=True, min_periods=3).mean()
    df["wd_roll1h"] = (np.degrees(np.arctan2(-df["u_roll1h"], -df["v_roll1h"])) + 360.0) % 360.0

    # Sample at exact :00 hours (Etc/GMT-1) for May-June 2026
    obs_h = df[(df.index.minute == 0) & (df.index >= "2026-05-01 00:00:00") & (df.index < "2026-07-01 00:00:00")].copy()
    obs_h.index.name = "dt"
    obs_h = obs_h.reset_index()
    obs_h["date"] = obs_h["dt"].dt.strftime("%Y-%m-%d")
    obs_h["hour"] = obs_h["dt"].dt.hour

    # Also keep 15m daytime for true daily peaks / duration
    obs_15 = df[(df.index >= "2026-05-01 00:00:00") & (df.index < "2026-07-01 00:00:00")].copy()
    obs_15.index.name = "dt"
    obs_15 = obs_15.reset_index()
    obs_15["date"] = obs_15["dt"].dt.strftime("%Y-%m-%d")
    obs_15["hour"] = obs_15["dt"].dt.hour
    return obs_h, obs_15


def load_openmeteo_nwp():
    """Load AR25, AR_HD, ICON_OM (already in knots and Etc/GMT-1) for May-June 2026."""
    nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp["dt"] = pd.to_datetime(nwp["time_solare"])
    nwp = nwp[(nwp["dt"] >= "2026-05-01 00:00:00") & (nwp["dt"] < "2026-07-01 00:00:00")].drop_duplicates("dt").copy()

    out = {"dt": nwp["dt"]}
    mapping = {
        "AR25": "meteofrance_arome_france",
        "AR_HD": "meteofrance_arome_france_hd",
        "ICON_OM": "italia_meteo_arpae_icon_2i",
    }
    for tag, suf in mapping.items():
        out[f"ws_{tag}"] = pd.to_numeric(nwp[f"wind_speed_10m_{suf}"], errors="coerce")
        out[f"wd_{tag}"] = pd.to_numeric(nwp[f"wind_direction_10m_{suf}"], errors="coerce")
        out[f"wg_{tag}"] = pd.to_numeric(nwp[f"wind_gusts_10m_{suf}"], errors="coerce")
        out[f"t2_{tag}"] = pd.to_numeric(nwp[f"temperature_2m_{suf}"], errors="coerce")
    return pd.DataFrame(out)


def load_meteohub_all():
    """Load all extracted MeteoHub parquets and convert UTC -> Etc/GMT-1 (+1h fixed solar)."""
    files = sorted(glob.glob(os.path.join(MH_DIR, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {MH_DIR}")
    dfs = [pd.read_parquet(f) for f in files]
    mh = pd.concat(dfs, ignore_index=True)
    # Fix GRIB2 stepUnits=0 (minute) stored as *60 (seconds) when > 1440 min (24h)
    mh["step_min"] = np.where(mh["step_min"] > 1440, mh["step_min"] // 60, mh["step_min"]).astype(int)
    mh["reftime_utc_dt"] = pd.to_datetime(mh["reftime_utc"])
    mh["valid_utc_dt"]   = mh["reftime_utc_dt"] + pd.to_timedelta(mh["step_min"], unit="m")
    # Fixed Italian solar time (Etc/GMT-1 = UTC + 1 hour ALWAYS, never CEST)
    mh["reftime_sol"] = mh["reftime_utc_dt"] + pd.Timedelta(hours=1)
    mh["dt"]          = mh["valid_utc_dt"] + pd.Timedelta(hours=1)
    mh["date"]        = mh["dt"].dt.strftime("%Y-%m-%d")
    mh["hour"]        = mh["dt"].dt.hour
    return mh


def pivot_wind_10m(mh, model_name, point="vada", dedup_keep="last"):
    """Extract 10m wind (ws in kn, wd in deg, u/v in m/s) for a MeteoHub model & point."""
    sub = mh[
        (mh["model"] == model_name)
        & (mh["point"] == point)
        & (mh["level_type"] == "heightAboveGround")
        & (mh["level_val"] == 10)
        & (mh["param"].isin(["u", "v"]))
    ].copy()
    if sub.empty:
        return pd.DataFrame()
    piv = sub.pivot_table(
        index=["reftime_sol", "step_min", "dt"],
        columns="param",
        values="value",
        aggfunc="mean",
    ).reset_index()
    if "u" not in piv.columns or "v" not in piv.columns:
        return pd.DataFrame()
    piv["ws"], piv["wd"] = uv_to_ws_wd(piv["u"].values, piv["v"].values)
    # Keep only valid times within May-June 2026
    piv = piv[(piv["dt"] >= "2026-05-01 00:00:00") & (piv["dt"] < "2026-07-01 00:00:00")].copy()
    return piv.sort_values(["dt", "reftime_sol"])


def best_lag_and_aligned_err(obs_s, mod_s, max_lag=4):
    """
    Compute optimal lag tau* in [-max_lag, +max_lag] hours that maximizes correlation / minimizes MAE
    between mod(t + tau) and obs(t). Positive tau means model is LATE (peaks later than obs),
    negative tau means model is EARLY (peaks earlier than obs):
      if mod(t) = obs(t - delta), then mod peaks delta hours LATE, so shifting mod left by +delta
      aligns mod(t + delta) with obs(t).
    """
    # Align on common hourly grid 07..20
    s_obs = obs_s.dropna()
    s_mod = mod_s.dropna()
    if len(s_obs) < 6 or len(s_mod) < 5:
        return np.nan, np.nan, np.nan
    # Interpolate bi-hourly models linearly ONLY inside daytime window for shape/lag estimation
    hrs = np.arange(8, 20)
    o = obs_s.reindex(hrs).interpolate(limit=1)
    m = mod_s.reindex(hrs).interpolate(limit=2)
    valid = o.notna() & m.notna()
    if valid.sum() < 6:
        return np.nan, np.nan, np.nan

    ov = o[valid].values
    mv = m[valid].values
    raw_mae = float(np.mean(np.abs(mv - ov)))

    best_tau = 0
    best_mae = raw_mae
    for tau in range(-max_lag, max_lag + 1):
        # shift mod by -tau -> compare mod(t + tau) with obs(t)
        m_sh = m.shift(-tau)
        v = o.notna() & m_sh.notna()
        if v.sum() < 5:
            continue
        cur_mae = float(np.mean(np.abs(m_sh[v].values - o[v].values)))
        if cur_mae < best_mae - 1e-6:
            best_mae = cur_mae
            best_tau = tau
    return float(best_tau), raw_mae, best_mae


def main():
    print("[1/5] Loading Vada real observations, Open-Meteo NWP, and MeteoHub datasets...", flush=True)
    obs_h, obs_15 = load_vada_obs()
    om = load_openmeteo_nwp()
    mh = load_meteohub_all()

    print("  Loaded MeteoHub models:", mh["model"].value_counts().to_dict(), flush=True)

    # Check UV rotation / direction sanity of MeteoHub models vs Vada real wind
    print("\n[CHECK] Wind direction sanity check (circular median diff mod - obs when ws_obs >= 10 kn):", flush=True)

    # Build unified hourly daytime table (dt = Etc/GMT-1) for Vada
    master = pd.merge(obs_h, om, on="dt", how="left")

    # Add MeteoHub forecast models (keeping their main daytime forecast curve, one value per valid dt)
    mh_forecast_models = {
        "ICON_2I_00Z":    "ICON_2I_00Z",
        "ICON_RUC_06Z":   "ICON_RUC_06Z",
        "WRF_15KM_00Z":   "WRF_15KM_00Z",
        "WRF_DA_ITA_00Z": "WRF_DA_ITA_00Z",
        "MOLOCH_12KM_03Z":"MOLOCH_12KM_03Z",
    }
    for tag, mname in mh_forecast_models.items():
        piv = pivot_wind_10m(mh, mname, point="vada")
        if piv.empty:
            print(f"  [WARN] Empty dataset for {mname}")
            continue
        # For each dt, take the forecast from that day's run (reftime_sol <= dt)
        piv = piv.sort_values(["dt", "step_min"]).drop_duplicates("dt", keep="first")
        piv = piv.rename(columns={"ws": f"ws_{tag}", "wd": f"wd_{tag}", "u": f"u_{tag}", "v": f"v_{tag}"})
        master = pd.merge(master, piv[["dt", f"ws_{tag}", f"wd_{tag}", f"u_{tag}", f"v_{tag}"]], on="dt", how="left")

        # Sanity check direction
        m_chk = master[(master["ws_roll1h"] >= 10.0) & (master[f"ws_{tag}"].notna())]
        if len(m_chk) > 10:
            cd = circ_diff_deg(m_chk[f"wd_{tag}"], m_chk["wd_roll1h"])
            print(f"  {tag:16s}: n={len(m_chk):4d}, med_dDir={np.nanmedian(cd):+5.1f} deg, med_|dDir|={np.nanmedian(np.abs(cd)):4.1f} deg", flush=True)

    # Also check Open-Meteo models direction
    for tag in ["AR25", "AR_HD", "ICON_OM"]:
        m_chk = master[(master["ws_roll1h"] >= 10.0) & (master[f"ws_{tag}"].notna())]
        cd = circ_diff_deg(m_chk[f"wd_{tag}"], m_chk["wd_roll1h"])
        print(f"  {tag:16s}: n={len(m_chk):4d}, med_dDir={np.nanmedian(cd):+5.1f} deg, med_|dDir|={np.nanmedian(np.abs(cd)):4.1f} deg", flush=True)

    ALL_MODELS = ["AR25", "AR_HD", "ICON_OM", "ICON_2I_00Z", "ICON_RUC_06Z", "WRF_15KM_00Z", "WRF_DA_ITA_00Z", "MOLOCH_12KM_03Z"]
    ALL_MODELS = [m for m in ALL_MODELS if f"ws_{m}" in master.columns and master[f"ws_{m}"].notna().sum() > 50]

    # -----------------------------------------------------------------------
    # 2. DAY-BY-DAY DECOMPOSITION (09:00 - 19:00 SOLAR, 61 DAYS)
    # -----------------------------------------------------------------------
    print("\n[2/5] Computing day-by-day gap decomposition (Peak, Timing, Aligned Shape, Duration, Dir)...", flush=True)
    day_mask = (master["hour"] >= 9) & (master["hour"] <= 19)
    master_day = master[day_mask].copy()

    # Dominant windy sector per day from real 15m observations (09:00-19:00)
    obs15_day = obs_15[(obs_15["hour"] >= 9) & (obs_15["hour"] <= 19)].copy()
    obs15_day["sec"] = obs15_day["wd_15m"].apply(sector_label)
    dom_sec_map = {}
    for dt_str, grp in obs15_day.groupby("date"):
        w8 = grp[grp["ws_15m"] >= 8.0]
        if len(w8) >= 2:
            dom_sec_map[dt_str] = w8["sec"].value_counts().index[0]
        else:
            dom_sec_map[dt_str] = "Calma (<8kn)"

    # Common evaluation hours across ALL models (bi-hourly models have 09/10..18/19 -> evaluate BOTH on native hours AND interpolated hourly 09..19)
    daily_rows = []
    for dt_str, g in master_day.groupby("date"):
        g = g.set_index("hour").sort_index()
        obs_s = g["ws_roll1h"]
        obs_15_max = obs15_day[obs15_day["date"] == dt_str]["ws_15m"].max()
        obs_peak = float(obs_s.max()) if obs_s.notna().any() else np.nan
        obs_tpeak = float(obs_s.idxmax()) if obs_s.notna().any() else np.nan
        obs_h12 = float((obs_s >= 12.0).sum())
        obs_h15 = float((obs_s >= 15.0).sum())
        obs_wd_s = g["wd_roll1h"]

        row = {
            "date": dt_str,
            "month": int(dt_str[5:7]),
            "regime": dom_sec_map.get(dt_str, "NA"),
            "obs_peak_roll1h": obs_peak,
            "obs_peak_15m": float(obs_15_max) if pd.notna(obs_15_max) else np.nan,
            "obs_tpeak": obs_tpeak,
            "obs_h12": obs_h12,
            "obs_h15": obs_h15,
            "obs_mean_day": float(obs_s.mean()),
        }

        for m in ALL_MODELS:
            ms_raw = g[f"ws_{m}"]
            md_raw = g[f"wd_{m}"]
            # Interpolate smoothly across 2h steps inside 09..19 so peak/duration/lag are directly comparable on 1h grid
            ms_1h = ms_raw.reindex(range(9, 20)).interpolate(method="linear", limit=2)
            # Also evaluate exact native timestamps (no interpolation!) for unbiased residual median
            both_nat = obs_s.notna() & ms_raw.notna()
            if both_nat.sum() >= 3:
                res_nat = (ms_raw[both_nat] - obs_s[both_nat]).values
                row[f"gap_med_{m}"] = float(np.median(res_nat))
                row[f"gap_p75_{m}"] = float(np.percentile(res_nat, 75))
                row[f"gap_p25_{m}"] = float(np.percentile(res_nat, 25))
                row[f"abs_med_{m}"] = float(np.median(np.abs(res_nat)))
            else:
                row[f"gap_med_{m}"] = np.nan
                row[f"gap_p75_{m}"] = np.nan
                row[f"gap_p25_{m}"] = np.nan
                row[f"abs_med_{m}"] = np.nan

            if ms_1h.notna().sum() >= 6 and pd.notna(obs_peak):
                m_peak = float(ms_1h.max())
                m_tpeak = float(ms_1h.idxmax())
                row[f"dpeak_{m}"] = m_peak - obs_peak
                row[f"dtpeak_{m}"] = m_tpeak - obs_tpeak
                row[f"dh12_{m}"] = float((ms_1h >= 12.0).sum()) - obs_h12
                row[f"dh15_{m}"] = float((ms_1h >= 15.0).sum()) - obs_h15
                tau, raw_mae, al_mae = best_lag_and_aligned_err(obs_s, ms_raw, max_lag=4)
                row[f"tau_{m}"] = tau
                row[f"raw_mae_{m}"] = raw_mae
                row[f"aligned_mae_{m}"] = al_mae
            else:
                for k in ["dpeak", "dtpeak", "dh12", "dh15", "tau", "raw_mae", "aligned_mae"]:
                    row[f"{k}_{m}"] = np.nan

            # Direction error only when obs or mod >= 8 kn on native timestamps
            wmask = both_nat & ((obs_s >= 8.0) | (ms_raw >= 8.0)) & obs_wd_s.notna() & md_raw.notna()
            if wmask.sum() >= 2:
                cd = circ_diff_deg(md_raw[wmask].values, obs_wd_s[wmask].values)
                row[f"ddir_med_{m}"] = float(np.median(cd))
                row[f"abs_ddir_med_{m}"] = float(np.median(np.abs(cd)))
            else:
                row[f"ddir_med_{m}"] = np.nan
                row[f"abs_ddir_med_{m}"] = np.nan

        daily_rows.append(row)

    daily = pd.DataFrame(daily_rows).sort_values("date").reset_index(drop=True)
    daily["date_dt"] = pd.to_datetime(daily["date"])

    # -----------------------------------------------------------------------
    # 3. T0 PROFILES (SURFACE + LAND-SEA GRADIENT + VERTICAL MODEL LEVELS)
    # -----------------------------------------------------------------------
    print("[3/5] Extracting t0 error profiles, land-sea gradients, and vertical ASSIM profiles...", flush=True)

    # 3a. Pure t0 (step_min == 0) vs Vada real obs for each MeteoHub model
    t0_stats = []
    t0_models_list = ["ICON_RUC_T0", "ICON_2I_00Z", "WRF_15KM_00Z", "WRF_DA_ITA_00Z", "MOLOCH_12KM_03Z"]
    for mname in t0_models_list:
        piv = pivot_wind_10m(mh, mname, point="vada")
        if piv.empty:
            continue
        piv0 = piv[piv["step_min"] == 0].copy()
        mrg = pd.merge(piv0, obs_h[["dt", "ws_roll1h", "wd_roll1h", "hour"]], on="dt", how="inner")
        mrg["gap_t0"] = mrg["ws"] - mrg["ws_roll1h"]
        for hr, grp in mrg.groupby("hour"):
            if len(grp) < 15:
                continue
            gvals = grp["gap_t0"].dropna().values
            w8 = grp[(grp["ws_roll1h"] >= 8.0) | (grp["ws"] >= 8.0)]
            ddir = circ_diff_deg(w8["wd"].values, w8["wd_roll1h"].values) if len(w8) >= 5 else np.array([np.nan])
            t0_stats.append({
                "model": mname,
                "hour_sol": int(hr),
                "n": len(gvals),
                "obs_p50": np.median(grp["ws_roll1h"].dropna()),
                "mod_p50": np.median(grp["ws"].dropna()),
                "gap_p10": np.percentile(gvals, 10),
                "gap_p25": np.percentile(gvals, 25),
                "gap_p50": np.percentile(gvals, 50),
                "gap_p75": np.percentile(gvals, 75),
                "gap_p90": np.percentile(gvals, 90),
                "abs_p50": np.median(np.abs(gvals)),
                "ddir_abs_p50": np.nanmedian(np.abs(ddir)),
            })

    # Also add ICON_ASSIM_SURF (valid 07:00 and 13:00 solare, step_min=60)
    piv_as_vada = pivot_wind_10m(mh, "ICON_ASSIM_SURF", point="vada")
    if not piv_as_vada.empty:
        mrg_as = pd.merge(piv_as_vada, obs_h[["dt", "ws_roll1h", "wd_roll1h", "hour"]], on="dt", how="inner")
        mrg_as["gap_t0"] = mrg_as["ws"] - mrg_as["ws_roll1h"]
        for hr, grp in mrg_as.groupby("hour"):
            if len(grp) < 15:
                continue
            gvals = grp["gap_t0"].dropna().values
            w8 = grp[(grp["ws_roll1h"] >= 8.0) | (grp["ws"] >= 8.0)]
            ddir = circ_diff_deg(w8["wd"].values, w8["wd_roll1h"].values) if len(w8) >= 5 else np.array([np.nan])
            t0_stats.append({
                "model": "ICON_ASSIM_SURF",
                "hour_sol": int(hr),
                "n": len(gvals),
                "obs_p50": np.median(grp["ws_roll1h"].dropna()),
                "mod_p50": np.median(grp["ws"].dropna()),
                "gap_p10": np.percentile(gvals, 10),
                "gap_p25": np.percentile(gvals, 25),
                "gap_p50": np.percentile(gvals, 50),
                "gap_p75": np.percentile(gvals, 75),
                "gap_p90": np.percentile(gvals, 90),
                "abs_p50": np.median(np.abs(gvals)),
                "ddir_abs_p50": np.nanmedian(np.abs(ddir)),
            })
    t0_df = pd.DataFrame(t0_stats).sort_values(["model", "hour_sol"])

    # 3b. Spatial profile: Gorgona -> off_25nw -> off_10w -> vada -> inland_12e (daytime 12-16 solare)
    spatial_pts = ["gorgona", "off_25nw", "off_10w", "vada", "inland_12e"]
    spatial_rows = []
    for mname in ["ICON_2I_00Z", "ICON_RUC_06Z", "WRF_15KM_00Z", "WRF_DA_ITA_00Z", "MOLOCH_12KM_03Z", "ICON_ASSIM_SURF"]:
        vals_pt = {}
        for pt in spatial_pts:
            piv = pivot_wind_10m(mh, mname, point=pt)
            if piv.empty:
                continue
            # Filter afternoon 12..16 solare (or 13:00 for ASSIM)
            sub_af = piv[(piv["dt"].dt.hour >= 12) & (piv["dt"].dt.hour <= 16)]
            if len(sub_af) > 20:
                vals_pt[pt] = (float(sub_af["ws"].median()), float(sub_af["ws"].quantile(0.75)))
        if vals_pt:
            r = {"model": mname}
            for pt in spatial_pts:
                r[f"{pt}_p50"] = vals_pt.get(pt, (np.nan, np.nan))[0]
            if pd.notna(r.get("vada_p50")) and r["vada_p50"] > 0:
                r["ratio_off25_vada"] = r["off_25nw_p50"] / r["vada_p50"]
                r["ratio_gorgona_vada"] = r["gorgona_p50"] / r["vada_p50"]
                r["ratio_inland_vada"] = r["inland_12e_p50"] / r["vada_p50"]
            spatial_rows.append(r)
    spatial_df = pd.DataFrame(spatial_rows)

    # 3c. Morning t0 physical profile features per day (from ICON_ASSIM_ML @ 07:00 sol + ICON_ASSIM_SURF @ 07:00 & 13:00 sol + WRF_DA_ITA @ 07:00 & 13:00)
    t0_daily = pd.DataFrame({"date": daily["date"]})

    # ICON_ASSIM_ML (07:00 solare -> valid_utc 06:00)
    aml = mh[mh["model"] == "ICON_ASSIM_ML"].copy()
    if not aml.empty:
        # level_val: 65 (~10m), 62 (~110m), 59 (~300m), 55 (~700m)
        for pt_tag, pt_name in [("vada", "vada"), ("off", "off_25nw")]:
            sub_pt = aml[aml["point"] == pt_name]
            piv_ml = sub_pt.pivot_table(index="date", columns=["param", "level_val"], values="value", aggfunc="mean")
            for lv in [65, 62, 59, 55]:
                if ("t", lv) in piv_ml.columns:
                    t0_daily[f"T_ml{lv}_{pt_tag}"] = t0_daily["date"].map(piv_ml[("t", lv)] - 273.15)
                if ("u", lv) in piv_ml.columns and ("v", lv) in piv_ml.columns:
                    ws_lv = np.hypot(piv_ml[("u", lv)], piv_ml[("v", lv)]) * MS_TO_KN
                    t0_daily[f"ws_ml{lv}_{pt_tag}"] = t0_daily["date"].map(ws_lv)
            # Derived inversion & shear indices at 07:00 solare
            if f"T_ml59_{pt_tag}" in t0_daily and f"T_ml65_{pt_tag}" in t0_daily:
                t0_daily[f"dT_inv300_{pt_tag}"] = t0_daily[f"T_ml59_{pt_tag}"] - t0_daily[f"T_ml65_{pt_tag}"]
            if f"T_ml55_{pt_tag}" in t0_daily and f"T_ml65_{pt_tag}" in t0_daily:
                t0_daily[f"dT_inv700_{pt_tag}"] = t0_daily[f"T_ml55_{pt_tag}"] - t0_daily[f"T_ml65_{pt_tag}"]
            if f"ws_ml59_{pt_tag}" in t0_daily and f"ws_ml65_{pt_tag}" in t0_daily:
                t0_daily[f"shear300_{pt_tag}"] = t0_daily[f"ws_ml59_{pt_tag}"] - t0_daily[f"ws_ml65_{pt_tag}"]
            if f"ws_ml55_{pt_tag}" in t0_daily and f"ws_ml65_{pt_tag}" in t0_daily:
                t0_daily[f"shear700_{pt_tag}"] = t0_daily[f"ws_ml55_{pt_tag}"] - t0_daily[f"ws_ml65_{pt_tag}"]

    # ICON_ASSIM_SURF @ 07:00 and 13:00 solare: land-sea deltaT, 925hPa wind, offshore wind
    asurf = mh[mh["model"] == "ICON_ASSIM_SURF"].copy()
    if not asurf.empty:
        for hr_tag, hr_val in [("07h", 7), ("13h", 13)]:
            s_hr = asurf[asurf["hour"] == hr_val]
            # T2m land-sea gradient
            t2 = s_hr[(s_hr["param"] == "t") & (s_hr["level_val"] == 2)].pivot_table(index="date", columns="point", values="value", aggfunc="mean")
            if "inland_12e" in t2.columns and "off_25nw" in t2.columns:
                t0_daily[f"dT_land_sea_{hr_tag}"] = t0_daily["date"].map(t2["inland_12e"] - t2["off_25nw"])
            if "vada" in t2.columns and "off_25nw" in t2.columns:
                t0_daily[f"dT_vada_sea_{hr_tag}"] = t0_daily["date"].map(t2["vada"] - t2["off_25nw"])
            # 925 hPa wind & temp at Vada
            s925 = s_hr[(s_hr["point"] == "vada") & (s_hr["level_val"] == 925)].pivot_table(index="date", columns="param", values="value", aggfunc="mean")
            if "u" in s925.columns and "v" in s925.columns:
                ws925, wd925 = uv_to_ws_wd(s925["u"], s925["v"])
                t0_daily[f"ws925_assim_{hr_tag}"] = t0_daily["date"].map(ws925)
                t0_daily[f"u925_assim_{hr_tag}"]  = t0_daily["date"].map(s925["u"] * MS_TO_KN)
            if "t" in s925.columns and "vada" in t2.columns:
                t0_daily[f"dT_925_2m_{hr_tag}"] = t0_daily["date"].map((s925["t"] - t2["vada"]))
            # 10m wind offshore vs vada at 07h / 13h
            s10 = s_hr[(s_hr["level_val"] == 10) & (s_hr["param"].isin(["u", "v"]))].pivot_table(index="date", columns=["point", "param"], values="value", aggfunc="mean")
            for pt in ["vada", "off_25nw", "gorgona"]:
                if (pt, "u") in s10.columns and (pt, "v") in s10.columns:
                    t0_daily[f"ws10_{pt}_{hr_tag}"] = t0_daily["date"].map(np.hypot(s10[(pt, "u")], s10[(pt, "v")]) * MS_TO_KN)
            if f"ws10_gorgona_{hr_tag}" in t0_daily and f"ws10_vada_{hr_tag}" in t0_daily:
                t0_daily[f"dws_gorg_vada_{hr_tag}"] = t0_daily[f"ws10_gorgona_{hr_tag}"] - t0_daily[f"ws10_vada_{hr_tag}"]

    # Multi-model morning t0 & daytime spread (disagreement across models!)
    day_peaks_df = pd.DataFrame({m: daily[f"dpeak_{m}"] + daily["obs_peak_roll1h"] for m in ALL_MODELS})
    t0_daily["nwp_peak_spread_iqr"] = day_peaks_df.quantile(0.75, axis=1) - day_peaks_df.quantile(0.25, axis=1)
    t0_daily["nwp_peak_spread_std"] = day_peaks_df.std(axis=1)

    # Morning obs wind at 07:00 & 09:00 + pressure tendency 04:00->09:00
    obs_07 = obs_h[obs_h["hour"] == 7].set_index("date")
    obs_09 = obs_h[obs_h["hour"] == 9].set_index("date")
    obs_04 = obs_h[obs_h["hour"] == 4].set_index("date")
    t0_daily["obs_ws_07h"] = t0_daily["date"].map(obs_07["ws_roll1h"])
    t0_daily["obs_ws_09h"] = t0_daily["date"].map(obs_09["ws_roll1h"])
    t0_daily["obs_dP_04_09"] = t0_daily["date"].map(obs_09["pres_hpa"] - obs_04["pres_hpa"])
    t0_daily["obs_rh_09h"] = t0_daily["date"].map(obs_09["rh_pct"])

    # RUC 07:00 t0 gap (already visible at 07:00 solar!)
    piv_r06 = pivot_wind_10m(mh, "ICON_RUC_06Z", point="vada")
    if not piv_r06.empty:
        r06_0 = piv_r06[piv_r06["step_min"] == 0].copy()
        r06_0["date"] = r06_0["dt"].dt.strftime("%Y-%m-%d")
        r06_0 = r06_0.drop_duplicates("date").set_index("date")
        t0_daily["ruc06_t0_gap"] = t0_daily["date"].map(r06_0["ws"]) - t0_daily["obs_ws_07h"]

    full_daily = pd.merge(daily, t0_daily, on="date", how="left")
    full_daily.to_parquet(os.path.join(DATA_DIR, "analysis_daily_mj2026.parquet"), index=False)
    master.to_parquet(os.path.join(DATA_DIR, "analysis_hourly_mj2026.parquet"), index=False)

    # -----------------------------------------------------------------------
    # 4. GENERATE 4 HIGH-DENSITY FIGURES
    # -----------------------------------------------------------------------
    print("[4/5] Generating figures...", flush=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    COLORS = {
        "AR25": "#1f77b4",
        "AR_HD": "#17becf",
        "ICON_OM": "#ff7f0e",
        "ICON_2I_00Z": "#d62728",
        "ICON_RUC_06Z": "#2ca02c",
        "WRF_15KM_00Z": "#9467bd",
        "WRF_DA_ITA_00Z": "#8c564b",
        "MOLOCH_12KM_03Z": "#e377c2",
    }

    # --- FIG 1: Rolling 7-day median + IQR of daily peak gap & Hourly diurnal gap bands ---
    fig, axes = plt.subplots(2, 1, figsize=(14, 9.5), gridspec_kw={"height_ratios": [1.15, 1.0]})
    ax = axes[0]
    plot_models_f1 = [m for m in ["AR25", "ICON_2I_00Z", "ICON_RUC_06Z", "WRF_15KM_00Z", "WRF_DA_ITA_00Z", "MOLOCH_12KM_03Z"] if m in ALL_MODELS]
    for m in plot_models_f1:
        s = full_daily.set_index("date_dt")[f"dpeak_{m}"]
        rmed = s.rolling(7, center=True, min_periods=4).median()
        rp25 = s.rolling(7, center=True, min_periods=4).quantile(0.25)
        rp75 = s.rolling(7, center=True, min_periods=4).quantile(0.75)
        c = COLORS[m]
        ax.plot(rmed.index, rmed.values, label=m, color=c, lw=2.2)
        if m in ("AR25", "ICON_RUC_06Z", "MOLOCH_12KM_03Z"):
            ax.fill_between(rmed.index, rp25.values, rp75.values, color=c, alpha=0.10)
    ax.axhline(0, color="black", lw=1.2, ls="--")
    ax.axvline(pd.Timestamp("2026-06-17"), color="crimson", lw=1.4, ls=":", label="ICON-2I upgrade (17 Giu)")
    ax.set_title("Evoluzione Stagionale: Mediana Mobile 7 Giorni del Gap di Picco (Modello − Reale Vada, kn) — Mag-Giu 2026", fontsize=12, fontweight="bold")
    ax.set_ylabel("ΔPicco diurno (kn)\n[>0 sovrastima | <0 sottostima]")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(ncol=4, loc="upper right", fontsize=9)
    ax.set_ylim(-8, 8)

    # Bottom panel: Diurnal hour-by-hour gap P25-P50-P75
    ax2 = axes[1]
    for m in plot_models_f1:
        sub = master[(master["hour"] >= 7) & (master["hour"] <= 19)].copy()
        sub["gap"] = sub[f"ws_{m}"] - sub["ws_roll1h"]
        grp = sub.groupby("hour")["gap"].agg(
            p25=lambda x: np.nanpercentile(x.dropna(), 25) if x.notna().sum() >= 10 else np.nan,
            p50=lambda x: np.nanmedian(x.dropna()) if x.notna().sum() >= 10 else np.nan,
            p75=lambda x: np.nanpercentile(x.dropna(), 75) if x.notna().sum() >= 10 else np.nan,
        ).dropna()
        c = COLORS[m]
        ax2.plot(grp.index, grp["p50"], marker="o", lw=2.2, label=m, color=c)
        if m in ("AR25", "ICON_RUC_06Z", "WRF_15KM_00Z"):
            ax2.fill_between(grp.index, grp["p25"], grp["p75"], color=c, alpha=0.10)
    ax2.axhline(0, color="black", lw=1.2, ls="--")
    ax2.set_title("Curva Diurna del Gap (Mediana + bande IQR per i principali) per Ora Solare (Etc/GMT-1)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Ora Solare Italiana (Etc/GMT-1)")
    ax2.set_ylabel("Modello − Reale (kn)")
    ax2.set_xticks(range(7, 20))
    ax2.legend(ncol=3, loc="upper left", fontsize=9)
    ax2.set_ylim(-6, 6)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_rolling_gap_mj2026.png"), dpi=150)
    plt.close()

    # --- FIG 2: Daily ΔPeak distribution, Timing vs Aligned Error, and Residual Correlation Matrix ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [1.1, 1.0, 1.25]})

    # Panel A: Boxplot ΔPeak
    ax = axes[0]
    bp_data = [full_daily[f"dpeak_{m}"].dropna().values for m in ALL_MODELS]
    bp = ax.boxplot(bp_data, tick_labels=ALL_MODELS, vert=False, patch_artist=True, showfliers=True,
                    flierprops=dict(marker="o", markersize=3, alpha=0.45))
    for patch, m in zip(bp["boxes"], ALL_MODELS):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.65)
    ax.axvline(0, color="black", lw=1.2, ls="--")
    ax.axvline(3.5, color="red", lw=0.9, ls=":", alpha=0.7)
    ax.axvline(-3.5, color="blue", lw=0.9, ls=":", alpha=0.7)
    ax.set_title("Distribuzione ΔPicco Giornaliero (kn)\n(linee ±3.5 kn = bidoni / vento perso)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("max(Modello) − max(Reale roll1h) [kn]")

    # Panel B: Raw MAE vs Time-Aligned MAE (median across 61 days)
    ax = axes[1]
    y_pos = np.arange(len(ALL_MODELS))
    raw_m = [full_daily[f"raw_mae_{m}"].median() for m in ALL_MODELS]
    al_m  = [full_daily[f"aligned_mae_{m}"].median() for m in ALL_MODELS]
    ax.barh(y_pos - 0.18, raw_m, height=0.35, label="Errore diurno grezzo (P50)", color="#aaaaaa")
    ax.barh(y_pos + 0.18, al_m,  height=0.35, label="Errore riallineato a τ* (P50)", color="#2ca02c", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ALL_MODELS)
    ax.set_xlabel("Errore forma giornaliera (kn)")
    ax.set_title("Quanto errore è solo Sfasamento Orario?\n(Grezzo vs Riallineato al miglior lag τ*)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5)

    # Panel C: Spearman correlation matrix of daily ΔPeak residuals
    ax = axes[2]
    res_mat = pd.DataFrame({m: full_daily[f"dpeak_{m}"] for m in ALL_MODELS})
    corr_m = res_mat.corr(method="spearman")
    im = ax.imshow(corr_m.values, cmap="RdYlBu_r", vmin=-0.2, vmax=1.0)
    ax.set_xticks(range(len(ALL_MODELS)))
    ax.set_yticks(range(len(ALL_MODELS)))
    ax.set_xticklabels(ALL_MODELS, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(ALL_MODELS, fontsize=8.5)
    for i in range(len(ALL_MODELS)):
        for j in range(len(ALL_MODELS)):
            val = corr_m.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if val > 0.72 else "black", fontweight="bold" if i != j and val < 0.45 else "normal")
    ax.set_title("Correlazione Residui ΔPicco (Spearman)\n(bassa = modelli realmente indipendenti)", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_daily_decomp_and_corr_mj2026.png"), dpi=150)
    plt.close()

    # --- FIG 3: Pure t0 error profile + Land-Sea spatial transect ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    # Left: ICON_RUC_T0 by hour of day (04,07,10,13,16,19) + other models at their t0
    ax = axes[0]
    ruc_t0 = t0_df[t0_df["model"] == "ICON_RUC_T0"]
    if not ruc_t0.empty:
        ax.plot(ruc_t0["hour_sol"], ruc_t0["gap_p50"], "o-", color="#2ca02c", lw=2.5, label="ICON-2I-RUC t0 (step=0)")
        ax.fill_between(ruc_t0["hour_sol"], ruc_t0["gap_p25"], ruc_t0["gap_p75"], color="#2ca02c", alpha=0.18, label="RUC t0 IQR (P25–P75)")
    other_markers = [
        ("ICON_ASSIM_SURF", "s", "#ff7f0e"),
        ("ICON_2I_00Z", "^", "#d62728"),
        ("WRF_15KM_00Z", "D", "#9467bd"),
        ("WRF_DA_ITA_00Z", "v", "#8c564b"),
        ("MOLOCH_12KM_03Z", "P", "#e377c2"),
    ]
    for mname, mk, col in other_markers:
        sub = t0_df[t0_df["model"] == mname]
        if not sub.empty:
            ax.errorbar(sub["hour_sol"], sub["gap_p50"],
                        yerr=[sub["gap_p50"] - sub["gap_p25"], sub["gap_p75"] - sub["gap_p50"]],
                        fmt=mk, color=col, markersize=8, capsize=4, lw=1.6, label=f"{mname} t0 (P50±IQR)")
    ax.axhline(0, color="black", lw=1.2, ls="--")
    ax.set_title("Errore Puro a t0 (step=0 / Analisi) vs Vada Reale\nper Ora Solare (Etc/GMT-1)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Ora Solare (Etc/GMT-1)")
    ax.set_ylabel("Gap a t0: Modello(t0) − Reale(t0) [kn]")
    ax.set_xticks([1, 4, 7, 10, 13, 16, 19])
    ax.legend(fontsize=8.2, loc="best")

    # Right: Spatial transect Gorgona -> off_25nw -> off_10w -> Vada -> inland_12e
    ax = axes[1]
    x_pts = np.arange(len(spatial_pts))
    x_lbl = ["Gorgona\n(-45 km)", "Offshore\n-25 km NW", "Offshore\n-10 km W", "VADA\n(0 km)", "Entroterra\n+12 km E"]
    obs_af_med = master[(master["hour"] >= 12) & (master["hour"] <= 16)]["ws_roll1h"].median()
    for _, r in spatial_df.iterrows():
        mname = r["model"]
        ys = [r.get(f"{pt}_p50", np.nan) for pt in spatial_pts]
        ax.plot(x_pts, ys, "o-", lw=2.2, label=mname, color=COLORS.get(mname, "#333333"))
    ax.scatter([3], [obs_af_med], s=140, color="black", marker="*", zorder=10, label=f"VADA REALE (12–16h P50 = {obs_af_med:.1f} kn)")
    ax.set_xticks(x_pts)
    ax.set_xticklabels(x_lbl)
    ax.set_ylabel("Vento 10m pomeridiano 12–16h (Mediana, kn)")
    ax.set_title("Profilo Spaziale Mare → Costa → Entroterra\n(come ogni modello 'vede' l'attrito costiero di Vada)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.2, loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_t0_profiles_and_landsea_mj2026.png"), dpi=150)
    plt.close()

    # --- FIG 4: Vertical Morning t0 Profile (07:00 solar) by Gap Cluster + t0-Driver Heatmap ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [0.9, 0.9, 1.45]})

    # Define consensus model peak gap across AR25 + ICON_2I_00Z + WRF_15KM + MOLOCH
    core_m = [m for m in ["AR25", "ICON_2I_00Z", "WRF_15KM_00Z", "MOLOCH_12KM_03Z"] if m in ALL_MODELS]
    full_daily["consensus_dpeak"] = full_daily[[f"dpeak_{m}" for m in core_m]].median(axis=1)
    # Cluster days by ICON_2I_00Z or AR25 gap (let's use consensus_dpeak with +-2.5 kn thresholds so all 3 clusters are well populated)
    def cluster_lbl(x):
        if pd.isna(x): return "NA"
        if x > -1.0:  return "Centrate / Sovrastima (>-1 kn)"
        if x <= -3.5: return "Sottostima Forte (≤-3.5 kn)"
        return "Sottostima Moderata (-3.5..-1)"
    full_daily["gap_cluster"] = full_daily["consensus_dpeak"].apply(cluster_lbl)

    lvls_plot = [65, 62, 59, 55]
    approx_z  = [10, 110, 300, 700]
    cl_styles = [
        ("Centrate / Sovrastima (>-1 kn)", "#2ca02c", "o-"),
        ("Sottostima Moderata (-3.5..-1)", "#ff7f0e", "s--"),
        ("Sottostima Forte (≤-3.5 kn)", "#1f77b4", "^-"),
    ]

    # Left: Vertical Temperature anomaly relative to level 65 (shows inversion!) at 07:00 solar (offshore 25km NW)
    ax = axes[0]
    for cl_name, col, sty in cl_styles:
        sub = full_daily[full_daily["gap_cluster"] == cl_name]
        if len(sub) < 3: continue
        t_diffs = [float((sub[f"T_ml{lv}_vada"] - sub["T_ml65_vada"]).median()) for lv in lvls_plot if f"T_ml{lv}_vada" in sub]
        if len(t_diffs) == len(approx_z):
            ax.plot(t_diffs, approx_z, sty, color=col, lw=2.3, label=f"{cl_name} (n={len(sub)})")
    ax.axvline(0, color="gray", lw=1, ls=":")
    ax.set_title("Profilo Termico t0 (07:00 sol, Vada)\nT(z) − T(10m): >0 = Inversione", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("ΔT rispetto al suolo (°C)")
    ax.set_ylabel("Quota approssimativa (m, model levels)")
    ax.legend(fontsize=8)

    # Middle: Vertical Wind Speed at 07:00 solar (offshore 25km NW)
    ax = axes[1]
    for cl_name, col, sty in cl_styles:
        sub = full_daily[full_daily["gap_cluster"] == cl_name]
        if len(sub) < 3: continue
        ws_z = [float(sub[f"ws_ml{lv}_off"].median()) for lv in lvls_plot if f"ws_ml{lv}_off" in sub]
        if len(ws_z) == len(approx_z):
            ax.plot(ws_z, approx_z, sty, color=col, lw=2.3, label=f"{cl_name} (n={len(sub)})")
    ax.set_title("Profilo Vento t0 (07:00 sol, Offshore 25km)\nGetto in quota vs Suolo", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Velocità Vento (kn)")
    ax.set_ylabel("Quota approssimativa (m)")
    ax.legend(fontsize=8)

    # Right: Spearman Correlation Heatmap (t0 physical drivers x model ΔPeak gap)
    ax = axes[2]
    t0_drivers = [
        ("dT_inv300_vada", "Inversione 0-300m Vada (07h)"),
        ("dT_inv700_off",  "Inversione 0-700m Off (07h)"),
        ("shear300_off",   "Shear vento 0-300m Off (07h)"),
        ("ws925_assim_07h","Vento 925 hPa (07h)"),
        ("ws925_assim_13h","Vento 925 hPa (13h)"),
        ("dT_land_sea_07h","ΔT Terra-Mare (07h)"),
        ("dT_land_sea_13h","ΔT Terra-Mare (13h)"),
        ("dws_gorg_vada_07h","Δws Gorgona-Vada (07h)"),
        ("ruc06_t0_gap",   "Gap RUC a t0 (07h)"),
        ("obs_dP_04_09",   "ΔPressione 04→09h"),
        ("nwp_peak_spread_iqr", "Disaccordo NWP (IQR)"),
    ]
    t0_drivers = [(k, lbl) for k, lbl in t0_drivers if k in full_daily.columns and full_daily[k].notna().sum() >= 25]
    hm = np.zeros((len(t0_drivers), len(ALL_MODELS)))
    for i, (dk, _) in enumerate(t0_drivers):
        for j, m in enumerate(ALL_MODELS):
            v = full_daily[[dk, f"dpeak_{m}"]].dropna()
            hm[i, j] = stats.spearmanr(v[dk], v[f"dpeak_{m}"]).statistic if len(v) >= 15 else np.nan
    im = ax.imshow(hm, cmap="coolwarm", vmin=-0.65, vmax=0.65, aspect="auto")
    ax.set_yticks(range(len(t0_drivers)))
    ax.set_yticklabels([lbl for _, lbl in t0_drivers], fontsize=8.5)
    ax.set_xticks(range(len(ALL_MODELS)))
    ax.set_xticklabels(ALL_MODELS, rotation=38, ha="right", fontsize=8.5)
    for i in range(len(t0_drivers)):
        for j in range(len(ALL_MODELS)):
            val = hm[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.8,
                        fontweight="bold" if abs(val) >= 0.30 else "normal",
                        color="white" if abs(val) >= 0.45 else "black")
    ax.set_title("Correlazione (Spearman) Firme t0 × ΔPicco Modelli\n(+ rosso: spinge sovrastima | − blu: spinge sottostima)", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_vertical_t0_drivers_mj2026.png"), dpi=150)
    plt.close()

    # -----------------------------------------------------------------------
    # 5. WRITE DETAILED MARKDOWN REPORT
    # -----------------------------------------------------------------------
    print("[5/5] Writing comprehensive Markdown report...", flush=True)
    L = []
    L.append("# Analisi Esplorativa Gap Multi-Modello & Profili `t0` — Vada (Maggio–Giugno 2026)")
    L.append("")
    L.append("- **Periodo:** 1 Maggio – 30 Giugno 2026 (**61 giorni**, 100% coperti da Vada LaMMA 15 min, Ora Solare `Etc/GMT-1`).")
    L.append("- **Segnale reale di riferimento:** Media mobile centrata 60 min (`±30 min`) sul vento 15 min di Vada (rimuove il rumore turbolento senza appiattire le rampe), affiancata dal picco 15 min.")
    L.append(f"- **Modelli confrontati ({len(ALL_MODELS)}):** " + ", ".join(f"`{m}`" for m in ALL_MODELS) + " + analisi KENDA 2.2 km (`ICON_ASSIM_SURF` e `ICON_ASSIM_ML`).")
    L.append("")

    # Table 1: Non-flattened daily decomposition
    L.append("## 1. Scomposizione Giorno per Giorno (09:00–19:00 Solare — Percentili, NON Medie)")
    L.append("")
    L.append("| Modello | ΔPicco P10 | ΔPicco P25 | **ΔPicco P50** | ΔPicco P75 | ΔPicco P90 | Bidoni (≥+3.5kn) | Vento Perso (≤-3.5kn) | Lag τ* P50 (IQR) | Forma Grezza P50 | **Forma Riallineata P50** | ΔOre≥12kn P50 | |ΔDir| P50 (≥8kn) |")
    L.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in ALL_MODELS:
        dp = full_daily[f"dpeak_{m}"].dropna()
        tau = full_daily[f"tau_{m}"].dropna()
        rm = full_daily[f"raw_mae_{m}"].dropna()
        am = full_daily[f"aligned_mae_{m}"].dropna()
        dh12 = full_daily[f"dh12_{m}"].dropna()
        dd = full_daily[f"abs_ddir_med_{m}"].dropna()
        p10, p25, p50, p75, p90 = np.percentile(dp, [10, 25, 50, 75, 90])
        bid = 100.0 * (dp >= 3.5).mean()
        vpe = 100.0 * (dp <= -3.5).mean()
        t_iqr = np.percentile(tau, 75) - np.percentile(tau, 25)
        L.append(
            f"| **{m}** | {p10:+.1f} | {p25:+.1f} | **{p50:+.1f}** | {p75:+.1f} | {p90:+.1f} | {bid:.0f}% | {vpe:.0f}% | "
            f"{np.median(tau):+.1f}h ({t_iqr:.1f}h) | {np.median(rm):.2f} kn | **{np.median(am):.2f} kn** | {np.median(dh12):+.1f}h | {np.median(dd):.0f}° |"
        )
    L.append("")

    # Table 2: May vs June & Regime breakdown
    L.append("## 2. Evoluzione Maggio vs Giugno & Scomposizione per Regime di Vento (`ΔPicco P50 [P25..P75]`)")
    L.append("")
    L.append("| Sottoinsieme (giorni) | " + " | ".join(ALL_MODELS) + " |")
    L.append("| :--- | " + " | ".join([":---:"] * len(ALL_MODELS)) + " |")
    slices = [
        ("Maggio 2026", full_daily["month"] == 5),
        ("Giugno 2026 (1–16, pre-upgrade ICON)", (full_daily["month"] == 6) & (full_daily["date"] < "2026-06-17")),
        ("Giugno 2026 (17–30, post-upgrade ICON)", (full_daily["month"] == 6) & (full_daily["date"] >= "2026-06-17")),
        ("NW (Maestrale)", full_daily["regime"] == "NW (Maestrale)"),
        ("W (Ponente/Brezza)", full_daily["regime"] == "W (Ponente/Brezza)"),
        ("S/SW (Ostro-Libeccio)", full_daily["regime"] == "S/SW (Ostro-Libeccio)"),
        ("NE/E/SE (Terra)", full_daily["regime"] == "NE/E/SE (Terra)"),
    ]
    for sl_name, mask in slices:
        sub = full_daily[mask]
        if len(sub) < 3:
            continue
        cells = []
        for m in ALL_MODELS:
            s = sub[f"dpeak_{m}"].dropna()
            if len(s) >= 3:
                q25, q50, q75 = np.percentile(s, [25, 50, 75])
                cells.append(f"**{q50:+.1f}** [{q25:+.1f}..{q75:+.1f}]")
            else:
                cells.append("—")
        L.append(f"| {sl_name} (n={len(sub)}) | " + " | ".join(cells) + " |")
    L.append("")

    # Table 3: Correlation Matrix + Conditional rescue analysis
    L.append("## 3. Indipendenza tra Modelli: Correlazione dei Residui `ΔPicco` (Spearman)")
    L.append("")
    L.append("| Modello | " + " | ".join(ALL_MODELS) + " |")
    L.append("| :--- | " + " | ".join([":---:"] * len(ALL_MODELS)) + " |")
    for m1 in ALL_MODELS:
        vals = [f"**{corr_m.loc[m1, m2]:.2f}**" if (m1 != m2 and corr_m.loc[m1, m2] < 0.45) else f"{corr_m.loc[m1, m2]:.2f}" for m2 in ALL_MODELS]
        L.append(f"| **{m1}** | " + " | ".join(vals) + " |")
    L.append("")

    # Conditional rescue: when AR25 or ICON_2I_00Z misses badly
    L.append("### Analisi condizionata: quando `AR25` o `ICON_2I_00Z` sbagliano di ≥ 3 kn, chi salva la giornata?")
    L.append("")
    for ref_m, cond_lbl, mask in [
        ("AR25", "AR25 sovrastima (ΔPicco ≥ +3 kn)", full_daily["dpeak_AR25"] >= 3.0),
        ("AR25", "AR25 sottostima (ΔPicco ≤ -3 kn)", full_daily["dpeak_AR25"] <= -3.0),
        ("ICON_2I_00Z", "ICON_2I_00Z sovrastima (ΔPicco ≥ +3 kn)", full_daily["dpeak_ICON_2I_00Z"] >= 3.0),
        ("ICON_2I_00Z", "ICON_2I_00Z sottostima (ΔPicco ≤ -3 kn)", full_daily["dpeak_ICON_2I_00Z"] <= -3.0),
    ]:
        sub = full_daily[mask]
        if len(sub) < 3:
            continue
        parts = [f"{m}: `{sub[f'dpeak_{m}'].median():+.1f}` kn" for m in ALL_MODELS]
        L.append(f"- **{cond_lbl} (n={len(sub)} gg):** " + " | ".join(parts))
    L.append("")

    # Table 4: Pure t0 error & Spatial Land-Sea profile
    L.append("## 4. Caratterizzazione dei Profili `t0` (Errore di Inizializzazione & Salto Mare-Costa)")
    L.append("")
    L.append("### 4a. Errore puro allo step `t0` (0h) / Analisi KENDA vs Vada Reale")
    L.append("")
    L.append("| Modello | Ora Solare `t0` | n | Reale P50 | Modello P50 | **Gap t0 P50** | IQR [P25..P75] | Code [P10..P90] | |ΔDir| P50 |")
    L.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in t0_df.iterrows():
        L.append(
            f"| **{r['model']}** | {int(r['hour_sol']):02d}:00 | {int(r['n'])} | {r['obs_p50']:.1f} kn | {r['mod_p50']:.1f} kn | "
            f"**{r['gap_p50']:+.1f} kn** | [{r['gap_p25']:+.1f}..{r['gap_p75']:+.1f}] | [{r['gap_p10']:+.1f}..{r['gap_p90']:+.1f}] | {r['ddir_abs_p50']:.0f}° |"
        )
    L.append("")

    L.append("### 4b. Profilo Spaziale Mare → Costa → Entroterra (12:00–16:00 Solare, Mediana kn)")
    L.append(f"- **Vada Reale misurata (12–16h P50):** `{obs_af_med:.1f} kn`")
    L.append("")
    L.append("| Modello | Gorgona (-45km) | Off -25km NW | Off -10km W | **Vada (0km)** | Entroterra (+12km E) | Rapporto Off25/Vada | Rapporto Entrot/Vada |")
    L.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in spatial_df.iterrows():
        L.append(
            f"| **{r['model']}** | {r['gorgona_p50']:.1f} | {r['off_25nw_p50']:.1f} | {r['off_10w_p50']:.1f} | "
            f"**{r['vada_p50']:.1f}** | {r['inland_12e_p50']:.1f} | {r['ratio_off25_vada']:.2f}× | {r['ratio_inland_vada']:.2f}× |"
        )
    L.append("")

    # Table 5: Vertical & Physical t0 Drivers
    L.append("## 5. Firme Fisiche del Profilo `t0` Mattutino (`07:00` Solare) che Spiegano i Gap")
    L.append("")
    L.append("| Driver fisico a `t0` | " + " | ".join(ALL_MODELS) + " | Centrate (>-1kn) | Moderata (-3.5..-1) | Forte (≤-3.5kn) |")
    L.append("| :--- | " + " | ".join([":---:"] * (len(ALL_MODELS) + 3)) + " |")
    for i, (dk, lbl) in enumerate(t0_drivers):
        corrs = [f"**{hm[i,j]:+.2f}**" if abs(hm[i,j]) >= 0.30 else f"{hm[i,j]:+.2f}" for j in range(len(ALL_MODELS))]
        s_ov = full_daily[full_daily["gap_cluster"] == "Centrate / Sovrastima (>-1 kn)"][dk].median()
        s_ok = full_daily[full_daily["gap_cluster"] == "Sottostima Moderata (-3.5..-1)"][dk].median()
        s_un = full_daily[full_daily["gap_cluster"] == "Sottostima Forte (≤-3.5 kn)"][dk].median()
        L.append(f"| {lbl} | " + " | ".join(corrs) + f" | {s_ov:+.2f} | {s_ok:+.2f} | {s_un:+.2f} |")
    L.append("")

    # Top extreme days table
    L.append("## 6. Giornate più Estreme di Maggio–Giugno 2026 (Dove il Gap Multi-Modello Esplode)")
    L.append("")
    L.append("| Data | Regime | Reale Picco (roll1h / 15m) | " + " | ".join(ALL_MODELS) + " | Inv 0-300m (07h) | ΔT Terra-Mare (13h) |")
    L.append("| :--- | :--- | :---: | " + " | ".join([":---:"] * len(ALL_MODELS)) + " | :---: | :---: |")
    full_daily["abs_cons"] = full_daily["consensus_dpeak"].abs()
    top_ext = full_daily.sort_values("abs_cons", ascending=False).head(12)
    for _, r in top_ext.iterrows():
        mvals = [f"{r[f'dpeak_{m}']:+.1f}" if pd.notna(r[f'dpeak_{m}']) else "—" for m in ALL_MODELS]
        inv_v = f"{r.get('dT_inv300_vada', np.nan):+.1f}°C" if pd.notna(r.get("dT_inv300_vada", np.nan)) else "—"
        dtls  = f"{r.get('dT_land_sea_13h', np.nan):+.1f}°C" if pd.notna(r.get("dT_land_sea_13h", np.nan)) else "—"
        L.append(f"| `{r['date']}` | {r['regime']} | {r['obs_peak_roll1h']:.1f} / {r['obs_peak_15m']:.1f} kn | " + " | ".join(mvals) + f" | {inv_v} | {dtls} |")
    L.append("")

    rep_path = os.path.join(OUT_DIR, "report_gap_t0_mj2026.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"DONE! Report saved to {rep_path}", flush=True)


if __name__ == "__main__":
    main()

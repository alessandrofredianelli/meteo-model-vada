import os
import glob
import json
import math
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
NWP_DIR  = os.path.join(DATA_DIR, "meteohub_nwp_full")
OBS_DIR  = os.path.join(DATA_DIR, "meteohub_obs")
OUT_DIR  = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import profiler_v2_2025_2026 as p2

MS_TO_KN = p2.MS_TO_KN
CLASSES  = p2.CLASSES
CLS_IDX  = p2.CLS_IDX
HOURS_CURVE = p2.HOURS_CURVE  # 8..20 (13 hourly nodes, Etc/GMT-1)

# 15-minute observation grid: 06:00 -> 20:00 (57 quarter-hour steps)
Q_MINS = list(range(6 * 60, 20 * 60 + 1, 15))
Q_HRS  = [m / 60.0 for m in Q_MINS]

# Real operational checkpoints (Italian solar time Etc/GMT-1)
# Matches true model release & 15-min station cadence!
CHECKPOINTS = [
    {"id": "T_2200", "t": -2.0,  "label": "Sera prima 22:00", "short": "22:00 Sera", "has_eps": False, "has_00z": False, "has_mol": False, "has_as07": False, "has_as10": False, "obs_h": None},
    {"id": "T_0700", "t":  7.0,  "label": "Risveglio 07:00",  "short": "07:00",      "has_eps": True,  "has_00z": True,  "has_mol": False, "has_as07": False, "has_as10": False, "obs_h": 7.0},
    {"id": "T_0830", "t":  8.5,  "label": "Mattina 08:30",    "short": "08:30",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": False, "obs_h": 8.5},
    {"id": "T_0900", "t":  9.0,  "label": "09:00",            "short": "09:00",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": False, "obs_h": 9.0},
    {"id": "T_0930", "t":  9.5,  "label": "09:30",            "short": "09:30",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": False, "obs_h": 9.5},
    {"id": "T_1000", "t": 10.0,  "label": "10:00",            "short": "10:00",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": False, "obs_h": 10.0},
    {"id": "T_1030", "t": 10.5,  "label": "10:30",            "short": "10:30",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": False, "obs_h": 10.5},
    {"id": "T_1115", "t": 11.25, "label": "11:15 (+3D 10h)",  "short": "11:15",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": True,  "obs_h": 11.25},
    {"id": "T_1200", "t": 12.0,  "label": "12:00",            "short": "12:00",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": True,  "obs_h": 12.0},
    {"id": "T_1230", "t": 12.5,  "label": "12:30",            "short": "12:30",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": True,  "obs_h": 12.5},
    {"id": "T_1300", "t": 13.0,  "label": "13:00",            "short": "13:00",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": True,  "obs_h": 13.0},
    {"id": "T_1400", "t": 14.0,  "label": "14:00",            "short": "14:00",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": True,  "obs_h": 14.0},
    {"id": "T_1500", "t": 15.0,  "label": "15:00",            "short": "15:00",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": True,  "obs_h": 15.0},
    {"id": "T_1600", "t": 16.0,  "label": "16:00",            "short": "16:00",      "has_eps": True,  "has_00z": True,  "has_mol": True,  "has_as07": True,  "has_as10": True,  "obs_h": 16.0},
]

SIR_KEYS = [
    ("gorg", "Gorgona"),
    ("volt", "Volterra"),
    ("mont", "Montecatini Val di Cecina"),
    ("cec",  "Cecina"),
]


def load_12z_evening_runs():
    """Load true D-1 12Z runs (available evening before!) for ICON-2I and WRF 1.5 km in 2026."""
    # ICON-2I 12Z (D-1)
    ic_files = sorted(glob.glob(os.path.join(NWP_DIR, "l4_icon2i_12z_*.parquet")))
    ic_df = pd.concat([pd.read_parquet(f) for f in ic_files], ignore_index=True)
    ic_df["dt"] = pd.to_datetime(ic_df["dt_solare"])
    ic_df["date"] = ic_df["dt"].dt.strftime("%Y-%m-%d")
    ic_df["hour"] = ic_df["dt"].dt.hour
    ic_uv = ic_df[(ic_df["point"] == "vada") & (ic_df["level_val"] == 10) & (ic_df["param"].isin(["u", "v"]))].pivot_table(
        index=["date", "hour"], columns="param", values="value", aggfunc="mean"
    ).reset_index()
    ic_uv["ws"], ic_uv["wd"] = p2.uv_to_ws_wd(ic_uv["u"].values, ic_uv["v"].values)
    ic_uv["nw"] = ic_uv["ws"] * np.cos(np.deg2rad(ic_uv["wd"] - 300.0))
    ic_uv["ene"] = ic_uv["ws"] * np.cos(np.deg2rad(ic_uv["wd"] - 60.0))

    ic_mslp = ic_df[ic_df["param"] == "mslp"].pivot_table(index=["date", "hour"], columns="point", values="value", aggfunc="mean") / 100.0
    ic_dp13 = (ic_mslp["gorgona"] - ic_mslp["vada"]).xs(13, level="hour") if ("gorgona" in ic_mslp.columns and "vada" in ic_mslp.columns and 13 in ic_mslp.index.get_level_values("hour")) else pd.Series(dtype=float)

    # WRF 1.5km 12Z (D-1)
    wrf_files = sorted(glob.glob(os.path.join(NWP_DIR, "l3_wrf15_12z_*.parquet")))
    wrf_df = pd.concat([pd.read_parquet(f) for f in wrf_files], ignore_index=True)
    wrf_df["dt"] = pd.to_datetime(wrf_df["dt_solare"])
    wrf_df["date"] = wrf_df["dt"].dt.strftime("%Y-%m-%d")
    wrf_df["hour"] = wrf_df["dt"].dt.hour
    wrf_uv = wrf_df[(wrf_df["point"] == "vada") & (wrf_df["level_val"] == 10) & (wrf_df["param"].isin(["u", "v"]))].pivot_table(
        index=["date", "hour"], columns="param", values="value", aggfunc="mean"
    ).reset_index()
    wrf_uv["ws"], wrf_uv["wd"] = p2.uv_to_ws_wd(wrf_uv["u"].values, wrf_uv["v"].values)
    wrf_uv["nw"] = wrf_uv["ws"] * np.cos(np.deg2rad(wrf_uv["wd"] - 300.0))

    ic12_curves, wrf12_curves = {}, {}
    eve_rows = []
    all_dates = sorted(set(ic_uv["date"]).union(set(wrf_uv["date"])))
    ic_grp = {d: g for d, g in ic_uv.groupby("date")}
    wrf_grp = {d: g for d, g in wrf_uv.groupby("date")}
    for d in all_dates:
        row = {"date": d}
        if d in ic_grp:
            g = ic_grp[d]
            s_ws = g.set_index("hour")["ws"]
            ic12_curves[d] = np.array([float(s_ws.get(h, np.nan)) for h in HOURS_CURVE])
            pm = g[g["hour"].between(11, 18)]
            am = g[g["hour"].between(7, 10)]
            row["ic12z_ws_pk"] = float(pm["ws"].max()) if len(pm) else np.nan
            row["ic12z_nw_pm"] = float(pm["nw"].mean()) if len(pm) else np.nan
            row["ic12z_ene_am"] = float(am["ene"].mean()) if len(am) else np.nan
            row["ic12z_dp_13h"] = float(ic_dp13.get(d, np.nan))
        if d in wrf_grp:
            g = wrf_grp[d]
            s_ws = g.set_index("hour")["ws"]
            wrf12_curves[d] = np.array([float(s_ws.get(h, np.nan)) for h in HOURS_CURVE])
        eve_rows.append(row)
    return pd.DataFrame(eve_rows), ic12_curves, wrf12_curves


def load_vada_15m_series(dates_set):
    """Load exact 15-min Vada LaMMA series (06:00 -> 20:00 solar) + clear-sky normalization."""
    obs = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
    obs["dt"] = pd.to_datetime(obs["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    c_ws = next(c for c in obs.columns if "Vento_Media" in c)
    c_wg = next(c for c in obs.columns if "Vento_Massima" in c)
    c_wd = next(c for c in obs.columns if "Direzione" in c)
    c_p  = next(c for c in obs.columns if "Pressione" in c)
    c_rh = next(c for c in obs.columns if "Umidit" in c)
    c_r  = next(c for c in obs.columns if "Radiazione" in c)

    v = pd.DataFrame({
        "dt": obs["dt"],
        "ws": pd.to_numeric(obs[c_ws], errors="coerce") * MS_TO_KN,
        "wg": pd.to_numeric(obs[c_wg], errors="coerce") * MS_TO_KN,
        "wd": pd.to_numeric(obs[c_wd], errors="coerce"),
        "p":  pd.to_numeric(obs[c_p], errors="coerce"),
        "rh": pd.to_numeric(obs[c_rh], errors="coerce"),
        "rad": pd.to_numeric(obs[c_r], errors="coerce"),
    }).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    v["date"] = v["dt"].dt.strftime("%Y-%m-%d")
    v["doy"] = v["dt"].dt.dayofyear
    v["mins"] = v["dt"].dt.hour * 60 + v["dt"].dt.minute
    v["h"] = v["mins"] / 60.0
    v["gsp"] = v["wg"] - v["ws"]
    v["ene"] = v["ws"] * np.cos(np.deg2rad(v["wd"] - 60.0))
    v["nw"]  = v["ws"] * np.cos(np.deg2rad(v["wd"] - 300.0))
    v["sw"]  = np.where(v["wd"].between(135, 260), v["ws"], 0.0)

    # Clear-sky 95th percentile cumulative radiation from 07:00 up to each checkpoint hour
    cs_by_hr = {}
    for chk_h in [8.5, 9.0, 9.5, 10.0, 10.5, 11.25, 12.0]:
        agg = v[v["h"].between(7.0, chk_h)].groupby(["date", "doy"])["rad"].sum().reset_index(name="r")
        dmap = {}
        for doy in range(1, 367):
            s = agg[agg["doy"].between(doy - 10, doy + 10)]["r"]
            dmap[doy] = float(s.quantile(0.95)) if len(s) >= 5 else np.nan
        cs_by_hr[chk_h] = dmap

    vsub = v[v["date"].isin(dates_set) & v["mins"].between(360, 1200)].copy()
    v_grp = {d: g for d, g in vsub.groupby("date")}

    # Extract compact 57-slot 15-min arrays for 2026 display & causal checkpoint features for ALL 2025+2026
    series_15m = {}
    for d, g in v_grp.items():
        gi = g.set_index("mins")
        series_15m[d] = {
            "ws": [float(gi.loc[m, "ws"]) if m in gi.index and np.isfinite(gi.loc[m, "ws"]) else np.nan for m in Q_MINS],
            "wg": [float(gi.loc[m, "wg"]) if m in gi.index and np.isfinite(gi.loc[m, "wg"]) else np.nan for m in Q_MINS],
            "wd": [float(gi.loc[m, "wd"]) if m in gi.index and np.isfinite(gi.loc[m, "wd"]) else np.nan for m in Q_MINS],
            "rh": [float(gi.loc[m, "rh"]) if m in gi.index and np.isfinite(gi.loc[m, "rh"]) else np.nan for m in Q_MINS],
            "p":  [float(gi.loc[m, "p"])  if m in gi.index and np.isfinite(gi.loc[m, "p"])  else np.nan for m in Q_MINS],
            "rad": [float(gi.loc[m, "rad"]) if m in gi.index and np.isfinite(gi.loc[m, "rad"]) else np.nan for m in Q_MINS],
            "doy": int(g["doy"].iloc[0]),
        }
    return v_grp, series_15m, cs_by_hr


def load_sir_15m_2026(dates_2026):
    """Load exact 15-min real SIR-Toscana series for 2026 key stations."""
    sir = pd.concat([
        pd.read_parquet(os.path.join(OBS_DIR, "obs_sir_2026_p1.parquet")),
        pd.read_parquet(os.path.join(OBS_DIR, "obs_sir_2026_p2.parquet")),
    ], ignore_index=True)
    names = [nm for _, nm in SIR_KEYS]
    sir = sir[sir["station"].isin(names)].copy()
    sir["dt"] = pd.to_datetime(sir["dt_solare"])
    sir["date"] = sir["dt"].dt.strftime("%Y-%m-%d")
    sir = sir[sir["date"].isin(dates_2026)].copy()
    sir["mins"] = sir["dt"].dt.hour * 60 + sir["dt"].dt.minute
    sir = sir[sir["mins"].between(360, 1200)].copy()
    sir["ene"] = sir["ws_kn"] * np.cos(np.deg2rad(sir["wd_deg"] - 60.0))
    sir["nw"]  = sir["ws_kn"] * np.cos(np.deg2rad(sir["wd_deg"] - 300.0))

    sir_15m = {d: {} for d in dates_2026}
    sir_grp = {}
    for key, nm in SIR_KEYS:
        sub = sir[sir["station"] == nm]
        for d, g in sub.groupby("date"):
            g = g.drop_duplicates("mins").set_index("mins")
            sir_grp[(d, key)] = g
            sir_15m[d][key] = {
                "ws": [float(g.loc[m, "ws_kn"]) if m in g.index and np.isfinite(g.loc[m, "ws_kn"]) else np.nan for m in Q_MINS],
                "wd": [float(g.loc[m, "wd_deg"]) if m in g.index and np.isfinite(g.loc[m, "wd_deg"]) else np.nan for m in Q_MINS],
                "p":  [float(g.loc[m, "press_hpa"]) if m in g.index and np.isfinite(g.loc[m, "press_hpa"]) else np.nan for m in Q_MINS] if key in ("gorg", "cec") else None,
            }
    return sir_grp, sir_15m


def extract_causal_obs_features(df, v_grp, cs_by_hr, sir_grp):
    """Build strictly causal observation features at EVERY checkpoint hour T (zero data after T!)."""
    extra_cols = {}
    for cp in CHECKPOINTS:
        obs_h = cp["obs_h"]
        if obs_h is None:
            continue
        cid = cp["id"]
        rows = []
        for _, r in df.iterrows():
            d = r["date"]
            g = v_grp.get(d)
            feat = {}
            if g is not None and len(g):
                sub_all = g[g["h"] <= obs_h + 1e-6]
                sub_1h  = g[(g["h"] > obs_h - 1.0 - 1e-6) & (g["h"] <= obs_h + 1e-6)]
                sub_2h  = g[(g["h"] > obs_h - 2.0 - 1e-6) & (g["h"] <= obs_h + 1e-6)]
                feat[f"{cid}_v_ws_1h"]   = float(sub_1h["ws"].mean()) if len(sub_1h) else np.nan
                feat[f"{cid}_v_ene_1h"]  = float(sub_1h["ene"].mean()) if len(sub_1h) else np.nan
                feat[f"{cid}_v_nw_1h"]   = float(sub_1h["nw"].mean()) if len(sub_1h) else np.nan
                feat[f"{cid}_v_sw_am"]   = float(sub_all["sw"].mean()) if len(sub_all) else np.nan
                feat[f"{cid}_v_ene_am"]  = float(sub_all[sub_all["h"] <= min(obs_h, 10.0)]["ene"].mean()) if len(sub_all) else np.nan
                feat[f"{cid}_v_ene_max"] = float(sub_all["ene"].max()) if len(sub_all) else np.nan
                feat[f"{cid}_v_gsp_2h"]  = float(sub_2h["gsp"].mean()) if len(sub_2h) else np.nan
                feat[f"{cid}_v_rh_now"]  = float(sub_1h["rh"].iloc[-1]) if len(sub_1h) and sub_1h["rh"].notna().any() else np.nan
                feat[f"{cid}_v_ne_1h"]   = float(sub_1h["wd"].between(20, 110).mean()) if len(sub_1h) else np.nan
                feat[f"{cid}_v_nw_frac"] = float(sub_1h["wd"].between(280, 345).mean()) if len(sub_1h) else np.nan
                feat[f"{cid}_v_ws_max"]  = float(sub_all["ws"].max()) if len(sub_all) else np.nan
                # Pressure drop since 06:00
                p0 = sub_all[sub_all["h"] <= 6.5]["p"].mean()
                pn = sub_1h["p"].mean()
                feat[f"{cid}_v_dp"] = float(pn - p0) if (np.isfinite(p0) and np.isfinite(pn)) else np.nan
                # Clear-sky solar ratio up to min(obs_h, 12.0)
                if obs_h >= 8.5:
                    ch = min(obs_h, 12.0)
                    doy = int(g["doy"].iloc[0])
                    cs_val = cs_by_hr[ch].get(doy, np.nan)
                    rsum = g[g["h"].between(7.0, ch)]["rad"].sum()
                    feat[f"{cid}_v_rad_cs"] = float(rsum / cs_val) if (np.isfinite(cs_val) and cs_val > 100) else np.nan

            # Strictly causal 2026 SIR station features up to obs_h!
            if r["year"] == 2026 and obs_h >= 8.5:
                m_hi = int(round(obs_h * 60))
                m_lo = m_hi - 60
                for skey, _ in SIR_KEYS:
                    sg = sir_grp.get((d, skey))
                    if sg is not None:
                        s_win = sg[(sg.index >= m_lo) & (sg.index <= m_hi)]
                        if len(s_win):
                            feat[f"{cid}_s_{skey}_ws"]  = float(s_win["ws_kn"].mean())
                            feat[f"{cid}_s_{skey}_ene"] = float(s_win["ene"].mean())
                            feat[f"{cid}_s_{skey}_nw"]  = float(s_win["nw"].mean())
                # Gorgona - Cecina live pressure dipole up to obs_h
                sg_g, sg_c = sir_grp.get((d, "gorg")), sir_grp.get((d, "cec"))
                if sg_g is not None and sg_c is not None:
                    pg = sg_g[(sg_g.index >= m_lo) & (sg_g.index <= m_hi)]["press_hpa"].mean()
                    pc = sg_c[(sg_c.index >= m_lo) & (sg_c.index <= m_hi)]["press_hpa"].mean()
                    if np.isfinite(pg) and np.isfinite(pc):
                        feat[f"{cid}_s_dp_gc"] = float(pg - pc)
            rows.append(feat)
        cdf = pd.DataFrame(rows, index=df.index)
        for col in cdf.columns:
            extra_cols[col] = cdf[col]
    return pd.concat([df, pd.DataFrame(extra_cols, index=df.index)], axis=1)


def get_checkpoint_features(cp):
    """Return strictly causal (common_25_26, extra_2026, bifurcation_eps) feature lists for checkpoint `cp`."""
    cid = cp["id"]
    # Evening before (22:00): ONLY D-1 evening runs!
    if cid == "T_2200":
        f_comm = [
            "ar25_ws_pk", "ar25_gust_pk", "ar25_gspread_pk", "ar25_nw_pm", "ar25_ene_am",
            "ar25_ws_am", "ar25_dt_diurn", "ar25_rad_am", "ar25_cld_am", "ar25_dmslp_07_15",
            "icon_ws_pk", "icon_nw_pm", "icon_ws_am", "icon_dt_diurn", "icon_rad_am",
        ]
        f_26 = ["ic12z_ws_pk", "ic12z_nw_pm", "ic12z_ene_am", "ic12z_dp_13h", "wrf12z_ws_pk", "wrf12z_nw_mean"]
        f_bif = ["ar25_ene_am", "ar25_nw_pm", "icon_nw_pm", "ar25_dmslp_07_15"]
        return f_comm, f_26, f_bif

    # 07:00+: overnight 00Z runs + ICON-2I-EPS 21Z + Vada 06-07h
    f_comm = [
        "ar25_ws_pk", "ar25_gust_pk", "ar25_gspread_pk", "ar25_nw_pm", "ar25_ene_am",
        "ar25_ws_am", "ar25_dt_diurn", "ar25_rad_am", "ar25_cld_am", "ar25_dmslp_07_15",
        "icon_ws_pk", "icon_nw_pm", "icon_ws_am", "icon_dt_diurn", "icon_rad_am",
        f"{cid}_v_ws_1h", f"{cid}_v_ene_1h", f"{cid}_v_nw_1h", f"{cid}_v_sw_am",
        f"{cid}_v_ene_am", f"{cid}_v_ene_max", f"{cid}_v_gsp_2h", f"{cid}_v_rh_now",
        f"{cid}_v_ne_1h", f"{cid}_v_nw_frac", f"{cid}_v_dp",
    ]
    f_26 = ["pk_WRF15", "wrf12z_nw_mean", "wrf_hpbl_inl_13h", "wrf_dt_inl_sst_13h", "wrf_dp_gorg_vada_13h", "wrf_swdown_vada_13h"]
    f_bif = ["eps_nw_frac_15h", "eps_ne_frac_15h", "eps_ene_mean_15h", "eps_ws_mean_15h", "eps_spread_15h", "eps_bimodal_15h",
             "ar25_ene_am", "ar25_nw_pm", f"{cid}_v_ene_am", f"{cid}_v_ene_1h"]

    if cp["has_mol"]:
        f_comm += ["mol_ws_pk", "mol_nw_pm"]
    if cp["has_as07"]:
        f_comm += [
            "as07_ws_300m_off", "as07_ene_300m_off", "as07_ws_700m_off", "as07_ene_700m_off",
            "as07_ws_10m_gorg", "as07_inv300_vada", "as07_dp_gorg_vada", "as07_lapse_2m_850", "as07_ene_850",
            f"{cid}_v_rad_cs",
        ]
        f_bif += ["as07_ene_300m_off", "as07_ene_700m_off", "as07_ene_850", "as07_dp_gorg_vada", f"{cid}_v_gsp_2h", f"{cid}_v_rh_now"]
        # Live SIR up to obs_h!
        for skey, _ in SIR_KEYS:
            f_26 += [f"{cid}_s_{skey}_ws", f"{cid}_s_{skey}_ene", f"{cid}_s_{skey}_nw"]
        f_26 += [f"{cid}_s_dp_gc"]
    if cp["has_as10"]:
        f_26 += ["as10_ws_300m_off", "as10_ene_300m_off", "as10_ene_10m_vada", "as10_nw_10m_vada", "as10_dt_land_sea"]
    if cp["obs_h"] is not None and cp["obs_h"] >= 12.0:
        f_comm += [f"{cid}_v_ws_max"]
        f_bif  += [f"{cid}_v_nw_frac", f"{cid}_v_ne_1h"]
    return f_comm, f_26, f_bif


def calibrate_regime_aware_nowcast(df, curves, series_15m, oof_base_by_cp):
    """
    Calibrate strictly causal REGIME-AWARE persistence nowcaster out-of-fold:
      y_live(t) = y_base(t) + alpha_eff(t0, t) * (ws_obs_now(t0) - y_base(t0))
    where:
      alpha_eff(t0, t) = w_same(t0, t) * alpha_same(dt) + (1 - w_same(t0, t)) * alpha_cross(dt)
    - `alpha_same(dt)`: when current observed wind airmass matches predicted future airmass (NW->NW or NE->NE).
    - `alpha_cross(dt)`: when crossing a pre-rotation front (NE/lull now -> NW Maestrale later),
      protecting the afternoon ramp from being falsely dragged down by a deep pre-rotation lull!
    """
    lead_all   = {dt: [] for dt in [1, 2, 3, 4, 5, 6]}
    lead_same  = {dt: [] for dt in [1, 2, 3, 4, 5, 6]}
    lead_cross = {dt: [] for dt in [1, 2, 3, 4, 5, 6]}
    cp_map = {9: "T_0900", 10: "T_1000", 11: "T_1115", 12: "T_1200", 13: "T_1300", 14: "T_1400", 15: "T_1500", 16: "T_1600"}
    dates = df["date"].tolist()

    for hr0, cid in cp_map.items():
        st_cp = oof_base_by_cp[cid]
        med_mat, nw_mat, ne_mat = st_cp["med"], st_cp["nw"], st_cp["ne"]
        h0_idx = hr0 - 8
        m0_idx = (hr0 - 6) * 4
        for i, d in enumerate(dates):
            s15 = series_15m.get(d)
            obs_h = curves["obs"].get(d)
            if s15 is None or obs_h is None:
                continue
            w_vals = [s15["ws"][k] for k in [max(0, m0_idx - 1), m0_idx] if np.isfinite(s15["ws"][k])]
            wd0 = s15["wd"][m0_idx]
            if not w_vals or not np.isfinite(med_mat[i, h0_idx]):
                continue
            e0 = float(np.mean(w_vals)) - float(med_mat[i, h0_idx])
            is_nw0 = np.isfinite(wd0) and (275 <= wd0 <= 345)
            is_ne0 = np.isfinite(wd0) and (15 <= wd0 <= 120)

            for dt in [1, 2, 3, 4, 5, 6]:
                ht_idx = h0_idx + dt
                if ht_idx < len(HOURS_CURVE) and np.isfinite(obs_h[ht_idx]) and np.isfinite(med_mat[i, ht_idx]):
                    et = float(obs_h[ht_idx]) - float(med_mat[i, ht_idx])
                    pnw = float(nw_mat[i, ht_idx])
                    pne = float(ne_mat[i, ht_idx])
                    if is_nw0:
                        w_same = pnw
                    elif is_ne0:
                        w_same = pne
                    else:
                        w_same = max(0.0, 1.0 - pnw - pne)
                    rec = (e0, et, w_same, df.iloc[i]["regime"], df.iloc[i]["year"])
                    lead_all[dt].append(rec)
                    if w_same >= 0.55:
                        lead_same[dt].append(rec)
                    elif w_same <= 0.30:
                        lead_cross[dt].append(rec)

    alphas_same, alphas_cross, shrinks = {}, {}, {}
    print("\n[3/4] REGIME-AWARE NOWCAST CALIBRATION (Same-airmass vs Pre-rotation Cross-front, OOF 2025+2026):", flush=True)
    for dt in [1, 2, 3, 4, 5, 6]:
        def fit_slope(lst, cap=0.85):
            if len(lst) < 15:
                return 0.20
            arr = np.array([(r[0], r[1]) for r in lst])
            return float(np.clip(np.dot(arr[:, 0], arr[:, 1]) / max(np.dot(arr[:, 0], arr[:, 0]), 1e-6), 0.0, cap))

        a_same  = fit_slope(lead_same[dt])
        a_cross = fit_slope(lead_cross[dt])
        # Enforce monotone physical damping on cross-front persistence for dt >= 2h
        if dt >= 2:
            a_cross = min(a_cross, a_same * 0.70)
        alphas_same[dt]  = round(a_same, 3)
        alphas_cross[dt] = round(a_cross, 3)

        arr_all = np.array([(r[0], r[1], r[2]) for r in lead_all[dt]])
        e0, et, ws_a = arr_all[:, 0], arr_all[:, 1], arr_all[:, 2]
        a_eff = ws_a * a_same + (1.0 - ws_a) * a_cross
        res_now = et - a_eff * e0
        shrink = float(np.clip(np.std(res_now) / max(np.std(et), 1e-6), 0.55, 1.0))
        shrinks[dt] = round(shrink, 3)

        m26_m = np.array([(r[4] == 2026 and r[3] in ("maestrale_debole", "maestrale_forte", "maestrale_rotazione")) for r in lead_all[dt]])
        mae_b = float(np.mean(np.abs(et[m26_m])))
        mae_n = float(np.mean(np.abs(res_now[m26_m])))
        print(f"  Lead +{dt}h | alpha_same={a_same:.3f} | alpha_cross={a_cross:.3f} | shrink={shrink:.3f} | 2026 Maest MAE: {mae_b:.2f} -> {mae_n:.2f} kn ({mae_n-mae_b:+.2f})", flush=True)
    return alphas_same, alphas_cross, shrinks


def main():
    import validate_timing_direction_lull as td

    print("[1/4] Loading 2025+2026 dataset + 12Z evening runs + hourly NWP directions + 15-min Vada & SIR...", flush=True)
    df, curves = p2.build_causal_dataset_v2()
    eve_df, ic12_curves, wrf12_curves = load_12z_evening_runs()
    df = df.merge(eve_df, on="date", how="left")

    dates_all = set(df["date"])
    dates_2026 = set(df[df["year"] == 2026]["date"])
    v_grp, series_15m, cs_by_hr = load_vada_15m_series(dates_all)
    sir_grp, sir_15m = load_sir_15m_2026(dates_2026)
    df = extract_causal_obs_features(df, v_grp, cs_by_hr, sir_grp)

    # Hourly NWP direction & timing features + timing targets
    tdf, dir_hourly = td.load_nwp_hourly_direction_and_timing(dates_all)
    df = df.merge(tdf, on="date", how="left")
    df["doy"] = pd.to_datetime(df["date"]).dt.dayofyear
    df["cos_solstice"] = np.cos(2 * np.pi * (df["doy"] - 172) / 365.0)
    df["t_rot_h"] = df["t_rotazione"].map(td.hm_to_hr)
    df["t_ws_h"]  = df["t_win_start"].map(td.hm_to_hr)
    df["t_we_h"]  = df["t_win_end"].map(td.hm_to_hr)
    print(f"  Master causal multi-checkpoint table: {len(df)} days x {df.shape[1]} features", flush=True)

    # Stratified 5-Fold CV by (year, regime) — 100% Out-of-Fold for EVERY 2026 day!
    n = len(df)
    y_all = df["y_idx"].values
    folds = np.zeros(n, dtype=int)
    for (yr, k), idxs in df.groupby(["year", "y_idx"]).groups.items():
        for j, idx in enumerate(sorted(idxs)):
            folds[idx] = j % 5
    m26 = (df["year"].values == 2026)
    m_rot_all = (df["regime"] == "maestrale_rotazione").values & df["t_rot_h"].notna().values

    print(f"\n[2/4] Running 100% Out-of-Fold causal training across {len(CHECKPOINTS)} checkpoints (+ Direction 3-class + Timing Suite)...", flush=True)
    oof_by_cp = {}

    for cp in CHECKPOINTS:
        cid = cp["id"]
        f_comm, f_26_extra, f_bif = get_checkpoint_features(cp)
        f_comm = [c for c in f_comm if c in df.columns]
        f_26   = f_comm + [c for c in f_26_extra if c in df.columns]
        f_bif  = [c for c in f_bif if c in df.columns]

        P_oof  = np.zeros((n, len(CLASSES)))
        med_o  = np.zeros((n, len(HOURS_CURVE)))
        hw50_o = np.zeros((n, len(HOURS_CURVE)))
        hw80_o = np.zeros((n, len(HOURS_CURVE)))
        nw_o   = np.zeros((n, len(HOURS_CURVE)))
        ne_o   = np.zeros((n, len(HOURS_CURVE)))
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

            # Inner-OOF conformal calibrated speed curve model (strictly causal!)
            P_tr_oof = p2.compute_inner_oof_proba(df_tr, f_comm, f_bif, y_tr, n_inner=4, use_specialist=True)
            s2 = p2.CalibratedTwoStageCurveModel(alpha=20.0).fit(df_tr, P_tr_oof, curves)
            m_, l25_, h75_, l10_, h90_, _ = s2.predict(df_te, P_te, curves)
            med_o[te]  = m_
            hw50_o[te] = 0.5 * (h75_ - l25_)
            hw80_o[te] = 0.5 * (h90_ - l10_)

            # Dedicated 3-class Hourly Direction Model (NW / NE / Altro)
            dmod = td.HourlyDirectionClassifier(l2=6.0).fit(df_tr, P_tr_oof, curves, dir_hourly, cid, cp["has_eps"])
            nw_f, ne_f = dmod.predict_proba(df_te, P_te, dir_hourly, cid, cp["has_eps"])
            nw_o[te], ne_o[te] = nw_f, ne_f

            # Dedicated Timing Suite (t_rotazione, t_win_start, t_win_end)
            tmod = td.TimingModelSuite().fit(df_tr, cp)
            tr_f, tws_f, twe_f = tmod.predict(df_te)
            trot_o[te], tws_o[te], twe_o[te] = tr_f, tws_f, twe_f

        oof_by_cp[cid] = {
            "P": P_oof, "med": med_o, "hw50": hw50_o, "hw80": hw80_o,
            "nw": nw_o, "ne": ne_o, "tr": trot_o, "tws": tws_o, "twe": twe_o,
        }

        # Print clean summary per checkpoint
        y26 = y_all[m26]; P26 = P_oof[m26]
        acc26 = float((np.argmax(P26, axis=1) == y26).mean() * 100)
        mae_rot = float(np.mean(np.abs(trot_o[m_rot_all] - df.loc[m_rot_all, "t_rot_h"].values)) * 60)
        # Hourly P(NW) AUC (10..19h)
        y_nw_l, p_nw_l = [], []
        for i in range(n):
            wd = curves["wd"].get(df.iloc[i]["date"])
            if wd is None: continue
            for hi in range(2, 12):
                if np.isfinite(wd[hi]):
                    y_nw_l.append(int(275 <= wd[hi] <= 345)); p_nw_l.append(nw_o[i, hi])
        auc_nw = p2.safe_auc(y_nw_l, p_nw_l)
        print(f"  {cp['label']:18s} | 2026 Acc={acc26:5.1f}% | t_rot MAE={mae_rot:4.0f}m | Dir P(NW) AUC={auc_nw:.3f}", flush=True)

    # Calibrate regime-aware 15-minute live nowcasting decay parameters out-of-fold!
    alphas_same, alphas_cross, shrinks = calibrate_regime_aware_nowcast(df, curves, series_15m, oof_by_cp)

    # ==========================================================================
    # [4/4] ASSEMBLE COMPACT 2026 PAYLOAD & BUILD HUMAN-READABLE REAL-TIME HTML
    # ==========================================================================
    print("\n[4/4] Building upgraded Real-Time 15-Min Simulator HTML v2 (201 days of 2026)...", flush=True)
    def r1(arr): return [None if (v is None or not np.isfinite(v)) else round(float(v), 1) for v in arr]
    def r0(arr): return [None if (v is None or not np.isfinite(v)) else int(round(float(v))) for v in arr]
    def rv(val, nd=1): return None if (val is None or pd.isna(val) or not np.isfinite(val)) else round(float(val), nd)

    key_days = {
        "2026-04-30", "2026-05-01", "2026-05-02", "2026-05-07", "2026-05-08",
        "2026-05-17", "2026-05-18", "2026-06-22", "2026-07-03", "2026-07-22",
        "2026-07-24", "2026-07-31", "2026-10-08"
    }

    days_payload = []
    df26_idxs = np.where(m26)[0]
    for idx in df26_idxs:
        row = df.iloc[idx]
        d = row["date"]
        s15 = series_15m.get(d, {})
        sir_d = sir_15m.get(d, {})
        rad_0930 = rv(row.get("T_0930_v_rad_cs"), 2)
        rad_1115 = rv(row.get("T_1115_v_rad_cs"), 2)

        cps_out = {}
        for cp in CHECKPOINTS:
            cid = cp["id"]
            st_cp = oof_by_cp[cid]
            cps_out[cid] = {
                "p":   [int(round(float(v) * 100)) for v in st_cp["P"][idx]],
                "med": r1(st_cp["med"][idx]),
                "h50": r1(st_cp["hw50"][idx]),
                "h80": r1(st_cp["hw80"][idx]),
                "nw":  [int(round(float(v) * 100)) for v in st_cp["nw"][idx]],
                "ne":  [int(round(float(v) * 100)) for v in st_cp["ne"][idx]],
                "tr":  round(float(st_cp["tr"][idx]), 2),
                "tws": round(float(st_cp["tws"][idx]), 2),
                "twe": round(float(st_cp["twe"][idx]), 2),
            }

        sir_out = {}
        for skey, _ in SIR_KEYS:
            sd = sir_d.get(skey)
            if sd:
                sir_out[skey] = {"ws": r1(sd["ws"]), "wd": r0(sd["wd"])}
            else:
                sir_out[skey] = {"ws": [None] * len(Q_MINS), "wd": [None] * len(Q_MINS)}

        meta = {
            "eps_nw":  rv(row.get("eps_nw_frac_15h"), 2),
            "eps_ne":  rv(row.get("eps_ne_frac_15h"), 2),
            "eps_ws":  rv(row.get("eps_ws_mean_15h"), 1),
            "eps_ene": rv(row.get("eps_ene_mean_15h"), 1),
            "as07_300": rv(row.get("as07_ene_300m_off"), 1),
            "as07_700": rv(row.get("as07_ene_700m_off"), 1),
            "as07_dp":  rv(row.get("as07_dp_gorg_vada"), 2),
            "as10_300": rv(row.get("as10_ene_300m_off"), 1),
            "wrf_hpbl": rv(row.get("wrf_hpbl_inl_13h"), 0),
            "rad0930":  int(round(rad_0930 * 100)) if rad_0930 is not None else None,
            "rad1115":  int(round(rad_1115 * 100)) if rad_1115 is not None else None,
        }

        days_payload.append({
            "d": d,
            "reg": row["regime"],
            "key": (d in key_days) or (row["regime"] in ("maestrale_rotazione", "no_rotazione")),
            "t_rot": "" if pd.isna(row.get("t_rotazione")) else str(row.get("t_rotazione")),
            "t_ws":  "" if pd.isna(row.get("t_win_start")) else str(row.get("t_win_start")),
            "t_we":  "" if pd.isna(row.get("t_win_end")) else str(row.get("t_win_end")),
            "v15": {
                "ws": r1(s15.get("ws", [np.nan] * len(Q_MINS))),
                "wg": r1(s15.get("wg", [np.nan] * len(Q_MINS))),
                "wd": r0(s15.get("wd", [np.nan] * len(Q_MINS))),
                "rh": r0(s15.get("rh", [np.nan] * len(Q_MINS))),
            },
            "sir": sir_out,
            "nwp": {
                "ic12":  r1(ic12_curves.get(d, np.full(len(HOURS_CURVE), np.nan))),
                "wrf12": r1(wrf12_curves.get(d, np.full(len(HOURS_CURVE), np.nan))),
                "ar25":  r1(curves["AR25"].get(d, np.full(len(HOURS_CURVE), np.nan))),
                "icon":  r1(curves["ICON"].get(d, np.full(len(HOURS_CURVE), np.nan))),
                "wrf":   r1(curves["WRF15"].get(d, np.full(len(HOURS_CURVE), np.nan))),
                "mol":   r1(curves["MOLOCH"].get(d, np.full(len(HOURS_CURVE), np.nan))),
            },
            "cp": cps_out,
            "m": meta,
        })

    html = build_realtime_html(days_payload, alphas_same, alphas_cross, shrinks)
    out_path = os.path.join(OUT_DIR, "vada_simulatore_reale_2026.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Saved {out_path} ({os.path.getsize(out_path)/1024:.0f} KB)", flush=True)


def build_realtime_html(days_payload, alphas_same, alphas_cross, shrinks, v61_meta=None):
    payload = {
        "qMins": Q_MINS,
        "hours": HOURS_CURVE,
        "classes": CLASSES,
        "checkpoints": [{"id": c["id"], "t": c["t"], "label": c["label"], "short": c["short"]} for c in CHECKPOINTS],
        "alphasSame": alphas_same,
        "alphasCross": alphas_cross,
        "shrinks": shrinks,
        "v61": v61_meta,
        "days": days_payload,
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    return f'''<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Vento Vada — Dashboard Live &amp; Replay 2026</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    canvas {{ display: block; width: 100%; }}
    input[type="range"] {{ cursor: pointer; }}
    .no-scrollbar::-webkit-scrollbar {{ display: none; }}
    .no-scrollbar {{ -ms-overflow-style: none; scrollbar-width: none; }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-2.5 sm:p-4">
  <div class="max-w-7xl mx-auto space-y-3 min-w-0">

    <!-- 1. COMPACT TOP CONTROL BAR (DATE SELECTOR + PLAYER + TIMELINE) -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-2xl px-3.5 py-2.5 space-y-2">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <!-- Date Selector -->
        <div class="flex flex-wrap items-center gap-1.5 text-xs">
          <span class="font-bold text-sm tracking-tight mr-1">Vento Vada</span>
          <select id="fltGroup" class="bg-[var(--background)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2 py-1 font-medium">
            <option value="key" selected>⭐ Chiave</option>
            <option value="all">Tutti (201 gg)</option>
            <option value="maestrale_rotazione">Rotazione (8)</option>
            <option value="no_rotazione">No Rot. (2)</option>
            <option value="maestrale_forte">M. Forte (32)</option>
            <option value="maestrale_debole">M. Debole (81)</option>
            <option value="altri_regimi">Altri (78)</option>
          </select>
          <div class="flex items-center gap-1">
            <button id="btnPrevDay" title="Giorno precedente" class="px-2 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] font-bold hover:opacity-80 cursor-pointer">◀</button>
            <select id="selDay" class="bg-[var(--background)] text-[var(--foreground)] border border-[var(--border)] rounded-lg px-2 py-1 font-mono font-semibold min-w-[175px]"></select>
            <button id="btnNextDay" title="Giorno successivo" class="px-2 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] font-bold hover:opacity-80 cursor-pointer">▶</button>
          </div>
        </div>

        <!-- Player + Clock + Verify Toggle -->
        <div class="flex flex-wrap items-center gap-1.5 text-xs">
          <button id="btnPlay" class="px-3 py-1 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] font-bold flex items-center gap-1 hover:opacity-90 cursor-pointer">
            <span id="playIcon">▶</span><span id="playTxt">Play</span>
          </button>
          <button id="btnPrevStep" class="px-2 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] font-semibold hover:opacity-80 cursor-pointer">−15m</button>
          <button id="btnNextStep" class="px-2 py-1 rounded-lg border border-[var(--border)] bg-[var(--background)] font-semibold hover:opacity-80 cursor-pointer">+15m</button>
          <span id="clockBadge" class="font-mono font-bold text-sm px-2.5 py-0.5 rounded-lg bg-[var(--secondary)] text-[var(--secondary-foreground)]"></span>
          <button id="btnSpoiler" class="px-2.5 py-1 rounded-lg border border-[var(--primary)] bg-[var(--background)] font-semibold flex items-center gap-1 hover:opacity-85 cursor-pointer" title="Mostra o nascondi l'andamento reale futuro">
            <span id="spoilerIcon">👁</span><span id="spoilerTxt">Reale ON</span>
          </button>
        </div>
      </div>

      <!-- Slim Slider + Quick Jumps -->
      <div class="flex flex-col sm:flex-row sm:items-center gap-2">
        <input id="timeSlider" type="range" min="0" max="39" value="2" class="flex-1 accent-[var(--primary)]" />
        <div class="flex items-center gap-1 overflow-x-auto no-scrollbar text-[11px] font-mono">
          <button data-jump="0"  class="jump-btn shrink-0 px-2 py-0.5 rounded-md border border-[var(--border)] bg-[var(--background)] cursor-pointer">22:00</button>
          <button data-jump="1"  class="jump-btn shrink-0 px-2 py-0.5 rounded-md border border-[var(--border)] bg-[var(--background)] cursor-pointer">07:00</button>
          <button data-jump="2"  class="jump-btn shrink-0 px-2 py-0.5 rounded-md border border-[var(--border)] bg-[var(--background)] cursor-pointer">08:30</button>
          <button data-jump="12" class="jump-btn shrink-0 px-2 py-0.5 rounded-md border border-[var(--border)] bg-[var(--background)] cursor-pointer">11:15</button>
          <button data-jump="19" class="jump-btn shrink-0 px-2 py-0.5 rounded-md border border-[var(--border)] bg-[var(--background)] cursor-pointer">13:00</button>
          <button data-jump="27" class="jump-btn shrink-0 px-2 py-0.5 rounded-md border border-[var(--border)] bg-[var(--background)] cursor-pointer">15:00</button>
          <button data-jump="39" class="jump-btn shrink-0 px-2 py-0.5 rounded-md border border-[var(--border)] bg-[var(--background)] cursor-pointer">18:00</button>
        </div>
      </div>
    </header>

    <!-- 2. COMPACT STATUS BAR (5 KEY OPERATIONAL CARDS) -->
    <section class="grid grid-cols-2 md:grid-cols-5 gap-2.5 text-xs">
      <!-- Card 1: Scenari possibili -->
      <div class="col-span-2 md:col-span-1 bg-[var(--card)] border border-[var(--border)] rounded-2xl p-3 flex flex-col justify-between gap-1.5">
        <div class="flex items-center justify-between text-[11px] font-bold uppercase tracking-wider text-[var(--muted-foreground)]">
          <span>Scenari</span>
          <span id="verifyChip" class="font-mono normal-case"></span>
        </div>
        <div id="kpiScenarios" class="space-y-1"></div>
      </div>

      <!-- Card 2: Picco previsto -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-2xl p-3 flex flex-col justify-between gap-1">
        <div class="text-[11px] font-bold uppercase tracking-wider text-[var(--muted-foreground)]">Picco previsto</div>
        <div id="kpiPeak" class="text-lg font-bold font-mono leading-tight"></div>
        <div id="kpiPeakSub" class="text-[11px] text-[var(--muted-foreground)] leading-snug"></div>
      </div>

      <!-- Card 3: Rotazione -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-2xl p-3 flex flex-col justify-between gap-1">
        <div class="text-[11px] font-bold uppercase tracking-wider text-[var(--muted-foreground)]">Rotazione</div>
        <div id="kpiRot" class="text-base font-bold font-mono leading-tight"></div>
        <div id="kpiRotSub" class="text-[11px] text-[var(--muted-foreground)] leading-snug"></div>
      </div>

      <!-- Card 4: Finestra utile -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-2xl p-3 flex flex-col justify-between gap-1">
        <div class="text-[11px] font-bold uppercase tracking-wider text-[var(--muted-foreground)]">Finestra utile</div>
        <div id="kpiWin" class="text-base font-bold font-mono leading-tight"></div>
        <div id="kpiWinSub" class="text-[11px] text-[var(--muted-foreground)] leading-snug"></div>
      </div>

      <!-- Card 5: Prossimi step -->
      <div class="col-span-2 md:col-span-1 bg-[var(--card)] border border-[var(--border)] rounded-2xl p-3 flex flex-col justify-between gap-1">
        <div class="text-[11px] font-bold uppercase tracking-wider text-[var(--muted-foreground)]">Prossimo step</div>
        <div id="kpiNext" class="text-xs font-semibold leading-snug"></div>
        <div id="kpiNextSub" class="text-[11px] text-[var(--muted-foreground)] leading-snug"></div>
      </div>
    </section>

    <!-- 3. HERO FULL-WIDTH CHART (MAXIMUM SPACE!) -->
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-2xl p-3.5 sm:p-4 space-y-2.5">
      <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div class="flex flex-wrap items-center gap-2">
          <span class="font-bold text-sm">Profilo Vento — Vada (Etc/GMT-1)</span>
          <span id="nowcastStateBadge" class="text-[11px] px-2 py-0.5 rounded-full font-medium"></span>
        </div>
        <div id="chartRightMeta" class="font-mono text-[var(--muted-foreground)]"></div>
      </div>

      <div class="relative w-full">
        <canvas id="cvMain" height="420"></canvas>
        <div id="tip" class="hidden pointer-events-none absolute top-2 right-2 bg-[var(--card)] border border-[var(--border)] rounded-xl px-3 py-2 text-xs font-mono shadow-lg z-10"></div>
      </div>

      <!-- Compact Legend + Model Overlays -->
      <div class="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border)] text-xs">
        <div class="flex flex-wrap items-center gap-x-3.5 gap-y-1 text-[var(--muted-foreground)]">
          <span><b style="color:#7c3aed">━ Previsione</b> (50% / 80%)</span>
          <span><b class="text-[var(--foreground)]">━ / ╌ Reale:</b> <b style="color:#10b981">↘ NW</b> · <b style="color:#f97316">↙ NE</b></span>
          <span><span class="inline-block w-2.5 h-2.5 rounded-sm align-middle mr-0.5" style="background:rgba(16,185,129,0.28)"></span>Finestra utile</span>
        </div>
        <div class="flex flex-wrap items-center gap-2.5 text-xs">
          <label class="flex items-center gap-1 cursor-pointer select-none"><input type="checkbox" id="chkPredDir" checked class="accent-[var(--primary)]" /> <span style="color:#7c3aed" class="font-semibold">Frecce prev.</span></label>
          <label class="flex items-center gap-1 cursor-pointer select-none"><input type="checkbox" id="chkPersist" class="accent-[var(--primary)]" /> <span style="color:#db2777" class="font-semibold">Vecchia persist.</span></label>
          <label class="flex items-center gap-1 cursor-pointer select-none"><input type="checkbox" id="chkGust" class="accent-[var(--primary)]" /> Raffiche</label>
          <label class="flex items-center gap-1 cursor-pointer select-none"><input type="checkbox" id="chkAr" class="accent-[var(--primary)]" /> <span style="color:#0284c7" class="font-semibold">AROME</span></label>
          <label class="flex items-center gap-1 cursor-pointer select-none"><input type="checkbox" id="chkWrf" class="accent-[var(--primary)]" /> <span style="color:#059669" class="font-semibold" id="lblWrf">WRF</span></label>
          <label class="flex items-center gap-1 cursor-pointer select-none"><input type="checkbox" id="chkMol" class="accent-[var(--primary)]" /> <span style="color:#d97706" class="font-semibold" id="lblMol">MOLOCH</span></label>
          <label class="flex items-center gap-1 cursor-pointer select-none"><input type="checkbox" id="chkIc" class="accent-[var(--primary)]" /> <span class="text-[var(--muted-foreground)] font-semibold" id="lblIc">ICON-2I</span></label>
        </div>
      </div>

      <!-- Slim 13-Hour Direction Strip -->
      <div id="nwStrip" class="grid gap-1 text-xs font-mono text-center overflow-x-auto pt-0.5" style="grid-template-columns:repeat(13,minmax(2.4rem,1fr))"></div>
    </section>

    <!-- 4. BOTTOM SECTION: LIVE STATIONS (LEFT) + CHRONOLOGICAL DIARY (RIGHT) -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-3 text-xs">
      <!-- Real Stations Now -->
      <div class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-2xl p-3.5 space-y-2.5">
        <div class="flex items-center justify-between">
          <h2 class="text-xs font-bold uppercase tracking-wider text-[var(--muted-foreground)]">Centraline reali adesso</h2>
          <span id="stTime" class="font-mono text-[var(--muted-foreground)]"></span>
        </div>
        <div id="stationCards" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2"></div>
      </div>

      <!-- Chronological Diary -->
      <div class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-2xl p-3.5 space-y-2">
        <div class="flex items-center justify-between">
          <h2 class="text-xs font-bold uppercase tracking-wider text-[var(--muted-foreground)]">Diario arrivi modelli &amp; dati</h2>
          <span id="diaryVerify" class="font-mono text-[11px] text-[var(--muted-foreground)]"></span>
        </div>
        <div id="feedList" class="space-y-1.5 max-h-48 overflow-y-auto pr-1"></div>
      </div>
    </section>

  </div>

  <script>
    const DATA = {data_json};
    const HOURS = DATA.hours;
    const Q_MINS = DATA.qMins;

    // 40 realistic timeline steps: Evening 22:00 -> 07:00 -> 08:30 -> every 15m from 09:00 to 18:00
    const STEPS = [
      {{ t: -2.0,  label: "Sera 22:00",  short: "22:00 (sera)", qIdx: -1, cpId: "T_2200" }},
      {{ t:  7.0,  label: "07:00",       short: "07:00",        qIdx:  4, cpId: "T_0700" }},
      {{ t:  8.5,  label: "08:30",       short: "08:30",        qIdx: 10, cpId: "T_0830" }},
    ];
    for (let m = 9 * 60; m <= 18 * 60; m += 15) {{
      const hh = String(Math.floor(m / 60)).padStart(2, "0");
      const mm = String(m % 60).padStart(2, "0");
      const thr = m / 60.0;
      let cpId = "T_0830";
      for (const c of DATA.checkpoints) {{
        if (c.t <= thr + 1e-6) cpId = c.id;
      }}
      STEPS.push({{ t: thr, label: `${{hh}}:${{mm}}`, short: `${{hh}}:${{mm}}`, qIdx: (m - 360) / 15, cpId }});
    }}

    const REG_META = {{
      maestrale_rotazione: {{ name: "Rotazione",   full: "Maestrale da Rotazione", col: "#9333ea", emoji: "🟣" }},
      maestrale_forte:     {{ name: "M. Forte",    full: "Maestrale Forte",        col: "#059669", emoji: "🟢" }},
      maestrale_debole:    {{ name: "M. Debole",   full: "Maestrale Debole",       col: "#0284c7", emoji: "🔵" }},
      no_rotazione:        {{ name: "No Rot.",     full: "Grecale bloccato",       col: "#dc2626", emoji: "🔴" }},
      altri_regimi:        {{ name: "Altri",       full: "Altri venti / Perturb.", col: "#64748b", emoji: "⚪" }},
    }};

    const st = {{
      filtered: [],
      dayIdx: 0,
      stepIdx: 2, // Start at 08:30
      hideFuture: false,
      playing: false,
      timer: null,
      hoverX: null,
    }};

    function fmtDecHr(h) {{
      if (h === null || h === undefined || !Number.isFinite(h)) return "—";
      const totM = Math.round(h * 60 / 5) * 5;
      const hh = Math.floor(totM / 60);
      const mm = totM % 60;
      return `${{String(hh).padStart(2, "0")}}:${{String(mm).padStart(2, "0")}}`;
    }}

    function degToCard(deg) {{
      if (deg === null || deg === undefined) return "—";
      const d = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSO","SO","OSO","O","ONO","NO","NNO"];
      return d[Math.floor(((deg + 11.25) % 360) / 22.5)];
    }}

    function windDirColor(deg) {{
      if (deg === null || deg === undefined) return "#94a3b8";
      if (deg >= 275 && deg <= 345) return "#10b981";
      if (deg >= 15 && deg <= 120)  return "#f97316";
      return "#64748b";
    }}

    function arrowSvg(deg, col) {{
      if (deg === null || deg === undefined) return `<span class="text-[var(--muted-foreground)]">—</span>`;
      const rot = (deg + 180) % 360;
      return `<span style="display:inline-block;transform:rotate(${{rot}}deg);color:${{col}};font-weight:bold">↑</span>`;
    }}

    function interpArray(xs, ys, x) {{
      if (x <= xs[0]) return ys[0];
      if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
      for (let i = 0; i < xs.length - 1; i++) {{
        if (x >= xs[i] && x <= xs[i + 1]) {{
          const f = (x - xs[i]) / (xs[i + 1] - xs[i]);
          if (ys[i] === null || ys[i + 1] === null) return ys[i] ?? ys[i + 1];
          return ys[i] + f * (ys[i + 1] - ys[i]);
        }}
      }}
      return ys[ys.length - 1];
    }}

    function getAlphaFromTable(tbl, dt) {{
      if (dt <= 0) return 0.90;
      if (dt >= 6) return tbl["6"] ?? 0.15;
      const k0 = Math.floor(dt), k1 = Math.ceil(dt);
      const a0 = k0 === 0 ? 0.90 : (tbl[String(k0)] ?? 0.40);
      const a1 = tbl[String(k1)] ?? a0;
      return a0 + (dt - k0) * (a1 - a0);
    }}

    function getShrink(dt) {{
      if (dt <= 0) return 0.35;
      if (dt >= 6) return DATA.shrinks["6"] ?? 1.0;
      const k0 = Math.floor(dt), k1 = Math.ceil(dt);
      const s0 = k0 === 0 ? 0.35 : (DATA.shrinks[String(k0)] ?? 0.85);
      const s1 = DATA.shrinks[String(k1)] ?? s0;
      return s0 + (dt - k0) * (s1 - s0);
    }}

    function computeLiveTiming(day, step) {{
      const base = day.cp[step.cpId];
      const pRot = base.p[3];
      const pForte = base.p[2];
      const pDeb = base.p[1];
      const pNoRot = base.p[4];
      const pStrong = pRot + pForte;

      let tRot = base.tr;
      let rotStatus = "none"; // none | expected | delayed | rotated
      let obsRot = null;

      if (step.qIdx >= 15) {{
        const wdNow = day.v15.wd[step.qIdx];
        if (wdNow !== null && wdNow >= 275 && wdNow <= 345) {{
          let qStart = step.qIdx;
          while (qStart > 14 && day.v15.wd[qStart - 1] !== null && day.v15.wd[qStart - 1] >= 270 && day.v15.wd[qStart - 1] <= 350) {{
            qStart--;
          }}
          if (step.qIdx - qStart >= 1) obsRot = Q_MINS[qStart] / 60.0;
        }}
      }}

      if (pRot >= 20) {{
        if (obsRot !== null) {{
          rotStatus = "rotated";
          tRot = obsRot;
        }} else if (step.t >= tRot - 0.15 && step.t <= 16.5) {{
          rotStatus = "delayed";
          tRot = Math.min(16.75, step.t + 0.35);
        }} else {{
          rotStatus = "expected";
        }}
      }}

      let tWs = base.tws;
      let tWe = base.twe;
      if (pRot >= 30 && tRot !== null) tWs = Math.max(tWs, tRot);
      tWe = Math.max(tWe, Math.min(20.0, tWs + 1.5));

      return {{ pRot, pForte, pDeb, pNoRot, pStrong, tRot, rotStatus, obsRot, tWs, tWe }};
    }}

    function computeLiveForecast(day, step) {{
      const base = day.cp[step.cpId];
      let e0 = 0, wsNow = null, wsNowExact = null, wdNow = null, isNwNow = false, isNeNow = false;

      if (step.qIdx >= 0 && step.t >= 8.0) {{
        const w1 = day.v15.ws[step.qIdx];
        const w0 = step.qIdx > 0 ? day.v15.ws[step.qIdx - 1] : null;
        wsNowExact = (w1 !== null && w1 !== undefined) ? w1 : null;
        wdNow = day.v15.wd[step.qIdx];
        isNwNow = (wdNow !== null && wdNow >= 275 && wdNow <= 345);
        isNeNow = (wdNow !== null && wdNow >= 15 && wdNow <= 120);
        const vals = [w0, w1].filter(v => v !== null && v !== undefined);
        if (vals.length) {{
          wsNow = vals.reduce((a, b) => a + b, 0) / vals.length;
          const baseNow = interpArray(HOURS, base.med, step.t);
          if (baseNow !== null) e0 = wsNow - baseNow;
        }}
      }}

      const pmNwMax = Math.max(...base.nw.slice(5, 11));
      const lullProtected = (step.t >= 8.5 && step.t <= 15.5 && !isNwNow && pmNwMax >= 45 && (isNeNow || (wsNow !== null && wsNow <= 9.0)));
      const sameAirmassNw = (step.t >= 8.5 && isNwNow && pmNwMax >= 45);

      // 1) Analytical regime-aware persistence curve (used as fallback pre-08:30 & optional comparison line)
      const ptsPersist = [];
      if (step.t >= 8.0 && step.t < 20.0 && wsNow !== null) {{
        const hw50Now = interpArray(HOURS, base.h50, step.t) * 0.25;
        const hw80Now = interpArray(HOURS, base.h80, step.t) * 0.25;
        ptsPersist.push({{
          h: step.t, med: wsNowExact ?? wsNow,
          p25: Math.max(0, (wsNowExact ?? wsNow) - hw50Now), p75: (wsNowExact ?? wsNow) + hw50Now,
          p10: Math.max(0, (wsNowExact ?? wsNow) - hw80Now), p90: (wsNowExact ?? wsNow) + hw80Now,
          nw: isNwNow ? 100 : (isNeNow ? 0 : interpArray(HOURS, base.nw, step.t)),
          ne: isNeNow ? 100 : (isNwNow ? 0 : interpArray(HOURS, base.ne, step.t)),
        }});
      }}
      for (let i = 0; i < HOURS.length; i++) {{
        const hr = HOURS[i];
        if (step.t >= 8.0 && hr <= step.t + 0.05) continue;
        const dt = step.t >= 8.0 ? (hr - step.t) : 99;
        let adj = 0;
        if (step.t >= 8.0 && wsNow !== null) {{
          const pnw = base.nw[i] / 100.0;
          const pne = base.ne[i] / 100.0;
          let wSame = 0.5;
          if (isNwNow) wSame = pnw;
          else if (isNeNow) wSame = pne;
          else wSame = Math.max(0, 1.0 - pnw - pne);
          const aSame  = getAlphaFromTable(DATA.alphasSame, dt);
          const aCross = getAlphaFromTable(DATA.alphasCross, dt);
          adj = (wSame * aSame + (1.0 - wSame) * aCross) * e0;
        }}
        const sh  = step.t >= 8.0 ? getShrink(dt) : 1.0;
        const m   = Math.max(0, base.med[i] + adj);
        const h50 = base.h50[i] * sh;
        const h80 = base.h80[i] * sh;
        ptsPersist.push({{
          h: hr, med: m,
          p25: Math.max(0, m - h50), p75: m + h50,
          p10: Math.max(0, m - h80), p90: m + h80,
          nw: base.nw[i], ne: base.ne[i],
        }});
      }}

      // 2) Unified v6.1 HGBR Short-Term Nowcaster (+15m..+4h) grafted onto Strategic Brain (+5h fade)
      let pts = ptsPersist;
      let usedV61 = false;
      const v6Arr = (DATA.v61 && day.v6 && step.qIdx >= 0) ? day.v6[String(step.qIdx)] : null;
      if (v6Arr && step.t >= 8.5 && step.t < 20.0 && wsNowExact !== null) {{
        const mlPts = [];
        // Exact live anchor at t0
        mlPts.push({{
          h: step.t, med: wsNowExact,
          p25: wsNowExact, p75: wsNowExact, p10: wsNowExact, p90: wsNowExact,
          nw: isNwNow ? 100 : (isNeNow ? 0 : interpArray(HOURS, base.nw, step.t)),
          ne: isNeNow ? 100 : (isNwNow ? 0 : interpArray(HOURS, base.ne, step.t)),
        }});
        const hs = DATA.v61.horizons;
        let lastMlH = step.t;
        for (let k = 0; k < hs.length; k++) {{
          const hMin = hs[k];
          const val = v6Arr[k];
          const hr = step.t + hMin / 60.0;
          if (val === null || val === undefined || hr > 20.01) continue;
          const bH50 = interpArray(HOURS, base.h50, hr);
          const bH80 = interpArray(HOURS, base.h80, hr);
          const c50 = DATA.v61.c50[String(hMin)] ?? 0.90;
          const c80 = DATA.v61.c80[String(hMin)] ?? 0.95;
          const h50 = Math.max(0.35, bH50 * c50);
          const h80 = Math.max(h50 + 0.25, bH80 * c80);
          mlPts.push({{
            h: hr, med: val,
            p25: Math.max(0, val - h50), p75: val + h50,
            p10: Math.max(0, val - h80), p90: val + h80,
            nw: interpArray(HOURS, base.nw, hr), ne: interpArray(HOURS, base.ne, hr),
          }});
          lastMlH = hr;
        }}
        // Smooth fade onto Strategic Base Curve from +5h onwards
        const fadeH = step.t + 5.0;
        if (fadeH <= 20.01 && fadeH > lastMlH + 0.05) {{
          const fm = interpArray(HOURS, base.med, fadeH);
          const fh50 = interpArray(HOURS, base.h50, fadeH);
          const fh80 = interpArray(HOURS, base.h80, fadeH);
          mlPts.push({{
            h: fadeH, med: fm,
            p25: Math.max(0, fm - fh50), p75: fm + fh50,
            p10: Math.max(0, fm - fh80), p90: fm + fh80,
            nw: interpArray(HOURS, base.nw, fadeH), ne: interpArray(HOURS, base.ne, fadeH),
          }});
          lastMlH = fadeH;
        }}
        for (let i = 0; i < HOURS.length; i++) {{
          const hr = HOURS[i];
          if (hr <= lastMlH + 0.05) continue;
          const m = base.med[i], h50 = base.h50[i], h80 = base.h80[i];
          mlPts.push({{
            h: hr, med: m,
            p25: Math.max(0, m - h50), p75: m + h50,
            p10: Math.max(0, m - h80), p90: m + h80,
            nw: base.nw[i], ne: base.ne[i],
          }});
        }}
        if (mlPts.length >= 2) {{
          pts = mlPts;
          usedV61 = true;
        }}
      }}

      const pastPts = [];
      if (step.t > 8.0) {{
        for (let i = 0; i < HOURS.length; i++) {{
          const hr = HOURS[i];
          if (hr >= step.t - 0.05) break;
          const m = base.med[i], h50 = base.h50[i], h80 = base.h80[i];
          pastPts.push({{ h: hr, med: m, p25: Math.max(0, m - h50), p75: m + h50, p10: Math.max(0, m - h80), p90: m + h80, nw: base.nw[i], ne: base.ne[i] }});
        }}
        const endH = Math.min(20.0, step.t);
        const mEnd = interpArray(HOURS, base.med, endH);
        const h50End = interpArray(HOURS, base.h50, endH);
        const h80End = interpArray(HOURS, base.h80, endH);
        pastPts.push({{ h: endH, med: mEnd, p25: Math.max(0, mEnd - h50End), p75: mEnd + h50End, p10: Math.max(0, mEnd - h80End), p90: mEnd + h80End, nw: interpArray(HOURS, base.nw, endH), ne: interpArray(HOURS, base.ne, endH) }});
      }}

      // Compute full-day afternoon peak on forecast curve (11:00 -> 19:00)
      const allFc = [...pastPts.filter(p => p.h >= 11 && p.h <= 19), ...pts.filter(p => p.h >= 11 && p.h <= 19)];
      const futPm = pts.filter(p => p.h >= 11 && p.h <= 19);
      const srcPk = futPm.length ? futPm : allFc;
      let peak = null;
      srcPk.forEach(p => {{
        if (!peak || p.med > peak.med) peak = p;
      }});
      return {{ base, pts, ptsPersist, pastPts, wsNow, wdNow, lullProtected, sameAirmassNw, usedV61, peak }};
    }}

    function getNextStepInfo(step, timing) {{
      if (step.t < 7.0) return {{ main: "07:00 · ICON-2I-EPS + Run 00Z", sub: "20 scenari ensemble (rotazione vs blocco) + prime centraline" }};
      if (step.t < 8.5) return {{ main: "08:30 · Analisi 3D 07h + MOLOCH", sub: "Vento reale a 300/700 m, ΔP Gorgona e stazioni SIR" }};
      if (step.t < 11.25) return {{ main: "11:15 · Analisi 3D 10h + Vada", sub: "Aggiornamento getto in quota, umidità e raffiche pre-innesco (+15m live)" }};
      if (step.t < 14.0) {{
        const extra = timing.rotStatus === "expected" ? `Attesa rotazione ~${{fmtDecHr(timing.tRot)}} · ` : (timing.rotStatus === "delayed" ? "Monitora calo NE e rotazione · " : "");
        return {{ main: "Ogni 15m · Nowcast live", sub: `${{extra}}Prossimi run: AROME 09Z (~14:00) & RUC 12Z (~14:45)` }};
      }}
      if (step.t < 18.0) return {{ main: "Ogni 15m · Nowcast pomeridiano", sub: "Aggancio continuo al vento reale di Vada e 4 sentinelle SIR" }};
      return {{ main: "Giornata conclusa", sub: "Verifica completa vs dati reali registrati a Vada" }};
    }}

    function buildDiaryEvents(day, step) {{
      const m = day.m;
      const ev = [];
      const wrf12Pk = day.nwp.wrf12.filter(v => v !== null).length ? Math.max(...day.nwp.wrf12.filter(v => v !== null)).toFixed(0) : null;
      const ic12Pk  = day.nwp.ic12.filter(v => v !== null).length  ? Math.max(...day.nwp.ic12.filter(v => v !== null)).toFixed(0)  : null;
      ev.push({{
        time: "22:00", tag: "12Z SERA",
        txt: `Run serali: WRF 1.5 km (picco ${{wrf12Pk ?? "—"}} kn), ICON-2I 12Z (${{ic12Pk ?? "—"}} kn).`
      }});
      if (step.t >= 7.0) {{
        let epsTxt = "Run notturni 00Z (AROME, WRF, ICON) e prime letture 06–07h.";
        if (m.eps_nw !== null) {{
          const nwMem = Math.round(m.eps_nw * 20), neMem = Math.round((m.eps_ne ?? 0) * 20);
          epsTxt = `ICON-2I-EPS (20 scenari): <b>${{nwMem}}/20 NW</b> · <b>${{neMem}}/20 NE</b> alle 15h (media ${{m.eps_ws}} kn).`;
        }}
        ev.push({{ time: "07:00", tag: "EPS + 00Z", txt: epsTxt }});
      }}
      if (step.t >= 8.5) {{
        const j300 = m.as07_300 !== null ? `${{m.as07_300 > 0 ? "+" : ""}}${{m.as07_300}} kn` : "—";
        const dp   = m.as07_dp  !== null ? `${{m.as07_dp > 0 ? "+" : ""}}${{m.as07_dp}} hPa` : "—";
        const molPk = day.nwp.mol.filter(v => v !== null).length ? Math.max(...day.nwp.mol.filter(v => v !== null)).toFixed(0) : "—";
        ev.push({{
          time: "08:30", tag: "3D + MOLOCH",
          txt: `Analisi 3D 07h: ENE 300m <b>${{j300}}</b>, ΔP Gorg–Vada <b>${{dp}}</b> · MOLOCH 03Z picco ${{molPk}} kn.`
        }});
      }}
      if (step.t >= 9.5 && m.rad0930 !== null) {{
        const sky = m.rad0930 >= 80 ? "sereno" : (m.rad0930 >= 55 ? "velato/parz." : "coperto");
        ev.push({{ time: "09:30", tag: "SOLE REALE", txt: `Radiazione mattino: <b>${{m.rad0930}}%</b> del sereno (${{sky}}).` }});
      }}
      if (step.t >= 11.25) {{
        const j10 = m.as10_300 !== null ? `${{m.as10_300 > 0 ? "+" : ""}}${{m.as10_300}} kn` : "—";
        const rh11 = day.v15.rh[21], ws11 = day.v15.ws[21], wg11 = day.v15.wg[21];
        const sp = (ws11 !== null && wg11 !== null) ? (wg11 - ws11).toFixed(1) : "—";
        ev.push({{
          time: "11:15", tag: "3D 10h",
          txt: `3D 10h: ENE 300m <b>${{j10}}</b> · Vada UR <b>${{rh11 ?? "—"}}%</b>, raffica <b>+${{sp}} kn</b>.`
        }});
      }}
      if (step.t >= 12.0 && step.qIdx >= 0) {{
        const ws = day.v15.ws[step.qIdx], wd = day.v15.wd[step.qIdx];
        ev.push({{
          time: step.short, tag: "LIVE 15m",
          txt: `Vada misura <b>${{ws ?? "—"}} kn da ${{degToCard(wd)}}</b> · curva futura aggiornata.`
        }});
      }}
      return ev.reverse();
    }}

    function hasPts(arr) {{
      return Array.isArray(arr) && arr.some(v => v !== null && v !== undefined);
    }}

    function getActiveNwpSeries(day, step) {{
      const ar = day.nwp.ar25;
      let wrf = null, wrfTag = "WRF (n/d)";
      if (step.t < 7) {{
        if (hasPts(day.nwp.wrf12)) {{ wrf = day.nwp.wrf12; wrfTag = "WRF 12Z"; }}
      }} else {{
        if (hasPts(day.nwp.wrf)) {{ wrf = day.nwp.wrf; wrfTag = "WRF 00Z"; }}
        else if (hasPts(day.nwp.wrf12)) {{ wrf = day.nwp.wrf12; wrfTag = "WRF 12Z"; }}
      }}
      let mol = null, molTag = step.t < 8.5 ? "MOLOCH (08:30)" : "MOLOCH (n/d)";
      if (step.t >= 8.5 && hasPts(day.nwp.mol)) {{ mol = day.nwp.mol; molTag = "MOLOCH 03Z"; }}
      let ic = null, icTag = "ICON-2I";
      if (step.t < 7) {{
        if (hasPts(day.nwp.ic12)) {{ ic = day.nwp.ic12; icTag = "ICON 12Z"; }}
        else if (hasPts(day.nwp.icon)) {{ ic = day.nwp.icon; icTag = "ICON-2I"; }}
      }} else {{
        ic = day.nwp.icon; icTag = "ICON 00Z";
      }}
      return {{ ar, wrf, wrfTag, mol, molTag, ic, icTag }};
    }}

    function interpSparseHourly(arr, hr) {{
      if (!arr) return null;
      const pts = [];
      for (let i = 0; i < HOURS.length; i++) {{
        if (arr[i] !== null && arr[i] !== undefined) pts.push({{ h: HOURS[i], v: arr[i] }});
      }}
      if (!pts.length || hr < pts[0].h - 0.05 || hr > pts[pts.length - 1].h + 0.05) return null;
      return interpArray(pts.map(p => p.h), pts.map(p => p.v), hr);
    }}

    function applyGroupFilter() {{
      const grp = document.getElementById("fltGroup").value;
      st.filtered = DATA.days.filter(d => {{
        if (grp === "all") return true;
        if (grp === "key") return d.key;
        return d.reg === grp;
      }});
      const sel = document.getElementById("selDay");
      sel.innerHTML = "";
      st.filtered.forEach((x, i) => {{
        const o = document.createElement("option");
        o.value = i;
        o.textContent = st.hideFuture ? `${{x.d}}` : `${{x.d}} · ${{REG_META[x.reg].name}}`;
        sel.appendChild(o);
      }});
      st.dayIdx = 0;
      const fav = st.filtered.findIndex(x => x.d === "2026-07-22");
      if (fav >= 0) {{ st.dayIdx = fav; sel.value = fav; }}
      render();
    }}

    function toggleSpoiler() {{
      st.hideFuture = !st.hideFuture;
      const btn = document.getElementById("btnSpoiler");
      document.getElementById("spoilerIcon").textContent = st.hideFuture ? "🙈" : "👁";
      document.getElementById("spoilerTxt").textContent = st.hideFuture ? "Reale OFF" : "Reale ON";
      btn.style.borderColor = st.hideFuture ? "var(--border)" : "var(--primary)";
      const curD = st.filtered[st.dayIdx]?.d;
      const sel = document.getElementById("selDay");
      Array.from(sel.options).forEach((o, i) => {{
        const x = st.filtered[i];
        o.textContent = st.hideFuture ? `${{x.d}}` : `${{x.d}} · ${{REG_META[x.reg].name}}`;
      }});
      if (curD) {{
        const ni = st.filtered.findIndex(x => x.d === curD);
        if (ni >= 0) sel.value = ni;
      }}
      render();
    }}

    function stepDay(delta) {{
      if (!st.filtered.length) return;
      stopPlay();
      st.dayIdx = (st.dayIdx + delta + st.filtered.length) % st.filtered.length;
      document.getElementById("selDay").value = st.dayIdx;
      render();
    }}

    function stepTime(delta) {{
      st.stepIdx = Math.max(0, Math.min(STEPS.length - 1, st.stepIdx + delta));
      document.getElementById("timeSlider").value = st.stepIdx;
      render();
    }}

    function jumpTime(idx) {{
      stopPlay();
      st.stepIdx = Math.max(0, Math.min(STEPS.length - 1, idx));
      document.getElementById("timeSlider").value = st.stepIdx;
      render();
    }}

    function stopPlay() {{
      st.playing = false;
      if (st.timer) {{ clearInterval(st.timer); st.timer = null; }}
      document.getElementById("playIcon").textContent = "▶";
      document.getElementById("playTxt").textContent = "Play";
    }}

    function togglePlay() {{
      if (st.playing) {{ stopPlay(); return; }}
      if (st.stepIdx >= STEPS.length - 1) st.stepIdx = 0;
      st.playing = true;
      document.getElementById("playIcon").textContent = "⏸";
      document.getElementById("playTxt").textContent = "Pausa";
      st.timer = setInterval(() => {{
        if (st.stepIdx >= STEPS.length - 1) {{ stopPlay(); return; }}
        st.stepIdx++;
        document.getElementById("timeSlider").value = st.stepIdx;
        render();
      }}, 700);
    }}

    function render() {{
      const day = st.filtered[st.dayIdx];
      if (!day) return;
      const step = STEPS[st.stepIdx];
      const live = computeLiveForecast(day, step);
      const timing = computeLiveTiming(day, step);
      const base = live.base;

      // Clock & jump chips
      document.getElementById("clockBadge").textContent = step.label;
      document.querySelectorAll(".jump-btn").forEach(b => {{
        const active = Number(b.dataset.jump) === st.stepIdx;
        b.style.borderColor = active ? "var(--primary)" : "var(--border)";
        b.style.fontWeight = active ? "700" : "500";
      }});

      // 1) CARD SCENARI (Top 3 sorted with crisp mini-bars)
      const ranked = DATA.classes.map((c, ci) => ({{ c, pct: base.p[ci] }})).sort((a, b) => b.pct - a.pct);
      const topCls = ranked[0].c;
      document.getElementById("kpiScenarios").innerHTML = ranked.slice(0, 3).filter(x => x.pct >= 4 || x === ranked[0]).map((x, idx) => {{
        const m0 = REG_META[x.c];
        return `<div>
          <div class="flex items-center justify-between ${{idx === 0 ? 'font-bold' : 'opacity-80'}}">
            <span class="truncate pr-1">${{m0.emoji}} ${{m0.name}}</span>
            <span class="font-mono shrink-0">${{x.pct}}%</span>
          </div>
          <div class="w-full h-1.5 rounded-full bg-[var(--background)] overflow-hidden mt-0.5">
            <div class="h-full rounded-full" style="width:${{x.pct}}%;background:${{m0.col}}"></div>
          </div>
        </div>`;
      }}).join("");

      if (!st.hideFuture || st.stepIdx === STEPS.length - 1) {{
        const ok = day.reg === topCls;
        document.getElementById("verifyChip").innerHTML = `<span style="color:${{ok ? '#059669' : '#d97706'}}">${{ok ? '✓' : '✗'}} ${{REG_META[day.reg].name}}</span>`;
      }} else {{
        document.getElementById("verifyChip").textContent = "";
      }}

      // 2) CARD PICCO PREVISTO
      if (live.peak) {{
        document.getElementById("kpiPeak").innerHTML = `<span style="color:#7c3aed">${{live.peak.p25.toFixed(0)}}–${{live.peak.p75.toFixed(0)}} kn</span>`;
        document.getElementById("kpiPeakSub").innerHTML = `Atteso ~<b>${{live.peak.med.toFixed(1)}} kn</b> verso le <b>${{String(Math.round(live.peak.h)).padStart(2,'0')}}:00</b>`;
      }} else {{
        document.getElementById("kpiPeak").textContent = "—";
        document.getElementById("kpiPeakSub").textContent = "Pomeriggio concluso";
      }}

      // 3) CARD ROTAZIONE
      if (timing.rotStatus === "expected") {{
        document.getElementById("kpiRot").innerHTML = `<span style="color:#9333ea">🔄 ~${{fmtDecHr(timing.tRot)}}</span>`;
        document.getElementById("kpiRotSub").textContent = `Prob. Rotazione ${{timing.pRot}}%` + (!st.hideFuture && day.t_rot ? ` · Reale ${{day.t_rot}}` : "");
      }} else if (timing.rotStatus === "delayed") {{
        document.getElementById("kpiRot").innerHTML = `<span style="color:#d97706">⏳ ≥ ${{fmtDecHr(timing.tRot)}}</span>`;
        document.getElementById("kpiRotSub").textContent = `Ancora NE · in ritardo` + (!st.hideFuture && day.t_rot ? ` (reale ${{day.t_rot}})` : "");
      }} else if (timing.rotStatus === "rotated") {{
        document.getElementById("kpiRot").innerHTML = `<span style="color:#059669">✅ ${{fmtDecHr(timing.tRot)}}</span>`;
        document.getElementById("kpiRotSub").textContent = `Entrato in NW stabile` + (!st.hideFuture && day.t_rot ? ` (reale ${{day.t_rot}})` : "");
      }} else if (timing.pNoRot >= 35) {{
        document.getElementById("kpiRot").innerHTML = `<span style="color:#dc2626">🚫 Bloccata</span>`;
        document.getElementById("kpiRotSub").textContent = `Grecale NE persistente (${{timing.pNoRot}}%)`;
      }} else if (timing.pForte + timing.pDeb >= 45) {{
        document.getElementById("kpiRot").innerHTML = `<span class="text-[var(--foreground)]">— Diretto NW</span>`;
        document.getElementById("kpiRotSub").textContent = `Senza tappo Grecale (Rot. ${{timing.pRot}}%)`;
      }} else {{
        document.getElementById("kpiRot").innerHTML = `<span class="text-[var(--muted-foreground)]">Non prevista</span>`;
        document.getElementById("kpiRotSub").textContent = `Regime non da rotazione`;
      }}

      // 4) CARD FINESTRA UTILE
      if (timing.pStrong >= 30) {{
        document.getElementById("kpiWin").innerHTML = `<span style="color:#059669">${{fmtDecHr(timing.tWs)}} – ${{fmtDecHr(timing.tWe)}}</span>`;
        document.getElementById("kpiWinSub").textContent = (!st.hideFuture && day.t_ws) ? `Reale: ${{day.t_ws}}–${{day.t_we}}` : `Prob. Maestrale forte ${{timing.pStrong}}%`;
      }} else if (timing.pNoRot >= 40) {{
        document.getElementById("kpiWin").innerHTML = `<span style="color:#dc2626">Solo NE</span>`;
        document.getElementById("kpiWinSub").textContent = `Vento da terra, no Maestrale`;
      }} else {{
        document.getElementById("kpiWin").innerHTML = `<span class="text-[var(--muted-foreground)]">Debole / N/D</span>`;
        document.getElementById("kpiWinSub").textContent = `Sotto soglia Maestrale forte (${{timing.pStrong}}%)`;
      }}

      // 5) CARD PROSSIMO STEP
      const nxt = getNextStepInfo(step, timing);
      document.getElementById("kpiNext").textContent = nxt.main;
      document.getElementById("kpiNextSub").textContent = nxt.sub;

      // Chart Header badges
      const nsb = document.getElementById("nowcastStateBadge");
      if (live.usedV61 && live.lullProtected) {{
        nsb.textContent = "🛡️ Unified v6.1 ML · Pausa pre-rotazione protetta";
        nsb.style.background = "rgba(245,158,11,0.16)";
        nsb.style.color = "#d97706";
      }} else if (live.usedV61 && live.sameAirmassNw) {{
        nsb.textContent = "⚡ Unified v6.1 ML · Nowcast NW→NW attivo";
        nsb.style.background = "rgba(16,185,129,0.15)";
        nsb.style.color = "#059669";
      }} else if (live.usedV61) {{
        nsb.textContent = `⚡ Unified v6.1 ML (+15m..+4h) · ${{step.short}}`;
        nsb.style.background = "rgba(124,58,237,0.14)";
        nsb.style.color = "#7c3aed";
      }} else if (live.lullProtected) {{
        nsb.textContent = "🛡️ Pausa pre-rotazione (NE→NW): rampa protetta";
        nsb.style.background = "rgba(245,158,11,0.16)";
        nsb.style.color = "#d97706";
      }} else if (live.sameAirmassNw) {{
        nsb.textContent = "🔗 Nowcast live NW→NW attivo";
        nsb.style.background = "rgba(16,185,129,0.15)";
        nsb.style.color = "#059669";
      }} else if (step.t >= 8.0) {{
        nsb.textContent = `⏱ Aggiornato live alle ${{step.short}}`;
        nsb.style.background = "var(--secondary)";
        nsb.style.color = "var(--secondary-foreground)";
      }} else {{
        nsb.textContent = "🌙 Previsione strategica pre-mattina";
        nsb.style.background = "var(--secondary)";
        nsb.style.color = "var(--secondary-foreground)";
      }}

      if (!st.hideFuture && live.pts.length >= 2) {{
        let sumE = 0, cnt = 0;
        const phs = live.pts.map(p => p.h), pms = live.pts.map(p => p.med);
        HOURS.forEach(hr => {{
          if (hr > step.t + 0.05 && hr <= phs[phs.length - 1] + 0.01) {{
            const qi = (hr - 6) * 4;
            const o = day.v15.ws[qi];
            if (o !== null && o !== undefined) {{
              sumE += Math.abs(interpArray(phs, pms, hr) - o);
              cnt++;
            }}
          }}
        }});
        document.getElementById("chartRightMeta").textContent = cnt >= 2 ? `Errore medio futuro: ±${{(sumE / cnt).toFixed(1)}} kn` : "";
      }} else {{
        document.getElementById("chartRightMeta").textContent = step.qIdx >= 0 && day.v15.ws[step.qIdx] !== null
          ? `Vada ora: ${{day.v15.ws[step.qIdx].toFixed(1)}} kn ${{degToCard(day.v15.wd[step.qIdx])}}`
          : "In attesa centraline";
      }}

      // NWP run labels
      const nwpAct = getActiveNwpSeries(day, step);
      document.getElementById("lblWrf").textContent = nwpAct.wrfTag;
      document.getElementById("lblMol").textContent = nwpAct.molTag;
      document.getElementById("lblIc").textContent  = nwpAct.icTag;

      // Hourly 3-sector direction strip
      document.getElementById("nwStrip").innerHTML = HOURS.map((hr, i) => {{
        const pnw = base.nw[i], pne = base.ne[i];
        const past = step.t >= hr;
        let dom = "Var", pct = Math.max(0, 100 - pnw - pne), bg = "transparent";
        if (pnw >= pne && pnw >= 40) {{
          dom = "NW"; pct = pnw;
          if (!past) bg = `rgba(16,185,129,${{(pnw / 100) * 0.52 + 0.08}})`;
        }} else if (pne > pnw && pne >= 40) {{
          dom = "NE"; pct = pne;
          if (!past) bg = `rgba(249,115,22,${{(pne / 100) * 0.48 + 0.08}})`;
        }}
        return `<div class="rounded-lg py-1 px-0.5 border border-[var(--border)] ${{past ? 'opacity-45' : ''}}" style="background:${{bg}}" title="${{String(hr).padStart(2,'0')}}:00 -> NW ${{pnw}}% · NE ${{pne}}%">
          <div class="text-[10px] text-[var(--muted-foreground)]">${{String(hr).padStart(2,'0')}}h</div>
          <div class="font-bold text-[11px]">${{dom}} <span class="font-normal">${{pct}}%</span></div>
        </div>`;
      }}).join("");

      // Bottom Left: 5 Live Stations Horizontal Cards
      document.getElementById("stTime").textContent = step.qIdx >= 0 ? `Dati alle ${{step.short}}` : "Sera prima";
      if (step.qIdx < 0) {{
        document.getElementById("stationCards").innerHTML = `<div class="col-span-full text-[var(--muted-foreground)] py-2">Le letture centraline ogni 15 minuti iniziano alle 06:00.</div>`;
      }} else {{
        const qi = step.qIdx;
        const stRows = [
          {{ name: "Vada (Spot)", role: day.v15.rh[qi] !== null ? `UR ${{day.v15.rh[qi]}}%` : "Costa", ws: day.v15.ws[qi], wg: day.v15.wg[qi], wd: day.v15.wd[qi] }},
          {{ name: "Gorgona", role: "Mare", ws: day.sir.gorg.ws[qi], wg: null, wd: day.sir.gorg.wd[qi] }},
          {{ name: "Volterra", role: "500 m", ws: day.sir.volt.ws[qi], wg: null, wd: day.sir.volt.wd[qi] }},
          {{ name: "Montecatini", role: "ENE", ws: day.sir.mont.ws[qi], wg: null, wd: day.sir.mont.wd[qi] }},
          {{ name: "Cecina", role: "Interno", ws: day.sir.cec.ws[qi], wg: null, wd: day.sir.cec.wd[qi] }},
        ];
        document.getElementById("stationCards").innerHTML = stRows.map(s => {{
          const col = windDirColor(s.wd);
          return `<div class="px-2.5 py-2 rounded-xl bg-[var(--background)] border border-[var(--border)] flex flex-col justify-between gap-1">
            <div class="flex items-center justify-between gap-1">
              <span class="font-semibold truncate">${{s.name}}</span>
              <span class="text-[10px] text-[var(--muted-foreground)]">${{s.role}}</span>
            </div>
            <div class="font-mono font-bold text-sm">
              ${{s.ws !== null && s.ws !== undefined ? s.ws.toFixed(1) + " kn" : "—"}} <span class="ml-0.5">${{arrowSvg(s.wd, col)}}</span>
            </div>
            <div class="text-[11px] font-mono text-[var(--muted-foreground)]">
              ${{degToCard(s.wd)}}${{s.wg !== null && s.wg !== undefined ? " · raf " + s.wg.toFixed(0) : ""}}
            </div>
          </div>`;
        }}).join("");
      }}

      // Bottom Right: Chronological Diary
      const evs = buildDiaryEvents(day, step);
      document.getElementById("diaryVerify").textContent = (!st.hideFuture && day.t_ws) ? `Reale: ${{REG_META[day.reg].name}} (${{day.t_ws}}–${{day.t_we}})` : "";
      document.getElementById("feedList").innerHTML = evs.map((e, idx) => `
        <div class="px-2.5 py-1.5 rounded-xl bg-[var(--background)] border border-[var(--border)] ${{idx === 0 ? 'ring-1 ring-[var(--primary)]' : 'opacity-85'}}">
          <div class="flex items-center gap-2">
            <span class="font-mono font-bold text-[11px] shrink-0">${{e.time}}</span>
            <span class="text-[10px] font-bold px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--secondary-foreground)] shrink-0">${{e.tag}}</span>
            <span class="text-[var(--foreground)] leading-snug">${{e.txt}}</span>
          </div>
        </div>
      `).join("");

      drawChart();
    }}

    function drawChart() {{
      const day = st.filtered[st.dayIdx];
      if (!day) return;
      const step = STEPS[st.stepIdx];
      const live = computeLiveForecast(day, step);
      const timing = computeLiveTiming(day, step);
      const nwpAct = getActiveNwpSeries(day, step);

      const cv = document.getElementById("cvMain");
      const dpr = window.devicePixelRatio || 1;
      const W = cv.parentElement.clientWidth || 900;
      const H = 420; // STRICT FIXED LOGICAL HEIGHT -> ZERO RESIZE GLITCH!
      cv.width = Math.round(W * dpr);
      cv.height = Math.round(H * dpr);
      cv.style.width = W + "px";
      cv.style.height = H + "px";
      const ctx = cv.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);

      const cs = getComputedStyle(document.documentElement);
      const fgCol = cs.getPropertyValue("--foreground").trim() || "#0f172a";
      const mutCol = cs.getPropertyValue("--muted-foreground").trim() || "#64748b";
      const isDark = !document.documentElement.classList.contains("light") && (window.matchMedia("(prefers-color-scheme: dark)").matches || fgCol.startsWith("#f") || fgCol.startsWith("rgb(2"));

      const pad = {{ l: 44, r: 18, t: 30, b: 32 }};
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const hMin = 6, hMax = 20;
      const xOf = h => pad.l + ((h - hMin) / (hMax - hMin)) * pw;

      const chkPredDir = document.getElementById("chkPredDir").checked;
      const chkPersist = document.getElementById("chkPersist").checked;
      const chkGust = document.getElementById("chkGust").checked;
      const chkAr   = document.getElementById("chkAr").checked;
      const chkWrf  = document.getElementById("chkWrf").checked;
      const chkMol  = document.getElementById("chkMol").checked;
      const chkIc   = document.getElementById("chkIc").checked;

      // Clean Y scale
      const visVals = [22];
      live.pts.forEach(p => visVals.push(p.p90));
      live.pastPts.forEach(p => visVals.push(p.p75));
      if (chkAr  && nwpAct.ar)  nwpAct.ar.forEach(v => {{ if (v !== null) visVals.push(v); }});
      if (chkWrf && nwpAct.wrf) nwpAct.wrf.forEach(v => {{ if (v !== null) visVals.push(v); }});
      if (chkMol && nwpAct.mol) nwpAct.mol.forEach(v => {{ if (v !== null) visVals.push(v); }});
      if (chkIc  && nwpAct.ic)  nwpAct.ic.forEach(v => {{ if (v !== null) visVals.push(v); }});
      for (let i = 0; i < Q_MINS.length; i++) {{
        if (!st.hideFuture || i <= step.qIdx) {{
          if (day.v15.ws[i] !== null) visVals.push(day.v15.ws[i]);
          if (chkGust && day.v15.wg[i] !== null) visVals.push(day.v15.wg[i]);
        }}
      }}
      const yMax = Math.min(38, Math.max(24, Math.ceil((Math.max(...visVals) + 3) / 5) * 5));
      const yOf = v => pad.t + ph * (1 - Math.max(0, v) / yMax);

      // 1) PREDICTED USEFUL WINDOW SHADED ZONE (green vertical ribbon when P(Forte+Rot) >= 30%)
      if (timing.pStrong >= 30 && timing.tWs < timing.tWe) {{
        const xW1 = xOf(Math.max(hMin, timing.tWs));
        const xW2 = xOf(Math.min(hMax, timing.tWe));
        ctx.fillStyle = isDark ? "rgba(16,185,129,0.09)" : "rgba(16,185,129,0.075)";
        ctx.fillRect(xW1, pad.t, xW2 - xW1, ph);
        // Top highlight bar + crisp label
        ctx.fillStyle = "rgba(16,185,129,0.55)";
        ctx.fillRect(xW1, pad.t, xW2 - xW1, 3.5);
        if (xW2 - xW1 > 95) {{
          ctx.fillStyle = "#059669";
          ctx.font = "bold 11px system-ui, sans-serif";
          ctx.fillText(`FINESTRA ${{fmtDecHr(timing.tWs)}}–${{fmtDecHr(timing.tWe)}}`, xW1 + 6, pad.t + 16);
        }}
      }}

      // 2) Subtle PAST zone shading (left of ADESSO)
      const nowH = Math.max(hMin, Math.min(hMax, step.t));
      if (step.t >= hMin) {{
        const xNow = xOf(nowH);
        ctx.fillStyle = isDark ? "rgba(148,163,184,0.06)" : "rgba(15,23,42,0.03)";
        ctx.fillRect(pad.l, pad.t, xNow - pad.l, ph);
      }}

      // 3) Grid lines & thresholds
      ctx.strokeStyle = isDark ? "rgba(148,163,184,0.16)" : "rgba(100,116,139,0.18)";
      ctx.fillStyle = mutCol;
      ctx.font = "11px monospace";
      for (let y = 0; y <= yMax; y += 5) {{
        const py = yOf(y);
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
        ctx.fillText(y + " kn", 4, py + 4);
      }}
      [[12, "rgba(148,163,184,0.55)"], [15, "rgba(245,158,11,0.65)"]].forEach(([thr, col]) => {{
        const py = yOf(thr);
        ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = col;
        ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
        ctx.restore();
      }});
      for (let hr = 6; hr <= 20; hr += 1) {{
        if (W < 540 && hr % 2 !== 0) continue;
        const px = xOf(hr);
        ctx.fillText(String(hr).padStart(2, "0") + "h", px - 10, H - 9);
      }}

      // Helper for bands
      const drawBandPts = (arrPts, loK, hiK, fill) => {{
        if (arrPts.length < 2) return;
        ctx.beginPath();
        arrPts.forEach((p, i) => i === 0 ? ctx.moveTo(xOf(p.h), yOf(p[hiK])) : ctx.lineTo(xOf(p.h), yOf(p[hiK])));
        for (let i = arrPts.length - 1; i >= 0; i--) ctx.lineTo(xOf(arrPts[i].h), yOf(arrPts[i][loK]));
        ctx.closePath(); ctx.fillStyle = fill; ctx.fill();
      }};

      // 4) Forecast confidence bands (full day: lighter past + vivid live future)
      if (live.pastPts.length >= 2) drawBandPts(live.pastPts, "p25", "p75", "rgba(124,58,237,0.10)");
      if (live.pts.length >= 2) {{
        drawBandPts(live.pts, "p10", "p90", "rgba(124,58,237,0.12)");
        drawBandPts(live.pts, "p25", "p75", "rgba(124,58,237,0.25)");
      }}

      // 5) Optional Raw NWP lines
      const drawHourlyNwp = (arr, col, dash) => {{
        if (!arr) return;
        const pts = [];
        HOURS.forEach((hr, i) => {{ if (arr[i] !== null && arr[i] !== undefined) pts.push({{ h: hr, v: arr[i] }}); }});
        if (!pts.length) return;
        ctx.save(); ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2.0; ctx.setLineDash(dash);
        if (pts.length >= 2) {{
          ctx.beginPath();
          pts.forEach((p, i) => i === 0 ? ctx.moveTo(xOf(p.h), yOf(p.v)) : ctx.lineTo(xOf(p.h), yOf(p.v)));
          ctx.stroke();
        }}
        ctx.setLineDash([]);
        const rDot = pts.length <= 8 ? 3.2 : 2.1;
        pts.forEach(p => {{ ctx.beginPath(); ctx.arc(xOf(p.h), yOf(p.v), rDot, 0, Math.PI * 2); ctx.fill(); }});
        ctx.restore();
      }};
      if (chkIc)  drawHourlyNwp(nwpAct.ic,  "#64748b", [2, 3]);
      if (chkMol) drawHourlyNwp(nwpAct.mol, "#d97706", [4, 3]);
      if (chkWrf) drawHourlyNwp(nwpAct.wrf, "#059669", [5, 3]);
      if (chkAr)  drawHourlyNwp(nwpAct.ar,  "#0284c7", [6, 3]);

      // 6) Forecast median curves (past dashed violet + optional old persistence + future solid bold violet)
      if (live.pastPts.length >= 2) {{
        ctx.save(); ctx.strokeStyle = "rgba(124,58,237,0.58)"; ctx.lineWidth = 2.2; ctx.setLineDash([5, 3]);
        ctx.beginPath();
        live.pastPts.forEach((p, i) => i === 0 ? ctx.moveTo(xOf(p.h), yOf(p.med)) : ctx.lineTo(xOf(p.h), yOf(p.med)));
        ctx.stroke(); ctx.restore();
      }}
      if (chkPersist && live.ptsPersist && live.ptsPersist.length >= 2) {{
        ctx.save(); ctx.strokeStyle = "#db2777"; ctx.lineWidth = 2.0; ctx.setLineDash([5, 4]); ctx.globalAlpha = 0.85;
        ctx.beginPath();
        live.ptsPersist.forEach((p, i) => i === 0 ? ctx.moveTo(xOf(p.h), yOf(p.med)) : ctx.lineTo(xOf(p.h), yOf(p.med)));
        ctx.stroke(); ctx.restore();
      }}
      if (live.pts.length >= 2) {{
        ctx.save(); ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 3.2;
        ctx.beginPath();
        live.pts.forEach((p, i) => i === 0 ? ctx.moveTo(xOf(p.h), yOf(p.med)) : ctx.lineTo(xOf(p.h), yOf(p.med)));
        ctx.stroke(); ctx.restore();
      }}

      // Helper: crisp directional wind arrow
      const drawWindArrow = (cx, cy, deg, col, sz, alpha, isNow, ringCol) => {{
        if (deg === null || deg === undefined) return;
        const rad = ((deg + 90) * Math.PI) / 180;
        ctx.save(); ctx.globalAlpha = alpha; ctx.translate(cx, cy);
        ctx.beginPath(); ctx.arc(0, 0, isNow ? sz + 2.8 : sz + 1.5, 0, Math.PI * 2);
        ctx.fillStyle = isDark ? "rgba(15,23,42,0.88)" : "rgba(255,255,255,0.94)";
        ctx.fill();
        if (isNow || ringCol) {{
          ctx.strokeStyle = ringCol || "#7c3aed"; ctx.lineWidth = isNow ? 2.0 : 1.5; ctx.stroke();
        }}
        ctx.rotate(rad); ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = isNow ? 2.3 : 1.9; ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(-sz * 0.72, 0); ctx.lineTo(sz * 0.42, 0); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(sz * 0.92, 0); ctx.lineTo(sz * 0.12, -sz * 0.50); ctx.lineTo(sz * 0.12, sz * 0.50); ctx.closePath(); ctx.fill();
        ctx.restore();
      }};

      // Helper: rounded pill label on canvas
      const drawPill = (cx, cy, text, bg, fg) => {{
        ctx.save();
        ctx.font = "bold 11px monospace";
        const tw = ctx.measureText(text).width;
        const bw = tw + 12, bh = 20;
        const bx = Math.min(W - pad.r - bw - 2, Math.max(pad.l + 2, cx - bw / 2));
        const by = Math.max(4, Math.min(H - pad.b - bh - 2, cy - bh / 2));
        ctx.fillStyle = bg;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, 6); else ctx.rect(bx, by, bw, bh);
        ctx.fill();
        ctx.fillStyle = fg;
        ctx.fillText(text, bx + 6, by + 13.5);
        ctx.restore();
      }};

      // 7) Predicted directional arrows along purple curve (every 2h in future, interpolated)
      if (chkPredDir && live.pts.length >= 2) {{
        const phs = live.pts.map(p => p.h), pms = live.pts.map(p => p.med);
        HOURS.forEach((hr, idxH) => {{
          if (hr % 2 !== 0 || hr <= step.t + 0.35 || hr > phs[phs.length - 1] + 0.01) return;
          const mHr = interpArray(phs, pms, hr);
          const pnw = live.base.nw[idxH], pne = live.base.ne[idxH];
          if (pnw >= pne && pnw >= 45) drawWindArrow(xOf(hr), yOf(mHr), 315, "#10b981", 6.5, 0.95, false, "#7c3aed");
          else if (pne > pnw && pne >= 45) drawWindArrow(xOf(hr), yOf(mHr), 55, "#f97316", 6.5, 0.95, false, "#7c3aed");
        }});
      }}

      // 8) ROTATION TIMING VERTICAL PIN + PILL (when rotation is expected/delayed/occurred!)
      if (timing.rotStatus !== "none" && timing.tRot >= 8.0 && timing.tRot <= 19.5) {{
        const xRot = xOf(timing.tRot);
        const rCol = timing.rotStatus === "rotated" ? "#059669" : (timing.rotStatus === "delayed" ? "#d97706" : "#9333ea");
        ctx.save(); ctx.strokeStyle = rCol; ctx.lineWidth = 2.0; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(xRot, pad.t); ctx.lineTo(xRot, H - pad.b); ctx.stroke();
        ctx.restore();
        const rLb = timing.rotStatus === "rotated" ? `✓ ROT ${{fmtDecHr(timing.tRot)}}` : (timing.rotStatus === "delayed" ? `⏳ ROT ≥${{fmtDecHr(timing.tRot)}}` : `🔄 ROT ~${{fmtDecHr(timing.tRot)}}`);
        drawPill(xRot, H - pad.b - 14, rLb, rCol, "#ffffff");
      }}

      // 9) PREDICTED PEAK CALLOUT BADGE directly on forecast curve!
      if (live.peak && live.peak.med >= 8.0) {{
        const xPk = xOf(live.peak.h);
        const yPk = yOf(live.peak.med);
        ctx.save();
        ctx.beginPath(); ctx.arc(xPk, yPk, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = "#7c3aed"; ctx.fill();
        ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.0; ctx.stroke();
        ctx.restore();
        const pkLb = `▲ PICCO ${{live.peak.p25.toFixed(0)}}–${{live.peak.p75.toFixed(0)}} kn (${{String(Math.round(live.peak.h)).padStart(2,'0')}}h)`;
        const labelY = Math.max(pad.t + 16, yPk - 22);
        drawPill(xPk, labelY, pkLb, "#7c3aed", "#ffffff");
      }}

      // 10) Observed gusts (optional)
      if (chkGust) {{
        ctx.save(); ctx.strokeStyle = isDark ? "rgba(241,245,249,0.40)" : "rgba(15,23,42,0.32)"; ctx.lineWidth = 1.3; ctx.setLineDash([2, 2]);
        ctx.beginPath();
        let stG = false;
        for (let i = 0; i < Q_MINS.length; i++) {{
          if (st.hideFuture && i > step.qIdx) break;
          const v = day.v15.wg[i];
          if (v === null) {{ stG = false; continue; }}
          const x = xOf(Q_MINS[i] / 60), y = yOf(v);
          if (!stG) {{ ctx.moveTo(x, y); stG = true; }} else ctx.lineTo(x, y);
        }}
        ctx.stroke(); ctx.restore();
      }}

      // 11) Actual Vada future (dashed) & past (solid) curves
      if (!st.hideFuture) {{
        ctx.save(); ctx.strokeStyle = fgCol; ctx.lineWidth = 2.3; ctx.setLineDash([6, 4]); ctx.globalAlpha = 0.88;
        ctx.beginPath();
        let stF = false;
        for (let i = Math.max(0, step.qIdx); i < Q_MINS.length; i++) {{
          const v = day.v15.ws[i];
          if (v === null) {{ stF = false; continue; }}
          const x = xOf(Q_MINS[i] / 60), y = yOf(v);
          if (!stF) {{ ctx.moveTo(x, y); stF = true; }} else ctx.lineTo(x, y);
        }}
        ctx.stroke(); ctx.restore();
      }}
      if (step.qIdx >= 0) {{
        ctx.save(); ctx.strokeStyle = fgCol; ctx.lineWidth = 2.8;
        ctx.beginPath();
        let stP = false;
        for (let i = 0; i <= step.qIdx; i++) {{
          const v = day.v15.ws[i];
          if (v === null) {{ stP = false; continue; }}
          const x = xOf(Q_MINS[i] / 60), y = yOf(v);
          if (!stP) {{ ctx.moveTo(x, y); stP = true; }} else ctx.lineTo(x, y);
        }}
        ctx.stroke(); ctx.restore();
      }}

      // 12) Real directional wind arrows every 30 min (past + visible future)
      const maxArrowIdx = st.hideFuture ? step.qIdx : (Q_MINS.length - 1);
      for (let i = 0; i <= maxArrowIdx; i++) {{
        const v = day.v15.ws[i], wd = day.v15.wd[i];
        if (v === null || v === undefined) continue;
        const isNowPt = (i === step.qIdx);
        if (i % 2 === 0 || isNowPt) {{
          drawWindArrow(xOf(Q_MINS[i] / 60), yOf(v), wd, windDirColor(wd), isNowPt ? 8.5 : 6.4, i > step.qIdx ? 0.82 : 1.0, isNowPt, null);
        }}
      }}

      // 13) Vertical ADESSO line + top pill
      if (step.qIdx >= 0) {{
        const xNow = xOf(nowH);
        ctx.save(); ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 2.0; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(xNow, pad.t); ctx.lineTo(xNow, H - pad.b); ctx.stroke();
        ctx.restore();
        drawPill(xNow, 13, "ADESSO " + step.short, "#0f172a", "#ffffff");
      }} else {{
        drawPill(pad.l + 90, 13, "SERA PRIMA · 22:00", "#0f172a", "#ffffff");
      }}

      // Hover crosshair
      if (st.hoverX !== null) {{
        const px = xOf(st.hoverX);
        ctx.save(); ctx.strokeStyle = "rgba(124,58,237,0.45)"; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, H - pad.b); ctx.stroke();
        ctx.restore();
      }}
    }}

    // Hover tooltip
    const cv = document.getElementById("cvMain");
    cv.addEventListener("mousemove", e => {{
      const day = st.filtered[st.dayIdx];
      if (!day) return;
      const step = STEPS[st.stepIdx];
      const live = computeLiveForecast(day, step);
      const nwpAct = getActiveNwpSeries(day, step);
      const rect = cv.getBoundingClientRect();
      const padL = 44, padR = 18;
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / (rect.width - padL - padR)));
      const qIdx = Math.round(frac * (Q_MINS.length - 1));
      const hr = Q_MINS[qIdx] / 60;
      st.hoverX = hr;

      const hh = String(Math.floor(Q_MINS[qIdx] / 60)).padStart(2, "0");
      const mm = String(Q_MINS[qIdx] % 60).padStart(2, "0");
      const isPast = qIdx <= step.qIdx;
      const showReal = isPast || !st.hideFuture;
      let html = `<div class="font-bold mb-0.5">${{hh}}:${{mm}} sol. <span class="font-normal text-[var(--muted-foreground)]">${{isPast ? "(passato)" : "(futuro)"}}</span></div>`;

      if (showReal) {{
        const ws = day.v15.ws[qIdx], wg = day.v15.wg[qIdx], wd = day.v15.wd[qIdx];
        html += `<div>Vada reale: <b>${{ws !== null ? ws.toFixed(1) + " kn" : "—"}}</b> ${{degToCard(wd)}}${{wd !== null ? " (" + wd + "°)" : ""}}${{wg !== null ? " · raf " + wg.toFixed(0) : ""}}</div>`;
      }}
      const pnwH = hr >= 8.0 ? Math.round(interpArray(HOURS, live.base.nw, hr)) : null;
      const pneH = hr >= 8.0 ? Math.round(interpArray(HOURS, live.base.ne, hr)) : null;
      const dirPredTxt = pnwH !== null ? (pnwH >= pneH && pnwH >= 40 ? ` · NW ${{pnwH}}%` : (pneH > pnwH && pneH >= 40 ? ` · NE ${{pneH}}%` : ` · Var`)) : "";

      if (!isPast && live.pts.length >= 2 && hr >= live.pts[0].h - 0.05) {{
        const phs = live.pts.map(p => p.h);
        const pm  = interpArray(phs, live.pts.map(p => p.med), hr);
        const p25 = interpArray(phs, live.pts.map(p => p.p25), hr);
        const p75 = interpArray(phs, live.pts.map(p => p.p75), hr);
        const pLbl = live.usedV61 ? "Unified v6.1" : "Previsto";
        html += `<div style="color:#7c3aed">${{pLbl}}: <b>${{pm.toFixed(1)}} kn</b> [${{p25.toFixed(0)}}–${{p75.toFixed(0)}}]${{dirPredTxt}}</div>`;
        if (document.getElementById("chkPersist").checked && live.ptsPersist && live.ptsPersist.length >= 2) {{
          const pmOld = interpArray(live.ptsPersist.map(p => p.h), live.ptsPersist.map(p => p.med), hr);
          html += `<div style="color:#db2777">Vecchia persist.: <b>${{pmOld.toFixed(1)}} kn</b></div>`;
        }}
      }} else if (isPast && live.pastPts.length >= 2 && hr >= 8.0) {{
        const phs = live.pastPts.map(p => p.h);
        const pm  = interpArray(phs, live.pastPts.map(p => p.med), hr);
        const p25 = interpArray(phs, live.pastPts.map(p => p.p25), hr);
        const p75 = interpArray(phs, live.pastPts.map(p => p.p75), hr);
        html += `<div style="color:#7c3aed">Previsto (mod.): <b>${{pm.toFixed(1)}} kn</b> [${{p25.toFixed(0)}}–${{p75.toFixed(0)}}]${{dirPredTxt}}</div>`;
      }}
      const nwpParts = [];
      if (document.getElementById("chkAr").checked) {{ const v = interpSparseHourly(nwpAct.ar, hr); if (v !== null) nwpParts.push(`<span style="color:#0284c7">AR:${{v.toFixed(1)}}</span>`); }}
      if (document.getElementById("chkWrf").checked) {{ const v = interpSparseHourly(nwpAct.wrf, hr); if (v !== null) nwpParts.push(`<span style="color:#059669">WRF:${{v.toFixed(1)}}</span>`); }}
      if (document.getElementById("chkMol").checked) {{ const v = interpSparseHourly(nwpAct.mol, hr); if (v !== null) nwpParts.push(`<span style="color:#d97706">MOL:${{v.toFixed(1)}}</span>`); }}
      if (document.getElementById("chkIc").checked) {{ const v = interpSparseHourly(nwpAct.ic, hr); if (v !== null) nwpParts.push(`IC:${{v.toFixed(1)}}`); }}
      if (nwpParts.length) html += `<div class="mt-0.5 text-[11px]">${{nwpParts.join(" · ")}} kn</div>`;

      const tip = document.getElementById("tip");
      tip.innerHTML = html;
      tip.classList.remove("hidden");
      drawChart();
    }});
    cv.addEventListener("mouseleave", () => {{
      st.hoverX = null;
      document.getElementById("tip").classList.add("hidden");
      drawChart();
    }});

    // Bind ALL controls via native addEventListener (100% CSP/sandbox safe!)
    document.getElementById("btnSpoiler").addEventListener("click", toggleSpoiler);
    document.getElementById("btnPrevDay").addEventListener("click", () => stepDay(-1));
    document.getElementById("btnNextDay").addEventListener("click", () => stepDay(1));
    document.getElementById("btnPlay").addEventListener("click", togglePlay);
    document.getElementById("btnPrevStep").addEventListener("click", () => stepTime(-1));
    document.getElementById("btnNextStep").addEventListener("click", () => stepTime(1));
    document.querySelectorAll(".jump-btn").forEach(btn => {{
      btn.addEventListener("click", () => jumpTime(Number(btn.dataset.jump)));
    }});
    ["chkPredDir", "chkPersist", "chkGust", "chkAr", "chkWrf", "chkMol", "chkIc"].forEach(id => {{
      document.getElementById(id).addEventListener("change", drawChart);
    }});
    document.getElementById("fltGroup").addEventListener("change", applyGroupFilter);
    document.getElementById("selDay").addEventListener("change", e => {{ stopPlay(); st.dayIdx = Number(e.target.value); render(); }});
    document.getElementById("timeSlider").addEventListener("input", e => {{ stopPlay(); st.stepIdx = Number(e.target.value); render(); }});
    window.addEventListener("keydown", e => {{
      if (e.key === "ArrowLeft") stepTime(-1);
      if (e.key === "ArrowRight") stepTime(1);
      if (e.key === " ") {{ e.preventDefault(); togglePlay(); }}
    }});
    window.addEventListener("resize", drawChart);
    window.addEventListener("themechange", drawChart);
    applyGroupFilter();
  </script>
</body>
</html>'''


if __name__ == "__main__":
    main()

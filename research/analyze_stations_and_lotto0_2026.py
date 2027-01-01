import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OBS_DIR  = os.path.join(DATA_DIR, "meteohub_obs")
OUT_DIR  = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)


def safe_auc(y_bin, scores):
    df = pd.DataFrame({"y": y_bin, "s": scores}).dropna()
    if df["y"].nunique() < 2 or len(df) < 8:
        return np.nan, ""
    pos = df[df["y"] == 1]["s"].values
    neg = df[df["y"] == 0]["s"].values
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    auc = float(u / (len(pos) * len(neg)))
    if auc < 0.5:
        return 1.0 - auc, "↓"
    return auc, "↑"


def wind_components(ws, wd):
    r = np.deg2rad(wd)
    # u, v meteorological (blowing toward); also projection along WNW (300 deg) and ENE (60 deg)
    nw300 = ws * np.cos(np.deg2rad(wd - 300.0))
    ene60 = ws * np.cos(np.deg2rad(wd - 60.0))
    return nw300, ene60


def load_obs_all():
    sir_files = [
        os.path.join(OBS_DIR, "obs_sir_2026_p1.parquet"),
        os.path.join(OBS_DIR, "obs_sir_2026_p2.parquet"),
    ]
    sirs = [pd.read_parquet(p) for p in sir_files if os.path.exists(p)]
    sir = pd.concat(sirs, ignore_index=True) if sirs else pd.DataFrame()
    mnw_p = os.path.join(OBS_DIR, "obs_mnw_2026.parquet")
    mnw = pd.read_parquet(mnw_p) if os.path.exists(mnw_p) else pd.DataFrame()

    for df in (sir, mnw):
        if not df.empty:
            df["dt_solare"] = pd.to_datetime(df["dt_solare"])
            df["date"] = df["dt_solare"].dt.strftime("%Y-%m-%d")
            df["hour"] = df["dt_solare"].dt.hour + df["dt_solare"].dt.minute / 60.0
    return sir, mnw


def extract_station_features(sir: pd.DataFrame, mnw: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    # Key physical SIR stations verified in obs_sir_2026
    SIR_ST = {
        "gorgona":    "Gorgona",
        "capraia":    "Capraia",
        "cecina":     "Cecina",
        "castellina": "Castellina Marittima Pluvio",
        "santermo":   "Santermo",
        "montecat":   "Montecatini Val di Cecina",
        "volterra":   "Volterra",
        "quercia":    "Quercianella",
        "svincenzo":  "S. Vincenzo",
        "gabbro":     "Gabbro",
        "populonia":  "Populonia",
        "pontegin":   "Ponteginori",
        "castelnuov": "Castelnuovo Val di Cecina",
    }
    MNW_ST = {
        "rosignano": "tsc275",
        "calignaia": "tsc265",
        "ponsacco":  "tsc026",
        "vada_mnw":  "tsc004",
        "piombino":  "tsc228",
        "valdera_r1":"tsc760",
        "valdera_r2":"tsc266",
        "valdera_r3":"tsc218",
    }

    sir_sub = sir[sir["station"].isin(SIR_ST.values())].copy() if not sir.empty else pd.DataFrame()
    mnw_sub = mnw[mnw["station"].isin(MNW_ST.values())].copy() if not mnw.empty else pd.DataFrame()

    # Pre-group by (station, date) for fast lookup
    sir_grp = {k: g for k, g in sir_sub.groupby(["station", "date"])} if not sir_sub.empty else {}
    mnw_grp = {k: g for k, g in mnw_sub.groupby(["station", "date"])} if not mnw_sub.empty else {}

    def get_val(grp, st_name, d, col, h0, h1, agg="mean"):
        g = grp.get((st_name, d))
        if g is None or col not in g.columns:
            return np.nan
        s = g[(g["hour"] >= h0) & (g["hour"] <= h1)][col].dropna()
        if not len(s):
            return np.nan
        return float(s.max() if agg == "max" else s.mean())

    def get_wind_proj(grp, st_name, d, h0, h1):
        g = grp.get((st_name, d))
        if g is None or "ws_kn" not in g.columns or "wd_deg" not in g.columns:
            return np.nan, np.nan, np.nan
        sub = g[(g["hour"] >= h0) & (g["hour"] <= h1)].dropna(subset=["ws_kn", "wd_deg"])
        if not len(sub):
            return np.nan, np.nan, np.nan
        nw, ene = wind_components(sub["ws_kn"].values, sub["wd_deg"].values)
        return float(sub["ws_kn"].mean()), float(np.mean(nw)), float(np.mean(ene))

    rows = []
    for d in dates:
        rec = {"date": d}

        # 1. Offshore & Hilltop SIR wind at 06-08h (t0 morning) and 08-10h (pre-rotation)
        for tag in ["gorgona", "capraia", "castellina", "santermo", "gabbro", "volterra", "quercia", "cecina", "montecat"]:
            st = SIR_ST[tag]
            ws07, nw07, ene07 = get_wind_proj(sir_grp, st, d, 6.0, 8.0)
            ws09, nw09, ene09 = get_wind_proj(sir_grp, st, d, 8.0, 10.0)
            rec[f"sir_{tag}_ws_07"]  = ws07
            rec[f"sir_{tag}_nw_07"]  = nw07
            rec[f"sir_{tag}_ene_07"] = ene07
            rec[f"sir_{tag}_ws_09"]  = ws09
            rec[f"sir_{tag}_nw_09"]  = nw09
            rec[f"sir_{tag}_ene_09"] = ene09

        # 2. Real observed Temperatures & Land-Sea / Elevation thermal gradients!
        t_gorg_07  = get_val(sir_grp, SIR_ST["gorgona"],    d, "temp_c", 6.0, 8.0)
        t_gorg_11  = get_val(sir_grp, SIR_ST["gorgona"],    d, "temp_c", 10.5, 12.0)
        t_cec_07   = get_val(sir_grp, SIR_ST["cecina"],     d, "temp_c", 6.0, 8.0)
        t_cec_11   = get_val(sir_grp, SIR_ST["cecina"],     d, "temp_c", 10.5, 12.0)
        t_cec_14   = get_val(sir_grp, SIR_ST["cecina"],     d, "temp_c", 13.0, 15.0)
        t_cast_07  = get_val(sir_grp, SIR_ST["castellina"], d, "temp_c", 6.0, 8.0)
        t_volt_07  = get_val(sir_grp, SIR_ST["volterra"],   d, "temp_c", 6.0, 8.0)
        t_volt_11  = get_val(sir_grp, SIR_ST["volterra"],   d, "temp_c", 10.5, 12.0)
        t_pg_11    = get_val(sir_grp, SIR_ST["pontegin"],   d, "temp_c", 10.5, 12.0)
        t_pg_14    = get_val(sir_grp, SIR_ST["pontegin"],   d, "temp_c", 13.0, 15.0)
        t_pons_11  = get_val(mnw_grp, MNW_ST["ponsacco"],   d, "temp_c", 10.0, 12.0)
        t_pons_14  = get_val(mnw_grp, MNW_ST["ponsacco"],   d, "temp_c", 13.0, 15.0)
        t_ros_07   = get_val(mnw_grp, MNW_ST["rosignano"],  d, "temp_c", 6.0, 8.0)
        t_ros_11   = get_val(mnw_grp, MNW_ST["rosignano"],  d, "temp_c", 10.0, 12.0)
        t_ros_14   = get_val(mnw_grp, MNW_ST["rosignano"],  d, "temp_c", 13.0, 15.0)

        rec["sir_t_cecina_07"]       = t_cec_07
        rec["sir_t_cecina_11"]       = t_cec_11
        rec["sir_dt_cecina_07_11"]   = t_cec_11 - t_cec_07
        rec["sir_dt_cecina_07_14"]   = t_cec_14 - t_cec_07
        rec["sir_dt_inland_sea_11"]  = t_pg_11 - t_gorg_11       # Ponteginori (valley) - Gorgona (sea)
        rec["sir_dt_inland_coast_11"]= t_pg_11 - t_cec_11        # Ponteginori - Cecina
        rec["sir_dt_inland_coast_14"]= t_pg_14 - t_cec_14
        rec["sir_inv_volt_cec_07"]   = t_volt_07 - t_cec_07      # Volterra (500m) - Cecina (15m) morning inversion!
        rec["sir_inv_cast_cec_07"]   = t_cast_07 - t_cec_07      # Castellina (370m) - Cecina (15m) morning inversion!
        rec["mnw_dt_pons_ros_11"]    = t_pons_11 - t_ros_11      # Ponsacco (Valdera) - Rosignano (costa)
        rec["mnw_dt_pons_ros_14"]    = t_pons_14 - t_ros_14
        rec["mnw_dt_ros_07_14"]      = t_ros_14 - t_ros_07

        # 3. Real observed RH at hills / coast / offshore (morning & 10-12h!)
        for tag in ["gorgona", "cecina", "castellina", "santermo", "volterra", "quercia"]:
            st = SIR_ST[tag]
            rec[f"sir_{tag}_rh_07"] = get_val(sir_grp, st, d, "rh_pct", 6.0, 8.0)
            rec[f"sir_{tag}_rh_10"] = get_val(sir_grp, st, d, "rh_pct", 9.0, 11.0)
        rec["mnw_rosignano_rh_10"] = get_val(mnw_grp, MNW_ST["rosignano"], d, "rh_pct", 9.0, 11.0)
        rec["mnw_ponsacco_rh_10"]  = get_val(mnw_grp, MNW_ST["ponsacco"],  d, "rh_pct", 9.0, 11.0)

        # 4. Real observed Pressure gradients (Gorgona vs Cecina vs S. Vincenzo vs Castelnuovo!)
        p_gorg_09 = get_val(sir_grp, SIR_ST["gorgona"],    d, "press_hpa", 8.0, 10.0)
        p_cec_09  = get_val(sir_grp, SIR_ST["cecina"],     d, "press_hpa", 8.0, 10.0)
        p_sv_09   = get_val(sir_grp, SIR_ST["svincenzo"],  d, "press_hpa", 8.0, 10.0)
        p_cn_09   = get_val(sir_grp, SIR_ST["castelnuov"], d, "press_hpa", 8.0, 10.0)
        p_gorg_06 = get_val(sir_grp, SIR_ST["gorgona"],    d, "press_hpa", 5.0, 7.0)
        p_cec_06  = get_val(sir_grp, SIR_ST["cecina"],     d, "press_hpa", 5.0, 7.0)
        rec["sir_dp_gorg_cec_09"] = p_gorg_09 - p_cec_09          # Offshore - Coast baric dipole!
        rec["sir_dp_cec_sv_09"]   = p_cec_09 - p_sv_09            # North - South coastal gradient!
        rec["sir_dp_gorg_06_09"]  = p_gorg_09 - p_gorg_06
        rec["sir_dp_cec_06_09"]   = p_cec_09 - p_cec_06

        # 5. Real observed Inland Solar Radiation (MNW Valdera stations!)
        r_am_vals = [get_val(mnw_grp, MNW_ST[k], d, "rad_wm2", 7.0, 12.0) for k in ["valdera_r1", "valdera_r2", "valdera_r3"]]
        r_am_vals = [v for v in r_am_vals if pd.notna(v)]
        rec["mnw_inland_rad_am"] = float(np.mean(r_am_vals)) if r_am_vals else np.nan

        # 6. MNW Calignaia (15 km NNW) & Piombino (46 km S) morning wind
        for tag in ["rosignano", "calignaia", "ponsacco", "piombino"]:
            ws09, nw09, ene09 = get_wind_proj(mnw_grp, MNW_ST[tag], d, 8.0, 10.0)
            rec[f"mnw_{tag}_ws_09"]  = ws09
            rec[f"mnw_{tag}_ene_09"] = ene09
            rec[f"mnw_{tag}_nw_09"]  = nw09

        rows.append(rec)

    return pd.DataFrame(rows)


def main():
    db26 = pd.read_csv(os.path.join(DATA_DIR, "vada_lamma_regimes_db_2026.csv"))
    lot0 = pd.read_parquet(os.path.join(DATA_DIR, "vada_lotto0_local_2026.parquet"))
    enr  = pd.read_parquet(os.path.join(DATA_DIR, "vada_regimes_2026_enriched.parquet"))
    sir, mnw = load_obs_all()
    print(f"Loaded SIR rows={len(sir)} ({sir['date'].nunique() if not sir.empty else 0} days) | MNW rows={len(mnw)} ({mnw['date'].nunique() if not mnw.empty else 0} days)", flush=True)

    st_df = extract_station_features(sir, mnw, db26["date"].tolist())
    out_st = os.path.join(DATA_DIR, "vada_lotto1_stations_2026.parquet")
    st_df.to_parquet(out_st, index=False)
    print(f"Saved {out_st} ({len(st_df)} rows, {len(st_df.columns)} cols)", flush=True)

    # Merge Lotto 0 + Lotto 1 + enriched 2026
    m = db26[["date", "regime", "t_rotazione", "t_win_start", "t_win_end"]].merge(
        lot0.drop(columns=["regime"]), on="date", how="left"
    ).merge(st_df, on="date", how="left")

    # Add existing key ICON-ASSIM 07h features from enriched
    assim_cols = [c for c in enr.columns if any(k in c for k in ["ml07", "as07", "as13", "300", "925", "gorg", "inv", "dT_ls", "pk_WRF15", "pk_AR25", "pk_ICON"])]
    m = m.merge(enr[["date"] + [c for c in assim_cols if c not in m.columns]], on="date", how="left")

    st_cols = [c for c in st_df.columns if c != "date"]
    all_cols = [c for c in m.columns if c not in ("date", "regime", "t_rotazione", "t_win_start", "t_win_end")]

    for title, pos_set, neg_set in [
        ("ROTAZIONE vs FORTE (n=8 vs 32)", {"maestrale_rotazione"}, {"maestrale_forte"}),
        ("FORTE+ROT vs DEBOLE (n=40 vs 81)", {"maestrale_rotazione", "maestrale_forte"}, {"maestrale_debole"}),
        ("MAESTRALE vs ALTRI (n=121 vs 78)", {"maestrale_rotazione", "maestrale_forte", "maestrale_debole"}, {"altri_regimi"}),
    ]:
        sub = m[m["regime"].isin(pos_set | neg_set)].copy()
        y = sub["regime"].isin(pos_set).astype(int).values
        print(f"\n================ {title} ================")
        # Top SIR/MNW station features ONLY
        sc_st = []
        for c in st_cols:
            auc, dirc = safe_auc(y, sub[c].values)
            if pd.notna(auc):
                sc_st.append((auc, dirc, c, sub[y==1][c].median(), sub[y==0][c].median(), int(sub[c].notna().sum())))
        sc_st.sort(reverse=True)
        print("  Top 10 REAL STATION (SIR + MNW) features:")
        for auc, dirc, c, m1, m0, nn in sc_st[:10]:
            print(f"    AUC={auc:.3f} ({dirc}) | {c:26s} | pos={m1:7.2f} vs neg={m0:7.2f} (n={nn})")

        # Top OVERALL features (Vada + SIR + MNW + ICON-ASSIM + NWP)
        sc_all = []
        for c in all_cols:
            auc, dirc = safe_auc(y, sub[c].values)
            if pd.notna(auc):
                sc_all.append((auc, dirc, c, sub[y==1][c].median(), sub[y==0][c].median(), int(sub[c].notna().sum())))
        sc_all.sort(reverse=True)
        print("  Top 10 OVERALL (All sources combined):")
        for auc, dirc, c, m1, m0, nn in sc_all[:10]:
            print(f"    AUC={auc:.3f} ({dirc}) | {c:26s} | pos={m1:7.2f} vs neg={m0:7.2f} (n={nn})")

    # Save combined master table
    m.to_parquet(os.path.join(DATA_DIR, "vada_master_2026_l0_l1.parquet"), index=False)


if __name__ == "__main__":
    main()

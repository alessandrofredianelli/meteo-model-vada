import os
import glob
import warnings
import numpy as np
import pandas as pd
from scipy import stats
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


def uv_to_ws_wd(u, v):
    ws = np.hypot(u, v) * MS_TO_KN
    wd = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return ws, wd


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


def load_nwp_full():
    files = sorted(glob.glob(os.path.join(NWP_DIR, "*.parquet")))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        try:
            dfs.append(pd.read_parquet(f))
        except Exception as e:
            print(f"  [WARN] skip {f}: {e}")
    df = pd.concat(dfs, ignore_index=True)
    df["dt_solare"] = pd.to_datetime(df["dt_solare"])
    df["date"] = df["dt_solare"].dt.strftime("%Y-%m-%d")
    df["hour"] = df["dt_solare"].dt.hour
    return df


def build_nwp_full_features(nwp: pd.DataFrame, dates: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract Lotto 2 (ASSIM 10h ML + MSLP/RH/850), Lotto 3 (WRF15 HPBL/SST/12Z + MOLOCH), Lotto 4 (ICON 12Z + EPS 20-member)."""
    feat = pd.DataFrame({"date": dates})
    if nwp.empty:
        return feat, pd.DataFrame()

    # Helper to pivot u/v into ws/wd/ene/nw
    def uv_table(sub, group_cols):
        uv = sub[sub["param"].isin(["u", "v"])].pivot_table(index=group_cols, columns="param", values="value", aggfunc="mean").reset_index()
        if "u" not in uv.columns or "v" not in uv.columns:
            return pd.DataFrame()
        uv["ws"], uv["wd"] = uv_to_ws_wd(uv["u"].values, uv["v"].values)
        uv["ene"] = uv["ws"] * np.cos(np.deg2rad(uv["wd"] - 60.0))
        uv["nw"]  = uv["ws"] * np.cos(np.deg2rad(uv["wd"] - 300.0))
        return uv

    # --- 1. LOTTO 2A: ICON-ASSIM ML at 10:00 solar (pre-rotation state vs 07:00!) ---
    ml10 = nwp[nwp["model"] == "ICON_ASSIM_ML_10H"]
    if not ml10.empty:
        uv10 = uv_table(ml10, ["date", "point", "level_val"])
        t10  = ml10[ml10["param"] == "t"].pivot_table(index=["date", "point"], columns="level_val", values="value", aggfunc="mean")
        dmap = {}
        for d in dates:
            r = {}
            sub_u = uv10[uv10["date"] == d]
            for pt, ptag in [("vada", "vada"), ("off_10w", "off"), ("gorgona", "gorg")]:
                for lv, ltag in [(65, "10m"), (59, "300m"), (55, "700m")]:
                    row = sub_u[(sub_u["point"] == pt) & (sub_u["level_val"] == lv)]
                    if len(row):
                        r[f"as10_ws_{ltag}_{ptag}"]  = float(row["ws"].iloc[0])
                        r[f"as10_ene_{ltag}_{ptag}"] = float(row["ene"].iloc[0])
                        r[f"as10_nw_{ltag}_{ptag}"]  = float(row["nw"].iloc[0])
            if (d, "vada") in t10.index and 59 in t10.columns and 65 in t10.columns:
                r["as10_inv300_vada"] = float(t10.loc[(d, "vada"), 59] - t10.loc[(d, "vada"), 65])
            if (d, "inland_12e") in t10.index and (d, "off_10w") in t10.index and 65 in t10.columns:
                r["as10_dt_land_sea"] = float(t10.loc[(d, "inland_12e"), 65] - t10.loc[(d, "off_10w"), 65])
            if r:
                dmap[d] = r
        feat = feat.merge(pd.DataFrame.from_dict(dmap, orient="index").reset_index().rename(columns={"index": "date"}), on="date", how="left")

    # --- 2. LOTTO 2B: ICON-ASSIM SURF EXT (MSLP, RH 2m, T 2m, 850 hPa at 07h & 13h solar) ---
    sf = nwp[nwp["model"] == "ICON_ASSIM_SF_EXT"]
    if not sf.empty:
        # MSLP gradients (gorgona - vada, vada - inland) at 07h & 13h
        mslp = sf[sf["param"] == "mslp"].pivot_table(index=["date", "hour"], columns="point", values="value", aggfunc="mean") / 100.0
        rh2  = sf[(sf["param"] == "rh") & (sf["level_val"] == 2)].pivot_table(index=["date", "hour"], columns="point", values="value", aggfunc="mean")
        t2   = sf[(sf["param"] == "t") & (sf["level_val"] == 2)].pivot_table(index=["date", "hour"], columns="point", values="value", aggfunc="mean") - 273.15
        t850 = sf[(sf["param"] == "t") & (sf["level_val"] == 850)].pivot_table(index=["date", "hour"], columns="point", values="value", aggfunc="mean") - 273.15
        uv850 = uv_table(sf[sf["level_val"] == 850], ["date", "hour", "point"])
        dmap = {}
        for d in dates:
            r = {}
            for hr, htag in [(7, "07h"), (13, "13h")]:
                if (d, hr) in mslp.index:
                    row = mslp.loc[(d, hr)]
                    if "vada" in row and "gorgona" in row:
                        r[f"as_dp_gorg_vada_{htag}"] = float(row["gorgona"] - row["vada"])
                    if "off_25nw" in row and "inland_12e" in row:
                        r[f"as_dp_nw_inl_{htag}"] = float(row["off_25nw"] - row["inland_12e"])
                    if "vada" in row:
                        r[f"as_mslp_vada_{htag}"] = float(row["vada"])
                if (d, hr) in rh2.index:
                    row = rh2.loc[(d, hr)]
                    if "vada" in row: r[f"as_rh2_vada_{htag}"] = float(row["vada"])
                    if "inland_12e" in row: r[f"as_rh2_inl_{htag}"] = float(row["inland_12e"])
                if (d, hr) in t2.index and (d, hr) in t850.index:
                    if "vada" in t2.columns and "vada" in t850.columns:
                        r[f"as_lapse_2m_850_{htag}"] = float(t2.loc[(d, hr), "vada"] - t850.loc[(d, hr), "vada"])
                u8 = uv850[(uv850["date"] == d) & (uv850["hour"] == hr) & (uv850["point"] == "vada")]
                if len(u8):
                    r[f"as_ws850_{htag}"]  = float(u8["ws"].iloc[0])
                    r[f"as_ene850_{htag}"] = float(u8["ene"].iloc[0])
                    r[f"as_nw850_{htag}"]  = float(u8["nw"].iloc[0])
            if "as_mslp_vada_13h" in r and "as_mslp_vada_07h" in r:
                r["as_dmslp_07_13"] = r["as_mslp_vada_13h"] - r["as_mslp_vada_07h"]
            if r:
                dmap[d] = r
        feat = feat.merge(pd.DataFrame.from_dict(dmap, orient="index").reset_index().rename(columns={"index": "date"}), on="date", how="left")

    # --- 3. LOTTO 3A: WRF 1.5 km PHYSICS (HPBL, SST, MSLP, SWDOWN, T2m, RH2m, gust at 07h & 13h) ---
    wph = nwp[nwp["model"] == "WRF15_PHYS"]
    if not wph.empty:
        dmap = {}
        piv = wph.pivot_table(index=["date", "hour", "point"], columns="param", values="value", aggfunc="mean")
        for d in dates:
            r = {}
            for hr, htag in [(7, "07h"), (13, "13h")]:
                if (d, hr, "vada") in piv.index:
                    rv = piv.loc[(d, hr, "vada")]
                    if "hpbl" in rv and pd.notna(rv["hpbl"]): r[f"wrf_hpbl_vada_{htag}"] = float(rv["hpbl"])
                    if "swdown" in rv and pd.notna(rv["swdown"]): r[f"wrf_swdown_vada_{htag}"] = float(rv["swdown"])
                    if "gust" in rv and pd.notna(rv["gust"]): r[f"wrf_gust_vada_{htag}"] = float(rv["gust"]) * MS_TO_KN
                    if "rh" in rv and pd.notna(rv["rh"]): r[f"wrf_rh_vada_{htag}"] = float(rv["rh"])
                if (d, hr, "inland_12e") in piv.index:
                    ri = piv.loc[(d, hr, "inland_12e")]
                    if "hpbl" in ri and pd.notna(ri["hpbl"]): r[f"wrf_hpbl_inl_{htag}"] = float(ri["hpbl"])
                    if "swdown" in ri and pd.notna(ri["swdown"]): r[f"wrf_swdown_inl_{htag}"] = float(ri["swdown"])
                if (d, hr, "off_10w") in piv.index and (d, hr, "inland_12e") in piv.index:
                    ro = piv.loc[(d, hr, "off_10w")]
                    ri = piv.loc[(d, hr, "inland_12e")]
                    if "sst" in ro and pd.notna(ro["sst"]) and "t" in ri and pd.notna(ri["t"]):
                        r[f"wrf_dt_inl_sst_{htag}"] = float(ri["t"] - ro["sst"])
                    if "sst" in ro and pd.notna(ro["sst"]):
                        r[f"wrf_sst_off_{htag}"] = float(ro["sst"] - 273.15)
                if (d, hr, "gorgona") in piv.index and (d, hr, "vada") in piv.index:
                    rg, rv = piv.loc[(d, hr, "gorgona")], piv.loc[(d, hr, "vada")]
                    if "mslp" in rg and "mslp" in rv and pd.notna(rg["mslp"]) and pd.notna(rv["mslp"]):
                        r[f"wrf_dp_gorg_vada_{htag}"] = float((rg["mslp"] - rv["mslp"]) / 100.0)
            if r:
                dmap[d] = r
        feat = feat.merge(pd.DataFrame.from_dict(dmap, orient="index").reset_index().rename(columns={"index": "date"}), on="date", how="left")

    # --- 4. LOTTO 3B & 4B: RUN-TO-RUN DRIFT (D-1 12Z vs D 00Z for WRF 1.5km and ICON-2I) ---
    for mtag, col_pre in [("WRF15_12Z", "wrf12z"), ("ICON2I_12Z", "icon12z")]:
        sub = nwp[(nwp["model"] == mtag) & (nwp["point"] == "vada")]
        if not sub.empty:
            uv12 = uv_table(sub, ["date", "hour"])
            if not uv12.empty:
                g12 = uv12.groupby("date").agg(
                    ws_pk=("ws", "max"),
                    nw_mean=("nw", "mean"),
                    ws_15=("ws", lambda s: float(s.iloc[min(1, len(s)-1)])),
                ).reset_index()
                g12.columns = ["date", f"{col_pre}_ws_pk", f"{col_pre}_nw_mean", f"{col_pre}_ws_15"]
                feat = feat.merge(g12, on="date", how="left")

    # --- 5. LOTTO 3C: MOLOCH 1.2 km (10m + 100m wind + MSLP) ---
    mol = nwp[nwp["model"] == "MOLOCH12_EXT"]
    if not mol.empty:
        uv_m10  = uv_table(mol[(mol["point"] == "vada") & (mol["level_val"] == 10)], ["date", "hour"])
        uv_m100 = uv_table(mol[(mol["point"] == "off_10w") & (mol["level_val"] == 100)], ["date", "hour"])
        if not uv_m10.empty:
            gm10 = uv_m10.groupby("date").agg(mol_ws10_pk=("ws", "max"), mol_nw10_mean=("nw", "mean")).reset_index()
            feat = feat.merge(gm10, on="date", how="left")
        if not uv_m100.empty:
            gm100 = uv_m100.groupby("date").agg(mol_ws100_off_pk=("ws", "max")).reset_index()
            feat = feat.merge(gm100, on="date", how="left")

    # --- 6. LOTTO 4C: ICON-2I-EPS Option B (20 members + control = 21) ---
    eps = nwp[nwp["model"] == "ICON_EPS_21Z"]
    eps_df = pd.DataFrame()
    if not eps.empty:
        uv_e = uv_table(eps[(eps["point"] == "vada") & (eps["level_val"] == 10)], ["date", "hour", "member"])
        if not uv_e.empty:
            erows = []
            for (d, hr), g in uv_e.groupby(["date", "hour"]):
                is_nw = g["wd"].between(270, 345)
                is_ne = g["wd"].between(15, 115)
                erows.append({
                    "date": d, "hour": hr, "n_mem": len(g),
                    "eps_ws_mean": float(g["ws"].mean()),
                    "eps_ws_std":  float(g["ws"].std()),
                    "eps_ws_p10":  float(g["ws"].quantile(0.10)),
                    "eps_ws_p90":  float(g["ws"].quantile(0.90)),
                    "eps_nw_frac": float(is_nw.mean()),
                    "eps_ne_frac": float(is_ne.mean()),
                    "eps_bimodal": float(min(is_nw.mean(), is_ne.mean()) * 2.0),  # 1.0 = 50/50 split!
                })
            eps_df = pd.DataFrame(erows)
            # Pivot 12h & 15h onto feat
            for hr, htag in [(12, "12h"), (15, "15h")]:
                sub_e = eps_df[eps_df["hour"] == hr].drop(columns=["hour", "n_mem"])
                sub_e.columns = ["date"] + [f"{c}_{htag}" for c in sub_e.columns[1:]]
                feat = feat.merge(sub_e, on="date", how="left")

    return feat, eps_df


def compute_multiyear_prototypes():
    """Build 15-min wind speed & direction prototype curves (median + IQR) across 2023-2026 (n=846 days)."""
    db = pd.read_csv(os.path.join(DATA_DIR, "vada_lamma_regimes_db_2022_2026_auto.csv"))
    db = db[db["regime"].isin(["maestrale_rotazione", "maestrale_forte", "maestrale_debole", "no_rotazione", "altri_regimi"])].copy()

    obs = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
    obs["dt"] = pd.to_datetime(obs["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    c_ws = next(c for c in obs.columns if "Vento_Media" in c)
    c_wg = next(c for c in obs.columns if "Vento_Massima" in c)
    c_wd = next(c for c in obs.columns if "Direzione" in c)
    obs["ws"] = pd.to_numeric(obs[c_ws], errors="coerce") * MS_TO_KN
    obs["wg"] = pd.to_numeric(obs[c_wg], errors="coerce") * MS_TO_KN
    obs["wd"] = pd.to_numeric(obs[c_wd], errors="coerce")
    obs["date"] = obs["dt"].dt.strftime("%Y-%m-%d")
    obs["h"] = obs["dt"].dt.hour + obs["dt"].dt.minute / 60.0

    sub = obs[obs["date"].isin(set(db["date"])) & obs["h"].between(6.0, 21.0)].merge(db[["date", "regime", "year"]], on="date", how="inner")
    protos = {}
    for reg, g in sub.groupby("regime"):
        ag = g.groupby("h").agg(
            ws_med=("ws", "median"),
            ws_p25=("ws", lambda s: s.quantile(0.25)),
            ws_p75=("ws", lambda s: s.quantile(0.75)),
            wg_med=("wg", "median"),
            nw_prob=("wd", lambda s: s.between(280, 345).mean()),
            ne_prob=("wd", lambda s: (s.between(0, 115) | (s >= 346)).mean()),
        ).reset_index()
        protos[reg] = (ag, g["date"].nunique())
    return db, protos


def main():
    print("[1/4] Loading master 2026 (L0+L1) + new NWP full parquets (L2+L3+L4)...", flush=True)
    m = pd.read_parquet(os.path.join(DATA_DIR, "vada_master_2026_l0_l1.parquet"))
    nwp = load_nwp_full()
    print(f"  Loaded NWP full rows={len(nwp)}, models={nwp['model'].value_counts().to_dict() if not nwp.empty else {}}", flush=True)

    nwp_feat, eps_df = build_nwp_full_features(nwp, m["date"].tolist())
    m = m.merge(nwp_feat, on="date", how="left")

    # Compute derived physical deltas:
    # (a) 07h -> 10h morning Grecale decay/persistence at 300m offshore!
    if "as10_ws_300m_off" in m.columns and "ws_ml59_off" in m.columns:
        m["as_dws300_off_07_10"] = m["as10_ws_300m_off"] - m["ws_ml59_off"]
    # (b) Run-to-run drift: D 00Z - D-1 12Z
    if "pk_WRF15" in m.columns and "wrf12z_ws_pk" in m.columns:
        m["wrf_drift_00z_12z"] = m["pk_WRF15"] - m["wrf12z_ws_pk"]
    if "ws_pk_ICON" in m.columns and "icon12z_ws_pk" in m.columns:
        m["icon_drift_00z_12z"] = m["ws_pk_ICON"] - m["icon12z_ws_pk"]

    master_path = os.path.join(DATA_DIR, "vada_master_full_2026.parquet")
    m.to_parquet(master_path, index=False)
    print(f"  Saved {master_path} ({len(m)} rows, {len(m.columns)} cols)", flush=True)

    # [2/4] Univariate ROC-AUC across ALL layers
    print("\n[2/4] Ranking drivers across all 5 layers...", flush=True)
    exclude = {"date", "regime", "t_rotazione", "t_win_start", "t_win_end"}
    all_cols = [c for c in m.columns if c not in exclude and pd.api.types.is_numeric_dtype(m[c])]

    def tag_layer(c):
        if c.startswith("sir_") or c.startswith("mnw_"): return "STAZIONI_REALI"
        if c.startswith("vada_"): return "VADA_OBS"
        if c.startswith("as10_") or c.startswith("as_") or any(k in c for k in ["ml07","ml55","ml59","ml62","ml65","u925","inv300","dT_ls","ws10_gorg"]): return "ICON_ASSIM"
        if c.startswith("wrf_") or "WRF" in c or c.startswith("wrf12z"): return "WRF_1.5KM"
        if c.startswith("mol_") or "MOLOCH" in c: return "MOLOCH_1.2KM"
        if c.startswith("eps_"): return "ICON_EPS"
        return "AR25_ICON_OM"

    rankings = {}
    for title, pos_set, neg_set in [
        ("ROTAZIONE vs FORTE", {"maestrale_rotazione"}, {"maestrale_forte"}),
        ("FORTE+ROT vs DEBOLE", {"maestrale_rotazione", "maestrale_forte"}, {"maestrale_debole"}),
        ("MAESTRALE vs ALTRI", {"maestrale_rotazione", "maestrale_forte", "maestrale_debole"}, {"altri_regimi"}),
    ]:
        sub = m[m["regime"].isin(pos_set | neg_set)].copy()
        y = sub["regime"].isin(pos_set).astype(int).values
        rows = []
        for c in all_cols:
            auc, dirc = safe_auc(y, sub[c].values)
            nn = int(sub[c].notna().sum())
            if pd.notna(auc) and nn >= 15:
                rows.append((auc, dirc, tag_layer(c), c, float(sub[y==1][c].median()), float(sub[y==0][c].median()), nn))
        rows.sort(reverse=True)
        rankings[title] = rows
        print(f"\n  === {title} (Top 12) ===")
        for auc, dirc, lay, c, m1, m0, nn in rows[:12]:
            print(f"    AUC={auc:.3f} ({dirc}) [{lay:14s}] {c:26s} | pos={m1:7.2f} vs neg={m0:7.2f} (n={nn})")
        # Also print best from NEW layers (as10, as_dp/850, wrf_hpbl/sst/drift, mol_, icon12z)
        new_rows = [r for r in rows if any(r[3].startswith(p) for p in ("as10_","as_","wrf_","wrf12z","mol_","icon12z","icon_drift"))]
        print(f"  --- Top 8 NEW NWP physics/multi-hour/drift for {title} ---")
        for auc, dirc, lay, c, m1, m0, nn in new_rows[:8]:
            print(f"    AUC={auc:.3f} ({dirc}) [{lay:14s}] {c:26s} | pos={m1:7.2f} vs neg={m0:7.2f} (n={nn})")

    # EPS Option B summary
    eps_summary = pd.DataFrame()
    if not eps_df.empty:
        em = eps_df.merge(m[["date", "regime"]], on="date", how="inner")
        eps_summary = em.groupby(["regime", "hour"]).agg(
            n_days=("date", "nunique"),
            ws_mean=("eps_ws_mean", "median"),
            ws_std=("eps_ws_std", "median"),
            spread_p90_p10=("eps_ws_p90", lambda s: float(np.median(s - em.loc[s.index, "eps_ws_p10"]))),
            nw_frac=("eps_nw_frac", "median"),
            ne_frac=("eps_ne_frac", "median"),
            bimodal=("eps_bimodal", "median"),
        ).reset_index()
        print("\n  === ICON-2I-EPS (20 members, Option B key days) ===")
        print(eps_summary.to_string(index=False))

    # [3/4] Multi-year (2023-2026) prototype curves + figures
    print("\n[3/4] Computing 2023-2026 wind prototype curves and generating figures...", flush=True)
    db_all, protos = compute_multiyear_prototypes()

    # --- FIGURE 1: Multi-year Wind Prototype Profiles (2023-2026, n=846 days) ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
    order = [
        ("maestrale_rotazione", "Maestrale Rotazione (da Grecale)", "#9333ea"),
        ("maestrale_forte",     "Maestrale Cresciuto / Forte",      "#059669"),
        ("maestrale_debole",    "Maestrale Debole / Brezza",        "#0284c7"),
        ("no_rotazione",        "No Rotazione (Grecale persistente)","#dc2626"),
        ("altri_regimi",        "Altri Regimi (SW/S/Calma/Tardi)",  "#64748b"),
    ]
    for ax, (reg, label, col) in zip(axes.flat[:5], order):
        if reg not in protos:
            continue
        ag, nd = protos[reg]
        ax.fill_between(ag["h"], ag["ws_p25"], ag["ws_p75"], color=col, alpha=0.22, label="IQR (25°–75° pct)")
        ax.plot(ag["h"], ag["ws_med"], color=col, lw=2.6, label="Mediana vento medio (kn)")
        ax.plot(ag["h"], ag["wg_med"], color=col, lw=1.3, ls="--", alpha=0.85, label="Mediana raffica (kn)")
        ax.axhline(12, color="#94a3b8", ls=":", lw=1)
        ax.axhline(15, color="#f59e0b", ls=":", lw=1)
        # Overlay probability of NW on twin axis (subtle bar)
        ax2 = ax.twinx()
        ax2.fill_between(ag["h"], 0, ag["nw_prob"]*100, color="#10b981", alpha=0.09)
        ax2.set_ylim(0, 100)
        ax2.set_yticks([0, 50, 100])
        ax2.tick_params(axis="y", labelsize=7, colors="#059669")
        ax2.set_ylabel("P(NW) %", fontsize=7, color="#059669")
        ax.set_title(f"{label}  (n={nd} gg, 2023–26)", fontsize=10.5, fontweight="bold", color=col)
        ax.set_ylim(0, 28)
        ax.set_xlim(6, 21)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=7.5, framealpha=0.85)
    # 6th panel: overlay of all 5 medians for direct comparison
    ax_cmp = axes.flat[5]
    for reg, label, col in order:
        if reg in protos:
            ag, nd = protos[reg]
            ax_cmp.plot(ag["h"], ag["ws_med"], color=col, lw=2.3, label=f"{label.split('(')[0].strip()} (n={nd})")
    ax_cmp.axhline(12, color="#94a3b8", ls=":", lw=1)
    ax_cmp.axhline(15, color="#f59e0b", ls=":", lw=1)
    ax_cmp.set_title("Confronto diretto curve mediane (2023–2026)", fontsize=10.5, fontweight="bold")
    ax_cmp.set_ylim(0, 28)
    ax_cmp.set_xlim(6, 21)
    ax_cmp.grid(True, alpha=0.25)
    ax_cmp.legend(loc="upper left", fontsize=7.8)
    for ax in axes[1, :]:
        ax.set_xlabel("Ora solare italiana (Etc/GMT-1)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Vento Vada LaMMA (kn)")
    fig.suptitle("Profili Prototipo di Vento a Vada per Categoria (2023–2026, n=846 giorni Apr–Ott)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig1 = os.path.join(OUT_DIR, "fig_master_prototypes_2023_2026.png")
    plt.savefig(fig1, dpi=150)
    plt.close()

    # --- FIGURE 2: Top Physical Drivers & 2D Regime Separation Maps (2026 Gold Standard) ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    cmap = {
        "maestrale_rotazione": ("#9333ea", "o", "Rotazione (8)", 75),
        "maestrale_forte":     ("#059669", "s", "Forte (32)", 45),
        "maestrale_debole":    ("#0284c7", "^", "Debole (81)", 30),
        "no_rotazione":        ("#dc2626", "X", "No Rotazione (2)", 110),
        "altri_regimi":        ("#94a3b8", ".", "Altri (78)", 20),
    }
    # Panel A: Real morning stations (Gorgona ENE 09h vs Vada RH 11h) -> Rotazione vs Forte
    ax = axes[0]
    for reg in ["maestrale_debole", "maestrale_forte", "maestrale_rotazione", "no_rotazione"]:
        sub = m[m["regime"] == reg]
        col, mk, lb, sz = cmap[reg]
        ax.scatter(sub["sir_gorgona_ene_09"], sub["vada_rh_11h"], c=col, marker=mk, s=sz, alpha=0.82, label=lb, edgecolors="white", lw=0.4)
    ax.axvline(5.0, color="#9333ea", ls="--", lw=1, alpha=0.7)
    ax.axhline(58.0, color="#9333ea", ls="--", lw=1, alpha=0.7)
    ax.set_xlabel("SIR Gorgona ENE alle 09:00 solari (kn)")
    ax.set_ylabel("Vada LaMMA Umidità Relativa alle 11:00 (%)")
    ax.set_title("A) Stazioni Reali: Rotazione vs Forte (AUC 0.97–0.98)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25); ax.legend(fontsize=7.8)

    # Panel B: Pre-rotation persistence (ICON-ASSIM 300m Off 10h vs Montecatini V.C. ENE 09h)
    ax = axes[1]
    xcol = "as10_ene_300m_off" if "as10_ene_300m_off" in m.columns else "ws_ml59_off"
    for reg in ["maestrale_debole", "maestrale_forte", "maestrale_rotazione", "no_rotazione"]:
        sub = m[m["regime"] == reg]
        col, mk, lb, sz = cmap[reg]
        ax.scatter(sub[xcol], sub["sir_montecat_ene_09"], c=col, marker=mk, s=sz, alpha=0.82, label=lb, edgecolors="white", lw=0.4)
    ax.set_xlabel("ICON-ASSIM 300m Offshore ENE alle 10:00 sol. (kn)")
    ax.set_ylabel("SIR Montecatini V.C. ENE alle 09:00 sol. (kn)")
    ax.set_title("B) Getto ENE 300m (10h) vs Collina Reale (09h)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25); ax.legend(fontsize=7.8)

    # Panel C: WRF 1.5 km Boundary Layer (HPBL inland 13h) vs AR25 peak wind
    ax = axes[2]
    ycol = "wrf_hpbl_inl_13h" if "wrf_hpbl_inl_13h" in m.columns else "dt_diurn_ICON"
    for reg in ["altri_regimi", "maestrale_debole", "maestrale_forte", "maestrale_rotazione", "no_rotazione"]:
        sub = m[m["regime"] == reg]
        col, mk, lb, sz = cmap[reg]
        ax.scatter(sub["ws_pk_AR25"], sub[ycol], c=col, marker=mk, s=sz, alpha=0.78, label=lb, edgecolors="white", lw=0.3)
    ax.set_xlabel("AROME 2.5 km picco diurno previsto (kn)")
    ax.set_ylabel("WRF 1.5 km HPBL Entroterra alle 13:00 (m)" if ycol.startswith("wrf_") else "ICON ΔT diurno (°C)")
    ax.set_title("C) Strato Limite WRF 1.5km vs Forza Prevista", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25); ax.legend(fontsize=7.5)

    fig.suptitle("Mappa dei Driver Fisici Multi-Sorgente — 2026 Gold Standard (n=201 giorni)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2 = os.path.join(OUT_DIR, "fig_master_drivers_2026.png")
    plt.savefig(fig2, dpi=150)
    plt.close()

    # --- FIGURE 3: ICON-2I-EPS 20-Member Ensemble Spread & Run-to-Run Drift ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    if not eps_df.empty:
        em = eps_df.merge(m[["date", "regime"]], on="date", how="inner")
        em15 = em[em["hour"] == 15].copy()
        em15["spread"] = em15["eps_ws_p90"] - em15["eps_ws_p10"]
        ax = axes[0]
        regs_e = [r for r in ["maestrale_rotazione", "no_rotazione", "maestrale_forte", "maestrale_debole"] if r in em15["regime"].values]
        for reg in regs_e:
            sub = em15[em15["regime"] == reg]
            col, mk, lb, sz = cmap[reg]
            ax.scatter(sub["eps_nw_frac"]*100, sub["spread"], c=col, marker=mk, s=sz+25, alpha=0.88, label=f"{reg} (n={len(sub)})", edgecolors="black", lw=0.5)
        ax.set_xlabel("% Membri ICON-2I-EPS (20m) con vento NW alle 15:00")
        ax.set_ylabel("Spread p90 − p10 vento 10m Vada (kn)")
        ax.set_title("ICON-2I-EPS (21Z D-1): Consenso NW vs Incertezza alle 15:00", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.25); ax.legend(fontsize=8)
    else:
        axes[0].text(0.5, 0.5, "EPS data pending", ha="center", va="center")

    ax = axes[1]
    if "wrf_drift_00z_12z" in m.columns and "icon_drift_00z_12z" in m.columns:
        regs_d = ["maestrale_rotazione", "maestrale_forte", "maestrale_debole", "altri_regimi"]
        data_w = [m[m["regime"] == r]["wrf_drift_00z_12z"].dropna().values for r in regs_d]
        ax.boxplot(data_w, tick_labels=["Rotazione", "Forte", "Debole", "Altri"], patch_artist=True)
        ax.axhline(0, color="#64748b", ls="--", lw=1)
        ax.set_ylabel("WRF 1.5 km Drift: Run 00Z − Run D-1 12Z (kn)")
        ax.set_title("Salto tra Run (00Z − 12Z giorno prima) per Regime", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.25)
    plt.tight_layout()
    fig3 = os.path.join(OUT_DIR, "fig_master_eps_and_drift_2026.png")
    plt.savefig(fig3, dpi=150)
    plt.close()

    # [4/4] Write comprehensive Markdown summary
    print("[4/4] Writing unified report...", flush=True)
    lines = []
    lines.append("# Profilazione Completa dei Regimi di Vento a Vada (2023–2026)\n")
    lines.append("**Fuso orario:** ora solare italiana (`Etc/GMT-1`).  ")
    lines.append("**Sorgenti integrate:** Vada LaMMA 15 min (`2023–2026`, 846 giorni validi Apr–Ott) + **141 stazioni SIR-Toscana 2026** + **41 stazioni MeteoNetwork 2026** + **`ICON-2I-ASSIM`** (`07:00`, `10:00`, `13:00` solari, ML 10–700 m + `MSLP`/`RH`/`850 hPa`) + **`WRF 1.5 km`** (`HPBL`, `SST`, `MSLP`, `SWDOWN`, `gust` + run `D-1 12Z`) + **`MOLOCH-ISAC 1.2 km`** (`10m`/`100m`/`MSLP`) + **`ICON-2I` multi-run (`12Z`/`00Z`)** + **`ICON-2I-EPS` (20 membri)** + **`AROME 2.5 km`**.\n")

    lines.append("## 1. Profili Prototipo di Vento più Probabile (2023–2026, n=846 giorni)\n")
    lines.append("![Profili Prototipo 2023-2026](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c19b6d31-48b4-4142-b5cc-80a7547eb6a4/fig_master_prototypes_2023_2026.png)\n")
    lines.append("| Regime | Giorni (2023–26) | Picco Mediano (IQR) | Raffica Mediana | Ora Picco | P(NW) alle 10:00 | P(NW) alle 15:00 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for reg, label, _ in order:
        if reg in protos:
            ag, nd = protos[reg]
            pk_idx = ag["ws_med"].idxmax()
            pk_h = ag.loc[pk_idx, "h"]
            pk_w = ag.loc[pk_idx, "ws_med"]
            pk_25 = ag.loc[pk_idx, "ws_p25"]
            pk_75 = ag.loc[pk_idx, "ws_p75"]
            wg_m = ag["wg_med"].max()
            p10 = ag[ag["h"] == 10.0]["nw_prob"].iloc[0] * 100
            p15 = ag[ag["h"] == 15.0]["nw_prob"].iloc[0] * 100
            lines.append(f"| **{label}** | `{nd}` | **`{pk_w:.1f} kn`** (`{pk_25:.1f}–{pk_75:.1f}`) | `{wg_m:.1f} kn` | `{int(pk_h):02d}:{int((pk_h%1)*60):02d}` | `{p10:.0f}%` | `{p15:.0f}%` |")
    lines.append("")

    lines.append("## 2. Classifica dei Driver Fisici Principali (2026 Gold Standard, n=201)\n")
    lines.append("![Mappa Driver Fisici 2026](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c19b6d31-48b4-4142-b5cc-80a7547eb6a4/fig_master_drivers_2026.png)\n")
    for title in ["ROTAZIONE vs FORTE", "FORTE+ROT vs DEBOLE", "MAESTRALE vs ALTRI"]:
        lines.append(f"### {title}\n")
        lines.append("| # | Layer | Variabile | ROC-AUC | Direzione | Mediana Pos | Mediana Neg | n |")
        lines.append("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for idx, (auc, dirc, lay, c, m1, m0, nn) in enumerate(rankings[title][:10], 1):
            lines.append(f"| {idx} | `{lay}` | `{c}` | **`{auc:.3f}`** | {dirc} | `{m1:.2f}` | `{m0:.2f}` | {nn} |")
        lines.append("")

    lines.append("## 3. Segnale Ensemble (`ICON-2I-EPS` 20 membri) e Salto tra Run (`12Z → 00Z`)\n")
    lines.append("![EPS e Run-to-Run Drift](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/c19b6d31-48b4-4142-b5cc-80a7547eb6a4/fig_master_eps_and_drift_2026.png)\n")
    if not eps_summary.empty:
        lines.append("| Regime | Ora sol. | Giorni | Vento medio EPS | Spread `p90−p10` | % Membri NW | % Membri NE | Indice Bimodalità |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in eps_summary.iterrows():
            lines.append(f"| `{r['regime']}` | `{int(r['hour']):02d}:00` | {int(r['n_days'])} | `{r['ws_mean']:.1f} kn` | `{r['spread_p90_p10']:.1f} kn` | `{r['nw_frac']*100:.0f}%` | `{r['ne_frac']*100:.0f}%` | `{r['bimodal']:.2f}` |")
        lines.append("")

    lines.append("## 4. Albero Decisionale Operativo (Mattina `07:00–10:30` solari)\n")
    lines.append("1. **Filtro `MAESTRALE` vs `ALTRI REGIMI`:** se alle `09:00` `SIR Gorgona < 8 kn` + `radiazione Valdera > 450 W/m²` + `Vada mattina < 6 kn`, è giornata da Maestrale (`AUC 0.85`).\n")
    lines.append("2. **Filtro `FORTE/ROTAZIONE` vs `DEBOLE`:** se alle `07:00` `ICON-ASSIM u925 < -3 kn` (flusso orientale in quota) + alle `09:00` `SIR Montecatini V.C. ENE > +2.5 kn` + `AR25/WRF15 picco ≥ 13 kn`, sarà Maestrale forte (`AUC 0.90–0.92`).\n")
    lines.append("3. **Filtro `ROTAZIONE` vs `FORTE` (e rischio `NO ROTAZIONE`):** se alle `07–09` `SIR Gorgona ENE > 6 kn` + `SIR Volterra/Montecatini ENE > 3 kn` + `ICON-ASSIM 300m Off > 13 kn` + alle `10–11` `Vada RH < 55%` e `gust_spread > 3 kn`, è **giornata da rotazione secca** (`AUC 0.97–1.00`, giro atteso `12:45–13:30` → salto a `20–22 kn` fino alle `18:30`). Se alle `10:00` il getto ENE a 300 m supera i `20+ kn` e i membri `ICON-2I-EPS` alle `15:00` restano in prevalenza NE, scatta l'allarme **`NO ROTAZIONE`**.\n")

    rep_path = os.path.join(OUT_DIR, "profilazione_completa_vada_2026.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Saved {rep_path}", flush=True)


if __name__ == "__main__":
    main()

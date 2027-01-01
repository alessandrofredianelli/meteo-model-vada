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
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

MS_TO_KN = 1.9438444924406


def uv_to_ws_wd(u, v):
    ws = np.hypot(u, v) * MS_TO_KN
    wd = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return ws, wd


def hm_to_float(s):
    if pd.isna(s) or ":" not in str(s):
        return np.nan
    h, m = map(int, str(s).split(":"))
    return h + m / 60.0


def load_all_meteohub():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "meteohub_mj2026", "*.parquet"))) + \
            sorted(glob.glob(os.path.join(DATA_DIR, "meteohub_2026_rest", "*.parquet")))
    dfs = [pd.read_parquet(f) for f in files]
    mh = pd.concat(dfs, ignore_index=True)
    mh["step_min"] = np.where(mh["step_min"] > 1440, mh["step_min"] // 60, mh["step_min"]).astype(int)
    mh["reftime_utc_dt"] = pd.to_datetime(mh["reftime_utc"])
    mh["valid_utc_dt"] = mh["reftime_utc_dt"] + pd.to_timedelta(mh["step_min"], unit="m")
    # Fixed Italian solar time Etc/GMT-1 = UTC + 1h
    mh["dt"] = mh["valid_utc_dt"] + pd.Timedelta(hours=1)
    mh["date"] = mh["dt"].dt.strftime("%Y-%m-%d")
    mh["hour"] = mh["dt"].dt.hour
    return mh


def load_vada_and_om():
    obs = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
    obs["dt"] = pd.to_datetime(obs["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    ws_c = next(c for c in obs.columns if "Vento_Media" in c)
    wd_c = next(c for c in obs.columns if "Direzione" in c)
    obs["ws_kn"] = pd.to_numeric(obs[ws_c], errors="coerce") * MS_TO_KN
    obs["wd"] = pd.to_numeric(obs[wd_c], errors="coerce")
    obs = obs[(obs["dt"] >= "2026-03-31 22:00:00") & (obs["dt"] <= "2026-10-20 02:00:00")].copy()
    idx = pd.date_range("2026-03-31 22:00:00", "2026-10-20 02:00:00", freq="15min")
    o15 = obs.drop_duplicates("dt").set_index("dt").reindex(idx)
    o15["ws_roll1h"] = o15["ws_kn"].rolling(5, center=True, min_periods=3).mean()
    oh = o15[o15.index.minute == 0][["ws_roll1h"]].reset_index().rename(columns={"index": "dt"})

    nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp["dt"] = pd.to_datetime(nwp["time_solare"])
    nwp = nwp[(nwp["dt"] >= "2026-04-01") & (nwp["dt"] <= "2026-10-20")].drop_duplicates("dt").copy()
    for tag, suf in [("AR25", "meteofrance_arome_france"), ("AR_HD", "meteofrance_arome_france_hd"), ("ICON", "italia_meteo_arpae_icon_2i")]:
        nwp[f"ws_{tag}"] = pd.to_numeric(nwp[f"wind_speed_10m_{suf}"], errors="coerce")
        nwp[f"wd_{tag}"] = pd.to_numeric(nwp[f"wind_direction_10m_{suf}"], errors="coerce")
    m = pd.merge(oh, nwp[["dt", "ws_AR25", "wd_AR25", "ws_AR_HD", "wd_AR_HD", "ws_ICON", "wd_ICON"]], on="dt", how="inner")
    m["date"] = m["dt"].dt.strftime("%Y-%m-%d")
    m["hour"] = m["dt"].dt.hour
    return m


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


def main():
    print("[1/4] Loading 201-day labeled DB + Open-Meteo + full 2026 MeteoHub...", flush=True)
    db = pd.read_csv(os.path.join(DATA_DIR, "vada_lamma_regimes_db_2026.csv"))
    db["rot_h"] = db["t_rotazione"].apply(hm_to_float)
    db["win_start_h"] = db["t_win_start"].apply(hm_to_float)
    db["win_end_h"] = db["t_win_end"].apply(hm_to_float)

    om = load_vada_and_om()
    mh = load_all_meteohub()
    print("  MeteoHub models loaded:", mh["model"].value_counts().to_dict(), flush=True)

    # Extract MeteoHub WRF 1.5km & MOLOCH 1.2km hourly Vada wind
    for mtag, mname in [("WRF15", "WRF_15KM_00Z"), ("MOLOCH", "MOLOCH_12KM_03Z")]:
        sub = mh[(mh["model"] == mname) & (mh["point"] == "vada") & (mh["level_type"] == "heightAboveGround") & (mh["level_val"] == 10) & (mh["param"].isin(["u", "v"]))]
        if sub.empty:
            continue
        piv = sub.pivot_table(index="dt", columns="param", values="value", aggfunc="mean").reset_index()
        piv[f"ws_{mtag}"], piv[f"wd_{mtag}"] = uv_to_ws_wd(piv["u"].values, piv["v"].values)
        om = pd.merge(om, piv[["dt", f"ws_{mtag}", f"wd_{mtag}"]], on="dt", how="left")

    # Build daily table of model gaps (daytime peak + inside marked window)
    MODELS = [m for m in ["AR25", "AR_HD", "ICON", "WRF15", "MOLOCH"] if f"ws_{m}" in om.columns]
    om_day = om[(om["hour"] >= 9) & (om["hour"] <= 20)]

    feat = db.copy()
    for m in MODELS:
        feat[f"pk_{m}"] = np.nan
        feat[f"dpk_{m}"] = np.nan
        feat[f"wgap_{m}"] = np.nan
    feat["obs_pk_1h"] = np.nan

    for idx_r, r in feat.iterrows():
        d = r["date"]
        g = om_day[om_day["date"] == d]
        if len(g) < 6:
            continue
        opk = float(g["ws_roll1h"].max())
        feat.at[idx_r, "obs_pk_1h"] = opk
        has_win = pd.notna(r["win_start_h"]) and pd.notna(r["win_end_h"]) and pd.notna(r["win_ws_mean_kn"])
        if has_win:
            h0, h1 = int(np.floor(r["win_start_h"])), int(np.ceil(r["win_end_h"]))
            gw = om[(om["date"] == d) & (om["hour"] >= h0) & (om["hour"] <= h1)]
        else:
            gw = pd.DataFrame()

        for m in MODELS:
            s = g[f"ws_{m}"].dropna()
            if len(s) >= 3:
                mpk = float(s.max())
                feat.at[idx_r, f"pk_{m}"] = mpk
                feat.at[idx_r, f"dpk_{m}"] = mpk - opk
            if has_win and len(gw) >= 2:
                sw = gw[f"ws_{m}"].dropna()
                if len(sw) >= 2:
                    feat.at[idx_r, f"wgap_{m}"] = float(sw.mean() - r["win_ws_mean_kn"])

    # Extract morning t0 vertical profiles (07:00 sol) from ICON_ASSIM_ML
    print("[2/4] Extracting 07:00 vertical model-level & surface/925 hPa t0 profiles across all 201 days...", flush=True)
    aml = mh[mh["model"] == "ICON_ASSIM_ML"].copy()
    for pt_tag, pt_name in [("vada", "vada"), ("off", "off_25nw")]:
        sub_pt = aml[aml["point"] == pt_name]
        piv_ml = sub_pt.pivot_table(index="date", columns=["param", "level_val"], values="value", aggfunc="mean")
        for lv in [65, 62, 59, 55]:
            if ("t", lv) in piv_ml.columns:
                feat[f"T_ml{lv}_{pt_tag}"] = feat["date"].map(piv_ml[("t", lv)] - 273.15)
            if ("u", lv) in piv_ml.columns and ("v", lv) in piv_ml.columns:
                ws_lv, wd_lv = uv_to_ws_wd(piv_ml[("u", lv)], piv_ml[("v", lv)])
                feat[f"ws_ml{lv}_{pt_tag}"] = feat["date"].map(ws_lv)
                feat[f"u_ml{lv}_{pt_tag}"] = feat["date"].map(piv_ml[("u", lv)] * MS_TO_KN)
                feat[f"v_ml{lv}_{pt_tag}"] = feat["date"].map(piv_ml[("v", lv)] * MS_TO_KN)
        feat[f"inv110_{pt_tag}"] = feat[f"T_ml62_{pt_tag}"] - feat[f"T_ml65_{pt_tag}"]
        feat[f"inv300_{pt_tag}"] = feat[f"T_ml59_{pt_tag}"] - feat[f"T_ml65_{pt_tag}"]
        feat[f"inv700_{pt_tag}"] = feat[f"T_ml55_{pt_tag}"] - feat[f"T_ml65_{pt_tag}"]
        feat[f"shear110_{pt_tag}"] = feat[f"ws_ml62_{pt_tag}"] - feat[f"ws_ml65_{pt_tag}"]
        feat[f"shear300_{pt_tag}"] = feat[f"ws_ml59_{pt_tag}"] - feat[f"ws_ml65_{pt_tag}"]
        feat[f"shear700_{pt_tag}"] = feat[f"ws_ml55_{pt_tag}"] - feat[f"ws_ml65_{pt_tag}"]
        if pt_tag == "off" and ("u", 55) in piv_ml.columns and ("v", 55) in piv_ml.columns:
            nw700 = (piv_ml[("u", 55)] * np.sin(np.deg2rad(130)) + piv_ml[("v", 55)] * np.cos(np.deg2rad(130))) * MS_TO_KN
            feat["nw700_off_07h"] = feat["date"].map(nw700)
        if pt_tag == "off" and ("u", 59) in piv_ml.columns and ("v", 59) in piv_ml.columns:
            nw300 = (piv_ml[("u", 59)] * np.sin(np.deg2rad(130)) + piv_ml[("v", 59)] * np.cos(np.deg2rad(130))) * MS_TO_KN
            feat["nw300_off_07h"] = feat["date"].map(nw300)

    # Also Gorgona level-65 (~10m) & inland level-65 T from ASSIM_ML (100% 2026 coverage!)
    sub_g = aml[aml["point"] == "gorgona"].pivot_table(index="date", columns=["param", "level_val"], values="value", aggfunc="mean")
    if ("u", 65) in sub_g.columns and ("v", 65) in sub_g.columns:
        feat["ws_ml65_gorg"] = feat["date"].map(np.hypot(sub_g[("u", 65)], sub_g[("v", 65)]) * MS_TO_KN)
        feat["dws_gorg_vada_ml07"] = feat["ws_ml65_gorg"] - feat["ws_ml65_vada"]
    sub_in = aml[aml["point"] == "inland_12e"].pivot_table(index="date", columns=["param", "level_val"], values="value", aggfunc="mean")
    if ("t", 65) in sub_in.columns and "T_ml65_off" in feat.columns:
        feat["dT_ls_ml07"] = feat["date"].map(sub_in[("t", 65)] - 273.15) - feat["T_ml65_off"]

    # ICON_ASSIM_SURF @ 07h and 13h
    asurf = mh[mh["model"] == "ICON_ASSIM_SURF"].copy()
    for hr_tag, hr_val in [("07h", 7), ("13h", 13)]:
        s_hr = asurf[asurf["hour"] == hr_val]
        t2 = s_hr[(s_hr["param"] == "t") & (s_hr["level_val"] == 2)].pivot_table(index="date", columns="point", values="value", aggfunc="mean")
        if "inland_12e" in t2.columns and "off_25nw" in t2.columns:
            feat[f"dT_land_sea_{hr_tag}"] = feat["date"].map(t2["inland_12e"] - t2["off_25nw"])
        s925 = s_hr[(s_hr["point"] == "vada") & (s_hr["level_val"] == 925)].pivot_table(index="date", columns="param", values="value", aggfunc="mean")
        if "u" in s925.columns and "v" in s925.columns:
            ws925, wd925 = uv_to_ws_wd(s925["u"], s925["v"])
            feat[f"ws925_{hr_tag}"] = feat["date"].map(ws925)
            feat[f"wd925_{hr_tag}"] = feat["date"].map(wd925)
            feat[f"u925_{hr_tag}"] = feat["date"].map(s925["u"] * MS_TO_KN)
            feat[f"v925_{hr_tag}"] = feat["date"].map(s925["v"] * MS_TO_KN)
            # NW component at 925 hPa: projection along wind FROM 310 deg (u>0, v<0)
            nw_comp = (s925["u"] * np.sin(np.deg2rad(130)) + s925["v"] * np.cos(np.deg2rad(130))) * MS_TO_KN
            feat[f"nw925_{hr_tag}"] = feat["date"].map(nw_comp)
        s10 = s_hr[(s_hr["level_val"] == 10) & (s_hr["param"].isin(["u", "v"]))].pivot_table(index="date", columns=["point", "param"], values="value", aggfunc="mean")
        for pt in ["vada", "off_25nw", "gorgona"]:
            if (pt, "u") in s10.columns and (pt, "v") in s10.columns:
                feat[f"ws10_{pt}_{hr_tag}"] = feat["date"].map(np.hypot(s10[(pt, "u")], s10[(pt, "v")]) * MS_TO_KN)
        feat[f"dws_gorg_vada_{hr_tag}"] = feat[f"ws10_gorgona_{hr_tag}"] - feat[f"ws10_vada_{hr_tag}"]

    # Save enriched master 2026 parquet
    feat.to_parquet(os.path.join(DATA_DIR, "vada_regimes_2026_enriched.parquet"), index=False)
    print(f"  Enriched 2026 DB saved: {len(feat)} rows | ASSIM_ML coverage={feat['inv300_vada'].notna().sum()}/201 | WRF15 coverage={feat['pk_WRF15'].notna().sum()}/201", flush=True)

    # -----------------------------------------------------------------------
    # 3. SEPARABILITY & TIMING CORRELATIONS
    # -----------------------------------------------------------------------
    print("[3/4] Computing regime separability (ROC-AUC) and onset-timing correlations...", flush=True)
    T0_FEATS = [
        ("inv110_vada",       "Inversione 0–110m Vada (07h, °C)"),
        ("inv300_vada",       "Inversione 0–300m Vada (07h, °C)"),
        ("inv700_off",        "Inversione 0–700m Off (07h, °C)"),
        ("shear110_off",      "Shear vento 0–110m Off (07h, kn)"),
        ("shear300_off",      "Shear vento 0–300m Off (07h, kn)"),
        ("shear700_off",      "Shear vento 0–700m Off (07h, kn)"),
        ("ws_ml59_off",       "Vento 300m Offshore (07h, kn)"),
        ("nw300_off_07h",     "Componente NW 300m Off (07h, kn)"),
        ("ws_ml55_off",       "Vento 700m Offshore (07h, kn)"),
        ("nw700_off_07h",     "Componente NW 700m Off (07h, kn)"),
        ("dws_gorg_vada_ml07","Δws Gorgona−Vada ML (07h, kn)"),
        ("ws925_07h",         "Vento 925 hPa (07h, kn)"),
        ("nw925_07h",         "Componente NW 925 hPa (07h, kn)"),
        ("ws925_13h",         "Vento 925 hPa (13h, kn)"),
        ("nw925_13h",         "Componente NW 925 hPa (13h, kn)"),
        ("dws_gorg_vada_07h", "Δws Gorgona−Vada (07h, kn)"),
        ("dT_land_sea_07h",   "ΔT Terra−Mare (07h, °C)"),
        ("dT_land_sea_13h",   "ΔT Terra−Mare (13h, °C)"),
        ("day_pres_09_hpa",   "Pressione Vada 09h (hPa)"),
        ("day_dp_04_09_hpa",  "ΔPressione 04→09h (hPa)"),
        ("pk_AR25",           "Picco previsto AR25 (kn)"),
        ("pk_ICON",           "Picco previsto ICON (kn)"),
        ("pk_WRF15",          "Picco previsto WRF 1.5 km (kn)"),
    ]

    # Q1: Forte+Rot (40) vs Debole (81)
    m_all = feat[feat["regime"].isin(["maestrale_debole", "maestrale_forte", "maestrale_rotazione"])].copy()
    m_all["is_strong"] = m_all["regime"].isin(["maestrale_forte", "maestrale_rotazione"]).astype(int)

    # Q2: Rotazione (8) vs Forte (32)
    m_str = feat[feat["regime"].isin(["maestrale_forte", "maestrale_rotazione"])].copy()
    m_str["is_rot"] = (m_str["regime"] == "maestrale_rotazione").astype(int)

    sep_rows = []
    for fk, flbl in T0_FEATS:
        auc1, dir1 = safe_auc(m_all["is_strong"], m_all[fk])
        auc2, dir2 = safe_auc(m_str["is_rot"], m_str[fk])
        # Timing correlation with win_start_h on the 40 strong days
        v_t = m_str[[fk, "win_start_h"]].dropna()
        rho_t = stats.spearmanr(v_t[fk], v_t["win_start_h"]).statistic if len(v_t) >= 15 else np.nan
        sep_rows.append({
            "key": fk, "label": flbl,
            "auc_strong": auc1, "dir_strong": dir1,
            "auc_rot": auc2, "dir_rot": dir2,
            "rho_start": rho_t,
            "med_deb": feat[feat["regime"] == "maestrale_debole"][fk].median(),
            "med_for": feat[feat["regime"] == "maestrale_forte"][fk].median(),
            "med_rot": feat[feat["regime"] == "maestrale_rotazione"][fk].median(),
            "med_alt": feat[feat["regime"] == "altri_regimi"][fk].median(),
        })
    sep_df = pd.DataFrame(sep_rows)

    # -----------------------------------------------------------------------
    # 4. GENERATE 3 HIGH-IMPACT CHARTS
    # -----------------------------------------------------------------------
    print("[4/4] Generating 2026 figures & report...", flush=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    REG_ORDER = ["maestrale_rotazione", "maestrale_forte", "maestrale_debole", "altri_regimi"]
    REG_META = {
        "maestrale_rotazione": ("Maestrale Rotazione", "#7c3aed", "o-"),
        "maestrale_forte":     ("Maestrale Forte",     "#2563eb", "s-"),
        "maestrale_debole":    ("Maestrale Debole",    "#0891b2", "^--"),
        "altri_regimi":        ("Altri Regimi",        "#64748b", "d:"),
    }

    # --- FIG 1: Vertical t0 07:00 Profiles by Ground-Truth Regime (ALL 201 DAYS!) ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    zs = [10, 110, 300, 700]
    lvs = [65, 62, 59, 55]

    # Left: Temperature delta at Vada 07:00
    ax = axes[0]
    for reg in REG_ORDER:
        sub = feat[feat["regime"] == reg]
        lbl, col, sty = REG_META[reg]
        p50 = [float((sub[f"T_ml{lv}_vada"] - sub["T_ml65_vada"]).median()) for lv in lvs]
        p25 = [float((sub[f"T_ml{lv}_vada"] - sub["T_ml65_vada"]).quantile(0.25)) for lv in lvs]
        p75 = [float((sub[f"T_ml{lv}_vada"] - sub["T_ml65_vada"]).quantile(0.75)) for lv in lvs]
        ax.plot(p50, zs, sty, color=col, lw=2.5, label=f"{lbl} (n={len(sub)})")
        if reg in ("maestrale_forte", "maestrale_debole"):
            ax.fill_betweenx(zs, p25, p75, color=col, alpha=0.11)
    ax.axvline(0, color="black", lw=1.1, ls="--")
    ax.axvspan(0, 3.5, color="red", alpha=0.04)
    ax.set_xlim(-2.8, 3.2)
    ax.set_title("Profilo Termico t0 (07:00 sol, Vada)\nT(z) − T(10m): >0 = Inversione", fontsize=11, fontweight="bold")
    ax.set_xlabel("ΔT rispetto al suolo (°C)")
    ax.set_ylabel("Quota approssimativa (m)")
    ax.legend(fontsize=8.5, loc="lower left")

    # Middle: Offshore 25km Wind speed at 07:00
    ax = axes[1]
    for reg in REG_ORDER:
        sub = feat[feat["regime"] == reg]
        lbl, col, sty = REG_META[reg]
        p50 = [float(sub[f"ws_ml{lv}_off"].median()) for lv in lvs]
        p25 = [float(sub[f"ws_ml{lv}_off"].quantile(0.25)) for lv in lvs]
        p75 = [float(sub[f"ws_ml{lv}_off"].quantile(0.75)) for lv in lvs]
        ax.plot(p50, zs, sty, color=col, lw=2.5, label=f"{lbl}")
        if reg in ("maestrale_rotazione", "maestrale_forte", "maestrale_debole"):
            ax.fill_betweenx(zs, p25, p75, color=col, alpha=0.10)
    ax.set_title("Profilo Vento t0 (07:00 sol, Offshore 25km)\nGetto in quota vs Suolo", fontsize=11, fontweight="bold")
    ax.set_xlabel("Velocità Vento (kn)")
    ax.set_ylabel("Quota approssimativa (m)")
    ax.legend(fontsize=8.5, loc="lower right")

    # Right: Offshore NW component (u>0, v<0) or 925 hPa NW component + Gorgona-Vada boxplot
    ax = axes[2]
    data_box = [feat[feat["regime"] == reg]["nw925_07h"].dropna().values for reg in REG_ORDER]
    bp = ax.boxplot(data_box, tick_labels=[REG_META[r][0].replace(" ", "\n") for r in REG_ORDER], patch_artist=True)
    for patch, reg in zip(bp["boxes"], REG_ORDER):
        patch.set_facecolor(REG_META[reg][1]); patch.set_alpha(0.65)
    ax.axhline(0, color="black", lw=1.1, ls="--")
    ax.set_title("Componente NW a 925 hPa alle 07:00 (kn)\n(>0 = spinta sinottica da NW già presente)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Vento proiettato da 310° (kn)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_2026_t0_profiles_by_regime.png"), dpi=150)
    plt.close()

    # --- FIG 2: Top Separators (ROC-AUC) + Model Gaps by Ground-Truth Regime ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: ROC-AUC comparison for Forte+Rot vs Debole AND Rot vs Forte
    ax = axes[0]
    top_s = sep_df.sort_values("auc_strong", ascending=True).tail(14)
    y = np.arange(len(top_s))
    ax.barh(y - 0.18, top_s["auc_strong"], height=0.34, color="#2563eb", alpha=0.85, label="Forte+Rot (40) vs Debole (81)")
    ax.barh(y + 0.18, top_s["auc_rot"],    height=0.34, color="#7c3aed", alpha=0.85, label="Rotazione (8) vs Forte (32)")
    ax.axvline(0.5, color="black", lw=1, ls=":")
    ax.axvline(0.75, color="green", lw=1, ls="--", alpha=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['label']} ({r['dir_strong']}/{r['dir_rot']})" for _, r in top_s.iterrows()], fontsize=8.5)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("ROC-AUC Univariata (0.5 = caso, 1.0 = separazione perfetta)")
    ax.set_title("Potere Discriminante dei Singoli Segnali t0 & Modelli\n(tutto il 2026: 1 Apr – 19 Ott)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")

    # Right: Model peak gap by labeled regime (AR25, AR_HD, ICON, WRF15)
    ax = axes[1]
    show_m = ["AR25", "AR_HD", "ICON", "WRF15"]
    m_cols = {"AR25": "#2563eb", "AR_HD": "#0891b2", "ICON": "#dc2626", "WRF15": "#9333ea"}
    x_reg = np.arange(3)
    reg3 = ["maestrale_debole", "maestrale_forte", "maestrale_rotazione"]
    width = 0.19
    for mi, m in enumerate(show_m):
        meds = [feat[feat["regime"] == r][f"dpk_{m}"].median() for r in reg3]
        p25s = [feat[feat["regime"] == r][f"dpk_{m}"].quantile(0.25) for r in reg3]
        p75s = [feat[feat["regime"] == r][f"dpk_{m}"].quantile(0.75) for r in reg3]
        pos = x_reg + (mi - 1.5) * width
        ax.bar(pos, meds, width=width, color=m_cols[m], alpha=0.82, label=m)
        ax.errorbar(pos, meds, yerr=[np.array(meds) - np.array(p25s), np.array(p75s) - np.array(meds)],
                    fmt="none", ecolor="black", elinewidth=1.1, capsize=3)
    ax.axhline(0, color="black", lw=1.2, ls="--")
    ax.set_xticks(x_reg)
    ax.set_xticklabels(["Maestrale Debole\n(n=81)", "Maestrale Forte\n(n=32)", "Maestrale Rotazione\n(n=8)"], fontsize=9.5)
    ax.set_ylabel("ΔPicco Giornaliero: Modello − Reale (kn, P50 ± IQR)")
    ax.set_title("Gap dei Modelli per Regime Etichettato (Tutto il 2026)\n(sottostima crescente da Debole → Forte → Rotazione)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_2026_separability_and_models.png"), dpi=150)
    plt.close()

    # --- FIG 3: Onset Timing (t_win_start) vs Morning t0 Drivers ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, xk, xlbl in [
        (axes[0], "inv300_vada", "Inversione Termica 0–300m Vada alle 07:00 (°C)"),
        (axes[1], "nw925_07h",   "Componente NW a 925 hPa alle 07:00 (kn)"),
    ]:
        for reg, col, mk in [("maestrale_forte", "#2563eb", "o"), ("maestrale_rotazione", "#7c3aed", "D")]:
            sub = m_str[m_str["regime"] == reg]
            ax.scatter(sub[xk], sub["win_start_h"], s=58, color=col, marker=mk, alpha=0.85, edgecolors="white", label=REG_META[reg][0])
        v = m_str[[xk, "win_start_h"]].dropna()
        rho = stats.spearmanr(v[xk], v["win_start_h"]).statistic if len(v) >= 10 else np.nan
        ax.set_title(f"Ora Inizio Finestra Vento vs {xk}\n(40 giorni Forte+Rot · Spearman ρ = {rho:+.2f})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(xlbl)
        ax.set_ylabel("Ora Inizio Finestra Vento (Ora Solare)")
        ax.set_yticks(range(11, 20))
        ax.set_yticklabels([f"{h:02d}:00" for h in range(11, 20)])
        ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_2026_onset_timing.png"), dpi=150)
    plt.close()

    # -----------------------------------------------------------------------
    # 5. WRITE REPORT
    # -----------------------------------------------------------------------
    L = []
    L.append("# Analisi Completa 2026 (201 Giorni Etichettati): Regimi Vada LaMMA × Profili `t0` & Modelli NWP")
    L.append("")
    L.append(f"- **Copertura DB:** `1 Apr – 19 Ott 2026` (**201 giorni** etichettati: `8 maestrale_rotazione`, `32 maestrale_forte`, `81 maestrale_debole`, `2 no_rotazione`, `78 altri_regimi`).")
    L.append(f"- **Copertura MeteoHub 2026:** `ICON-2I-ASSIM ML (07h)`: **{feat['inv300_vada'].notna().sum()}/201 gg** | `ICON-2I-ASSIM SURF (07h/13h)`: **{feat['ws925_07h'].notna().sum()}/201 gg** | `WRF 1.5 km`: **{feat['pk_WRF15'].notna().sum()}/201 gg** | `AR25/AR_HD/ICON`: **201/201 gg** | `MOLOCH 1.2 km (Mag–Lug)`: **{feat['pk_MOLOCH'].notna().sum()} gg**.")
    L.append("")

    L.append("## 1. Profilo Fisico `t0` delle 07:00 & Potere Discriminante (ROC-AUC Univariata)")
    L.append("")
    L.append("| Segnale `t0` / Modello | Debole (n=81) | Forte (n=32) | Rotazione (n=8) | Altri (n=78) | **AUC Forte+Rot vs Debole** | **AUC Rot vs Forte** | Corr. `ρ` con Ora Inizio |")
    L.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in sep_df.sort_values("auc_strong", ascending=False).iterrows():
        L.append(
            f"| {r['label']} | {r['med_deb']:+.2f} | {r['med_for']:+.2f} | {r['med_rot']:+.2f} | {r['med_alt']:+.2f} | "
            f"**{r['auc_strong']:.3f}** {r['dir_strong']} | **{r['auc_rot']:.3f}** {r['dir_rot']} | {r['rho_start']:+.2f} |"
        )
    L.append("")

    L.append("## 2. Gap dei Modelli per Regime Etichettato (Tutto il 2026 — `P50 [P25..P75]`)")
    L.append("")
    L.append("| Regime (n) | Reale Picco (1h) | AR25 ΔPicco | AR_HD ΔPicco | ICON ΔPicco | **WRF 1.5 km ΔPicco** | MOLOCH (Mag–Lug) | Gap in Finestra (`AR25 / ICON / WRF15`) |")
    L.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for reg in ["maestrale_rotazione", "maestrale_forte", "maestrale_debole", "no_rotazione", "altri_regimi"]:
        sub = feat[feat["regime"] == reg]
        def qfmt(col):
            s = sub[col].dropna()
            if len(s) < 2: return "—"
            q25, q50, q75 = np.percentile(s, [25, 50, 75])
            return f"**{q50:+.1f}** [{q25:+.1f}..{q75:+.1f}]"
        wg_str = " / ".join(f"{sub[f'wgap_{m}'].median():+.1f}" if sub[f"wgap_{m}"].notna().sum() >= 2 else "—" for m in ["AR25", "ICON", "WRF15"])
        L.append(
            f"| **{reg}** (n={len(sub)}) | {sub['obs_pk_1h'].median():.1f} kn | {qfmt('dpk_AR25')} | {qfmt('dpk_AR_HD')} | {qfmt('dpk_ICON')} | {qfmt('dpk_WRF15')} | {qfmt('dpk_MOLOCH')} | `{wg_str}` |"
        )
    L.append("")

    L.append("## 3. Dettaglio Completo di Tutti gli 8 Giorni `maestrale_rotazione` del 2026")
    L.append("")
    L.append("| Data | `t_rot` | Finestra | Picco Reale | AR25 | ICON | WRF 1.5km | MOLOCH | Inv 110m (07h) | Inv 300m (07h) | Shear 300m Off | NW 925 (07h) | Δws Gorg−Vada |")
    L.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in feat[feat["regime"] == "maestrale_rotazione"].sort_values("date").iterrows():
        f1 = lambda v: f"{v:+.1f}" if pd.notna(v) else "—"
        L.append(
            f"| `{r['date']}` | {r['t_rotazione']} | {r['t_win_start']}→{r['t_win_end']} | **{r['win_ws_peak_kn']:.1f} kn** | "
            f"{f1(r['dpk_AR25'])} | {f1(r['dpk_ICON'])} | **{f1(r['dpk_WRF15'])}** | {f1(r['dpk_MOLOCH'])} | "
            f"{f1(r['inv110_vada'])}°C | {f1(r['inv300_vada'])}°C | {f1(r['shear300_off'])}kn | {f1(r['nw925_07h'])}kn | {f1(r['dws_gorg_vada_07h'])}kn |"
        )
    L.append("")

    rep_path = os.path.join(OUT_DIR, "report_regimes_2026_full.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"DONE! Report saved to {rep_path}", flush=True)


if __name__ == "__main__":
    main()

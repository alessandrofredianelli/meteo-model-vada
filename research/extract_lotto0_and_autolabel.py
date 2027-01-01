import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")
OUT_DIR = os.path.join(BASE_DIR, "research", "output")
os.makedirs(OUT_DIR, exist_ok=True)

MS_TO_KN = 1.9438444924406


def hm_to_float(s):
    if pd.isna(s) or ":" not in str(s):
        return np.nan
    h, m = map(int, str(s).split(":"))
    return h + m / 60.0


def float_to_hm(val):
    if pd.isna(val):
        return ""
    tot_min = int(round(float(val) * 60 / 15.0) * 15)
    h = (tot_min // 60) % 24
    m = tot_min % 60
    return f"{h:02d}:{m:02d}"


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


def load_vada_full():
    obs = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
    obs["dt"] = pd.to_datetime(obs["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
    c_ws = next(c for c in obs.columns if "Vento_Media" in c)
    c_wg = next(c for c in obs.columns if "Vento_Massima" in c)
    c_wd = next(c for c in obs.columns if "Direzione" in c)
    c_p  = next(c for c in obs.columns if "Pressione" in c)
    c_rh = next(c for c in obs.columns if "Umidit" in c)
    c_r  = next(c for c in obs.columns if "Radiazione" in c)
    c_t  = next(c for c in obs.columns if "Temp" in c)

    df = pd.DataFrame({
        "dt": obs["dt"],
        "ws": pd.to_numeric(obs[c_ws], errors="coerce") * MS_TO_KN,
        "wg": pd.to_numeric(obs[c_wg], errors="coerce") * MS_TO_KN,
        "wd": pd.to_numeric(obs[c_wd], errors="coerce"),
        "p":  pd.to_numeric(obs[c_p], errors="coerce"),
        "rh": pd.to_numeric(obs[c_rh], errors="coerce"),
        "rad": pd.to_numeric(obs[c_r], errors="coerce"),
        "temp_c": pd.to_numeric(obs[c_t], errors="coerce"),
    }).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)

    df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["year"] = df["dt"].dt.year
    df["month"] = df["dt"].dt.month
    df["doy"] = df["dt"].dt.dayofyear
    df["h"] = df["dt"].dt.hour + df["dt"].dt.minute / 60.0
    df["gspread"] = df["wg"] - df["ws"]
    rad_rad = np.deg2rad(df["wd"])
    df["u"] = -df["ws"] * np.sin(rad_rad)
    df["v"] = -df["ws"] * np.cos(rad_rad)
    # 1h centered rolling mean (5 x 15min)
    df["ws1h"] = df["ws"].rolling(5, center=True, min_periods=3).mean()
    return df


def compute_clearsky_envelope(vada: pd.DataFrame):
    """Empirical 95th-percentile clear-sky cumulative radiation by DOY (rolling +/-10d window across 2022-2026)."""
    am = vada[(vada["h"] >= 7.0) & (vada["h"] <= 12.0)].groupby(["date", "doy"])["rad"].sum().reset_index(name="rad_am")
    pm = vada[(vada["h"] > 12.0) & (vada["h"] <= 16.5)].groupby(["date", "doy"])["rad"].sum().reset_index(name="rad_pm")
    cs_am, cs_pm = {}, {}
    for doy in range(1, 367):
        sub_a = am[(am["doy"] >= doy - 10) & (am["doy"] <= doy + 10)]["rad_am"]
        sub_p = pm[(pm["doy"] >= doy - 10) & (pm["doy"] <= doy + 10)]["rad_pm"]
        cs_am[doy] = float(sub_a.quantile(0.95)) if len(sub_a) >= 5 else np.nan
        cs_pm[doy] = float(sub_p.quantile(0.95)) if len(sub_p) >= 5 else np.nan
    return cs_am, cs_pm


def extract_lotto0_2026(vada: pd.DataFrame, db26: pd.DataFrame, cs_am: dict, cs_pm: dict) -> pd.DataFrame:
    print("\n=== [STEP 1] Extracting Lotto 0 (unused local 2026 features) ===", flush=True)
    nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
    nwp["dt"] = pd.to_datetime(nwp["time_solare"])
    nwp = nwp[(nwp["dt"] >= "2026-04-01") & (nwp["dt"] <= "2026-10-20")].drop_duplicates("dt").copy()
    nwp["date"] = nwp["dt"].dt.strftime("%Y-%m-%d")
    nwp["hour"] = nwp["dt"].dt.hour

    v26 = vada[(vada["dt"] >= "2026-04-01") & (vada["dt"] <= "2026-10-20")].copy()
    v26_by_d = {d: g for d, g in v26.groupby("date")}
    nwp_by_d = {d: g for d, g in nwp.groupby("date")}

    rows = []
    for _, r in db26.iterrows():
        d = r["date"]
        g = v26_by_d.get(d, pd.DataFrame())
        n = nwp_by_d.get(d, pd.DataFrame())
        rec = {"date": d, "regime": r["regime"]}

        if not g.empty:
            doy = int(g["doy"].iloc[0])
            def wmean(col, h0, h1):
                s = g[(g["h"] >= h0) & (g["h"] <= h1)][col].dropna()
                return float(s.mean()) if len(s) else np.nan
            def wmax(col, h0, h1):
                s = g[(g["h"] >= h0) & (g["h"] <= h1)][col].dropna()
                return float(s.max()) if len(s) else np.nan
            def wmin(col, h0, h1):
                s = g[(g["h"] >= h0) & (g["h"] <= h1)][col].dropna()
                return float(s.min()) if len(s) else np.nan

            # RH features
            rec["vada_rh_07h"] = wmean("rh", 6.5, 7.5)
            rec["vada_rh_09h"] = wmean("rh", 8.5, 9.5)
            rec["vada_rh_11h"] = wmean("rh", 10.5, 11.5)
            rec["vada_rh_15h"] = wmean("rh", 14.5, 15.5)
            rec["vada_drh_07_10"] = wmean("rh", 9.5, 10.5) - rec["vada_rh_07h"]
            rec["vada_drh_10_15"] = rec["vada_rh_15h"] - wmean("rh", 9.5, 10.5)
            rec["vada_rh_min_am"] = wmin("rh", 6.0, 11.0)

            # Gust & gust_spread (mixing onset)
            rec["vada_gspread_07_10"] = wmean("gspread", 7.0, 10.0)
            rec["vada_gspread_10_12"] = wmean("gspread", 10.0, 12.0)
            rec["vada_gspread_pm_max"] = wmax("gspread", 11.0, 19.0)
            ws_am = wmean("ws", 7.0, 10.0)
            rec["vada_gratio_07_10"] = (wmean("wg", 7.0, 10.0) / (ws_am + 1.0)) if pd.notna(ws_am) else np.nan

            # Radiation normalized to empirical clear-sky
            rad_am = float(g[(g["h"] >= 7.0) & (g["h"] <= 12.0)]["rad"].sum())
            rad_pm = float(g[(g["h"] > 12.0) & (g["h"] <= 16.5)]["rad"].sum())
            rec["vada_rad_am_mj"] = rad_am / 1e6
            rec["vada_rad_cs_am"] = rad_am / cs_am[doy] if cs_am.get(doy, 0) > 0 else np.nan
            rec["vada_rad_cs_pm"] = rad_pm / cs_pm[doy] if cs_pm.get(doy, 0) > 0 else np.nan

            # Pressure trajectory
            rec["vada_p_06h"] = wmean("p", 5.5, 6.5)
            rec["vada_p_09h"] = wmean("p", 8.5, 9.5)
            rec["vada_p_12h"] = wmean("p", 11.5, 12.5)
            rec["vada_dp_06_09"] = rec["vada_p_09h"] - rec["vada_p_06h"]
            rec["vada_dp_09_12"] = rec["vada_p_12h"] - rec["vada_p_09h"]
            rec["vada_dp_06_15"] = wmean("p", 14.5, 15.5) - rec["vada_p_06h"]

            # Morning observed wind trajectory (06-10h)
            am = g[(g["h"] >= 6.0) & (g["h"] <= 10.0)]
            rec["vada_ws_am_mean"] = float(am["ws"].mean()) if len(am) else np.nan
            rec["vada_ws_am_max"]  = float(am["ws"].max()) if len(am) else np.nan
            rec["vada_u_am"]       = float(am["u"].mean()) if len(am) else np.nan
            rec["vada_v_am"]       = float(am["v"].mean()) if len(am) else np.nan
            rec["vada_ne_am_frac"] = float(am["wd"].between(20, 115).mean()) if len(am) else np.nan
            rec["vada_nw_am_frac"] = float(am["wd"].between(270, 345).mean()) if len(am) else np.nan
            rec["vada_ws_09_10"]   = wmean("ws", 9.0, 10.0)

        if not n.empty:
            for tag, suf in [("AR25", "meteofrance_arome_france"), ("ICON", "italia_meteo_arpae_icon_2i")]:
                def nmean(var, h0, h1):
                    col = f"{var}_{suf}"
                    if col not in n.columns:
                        return np.nan
                    s = pd.to_numeric(n[(n["hour"] >= h0) & (n["hour"] <= h1)][col], errors="coerce").dropna()
                    return float(s.mean()) if len(s) else np.nan
                def nmax(var, h0, h1):
                    col = f"{var}_{suf}"
                    if col not in n.columns:
                        return np.nan
                    s = pd.to_numeric(n[(n["hour"] >= h0) & (n["hour"] <= h1)][col], errors="coerce").dropna()
                    return float(s.max()) if len(s) else np.nan

                rec[f"gust_pk_{tag}"]    = nmax("wind_gusts_10m", 10, 20)
                rec[f"ws_pk_{tag}"]      = nmax("wind_speed_10m", 10, 20)
                rec[f"gspread_pk_{tag}"] = rec[f"gust_pk_{tag}"] - rec[f"ws_pk_{tag}"]
                rec[f"t2m_07_{tag}"]     = nmean("temperature_2m", 6, 8)
                rec[f"t2m_14_{tag}"]     = nmean("temperature_2m", 13, 15)
                rec[f"dt_diurn_{tag}"]   = rec[f"t2m_14_{tag}"] - rec[f"t2m_07_{tag}"]
                rec[f"mslp_07_{tag}"]    = nmean("pressure_msl", 6, 8)
                rec[f"dmslp_07_15_{tag}"] = nmean("pressure_msl", 14, 16) - rec[f"mslp_07_{tag}"]
                rec[f"rad_am_{tag}"]     = nmean("shortwave_radiation", 7, 12)
                rec[f"cld_am_{tag}"]     = nmean("cloud_cover", 7, 12)
                rec[f"cld_pm_{tag}"]     = nmean("cloud_cover", 12, 18)

        rows.append(rec)

    out = pd.DataFrame(rows)
    out_path = os.path.join(DATA_DIR, "vada_lotto0_local_2026.parquet")
    out.to_parquet(out_path, index=False)
    print(f"Saved {out_path} ({len(out)} rows, {len(out.columns)} cols)", flush=True)

    # Quick univariate ROC-AUC scan on unused Lotto 0 features
    fcols = [c for c in out.columns if c not in ("date", "regime")]
    for title, pos_set, neg_set in [
        ("ROTAZIONE vs FORTE", {"maestrale_rotazione"}, {"maestrale_forte"}),
        ("FORTE+ROT vs DEBOLE", {"maestrale_rotazione", "maestrale_forte"}, {"maestrale_debole"}),
        ("MAESTRALE vs ALTRI", {"maestrale_rotazione", "maestrale_forte", "maestrale_debole"}, {"altri_regimi"}),
    ]:
        sub = out[out["regime"].isin(pos_set | neg_set)].copy()
        y = sub["regime"].isin(pos_set).astype(int).values
        scored = []
        for c in fcols:
            auc, dirc = safe_auc(y, sub[c].values)
            if pd.notna(auc):
                scored.append((auc, dirc, c, sub[y == 1][c].median(), sub[y == 0][c].median()))
        scored.sort(reverse=True)
        print(f"\n  Top Lotto 0 features for {title}:")
        for auc, dirc, c, m1, m0 in scored[:8]:
            print(f"    AUC={auc:.3f} ({dirc}) | {c:22s} | pos_med={m1:7.2f} vs neg_med={m0:7.2f}")

    return out


def extract_curve_features(vada: pd.DataFrame) -> pd.DataFrame:
    """Extract day-level observed Vada wind curve features + automatic timing detection for 2022-2026 Apr-Oct."""
    sub = vada[vada["month"].between(4, 10)].copy()
    rows = []
    for d, g in sub.groupby("date"):
        g = g.sort_values("h")
        if len(g) < 60:
            continue
        wd_valid_frac = float(g["wd"].notna().mean())
        am = g[(g["h"] >= 5.5) & (g["h"] <= 10.75)]
        pm = g[(g["h"] >= 11.0) & (g["h"] <= 19.75)]

        # True Maestrale sector [285, 345] vs Ponente [260, 284] vs Libeccio/Scirocco [150, 259]
        is_nw_pm   = pm["wd"].between(285, 345)
        is_nw_broad = pm["wd"].between(265, 350)
        is_pon_pm  = pm["wd"].between(260, 284)
        is_nw_am   = am["wd"].between(285, 345)
        is_wsw_am  = am["wd"].between(220, 315)
        is_ne_am   = am["wd"].between(15, 120)
        is_ne_pm   = pm["wd"].between(15, 120)
        is_sw_pm   = pm["wd"].between(150, 259)

        nw_pm = pm[is_nw_pm]
        nw_br = pm[is_nw_broad]
        ne_am = am[is_ne_am]
        ne_pm = pm[is_ne_pm]
        wsw_am = am[is_wsw_am]

        nw_pm_max1h = float(nw_pm["ws1h"].max()) if len(nw_pm) and nw_pm["ws1h"].notna().any() else 0.0
        nw_pm_max   = float(nw_pm["ws"].max()) if len(nw_pm) else 0.0
        nw_pm_wgmax = float(nw_pm["wg"].max()) if len(nw_pm) else 0.0
        nw_pm_p75   = float(nw_pm["ws"].quantile(0.75)) if len(nw_pm) else 0.0
        nw_pm_hrs   = float(len(nw_pm) * 0.25)
        nw_pm_hrs12 = float((nw_pm["ws"] >= 12.0).sum() * 0.25)
        nw_pm_hrs14 = float((nw_pm["ws"] >= 14.0).sum() * 0.25)
        nw_pm_hrs16 = float((nw_pm["ws"] >= 16.0).sum() * 0.25)

        ne_am_max   = float(ne_am["ws"].max()) if len(ne_am) else 0.0
        ne_am_mean  = float(ne_am["ws"].mean()) if len(ne_am) else 0.0
        ne_am_p75   = float(ne_am["ws"].quantile(0.75)) if len(ne_am) else 0.0
        ne_pm_max   = float(ne_pm["ws"].max()) if len(ne_pm) else 0.0
        ne_pm_frac  = float(is_ne_pm.mean()) if len(pm) else 0.0

        nw_pm_frac  = float(is_nw_pm.mean()) if len(pm) else 0.0
        pon_pm_frac = float(is_pon_pm.mean()) if len(pm) else 0.0
        nw_am_frac  = float(is_nw_am.mean()) if len(am) else 0.0
        ne_am_frac  = float(is_ne_am.mean()) if len(am) else 0.0
        sw_pm_frac  = float(is_sw_pm.mean()) if len(pm) else 0.0
        wsw_am_ws   = float(wsw_am["ws"].mean()) if len(wsw_am) >= 4 else 0.0
        am_ws_med   = float(am["ws"].median()) if len(am) else 0.0

        # Circular median-ish PM direction (weighted by speed)
        pm_v = pm.dropna(subset=["wd", "ws"])
        if len(pm_v):
            u_pm = (-pm_v["ws"] * np.sin(np.deg2rad(pm_v["wd"]))).mean()
            v_pm = (-pm_v["ws"] * np.cos(np.deg2rad(pm_v["wd"]))).mean()
            wd_pm_vec = float((np.degrees(np.arctan2(-u_pm, -v_pm)) + 360.0) % 360.0)
        else:
            wd_pm_vec = np.nan
        # Cosine alignment with 305 deg (pure Maestrale)
        align_305 = float(np.cos(np.deg2rad(wd_pm_vec - 305.0))) if pd.notna(wd_pm_vec) else -1.0

        # Detect rotation time: first persistent NW (at least 3 of next 4 steps in [280, 345] and ws >= 8 kn) after 09:00
        t_rot = np.nan
        rot_post_jump = 0.0
        post9 = g[(g["h"] >= 9.0) & (g["h"] <= 19.0)].reset_index(drop=True)
        if len(post9) >= 5 and wd_valid_frac >= 0.5:
            nw_arr = post9["wd"].between(280, 345).values
            ws_arr = post9["ws"].values
            h_arr  = post9["h"].values
            for i in range(len(post9) - 3):
                if nw_arr[i] and nw_arr[i:i+4].sum() >= 3 and np.nanmean(ws_arr[i:i+4]) >= 8.0:
                    pre = g[(g["h"] >= 6.0) & (g["h"] < h_arr[i])]
                    if len(pre) >= 4 and pre["wd"].between(280, 345).mean() < 0.35:
                        t_rot = float(h_arr[i])
                        pre1 = g[(g["h"] >= h_arr[i] - 1.5) & (g["h"] < h_arr[i])]["ws"]
                        post3 = g[(g["h"] >= h_arr[i]) & (g["h"] <= h_arr[i] + 3.0) & g["wd"].between(280, 345)]["ws"]
                        if len(pre1) and len(post3):
                            rot_post_jump = float(post3.max() - pre1.min())
                    break

        # Detect interest window (start & end): sustained NW >= 12 kn, trimmed +15 min start / -15 min end per user feedback
        t_ws, t_we = np.nan, np.nan
        if wd_valid_frac >= 0.5:
            win_cand = g[(g["h"] >= 9.0) & (g["h"] <= 20.5) & g["wd"].between(280, 345) & ((g["ws"] >= 12.0) | (g["ws1h"] >= 12.0))]
            if len(win_cand) >= 3:
                ws_raw = float(win_cand["h"].iloc[0])
                we_raw = float(win_cand["h"].iloc[-1])
                if we_raw - ws_raw >= 0.75:
                    t_ws = ws_raw + 0.25
                    t_we = we_raw - 0.25
                else:
                    t_ws, t_we = ws_raw, we_raw

        # Additional features for user domain rules:
        # (a) Max contiguous NW block duration in PM (hours) & N-NE/NW alternation
        nw_pm_seq = is_nw_pm.values
        max_nw_run = 0
        cur_run = 0
        for v in nw_pm_seq:
            if v:
                cur_run += 1
                if cur_run > max_nw_run:
                    max_nw_run = cur_run
            else:
                cur_run = 0
        max_nw_run_h = max_nw_run * 0.25

        # (b) Pre-16:30 afternoon Maestrale (11:00-16:30) vs late-only (>=16:30)
        pm_early = g[(g["h"] >= 11.0) & (g["h"] < 16.5)]
        nw_early = pm_early[pm_early["wd"].between(285, 345)]
        nw_early_frac = float(len(nw_early) / max(len(pm_early), 1))
        nw_early_max  = float(nw_early["ws"].max()) if len(nw_early) else 0.0
        # Broad N-NE sector [350..360 or 0..115] in PM for alternating N-NE / NW detection
        is_nne_pm = pm["wd"].between(0, 115) | (pm["wd"] >= 346)
        nne_pm_frac = float(is_nne_pm.mean()) if len(pm) else 0.0
        nne_pm_max  = float(pm[is_nne_pm]["ws"].max()) if is_nne_pm.any() else 0.0

        other_pm_max = float(pm[~is_nw_pm]["ws"].max()) if (~is_nw_pm).any() else 0.0

        rows.append({
            "date": d,
            "year": int(g["year"].iloc[0]),
            "month": int(g["month"].iloc[0]),
            "wd_valid_frac": wd_valid_frac,
            "nw_pm_frac": nw_pm_frac,
            "pon_pm_frac": pon_pm_frac,
            "align_305": align_305,
            "nw_pm_hrs": nw_pm_hrs,
            "nw_pm_max1h": nw_pm_max1h,
            "nw_pm_max": nw_pm_max,
            "nw_pm_wgmax": nw_pm_wgmax,
            "nw_pm_p75": nw_pm_p75,
            "nw_pm_hrs12": nw_pm_hrs12,
            "nw_pm_hrs14": nw_pm_hrs14,
            "nw_pm_hrs16": nw_pm_hrs16,
            "max_nw_run_h": max_nw_run_h,
            "nw_early_frac": nw_early_frac,
            "nw_early_max": nw_early_max,
            "nne_pm_frac": nne_pm_frac,
            "nne_pm_max": nne_pm_max,
            "ne_am_frac": ne_am_frac,
            "ne_am_max": ne_am_max,
            "ne_am_mean": ne_am_mean,
            "ne_am_p75": ne_am_p75,
            "ne_pm_frac": ne_pm_frac,
            "ne_pm_max": ne_pm_max,
            "nw_am_frac": nw_am_frac,
            "sw_pm_frac": sw_pm_frac,
            "wsw_am_ws": wsw_am_ws,
            "am_ws_med": am_ws_med,
            "other_pm_max": other_pm_max,
            "rot_post_jump": rot_post_jump,
            "t_rot_auto": t_rot,
            "t_ws_auto": t_ws,
            "t_we_auto": t_we,
            "has_temp_c": float(g["temp_c"].notna().mean()),
        })
    return pd.DataFrame(rows)


def apply_user_rules(pred_class: str, p: np.ndarray, row: pd.Series, cls_to_idx: dict) -> tuple[str, np.ndarray]:
    """Apply the 4 explicit domain rules given by the user."""
    p = p.copy()
    # Rule 1: Pure strong persistent Grecale OR alternating N-NE with brief NW stretches -> no_rotazione
    is_pure_norot = (row["ne_am_max"] >= 18.0 and row["ne_pm_frac"] >= 0.45 and row["nw_pm_frac"] <= 0.08)
    is_alt_norot  = (
        row["ne_am_frac"] >= 0.35 and row["ne_am_max"] >= 13.0
        and row["nne_pm_frac"] >= 0.40 and 0.05 <= row["nw_pm_frac"] <= 0.35
        and row["max_nw_run_h"] <= 2.0
    )
    if is_pure_norot or is_alt_norot:
        p[cls_to_idx["no_rotazione"]] = max(p[cls_to_idx["no_rotazione"]], 0.80)
        p /= p.sum()
        return "no_rotazione", p

    # Rule 2: Weak all afternoon and Maestrale arrives only around ~17:00 -> altri_regimi
    if pred_class in ("maestrale_debole", "maestrale_forte", "maestrale_rotazione"):
        if row["nw_early_frac"] < 0.08 and row["nw_early_max"] < 7.5 and row["nw_pm_frac"] < 0.40:
            p[cls_to_idx["altri_regimi"]] = max(p[cls_to_idx["altri_regimi"]], 0.75)
            p /= p.sum()
            return "altri_regimi", p

    # Rule 3: Maestrale that climbs >= 15 kn even briefly -> maestrale_forte (unless already maestrale_rotazione)
    if pred_class == "maestrale_debole" and row["nw_pm_max"] >= 15.2 and row["nw_pm_max1h"] >= 14.3 and row["nw_pm_frac"] >= 0.50:
        p[cls_to_idx["maestrale_forte"]] = max(p[cls_to_idx["maestrale_forte"]], 0.70)
        p /= p.sum()
        return "maestrale_forte", p

    return pred_class, p


def run_autolabel(vada: pd.DataFrame, db26: pd.DataFrame):
    print("\n=== [STEP 2] Auto-labelling 2023-2025 with user domain rules + 2026 LOO-CV ===", flush=True)
    cf = extract_curve_features(vada)
    cf26 = pd.merge(db26[["date", "regime", "t_rotazione", "t_win_start", "t_win_end"]], cf, on="date", how="inner")

    CLASSES = ["altri_regimi", "maestrale_debole", "maestrale_forte", "maestrale_rotazione", "no_rotazione"]
    FEATS = [
        "nw_pm_frac", "pon_pm_frac", "align_305", "nw_pm_hrs", "nw_pm_max1h", "nw_pm_max", "nw_pm_p75",
        "nw_pm_hrs12", "nw_pm_hrs14", "nw_pm_hrs16", "max_nw_run_h", "nw_early_frac", "nne_pm_frac",
        "ne_am_frac", "ne_am_max", "ne_am_mean", "ne_pm_frac", "ne_pm_max",
        "nw_am_frac", "sw_pm_frac", "wsw_am_ws", "am_ws_med", "other_pm_max", "rot_post_jump",
    ]
    W = np.array([2.5, 1.8, 2.0, 1.5, 2.6, 1.5, 1.5, 1.8, 1.8, 1.2, 1.5, 1.6, 1.5, 1.3, 2.2, 1.6, 1.8, 2.0, 1.2, 1.4, 2.0, 1.5, 1.2, 1.5])

    X26 = cf26[FEATS].values.astype(float)
    y26 = cf26["regime"].values
    cls_to_idx = {c: idx for idx, c in enumerate(CLASSES)}

    loo_preds = []
    loo_probs = np.zeros((len(cf26), len(CLASSES)))
    for i in range(len(cf26)):
        mask = np.ones(len(cf26), dtype=bool)
        mask[i] = False
        mu = np.nanmean(X26[mask], axis=0)
        sd = np.where(np.nanstd(X26[mask], axis=0) < 1e-6, 1.0, np.nanstd(X26[mask], axis=0))
        Ztr = np.nan_to_num((X26[mask] - mu) / sd, nan=0.0) * W
        Zte = np.nan_to_num((X26[i:i+1] - mu) / sd, nan=0.0) * W
        dists = np.linalg.norm(Ztr - Zte[0], axis=1)
        nn = np.argsort(dists)[:9]
        w = 1.0 / (dists[nn] + 0.15)
        p = np.zeros(len(CLASSES))
        for j, wn in zip(nn, w):
            p[cls_to_idx[y26[mask][j]]] += wn
        p /= p.sum()
        pred = CLASSES[int(np.argmax(p))]
        pred, p = apply_user_rules(pred, p, cf26.iloc[i], cls_to_idx)
        loo_probs[i] = p
        loo_preds.append(pred)

    cf26["pred_loo"] = loo_preds
    cf26["conf_loo"] = loo_probs.max(axis=1)

    acc = (cf26["pred_loo"] == cf26["regime"]).mean()
    print(f"  2026 LOO-CV overall accuracy: {acc*100:.1f}% ({(cf26['pred_loo']==cf26['regime']).sum()}/{len(cf26)})", flush=True)
    cm = pd.crosstab(cf26["regime"], cf26["pred_loo"], margins=True)
    print("\n  LOO-CV Confusion Matrix (rows=True, cols=Pred):")
    print(cm.to_string())

    # Validate automated timing against user labels on 2026
    rot_sub = cf26[cf26["regime"] == "maestrale_rotazione"].copy()
    rot_sub["t_rot_true"] = rot_sub["t_rotazione"].apply(hm_to_float)
    rot_err = (rot_sub["t_rot_auto"] - rot_sub["t_rot_true"]).abs() * 60.0
    print(f"\n  Auto t_rotazione MAE on 8 rotation days: {rot_err.mean():.0f} min (valid={rot_err.notna().sum()}/8)")

    win_sub = cf26[cf26["regime"].isin(["maestrale_rotazione", "maestrale_forte"])].copy()
    win_sub["ws_true"] = win_sub["t_win_start"].apply(hm_to_float)
    win_sub["we_true"] = win_sub["t_win_end"].apply(hm_to_float)
    ws_err = (win_sub["t_ws_auto"] - win_sub["ws_true"]).abs() * 60.0
    we_err = (win_sub["t_we_auto"] - win_sub["we_true"]).abs() * 60.0
    print(f"  Auto window (+15/-15 trim) start MAE: {ws_err.mean():.0f} min | end MAE: {we_err.mean():.0f} min (valid={ws_err.notna().sum()}/{len(win_sub)})")

    # Predict 2022-2025
    cf_hist = cf[cf["year"].between(2022, 2025)].copy().reset_index(drop=True)
    mu = np.nanmean(X26, axis=0)
    sd = np.where(np.nanstd(X26, axis=0) < 1e-6, 1.0, np.nanstd(X26, axis=0))
    Ztr = np.nan_to_num((X26 - mu) / sd, nan=0.0) * W
    Zte = np.nan_to_num((cf_hist[FEATS].values.astype(float) - mu) / sd, nan=0.0) * W

    preds, confs, p_rot, p_norot = [], [], [], []
    for i in range(len(cf_hist)):
        row = cf_hist.iloc[i]
        if row["wd_valid_frac"] < 0.50:
            preds.append("wd_missing")
            confs.append(0.0)
            p_rot.append(0.0)
            p_norot.append(0.0)
            continue
        dists = np.linalg.norm(Ztr - Zte[i], axis=1)
        nn = np.argsort(dists)[:9]
        w = 1.0 / (dists[nn] + 0.15)
        p = np.zeros(len(CLASSES))
        for j, wn in zip(nn, w):
            p[cls_to_idx[y26[j]]] += wn
        p /= p.sum()
        pred = CLASSES[int(np.argmax(p))]
        pred, p = apply_user_rules(pred, p, row, cls_to_idx)
        preds.append(pred)
        confs.append(float(p.max()))
        p_rot.append(float(p[cls_to_idx["maestrale_rotazione"]]))
        p_norot.append(float(p[cls_to_idx["no_rotazione"]]))

    cf_hist["regime"] = preds
    cf_hist["confidence"] = np.round(confs, 3)
    cf_hist["p_rot"] = np.round(p_rot, 3)
    cf_hist["p_norot"] = np.round(p_norot, 3)
    cf_hist["source"] = np.where(cf_hist["regime"] == "wd_missing", "missing_wd_sensor", "auto_2023_2025_v2rules")

    cf_hist["t_rotazione"] = np.where(cf_hist["regime"] == "maestrale_rotazione", cf_hist["t_rot_auto"].apply(float_to_hm), "")
    cf_hist["t_win_start"] = np.where(cf_hist["regime"].isin(["maestrale_rotazione", "maestrale_forte"]), cf_hist["t_ws_auto"].apply(float_to_hm), "")
    cf_hist["t_win_end"]   = np.where(cf_hist["regime"].isin(["maestrale_rotazione", "maestrale_forte"]), cf_hist["t_we_auto"].apply(float_to_hm), "")

    cf_hist["needs_review"] = (
        cf_hist["regime"].isin(["maestrale_rotazione", "no_rotazione"])
        | (cf_hist["p_rot"] >= 0.20)
        | ((cf_hist["confidence"] < 0.60) & cf_hist["regime"].isin(["maestrale_forte", "maestrale_debole"]))
    )

    print("\n  Predicted 2022-2025 Apr-Oct counts by year and regime (v2 rules):")
    print(pd.crosstab(cf_hist["year"], cf_hist["regime"], margins=True).to_string())

    gold = db26.copy()
    gold["year"] = pd.to_datetime(gold["date"]).dt.year
    gold["confidence"] = 1.0
    gold["source"] = "user_manual_2026"
    gold["needs_review"] = False

    keep_cols = ["date", "year", "regime", "t_rotazione", "t_win_start", "t_win_end", "confidence", "source", "needs_review"]
    for c in keep_cols:
        if c not in gold.columns:
            gold[c] = ""
    combined = pd.concat([cf_hist[keep_cols], gold[keep_cols]], ignore_index=True).sort_values("date").reset_index(drop=True)
    out_auto = os.path.join(DATA_DIR, "vada_lamma_regimes_db_2022_2026_auto.csv")
    combined.to_csv(out_auto, index=False)
    print(f"  [SAVED] {out_auto} ({len(combined)} days total)")

    rev = cf_hist[cf_hist["needs_review"]].sort_values(["year", "regime", "date"])[
        ["date", "year", "regime", "confidence", "p_rot", "nw_pm_max1h", "ne_am_max", "nw_pm_frac", "t_rotazione", "t_win_start", "t_win_end"]
    ]
    rev_path = os.path.join(OUT_DIR, "review_shortlist_2022_2025.csv")
    rev.to_csv(rev_path, index=False)
    print(f"  [SAVED] {rev_path} ({len(rev)} flagged days)")
    return combined, cf_hist


if __name__ == "__main__":
    vada = load_vada_full()
    db26 = pd.read_csv(os.path.join(DATA_DIR, "vada_lamma_regimes_db_2026.csv"))
    cs_am, cs_pm = compute_clearsky_envelope(vada)
    extract_lotto0_2026(vada, db26, cs_am, cs_pm)
    run_autolabel(vada, db26)

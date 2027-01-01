"""
Caricatore Causale Osservazioni Live / Storiche 2025-2026 (Vada LaMMA + CFR Gorgona & Cecina)
=============================================================================================
Unifica in formato strettamente causale (Ora Solare Italiana `Etc/GMT-1`, passo 15m -> 1h):
  1. Vada LaMMA 3950 (`data_lake/VADA_(LAMMA).csv` + `data/live/vada_lamma_15m.csv`)
  2. CFR Gorgona `TOS11000107` (`data_lake/cfr/gorgona_anemo_2025/2026.csv`, `termo_2025/2026.csv`)
  3. CFR Cecina `TOS11000002` (`data_lake/cfr/cecina_anemo_2025/2026.csv`, `termo_2025/2026.csv`,
     `barometro_TOS11000002.csv` + `data/live/sentinels_15m.csv` per Dic 2026)

Produce una tabella oraria compatta (salvata in `data_lake/sentinels_hourly_2025_2026.parquet`)
usata sia dal Router Layer 0 (aggiornamento causale ai checkpoint 07:00, 08:30, 11:00 e rolling 1h)
sia dal modulo `Safety Override`.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg
import features_and_regimes as far


def _load_cfr_anemo(paths: list[str], prefix: str) -> pd.DataFrame:
    frames = []
    for p in paths:
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, sep=";")
        dt = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        raw = df.iloc[:, 1].astype(str).str.strip()
        parts = raw.str.split("/", n=1, expand=True)
        ws_ms = pd.to_numeric(parts[0].str.replace(",", ".", regex=False), errors="coerce")
        wd_deg = pd.to_numeric(parts[1].str.replace(",", ".", regex=False), errors="coerce") if parts.shape[1] > 1 else np.nan
        out = pd.DataFrame({
            "dt": dt,
            f"{prefix}_ws_kn": ws_ms * cfg.MS_TO_KN,
            f"{prefix}_wd_deg": wd_deg.where((wd_deg >= 0) & (wd_deg <= 360)),
        }).dropna(subset=["dt"])
        frames.append(out)
    if not frames:
        return pd.DataFrame(columns=["dt", f"{prefix}_ws_kn", f"{prefix}_wd_deg"])
    res = pd.concat(frames, ignore_index=True).drop_duplicates("dt").sort_values("dt")
    return res[(res["dt"] >= cfg.STUDY_START_DATE) & (res["dt"] <= f"{cfg.STUDY_END_DATE} 23:59:59")].reset_index(drop=True)


def _load_cfr_termo(paths: list[str], col_name: str) -> pd.DataFrame:
    frames = []
    for p in paths:
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, sep=";")
        dt = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        val = pd.to_numeric(df.iloc[:, 1].astype(str).str.replace(",", ".", regex=False), errors="coerce")
        frames.append(pd.DataFrame({"dt": dt, col_name: val}).dropna(subset=["dt"]))
    if not frames:
        return pd.DataFrame(columns=["dt", col_name])
    res = pd.concat(frames, ignore_index=True).drop_duplicates("dt").sort_values("dt")
    return res[(res["dt"] >= cfg.STUDY_START_DATE) & (res["dt"] <= f"{cfg.STUDY_END_DATE} 23:59:59")].reset_index(drop=True)


def _load_cfr_baro(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=["dt", "cec_p_hpa"])
    df = pd.read_csv(path, sep="\t")
    dt = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    val = pd.to_numeric(df.iloc[:, 1].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    res = pd.DataFrame({"dt": dt, "cec_p_hpa": val.where((val >= 950) & (val <= 1060))}).dropna(subset=["dt"])
    res = res.drop_duplicates("dt").sort_values("dt")
    return res[(res["dt"] >= cfg.STUDY_START_DATE) & (res["dt"] <= f"{cfg.STUDY_END_DATE} 23:59:59")].reset_index(drop=True)


def _load_live_sentinels_dec2026() -> pd.DataFrame:
    """Supplement Dec 2026 Cecina/mesoscale sentinels from tracked `data/live/sentinels_15m.csv`."""
    p = os.path.join(cfg.LIVE_DATA_DIR, "sentinels_15m.csv")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["dt", "cec_ws_kn", "cec_wd_deg", "cec_t_c"])
    df = pd.read_csv(p)
    df["dt"] = pd.to_datetime(df["time_solare"], errors="coerce")
    df = df[(df["dt"] >= "2026-12-01") & (df["dt"] <= "2026-12-31 23:59:59")].copy()
    cec = df[df["code"] == "TOS11000002"].copy()
    if cec.empty:
        return pd.DataFrame(columns=["dt", "cec_ws_kn", "cec_wd_deg", "cec_t_c"])
    out = pd.DataFrame({
        "dt": cec["dt"],
        "cec_ws_kn": pd.to_numeric(cec["ws_kn"], errors="coerce"),
        "cec_wd_deg": pd.to_numeric(cec["wd_deg"], errors="coerce"),
        "cec_t_c": pd.to_numeric(cec["temp_c"], errors="coerce"),
    }).drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    return out


def _hourly_wind_agg(df15: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """
    Causal hourly aggregation: hour H contains 15-min readings in (H-1h, H]
    so that at cutoff time `H:00` (e.g. 07:00), row `07:00` ONLY uses readings <= 07:00!
    Wait: for alignment with hourly grid `time_solare`, we compute causal trailing 1h
    ending at `time_solare` (slots in `[time_solare - 45m, time_solare]`, 4 slots max).
    """
    if df15.empty:
        return pd.DataFrame(columns=["time_solare", f"{prefix}_ws_1h", f"{prefix}_wd_1h",
                                     f"{prefix}_nw_1h", f"{prefix}_ne_1h", f"{prefix}_sw_1h", f"{prefix}_se_1h"])
    d = df15.copy()
    # Map each 15m stamp to the earliest integer hour >= dt (strictly causal: 06:15..07:00 -> 07:00)
    d["time_solare"] = d["dt"].dt.ceil("h")
    ws = d[f"{prefix}_ws_kn"].values
    wd = d[f"{prefix}_wd_deg"].values
    u, v = far.wind_uv_from_ws_wd(ws, wd)
    d["_u"] = u
    d["_v"] = v
    d["_nw"] = far.wind_proj_from_dir(ws, wd, 305.0)
    d["_ne"] = far.wind_proj_from_dir(ws, wd, 55.0)
    d["_sw"] = far.wind_proj_from_dir(ws, wd, 235.0)
    d["_se"] = far.wind_proj_from_dir(ws, wd, 155.0)
    g = d.groupby("time_solare", as_index=False).agg(
        ws_mean=(f"{prefix}_ws_kn", "mean"),
        u_mean=("_u", "mean"),
        v_mean=("_v", "mean"),
        nw_mean=("_nw", "mean"),
        ne_mean=("_ne", "mean"),
        sw_mean=("_sw", "mean"),
        se_mean=("_se", "mean"),
    )
    g["wd_vec"] = np.where(
        np.isfinite(g["u_mean"]) & np.isfinite(g["v_mean"]),
        (np.degrees(np.arctan2(-g["u_mean"], -g["v_mean"])) + 360.0) % 360.0,
        np.nan,
    )
    return g.rename(columns={
        "ws_mean": f"{prefix}_ws_1h",
        "wd_vec": f"{prefix}_wd_1h",
        "nw_mean": f"{prefix}_nw_1h",
        "ne_mean": f"{prefix}_ne_1h",
        "sw_mean": f"{prefix}_sw_1h",
        "se_mean": f"{prefix}_se_1h",
    })[["time_solare", f"{prefix}_ws_1h", f"{prefix}_wd_1h",
        f"{prefix}_nw_1h", f"{prefix}_ne_1h", f"{prefix}_sw_1h", f"{prefix}_se_1h"]]


def build_causal_sentinels_15m_and_hourly(force: bool = False) -> pd.DataFrame:
    """
    Build strictly causal hourly sentinel table (ending at `time_solare`, so timestamp H:00
    only uses 15m observations in `(H-1h, H]`, zero future lookahead!) for 2025-2026.
    Also builds half-hour causal snapshots at `08:30` for checkpoint `T_0830`!
    """
    out_path = os.path.join(cfg.DATA_LAKE_DIR, "sentinels_causal_2025_2026.parquet")
    if os.path.exists(out_path) and not force:
        return pd.read_parquet(out_path)

    cfr_dir = os.path.join(cfg.DATA_LAKE_DIR, "cfr")
    vada_15 = far.load_vada_obs_15m()

    gorg_w = _load_cfr_anemo([
        os.path.join(cfr_dir, "gorgona_anemo_2025.csv"),
        os.path.join(cfr_dir, "gorgona_anemo_2026.csv"),
    ], "gorg")
    gorg_t = _load_cfr_termo([
        os.path.join(cfr_dir, "gorgona_termo_2025.csv"),
        os.path.join(cfr_dir, "gorgona_termo_2026.csv"),
    ], "gorg_t_c")

    cec_w = _load_cfr_anemo([
        os.path.join(cfr_dir, "cecina_anemo_2025.csv"),
        os.path.join(cfr_dir, "cecina_anemo_2026.csv"),
    ], "cec")
    cec_t = _load_cfr_termo([
        os.path.join(cfr_dir, "cecina_termo_2025.csv"),
        os.path.join(cfr_dir, "cecina_termo_2026.csv"),
    ], "cec_t_c")
    cec_p = _load_cfr_baro(os.path.join(cfr_dir, "barometro_TOS11000002.csv"))

    # Merge Dec 2026 live sentinels into Cecina where archive ends
    live_cec = _load_live_sentinels_dec2026()
    if not live_cec.empty:
        max_w = cec_w["dt"].max() if not cec_w.empty else pd.Timestamp("2025-01-01")
        lw = live_cec[live_cec["dt"] > max_w][["dt", "cec_ws_kn", "cec_wd_deg"]]
        cec_w = pd.concat([cec_w, lw], ignore_index=True).drop_duplicates("dt").sort_values("dt")
        max_t = cec_t["dt"].max() if not cec_t.empty else pd.Timestamp("2025-01-01")
        lt = live_cec[live_cec["dt"] > max_t][["dt", "cec_t_c"]]
        cec_t = pd.concat([cec_t, lt], ignore_index=True).drop_duplicates("dt").sort_values("dt")

    # Build master 15-minute timeline (2025-01-01 00:00 .. 2026-12-31 23:45)
    idx_15 = pd.date_range(f"{cfg.STUDY_START_DATE} 00:00:00", f"{cfg.STUDY_END_DATE} 23:45:00", freq="15min")
    m15 = pd.DataFrame({"dt": idx_15})

    # Merge Vada 15m
    v_sub = vada_15[["dt", "ws_kn", "wg_kn", "wd_deg", "p_hpa", "rh_pct", "rad_wm2", "u_kn", "v_kn"]].rename(columns={
        "ws_kn": "vada_ws_kn", "wg_kn": "vada_wg_kn", "wd_deg": "vada_wd_deg",
        "p_hpa": "vada_p_hpa", "rh_pct": "vada_rh_pct", "rad_wm2": "vada_rad_wm2",
        "u_kn": "vada_u_kn", "v_kn": "vada_v_kn",
    })
    m15 = m15.merge(v_sub, on="dt", how="left")
    m15 = m15.merge(gorg_w, on="dt", how="left")
    m15 = m15.merge(gorg_t, on="dt", how="left")
    m15 = m15.merge(cec_w, on="dt", how="left")
    m15 = m15.merge(cec_t, on="dt", how="left")
    m15 = m15.merge(cec_p, on="dt", how="left")

    # Wind projections on 15m grid
    for pref, ws_c, wd_c in [
        ("vada", "vada_ws_kn", "vada_wd_deg"),
        ("gorg", "gorg_ws_kn", "gorg_wd_deg"),
        ("cec",  "cec_ws_kn",  "cec_wd_deg"),
    ]:
        ws = m15[ws_c].values
        wd = m15[wd_c].values
        m15[f"{pref}_nw"] = far.wind_proj_from_dir(ws, wd, 305.0)
        m15[f"{pref}_ne"] = far.wind_proj_from_dir(ws, wd, 55.0)
        m15[f"{pref}_sw"] = far.wind_proj_from_dir(ws, wd, 235.0)
        m15[f"{pref}_se"] = far.wind_proj_from_dir(ws, wd, 155.0)
        if pref != "vada":
            u, v = far.wind_uv_from_ws_wd(ws, wd)
            m15[f"{pref}_u_kn"] = u
            m15[f"{pref}_v_kn"] = v

    # Strictly causal trailing rolling windows (4 slots = 1h, 12 slots = 3h, 24 slots = 6h)
    # Using right-closed trailing windows guarantees timestamp t uses ONLY observations <= t!
    out = pd.DataFrame({"dt": m15["dt"]})
    out["date"] = out["dt"].dt.strftime("%Y-%m-%d")
    out["hour_float"] = out["dt"].dt.hour + out["dt"].dt.minute / 60.0

    # Vada 1h causal
    out["obs_vada_ws_1h"] = m15["vada_ws_kn"].rolling(4, min_periods=1).mean()
    out["obs_vada_wg_1h"] = m15["vada_wg_kn"].rolling(4, min_periods=1).max()
    # Fallback gust estimate if live CSV lacks wg (same 1.25x rule as T02/stations_live)
    out["obs_vada_wg_1h"] = out["obs_vada_wg_1h"].fillna(m15["vada_ws_kn"].rolling(4, min_periods=1).max() * 1.25)
    out["obs_vada_u_1h"]  = m15["vada_u_kn"].rolling(4, min_periods=1).mean()
    out["obs_vada_v_1h"]  = m15["vada_v_kn"].rolling(4, min_periods=1).mean()
    out["obs_vada_wd_1h"] = np.where(
        np.isfinite(out["obs_vada_u_1h"]) & np.isfinite(out["obs_vada_v_1h"]),
        (np.degrees(np.arctan2(-out["obs_vada_u_1h"], -out["obs_vada_v_1h"])) + 360.0) % 360.0,
        np.nan,
    )
    out["obs_vada_nw_1h"] = m15["vada_nw"].rolling(4, min_periods=1).mean()
    out["obs_vada_ne_1h"] = m15["vada_ne"].rolling(4, min_periods=1).mean()
    out["obs_vada_sw_1h"] = m15["vada_sw"].rolling(4, min_periods=1).mean()
    out["obs_vada_se_1h"] = m15["vada_se"].rolling(4, min_periods=1).mean()
    out["obs_vada_p_1h"]  = m15["vada_p_hpa"].rolling(4, min_periods=1).mean()
    out["obs_vada_rh_1h"] = m15["vada_rh_pct"].rolling(4, min_periods=1).mean()
    out["obs_vada_rad_1h"] = m15["vada_rad_wm2"].rolling(4, min_periods=1).mean()

    # Clear-sky index (causal 1h & 2h drop for Safety Override)
    ghi_cs = far.compute_clearsky_ghi_wm2(out["dt"])
    out["ghi_clearsky_wm2"] = ghi_cs
    out["obs_vada_csi_1h"] = np.where(
        (ghi_cs >= 80.0) & np.isfinite(out["obs_vada_rad_1h"]),
        np.clip(out["obs_vada_rad_1h"] / np.maximum(ghi_cs, 1.0), 0.0, 1.3),
        np.nan,
    )
    out["obs_vada_csi_drop_2h"] = out["obs_vada_csi_1h"] - out["obs_vada_csi_1h"].shift(8)

    # Causal pressure & wind-shift tendencies (3h = 12 slots, 6h = 24 slots)
    out["obs_vada_dp3h"] = out["obs_vada_p_1h"] - out["obs_vada_p_1h"].shift(12)
    out["obs_vada_dp6h"] = out["obs_vada_p_1h"] - out["obs_vada_p_1h"].shift(24)
    out["obs_vada_wshift_3h"] = far.angular_diff_deg(out["obs_vada_wd_1h"].values, out["obs_vada_wd_1h"].shift(12).values)
    out["obs_vada_wshift_1h"] = far.angular_diff_deg(out["obs_vada_wd_1h"].values, out["obs_vada_wd_1h"].shift(4).values)

    # Same-day expanding morning stats (strictly causal within each solar day, starting 06:00)
    is_day_slot = out["hour_float"] >= 6.0
    ws_day = m15["vada_ws_kn"].where(is_day_slot)
    ne_flag = (((m15["vada_wd_deg"] >= 15.0) & (m15["vada_wd_deg"] <= 120.0)) | (m15["vada_wd_deg"] >= 346.0)).astype(float)
    ne_am = ne_flag.where((out["hour_float"] >= 6.0) & (out["hour_float"] <= 11.0) & m15["vada_wd_deg"].notna())
    out["obs_vada_ws_max_td"] = ws_day.groupby(out["date"]).cummax()
    out["obs_vada_ne_frac_am"] = ne_am.groupby(out["date"]).expanding().mean().reset_index(level=0, drop=True)

    # Gorgona 1h causal
    out["obs_gorg_ws_1h"] = m15["gorg_ws_kn"].rolling(4, min_periods=1).mean()
    g_u = m15["gorg_u_kn"].rolling(4, min_periods=1).mean()
    g_v = m15["gorg_v_kn"].rolling(4, min_periods=1).mean()
    out["obs_gorg_wd_1h"] = np.where(
        np.isfinite(g_u) & np.isfinite(g_v),
        (np.degrees(np.arctan2(-g_u, -g_v)) + 360.0) % 360.0,
        np.nan,
    )
    out["obs_gorg_nw_1h"] = m15["gorg_nw"].rolling(4, min_periods=1).mean()
    out["obs_gorg_ne_1h"] = m15["gorg_ne"].rolling(4, min_periods=1).mean()
    out["obs_gorg_sw_1h"] = m15["gorg_sw"].rolling(4, min_periods=1).mean()
    out["obs_gorg_se_1h"] = m15["gorg_se"].rolling(4, min_periods=1).mean()
    out["obs_gorg_wshift_3h"] = far.angular_diff_deg(out["obs_gorg_wd_1h"].values, out["obs_gorg_wd_1h"].shift(12).values)
    out["obs_gorg_wshift_1h"] = far.angular_diff_deg(out["obs_gorg_wd_1h"].values, out["obs_gorg_wd_1h"].shift(4).values)
    out["obs_gorg_t_1h"] = m15["gorg_t_c"].rolling(4, min_periods=1).mean()

    # Cecina 1h causal + real observed dT(Cecina - Gorgona) + Cecina barometer dP3h
    out["obs_cec_ws_1h"] = m15["cec_ws_kn"].rolling(4, min_periods=1).mean()
    c_u = m15["cec_u_kn"].rolling(4, min_periods=1).mean()
    c_v = m15["cec_v_kn"].rolling(4, min_periods=1).mean()
    out["obs_cec_wd_1h"] = np.where(
        np.isfinite(c_u) & np.isfinite(c_v),
        (np.degrees(np.arctan2(-c_u, -c_v)) + 360.0) % 360.0,
        np.nan,
    )
    out["obs_cec_nw_1h"] = m15["cec_nw"].rolling(4, min_periods=1).mean()
    out["obs_cec_ne_1h"] = m15["cec_ne"].rolling(4, min_periods=1).mean()
    out["obs_cec_t_1h"] = m15["cec_t_c"].rolling(4, min_periods=1).mean()
    out["obs_cec_p_1h"] = m15["cec_p_hpa"].rolling(4, min_periods=1).mean()
    out["obs_cec_dp3h"] = out["obs_cec_p_1h"] - out["obs_cec_p_1h"].shift(12)
    out["obs_dT_cec_gorg_1h"] = out["obs_cec_t_1h"] - out["obs_gorg_t_1h"]

    # Keep exact 30-minute marks (covers all integer hours 00..23 AND 08:30 checkpoint!)
    out_30m = out[out["dt"].dt.minute.isin([0, 30])].reset_index(drop=True)
    # Cast floats to float32 for compact storage
    for c in out_30m.columns:
        if out_30m[c].dtype == np.float64:
            out_30m[c] = out_30m[c].astype("float32")
    out_30m.to_parquet(out_path, index=False)
    return out_30m


if __name__ == "__main__":
    df = build_causal_sentinels_15m_and_hourly(force="--force" in sys.argv)
    print(f"[DONE] Causal sentinels 30m table: {len(df):,} rows x {len(df.columns)} cols")
    for yr in [2025, 2026]:
        sub = df[df["dt"].dt.year == yr]
        print(f"  Year {yr}: vada_ws={sub['obs_vada_ws_1h'].notna().mean()*100:.1f}%, "
              f"vada_p={sub['obs_vada_p_1h'].notna().mean()*100:.1f}%, "
              f"gorg_ws={sub['obs_gorg_ws_1h'].notna().mean()*100:.1f}%, "
              f"cec_ws={sub['obs_cec_ws_1h'].notna().mean()*100:.1f}%, "
              f"cec_p={sub['obs_cec_p_1h'].notna().mean()*100:.1f}%, "
              f"dT_obs={sub['obs_dT_cec_gorg_1h'].notna().mean()*100:.1f}%")

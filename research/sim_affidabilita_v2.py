import os
import time
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from google.colab import drive
    if not os.path.exists("/content/drive"):
        drive.mount("/content/drive")
except ImportError:
    pass

DATA_DIR = "/content/drive/MyDrive/my/meteo/DATA"
OUT_DIR = os.path.join(DATA_DIR, "sim_affidabilita_v2")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_DATES = ["2026-05-07", "2026-05-08"]
REPORT_PATH = os.path.join(OUT_DIR, "report_run.md")

report_lines = []
def log(msg=""):
    print(msg, flush=True)
    report_lines.append(str(msg))

log("# Report Esecuzione Modello Vada (Indice Affidabilita + Analoghi Reali)")
log(f"- **Date Simulate:** {', '.join(TARGET_DATES)}")
log("")

# ==============================================================================
# 1. CARICAMENTO STORICO LAMMA (2022-2026) + STAGE 1
# ==============================================================================
print("[1/4] Caricamento dati LaMMA Vada e Stage 1...", flush=True)
lamma_path = os.path.join(DATA_DIR, "LAMMA", "VADA_(LAMMA).csv")
lamma = pd.read_csv(lamma_path, na_values=[-999, "-999"])
lamma["dt_hour"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S").dt.floor("h")
lamma["ws_kn"] = lamma["Velocità_del_Vento_Media_[m/s]"] * 1.94384
rad_l = np.deg2rad(lamma["Direzione_Prevalente_del_Vento_[deg]"])
lamma["u_l"] = -lamma["ws_kn"] * np.sin(rad_l)
lamma["v_l"] = -lamma["ws_kn"] * np.cos(rad_l)

def find_col(cols, keys):
    return next((c for c in cols if all(k in c.lower() for k in keys)), None)

c_rh   = find_col(lamma.columns, ["umid"])
c_rad  = find_col(lamma.columns, ["radiazione"])
c_pres = find_col(lamma.columns, ["press"])

agg_map = {"obs_ws": ("ws_kn", "mean"), "u_obs": ("u_l", "mean"), "v_obs": ("v_l", "mean")}
if c_rh:   agg_map["RH_R"] = (c_rh, "mean")
if c_pres: agg_map["P_R"] = (c_pres, "mean")
if c_rad:  agg_map["Rad_J"] = (c_rad, "mean")

obs_all = lamma.groupby("dt_hour").agg(**agg_map).reset_index().sort_values("dt_hour").reset_index(drop=True)
obs_all["obs_dir"] = (np.rad2deg(np.arctan2(-obs_all["u_obs"], -obs_all["v_obs"])) + 360) % 360
if "Rad_J" in obs_all.columns:
    obs_all["Rad_R"] = obs_all["Rad_J"] / 900.0

obs_all["date"] = obs_all["dt_hour"].dt.strftime("%Y-%m-%d")
obs_all["hour"] = obs_all["dt_hour"].dt.hour
obs_all["doy"]  = obs_all["dt_hour"].dt.dayofyear

obs_all["du_2h"] = obs_all.groupby("date")["u_obs"].diff(2).fillna(0.0)
obs_all["dv_2h"] = obs_all.groupby("date")["v_obs"].diff(2).fillna(0.0)
obs_all["jump_rh_1h"] = obs_all.groupby("date")["RH_R"].diff(1).fillna(0.0) if "RH_R" in obs_all else 0.0
obs_all["dp_2h"] = obs_all.groupby("date")["P_R"].diff(2).fillna(0.0) if "P_R" in obs_all else 0.0

for h in range(1, 7):
    is_cont = (obs_all["dt_hour"].shift(-h) - obs_all["dt_hour"]) == pd.Timedelta(hours=h)
    obs_all[f"fut_u{h}"] = np.where(is_cont, obs_all["u_obs"].shift(-h), np.nan)
    obs_all[f"fut_v{h}"] = np.where(is_cont, obs_all["v_obs"].shift(-h), np.nan)

df_s1 = pd.read_parquet(os.path.join(DATA_DIR, "stage1_calibrated_2025_2026.parquet"))
df_s1["dt_hour"] = pd.to_datetime(df_s1["dt_hour"])

# ==============================================================================
# 2. CARICAMENTO / CACHE VARIABILI TERMODINAMICHE ICON-2I
# ==============================================================================
cache_path = os.path.join(OUT_DIR, "icon_thermo_cache.parquet")
if os.path.exists(cache_path):
    print("[2/4] Lettura cache termodinamica ICON-2I da Drive...", flush=True)
    nwp_clean = pd.read_parquet(cache_path)
else:
    print("[2/4] Scaricamento variabili termodinamiche ICON-2I da Open-Meteo...", flush=True)
    min_dt, max_dt = df_s1["dt_hour"].min(), df_s1["dt_hour"].max()
    chunks = []
    cur = min_dt.replace(day=1)
    while cur <= max_dt:
        nxt = cur + pd.DateOffset(months=6)
        s_str = max(cur, min_dt).strftime("%Y-%m-%d")
        e_str = min(nxt - pd.Timedelta(days=1), max_dt).strftime("%Y-%m-%d")
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
        params = {
            "latitude": 43.35, "longitude": 10.45,
            "start_date": s_str, "end_date": e_str,
            "hourly": ["relative_humidity_2m", "surface_pressure", "shortwave_radiation"],
            "models": ["italia_meteo_arpae_icon_2i"],
            "timezone": "Etc/GMT-1"
        }
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        chunks.append(pd.DataFrame(resp.json()["hourly"]))
        cur = nxt
        time.sleep(0.3)

    nwp_th = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["time"])
    nwp_th["dt_hour"] = pd.to_datetime(nwp_th["time"])
    rh_c  = "relative_humidity_2m_italia_meteo_arpae_icon_2i" if "relative_humidity_2m_italia_meteo_arpae_icon_2i" in nwp_th.columns else "relative_humidity_2m"
    pr_c  = "surface_pressure_italia_meteo_arpae_icon_2i" if "surface_pressure_italia_meteo_arpae_icon_2i" in nwp_th.columns else "surface_pressure"
    rad_c = "shortwave_radiation_italia_meteo_arpae_icon_2i" if "shortwave_radiation_italia_meteo_arpae_icon_2i" in nwp_th.columns else "shortwave_radiation"
    nwp_clean = nwp_th[["dt_hour", rh_c, pr_c, rad_c]].rename(columns={
        rh_c: "icon_rh", pr_c: "icon_press", rad_c: "icon_rad"
    }).drop_duplicates(subset=["dt_hour"])
    nwp_clean.to_parquet(cache_path, index=False)

obs_merge = obs_all.drop(columns=["hour"])
df_s1 = df_s1.drop(columns=[c for c in obs_merge.columns if c != "dt_hour" and c in df_s1.columns])
df = pd.merge(df_s1, obs_merge, on="dt_hour", how="left")
df = df.drop(columns=[c for c in nwp_clean.columns if c != "dt_hour" and c in df.columns])
df = pd.merge(df, nwp_clean, on="dt_hour", how="left").sort_values("dt_hour").reset_index(drop=True)
df["lamma_ws"]  = df["lamma_ws"].fillna(df["obs_ws"])
df["lamma_dir"] = df["lamma_dir"].fillna(df["obs_dir"]).ffill().bfill()
df["date"] = df["dt_hour"].dt.strftime("%Y-%m-%d")
df["hour"] = df["dt_hour"].dt.hour

# ==============================================================================
# 3. INDICE DI AFFIDABILITA MODELLI (15% - 92%) + ANALOGHI REALI (2022-2025)
# ==============================================================================
print("[3/4] Calcolo Indice di Affidabilita e Analoghi Reali...", flush=True)
r_s1 = np.deg2rad(df["s1_dir"])
df["u_s1"] = -df["s1_ws"] * np.sin(r_s1)
df["v_s1"] = -df["s1_ws"] * np.cos(r_s1)

df["err_rad_3h"] = df.groupby("date")["Rad_R"].transform(
    lambda s: (s - df.loc[s.index, "icon_rad"]).rolling(3, min_periods=1).mean()
).fillna(0.0)
df["err_rh"]     = (df["RH_R"] - df["icon_rh"]).fillna(0.0)
df["err_dp_2h"]  = (df["dp_2h"] - df.groupby("date")["icon_press"].diff(2)).fillna(0.0)
df["err_vec_ws"] = np.hypot(df["u_obs"] - df["u_s1"], df["v_obs"] - df["v_s1"]).fillna(0.0)

pen_rad  = np.maximum(0.0, (np.abs(df["err_rad_3h"]) - 40.0) / 110.0)
pen_rh   = np.maximum(np.maximum(0.0, (np.abs(df["err_rh"]) - 6.0) / 14.0), np.maximum(0.0, (np.abs(df["jump_rh_1h"]) - 5.0) / 10.0))
pen_pres = np.maximum(0.0, (np.abs(df["err_dp_2h"]) - 0.25) / 0.65)
pen_wind = np.maximum(0.0, (df["err_vec_ws"] - 1.5) / 3.5)

max_pen  = np.maximum.reduce([pen_rad, pen_rh, pen_pres, pen_wind])
mean_pen = 0.30 * pen_rad + 0.30 * pen_rh + 0.20 * pen_pres + 0.20 * pen_wind
discord  = 0.55 * max_pen + 0.45 * mean_pen

df["W_nwp"] = 0.15 + 0.77 * np.exp(-0.85 * discord)
df["Affidabilita_%"] = df["W_nwp"] * 100.0

causes = np.column_stack([pen_rad, pen_rh, pen_pres, pen_wind])
cause_names = ["Radiazione/Nubi", "Umidita/MassaAria", "Tendenza_Barica", "Vento_Suolo"]
df["Segnale_Dominante"] = [
    cause_names[i] if max_pen[idx] > 0.25 else "Modelli_In_Bolla"
    for idx, i in enumerate(np.argmax(causes, axis=1))
]

lib_mask = (
    (obs_all["dt_hour"] < "2026-06-01") &
    (~obs_all["date"].isin(TARGET_DATES)) &
    obs_all["u_obs"].notna() & obs_all["fut_u1"].notna() & obs_all["fut_u3"].notna()
)
lib_df = obs_all[lib_mask].copy().reset_index(drop=True)

cand_cols = ["u_obs", "v_obs", "du_2h", "dv_2h", "RH_R", "jump_rh_1h", "Rad_R", "dp_2h"]
match_cols = [c for c in cand_cols if c in lib_df.columns and lib_df[c].notna().sum() > 500]
weights_m = {
    "u_obs": 2.2, "v_obs": 2.2, "du_2h": 1.0, "dv_2h": 1.0,
    "RH_R": 1.4, "jump_rh_1h": 1.2, "Rad_R": 1.3, "dp_2h": 1.0
}

med_lib = lib_df[match_cols].median()
iqr_lib = (lib_df[match_cols].quantile(0.75) - lib_df[match_cols].quantile(0.25)).replace(0, 1.0)
w_vec = np.array([weights_m[c] for c in match_cols])

lib_norm  = ((lib_df[match_cols].fillna(med_lib) - med_lib) / iqr_lib).values * w_vec
lib_hours = lib_df["hour"].values
lib_doys  = lib_df["doy"].values
lib_dates = lib_df["date"].values
lib_fu = np.column_stack([lib_df[f"fut_u{h}"].values for h in range(1, 7)])
lib_fv = np.column_stack([lib_df[f"fut_v{h}"].values for h in range(1, 7)])

eval_mask = (df["dt_hour"].dt.year == 2026) & (df["hour"].between(7, 18)) & df["u_obs"].notna()
q_norm  = ((df.loc[eval_mask, match_cols].fillna(med_lib) - med_lib) / iqr_lib).values * w_vec
q_hours = df.loc[eval_mask, "hour"].values
q_doys  = df.loc[eval_mask, "doy"].values
q_dates = df.loc[eval_mask, "date"].values

K_TOP = 18
alt_u, alt_v = np.full((len(q_norm), 6), np.nan), np.full((len(q_norm), 6), np.nan)
for i in range(len(q_norm)):
    dd = np.minimum(np.abs(lib_doys - q_doys[i]), 365 - np.abs(lib_doys - q_doys[i]))
    cand = (lib_hours == q_hours[i]) & (dd <= 65) & (lib_dates != q_dates[i])
    if cand.sum() < 10:
        cand = (lib_hours == q_hours[i]) & (lib_dates != q_dates[i])
    dists = np.abs(lib_norm[cand] - q_norm[i]).sum(axis=1)
    top = np.argsort(dists)[:K_TOP]
    wk = 1.0 / (dists[top] + 0.15) ** 1.5
    wk /= wk.sum()
    alt_u[i] = np.nansum(lib_fu[cand][top] * wk[:, None], axis=0)
    alt_v[i] = np.nansum(lib_fv[cand][top] * wk[:, None], axis=0)

for h in range(1, 7):
    df.loc[eval_mask, f"alt_u{h}"] = alt_u[:, h - 1]
    df.loc[eval_mask, f"alt_v{h}"] = alt_v[:, h - 1]
    alpha_nwp = df["W_nwp"] * (1.0 - 0.35 * np.exp(-0.55 * (h - 1)))
    uf = alpha_nwp * df["u_s1"].shift(-h) + (1.0 - alpha_nwp) * df[f"alt_u{h}"]
    vf = alpha_nwp * df["v_s1"].shift(-h) + (1.0 - alpha_nwp) * df[f"alt_v{h}"]
    df[f"s2_ws_h{h}"]  = np.hypot(uf, vf)
    df[f"s2_dir_h{h}"] = (np.rad2deg(np.arctan2(-uf, -vf)) + 360) % 360

def ang_diff(d1, d2):
    return (d1 - d2 + 180) % 360 - 180

# ==============================================================================
# 4. OUTPUT NUMERICO SALVATO IN report_run.md + GRAFICI
# ==============================================================================
print("[4/4] Scrittura report_run.md e generazione grafici...", flush=True)
full_test = df[df["dt_hour"] >= "2026-06-01"].copy().reset_index(drop=True)

rows_check = []
for h in range(1, 7):
    yf, s1f = full_test["lamma_ws"].shift(-h), full_test["s1_ws"].shift(-h)
    valid = ((full_test["dt_hour"].shift(-h) - full_test["dt_hour"]) == pd.Timedelta(hours=h)) & full_test["hour"].between(7, 16) & full_test[f"s2_ws_h{h}"].notna() & yf.notna()
    yt, w1, w2 = yf[valid], s1f[valid], full_test[f"s2_ws_h{h}"][valid]
    wm = yt >= 10.0
    rows_check.append({
        "Orizzonte": f"+{h}h",
        "MAE_S1_Glob": round((w1 - yt).abs().mean(), 2),
        "MAE_Aff_Glob": round((w2 - yt).abs().mean(), 2),
        "MAE_S1_Vent>=10": round((w1[wm] - yt[wm]).abs().mean(), 2),
        "MAE_Aff_Vent>=10": round((w2[wm] - yt[wm]).abs().mean(), 2),
        "Bias_S1_Vent": round((w1[wm] - yt[wm]).mean(), 2),
        "Bias_Aff_Vent": round((w2[wm] - yt[wm]).mean(), 2),
    })

log("## 1. Verifica Diurna su Test Cieco 2026 (Affidabilita + Analoghi Reali)")
log("```text")
log(pd.DataFrame(rows_check).to_string(index=False))
log("```")
log("")

yf3, s1f3 = full_test["lamma_ws"].shift(-3), full_test["s1_ws"].shift(-3)
v3 = ((full_test["dt_hour"].shift(-3) - full_test["dt_hour"]) == pd.Timedelta(hours=3)) & full_test["hour"].between(7, 16) & full_test["s2_ws_h3"].notna() & yf3.notna()
sb = full_test[v3].copy()
sb["y3"], sb["s13"] = yf3[v3], s1f3[v3]
sb["Fascia"] = pd.cut(sb["Affidabilita_%"], [0, 40, 65, 100], labels=["1_Bassa (<40% - Sgancio)", "2_Media (40-65%)", "3_Alta (>65% - In Bolla)"])
rows_coh = [
    {
        "Fascia_Affidabilita": f,
        "Ore_N": len(g),
        "Affidab_Media%": round(g["Affidabilita_%"].mean(), 1),
        "MAE_S1_+3h": round((g["s13"] - g["y3"]).abs().mean(), 2),
        "MAE_Aff_+3h": round((g["s2_ws_h3"] - g["y3"]).abs().mean(), 2),
        "Bias_S1_+3h": round((g["s13"] - g["y3"]).mean(), 2),
        "Bias_Aff_+3h": round((g["s2_ws_h3"] - g["y3"]).mean(), 2),
    }
    for f, g in sb.groupby("Fascia", observed=False) if len(g) > 0
]

log("## 2. Prestazioni a +3h per Livello di Affidabilita dei Modelli")
log("```text")
log(pd.DataFrame(rows_coh).to_string(index=False))
log("```")
log("")

for td in TARGET_DATES:
    ddf = df[(df["date"] == td) & (df["hour"].between(7, 21))].copy()
    log(f"## 3. Dettaglio Giornata: {td}")
    ct = ddf[ddf["hour"].between(8, 16)][["hour", "lamma_ws", "lamma_dir", "s1_ws", "Affidabilita_%", "Segnale_Dominante", "err_rad_3h", "err_rh", "jump_rh_1h", "err_dp_2h"]].copy()
    ct.columns = ["Ora", "WS_R", "Dir_R", "WS_S1", "Affidab%", "Segnale_Dom", "dRad3h", "dRH%", "JumpRH1h", "dDP2h"]
    log("### A. Andamento Indice di Affidabilita (15% - 92%)")
    log("```text")
    log(ct.round(1).to_string(index=False))
    log("```")
    log("")

    mat = ddf[ddf["hour"].between(8, 21)][["hour", "lamma_ws", "lamma_dir", "icon_ws", "ar25_ws", "s1_ws"]].set_index("hour")
    mat.columns = ["Reale", "Dir_R", "ICON2I", "AR25", "Stage1"]
    ssum = []
    for t0 in range(8, 17):
        rl = ddf[ddf["hour"] == t0]
        if rl.empty or pd.isna(rl.iloc[0]["lamma_ws"]):
            continue
        rt0 = rl.iloc[0]
        cn = f"L_{t0:02d}h"
        mat[cn] = np.nan
        es1, es2, edir, rw_l, pw_l = [], [], [], [], []
        for h in range(1, 7):
            tr = ddf[ddf["hour"] == t0 + h]
            if tr.empty or pd.isna(rt0[f"s2_ws_h{h}"]):
                break
            tr = tr.iloc[0]
            wv, dv, rw, s1v = float(rt0[f"s2_ws_h{h}"]), float(rt0[f"s2_dir_h{h}"]), float(tr["lamma_ws"]), float(tr["s1_ws"])
            if (t0 + h) in mat.index:
                mat.loc[t0 + h, cn] = round(wv, 1)
            es1.append(s1v - rw)
            es2.append(wv - rw)
            rw_l.append(rw)
            pw_l.append(wv)
            if rw >= 8.0 and not pd.isna(tr["lamma_dir"]):
                edir.append(abs(ang_diff(dv, float(tr["lamma_dir"]))))
        if es2:
            ssum.append({
                "Lancio": f"{t0:02d}:00",
                "Reale": f"{rt0['lamma_ws']:.1f}@{rt0['lamma_dir']:.0f}",
                "Affidab%": round(float(rt0["Affidabilita_%"])),
                "MAE_S1": round(np.mean(np.abs(es1)), 2),
                "MAE_0_6h": round(np.mean(np.abs(es2)), 2),
                "Bias": round(np.mean(es2), 2),
                "Err+1h": round(es2[0], 1),
                "Picco_R": round(max(rw_l), 1),
                "Picco_0_6h": round(max(pw_l), 1),
                "MAE_Dir": round(np.mean(edir), 1) if edir else np.nan
            })

    log("### B. Pagella per Step di Lancio (+1h..+6h)")
    log("```text")
    log(pd.DataFrame(ssum).to_string(index=False))
    log("```")
    log("")

    log("### C. Matrice Oraria Completa")
    log("```text")
    log(mat.round(1).fillna("-").to_string())
    log("```")
    log("")

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\n[OK] Report completo salvato in: {REPORT_PATH}", flush=True)

# ==============================================================================
# 5. GRAFICI STEP-BY-STEP CON CURVA INDICE DI AFFIDABILITA IN BASSO
# ==============================================================================
for td in TARGET_DATES:
    ddf = df[(df["date"] == td) & (df["hour"].between(7, 21))].copy()
    ymax = max(22.0, np.nanmax([ddf["lamma_ws"].max(), ddf["s1_p90"].max(), ddf["ar25_ws"].max()]) + 3.0)

    for t0 in range(8, 17):
        rl = ddf[ddf["hour"] == t0]
        if rl.empty or pd.isna(rl.iloc[0]["lamma_ws"]):
            continue
        rt0 = rl.iloc[0]
        wh   = [t0]
        wws  = [float(rt0["lamma_ws"])]
        wp10 = [float(rt0["lamma_ws"])]
        wp90 = [float(rt0["lamma_ws"])]
        wdir = [float(rt0["lamma_dir"])]

        for h in range(1, 7):
            tr = ddf[ddf["hour"] == t0 + h]
            if tr.empty or pd.isna(rt0[f"s2_ws_h{h}"]):
                break
            tr = tr.iloc[0]
            wv, dv = float(rt0[f"s2_ws_h{h}"]), float(rt0[f"s2_dir_h{h}"])
            hw = 0.5 * float(tr["s1_p90"] - tr["s1_p10"]) * (1.0 - 0.45 * np.exp(-0.35 * (h - 1)))
            wh.append(t0 + h)
            wws.append(wv)
            wp10.append(max(0.0, wv - hw))
            wp90.append(wv + hw)
            wdir.append(dv)

        fig, (ax, ax_r) = plt.subplots(
            2, 1, figsize=(11.5, 6.5), dpi=125,
            gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.12},
            sharex=True
        )
        p_df = ddf[ddf["hour"] <= t0]
        f_df = ddf[ddf["hour"] >= t0]

        ax.plot(ddf["hour"], ddf["icon_ws"], color="#94a3b8", ls=":", lw=1.3, label="ICON-2I Grezzo")
        ax.plot(ddf["hour"], ddf["ar25_ws"], color="#a855f7", ls="-.", lw=1.4, alpha=0.85, label="AROME Grezzo 2.5")
        ax.plot(ddf["hour"], ddf["s1_ws"], color="#f59e0b", ls="--", lw=2.0, label="Stage 1 Calibrato")
        ax.plot(p_df["hour"], p_df["lamma_ws"], color="#10b981", lw=2.6, marker="o", ms=5.5, label="LaMMA Reale (<= t0)")
        ax.plot(f_df["hour"], f_df["lamma_ws"], color="#10b981", ls=":", lw=2.0, alpha=0.85, label="LaMMA Reale (> t0)")
        ax.fill_between(wh, wp10, wp90, color="#2563eb", alpha=0.16, label="Fascia P10-P90")
        ax.plot(wh, wws, color="#1d4ed8", lw=2.8, marker="s", ms=5.5, label=f"Finestra 0-6h (Affidab: {rt0['Affidabilita_%']:.0f}%)")
        ax.axvline(t0, color="#0f172a", ls="-.", lw=1.3)
        ax.axhline(12.0, color="#64748b", ls="--", lw=0.9, alpha=0.5)

        vd = ddf.dropna(subset=["lamma_dir"])
        for hi, dr in zip(vd["hour"], vd["lamma_dir"]):
            rr = np.deg2rad(float(dr))
            ax.quiver(hi, 2.4, -np.sin(rr), -np.cos(rr), angles="uv", scale=28, width=0.004, color="#10b981", alpha=0.85)
        for hw_i, dw in zip(wh[1:], wdir[1:]):
            if not np.isnan(dw):
                rw = np.deg2rad(float(dw))
                ax.quiver(hw_i, 1.0, -np.sin(rw), -np.cos(rw), angles="uv", scale=28, width=0.0045, color="#1d4ed8")

        ax.set_title(
            f"{td} — Step {t0:02d}:00 | Vada: {rt0['lamma_ws']:.1f} kn @ {rt0['lamma_dir']:.0f} | Affidabilita: {rt0['Affidabilita_%']:.0f}% ({rt0['Segnale_Dominante']})",
            fontweight="bold"
        )
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Vento (kn)")
        ax.grid(True, ls="--", alpha=0.35)
        ax.legend(loc="upper left", ncol=2, fontsize=8)

        ax_r.axhspan(65, 100, color="#10b981", alpha=0.10)
        ax_r.axhspan(40, 65, color="#f59e0b", alpha=0.10)
        ax_r.axhspan(0, 40, color="#ef4444", alpha=0.12)
        ax_r.axhline(65, color="#059669", ls=":", lw=0.9)
        ax_r.axhline(40, color="#dc2626", ls=":", lw=0.9)
        ax_r.plot(p_df["hour"], p_df["Affidabilita_%"], color="#0f172a", lw=2.3, marker="o", ms=4.5, label="Affidabilita Calcolata (<= t0)")
        ax_r.plot(f_df["hour"], f_df["Affidabilita_%"], color="#64748b", ls=":", lw=1.6, label="Evoluzione Successiva (> t0)")
        ax_r.axvline(t0, color="#0f172a", ls="-.", lw=1.3)
        ax_r.scatter([t0], [rt0["Affidabilita_%"]], color="#dc2626" if rt0["Affidabilita_%"] < 45 else "#0f172a", s=60, zorder=6)
        ax_r.set_ylim(0, 100)
        ax_r.set_ylabel("Affidab %")
        ax_r.set_xticks(range(7, 22))
        ax_r.set_xticklabels([f"{h:02d}:00" for h in range(7, 22)], fontsize=9)
        ax_r.set_xlim(6.8, 21.3)
        ax_r.grid(True, ls="--", alpha=0.35)
        ax_r.legend(loc="lower left", ncol=2, fontsize=7.5)

        plt.savefig(os.path.join(OUT_DIR, f"sim_aff_{td}_step_{t0:02d}h.png"), dpi=125, bbox_inches="tight")
        plt.show()

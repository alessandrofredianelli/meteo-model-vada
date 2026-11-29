import os
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")

print("[1/4] Caricamento LaMMA (15 min) e NWP (AROME 2.5 + ICON-2I, 1h -> 15 min)...", flush=True)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma = lamma.drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)

lamma["ws_obs"] = lamma["Velocità_del_Vento_Media_[m/s]"] * 1.94384
lamma["gust_obs"] = lamma["Velocità_del_Vento_Massima_[m/s]"] * 1.94384
rad_l = np.deg2rad(lamma["Direzione_Prevalente_del_Vento_[deg]"])
lamma["u_obs"] = -lamma["ws_obs"] * np.sin(rad_l)
lamma["v_obs"] = -lamma["ws_obs"] * np.cos(rad_l)
lamma["dir_obs"] = lamma["Direzione_Prevalente_del_Vento_[deg]"]
lamma["RH_obs"] = lamma["Umidità_relativa_media_[%]"]
lamma["P_obs"] = lamma["Pressione_atmosferica_al_livello_della_stazione_[hPa]"]
lamma["rad_obs"] = lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"] / 900.0

obs15 = lamma[["dt", "ws_obs", "gust_obs", "u_obs", "v_obs", "dir_obs", "RH_obs", "P_obs", "rad_obs"]].copy()

# NWP orario -> interpolazione lineare su griglia 15 minuti (100% causale: curva NWP nota dal run)
nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates(subset=["dt"]).sort_values("dt").set_index("dt")

MODELS = {
    "AR25": "meteofrance_arome_france",
    "ICON": "italia_meteo_arpae_icon_2i",
}

# Calcola u, v prima dell'interpolazione (evita artefatti angolari 359° -> 1°)
nwp_cols = []
for tag, suf in MODELS.items():
    ws_c = f"wind_speed_10m_{suf}"
    dr_c = f"wind_direction_10m_{suf}"
    r = np.deg2rad(nwp[dr_c])
    nwp[f"u_{tag}"] = -nwp[ws_c] * np.sin(r)
    nwp[f"v_{tag}"] = -nwp[ws_c] * np.cos(r)
    nwp[f"gust_{tag}"] = nwp[f"wind_gusts_10m_{suf}"]
    nwp[f"P_{tag}"] = nwp[f"pressure_msl_{suf}"]
    nwp[f"rad_{tag}"] = nwp[f"shortwave_radiation_{suf}"]
    nwp[f"cld_{tag}"] = nwp[f"cloud_cover_{suf}"]
    nwp_cols += [f"u_{tag}", f"v_{tag}", f"gust_{tag}", f"P_{tag}", f"rad_{tag}", f"cld_{tag}"]

nwp15 = nwp[nwp_cols].resample("15min").interpolate(method="time", limit=4).reset_index()

for tag in MODELS:
    nwp15[f"ws_{tag}"] = np.hypot(nwp15[f"u_{tag}"], nwp15[f"v_{tag}"])
    nwp15[f"dir_{tag}"] = (np.rad2deg(np.arctan2(-nwp15[f"u_{tag}"], -nwp15[f"v_{tag}"])) + 360) % 360

df = pd.merge(obs15, nwp15, on="dt", how="inner").sort_values("dt").reset_index(drop=True)
df["date"] = df["dt"].dt.strftime("%Y-%m-%d")
df["year"] = df["dt"].dt.year
df["hour"] = df["dt"].dt.hour
df["hour_float"] = df["dt"].dt.hour + df["dt"].dt.minute / 60.0

# ==============================================================================
# 2. DE-BIASING CLIMATICO SU 2024-2025 (AROME 2.5 + ICON-2I, STRICT ANTI-LEAKAGE)
# ==============================================================================
print("[2/4] De-biasing e feature 15-min multivariata (AROME 2.5 + ICON-2I) su 2024-2025...", flush=True)

def get_sector(deg):
    s = pd.Series("Calm/Var", index=deg.index)
    s[(deg >= 240) & (deg <= 330)] = "NW_Termica"
    s[(deg > 180) & (deg < 240)]   = "SW_Libeccio"
    s[(deg > 330) | (deg <= 70)]   = "N_NE_Tramontana"
    s[(deg > 70) & (deg <= 180)]   = "E_SE_Scirocco"
    return s

train_mask = df["year"] < 2026

for tag in MODELS:
    df[f"sec_{tag}"] = get_sector(df[f"dir_{tag}"])
    df[f"sec_{tag}"] = np.where(df[f"ws_{tag}"] < 6.0, "Debole_<6kn", df[f"sec_{tag}"])

    tr_sub = df[train_mask & df[f"ws_{tag}"].notna() & df["ws_obs"].notna()].copy()
    tr_sub["du_bias"] = tr_sub["u_obs"] - tr_sub[f"u_{tag}"]
    tr_sub["dv_bias"] = tr_sub["v_obs"] - tr_sub[f"v_{tag}"]
    tr_sub["dg_bias"] = tr_sub["gust_obs"] - tr_sub[f"gust_{tag}"]

    bias_tbl = tr_sub.groupby([f"sec_{tag}", "hour"])[["du_bias", "dv_bias", "dg_bias"]].mean().reset_index()
    df = pd.merge(df, bias_tbl, on=[f"sec_{tag}", "hour"], how="left")
    df["du_bias"] = df["du_bias"].fillna(0.0)
    df["dv_bias"] = df["dv_bias"].fillna(0.0)
    df["dg_bias"] = df["dg_bias"].fillna(0.0)

    df[f"u_deb_{tag}"] = df[f"u_{tag}"] + df["du_bias"]
    df[f"v_deb_{tag}"] = df[f"v_{tag}"] + df["dv_bias"]
    df[f"ws_deb_{tag}"] = np.hypot(df[f"u_deb_{tag}"], df[f"v_deb_{tag}"])
    df[f"dir_deb_{tag}"] = (np.rad2deg(np.arctan2(-df[f"u_deb_{tag}"], -df[f"v_deb_{tag}"])) + 360) % 360
    df[f"gust_deb_{tag}"] = df[f"gust_{tag}"] + df["dg_bias"]
    df = df.drop(columns=["du_bias", "dv_bias", "dg_bias"])

# Consensus 2 modelli (AR25 + ICON)
df["u_ens"] = np.nanmean(np.column_stack([df["u_deb_AR25"], df["u_deb_ICON"]]), axis=1)
df["v_ens"] = np.nanmean(np.column_stack([df["v_deb_AR25"], df["v_deb_ICON"]]), axis=1)
df["ws_ens"] = np.hypot(df["u_ens"], df["v_ens"])
df["spread_2m"] = np.hypot(df["u_deb_AR25"] - df["u_deb_ICON"], df["v_deb_AR25"] - df["v_deb_ICON"])

# Errori istantanei 15m e trend causali (1h = 4 step, 2h = 8 step, 3h = 12 step)
for tag in MODELS:
    df[f"err_vec_{tag}"] = np.hypot(df["u_obs"] - df[f"u_deb_{tag}"], df["v_obs"] - df[f"v_deb_{tag}"])
    df[f"err_ws_{tag}"] = np.abs(df["ws_obs"] - df[f"ws_deb_{tag}"])
    ang = np.abs(df["dir_obs"] - df[f"dir_deb_{tag}"]) % 360
    df[f"err_dir_{tag}"] = np.minimum(ang, 360 - ang)
    df[f"err_gust_{tag}"] = np.abs(df["gust_obs"] - df[f"gust_deb_{tag}"])

df["err_vec_ens"] = np.hypot(df["u_obs"] - df["u_ens"], df["v_obs"] - df["v_ens"])
df["err_vec_min2m"] = np.nanmin(np.column_stack([df["err_vec_AR25"], df["err_vec_ICON"]]), axis=1)

# Media mobile causale 30m (2 step) e 1h (4 step) sull'errore vettoriale
grp_d = df.groupby("date")
df["err_vec_ens_30m"] = grp_d["err_vec_ens"].transform(lambda s: s.rolling(2, min_periods=1).mean())
df["err_vec_ens_1h"]  = grp_d["err_vec_ens"].transform(lambda s: s.rolling(4, min_periods=1).mean())
df["derr_1h"] = grp_d["err_vec_ens"].diff(4).fillna(0.0)
df["derr_2h"] = grp_d["err_vec_ens"].diff(8).clip(lower=0.0).fillna(0.0)

df["dWS_obs_3h"] = grp_d["ws_obs"].diff(12)
df["dWS_ens_3h"] = grp_d["ws_ens"].diff(12)
df["err_acc3h"] = np.abs(df["dWS_ens_3h"] - df["dWS_obs_3h"])

# Pressione, Radiazione, Umidità (AR25 + ICON completi)
df["P_nwp"] = np.nanmean(np.column_stack([df["P_AR25"], df["P_ICON"]]), axis=1)
p_off = (df.loc[train_mask, "P_obs"] - df.loc[train_mask, "P_nwp"]).mean()
df["err_P_abs"] = np.abs((df["P_obs"] - p_off) - df["P_nwp"])
df["dP_obs_3h"] = grp_d["P_obs"].diff(12)
df["dP_nwp_3h"] = grp_d["P_nwp"].diff(12)
df["err_dP_3h"] = np.abs(df["dP_obs_3h"] - df["dP_nwp_3h"])

df["rad_nwp"] = np.nanmean(np.column_stack([df["rad_AR25"], df["rad_ICON"]]), axis=1)
df["rad_deficit"] = np.maximum(0.0, df["rad_nwp"] - df["rad_obs"]) / (df["rad_nwp"] + 80.0)
df["dRH_obs_3h"] = grp_d["RH_obs"].diff(12)

is_am = (df["hour"] <= 12).astype(float)
df["mod_am_thermo"] = is_am * (
    np.maximum(0.0, (-df["dRH_obs_3h"] - 4.5) / 8.0).fillna(0.0) +
    np.maximum(0.0, (df["dP_obs_3h"] - 1.0) / 1.0).fillna(0.0)
)

# Target training: errore vettoriale medio futuro t+15m..t+3h (12 step) >= 5.5 kn su AR25+ICON ens
fut_list = []
for s in [4, 8, 12]:  # +1h, +2h, +3h
    is_c = (df["dt"].shift(-s) - df["dt"]) == pd.Timedelta(minutes=15 * s)
    valid_s = is_c & df["u_ens"].shift(-s).notna() & df["u_obs"].shift(-s).notna()
    e_s = np.where(valid_s, np.hypot(df["u_ens"].shift(-s) - df["u_obs"].shift(-s),
                                     df["v_ens"].shift(-s) - df["v_obs"].shift(-s)), np.nan)
    fut_list.append(e_s)
fut_st = np.column_stack(fut_list)
df["fut_vec3h_ens"] = np.where(~np.all(np.isnan(fut_st), axis=1), np.nanmean(fut_st, axis=1), np.nan)

# ==============================================================================
# 3. ADDESTRAMENTO SU 2024-2025 -> VALIDAZIONE 15-MIN SU 2026 CIECO
# ==============================================================================
print("[3/4] Addestramento modelli 15-min su 2024-2025 e test cieco su 2026...", flush=True)

FEATS = [
    "err_vec_AR25", "err_vec_ICON", "err_vec_ens", "err_vec_min2m",
    "err_vec_ens_30m", "err_vec_ens_1h",
    "err_ws_AR25", "err_ws_ICON", "err_dir_AR25", "err_dir_ICON",
    "err_gust_AR25", "err_gust_ICON",
    "derr_1h", "derr_2h", "err_acc3h", "spread_2m",
    "err_P_abs", "err_dP_3h", "rad_deficit", "mod_am_thermo", "hour_float"
]

tr_cls = df[train_mask & df["hour"].between(8, 16) & df["fut_vec3h_ens"].notna() & df["err_vec_ens"].notna()].copy()
X_tr = tr_cls[FEATS].fillna(0.0).values
y_tr = (tr_cls["fut_vec3h_ens"] >= 5.5).astype(int).values

lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))
rf = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=80, random_state=42, n_jobs=-1)

lr.fit(X_tr, y_tr)
rf.fit(X_tr, y_tr)

X_all = df[FEATS].fillna(0.0).values
p_lr = lr.predict_proba(X_all)[:, 1]
p_rf = rf.predict_proba(X_all)[:, 1]
p_ens = 0.5 * p_lr + 0.5 * p_rf

df["Aff_LR"]  = np.clip(100.0 * (1.0 - p_lr), 5.0, 98.0)
df["Aff_RF"]  = np.clip(100.0 * (1.0 - p_rf), 5.0, 98.0)
df["Aff_ENS"] = np.clip(100.0 * (1.0 - p_ens), 5.0, 98.0)

# Valutazione su 2026 cieco (ground truth oraria VRMS 10-18 su AR25+ICON ens, confrontabile con v3.1)
df26 = df[df["year"] == 2026].copy()
SAMPLES = ["2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
           "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08"]
SAMPLE_EXPECTED = {
    "2026-05-02": 0, "2026-05-07": 0, "2026-05-08": 1, "2026-05-17": 0,
    "2026-05-18": 0, "2026-06-22": 1, "2026-07-31": 0, "2026-10-08": 1
}

def eval_15m(aff_col, rule_name, rule_fn):
    recs = []
    for dt_str, grp in df26.groupby("date"):
        w10_18 = grp[grp["hour"].between(10, 18) & grp["ws_obs"].notna() & grp["ws_ens"].notna()]
        if len(w10_18) < 28:  # almeno 7 ore (28 step da 15m)
            continue
        vrms = float(np.sqrt(np.mean((w10_18["u_ens"] - w10_18["u_obs"])**2 + (w10_18["v_ens"] - w10_18["v_obs"])**2)))
        op = grp[grp["hour_float"].between(9.0, 16.75) & grp[aff_col].notna()].sort_values("dt").copy()
        if len(op) < 16:
            continue
        # Prima ora di guasto (calcolata su media oraria 10-18 per confronto omogeneo con v3.1)
        hr_err = w10_18.groupby("hour").apply(
            lambda g: float(np.hypot(g["u_ens"].mean() - g["u_obs"].mean(), g["v_ens"].mean() - g["v_obs"].mean()))
        )
        fail_hrs = hr_err[hr_err >= 6.5].index.tolist()
        first_fail = float(fail_hrs[0]) if fail_hrs else np.nan

        score_day, h_alarm = rule_fn(op, aff_col)
        recs.append({
            "date": dt_str, "vrms": vrms, "is_derail": int(vrms >= 6.5),
            "is_gray": int(5.5 <= vrms < 6.5), "score": score_day,
            "h_alarm": h_alarm, "first_fail": first_fail
        })
    v = pd.DataFrame(recs)
    auc = roc_auc_score(v["is_derail"], v["score"])
    al = v["h_alarm"].notna()
    tp = int(((v["is_derail"] == 1) & al).sum())
    fn = int(((v["is_derail"] == 1) & ~al).sum())
    fp_net = int(((v["is_derail"] == 0) & (v["is_gray"] == 0) & al).sum())
    fp_tot = int(((v["is_derail"] == 0) & al).sum())
    pod = 100 * tp / (tp + fn)
    far_net = 100 * fp_net / (tp + fp_net) if (tp + fp_net) > 0 else 0.0
    csi = 100 * tp / (tp + fp_tot + fn)
    tp_df = v[(v["is_derail"] == 1) & al & v["first_fail"].notna()]
    lead = float((tp_df["first_fail"] - tp_df["h_alarm"]).mean()) if len(tp_df) > 0 else np.nan
    samp_ok = 0
    for s in SAMPLES:
        row = v[v["date"] == s]
        if len(row) == 1:
            if int(pd.notna(row["h_alarm"].iloc[0])) == SAMPLE_EXPECTED[s]:
                samp_ok += 1
    return {
        "Modello_15m_Regola": f"{aff_col.replace('Aff_','')} | {rule_name}",
        "ROC_AUC": round(auc, 3), "POD%": round(pod, 1), "FAR_Net%": round(far_net, 1),
        "FP_Net": fp_net, "CSI%": round(csi, 1), "Lead_h": round(lead, 2), "Campioni": f"{samp_ok}/8"
    }

def rule_cons(n_steps, thr):
    def fn(op, col):
        m = op[col].rolling(n_steps, min_periods=n_steps).max()
        hrs = op.loc[m < thr, "hour_float"].tolist()
        return float(100.0 - m.min()), (hrs[0] if hrs else np.nan)
    return fn

def rule_hybrid_15m(n_steps, thr_c, n_fast, thr_fast):
    def fn(op, col):
        m1 = op[col].rolling(n_steps, min_periods=n_steps).max()
        m2 = op[col].rolling(n_fast, min_periods=n_fast).max()
        cond = (m1 < thr_c) | (m2 < thr_fast)
        hrs = op.loc[cond, "hour_float"].tolist()
        score = max(100.0 - m1.min(), (100.0 - m2.min()) * 0.92)
        return float(score), (hrs[0] if hrs else np.nan)
    return fn

def rule_cusum_15m(k, h_thr):
    def fn(op, col):
        p = (100.0 - op[col].values) / 100.0
        s = 0.0
        sv = []
        for pi in p:
            s = max(0.0, s + (pi - k))
            sv.append(s)
        ser = pd.Series(sv, index=op.index)
        hrs = op.loc[ser >= h_thr, "hour_float"].tolist()
        return float(ser.max()), (hrs[0] if hrs else np.nan)
    return fn

results = []
for col in ["Aff_LR", "Aff_RF", "Aff_ENS"]:
    results.append(eval_15m(col, "Cons 45m (3x15m) < 42%", rule_cons(3, 42.0)))
    results.append(eval_15m(col, "Cons 60m (4x15m) < 45%", rule_cons(4, 45.0)))
    results.append(eval_15m(col, "Cons 90m (6x15m) < 48%", rule_cons(6, 48.0)))
    results.append(eval_15m(col, "Hybrid(60m<45 | 30m<28)", rule_hybrid_15m(4, 45.0, 2, 28.0)))
    results.append(eval_15m(col, "Hybrid(90m<48 | 30m<28)", rule_hybrid_15m(6, 48.0, 2, 28.0)))
    results.append(eval_15m(col, "CUSUM(k=0.45, h=1.00)", rule_cusum_15m(0.45, 1.00)))
    results.append(eval_15m(col, "CUSUM(k=0.45, h=1.30)", rule_cusum_15m(0.45, 1.30)))

res_df = pd.DataFrame(results).sort_values(["Campioni", "FAR_Net%", "Lead_h"], ascending=[False, True, False])
print("\n=== RISULTATI DETECTOR 15-MIN (AROME 2.5 + ICON-2I, 2026 CIECO) ===")
print(res_df.to_string(index=False))

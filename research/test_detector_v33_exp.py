import os
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data_lake")

print("[1/4] Caricamento dati LaMMA (15 min) e NWP 3 modelli (1h)...", flush=True)
lamma = pd.read_csv(os.path.join(DATA_DIR, "VADA_(LAMMA).csv"), na_values=[-999, "-999"])
lamma["dt"] = pd.to_datetime(lamma["Data_Ora_solare"], format="%Y/%m/%d %H:%M:%S")
lamma["dt_hour"] = lamma["dt"].dt.floor("h")
lamma["ws_kn"] = lamma["Velocità_del_Vento_Media_[m/s]"] * 1.94384
lamma["gust_kn"] = lamma["Velocità_del_Vento_Massima_[m/s]"] * 1.94384
rad_l = np.deg2rad(lamma["Direzione_Prevalente_del_Vento_[deg]"])
lamma["u_l"] = -lamma["ws_kn"] * np.sin(rad_l)
lamma["v_l"] = -lamma["ws_kn"] * np.cos(rad_l)
# Radiazione cumulata su 15 min (900 s) -> W/m^2 medio nei 15 min
lamma["rad_wm2"] = lamma["Radiazione_Solare_Globale_Cumulata_[J/mq]"] / 900.0
lamma = lamma.sort_values("dt").reset_index(drop=True)

# Aggregazione oraria + feature sub-orarie (ultimo 15-min dell'ora e trend intra-ora)
obs_hr = lamma.groupby("dt_hour").agg(
    ws_obs=("ws_kn", "mean"),
    gust_obs=("gust_kn", "max"),
    u_obs=("u_l", "mean"),
    v_obs=("v_l", "mean"),
    RH_obs=("Umidità_relativa_media_[%]", "mean"),
    P_obs=("Pressione_atmosferica_al_livello_della_stazione_[hPa]", "mean"),
    rad_obs=("rad_wm2", "mean"),
    u_last15=("u_l", "last"),
    v_last15=("v_l", "last"),
    ws_last15=("ws_kn", "last"),
    ws_first15=("ws_kn", "first"),
    ws_std15=("ws_kn", "std"),
).reset_index().sort_values("dt_hour").reset_index(drop=True)

obs_hr["dir_obs"] = (np.rad2deg(np.arctan2(-obs_hr["u_obs"], -obs_hr["v_obs"])) + 360) % 360
obs_hr["dws_intra_h"] = obs_hr["ws_last15"] - obs_hr["ws_first15"]

nwp = pd.read_csv(os.path.join(DATA_DIR, "NWP_ICON2I_AROME_VADA.csv"))
nwp["dt_hour"] = pd.to_datetime(nwp["time_solare"])
nwp = nwp.drop_duplicates(subset=["dt_hour"]).sort_values("dt_hour").reset_index(drop=True)

df = pd.merge(obs_hr, nwp, on="dt_hour", how="inner").sort_values("dt_hour").reset_index(drop=True)
df["date"] = df["dt_hour"].dt.strftime("%Y-%m-%d")
df["year"] = df["dt_hour"].dt.year
df["hour"] = df["dt_hour"].dt.hour

MODELS = {
    "AR_HD": "meteofrance_arome_france_hd",
    "AR25":  "meteofrance_arome_france",
    "ICON":  "italia_meteo_arpae_icon_2i",
}

for tag, suf in MODELS.items():
    ws_c = f"wind_speed_10m_{suf}"
    dr_c = f"wind_direction_10m_{suf}"
    gs_c = f"wind_gusts_10m_{suf}"
    df[f"ws_{tag}"] = df[ws_c]
    df[f"dir_{tag}"] = df[dr_c]
    df[f"gust_{tag}"] = df[gs_c]
    r = np.deg2rad(df[dr_c])
    df[f"u_{tag}"] = -df[ws_c] * np.sin(r)
    df[f"v_{tag}"] = -df[ws_c] * np.cos(r)

# ==============================================================================
# 2. DE-BIASING CLIMATICO SU 2024-2025 (STRICT ANTI-LEAKAGE)
# ==============================================================================
print("[2/4] Calibrazione de-biasing e feature multivariata su 2024-2025...", flush=True)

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

# Errori vento (orari + ultimo 15m) per tutti e 3 i modelli
for tag in MODELS:
    df[f"err_vec_{tag}"] = np.hypot(df["u_obs"] - df[f"u_deb_{tag}"], df["v_obs"] - df[f"v_deb_{tag}"])
    df[f"err_vec_last15_{tag}"] = np.hypot(df["u_last15"] - df[f"u_deb_{tag}"], df["v_last15"] - df[f"v_deb_{tag}"])
    df[f"err_ws_{tag}"] = np.abs(df["ws_obs"] - df[f"ws_deb_{tag}"])
    df[f"bias_ws_{tag}"] = df["ws_obs"] - df[f"ws_deb_{tag}"]
    ang = np.abs(df["dir_obs"] - df[f"dir_deb_{tag}"]) % 360
    df[f"err_dir_{tag}"] = np.minimum(ang, 360 - ang)
    df[f"err_gust_{tag}"] = np.abs(df["gust_obs"] - df[f"gust_deb_{tag}"])
    df[f"derr_1h_{tag}"] = df.groupby("date")[f"err_vec_{tag}"].diff(1).fillna(0.0)
    df[f"derr_2h_{tag}"] = df.groupby("date")[f"err_vec_{tag}"].diff(2).clip(lower=0.0).fillna(0.0)

# Consensus / Spread tra i 3 modelli
u_st = np.column_stack([df["u_deb_AR_HD"], df["u_deb_AR25"], df["u_deb_ICON"]])
v_st = np.column_stack([df["v_deb_AR_HD"], df["v_deb_AR25"], df["v_deb_ICON"]])
n_valid_3m = np.sum(~np.isnan(u_st), axis=1)
df["spread_wind_3m"] = np.hypot(
    np.where(n_valid_3m >= 2, np.nanstd(u_st, axis=1), 0.0),
    np.where(n_valid_3m >= 2, np.nanstd(v_st, axis=1), 0.0),
)
err_st = np.column_stack([df["err_vec_AR_HD"], df["err_vec_AR25"], df["err_vec_ICON"]])
df["err_vec_3m_mean"] = np.nanmean(err_st, axis=1)
df["err_vec_3m_min"]  = np.nanmin(err_st, axis=1)

# Errori Termodinamici / Barici / Radiativi (NWP ICON + AR25 vs LaMMA)
df["P_nwp_mean"] = np.nanmean(np.column_stack([
    df["pressure_msl_italia_meteo_arpae_icon_2i"],
    df["pressure_msl_meteofrance_arome_france"]
]), axis=1)
p_offset = (df.loc[train_mask, "P_obs"] - df.loc[train_mask, "P_nwp_mean"]).mean()
df["err_P_abs"] = np.abs((df["P_obs"] - p_offset) - df["P_nwp_mean"])
df["dP_obs_3h"] = df.groupby("date")["P_obs"].diff(3)
df["dP_nwp_3h"] = df.groupby("date")["P_nwp_mean"].diff(3)
df["err_dP_3h"] = np.abs(df["dP_obs_3h"] - df["dP_nwp_3h"])

df["rad_nwp_mean"] = np.nanmean(np.column_stack([
    df["shortwave_radiation_italia_meteo_arpae_icon_2i"],
    df["shortwave_radiation_meteofrance_arome_france"]
]), axis=1)
df["err_rad_abs"] = np.abs(df["rad_obs"] - df["rad_nwp_mean"])
df["rad_deficit"] = np.maximum(0.0, df["rad_nwp_mean"] - df["rad_obs"]) / (df["rad_nwp_mean"] + 80.0)

df["dRH_obs_3h"] = df.groupby("date")["RH_obs"].diff(3)
df["dWS_obs_3h"] = df.groupby("date")["ws_obs"].diff(3)
df["err_acc3h_AR_HD"] = np.abs(df.groupby("date")["ws_deb_AR_HD"].diff(3) - df["dWS_obs_3h"])

is_morning = (df["hour"] <= 12).astype(float)
df["mod_am_thermo"] = is_morning * (
    np.maximum(0.0, (-df["dRH_obs_3h"] - 4.5) / 8.0).fillna(0.0) +
    np.maximum(0.0, (df["dP_obs_3h"] - 1.0) / 1.0).fillna(0.0)
)

# Target training: errore vettoriale medio futuro t+1..t+3 >= 5.5 kn su AR_HD
err_fut_list = []
for h in range(1, 4):
    is_c = (df["dt_hour"].shift(-h) - df["dt_hour"]) == pd.Timedelta(hours=h)
    valid_h = is_c & df["u_deb_AR_HD"].shift(-h).notna() & df["u_obs"].shift(-h).notna()
    e_h = np.where(valid_h, np.hypot(df["u_deb_AR_HD"].shift(-h) - df["u_obs"].shift(-h),
                                     df["v_deb_AR_HD"].shift(-h) - df["v_obs"].shift(-h)), np.nan)
    err_fut_list.append(e_h)
err_stack = np.column_stack(err_fut_list)
df["fut_vec3h_AR_HD"] = np.where(~np.all(np.isnan(err_stack), axis=1), np.nanmean(err_stack, axis=1), np.nan)

# ==============================================================================
# 3. CONFRONTO ALGORITMI (TRAIN 2024-2025 -> BLIND TEST 2026)
# ==============================================================================
print("[3/4] Addestramento e valutazione algoritmi su 2026 cieco...", flush=True)

FEAT_V31 = [
    "err_vec_AR_HD", "derr_2h_AR_HD", "err_acc3h_AR_HD", "spread_wind_3m", "mod_am_thermo"
]

FEAT_FULL = [
    "err_vec_AR_HD", "err_vec_last15_AR_HD", "err_vec_ICON", "err_vec_AR25",
    "err_vec_3m_mean", "err_vec_3m_min",
    "err_ws_AR_HD", "err_dir_AR_HD", "err_gust_AR_HD",
    "derr_1h_AR_HD", "derr_2h_AR_HD", "err_acc3h_AR_HD",
    "spread_wind_3m", "err_P_abs", "err_dP_3h", "rad_deficit",
    "mod_am_thermo", "hour"
]

tr_cls = df[train_mask & df["hour"].between(8, 16) & df["fut_vec3h_AR_HD"].notna() & df["err_vec_AR_HD"].notna()].copy()
y_tr = (tr_cls["fut_vec3h_AR_HD"] >= 5.5).astype(int).values

models_to_test = {
    "LogReg_v31": (FEAT_V31, LogisticRegression(C=1.0, max_iter=500)),
    "LogReg_Full": (FEAT_FULL, make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500))),
    "HGB_Full": (FEAT_FULL, HistGradientBoostingClassifier(max_depth=3, max_iter=120, learning_rate=0.05, min_samples_leaf=40, l2_regularization=5.0, random_state=42)),
    "RF_Full": (FEAT_FULL, RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=25, random_state=42, n_jobs=-1)),
}

for name, (fcols, clf) in models_to_test.items():
    X_tr = tr_cls[fcols].fillna(0.0).values
    clf.fit(X_tr, y_tr)
    X_all = df[fcols].fillna(0.0).values
    p_fail = clf.predict_proba(X_all)[:, 1]
    df[f"Aff_{name}"] = np.where(df["ws_AR_HD"].notna(), np.clip(100.0 * (1.0 - p_fail), 5.0, 98.0), np.nan)

# Valutazione su 2026 cieco
df26 = df[df["year"] == 2026].copy()
SAMPLES = ["2026-05-02", "2026-05-07", "2026-05-08", "2026-05-17",
           "2026-05-18", "2026-06-22", "2026-07-31", "2026-10-08"]
SAMPLE_EXPECTED = {
    "2026-05-02": 0, "2026-05-07": 0, "2026-05-08": 1, "2026-05-17": 0,
    "2026-05-18": 0, "2026-06-22": 1, "2026-07-31": 0, "2026-10-08": 1
}

def eval_detector(aff_col, rule_name, rule_fn):
    recs = []
    for dt_str, grp in df26.groupby("date"):
        w10_18 = grp[grp["hour"].between(10, 18) & grp["ws_obs"].notna() & grp["ws_deb_AR_HD"].notna()]
        if len(w10_18) < 7:
            continue
        vrms = float(np.sqrt(np.mean((w10_18["u_deb_AR_HD"] - w10_18["u_obs"])**2 + (w10_18["v_deb_AR_HD"] - w10_18["v_obs"])**2)))
        op = grp[grp["hour"].between(9, 16) & grp[aff_col].notna()].sort_values("hour").copy()
        if len(op) < 4:
            continue
        err_inst = np.hypot(w10_18["u_deb_AR_HD"] - w10_18["u_obs"], w10_18["v_deb_AR_HD"] - w10_18["v_obs"])
        fail_hrs = w10_18.loc[err_inst >= 6.5, "hour"].tolist()
        first_fail = fail_hrs[0] if fail_hrs else np.nan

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
            pred = int(pd.notna(row["h_alarm"].iloc[0]))
            if pred == SAMPLE_EXPECTED[s]:
                samp_ok += 1
    return {
        "Modello_Regola": f"{aff_col.replace('Aff_','')} | {rule_name}",
        "ROC_AUC": round(auc, 3), "POD%": round(pod, 1), "FAR_Net%": round(far_net, 1),
        "FP_Net": fp_net, "CSI%": round(csi, 1), "Lead_h": round(lead, 2), "Campioni": f"{samp_ok}/8"
    }

# Regole decisionali: 2h Cons, EWMA, CUSUM, Hybrid (2h Cons OR picco severo)
def rule_2cons(thr):
    def fn(op, col):
        m2 = op[col].rolling(2, min_periods=2).max()
        hrs = op.loc[m2 < thr, "hour"].tolist()
        return float(100.0 - m2.min()), (hrs[0] if hrs else np.nan)
    return fn

def rule_ewma(alpha, thr):
    def fn(op, col):
        ew = op[col].ewm(alpha=alpha, adjust=False).mean()
        hrs = op.loc[ew < thr, "hour"].tolist()
        return float(100.0 - ew.min()), (hrs[0] if hrs else np.nan)
    return fn

def rule_cusum(k, h_thr):
    # CUSUM su probabilita di guasto p = (100 - Aff)/100
    def fn(op, col):
        p = (100.0 - op[col].values) / 100.0
        s = 0.0
        s_vals = []
        for pi in p:
            s = max(0.0, s + (pi - k))
            s_vals.append(s)
        s_ser = pd.Series(s_vals, index=op.index)
        hrs = op.loc[s_ser >= h_thr, "hour"].tolist()
        return float(s_ser.max()), (hrs[0] if hrs else np.nan)
    return fn

def rule_hybrid(thr_2c, thr_inst):
    def fn(op, col):
        m2 = op[col].rolling(2, min_periods=2).max()
        cond = (m2 < thr_2c) | (op[col] < thr_inst)
        hrs = op.loc[cond, "hour"].tolist()
        score = max(100.0 - m2.min(), (100.0 - op[col].min()) * 0.9)
        return float(score), (hrs[0] if hrs else np.nan)
    return fn

results = []
for m in models_to_test.keys():
    col = f"Aff_{m}"
    results.append(eval_detector(col, "2Cons < 48%", rule_2cons(48.0)))
    results.append(eval_detector(col, "EWMA(0.6) < 42%", rule_ewma(0.6, 42.0)))
    results.append(eval_detector(col, "EWMA(0.6) < 45%", rule_ewma(0.6, 45.0)))
    results.append(eval_detector(col, "CUSUM(k=0.35, h=0.45)", rule_cusum(0.35, 0.45)))
    results.append(eval_detector(col, "CUSUM(k=0.40, h=0.40)", rule_cusum(0.40, 0.40)))
    results.append(eval_detector(col, "Hybrid(2C<48 | Inst<28)", rule_hybrid(48.0, 28.0)))

res_df = pd.DataFrame(results).sort_values(["Campioni", "FAR_Net%", "Lead_h"], ascending=[False, True, False])
print("\n=== RISULTATI CONFRONTO DETECTOR (2026 CIECO, N=292) ===")
print(res_df.to_string(index=False))

import os
import sys
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cfr_client import fetch_cfr_sentinels
from src.fetch_vada_lamma_15m import digitize_lamma_day, SESTO_STATION_ID
from src.meteonetwork_client import fetch_meteonetwork_sentinels

OUT_CSV = os.environ.get("SENTINELS_LIVE_CSV", "data/live/sentinels_15m.csv")
COLUMNS = [
    "time_solare",
    "code",
    "Stazione",
    "source",
    "ws_kmh",
    "ws_kn",
    "gust_kmh",
    "gust_kn",
    "wd_deg",
    "temp_c",
    "rh_pct",
    "press_hpa",
    "rad_wm2",
    "fetched_at",
]


def _load_mnw_token() -> str:
    tok = os.environ.get("METEONETWORK_TOKEN", "").strip()
    if tok:
        return tok
    sec_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".streamlit", "secrets.toml")
    if os.path.exists(sec_path):
        try:
            import tomllib
            with open(sec_path, "rb") as f:
                return str(tomllib.load(f).get("METEONETWORK_TOKEN", "")).strip()
        except Exception:
            pass
    return ""


def main():
    now_utc = datetime.now(timezone.utc)
    now_solare = (now_utc + timedelta(hours=1)).replace(tzinfo=None)
    fetched_at = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")

    frames: list[pd.DataFrame] = []

    # 1. CFR Toscana (4 stazioni entroterra immediato: Cecina, Castellina M.ma, Santermo, Montecatini V.C.)
    _, df_cfr_ser, cfr_warn = fetch_cfr_sentinels()
    if cfr_warn:
        print(f"[CFR] {cfr_warn}")
    elif not df_cfr_ser.empty:
        cfr_out = df_cfr_ser.copy()
        cfr_out["source"] = "cfr"
        cfr_out["press_hpa"] = pd.NA
        cfr_out["rad_wm2"] = pd.NA
        cfr_out["fetched_at"] = fetched_at
        frames.append(cfr_out[[c for c in COLUMNS if c in cfr_out.columns]])
        print(f"[CFR] Raccolte {len(cfr_out)} righe su {cfr_out['code'].nunique()} stazioni.")

    # 2. LaMMA Sesto Fiorentino (2395) — ultimi 4 slot (1h)
    try:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0"})
        df_sesto = digitize_lamma_day(now_solare, station_id=SESTO_STATION_ID, session=sess)
        if not df_sesto.empty:
            s_out = df_sesto.tail(4).copy()
            s_out["code"] = SESTO_STATION_ID
            s_out["Stazione"] = "Sesto Fiorentino"
            s_out["source"] = "lamma"
            s_out["gust_kmh"] = pd.NA
            s_out["gust_kn"] = pd.NA
            s_out["fetched_at"] = fetched_at
            frames.append(s_out[[c for c in COLUMNS if c in s_out.columns]])
            print(f"[LaMMA 2395] Raccolti {len(s_out)} slot (ultimo: {s_out.iloc[-1]['time_solare']}).")
    except Exception as exc:
        print(f"[LaMMA 2395] Errore: {exc}")

    # 3. MeteoNetwork (Rosignano, Livorno Calignaia, Ponsacco Valdera, Capraia) se token disponibile
    mnw_tok = _load_mnw_token()
    if mnw_tok:
        try:
            df_mnw, mnw_warn = fetch_meteonetwork_sentinels(mnw_tok)
            if mnw_warn:
                print(f"[MNW] {mnw_warn}")
            if not df_mnw.empty:
                m_out = df_mnw[df_mnw["time_solare_iso"].notna()].copy()
                if not m_out.empty:
                    # Arrotonda allo slot 15 min precedente/più vicino in ora solare per allineamento
                    dt_s = pd.to_datetime(m_out["time_solare_iso"]).dt.floor("15min")
                    m_out["time_solare"] = dt_s.dt.strftime("%Y-%m-%d %H:%M:%S")
                    m_out["source"] = "meteonetwork"
                    m_out["press_hpa"] = m_out.get("smlp_hpa", pd.NA)
                    m_out["fetched_at"] = fetched_at
                    frames.append(m_out[[c for c in COLUMNS if c in m_out.columns]])
                    print(f"[MNW] Raccolte {len(m_out)} stazioni live.")
        except Exception as exc:
            print(f"[MNW] Errore: {exc}")
    else:
        print("[MNW] METEONETWORK_TOKEN non impostato: salto sentinelle MNW.")

    if not frames:
        print("Nessun nuovo dato sentinelle da salvare.")
        return

    new_df = pd.concat(frames, ignore_index=True)
    for col in COLUMNS:
        if col not in new_df.columns:
            new_df[col] = pd.NA
    new_df = new_df[COLUMNS]

    os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)
    if os.path.exists(OUT_CSV):
        old_df = pd.read_csv(OUT_CSV, dtype={"code": str})
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["time_solare", "code"], keep="last")
    else:
        combined = new_df

    combined = combined.sort_values(["time_solare", "code"]).reset_index(drop=True)
    combined.to_csv(OUT_CSV, index=False)
    print(f"[OK] Salvato {OUT_CSV}: {len(combined)} righe totali ({combined['code'].nunique()} stazioni).")


if __name__ == "__main__":
    main()

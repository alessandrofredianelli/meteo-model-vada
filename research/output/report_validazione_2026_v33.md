# Cruscotto di Validazione Detector v3.3 (15-min Multivariato AROME 2.5 + ICON-2I + RF + CUSUM) — 2026 Cieco
- **Modelli valutati:** AROME 2.5 km (`meteofrance_arome_france`) e ICON-2I 2.2 km (`italia_meteo_arpae_icon_2i`).
- **Risoluzione temporale:** 15 minuti (ora solare italiana `Etc/GMT-1`, interpolazione causale delle curve NWP).
- **Grandezze utilizzate:** vento medio `(u, v)`, direzione circolare, raffiche (`gust`), pressione e `dP_3h`, deficit radiazione solare, umidità (`dRH_3h`), spread 2 modelli.
- **Trigger online:** CUSUM su probabilità di deragliamento `p_fail` con parametri `k = 0.45`, `h = 1.00`.
- **Anti-leakage:** de-biasing climatico (settore x ora) e RandomForest calibrati **esclusivamente sul 2024–2025**; validazione sul **2026 cieco**.

## 1. Metriche Operative v3.3 — Tutto il 2026 Cieco (N = 290 giorni)
- **Deragliamenti reali (`VRMS_Netto >= 6.5 kn`):** `58` giorni (`20.0%`) | **Zona grigia (`5.5–6.5 kn`):** `27` giorni.
- **ROC-AUC giornaliera (CUSUM Max):** **`0.972`** (baseline v3.1: `0.964`)
- **POD:** **`82.8%`** (`48/58`) | **FAR Netto (`< 5.5 kn`):** **`2.0%`** (`1` FP, baseline v3.1: `3.3%`)
- **CSI:** **`69.6%`** (baseline v3.1: `63.7%`) | **Lead Time (`Anticipo_h`):** **`-1.21 h`** (baseline v3.1: `-1.34 h`)

## 2. Falsi Allarmi Netti (VRMS_Netto < 5.5 kn)
```text
      Data  Max_R  VRMS_Netto  Bias_Netto  Aff_Min%  CUSUM_Max  Ora_All
2026-01-07  26.77        5.08       -3.24      33.1       1.17     10.0
```

## 3. Pagella sugli 8 Giorni Campione (8/8)
```text
      Data  Max_R  VRMS_Netto  Derail  Aff_Min%  CUSUM_Max  Ora_All  Ora_Guasto Esito
2026-05-02  20.24        4.51       0      51.7       0.08      NaN        11.0    OK
2026-05-07  13.92        3.08       0      86.9       0.00      NaN         NaN    OK
2026-05-08  18.06       11.03       1      16.3       4.55    13.75        13.0    OK
2026-05-17  14.97        3.11       0      50.8       0.04      NaN         NaN    OK
2026-05-18  15.98        3.60       0      53.3       0.02      NaN         NaN    OK
2026-06-22  26.38        8.71       1      23.9       1.71    16.25        15.0    OK
2026-07-31  21.81        3.48       0      82.7       0.00      NaN         NaN    OK
2026-10-08  23.75        7.80       1      26.4       2.89    11.25        11.0    OK
```

## 4. Top 10 Feature Importance (RandomForest 15-min)
```text
err_vec_ens         : 0.1874
err_vec_ens_30m     : 0.1839
err_vec_min2m       : 0.1500
err_vec_ens_1h      : 0.1265
err_vec_AR25        : 0.1061
err_ws_AR25         : 0.0327
err_gust_AR25       : 0.0237
err_vec_ICON        : 0.0223
rad_deficit         : 0.0219
spread_2m           : 0.0217
```

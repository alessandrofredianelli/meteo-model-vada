# Stage 1 — Analog Ensemble Puro sui 4 Nodi ERA5 (Baseline Giornaliera)
- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), target `08:00–20:00`.
- **4 Nodi puri (zero medie spaziali):** `NE_terra`, `NW_mare`, `SE_vada`, `SW_mare`.
- **Filtri rigidi:** stessa ora solare (`±0h`) + cono 925 hPa (`±45°`, fallback `±90°` se `< 10` analoghi).
- **Matching & Pesatura:** finestra mobile 3h `[t-1h, t, t+1h]`, distanza circolare, top `25` analoghi pesati `1/(D+eps)^2.0`.
- **Stimatore centrale:** **P50 puro** (mediana pesata) + banda **P10–P90**.
- **Ottimizzazione pesi:** minimizzazione **CRPS** in Leave-One-Year-Out (**LOYO 2022–2025**), validazione cieca sul **2026**.

## 1. Pesi Ottimizzati (LOYO 2022–2025, minimizzazione CRPS)
```text
delta_T        : 0.0166 (1.7%)
delta_BLH      : 0.0811 (8.1%)
p925_ws_vada   : 0.1025 (10.2%)
p925_wd_vada   : 0.4520 (45.2%)
p850_ws_vada   : 0.0013 (0.1%)
p850_wd_vada   : 0.0611 (6.1%)
ws10_vada      : 0.2855 (28.5%)
```

## 2. Confronto Prestazioni — LOYO 2022–2025 e Test Cieco 2026 (08:00–20:00)
| Dataset | Modello | MAE (kn) | RMSE (kn) | Bias (kn) | CRPS (kn) | Copertura P10–P90 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| LOYO 2022–2025 | AnEn Pesi Uniformi | 2.95 | 3.89 | -0.63 | 2.09 | - |
| LOYO 2022–2025 | **AnEn Pesi Ottimizzati (CRPS)** | **2.84** | **3.78** | **-0.54** | **2.02** | **76.8%** |
| **Test Cieco 2026** | ERA5 Grezzo (`SE_vada`) | 3.86 | 5.06 | -3.10 | - | - |
| **Test Cieco 2026** | AnEn Pesi Uniformi | 2.61 | 3.48 | -0.59 | 1.86 | 79.9% |
| **Test Cieco 2026** | **AnEn P50 Ottimizzato (CRPS)** | **2.54** | **3.41** | **-0.56** | **1.81** | **80.2%** |

## 3. Verifica sugli 8 Giorni Campione (Test Cieco 2026)
```text
      Data  Obs_Max  P50_Max  ERA5_Max  MAE_AnEn  MAE_ERA5  Cov_P10_P90%
2026-05-02     19.3     16.6      11.8      1.84      4.82          92.0
2026-05-07     13.8     13.8       7.4      1.41      3.42          92.0
2026-05-08     17.0     14.4       7.0      3.31      6.69         100.0
2026-05-17     14.2     11.3       7.4      2.80      6.14          67.0
2026-05-18     15.6      9.3       8.1      3.48      4.27          54.0
2026-06-22     24.0     15.4       8.2      3.49      8.16          69.0
2026-07-31     20.3     14.5      12.6      3.26      5.30          69.0
2026-10-08     21.6     13.5      12.4      8.27     11.68          23.0
```

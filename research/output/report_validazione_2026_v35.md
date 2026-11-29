# Cruscotto di Validazione Detector v3.5 (AR25 HistGBR OOF + ICON Sec×Hr) — 2026 Cieco
- **Fuso orario:** ora solare italiana (`Etc/GMT-1`), passo **15 minuti**.
- **De-biasing promosso:** `AR25` con `HistGradientBoostingRegressor` non-lineare (5-fold GroupKFold OOF su `2024–2025`); `ICON` mantenuto su `Settore × Ora` (v3.4).
- **Trigger online CUSUM:** `k = 0.45`, `h_AR25 = 1.50`, `h_ICON = 1.50`, soglia guasto `VRMS >= 6.5` kn.
- **Anti-leakage:** de-biasing e RandomForest calibrati **esclusivamente sul 2024–2025**; validazione sul **2026 cieco**.

## 1. Metriche Operative v3.5 — Tutto il 2026 Cieco
```text
Semaforo  h_CUSUM  Derail_N  ROC_AUC  POD%  FAR_Net%  FP_Net  CSI%  Lead_h
    AR25      1.5        62    0.980  74.2       0.0       0  70.8   -1.47
    ICON      1.5        75    0.969  82.7       3.1       2  74.7   -1.96
```

## 2. Pagella sugli 8 Giorni Campione (v3.5)
```text
      Data  VRMS_AR25  Derail_AR25  Ora_All_AR25  VRMS_ICON  Derail_ICON  Ora_All_ICON
2026-05-02       3.14            0           NaN       6.49            0         10.75
2026-05-07       3.53            0           NaN       2.94            0           NaN
2026-05-08       8.54            1         14.25      12.46            1         14.00
2026-05-17       2.97            0           NaN       2.87            0           NaN
2026-05-18       3.24            0           NaN       3.65            0           NaN
2026-06-22       8.40            1         16.50       8.77            1         16.75
2026-07-31       2.77            0           NaN       3.85            0           NaN
2026-10-08      12.65            1         11.75       7.66            1         11.00
```

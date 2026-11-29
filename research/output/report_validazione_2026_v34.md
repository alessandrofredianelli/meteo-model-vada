# Cruscotto di Validazione Detector v3.4 (Due Semafori Indipendenti 15-min: AROME 2.5 + ICON-2I) — 2026 Cieco
- **Architettura:** due detector indipendenti a passo **15 minuti** (ora solare italiana `Etc/GMT-1`), uno per **AROME 2.5 km** e uno per **ICON-2I 2.2 km**.
- **Grandezze per modello:** vento medio `(u, v)`, direzione circolare, raffiche (`gust`), pressione e `dP_3h`, deficit radiazione solare, umidità (`dRH_3h`).
- **Trigger online CUSUM:** `k = 0.45`, `h_AR25 = 1.00`, `h_ICON = 1.50`.
- **Anti-leakage:** de-biasing climatico (settore x ora) e RandomForest calibrati **esclusivamente sul 2024–2025**; validazione sul **2026 cieco**.

## 1. Metriche Operative v3.4 — Tutto il 2026 Cieco (N = 290 giorni)
```text
Semaforo  h_CUSUM  Derail_N  ROC_AUC  POD%  FAR_Net%  FP_Net  CSI%  Lead_h
    AR25      1.0        66    0.970  86.4       0.0       0  67.1   -0.75
    ICON      1.5        75    0.969  82.7       3.1       2  74.7   -1.96
```

## 2. Pagella sugli 8 Giorni Campione (Semafori Indipendenti)
```text
      Data  VRMS_AR25  Derail_AR25  Ora_All_AR25  VRMS_ICON  Derail_ICON  Ora_All_ICON
2026-05-02       4.22            0           NaN       6.49            0         10.75
2026-05-07       3.85            0           NaN       2.94            0           NaN
2026-05-08      10.10            1         13.75      12.46            1         14.00
2026-05-17       3.81            0           NaN       2.87            0           NaN
2026-05-18       3.94            0           NaN       3.65            0           NaN
2026-06-22       9.56            1         16.00       8.77            1         16.75
2026-07-31       3.54            0           NaN       3.85            0           NaN
2026-10-08       9.81            1         11.75       7.66            1         11.00
```

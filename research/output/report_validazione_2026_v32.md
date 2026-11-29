# Cruscotto di Validazione Detector v3.2 (Media Pesata Asimmetrica + Finestra Anticipo 09-14h) — 2026 Cieco
- **Modelli valutati:** AROME HD (1.3 km), AROME (2.5 km), ICON-2I (2.2 km).
- **Anti-leakage:** de-biasing climatico (settore x ora) e pesi calibrati **esclusivamente sul 2024-2025**; validazione sul **2026 cieco**.

## 1. Confronto Regole Asimmetriche (Finestra Anticipo 09-14h) — Tutto il 2026 (N = 292 giorni)
- **Deragliamenti reali (`VRMS_Netto >= 6.5 kn`):** `78` giorni (`26.7%`) | **Zona grigia (`5.5 - 6.5 kn`):** `32` giorni.
- **ROC-AUC giornaliera (Score Asimmetrico 0.7*t + 0.3*(t-1)):** `0.915`

```text
                                       Regola_Allarme  TP  FP_Tot  FP_Grigia  FP_Netti(<5.5)  FN  POD%  FAR_Tot%  FAR_Netto%  CSI%  OraMed  Anticipo_h
          1. Asimmetrica 0.7t+0.3(t-1) < 50% (09-14h)  62      32         17              15  16  79.5      34.0        19.5  56.4     9.0        0.42
          2. Asimmetrica 0.7t+0.3(t-1) < 48% (09-14h)  62      28         16              12  16  79.5      31.1        16.2  58.5     9.5        0.31
3. Asimmetrica + Soglia Mattino (54%<=11h / 48%>=12h)  63      41         18              23  15  80.8      39.4        26.7  52.9     9.0        0.75
```

## 2. Falsi Allarmi Netti (VRMS_Netto < 5.5 kn) con Regola Asimmetrica + Soglia Mattino
```text
      Data  Max_R  VRMS_Netto  Bias_Netto  Aff_Asym%  Ora_All     Causa_Dom
2026-07-26  14.62        3.50       -0.16      28.87      9.0   Spread_3Mod
2026-09-11  11.58        5.44       -2.97      34.66      9.0   Vento_Suolo
2026-06-12  14.04        2.86       -1.51      34.77      9.0      Accel_3h
2026-08-28  16.68        5.16       -2.50      36.32      9.0 Termo_Baro_AM
2026-08-05   8.08        2.65        0.67      37.51      9.0   Vento_Suolo
2026-03-18  26.40        5.05       -3.63      40.04      9.0      Accel_3h
2026-08-20  19.56        4.91       -1.72      41.23     10.0   Vento_Suolo
2026-07-22  21.35        5.15       -4.05      41.44      9.0   Vento_Suolo
2026-05-16  19.83        5.15       -3.09      46.12      9.0 Termo_Baro_AM
2026-09-22  15.85        4.72       -1.90      46.41      9.0      Accel_3h
```

## 3. Pagella sugli 8 Giorni Campione (v3.2 Asimmetrica)
```text
      Data  Max_R  VRMS_Netto  Derail  Aff_Min%  Aff_Asym%  Ora_All  Ora_Guasto   Causa_Dom
2026-05-02  19.27        5.28       0     60.05      60.26      NaN        13.0 Vento_Suolo
2026-05-07  13.76        4.37       0     76.33      77.98      NaN         NaN Vento_Suolo
2026-05-08  16.98       11.24       1     16.73      17.78     13.0        13.0 Vento_Suolo
2026-05-17  14.24        3.68       0     53.80      53.80      9.0         NaN Vento_Suolo
2026-05-18  15.61        4.03       0     53.77      53.91     10.0        13.0    Accel_3h
2026-06-22  24.02       10.09       1     40.98      52.24      NaN        10.0 Vento_Suolo
2026-07-31  20.32        3.49       0     73.49      74.13      NaN         NaN    Accel_3h
2026-10-08  21.60       10.60       1      6.93       7.41     11.0        11.0 Vento_Suolo
```

# Cruscotto di Validazione Detector v3.1 (Persistenza 2h + Soglia 45-50% + Zona Grigia + Anti-Warning) — 2026 Cieco
- **Modelli valutati:** AROME HD (1.3 km), AROME (2.5 km), ICON-2I (2.2 km).
- **Anti-leakage:** de-biasing climatico (settore x ora) e pesi calibrati **esclusivamente sul 2024-2025**; validazione sul **2026 cieco**.

## 1. Matrice di Confusione e Indici Operativi v3.1 — Tutto il 2026 (N = 292 giorni)
- **Deragliamenti reali (`VRMS_Netto >= 6.5 kn`):** `78` giorni (`26.7%`) | **Zona grigia (`5.5 - 6.5 kn`):** `32` giorni.
- **ROC-AUC giornaliera (Media Mobile 2h Minima):** `0.964`
- **ROC-AUC giornaliera (2 Ore Consecutive Sotto Soglia):** `0.924`

```text
                          Regola_Allarme  TP  FP_Tot  FP_Grigia  FP_Netti(<5.5)  FN  POD%  FAR_Tot%  FAR_Netto%  CSI%  OraMed  Anticipo_h
1. Istantaneo Min < 48% (soglia rivista)  75      45         22              23   3  96.2      37.5        23.5  61.0    10.0        0.15
                2. Media Mobile 2h < 50%  71      25         16               9   7  91.0      26.0        11.2  68.9    11.0       -0.80
                3. Media Mobile 2h < 48%  69      21         15               6   9  88.5      23.3         8.0  69.7    11.0       -0.80
              4. 2 Ore Consecutive < 50%  58      15         12               3  20  74.4      20.5         4.9  62.4    11.5       -1.24
              5. 2 Ore Consecutive < 48%  58      13         11               2  20  74.4      18.3         3.3  63.7    12.0       -1.34
```

## 2. Falsi Allarmi Netti (VRMS_Netto < 5.5 kn) con 2 Ore Consecutive < 48%
```text
      Data  Max_R  VRMS_Netto  Bias_Netto  Aff_2Cons%  Ora_All     Causa_Dom
2026-08-28  16.68        5.16       -2.50       38.12     10.0 Termo_Baro_AM
2026-05-16  19.83        5.15       -3.09       47.73     10.0 Termo_Baro_AM
```

## 3. Guasti Mancati Residui (Deragliamento >= 6.5 kn, ma 2 Ore Consecutive >= 48%)
```text
      Data  Max_R  VRMS_Netto  Bias_Netto  Aff_2Cons%  Aff_Med%     Causa_Dom
2026-03-20  19.74       10.60       -3.37       76.70     67.51   Vento_Suolo
2026-04-13  13.96        9.81       -3.12       70.90     53.23   Vento_Suolo
2026-02-04  12.22        8.27       -0.81       54.95     63.23   Vento_Suolo
2026-05-24  18.89        8.25       -6.16       56.61     62.06      Accel_3h
2026-04-14  14.99        7.79       -1.87       52.99     61.86   Vento_Suolo
2026-02-17  24.80        7.69       -5.81       53.01     51.99 Termo_Baro_AM
2026-01-13  18.44        7.61       -5.83       52.17     55.09   Vento_Suolo
2026-05-06  23.30        7.60       -5.61       55.16     58.20   Vento_Suolo
2026-10-10  12.64        7.49       -3.86       58.85     69.24   Vento_Suolo
2026-03-26  26.82        7.41       -4.53       50.87     49.76      Accel_3h
```

## 4. Pagella sugli 8 Giorni Campione (v3.1)
```text
      Data  Max_R  VRMS_Netto  Derail  Aff_Min%  Aff_Roll2h%  Aff_2Cons%  Ora_All48   Causa_Dom
2026-05-02  19.27        5.28       0     60.05        60.20       60.35        NaN Vento_Suolo
2026-05-07  13.76        4.37       0     63.77        68.03       72.30        NaN Vento_Suolo
2026-05-08  16.98       11.24       1      8.14        12.44       16.73       14.0 Vento_Suolo
2026-05-17  14.24        3.68       0     53.80        61.95       70.11        NaN Vento_Suolo
2026-05-18  15.61        4.03       0     53.77        54.00       54.23        NaN    Accel_3h
2026-06-22  24.02       10.09       1     15.61        25.28       34.96       16.0 Vento_Suolo
2026-07-31  20.32        3.49       0     73.14        73.94       74.40        NaN Vento_Suolo
2026-10-08  21.60       10.60       1      6.93         7.73        8.52       12.0 Vento_Suolo
```

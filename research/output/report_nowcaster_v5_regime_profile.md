# Validazione Cieca Nowcaster Stage 2 v5 (Regime-Clock + Direct-Level 3D + Gate Raffinato)
- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), passo **15 minuti**.
- **Anti-leakage:** addestramento esclusivamente sul **`2024–2025`**, validazione cieca sul **`2026`**.
- **Parametri Gate v5:** `{'w_min': 0.35, 'obs_lo': 2.0, 'obs_hi': 7.0, 'div_lo': 4.0, 'div_hi': 10.0, 'lapse_min': 5.0, 'rega_prob_min': 0.7, 'rega_ws100_pm_min': 15.0, 'rega_dt_min': -0.5, 'rega_w': 0.9}`

## 1. Confronto Globale 2026 Cieco (`v4_prod` vs `v5_refined`)
```text
  h    Modello  All26  Forti  BiasF  Jun16  8Samp  RegA_str  Jul3  Jul3_post
+1h    v4_prod   1.67   2.06  -1.13   1.66   1.60      1.84  2.58       2.48
+1h v5_refined   1.68   2.04  -1.14   1.66   1.57      1.71  2.57       2.43
+2h    v4_prod   1.90   2.43  -1.52   2.03   1.81      2.25  2.72       3.13
+2h v5_refined   1.91   2.41  -1.50   2.05   1.84      2.15  2.47       2.46
+3h    v4_prod   1.96   2.61  -1.73   2.24   2.10      2.75  2.65       3.44
+3h v5_refined   1.99   2.63  -1.79   2.22   2.08      2.47  2.37       2.23
+4h    v4_prod   1.99   2.69  -1.81   2.30   2.12      2.71  2.94       2.92
+4h v5_refined   2.01   2.66  -1.84   2.21   2.14      2.52  2.66       1.64
+5h    v4_prod   1.99   2.70  -1.84   2.30   2.24      2.63  2.79       2.18
+5h v5_refined   2.02   2.79  -1.98   2.20   2.25      2.49  2.70       1.94
```

## 2. 16 Giornate Maestrale Giugno 2026 (`v4` vs `v5`)
```text
      Data                   Nota  v4_+1h  v5_+1h  v4_+2h  v5_+2h  v4_+3h  v5_+3h
2026-06-01       maestrale debole    1.90    1.90    2.96    3.08    3.63    3.67
2026-06-04       maestrale debole    1.23    1.22    1.10    1.04    1.10    1.03
2026-06-05     maestrale discreto    1.45    1.46    1.83    1.77    1.63    1.78
2026-06-06       maestrale debole    1.75    1.72    2.28    2.22    2.34    2.11
2026-06-07       maestrale debole    1.50    1.49    1.72    1.75    1.75    1.77
2026-06-11     maestrale discreto    1.68    1.60    1.64    1.80    2.08    2.15
2026-06-12       maestrale debole    1.50    1.44    2.18    2.09    2.39    2.20
2026-06-14       maestrale debole    1.62    1.60    2.22    2.19    2.65    2.59
2026-06-20       maestrale debole    1.32    1.25    1.39    1.40    1.52    1.48
2026-06-21       maestrale debole    1.17    1.21    1.24    1.27    1.32    1.42
2026-06-22 maestrale forte discon    2.17    2.27    2.59    2.79    3.39    3.25
2026-06-23     maestrale discreto    2.49    2.71    3.41    3.56    3.75    3.90
2026-06-25 maestrale debole in cr    1.65    1.66    2.16    2.22    1.61    1.57
2026-06-26       maestrale debole    1.50    1.52    1.54    1.53    1.71    1.77
2026-06-27       maestrale debole    1.65    1.56    2.13    2.16    2.53    2.45
2026-06-29        maestrale forte    1.96    1.91    2.07    1.95    2.06    1.95
```
- **Media 16 Giugno (+1h):** `v4 = 1.66 kn` -> **`v5 = 1.66 kn`**
- **Media 16 Giugno (+2h):** `v4 = 2.03 kn` -> **`v5 = 2.05 kn`**
- **Media 16 Giugno (+3h):** `v4 = 2.22 kn` -> **`v5 = 2.19 kn`**

## 3. 8 Giorni Campione + 03/07/2026 (`v4` vs `v5`)
```text
      Data  Obs_Max  v4_Max+1h  v5_Max+1h  v4_+1h  v5_+1h  v4_+2h  v5_+2h  v4_+3h  v5_+3h  v4_+5h  v5_+5h
2026-05-02     20.2       19.7       19.4    0.97    0.94    0.91    0.85    1.04    0.98    0.90    0.90
2026-05-07     13.9       13.8       14.0    1.08    1.07    1.27    1.22    1.30    1.29    1.34    1.23
2026-05-08     18.1       16.7       18.4    1.98    2.06    1.86    2.47    2.49    2.76    2.92    2.77
2026-05-17     15.0       12.7       12.6    1.19    1.21    1.87    1.88    2.23    2.27    2.09    2.00
2026-05-18     16.0       14.6       14.3    1.71    1.71    2.17    2.08    2.25    2.09    2.37    2.07
2026-06-22     26.4       23.6       19.2    2.17    2.27    2.59    2.79    3.39    3.25    3.89    3.77
2026-07-31     21.8       19.2       18.9    1.16    1.08    1.17    1.08    1.19    1.16    1.54    1.54
2026-10-08     23.8       21.8       21.7    2.48    2.13    2.60    2.34    2.91    2.80    2.78    3.58
2026-07-03     24.8       22.7       22.5    2.58    2.57    2.72    2.47    2.65    2.37    2.79    2.70
```

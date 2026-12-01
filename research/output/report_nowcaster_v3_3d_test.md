# Test Nowcaster Stage 2 v3 (Grecale in Quota `925 hPa` + `Lapse 925–850` + Dipoli `ΔP R4–R6` + Target Persistenza Reale)
- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), passo **15 minuti**.
- **Anti-leakage:** addestramento esclusivamente sul **`2024–2025`** (Aprile–Ottobre), validazione cieca sul **`2026`**.
- **Innovazioni fisiche testate rispetto a `v2` (Vada + Sesto):**
  1. **Target Persistenza Reale (`ws_obs_fut - ws_obs_t0`)** invece di `ws_obs_fut - ws_corr_fut`: se AROME deraglia e crolla a 8 kn mentre a Vada ci sono 20 kn, il Nowcaster v3 non viene più trascinato verso il basso!
  2. **Motore 3D Completo in ingresso (`t0` e `t0+h`):** `ens_cross30_925` (Grecale/NNE a 750m), `ens_wnw925`, `ens_ws925`, `ens_lapse_925_850`, `dP_R4_NNW_SSE` (20km), `dP_R5_NNW_SSE` (40km), `dP_R6_NW_SE` (70km), `dP_Pull_Follonica_R6`, `dT_R4_E_W`, `ws100_R2_NW`.

## 1. Confronto Globale 2026 Cieco (Aprile–Ottobre `08:00–20:00`, 15 min)
```text
Orizzonte                                Modello  MAE_All26  RMSE_All26  MAE_Forti>=15kn  Bias_Forti>=15kn
      +1h                Nowcaster v2 (Baseline)       1.70        2.35             2.29             -1.41
      +1h Nowcaster v3 (3D Engine + Persistenza)       1.67        2.34             2.14             -1.06
      +2h                Nowcaster v2 (Baseline)       1.95        2.67             2.80             -1.94
      +2h Nowcaster v3 (3D Engine + Persistenza)       1.91        2.64             2.52             -1.45
      +3h                Nowcaster v2 (Baseline)       1.99        2.74             2.90             -2.02
      +3h Nowcaster v3 (3D Engine + Persistenza)       2.00        2.75             2.78             -1.60
```

## 2. Confronto sulle 16 Giornate di Maestrale di Giugno 2026 (`v2` vs `v3 3D Engine`)
```text
      Data                 Nota  v2_+1h  v3_+1h  v2_+2h  v3_+2h  v2_+3h  v3_+3h
2026-06-01     maestrale debole    2.66    2.30    3.60    3.35    3.78    3.75
2026-06-04     maestrale debole    1.16    1.16    1.07    1.10    1.06    1.02
2026-06-05   maestrale discreto    1.49    1.40    1.77    1.87    1.78    1.63
2026-06-06     maestrale debole    1.50    1.59    1.67    1.89    1.72    2.06
2026-06-07     maestrale debole    1.48    1.53    1.82    1.75    1.80    1.80
2026-06-11   maestrale discreto    1.67    1.71    1.54    2.17    1.73    2.55
2026-06-12     maestrale debole    1.85    1.75    2.22    2.05    2.40    2.18
2026-06-14     maestrale debole    1.96    1.67    2.54    2.36    2.56    2.69
2026-06-20     maestrale debole    1.40    1.23    1.71    1.58    1.78    1.55
2026-06-21     maestrale debole    1.12    1.08    1.15    1.19    1.12    1.17
2026-06-22 maestrale forte disc    2.91    2.21    3.82    2.55    3.88    3.23
2026-06-23   maestrale discreto    2.40    2.53    3.29    3.33    3.38    3.48
2026-06-25 maestrale debole in     1.77    1.76    2.40    2.25    1.84    1.86
2026-06-26     maestrale debole    1.75    1.53    2.18    1.77    2.27    1.97
2026-06-27     maestrale debole    1.92    1.89    2.86    2.67    2.96    3.14
2026-06-29      maestrale forte    2.40    2.07    2.36    2.36    2.35    2.27
```
- **Media 16 Giornate Giugno (`+1h`):** `v2 = 1.84 kn` $\rightarrow$ **`v3 = 1.71 kn`**
- **Media 16 Giornate Giugno (`+2h`):** `v2 = 2.25 kn` $\rightarrow$ **`v3 = 2.14 kn`**
- **Media 16 Giornate Giugno (`+3h`):** `v2 = 2.28 kn` $\rightarrow$ **`v3 = 2.27 kn`**

## 3. Confronto sugli 8 Giorni Campione + `03/07/2026` (`v2` vs `v3 3D Engine`)
```text
      Data  Obs_Max  v2_Max+1h  v3_Max+1h  v2_+1h  v3_+1h  v2_+2h  v3_+2h  v2_+3h  v3_+3h
2026-05-02     20.2       19.7       19.6    1.01    1.01    1.01    0.86    1.04    0.84
2026-05-07     13.9       13.1       13.3    1.04    1.00    1.15    1.09    1.01    1.01
2026-05-08     18.1       15.2       15.5    2.25    2.03    3.21    2.25    3.55    2.99
2026-05-17     15.0       13.4       13.0    1.32    1.29    1.77    1.96    1.82    2.17
2026-05-18     16.0       14.4       14.3    1.45    1.62    1.75    1.87    1.70    1.93
2026-06-22     26.4       18.2       21.8    2.91    2.21    3.82    2.55    3.88    3.23
2026-07-31     21.8       19.6       19.5    1.16    1.18    1.11    1.18    1.05    1.37
2026-10-08     23.8       22.0       21.9    2.55    2.54    2.98    2.78    3.45    3.23
2026-07-03     24.8       20.2       21.5    3.71    3.27    4.16    3.72    4.60    4.07
```

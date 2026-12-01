# Analisi Determinanti per Regime Operativo (Aprile–Settembre, Ora Solare `Etc/GMT-1`)
- **Regime A (Inversione Repentina da Grecale):** `08:00–11:45` vento da terra (`350°–130°`) per `>=50%` degli slot e media `>=5 kn`. Target: **Sfonda sì/no** (`>=1h` continua `NW >=7 kn`), **Ora sfondamento**, **Intensità & Raffica `>=16 kn` per 1h**.
- **Regime B (Senza Inversione da Grecale):** Target: **Raffica `>=16 kn` da Maestrale per `>=1h` consecutiva** (Sì/No) e **Ora di inizio**.
- **Regime B-Crescendo ('Salito piano piano'):** già Maestrale (`250°–340°` per `>=50%` tra `09:00–11:45`) ma con **raffica media `< 10 kn`** prima delle `12:00` $\rightarrow$ Target: **arriva a raffica `>=16 kn` per `>=1h` consecutiva** (Sì/No) e **Ora di inizio**.

## 1. REGIME A — Giorni con Grecale/Terra al Mattino (`08:00–11:45 >= 50%` terra, `>= 5 kn`)
- **Campione 2022–2026 (Apr–Set):** **`151` giorni** -> **Sfonda Maestrale:** `80` (`53.0%`) | **Non sfonda:** `71` (`47.0%`).
- **Campione 2024–2026 (con griglia 89 punti):** **`100` giorni** -> **Sfonda:** `51` | **Non sfonda:** `49`.

### 1A. Cosa decide se SFONDA o NON SFONDA? (Ranking ROC-AUC su `2022–2026` ERA5+LaMMA e su `2024–2026` Concentrici 89 punti)
**Top Determinanti Fisici (`2022–2026`, ERA5 + Stazioni Reali):**
```text
        Determinante  ROC_AUC Direzione  Media_SI  Media_NO   N
         era_dBLH_pm    0.798         +    580.12    246.41 151
       era_wnw925_pm    0.781         +     -0.80     -6.54 151
          era_tcc_am    0.753         -     29.41     60.36 151
          era_tcc_pm    0.739         -     31.12     61.16 151
         am_rad_mean    0.731         +    520.53    370.32 151
          ws_gcas_am    0.728         -      6.41      8.83 151
dP_real_Pian_Foll_pm    0.727         +      0.43      0.02 145
lapse_real_giglio_pm    0.724         -      2.33      3.05 130
era_lapse_925_850_pm    0.719         +      5.67      4.70 151
lapse_real_giglio_am    0.719         -      1.63      2.89 130
     era_dT_NE_SW_pm    0.693         +      1.63      0.72 151
         era_dBLH_am    0.690         +    168.89     55.12 151
```
**Top Determinanti sui Cerchi Concentrici (`2024–2026`, 89 punti Open-Meteo):**
```text
             Determinante  ROC_AUC Direzione  Media_SI  Media_NO   N
        ar25_nw_comp10_pm    0.911         +      5.57     -2.24 100
        nwp_ens_wnw925_pm    0.780         +     -1.10     -6.50  60
         nwp_ens_ws925_pm    0.772         -      9.79     16.43  60
 nwp_ens_lapse_925_850_am    0.772         +      4.77      4.01  60
 nwp_ens_lapse_925_850_pm    0.735         +      5.40      4.53  60
nwp_ens_lapse_925_850_max    0.734         +      5.95      5.19  60
             dT_R4_E_W_pm    0.703         +      2.61      1.17 100
           dT_R5_SE_NW_pm    0.693         +      1.77      0.34 100
             dP_R6_W_E_pm    0.666         +      0.05     -0.41 100
  dP_Pull_Follonica_R6_pm    0.662         +      0.63      0.40 100
        nwp_ens_wnw925_am    0.657         +     -5.63     -8.79  60
          ws100_R2_NW_max    0.634         -     14.69     17.75 100
```
### 1B. Quando SFONDA: cosa decide l'ORA dello sfondamento (più presto vs più tardi) e l'INTENSITÀ (raffica >=16 kn per 1h)?
```text
               Variabile  Spearman_con_Ora_Sfondamento  N
          ar25_ora_sfond                         0.473 48
              am_ws_mean                         0.394 51
           era_wnw925_am                        -0.260 51
          dP_R6_NW_SE_am                         0.119 51
 dP_Pull_Follonica_R6_am                         0.114 51
nwp_ens_lapse_925_850_pm                         0.083 33
            dT_R4_E_W_pm                        -0.021 51
      era_cross30_925_am                         0.020 51
```
- Errore medio dell'ora di sfondamento prevista da AROME 10m: **`86 minuti`** (su `48` giorni).
**Una volta sfondato, cosa decide se fa Raffica `>= 16 kn` per 1 ora (`2022–2026`, `N=80`):**
```text
        Determinante  ROC_AUC Direzione  Media_SI  Media_NO  N
  era_cross30_925_pm    0.897         +     10.48     -0.04 80
  era_cross30_925_am    0.844         +     13.52      0.73 80
dP_real_Pian_Foll_pm    0.800         +      0.70      0.04 77
        era_ws925_pm    0.781         +     12.25      8.20 80
      am_gust_spread    0.765         +      4.37      3.24 80
dP_real_Vada_Foll_pm    0.751         +      0.42     -0.33 77
dP_real_Vada_Foll_am    0.741         +      0.36     -0.36 77
          am_ws_mean    0.739         +     12.19      8.88 80
```

## 2. REGIME B — Giorni SENZA Inversione da Grecale (`Raffica >= 16 kn` per `>= 1 ora` consecutiva)
- **Campione 2022–2026 (Apr–Set):** **`712` giorni** -> **Raggiunge `>=16 kn` per 1h:** `171` (`24.0%`).
- **Campione 2024–2026 (con griglia 89 punti):** **`449` giorni** -> **Raggiunge `>=16 kn` per 1h:** `136` (`30.3%`).

**Top Determinanti Fisici (`2022–2026`, ERA5 + Stazioni Reali):**
```text
        Determinante  ROC_AUC Direzione  Media_SI  Media_NO   N
era_lapse_925_850_pm    0.690         +      5.06      4.25 710
      am_gust_spread    0.671         +      2.45      1.80 712
       era_wnw925_pm    0.665         +      4.48      0.31 710
era_lapse_925_850_am    0.657         +      4.64      3.96 710
        era_ws925_am    0.647         +     11.00      8.40 710
          am_ws_mean    0.647         +      9.28      7.12 712
  era_cross30_925_pm    0.638         +     -0.17     -3.36 710
  era_cross30_925_am    0.634         +      0.07     -2.65 710
    era_blh_terra_pm    0.628         +    965.58    843.44 710
        era_ws925_pm    0.625         +     10.23      8.17 710
          ws_gcas_pm    0.604         +      6.33      5.64 712
    era_blh_terra_am    0.591         +    677.82    603.39 710
```
**Top Determinanti sui Cerchi Concentrici (`2024–2026`, 89 punti Open-Meteo):**
```text
             Determinante  ROC_AUC Direzione  Media_SI  Media_NO   N
        ar25_nw_comp10_pm    0.886         +     11.68      4.10 449
          ar25_ws10_R0_pm    0.824         +     13.50      8.40 449
          ws100_R2_NW_max    0.814         +     18.83     11.95 449
           ws100_R2_NW_pm    0.814         +     14.72      9.01 449
        ar25_gust10_R0_pm    0.811         +     17.67     11.45 449
       ar25_gust10_R0_max    0.811         +     21.77     14.40 449
          icon_ws10_R0_pm    0.787         +     11.27      8.39 293
       icon_gust10_R0_max    0.787         +     22.84     17.33 293
nwp_ens_lapse_925_850_max    0.782         +      5.99      5.02 293
        icon_gust10_R0_pm    0.772         +     19.81     15.24 293
 nwp_ens_lapse_925_850_pm    0.757         +      5.47      4.47 293
 nwp_ens_lapse_925_850_am    0.728         +      4.87      3.98 292
```

## 3. REGIME B-CRESCENDO ('Salito Piano Piano': già Maestrale `09:00–11:45` con raffica `< 10 kn` -> esplode `>= 16 kn` per 1h?)
- **Campione 2022–2026 (Apr–Set):** **`195` giorni** -> **Sale a raffica `>=16 kn` per 1h:** `57` (`29.2%`) | **Resta debole (`<16 kn`):** `138`.
- **Campione 2024–2026 (con griglia 89 punti):** **`154` giorni** -> **Sale a `>=16 kn` per 1h:** `47` (`30.5%`).

**Top Determinanti Fisici nel Crescendo (`2022–2026`, ERA5 + Stazioni Reali):**
```text
        Determinante  ROC_AUC Direzione  Media_SI  Media_NO   N
  era_cross30_925_pm    0.780         +      3.54     -1.35 193
  era_cross30_925_am    0.780         +      4.31     -0.01 193
era_lapse_925_850_pm    0.775         +      5.42      4.29 193
        era_ws925_am    0.714         +      8.16      5.75 193
          am_ws_mean    0.704         +      5.97      5.20 195
dP_real_Pian_Foll_pm    0.702         +      0.65      0.48 186
         era_dBLH_pm    0.702         +    529.41    381.55 193
     era_dT_NE_SW_pm    0.689         +      3.16      2.55 193
       era_wnw850_pm    0.685         -     -0.95      2.57 193
        era_ws925_pm    0.679         +      7.07      5.71 193
era_lapse_925_850_am    0.675         +      4.86      4.12 193
    era_blh_terra_pm    0.673         +    928.41    743.23 193
```
**Top Determinanti nel Crescendo sui Cerchi Concentrici (`2024–2026`, 89 punti Open-Meteo):**
```text
             Determinante  ROC_AUC Direzione  Media_SI  Media_NO   N
           ws100_R2_NW_pm    0.884         +     12.73      8.16 154
   nwp_ens_cross30_925_pm    0.876         +      4.26     -2.06 105
          ws100_R2_NW_max    0.876         +     16.28     10.64 154
          ar25_ws10_R0_pm    0.873         +     11.93      7.96 154
   nwp_ens_cross30_925_am    0.860         +      5.59      0.08 104
        ar25_nw_comp10_pm    0.856         +     11.35      7.38 154
       ar25_gust10_R0_max    0.847         +     17.98     12.76 154
        ar25_gust10_R0_pm    0.845         +     14.64     10.53 154
 nwp_ens_lapse_925_850_pm    0.842         +      5.92      4.63 105
nwp_ens_lapse_925_850_max    0.833         +      6.32      5.15 105
         dP_R4_NNW_SSE_pm    0.808         +      0.23      0.02 154
         dP_R5_NNW_SSE_pm    0.792         +      0.70      0.40 154
```

## 4. Verifica Operativa Cieca sul 2026 (`Training 2024–2025 -> Test 2026`, ZERO Leakage)
```text
                                            Regime_Target  N_2026  Positivi_2026  AUC_Solo_AROME_ICON_10m  AUC_Con_Motore_3D_Cerchi  Prec_Solo10m  Rec_Solo10m  Prec_Con3D  Rec_Con3D
            Regime A: Grecale -> SFONDA Maestrale (Sì/No)      31             14                    0.899                     0.933          0.86         0.86        0.68       0.93
    Regime B: No Grecale -> Raffica >=16kn per 1h (Sì/No)     152             43                    0.892                     0.905          0.84         0.63        0.78       0.65
Regime B-Crescendo: <10kn AM -> Raffica >=16kn 1h (Sì/No)      64             19                    0.833                     0.875          0.71         0.26        0.72       0.68
```

## 5. Regole Fisiche Semplici (Soglie Dirette per Leggere la Giornata)
### Regime A — Sfonda sì/no (2022–2026) (`N = 145`)
```text
|--- era_wnw925_pm <= -6.75
|   |--- era_cross30_925_pm <= 2.05
|   |   |--- class: 0
|   |--- era_cross30_925_pm >  2.05
|   |   |--- class: 0
|--- era_wnw925_pm >  -6.75
|   |--- era_dT_NE_SW_pm <= 0.68
|   |   |--- class: 0
|   |--- era_dT_NE_SW_pm >  0.68
|   |   |--- class: 1

```
### Regime B-Crescendo — Da <10kn a >=16kn 1h (2022–2026) (`N = 184`)
```text
|--- era_cross30_925_pm <= 4.36
|   |--- dP_real_Pian_Foll_pm <= 0.58
|   |   |--- class: 0
|   |--- dP_real_Pian_Foll_pm >  0.58
|   |   |--- class: 0
|--- era_cross30_925_pm >  4.36
|   |--- era_lapse_925_850_pm <= 6.03
|   |   |--- class: 1
|   |--- era_lapse_925_850_pm >  6.03
|   |   |--- class: 1

```

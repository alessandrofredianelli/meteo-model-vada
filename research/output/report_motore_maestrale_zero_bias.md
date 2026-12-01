# Analisi Zero-Bias del Determinante ('Motore') del Maestrale a Vada (2022–2026)
- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`) su tutte le serie.
- **Fonti Dati Reali & Atmosferiche Integrate (Marzo–Ottobre 2022–2026):**
  1. **Osservazioni Reali LaMMA 15m (`VADA 3950` + 8 Stazioni Tirreniche/Costiere):** `SAN_VINCENZO` (29 km SSE), `FOLLONICA` (54 km SE), `PIANOSA` (89 km SSW, mare aperto), `CASTIGLIONE` (75 km SE), `MONTECRISTO` (114 km S, quota 85m), `GIGLIO_PORTO` (118 km SSE, 0m), `GIGLIO_CASTELLO` (118 km SSE, **quota 470m s.l.m.**, sonda reale in quota!).
  2. **Rianalisi ERA5 3D (`ERA5_Vada_Surface_All_RawNodes` + `ERA5_Vada_Pressure_All_RawNodes`):** 4 nodi puri attorno a Vada (`NW_mare`, `NE_terra`, `SW_mare`, `SE_vada`) con superficie (`10m, T2m, P_surf, BLH, TCC`) e livelli in quota **`925 hPa` (~750m)** e **`850 hPa` (~1500m)**.
  3. **Modelli NWP Alta Risoluzione a $t_0$ (`NWP_ICON2I_AROME_VADA.csv`):** `AROME 2.5km`, `AROME-HD 1.3km`, `ICON-2I 2.2km` (2024–2026).

## 1. Ranking Zero-Bias (Orario `12:00–18:00`, Aprile–Settembre 2022–2026)
### 1A. Cosa determina l'INGRESSO e la COMPONENTE di Maestrale a Vada (`maestrale_comp_vada`, su tutte le giornate `N = 5107` ore)?
```text
             Variabile  Pearson_r  Abs_r  Spearman_rho  Mutual_Info  N_ore
            wnw_10m_SW      0.796  0.796         0.775        0.534   5107
            wnw_10m_SE      0.778  0.778         0.744        0.502   5107
            wnw_10m_NW      0.759  0.759         0.733        0.446   5107
     dP_real_Vada_Cast      0.531  0.531         0.559        0.335   1556
            wnw_925_SE      0.525  0.525         0.479        0.251   5107
            wnw_925_NW      0.439  0.439         0.389        0.197   5107
     dP_real_Vada_Gpor      0.394  0.394         0.335        0.108   4131
    lapse_925_850_vada      0.380  0.380         0.365        0.139   5107
        cross30_925_SE      0.369  0.369         0.397        0.327   5107
     dP_real_Pian_Foll      0.365  0.365         0.390        0.163   4951
     dP_real_Vada_Foll      0.323  0.323         0.302        0.106   4951
   dT_NE_terra_NW_mare      0.316  0.316         0.310        0.090   5107
      shear_ws_925_10m     -0.303  0.303        -0.291        0.123   5107
  BLH_ratio_terra_mare      0.302  0.302         0.271        0.088   5107
  lapse_surf_850_terra      0.294  0.294         0.277        0.061   5107
       tcc_pct_SE_vada     -0.292  0.292        -0.249        0.055   5107
    p925_ws_kn_SE_vada     -0.288  0.288        -0.219        0.160   5107
    p850_ws_kn_SE_vada     -0.267  0.267        -0.260        0.082   5107
   dT_NE_terra_SW_mare      0.262  0.262         0.250        0.065   5107
 dBLH_NE_terra_SW_mare      0.236  0.236         0.187        0.055   5107
dP_era5_SWmare_NEterra      0.217  0.217         0.157        0.068   5107
     shear_dir_925_10m      0.212  0.212         0.242        0.111   5107
          dT_925_NE_SW      0.186  0.186         0.186        0.053   5107
 dP_era5_SWmare_SEvada      0.186  0.186         0.140        0.071   5107
    dT_SE_vada_SW_mare      0.163  0.163         0.151        0.069   5107
```

### 1B. Quando il Maestrale è ATTIVO (`250°–335°`, `N = 3413` ore), cosa determina la sua INTENSITÀ (`ws_vada` da 6 a 26 kn)?
```text
             Variabile  Pearson_r  Abs_r  Spearman_rho  Mutual_Info  N_ore
            wnw_10m_SW      0.601  0.601         0.626        0.238   3413
       ws10_kn_NW_mare      0.531  0.531         0.476        0.165   3413
       ws10_kn_SE_vada      0.508  0.508         0.485        0.147   3413
            wnw_10m_NW      0.451  0.451         0.484        0.165   3413
            wnw_10m_SE      0.438  0.438         0.469        0.176   3413
    lapse_925_850_vada      0.387  0.387         0.380        0.109   3413
    p925_ws_kn_SE_vada      0.374  0.374         0.284        0.116   3413
         blh_m_SW_mare      0.328  0.328         0.233        0.080   3413
         blh_m_SE_vada      0.323  0.323         0.256        0.072   3413
        blh_m_NE_terra      0.278  0.278         0.230        0.079   3413
        cross30_925_SE      0.275  0.275         0.366        0.245   3413
  lapse_surf_850_terra      0.272  0.272         0.276        0.060   3413
lapse_real_giglio_470m      0.241  0.241         0.233        0.034   2744
            wnw_925_SE      0.212  0.212         0.160        0.070   3413
     dP_real_Vada_Cast      0.197  0.197         0.322        0.187   1117
     dP_real_Pian_Foll      0.148  0.148         0.220        0.063   3293
      shear_ws_925_10m      0.139  0.139         0.068        0.064   3413
            wnw_925_NW      0.134  0.134         0.078        0.036   3413
    dT_SE_vada_SW_mare      0.134  0.134         0.140        0.079   3413
    p850_ws_kn_SE_vada      0.132  0.132         0.066        0.055   3413
 dBLH_NE_terra_SW_mare      0.131  0.131         0.074        0.050   3413
dP_era5_SWmare_NEterra     -0.130  0.130        -0.106        0.015   3413
 dP_era5_NWmare_SEvada      0.129  0.129         0.166        0.053   3413
     dP_real_Vada_Gpor      0.127  0.127         0.140        0.026   2744
     dP_real_Vada_Foll      0.121  0.121         0.120        0.025   3293
```

## 2. Precursori Mattutini (`08:00–11:00`) della Potenza Pomeridiana (`12:00–18:00`)
- Totale giornate Aprile–Settembre analizzate: **`730` giorni** (`2022–2026`).
- Giornate con Maestrale pomeridiano attivo (`>=50%` ore tra `250°–335°`): **`506` giorni**.

### 2A. Quali variabili misurate la MATTINA (`08:00–11:00`) predicono il PICCO/MEDIA del Maestrale nel pomeriggio?
```text
            Variabile  Pearson_r  Abs_r  Spearman_rho  Mutual_Info  N_ore
      ws10_kn_SE_vada      0.515  0.515         0.473        0.136    506
   p925_ws_kn_SE_vada      0.494  0.494         0.404        0.153    506
      ws10_kn_NW_mare      0.424  0.424         0.297        0.058    506
           wnw_10m_SW      0.414  0.414         0.397        0.104    506
        blh_m_SE_vada      0.361  0.361         0.266        0.043    506
     shear_ws_925_10m      0.353  0.353         0.278        0.125    506
       blh_m_NE_terra      0.339  0.339         0.279        0.068    506
        blh_m_SW_mare      0.320  0.320         0.185        0.077    506
           wnw_10m_NW      0.317  0.317         0.284        0.080    506
   p850_ws_kn_SE_vada      0.311  0.311         0.216        0.048    506
           wnw_10m_SE      0.311  0.311         0.293        0.086    506
   lapse_925_850_vada      0.267  0.267         0.246        0.058    506
    dP_real_Vada_Cast      0.248  0.248         0.457        0.270    163
ddP_3h_SWmare_NEterra     -0.229  0.229        -0.189        0.084    506
 lapse_surf_850_terra      0.222  0.222         0.219        0.026    506
    shear_dir_925_10m     -0.212  0.212        -0.202        0.085    506
       cross30_925_SE      0.208  0.208         0.375        0.302    506
    dP_real_Pian_Foll      0.160  0.160         0.221        0.026    488
 ddP_3h_NWmare_SEvada      0.144  0.144         0.164        0.068    506
    dP_real_Vada_Gpor      0.142  0.142         0.163        0.062    408
```

## 3. Anatomia Fisica dei 4 Regimi Giornalieri (`12:00–18:00`, Valori Medi per Regime)
```text
Regime                  0_Non_Maestrale  1_Maestrale_Debole (<11.5kn medi)  2_Maestrale_Discreto (11.5-15kn medi)  3_Maestrale_Forte (>=15kn medi o >=19.5kn max)
N_Giorni                         197.00                             313.00                                 112.00                                          108.00
ws_pm_mean                        12.20                               7.71                                  12.99                                           17.30
ws_pm_max                         15.68                              10.20                                  15.56                                           20.94
wnw_925_SE                        -5.03                               2.03                                   2.93                                            4.08
p925_ws_kn_SE_vada                13.77                               6.55                                   7.28                                           12.31
wnw_850_SE                        -0.95                               3.14                                   1.24                                            1.35
blh_m_NE_terra                   871.99                             755.29                                 815.98                                         1047.85
dBLH_NE_terra_SW_mare            239.77                             345.13                                 374.23                                          460.80
lapse_surf_925_terra               6.02                               6.50                                   6.64                                            6.49
lapse_surf_925_vada                4.70                               4.33                                   4.43                                            4.38
lapse_real_giglio_470m             2.86                               1.68                                   2.12                                            2.40
dT_NE_terra_SW_mare                1.03                               1.94                                   2.12                                            2.10
dP_era5_NWmare_SEvada              0.06                              -0.01                                   0.07                                            0.08
dP_era5_SWmare_NEterra            -0.03                               0.13                                   0.13                                            0.06
dP_real_Vada_Foll                 -0.52                              -0.18                                  -0.09                                            0.08
dP_real_Vada_Gpor                 -0.47                              -0.02                                   0.14                                            0.18
dP_real_Pian_Foll                 -0.17                               0.13                                   0.26                                            0.36
rad_vada                         398.50                             532.44                                 537.05                                          524.81
```

## 4. Perché i modelli NWP (AROME 2.5km e ICON-2I) a volte sottostimano il Maestrale?
Correlazione con la sottostima di AROME (`ws_vada - ws_AR25`, `N = 2592` ore di Maestrale nel 2024–2026):
```text
            Variabile  Pearson_r  Abs_r  Spearman_rho  Mutual_Info  N_ore
       cross30_925_SE      0.337  0.337         0.297        0.102   2592
dP_era5_NWmare_SEvada      0.318  0.318         0.309        0.075   2592
dP_era5_SWmare_SEvada      0.217  0.217         0.223        0.010   2592
   dT_SE_vada_SW_mare      0.207  0.207         0.178        0.038   2592
           wnw_850_SE     -0.141  0.141        -0.109        0.030   2592
 dBLH_SE_vada_SW_mare      0.139  0.139         0.063        0.029   2592
           wnw_925_SE     -0.135  0.135        -0.067        0.037   2592
           wnw_925_NW     -0.134  0.134        -0.072        0.048   2592
    dP_real_Vada_Svin     -0.117  0.117        -0.129        0.010   2592
   lapse_925_850_vada      0.116  0.116         0.085        0.040   2592
    dP_real_Pian_Foll      0.109  0.109         0.156        0.033   2472
   p850_ws_kn_SE_vada     -0.109  0.109        -0.083        0.025   2592
   p925_ws_kn_SE_vada     -0.107  0.107        -0.051        0.046   2592
           dP_3h_vada     -0.101  0.101        -0.086        0.004   2592
     shear_ws_925_10m     -0.096  0.096        -0.091        0.069   2592
```

## 5. Legge Fisica ad Albero (Soglie Oggettive dell'Intensità del Maestrale `12:00–18:00`)
```text
|--- p925_ws_kn_SE_vada <= 9.61
|   |--- dP_real_Pian_Foll <= 0.33
|   |   |--- wnw_925_SE <= 0.89
|   |   |   |--- value: [7.78]
|   |   |--- wnw_925_SE >  0.89
|   |   |   |--- value: [9.92]
|   |--- dP_real_Pian_Foll >  0.33
|   |   |--- p925_ws_kn_SE_vada <= 6.21
|   |   |   |--- value: [10.59]
|   |   |--- p925_ws_kn_SE_vada >  6.21
|   |   |   |--- value: [12.73]
|--- p925_ws_kn_SE_vada >  9.61
|   |--- blh_m_NE_terra <= 796.75
|   |   |--- dP_era5_SWmare_NEterra <= 0.23
|   |   |   |--- value: [12.01]
|   |   |--- dP_era5_SWmare_NEterra >  0.23
|   |   |   |--- value: [9.19]
|   |--- blh_m_NE_terra >  796.75
|   |   |--- p925_ws_kn_SE_vada <= 17.14
|   |   |   |--- value: [14.09]
|   |   |--- p925_ws_kn_SE_vada >  17.14
|   |   |   |--- value: [19.03]

```

## 6. Importanza Multivariata Causale Pura (Senza Vento a 10m, Test Cieco 2026)
- Modello non-lineare addestrato SOLO sui driver fisici (`2022–2025`), valutato sul `2026` (`R2_train = 0.77`, `R2_test_2026 = 0.46`, `MAE_2026 = 2.74 kn`):
```text
      Variabile_Fisica  Importanza_Permutazione_2026    Std
        cross30_925_SE                        0.2864 0.0236
            wnw_925_SE                        0.0712 0.0136
         blh_m_SW_mare                        0.0485 0.0094
            wnw_850_SE                        0.0475 0.0047
    lapse_925_850_vada                        0.0409 0.0059
    p925_ws_kn_SE_vada                        0.0311 0.0079
lapse_real_giglio_470m                        0.0224 0.0067
 dP_era5_NWmare_SEvada                        0.0213 0.0034
     dP_real_Pian_Foll                        0.0159 0.0049
  lapse_surf_850_terra                        0.0138 0.0045
              rad_vada                        0.0119 0.0022
   dT_NE_terra_NW_mare                        0.0086 0.0058
     dP_real_Vada_Foll                        0.0043 0.0037
  lapse_surf_925_terra                        0.0041 0.0018
dP_era5_SWmare_NEterra                        0.0035 0.0032
        blh_m_NE_terra                        0.0023 0.0024
 dBLH_NE_terra_SW_mare                        0.0015 0.0008
    p850_ws_kn_SE_vada                        0.0012 0.0011
       tcc_pct_SE_vada                       -0.0004 0.0021
   dT_NE_terra_SW_mare                       -0.0011 0.0016
     dP_real_Vada_Gpor                       -0.0034 0.0045
```

## 7. Radiografia Fisica degli 8 Giorni Campione e Giornate Chiave Giugno 2026 (`12:00–18:00`)
```text
      Data                                  Caso  Vada_Mean  Vada_Max  AR25_Max  WS_925  WNW_925  Cross30_925  Lapse_925_850  BLH_Terra_m  dP_Vada_Foll  dP_Pian_Foll  dT_Terra_Mare
2026-05-02           Campione 1 (Maestrale 20kn)       16.7      19.3      16.8     7.9      2.2          7.2           4.84        914.0         -0.59          0.67           1.67
2026-05-07             Campione 2 (Termica 14kn)       10.0      13.8       9.0     3.0      1.8          0.6           4.34        830.0         -0.57         -0.04           1.59
2026-05-08       Campione 3 (Deragliamento 18kn)       14.1      17.0      10.1    11.6     -6.8          8.8           5.56        976.0         -0.56         -0.06           1.81
2026-05-17             Campione 4 (Termica 15kn)       12.2      14.2      12.1     3.2      2.6         -1.4           5.29        770.0         -0.62         -0.04           1.11
2026-05-18             Campione 5 (Termica 16kn)       11.5      15.6      11.3     6.7      4.3         -5.1           4.12        795.0         -0.67          0.01           1.48
2026-06-01             Giu 01 (Maestrale debole)        9.7      15.1       6.3     2.1     -0.4         -0.6           4.92        823.0         -0.17          0.07           2.24
2026-06-05           Giu 05 (Maestrale discreto)       11.6      13.5      17.1     6.3      4.9         -3.6           3.23        748.0         -0.24         -0.58           1.33
2026-06-11      Giu 11 (Maestrale discreto 19kn)       16.3      18.1      17.5    10.9      6.2          8.8           6.51       1491.0          0.12          0.49           2.98
2026-06-22 Campione 6 (Maestrale ESPLOSIVO 26kn)       17.7      24.0      14.4     8.5     -0.7          8.2           6.79       1676.0         -0.62          0.57           4.41
2026-06-25            Giu 25 (Crescendo -> 20kn)       13.7      19.0      18.0     7.0      3.1          5.0           6.47       1031.0         -0.86          0.19           3.98
2026-06-29         Giu 29 (Maestrale forte 18kn)       14.1      16.8      18.2     5.7      4.6         -1.4           5.24        601.0         -0.76          0.17           2.50
2026-07-31           Campione 7 (Maestrale 22kn)       17.5      20.3      17.4     9.4      8.6          2.5           4.27        504.0         -0.14          0.63           3.00
```

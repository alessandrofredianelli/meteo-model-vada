# Verifica Fedeltà NWP a $t_0$ (`AROME 2.5km` e `ICON-2I`) vs Rianalisi `ERA5` e Stazioni Reali (Escluso Vento 10m)
- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`), finestra pomeridiana **`12:00–18:00`**.
- **Obiettivo:** Capire quanto lo stato dell'atmosfera visto a $t_0$ dai modelli NWP (`AROME` e `ICON-2I`) sia fedele alla rianalisi assimilata **ERA5** (e ai sensori reali LaMMA di pressione/temperatura) sulle variabili strutturali del motore del Maestrale:
  1. **Quota `925 hPa` (`~750 m`):** Velocità del vento (`WS_925`), Direzione (`WD_925`), Componenti `WNW 300°` e `NNE 30°`, Temperatura (`T_925`).
  2. **Quota `850 hPa` (`~1500 m`) e Stabilità Verticale:** Velocità (`WS_850`), Temperatura (`T_850`), **Gradiente Termico Verticale `925–850 hPa` (`T_925 - T_850`)**.
  3. **Termodinamica e Barica Orizzontale sui 4 Angoli ERA5:** Temperatura a 2m (`NE_terra`, `SW_mare`), Contrasto Termico Terra-Mare (`ΔT = T_NE - T_SW`), Pressione a Vada (`P_obs` reale vs `ERA5` vs `AROME` vs `ICON`) e Gradiente Barico Lungo-Costa (`ΔP = P_NW - P_SE`).

## 1. Fedeltà Globale NWP a $t_0$ vs Rianalisi ERA5 (`N = 3829` ore pomeridiane `12:00–18:00`, Aprile–Settembre 2024–2026)
Quanto sono vicini `AROME 2.5km` e `ICON-2I` a $t_0$ rispetto alla rianalisi `ERA5` su ciascun livello atmosferico?
```text
                                 Variabile_Atmosferica  MAE_AR25_vs_ERA5  Bias_AR25_vs_ERA5  r_AR25_ERA5  MAE_ICON_vs_ERA5  Bias_ICON_vs_ERA5  r_ICON_ERA5
                      Temperatura 925 hPa (~750m) [°C]              0.62               0.13        0.988              0.66               0.07        0.987
                     Temperatura 850 hPa (~1500m) [°C]              0.52              -0.10        0.991              0.53              -0.15        0.991
             Lapse Rate 925–850 hPa (T925 - T850) [°C]              0.71               0.23        0.767              0.74               0.22        0.742
                   Velocità Vento 925 hPa (~750m) [kn]              2.78               0.54        0.817              2.87               0.64        0.819
            Componente Maestrale (300°) a 925 hPa [kn]              3.16               0.00        0.840              3.19               0.56        0.841
       Componente Trasversale NNE (30°) a 925 hPa [kn]              2.70              -0.34        0.899              2.74              -0.07        0.902
                  Velocità Vento 850 hPa (~1500m) [kn]              2.90               0.41        0.839              2.79               0.04        0.849
                        Pressione MSL su SE_vada [hPa]              0.35              -0.24        0.996              0.36              -0.16        0.995
Gradiente Barico Lungo-Costa (NW_mare - SE_vada) [hPa]              0.18               0.06        0.525              0.18              -0.00        0.504
Gradiente Barico Mare-Terra (SW_mare - NE_terra) [hPa]              0.23               0.15        0.582              0.27               0.22        0.612
                    Temperatura 2m Mare (SW_mare) [°C]              0.87              -0.66        0.982              0.78              -0.53        0.982
                  Temperatura 2m Terra (NE_terra) [°C]              1.10               0.60        0.977              1.28               0.85        0.965
Contrasto Termico Terra-Mare (NE_terra - SW_mare) [°C]              1.57               1.26        0.887              1.67               1.38        0.871
```

## 2. Confronto sugli 8 Giorni Campione (`12:00–18:00` solare `Etc/GMT-1`)
### 2A. Dinamica in Quota a `925 hPa` (`~750 m`): Velocità (`WS925`), Componente Maestrale (`WNW300`) e Componente NNE (`Cross30`)
```text
                    Giorno  Vada_Obs  WS925_ERA5  WS925_AR25  WS925_ICON  WNW300_ERA5  WNW300_AR25  WNW300_ICON  Cross30_ERA5  Cross30_AR25  Cross30_ICON
    02/05 (Maestrale 20kn)      19.3         7.9         7.5         8.3          2.2         -1.2          0.0           7.2           5.9           6.6
      07/05 (Termica 14kn)      13.8         3.0         3.5         2.6          1.8         -2.2          0.1           0.6           0.4          -2.1
08/05 (Deragliamento 18kn)      17.0        11.6         7.8         9.8         -6.8         -2.9         -3.1           8.8           6.9           9.2
      17/05 (Termica 15kn)      14.2         3.2         3.2         4.3          2.6          1.0          2.0          -1.4          -2.6          -3.4
      18/05 (Termica 16kn)      15.6         6.7         5.9         8.5          4.3          3.1          5.1          -5.1          -4.9          -6.1
    22/06 (Esplosivo 26kn)      24.0         8.5        10.5        11.1         -0.7         -0.7         -0.0           8.2          10.2          10.9
    31/07 (Maestrale 22kn)      20.3         9.4         8.1         8.1          8.6          7.1          6.6           2.5           2.2           2.2
    08/10 (Autunnale 24kn)      21.6        14.6        18.1        19.2          4.6         10.4         10.6         -13.4         -14.7         -15.8
```

### 2B. Termodinamica in Quota (`T_925`, `T_850`) e Instabilità Verticale (`Lapse Rate 925–850 hPa` vs Sonda Reale Giglio `0–470m`)
```text
                    Giorno  T925_ERA5  T925_AR25  T925_ICON  T850_ERA5  T850_AR25  T850_ICON  Lapse_ERA5  Lapse_AR25  Lapse_ICON  Lapse_Giglio_Reale
    02/05 (Maestrale 20kn)       13.3       13.3       13.7        8.4        8.0        8.2        4.84        5.33        5.54                3.20
      07/05 (Termica 14kn)       12.4       12.8       13.4        8.1        7.7        8.1        4.34        5.06        5.30                2.82
08/05 (Deragliamento 18kn)       15.0       14.5       15.3        9.4        8.8        9.2        5.56        5.73        6.09                2.95
      17/05 (Termica 15kn)       11.8       12.4       12.6        6.6        6.5        6.8        5.29        5.91        5.80                2.75
      18/05 (Termica 16kn)       11.0       11.5       11.9        6.9        6.2        6.8        4.12        5.27        5.10                3.70
    22/06 (Esplosivo 26kn)       26.7       26.6       26.2       20.0       20.1       19.7        6.79        6.51        6.51                1.86
    31/07 (Maestrale 22kn)       27.4       26.6       26.4       23.1       22.6       23.1        4.27        3.96        3.26                2.54
    08/10 (Autunnale 24kn)       17.2       16.4       17.1       12.0       11.2       11.5        5.21        5.16        5.59                4.20
```

### 2C. Pressione al Suolo (`P_Vada Reale` vs Modelli), Gradiente Barico Lungo-Costa (`NW_mare - SE_vada`) e Contrasto Termico Terra-Mare (`NE_terra - SW_mare`)
```text
                    Giorno  P_Vada_Reale  P_SE_ERA5  P_SE_AR25  P_SE_ICON  dP_NW_SE_ERA5  dP_NW_SE_AR25  dP_NW_SE_ICON  dT_NE_SW_ERA5  dT_NE_SW_AR25  dT_NE_SW_ICON
    02/05 (Maestrale 20kn)        1020.2     1022.8     1022.8     1022.7           0.06           0.40           0.17           1.67           3.73           3.84
      07/05 (Termica 14kn)        1011.3     1013.7     1013.5     1013.5           0.09           0.16           0.30           1.59           1.84           2.70
08/05 (Deragliamento 18kn)        1010.9     1013.2     1013.0     1012.5           0.19           0.40           0.67           1.81           1.83           3.21
      17/05 (Termica 15kn)        1011.9     1014.6     1014.2     1014.0           0.00           0.11           0.10           1.11           1.27           2.04
      18/05 (Termica 16kn)        1014.0     1016.5     1016.2     1016.3          -0.11           0.07          -0.01           1.48           1.36           1.96
    22/06 (Esplosivo 26kn)        1015.9     1019.5     1018.4     1018.2           0.19           0.50           0.56           4.41           6.34           7.04
    31/07 (Maestrale 22kn)        1012.2     1015.1     1015.0     1014.8           0.19           0.21           0.13           3.00           5.74           5.64
    08/10 (Autunnale 24kn)        1008.4     1011.6     1011.8     1011.6          -0.04          -0.37          -0.19          -1.09          -1.69          -1.20
```

## 3. Radiografia Ora-per-Ora (`09:00–19:00`): 08/05/2026 (Deragliamento Primaverile: Vada 17.0 kn vs AROME 10.1 kn)
```text
  Ora  Vada_Obs  WS925_ERA5  WS925_AR25  WS925_ICON  WD925_ERA5  WD925_AR25  WD925_ICON  Lapse_ERA5  Lapse_AR25  Lapse_ICON  dT_ERA5  dT_AR25  dT_ICON
09:00      10.4        14.9        27.2        21.7        68.0        77.0        75.0        4.56         3.7         4.4     0.42     -0.8      0.3
10:00       9.3        15.2        19.2        18.0        71.0        85.0        68.0        4.38         3.8         4.5     0.96     -0.1      0.9
11:00      11.3        12.3        14.1        12.8        61.0        88.0        59.0        4.61         4.8         4.6     1.41      0.9      2.3
12:00       9.7        11.9        11.1        12.4        53.0        78.0        62.0        4.98         5.3         5.9     1.50      1.6      2.4
13:00      14.1        11.5         3.7        11.1        54.0        28.0        55.0        5.58         5.2         6.3     1.71      2.5      3.6
14:00      14.2        11.1         8.5        10.4        48.0        50.0        51.0        5.80         5.5         6.0     2.23      2.6      3.6
15:00      13.9        11.3         8.2         9.3        60.0        53.0        46.0        5.91         6.0         6.1     2.25      2.4      3.8
16:00      15.3        11.8         5.8         8.7        75.0        27.0        40.0        5.58         6.1         6.1     1.93      2.4      3.8
17:00      17.0        12.5         8.5         7.8        86.0        50.0        33.0        5.42         5.9         6.1     1.82      0.8      3.2
18:00      14.2        11.2         8.8         8.9        97.0        52.0        44.0        5.62         6.1         6.1     1.23      0.5      2.1
19:00       8.6         9.0         9.9        10.2       108.0        61.0        66.0        5.72         5.4         5.9     0.82     -0.3     -0.1
```

## 3. Radiografia Ora-per-Ora (`09:00–19:00`): 22/06/2026 (Maestrale Esplosivo: Vada 24.0 kn orari / 26.4 kn 15m vs AROME 14.4 kn)
```text
  Ora  Vada_Obs  WS925_ERA5  WS925_AR25  WS925_ICON  WD925_ERA5  WD925_AR25  WD925_ICON  Lapse_ERA5  Lapse_AR25  Lapse_ICON  dT_ERA5  dT_AR25  dT_ICON
09:00       4.0         9.7         9.9        11.1        62.0        81.0        77.0        5.51         5.8         5.3     1.31      4.1      5.7
10:00       9.1         9.1        11.1        10.2        55.0        73.0        86.0        5.42         5.4         5.2     2.22      5.3      7.0
11:00      11.6         8.1         8.3         8.3        45.0        45.0        55.0        5.24         5.5         5.7     4.13      6.2      8.2
12:00      10.7         8.0         8.5        10.4        18.0        38.0        48.0        5.61         6.9         7.0     4.55      7.8      9.3
13:00      13.5        12.1        13.7         9.1        33.0        29.0        44.0        6.43         6.8         6.3     4.74      8.0      8.7
14:00      17.3         9.7        13.4        11.3        56.0        34.0        33.0        6.98         6.6         7.2     4.88      9.4      9.0
15:00      22.0         8.0        12.9        13.9        59.0        46.0        35.0        6.98         6.7         7.1     4.88      9.3      7.5
16:00      24.0         6.6         6.0        12.2        28.0        57.0        13.0        7.19         6.2         6.4     4.60      1.8      6.6
17:00      19.7         6.3        10.8        16.7        16.0        25.0        18.0        7.19         6.1         6.5     3.97      3.3      4.0
18:00      16.9         8.9         8.0         4.1        30.0        13.0        31.0        7.16         6.3         5.1     3.27      4.8      4.2
19:00      14.4         8.1        10.0         4.6        32.0        34.0       352.0        6.97         6.4         5.4     2.50      3.2      3.1
```


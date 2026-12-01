# Analisi Fine sui 7 Anelli Concentrici (`89 Punti`, `2..110 km`) + Confronto Diretto 4 Angoli `ERA5 vs NWP` (2024–2026)
- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`).
- **Geometria Concentrica (`89 punti` centrati su Vada `43.3550° N, 10.4280° E`):**
  - `R0 (0 km)`: Centro Vada (`1 punto`)
  - `R1 (2 km), R2 (5 km), R3 (10 km)`: `8 punti` ogni `45°` (`N, NE, E, SE, S, SW, W, NW`)
  - `R4 (20 km), R5 (40 km), R6 (70 km), R7 (110 km)`: `16 punti` ogni `22.5°` (`N, NNE, NE, ENE, E, ESE, SE, SSE, S, SSW, SW, WSW, W, WNW, NW, NNW`)
- **4 Angoli Esatti ERA5 (`43.25°–43.50° N, 10.25°–10.50° E`):** confrontati punto-su-punto tra **Rianalisi ERA5 (CDS + Open-Meteo Archive)**, **AROME 2.5km** e **ICON-2I 2.2km**.

## 1. Mappa Concentrica Zero-Bias: Dove si trova la 'Bassa Pressione' che aspira il Maestrale (`P_Vada - P_nodo`)?
Top 15 nodi concentrici il cui calo di pressione rispetto a Vada (`P_Vada - P_nodo > 0`) ha la massima correlazione con l'ingresso e la forza del Maestrale (`N = 3426` ore):
```text
        Node  R_km  Angle Dir     Lat     Lon  r_dP_Pull_Ingresso  r_dP_Pull_Intensita  r_dP_Sottostima_AR25
  R6_70km_SE  70.0  135.0  SE 42.9104 11.0395               0.538                0.137                 0.207
 R7_110km_SE 110.0  135.0  SE 42.6563 11.3890               0.479                0.107                 0.206
 R5_40km_SSE  40.0  157.5 SSE 43.0230 10.6171               0.466                0.168                 0.267
 R6_70km_SSE  70.0  157.5 SSE 42.7740 10.7589               0.370                0.223                 0.268
R7_110km_SSE 110.0  157.5 SSE 42.4421 10.9481               0.335                0.209                 0.252
   R2_5km_NE   5.0   45.0  NE 43.3868 10.4717               0.333                0.109                 0.141
  R5_40km_SE  40.0  135.0  SE 43.1009 10.7774               0.330                0.032                 0.184
   R1_2km_NE   2.0   45.0  NE 43.3677 10.4455               0.322                0.101                 0.133
   R4_20km_E  20.0   90.0   E 43.3550 10.6751               0.290                0.061                 0.100
    R2_5km_N   5.0    0.0   N 43.3999 10.4280               0.284               -0.012                 0.116
   R3_10km_E  10.0   90.0   E 43.3550 10.5515               0.276                0.132                 0.169
    R2_5km_E   5.0   90.0   E 43.3550 10.4898               0.265                0.144                 0.171
  R7_110km_E 110.0   90.0   E 43.3550 11.7870               0.239               -0.163                 0.006
 R6_70km_ESE  70.0  112.5 ESE 43.1144 11.2270               0.235               -0.076                 0.049
R7_110km_ESE 110.0  112.5 ESE 42.9769 11.6835               0.227               -0.095                 0.044
```

## 2. Mappa Concentrica Zero-Bias: Dove si trova il 'Forno Termico' (`T_nodo - T_Vada`) più correlato col Maestrale?
Top 15 nodi concentrici il cui riscaldamento rispetto a Vada (`T_nodo - T_Vada > 0`) tira il Maestrale:
```text
        Node  R_km  Angle Dir     Lat     Lon  r_dT_Hot_Ingresso  r_dT_Hot_Intensita
   R6_70km_S  70.0  180.0   S 42.7262 10.4280              0.456               0.153
 R5_40km_SSE  40.0  157.5 SSE 43.0230 10.6171              0.324              -0.042
   R2_5km_NE   5.0   45.0  NE 43.3868 10.4717              0.318               0.070
  R6_70km_SE  70.0  135.0  SE 42.9104 11.0395              0.313              -0.005
    R2_5km_N   5.0    0.0   N 43.3999 10.4280              0.305               0.034
   R1_2km_NE   2.0   45.0  NE 43.3677 10.4455              0.304               0.037
  R3_10km_NE  10.0   45.0  NE 43.4185 10.5154              0.290               0.013
   R3_10km_N  10.0    0.0   N 43.4448 10.4280              0.288               0.033
R7_110km_NNW 110.0  337.5 NNW 44.2679  9.9079              0.288               0.004
 R7_110km_SE 110.0  135.0  SE 42.6563 11.3890              0.273              -0.059
    R2_5km_E   5.0   90.0   E 43.3550 10.4898              0.272               0.049
   R3_10km_E  10.0   90.0   E 43.3550 10.5515              0.267               0.043
  R5_40km_SE  40.0  135.0  SE 43.1009 10.7774              0.260              -0.044
  R3_10km_SE  10.0  135.0  SE 43.2915 10.5154              0.250               0.036
   R4_20km_E  20.0   90.0   E 43.3550 10.6751              0.246               0.031
```

## 3. Mappa Concentrica Zero-Bias: Dove corre il Vento a `100m` (`ws100`) più correlato con i nodi reali a Vada nei giorni di Maestrale?
```text
      Node  R_km  Angle Dir     Lat     Lon  r_WS100m_Intensita  r_dP_Pull_Intensita
  R1_2km_W   2.0  270.0   W 43.3550 10.4033               0.744               -0.125
 R1_2km_SW   2.0  225.0  SW 43.3423 10.4105               0.744               -0.125
 R1_2km_NW   2.0  315.0  NW 43.3677 10.4105               0.743               -0.163
  R2_5km_W   5.0  270.0   W 43.3550 10.3662               0.743               -0.219
 R2_5km_NW   5.0  315.0  NW 43.3868 10.3843               0.743               -0.230
R3_10km_NW  10.0  315.0  NW 43.4185 10.3406               0.742               -0.273
  R1_2km_S   2.0  180.0   S 43.3370 10.4280               0.741                0.029
  R2_5km_S   5.0  180.0   S 43.3101 10.4280               0.739                0.032
 R2_5km_SW   5.0  225.0  SW 43.3232 10.3843               0.739               -0.186
 R3_10km_S  10.0  180.0   S 43.2652 10.4280               0.736                0.044
R3_10km_SW  10.0  225.0  SW 43.2915 10.3406               0.724               -0.179
  R1_2km_E   2.0   90.0   E 43.3550 10.4527               0.723                0.138
 R1_2km_SE   2.0  135.0  SE 43.3423 10.4455               0.723                0.138
 R2_5km_SE   5.0  135.0  SE 43.3232 10.4717               0.723                0.151
  R1_2km_N   2.0    0.0   N 43.3730 10.4280               0.722                0.017
```

## 4. I Dipoli Diametrali Più Potenti (`P_Sopravvento - P_Sottovento`) Attraverso i 7 Anelli (`2 km -> 110 km`)
Quale asse bussola e quale raggio hanno la massima correlazione con il Maestrale a Vada?
```text
    Anello  R_km  Asse_Spinta (Alta -> Bassa)  r_Ingresso_Maestrale  r_Intensita_Maestrale  r_Sottostima_AR25  Media_dP_Maestrale_hPa
 R6 (70km)  70.0       NW (315°) -> SE (135°)                 0.508                  0.188              0.278                    0.84
R7 (110km) 110.0          W (270°) -> E (90°)                 0.505                  0.059              0.112                    0.43
 R6 (70km)  70.0          W (270°) -> E (90°)                 0.461                  0.057              0.122                    0.18
R7 (110km) 110.0       NW (315°) -> SE (135°)                 0.440                  0.125              0.277                    0.60
 R6 (70km)  70.0  WSW (247.5°) -> ENE (67.5°)                 0.427                  0.058              0.076                    0.22
 R5 (40km)  40.0 NNW (337.5°) -> SSE (157.5°)                 0.409                  0.249              0.303                    0.37
 R6 (70km)  70.0 WNW (292.5°) -> ESE (112.5°)                 0.407                  0.071              0.186                   -0.12
R7 (110km) 110.0 WNW (292.5°) -> ESE (112.5°)                 0.394                  0.034              0.188                    0.14
 R4 (20km)  20.0          W (270°) -> E (90°)                 0.387                  0.166              0.174                    0.25
 R6 (70km)  70.0        SW (225°) -> NE (45°)                 0.384                 -0.042             -0.020                    0.72
R7 (110km) 110.0  WSW (247.5°) -> ENE (67.5°)                 0.376                  0.041             -0.031                   -0.24
 R5 (40km)  40.0       NW (315°) -> SE (135°)                 0.371                  0.135              0.251                    0.14
  R2 (5km)   5.0        SW (225°) -> NE (45°)                 0.369                  0.171              0.153                    0.12
 R5 (40km)  40.0          W (270°) -> E (90°)                 0.368                  0.056              0.165                    0.25
 R3 (10km)  10.0          W (270°) -> E (90°)                 0.343                  0.221              0.200                    0.10
  R1 (2km)   2.0        SW (225°) -> NE (45°)                 0.341                  0.151              0.154                    0.08
 R6 (70km)  70.0 NNW (337.5°) -> SSE (157.5°)                 0.332                  0.282              0.330                    0.26
 R5 (40km)  40.0  SSW (202.5°) -> NNE (22.5°)                 0.331                 -0.056             -0.042                    0.45
```

### Sintesi per Raggio Concentrico (`R1 = 2 km` fino a `R7 = 110 km`): A che distanza sta il Motore Barico?
```text
    Anello        Miglior_Asse_Ingresso  r_Ingresso       Miglior_Asse_Intensita  r_Intensita  dP_Medio_hPa
  R1 (2km)        SW (225°) -> NE (45°)       0.341       NW (315°) -> SE (135°)        0.208          0.04
  R2 (5km)        SW (225°) -> NE (45°)       0.369       NW (315°) -> SE (135°)        0.237          0.08
 R3 (10km)          W (270°) -> E (90°)       0.343       NW (315°) -> SE (135°)        0.253          0.13
 R4 (20km)          W (270°) -> E (90°)       0.387 NNW (337.5°) -> SSE (157.5°)        0.310          0.08
 R5 (40km) NNW (337.5°) -> SSE (157.5°)       0.409 NNW (337.5°) -> SSE (157.5°)        0.249          0.37
 R6 (70km)       NW (315°) -> SE (135°)       0.508 NNW (337.5°) -> SSE (157.5°)        0.282          0.26
R7 (110km)          W (270°) -> E (90°)       0.505  NNE (22.5°) -> SSW (202.5°)        0.205          0.84
```

## 5. Confronto Punto-su-Punto sui 4 Angoli Esatti ERA5 (`12:00–18:00`, Ore di Maestrale `N = 2592`)
Medie climatologiche nei pomeriggi di Maestrale (`Vada Reale = 11.01 kn`):
```text
Angolo_ERA5  WS10_ERA5  WS10_AR25  WS10_ICON  T2m_ERA5  T2m_AR25  T2m_ICON  WS925_ERA5  WS925_AR25  WS925_ICON  T925_ERA5  T925_AR25  T925_ICON
    NW_mare       6.57       7.85       8.02     23.96     23.02     23.60        7.66        9.18        8.51      19.34      19.54      19.95
   NE_terra       5.27       6.48       6.88     25.83     26.34     27.29        7.47        7.85        7.83      19.37      19.54      20.00
    SW_mare       6.57       8.59       8.19     23.81     23.06     23.59        8.00        9.41        8.81      19.54      19.71      20.08
    SE_vada       6.96       9.32       8.45     23.84     23.18     25.06        7.65        8.48        8.15      19.58      19.79      20.16
```

## 6. Chi vede meglio il Motore del Maestrale sui 4 Angoli? (`ERA5 Rianalisi` vs `AROME t0` vs `ICON-2I t0`)
Correlazione ($r$ di Pearson) di ciascun driver fisico sui 4 angoli con la velocità reale del Maestrale a Vada (`ws_obs`):
```text
                            Driver_Fisico_sui_4_Angoli  r_ERA5_Rianalisi  Mean_ERA5  r_AROME_2.5km_t0  Mean_AROME  r_ICON_2I_2.2km_t0  Mean_ICON
Contrasto Termico Terra-Mare (NE_terra - SW_mare) [°C]             0.024       2.02            -0.039        3.28               0.058       3.70
Gradiente Barico Lungo-Costa (NW_mare - SE_vada) [hPa]             0.106       0.01             0.265        0.02               0.280       0.04
Gradiente Barico Mare-Terra (SW_mare - NE_terra) [hPa]            -0.132       0.00            -0.109        0.01              -0.095       0.01
          Velocità Vento in Quota 925 hPa (~750m) [kn]             0.321       7.65             0.245        8.48               0.213       8.15
            Componente Maestrale (300°) a 925 hPa [kn]             0.176       3.08             0.168        3.52               0.104       3.46
       Componente Trasversale NNE (30°) a 925 hPa [kn]             0.265      -0.58             0.268       -0.83               0.353      -0.36
  Instabilità Verticale 925–850 hPa (T925 - T850) [°C]             0.383       4.72             0.321        4.98               0.388       4.93
    Gradiente Termico Suolo–925 hPa (T_NE - T925) [°C]            -0.000       6.26            -0.050        6.59               0.037       7.13
```

## 7. Progressione Multi-Scala (`2 km -> 110 km`): Come cresce la correlazione allargando i cerchi da Vada?
```text
                                   Scala_Spaziale_Concentrica  r_Intensita_Maestrale  r_Sottostima_AROME  Valore_Medio
                                Dipolo Barico R1 (2km) NW->SE                  0.208               0.128          0.04
                                Dipolo Barico R2 (5km) NW->SE                  0.237               0.180          0.08
                               Dipolo Barico R3 (10km) NW->SE                  0.253               0.190          0.13
                             Dipolo Barico R4 (20km) WNW->ESE                  0.125               0.191         -0.21
                             Dipolo Barico R5 (40km) WNW->ESE                  0.047               0.157         -0.58
Dipolo Barico R6 (70km) WNW->ESE (Capraia -> Siena/Follonica)                  0.071               0.186         -0.12
    Dipolo Barico R7 (110km) WNW->ESE (Capo Corso -> Maremma)                  0.034               0.188          0.14
           Dipolo Barico R7 (110km) NW->SE (Ligure -> Giglio)                  0.125               0.277          0.60
  Aspirazione Termica R4 (20km) Val di Cecina (T_ESE - T_WNW)                  0.049               0.099          2.12
       Aspirazione Termica R5 (40km) Volterra (T_ESE - T_WNW)                 -0.022               0.088          1.20
     Aspirazione Termica R6 (70km) Entroterra (T_ESE - T_WNW)                 -0.033               0.065          2.18
```

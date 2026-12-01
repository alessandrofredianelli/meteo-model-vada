# Verifica Ensemble Spaziale `925/850 hPa` (`AROME + ICON + Anello R4 20km`) + Dipoli Concentrici (`R4–R6`)
- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`).
- **Assunzioni e Parametri Espliciti (Regola 4 `GEMINI.md`):**
  1. **Ensemble Spaziale 925 hPa (`ENS_925`):** combinazione vettoriale e scalare tra `AROME Centro R0`, `AROME Anello R4 (20 km, 8 quadranti)` e `ICON-2I` per eliminare i falsi buchi convettivi puntuali (es. `08/05/2026` ore 13:00).
  2. **Lapse Rate Verticale Multi-Modello (`ENS_Lapse_925_850`):** media tra `T925 - T850` di AROME (anello 20 km + centro) e ICON-2I.
  3. **Dipoli Barici e Termici Concentrici (`R4 = 20km`, `R5 = 40km`, `R6 = 70km`):** gradienti lungo-costa `NW/NNW -> SE/SSE` (Alto Tirreno -> Golfo di Follonica/Maremma) e trasversali `W -> E` (Mare -> Val di Cecina/Volterra).
  4. **Validazione rigorosa (Regola 2 `GEMINI.md`):** training esclusivamente su `< 2026` (`2024–2025`), test cieco sul `2026` (16 giornate di Maestrale di Giugno 2026 e 8 giorni campione).

## 1. Guadagno di Fedeltà verso ERA5: Singolo Punto `AR25` vs `Ensemble Spaziale 925/850` (`AR25 Anello 20km + ICON`)
Su tutte le `3.829` ore pomeridiane (`12:00–18:00`, Aprile–Settembre 2024–2026), quanto si avvicina a ERA5 l'Ensemble Spaziale rispetto al singolo punto?
```text
                  Grandezza_a_925_850_hPa  MAE_SingoloPunto_AR25  r_SingoloPunto_AR25  MAE_Ensemble_Spaziale  r_Ensemble_Spaziale
              Velocità Vento 925 hPa [kn]                   2.99                  NaN                   2.46                  NaN
 Componente Maestrale (300°) 925 hPa [kn]                   3.30                  NaN                   2.75                  NaN
        Componente NNE (30°) 925 hPa [kn]                   2.86                  NaN                   2.43                  NaN
Lapse Rate 925–850 hPa (T925 - T850) [°C]                   0.74                  NaN                   0.56                  NaN
```

## 2. Verifica sugli 8 Giorni Campione: Eliminazione del 'Buco' a 925 hPa (`08/05` e `22/06`)
```text
           Giorno_Campione  WS925_ERA5  WS925_AR25_Pt  WS925_ENS_Mean  WS925_ENS_Env  Cross30_ERA5  Cross30_ENS  Lapse_ERA5  Lapse_ENS
    02/05 (Maestrale 20kn)         7.9            7.5             6.3            7.3           7.2          5.3        4.84       5.43
      07/05 (Termica 14kn)         3.0            3.5             4.0            4.9           0.6         -3.8        4.34       5.00
08/05 (Deragliamento 18kn)        11.6            7.8             9.6           10.3           8.8          8.8        5.56       5.66
      17/05 (Termica 15kn)         3.2            3.2             4.6            5.6          -1.4         -2.9        5.29       5.62
      18/05 (Termica 16kn)         6.7            5.9             8.5            9.2          -5.1         -6.0        4.12       4.77
    22/06 (Esplosivo 26kn)         8.5           10.5            10.4           12.2           8.2         10.1        6.79       6.34
    31/07 (Maestrale 22kn)         9.4            8.1             8.0            9.0           2.5          1.3        4.27       4.24
    08/10 (Autunnale 24kn)        14.6           18.1            22.6           24.4         -13.4        -18.7        5.21       5.09
```

## 3. Test sulle 16 Giornate di Maestrale di Giugno 2026 (`08:00–20:00`, 15 min)
Confronto tra `Correttore AI Baseline (MM_HGBR, solo punto Vada 10m)` e `Correttore AI + Motore 3D Concentrico (925/850 Ensemble + Dipoli R4-R6)`:
```text
      Data                                      Nota  Obs_Max  AR25_Max  Base_Max  3D_Max  MAE_AR25  MAE_Base  MAE_3D_Engine
2026-06-01                          maestrale debole     15.4       9.4       9.4     9.5      4.49      3.69           3.85
2026-06-04                          maestrale debole     13.9      10.4      11.9    11.8      1.74      1.12           1.04
2026-06-05                        maestrale discreto     14.2      17.1      15.0    14.6      1.26      1.93           1.67
2026-06-06                          maestrale debole     14.6      12.9      13.1    12.4      2.11      1.42           1.62
2026-06-07                          maestrale debole     15.5      11.9      13.0    13.3      1.85      1.59           1.41
2026-06-11                        maestrale discreto     19.4      17.5      21.5    20.6      2.41      2.31           2.70
2026-06-12                          maestrale debole     14.7      12.7      14.0    14.4      2.85      2.06           2.36
2026-06-14                          maestrale debole     17.4      16.2      14.5    13.2      2.83      2.66           2.78
2026-06-20                          maestrale debole     15.6      12.8      11.8    11.8      1.60      1.64           1.35
2026-06-21                          maestrale debole     15.3      13.7      14.5    14.2      1.64      1.17           1.28
2026-06-22               maestrale forte discontinuo     26.4      14.4      17.5    18.2      5.57      4.01           3.73
2026-06-23                        maestrale discreto     19.0      20.1      20.1    19.3      3.41      3.40           3.27
2026-06-25 maestrale debole in crescendo -> discreto     20.0      18.0      17.6    19.4      1.82      1.89           1.80
2026-06-26                          maestrale debole     18.4      16.3      18.6    18.6      1.73      2.21           1.90
2026-06-27                          maestrale debole     17.1      12.5      12.0    12.4      3.00      3.03           2.88
2026-06-29                           maestrale forte     18.1      18.2      19.1    16.3      2.17      2.19           1.89
```
- **MAE Medio 16 Giornate Giugno 2026 — AROME 2.5:** `2.53 kn`
- **MAE Medio 16 Giornate Giugno 2026 — Correttore Baseline (`MM_HGBR`):** `2.27 kn`
- **MAE Medio 16 Giornate Giugno 2026 — Correttore + Motore 3D Concentrico:** **`2.22 kn`**

## 4. Test sugli 8 Giorni Campione 2026 (`08:00–20:00`, 15 min)
```text
      Data                   Campione  Obs_Max  Base_Max  3D_Max  MAE_AR25  MAE_Base  MAE_3D_Engine
2026-05-02     02/05 (Maestrale 20kn)     20.2      19.6    20.6      2.27      0.91           1.01
2026-05-07       07/05 (Termica 14kn)     13.9      12.5    13.0      3.15      1.02           1.13
2026-05-08 08/05 (Deragliamento 18kn)     18.1      17.5    16.5      4.52      4.09           3.29
2026-05-17       17/05 (Termica 15kn)     15.0      13.9    13.3      3.19      1.74           1.97
2026-05-18       18/05 (Termica 16kn)     16.0      13.0    12.9      2.54      1.48           1.44
2026-06-22     22/06 (Esplosivo 26kn)     26.4      17.5    18.2      5.57      4.01           3.73
2026-07-31     31/07 (Maestrale 22kn)     21.8      19.7    18.1      2.45      1.32           1.55
2026-10-08     08/10 (Autunnale 24kn)     23.8      18.1    17.4      4.06      3.69           3.53
```
- **MAE Medio 8 Giorni Campione — AROME 2.5:** `3.47 kn`
- **MAE Medio 8 Giorni Campione — Correttore Baseline (`MM_HGBR`):** `2.28 kn`
- **MAE Medio 8 Giorni Campione — Correttore + Motore 3D Concentrico:** **`2.21 kn`**

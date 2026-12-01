# Simulazione Scenario Reale 2026 (Causal Replay Passo 15 min, Ora Solare `Etc/GMT-1`)
- **Principio anti-leakage:** a ogni orario `t0` il sistema legge **esclusivamente** le osservazioni reali di Vada fino a `t0` (passo 15 min) + le previsioni NWP del giorno (`AROME 2.5km` + `ICON-2I` + `16 punti Motore 3D`).
- **Moduli attivi in parallelo:**
  1. **Motore del Maestrale v1:** classifica il regime live (`A: Grecale AM`, `B-Crescendo`, `B: Standard`), stima `P(Sfonda)`, `P(Raffica >=16kn per 1h)` e `Ora Inizio`.
  2. **Correttore AI (`MM_HGBR`) + Nowcaster Stage 2 v2 (`+1h`, `+2h`):** previsione quantitativa in nodi.
  3. **Detector Deragliamento v3.5 (`CUSUM` online):** controlla se AROME o ICON stanno deragliando in tempo reale.

## 08/05/2026 — Regime A: Inversione Repentina da Grecale (SFONDA 20kn, Deragliamento AROME)
```text
Ora_t0        Obs_Vada AR25_t0 Regime_Live    Verdetto_Motore Ora_Est       Det_AR25    Now+1h->Obs    Now+2h->Obs
 08:30  7.3/11.6kn NE   12.9kn    Regime A VERDE (93%) Sf:99%   14:08      OK (0.00) 11.3 -> 13.2kn 12.4 ->  9.5kn
 09:30 13.2/16.6kn NE   11.1kn    Regime A VERDE (93%) Sf:99%   15:02      OK (0.16) 13.5 ->  9.5kn 11.4 -> 12.1kn
 10:30  9.5/13.6kn NNE   9.9kn    Regime A VERDE (93%) Sf:99%   15:10      OK (0.30) 10.5 -> 12.1kn  9.7 ->  9.4kn
 11:00 10.5/14.0kn NNE  10.0kn    Regime A VERDE (93%) Sf:99%   15:01      OK (0.41) 10.4 -> 10.4kn  9.3 -> 10.6kn
 11:30 12.1/16.8kn NNE   9.2kn    Regime A VERDE (93%) Sf:99%   15:30  ATTENZ (0.78) 11.0 ->  9.4kn 10.1 -> 15.2kn
 12:00 10.4/13.5kn NNE   8.4kn    Regime A VERDE (93%) Sf:99%   15:34  ATTENZ (1.23) 10.1 -> 10.6kn  9.7 -> 14.1kn
 12:30  9.4/12.4kn NNE   6.8kn    Regime A VERDE (93%) Sf:99%   15:34 ALLARME (1.65)  9.9 -> 15.2kn  9.9 -> 13.6kn
 13:00 10.6/19.0kn WNW   5.2kn    Regime A VERDE (93%) Sf:99%   15:34 ALLARME (1.97) 10.2 -> 14.1kn  9.9 -> 13.6kn
 13:30 15.2/18.1kn WNW   6.1kn    Regime A VERDE (93%) Sf:99%   15:34 ALLARME (2.60) 12.4 -> 13.6kn 10.8 -> 14.8kn
 14:00 14.1/16.3kn WNW   7.0kn    Regime A VERDE (93%) Sf:99%   15:34 ALLARME (3.24) 12.2 -> 13.6kn 10.1 -> 15.5kn
 15:00 13.6/16.7kn WNW   7.9kn    Regime A VERDE (93%) Sf:99%   15:34 ALLARME (4.48) 11.5 -> 15.5kn 11.4 -> 16.3kn
 16:00 15.5/18.0kn NW    6.6kn    Regime A VERDE (93%) Sf:99%   15:34 ALLARME (5.55) 13.4 -> 16.3kn 13.0 -> 16.9kn
 17:00 16.3/19.0kn WNW   9.1kn    Regime A VERDE (93%) Sf:99%   15:34 ALLARME (6.66) 14.6 -> 16.9kn  8.5 -> 10.0kn
```
- **Diagnostica 3D alle 11:30:** `Cross30_925 = +8.3 kn` | `Lapse 925-850 = 6.01 °C` | `ΔP_R4 (20km) = +0.40 hPa` | `WS100_5km_NW = 16.8 kn`

## 22/06/2026 — Regime B-Crescendo: Maestrale Esplosivo (30kn raffica, AROME fermo a 14kn)
```text
Ora_t0        Obs_Vada AR25_t0     Regime_Live Verdetto_Motore Ora_Est       Det_AR25    Now+1h->Obs    Now+2h->Obs
 08:30  1.9/ 2.5kn WNW   2.6kn Regime B-Cresce     VERDE (98%)   14:19      OK (0.00)  4.1 ->  4.5kn  7.3 -> 10.0kn
 09:30  4.5/ 5.8kn WNW   3.3kn Regime B-Cresce     VERDE (98%)   14:38      OK (0.00)  7.2 -> 10.0kn  9.5 ->  9.9kn
 10:30 10.0/11.7kn WNW   6.0kn Regime B-Cresce     VERDE (98%)   14:15      OK (0.03) 10.8 ->  9.9kn 11.0 ->  8.6kn
 11:00 13.1/14.3kn WNW   8.2kn Regime B-Cresce     VERDE (98%)   13:36      OK (0.41) 12.7 -> 11.9kn 11.7 -> 12.8kn
 11:30  9.9/12.1kn W    10.3kn Regime B-Cresce     VERDE (98%)   12:48      OK (0.47) 11.1 ->  8.6kn 12.5 -> 13.7kn
 12:00 11.9/13.9kn WNW  12.5kn Regime B-Cresce     VERDE (98%)   12:47      OK (0.30) 12.4 -> 12.8kn 13.0 -> 17.0kn
 12:30  8.6/12.4kn W    13.0kn Regime B-Cresce     VERDE (98%)   12:47      OK (0.00) 10.6 -> 13.7kn 14.4 -> 18.1kn
 13:00 12.8/17.1kn W    13.5kn Regime B-Cresce     VERDE (98%)   12:47      OK (0.00) 13.5 -> 17.0kn 16.6 -> 20.2kn
 13:30 13.7/18.7kn WNW  14.0kn Regime B-Cresce     VERDE (98%)   12:47      OK (0.08) 14.7 -> 18.1kn 15.5 -> 24.1kn
 14:00 17.0/23.3kn WNW  14.4kn Regime B-Cresce     VERDE (98%)   12:47      OK (0.09) 18.2 -> 20.2kn 15.1 -> 26.1kn
 15:00 20.2/23.1kn WNW  12.9kn Regime B-Cresce     VERDE (98%)   12:47  ATTENZ (0.91) 16.6 -> 26.1kn 13.1 -> 21.6kn
 16:00 26.1/29.0kn NW    9.8kn Regime B-Cresce     VERDE (98%)   12:47 ALLARME (2.32) 16.4 -> 21.6kn 13.9 -> 18.0kn
 17:00 21.6/23.7kn NW    6.7kn Regime B-Cresce     VERDE (98%)   12:47 ALLARME (3.95) 15.0 -> 18.0kn 10.9 -> 16.3kn
```
- **Diagnostica 3D alle 11:30:** `Cross30_925 = +10.9 kn` | `Lapse 925-850 = 6.54 °C` | `ΔP_R4 (20km) = +0.33 hPa` | `WS100_5km_NW = 18.7 kn`

## 07/05/2026 — Regime B-Crescendo: Termica Debole (NO >=16kn 1h, max 15.5kn raffica)
```text
Ora_t0        Obs_Vada AR25_t0 Regime_Live Verdetto_Motore Ora_Est  Det_AR25    Now+1h->Obs    Now+2h->Obs
 08:30  4.7/ 6.2kn SE    2.5kn    Regime B      ROSSO (1%)       - OK (0.00)  3.3 ->  1.4kn  3.9 ->  3.3kn
 09:30  1.4/ 3.4kn S     2.6kn    Regime B      ROSSO (1%)       - OK (0.00)  3.4 ->  3.3kn  4.2 ->  4.8kn
 10:30  3.3/ 5.4kn W     3.0kn    Regime B      ROSSO (1%)       - OK (0.00)  4.3 ->  4.8kn  5.5 ->  6.6kn
 11:00  4.4/ 6.4kn W     2.1kn    Regime B      ROSSO (1%)       - OK (0.00)  4.9 ->  7.1kn  6.5 ->  6.1kn
 11:30  4.8/ 6.5kn W     1.9kn    Regime B      ROSSO (1%)       - OK (0.00)  5.8 ->  6.6kn  7.0 ->  7.2kn
 12:00  7.1/ 8.2kn WNW   1.7kn    Regime B      ROSSO (1%)       - OK (0.00)  7.8 ->  6.1kn  7.5 ->  7.0kn
 12:30  6.6/ 8.2kn WNW   2.1kn    Regime B      ROSSO (1%)       - OK (0.00)  7.6 ->  7.2kn  8.0 ->  8.9kn
 13:00  6.1/ 7.6kn WNW   2.5kn    Regime B      ROSSO (1%)       - OK (0.00)  7.4 ->  7.0kn  7.8 ->  9.8kn
 13:30  7.2/ 8.1kn WNW   4.6kn    Regime B      ROSSO (1%)       - OK (0.00)  7.8 ->  8.9kn  8.9 -> 10.5kn
 14:00  7.0/ 8.1kn WNW   6.7kn    Regime B      ROSSO (1%)       - OK (0.00)  7.8 ->  9.8kn  9.8 -> 10.4kn
 15:00  9.8/10.7kn NW    5.2kn    Regime B      ROSSO (1%)       - OK (0.00) 11.0 -> 10.4kn 12.0 -> 12.5kn
 16:00 10.4/11.4kn NW    7.7kn    Regime B      ROSSO (1%)       - OK (0.00) 11.9 -> 12.5kn 12.0 -> 13.9kn
 17:00 12.5/13.6kn NW    8.4kn    Regime B      ROSSO (1%)       - OK (0.01) 12.8 -> 13.9kn 12.2 -> 13.8kn
```
- **Diagnostica 3D alle 11:30:** `Cross30_925 = -3.5 kn` | `Lapse 925-850 = 5.18 °C` | `ΔP_R4 (20km) = +0.08 hPa` | `WS100_5km_NW = 9.9 kn`

## 22/04/2026 — Regime A: Grecale Forte che NON SFONDA (0 kn Maestrale, viaggio evitato)
```text
Ora_t0        Obs_Vada AR25_t0 Regime_Live    Verdetto_Motore Ora_Est        Det_AR25    Now+1h->Obs    Now+2h->Obs
 08:30 16.6/20.9kn NE    9.4kn    Regime A ROSSO (54%) Sf:22%       -  ALLARME (9.81) 14.9 -> 16.6kn 16.2 -> 18.4kn
 09:30 16.6/21.5kn NE   10.1kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (11.22) 16.1 -> 18.4kn 16.4 -> 20.2kn
 10:30 18.4/22.3kn NE   11.9kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (12.74) 17.4 -> 20.2kn 17.2 -> 20.5kn
 11:00 21.0/26.6kn NE   12.1kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (13.54) 18.3 -> 19.9kn 18.1 -> 17.8kn
 11:30 20.2/25.3kn NE   11.8kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (14.37) 18.1 -> 20.5kn 18.9 -> 18.8kn
 12:00 19.9/25.8kn NE   11.5kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (15.21) 18.1 -> 17.8kn 19.2 -> 17.8kn
 12:30 20.5/25.8kn NE   11.6kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (16.04) 19.7 -> 18.8kn 20.6 -> 20.5kn
 13:00 17.8/24.2kn NE   11.7kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (16.85) 18.7 -> 17.8kn 20.9 -> 20.2kn
 13:30 18.8/26.0kn NNE  12.8kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (17.65) 19.7 -> 20.5kn 20.7 -> 19.4kn
 14:00 17.8/22.3kn NNE  13.8kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (18.44) 20.1 -> 20.2kn 19.3 -> 19.4kn
 15:00 20.2/25.8kn NE   14.1kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (20.09) 19.4 -> 19.4kn 17.0 -> 11.5kn
 16:00 19.4/26.1kn NE   13.8kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (21.67) 17.8 -> 11.5kn 15.3 -> 12.4kn
 17:00 11.5/14.4kn NE   12.3kn    Regime A ROSSO (54%) Sf:22%       - ALLARME (22.14) 12.5 -> 12.4kn 15.4 -> 10.1kn
```
- **Diagnostica 3D alle 11:30:** `Cross30_925 = +15.8 kn` | `Lapse 925-850 = 5.55 °C` | `ΔP_R4 (20km) = +0.52 hPa` | `WS100_5km_NW = 18.3 kn`


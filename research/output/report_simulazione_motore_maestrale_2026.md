# Modulo Motore del Maestrale v1 — Export & Simulazione Cieca 2026
- **Fuso orario:** Ora solare italiana (`Etc/GMT-1`).
- **Anti-leakage:** tutti i classificatori e i predittori di orario sono addestrati **esclusivamente sul `2024–2025`** (Aprile–Settembre); simulazione cieca completa sul **`2026`**.
- **Nodi spaziali impiegati:** `16` punti chiave (`R0 Vada`, `R2 5km NW`, `Anello R4 20km`, `Dipoli R4/R5 NNW–SSE`, `Dipolo R6 70km NW–SE`).

## 1. Simulazione Cieca sugli 8 Giorni Campione 2026
```text
      Data                             Campione              Regime P_Sfonda P_Gust16_1h       Verdetto_Motore Ora_Pred Ora_Reale     Esito_Reale  Cross30_925  Lapse_925_850  dP_R4_NNW_SSE
2026-05-02          Campione 1 (Maestrale 20kn) B-Crescendo (<10kn)        -         90%        ESPLODE >=16kn    14:15     13:15 SI (23kn, 5.5h)          6.1            5.8           0.33
2026-05-07            Campione 2 (Termica 14kn) B-Crescendo (<10kn)        -          1%          RESTA DEBOLE        -         -   NO (max 16kn)         -3.5            5.2           0.08
2026-05-08 Campione 3 (Inversione Grecale 18kn)       A: Grecale AM      99%         93% SFONDA FORTE (>=16kn)    15:22     13:00 SI (20kn, 4.8h)          8.3            6.0           0.40
2026-05-17            Campione 4 (Termica 15kn) B-Crescendo (<10kn)        -          7%          RESTA DEBOLE        -         -   NO (max 17kn)         -2.3            5.8           0.12
2026-05-18            Campione 5 (Termica 16kn)         B: Standard        -          9%            NO (<16kn)        -     12:15 SI (18kn, 2.2h)         -5.7            5.1           0.02
2026-06-22          Campione 6 (Esplosivo 26kn) B-Crescendo (<10kn)        -         99%        ESPLODE >=16kn    13:07     13:00 SI (30kn, 6.5h)         10.9            6.5           0.33
2026-07-31          Campione 7 (Maestrale 22kn)         B: Standard        -         98%        SI >=16kn (1h)    11:47     11:15 SI (25kn, 7.5h)          1.4            4.0           0.22
2026-10-08          Campione 8 (Autunnale 24kn)         B: Standard        -         91%        SI >=16kn (1h)    12:49     11:45 SI (27kn, 8.0h)        -19.5            5.0          -0.38
```

## 2. Simulazione Cieca sulle 16 Giornate di Maestrale di Giugno 2026
```text
      Data            Nota_Utente              Regime P_Sfonda P_Gust16_1h Verdetto_Motore Ora_Pred Ora_Reale     Esito_Reale  Cross30_925  Lapse_925_850  dP_R4_NNW_SSE
2026-06-01       maestrale debole         B: Standard        -          0%      NO (<16kn)        -     17:30 SI (17kn, 2.0h)          0.2            5.4           0.15
2026-06-04       maestrale debole B-Crescendo (<10kn)        -          2%    RESTA DEBOLE        -         -   NO (max 17kn)         -9.0            5.5          -0.03
2026-06-05     maestrale discreto         B: Standard        -         91%  SI >=16kn (1h)    13:09         -   NO (max 18kn)         -9.8            5.1           0.13
2026-06-06       maestrale debole         B: Standard        -         26%      NO (<16kn)        -         -   NO (max 16kn)         -4.7            3.4          -0.17
2026-06-07       maestrale debole B-Crescendo (<10kn)        -         76%  ESPLODE >=16kn    13:53         -   NO (max 17kn)         -4.6            4.8           0.08
2026-06-11     maestrale discreto         B: Standard        -         99%  SI >=16kn (1h)    12:04     12:45 SI (22kn, 6.0h)          7.1            6.3           0.28
2026-06-12       maestrale debole         B: Standard        -         21%      NO (<16kn)        -         -   NO (max 16kn)          2.5            6.1           0.27
2026-06-14       maestrale debole         B: Standard        -         20%      NO (<16kn)        -     13:15 SI (19kn, 3.2h)         -6.7            4.3           0.13
2026-06-20       maestrale debole B-Crescendo (<10kn)        -         57%  ESPLODE >=16kn    14:04         -   NO (max 17kn)         -0.9            6.0           0.03
2026-06-21       maestrale debole B-Crescendo (<10kn)        -         84%  ESPLODE >=16kn    13:58         -   NO (max 16kn)          2.8            5.4           0.10
2026-06-22 maestrale forte discon B-Crescendo (<10kn)        -         99%  ESPLODE >=16kn    13:07     13:00 SI (30kn, 6.5h)         10.9            6.5           0.33
2026-06-23     maestrale discreto         B: Standard        -         96%  SI >=16kn (1h)    12:41     11:45 SI (23kn, 4.8h)          5.8            6.5           0.18
2026-06-25 maestrale debole in cr         B: Standard        -         90%  SI >=16kn (1h)    14:31     15:00 SI (22kn, 2.8h)          6.3            6.7           0.50
2026-06-26       maestrale debole B-Crescendo (<10kn)        -         98%  ESPLODE >=16kn    14:13     16:00 SI (20kn, 3.5h)          4.6            6.2           0.23
2026-06-27       maestrale debole B-Crescendo (<10kn)        -          5%    RESTA DEBOLE        -     14:45 SI (19kn, 3.2h)          2.9            6.3           0.02
2026-06-29        maestrale forte         B: Standard        -         76%  SI >=16kn (1h)    12:33     11:45 SI (20kn, 5.2h)          2.3            5.8          -0.03
```

## 3. Simulazione Cieca su TUTTI i 31 Giorni di Regime A (Grecale AM) del 2026 (Aprile–Settembre)
```text
      Data  AM_Grec_kn Sfonda_Reale        Regime P_Sfonda P_Gust16_1h       Verdetto_Motore Ora_Pred Ora_Reale       Esito_Reale  Cross30_925  Lapse_925_850  dP_R4_NNW_SSE
2026-04-01        29.6           NO A: Grecale AM       2%          1%            NON SFONDA        -         -      NO (max 0kn)         36.8            5.4           0.73
2026-04-02        20.4           NO A: Grecale AM      10%          3%            NON SFONDA        -         -     NO (max 10kn)         26.3            5.5           0.75
2026-04-03        11.7           SI A: Grecale AM      91%         98% SFONDA FORTE (>=16kn)    13:35     13:45   SI (22kn, 4.8h)         13.1            6.4           0.48
2026-04-13        13.4           NO A: Grecale AM      20%         14%            NON SFONDA        -         -      NO (max 0kn)          5.8            5.3           0.18
2026-04-14         9.1           NO A: Grecale AM      37%         48%            NON SFONDA    15:29         -      NO (max 0kn)          6.2            4.4          -0.03
2026-04-15        16.6           NO A: Grecale AM      13%         79%            NON SFONDA    15:10         -      NO (max 0kn)         15.5            5.1           0.63
2026-04-22        17.9           NO A: Grecale AM      22%         54%            NON SFONDA    15:25         -      NO (max 0kn)         15.8            5.5           0.52
2026-04-23        10.7           SI A: Grecale AM      98%         98% SFONDA FORTE (>=16kn)    14:12     14:00   SI (27kn, 5.0h)         11.9            6.1           0.38
2026-04-30        22.6           NO A: Grecale AM      23%         21%            NON SFONDA        -         -      NO (max 0kn)         17.4            5.3           0.55
2026-05-01        21.1           NO A: Grecale AM      35%         34%            NON SFONDA        -         -      NO (max 0kn)         20.8            5.4           0.43
2026-05-08        10.2           SI A: Grecale AM      99%         93% SFONDA FORTE (>=16kn)    15:22     13:00   SI (20kn, 4.8h)          8.3            6.0           0.40
2026-05-10         7.3           NO A: Grecale AM      25%         11%            NON SFONDA        -         -      NO (max 7kn)         -7.0            3.9           0.30
2026-05-24        13.7           SI A: Grecale AM      14%         76%            NON SFONDA    14:29     18:00 Sfonda <16 (21kn)         17.4            6.1           0.48
2026-05-29         9.8           NO A: Grecale AM      99%         11%         SFONDA DEBOLE    14:55         -     NO (max 11kn)          6.5            5.2           0.12
2026-07-02        17.2           NO A: Grecale AM      20%          6%            NON SFONDA        -         -      NO (max 0kn)         17.9            5.7           0.73
2026-07-03        16.2           SI A: Grecale AM      92%         98% SFONDA FORTE (>=16kn)    14:44     15:30   SI (31kn, 4.5h)         15.0            6.8           0.87
2026-07-22        12.8           SI A: Grecale AM     100%         98% SFONDA FORTE (>=16kn)    13:18     12:30   SI (24kn, 6.5h)          6.9            6.3           0.45
2026-07-24         6.2           SI A: Grecale AM      93%         97% SFONDA FORTE (>=16kn)    13:42     15:45   SI (24kn, 4.2h)          9.3            6.9           0.60
2026-08-25         6.9           SI A: Grecale AM      87%          3%         SFONDA DEBOLE    13:38     12:00 Sfonda <16 (16kn)         -6.2            2.4          -0.03
2026-08-27         7.1           NO A: Grecale AM      41%         76%            NON SFONDA    13:58         -      NO (max 0kn)         -9.6            3.0          -0.10
2026-08-28         8.9           NO A: Grecale AM      30%         59%            NON SFONDA    14:23         -      NO (max 0kn)         -8.3            2.7           0.35
2026-09-10         7.3           NO A: Grecale AM       2%         32%            NON SFONDA        -         -     NO (max 17kn)         -0.7            3.4           0.08
2026-09-12        13.4           SI A: Grecale AM      78%         73% SFONDA FORTE (>=16kn)    14:32     14:30   SI (26kn, 4.0h)          7.9            5.7           0.48
2026-09-15         8.0           SI A: Grecale AM     100%         95% SFONDA FORTE (>=16kn)    13:00     12:30 Sfonda <16 (15kn)          4.3            5.2           0.43
2026-09-18         8.7           SI A: Grecale AM      99%         55% SFONDA FORTE (>=16kn)    13:24     12:00 Sfonda <16 (18kn)          3.2            5.0           0.17
2026-09-22        13.2           NO A: Grecale AM      48%         62%            NON SFONDA    14:54         -      NO (max 0kn)          9.1            6.1           0.43
2026-09-23        10.8           SI A: Grecale AM      86%          3%         SFONDA DEBOLE    15:00     13:15 Sfonda <16 (13kn)          2.2            5.6           0.17
2026-09-25        14.0           NO A: Grecale AM       7%         43%            NON SFONDA    14:55         -      NO (max 0kn)          9.2            6.2           0.42
2026-09-26         6.7           SI A: Grecale AM     100%         72% SFONDA FORTE (>=16kn)    13:09     13:15   SI (21kn, 2.5h)          8.4            3.7           0.42
2026-09-27         7.8           SI A: Grecale AM      99%          9%         SFONDA DEBOLE    13:44     12:30 Sfonda <16 (14kn)          4.5            2.9           0.08
2026-09-28         5.5           NO A: Grecale AM      98%          9%         SFONDA DEBOLE    13:44         -      NO (max 7kn)          2.8            3.7           0.05
```

# Stage 2 Nowcaster Live Vada (`+0.5h → +3h`, raccordo `+4h`) — Validazione 2026 Cieco
- **Fuso orario:** ora solare italiana (`Etc/GMT-1`), passo nativo **15 minuti**.
- **Orizzonti diretti:** `[30, 60, 120, 180]` minuti (`+0.5h, +1h, +2h, +3h`), ancoraggio a `t0` su `ws_obs(t0)` e raccordo lineare sul Correttore AI `MM_HGBR` tra `+180` e `+240` min.
- **Sensori live usati (compatibili 100% con `fetch_vada_lamma_15m.py`):** `ws_kn`, `wd_deg` (NaN-safe), `press_hpa`, `rh_pct`, `rad_wm2` (nessuna dipendenza da raffiche o sensori assenti live).
- **Anti-leakage:** Correttore base calcolato in OOF (5-fold GroupKFold per data) sul `< 2026`; addestramento Stage 2 **solo su `< 2026`**; test cieco sul **2026**.

## 1. Prestazioni su Tutto il 2026 Cieco (`08:00–20:00`, passo 15 min)
```text
   Orizzonte                Modello  MAE  RMSE  Bias  Tail>4kn%  MAE_>=14kn Cov_P10_90 Width_kn
 +30m (0.5h)               AR25 Raw 2.71  3.69 -1.22       22.3        4.60          -        -
 +30m (0.5h)  Correttore AI Statico 2.21  3.02  0.07       15.3        3.20          -        -
 +30m (0.5h) Nowcaster Live Stage 2 1.41  2.01 -0.07        5.2        1.88      78.0%     4.27
 +60m (1.0h)               AR25 Raw 2.70  3.68 -1.22       22.3        4.59          -        -
 +60m (1.0h)  Correttore AI Statico 2.21  3.02  0.07       15.3        3.20          -        -
 +60m (1.0h) Nowcaster Live Stage 2 1.82  2.53 -0.08        9.9        2.50      77.0%     5.40
+120m (2.0h)               AR25 Raw 2.71  3.68 -1.22       22.3        4.59          -        -
+120m (2.0h)  Correttore AI Statico 2.21  3.02  0.07       15.3        3.20          -        -
+120m (2.0h) Nowcaster Live Stage 2 2.11  2.90 -0.12       13.6        3.07      76.4%     6.17
+180m (3.0h)               AR25 Raw 2.71  3.68 -1.22       22.3        4.60          -        -
+180m (3.0h)  Correttore AI Statico 2.21  3.02  0.07       15.3        3.20          -        -
+180m (3.0h) Nowcaster Live Stage 2 2.17  2.99 -0.17       14.9        3.23      76.2%     6.33
```

## 2. Verifica sugli 8 Giorni Campione 2026 (`08:00–20:00`)
```text
      Data  Obs_Max  MAE_AR25  MAE_AI_Stat  MAE_Now_+1h  MAE_Now_+2h
2026-05-02     20.2      2.29         1.00         0.96         1.01
2026-05-07     13.9      2.98         1.00         0.98         1.12
2026-05-08     18.1      4.29         3.93         2.24         3.10
2026-05-17     15.0      3.19         1.82         1.37         1.76
2026-05-18     16.0      2.44         1.48         1.46         1.76
2026-06-22     26.4      5.52         4.02         2.95         3.70
2026-07-31     21.8      2.60         1.28         1.21         1.07
2026-10-08     23.8      3.98         3.53         2.56         2.90
```

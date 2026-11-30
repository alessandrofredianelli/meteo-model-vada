# Stage 2 v2 Nowcaster Live Vada + Sesto Fiorentino (`2395`) — Validazione 2026 Cieco
- **Fuso orario:** ora solare italiana (`Etc/GMT-1`), passo nativo **15 minuti**.
- **Orizzonti diretti:** `[30, 60, 120, 180, 240]` minuti (`+0.5h, +1h, +2h, +3h, +4h`), raccordo sul Correttore AI a `+300` min (`+5h`).
- **Rete LaMMA Live a 2 Poli (zero API key, zero rate-limit):**
  1. **Polo Costa (`3950` Vada):** vento, direzione, pressione, umidità, radiazione.
  2. **Polo Interno Piana Fiorentina (`2395` Sesto Fiorentino, recuperato via OCR calibrato v2):** temperatura reale interna, riscaldamento `dT_2h`, gradiente termico `ΔT Sesto−Costa`, gradiente barico `ΔP Sesto−Vada` (spinta Tramontana vs depressione termica), vento e radiazione interna.
- **Anti-leakage:** tutti gli offset (`p_off_sesto_vada`), il Correttore base (5-fold OOF) e i modelli quantili sono addestrati **esclusivamente sul `< 2026`**; test cieco sul **2026**.

- **Offset barico idrostatico calibrato (`< 2026`):** `P_sesto - P_vada = +0.30 hPa`.

## 1. Confronto su Tutto il 2026 Cieco (`08:00–20:00`, passo 15 min)
```text
   Orizzonte                        Modello  MAE  RMSE  Tail>4kn%  MAE_>=14kn Cov_P10_90 Width_kn
 +30m (0.5h)          Correttore AI Statico 2.21  3.02       15.3        3.20          -        -
 +30m (0.5h)         Nowcast v1 (Solo Vada) 1.41  2.01        5.2        1.87          -        -
 +30m (0.5h) Nowcast v2 (Vada + Sesto 2395) 1.41  2.01        5.2        1.87      78.0%     4.26
 +60m (1.0h)          Correttore AI Statico 2.21  3.02       15.3        3.20          -        -
 +60m (1.0h)         Nowcast v1 (Solo Vada) 1.82  2.52        9.8        2.50          -        -
 +60m (1.0h) Nowcast v2 (Vada + Sesto 2395) 1.81  2.52        9.9        2.47      77.4%     5.45
+120m (2.0h)          Correttore AI Statico 2.21  3.02       15.3        3.20          -        -
+120m (2.0h)         Nowcast v1 (Solo Vada) 2.10  2.89       13.5        3.05          -        -
+120m (2.0h) Nowcast v2 (Vada + Sesto 2395) 2.10  2.89       13.3        3.03      77.3%     6.23
+180m (3.0h)          Correttore AI Statico 2.21  3.02       15.3        3.20          -        -
+180m (3.0h)         Nowcast v1 (Solo Vada) 2.17  2.99       14.8        3.24          -        -
+180m (3.0h) Nowcast v2 (Vada + Sesto 2395) 2.17  2.98       14.7        3.20      76.7%     6.35
+240m (4.0h)          Correttore AI Statico 2.21  3.02       15.3        3.21          -        -
+240m (4.0h)         Nowcast v1 (Solo Vada) 2.20  3.03       15.2        3.29          -        -
+240m (4.0h) Nowcast v2 (Vada + Sesto 2395) 2.20  3.02       15.1        3.27      77.0%     6.46
```

## 2. Verifica sugli 8 Giorni Campione 2026 (`v1 Solo Vada` vs `v2 Vada + Sesto 2395`)
```text
      Data  Obs_Max  AI_Stat  v1_+1h  v2_Sesto_+1h  v1_+2h  v2_Sesto_+2h  v1_+3h  v2_Sesto_+3h
2026-05-02     20.2     1.00    0.95          1.01    1.03          1.17    1.07          1.15
2026-05-07     13.9     1.00    0.99          1.04    1.10          1.14    1.02          1.08
2026-05-08     18.1     3.93    2.18          2.12    3.14          3.05    3.57          3.31
2026-05-17     15.0     1.82    1.34          1.36    1.82          1.81    1.93          1.94
2026-05-18     16.0     1.48    1.43          1.43    1.79          1.71    1.68          1.66
2026-06-22     26.4     4.02    2.98          2.93    3.66          3.54    3.94          3.65
2026-07-31     21.8     1.28    1.20          1.18    1.09          1.14    1.13          1.05
2026-10-08     23.8     3.53    2.58          2.58    2.93          2.94    3.45          3.53
```

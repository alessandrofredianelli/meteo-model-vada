# TASKS.md — Regia Multi-Regime Vento Vada (Livello 1)

> **Ultimo aggiornamento:** 2027-01-02 (`Etc/GMT-1`)
> **Base `main`:** `d289111` (`cloud_run_v61` live su `b1f0502`, `T01..T07` + `T03b` + `T04b` uniti su `main`)
> **Convenzione:** ogni chat di Livello 2 lavora su un proprio branch `task/TXX-nome`, salva il report in `docs/handoffs/TXX.md` e chiede conferma prima di `git push`. Non toccare `src/` né `cloud_run_v61/` finché la chat di regia non approva la promozione.

---

## 1. Stato di Riferimento (Acquisito)

- **Produzione (`cloud_run_v61/`)**: live su `https://vento-vada.cloud.run` (`europe-west1`, Always Free Tier, `min=0, max=1, 1Gi`).
  - Scheduler (3/3 slot gratuiti occupati, `Etc/GMT-1`): `vada-stations-15m` (`1,16,31,46 6-20`), `vada-nwp-07-22` (`10 7,22`), `vada-nwp-08-11` (`25 8,11`).
  - Proxy Cloudflare Worker attivo per CFR Toscana e LaMMA 3950 (`www.lamma.toscana.it` down dal `2026-12-31 12:30`, fallback CSV GitHub ancora presente).
  - Firestore Native `((default))` in `europe-west1`: `days/{YYYY-MM-DD}` e `days/{YYYY-MM-DD}/snapshots/{HHMM}`.
- **Modello congelato (`Unified v6.1`)**: 5 classi sbilanciate sul Maestrale (`altri_regimi`, `maestrale_debole`, `maestrale_forte`, `maestrale_rotazione`, `no_rotazione`).
- **Front Dynamics Tracker (prototipo osservativo 15m)**: unito su `main` (`e91ccb6`, `research/front_tracker/`), validato su `31/12/2026` e `01/01/2027`.

---

## 2. Architettura Concordata — Cervello Centrale (Layer 0)

- **Granularità:** classificazione **per finestra temporale / oraria** (blocchi 3h + rolling 1h), così una giornata ibrida (es. Ostro/Scirocco prefrontale → Fronte → Libeccio post-frontale) transita in modo morbido.
- **Input principali (0 €, strettamente causali in `Etc/GMT-1`):**
  - Stagionalità fisica: `sin(DOY)`, `cos(DOY)`, clear-sky, $\Delta T_{\text{land-sea}}$ (entroterra toscano vs Tirreno/Gorgona).
  - Griglia sinottica leggera NW-Med (12 punti fissi via Open-Meteo `icon_eu`, da testare in ablazione con +3/4 punti esterni `ANCONA/VENEZIA`, `MENORCA`, `CORSICA_W`, `LIONE` e 2° modello `ECMWF IFS`).
  - Verifica real-time anti-deragliamento: anello 26 METAR + **6 stazioni CFR Toscana unificate** (`Gorgona`, `Volterra`, `Cecina`, `Montecatini V.C.`, `Castellina M.ma`, `Santermo`, tutte via Cloudflare Worker proxy) + Vada 3950.
- **Macro-regimi validati empiricamente in `T02`:**
  - **R1 — Maestrale / Termico & Biforcazione:** instradato a `Unified v6.1` intatto (garantisce zero regressione su `GEMINI.md`; `R1_cold_nw` invernale gestito con gate stagionale).
  - **R2 — Perturbato / Fronte Attivo:** attiva `Front Dynamics Tracker` (15m) + specialista frontale (`Δt_m`, ETA, re-weighting NWP).
  - **R3 — Libeccio / Ponente (W–SW):** sentinelle Gorgona/Capraia/Corsica + 925/850 hPa.
  - **R4 — Scirocco / Ostro (SE–S):** sentinelle Elba/Grosseto/Sardegna/Cecina.
  - **R5 — Grecale / Tramontana (N–NE–E):** $\Delta P(\text{Padana}-\text{Tirreno})$, aria fredda 850 hPa, sentinelle interne & gust spread.
  - **R6 — Alta Pressione / Calma o Brezza Debole Invernale:** modello base leggero, tracker spento.
- **Front Trigger + Safety Override:** `Front Dynamics Tracker` spento di default quando $P(R_2) < \text{soglia}$; acceso automaticamente se $P(R_2) \ge \text{soglia}$ oppure su anomaly override osservativo (forte $|\Delta P_{3h}|$ METAR, wind-shift improvviso sopravvento, radar $> 20\text{ dBZ}$ entro 150 km).
- **Vincolo Always Free:** nessun nuovo Cloud Scheduler; il Layer 0 si appoggia ai job esistenti (`vada-nwp-*` e `vada-stations-15m`).

---

## 3. Tabella Macro-Task

| ID | Task | Branch | Modello / Effort consigliato | Dipendenze | Stato | Handoff / Metriche |
|---|---|---|---|---|---|---|
| **T01** | Consolidamento `Front Dynamics Tracker` su Git (`research/front_tracker/`) | `task/T01-front-tracker` | Veloce · Basso/Medio | — | `merged` | Commit `e91ccb6` unito in fast-forward su `main` (8 file Python isolati in `research/`, `src/` e `cloud_run_v61/` intatti). |
| **T02** | Dataset sinottico NW-Med + analisi empirica regimi **per finestra temporale** (2025–2026) | `task/T02-synoptic-dataset-regimes` | Punta · Alto | — | `merged` | Commit `c04c74e` unito in fast-forward su `main` (`docs/handoffs/T02.md`): Griglia 12pt `icon_eu`, 3h windows, 82.4% gg ibridi. Blind 2026 ROC-AUC: `R1=0.942, R2=0.983, R3=0.894, R4=0.939, R5=0.948, R6=0.915`. `16/16` Giugno `R1`, `0/16` falsi `R2`, `8/8` campioni OK. |
| **T03** | Prototipo Cervello Centrale (Layer 0 router a finestre + front trigger + safety override) | `task/T03-central-brain-router` | Punta · Alto | T02 (`c04c74e`) | `merged` | Commit `fca858a` unito su `main` (`514ddd0`, `docs/handoffs/T03.md`): Blind 2026 `LIVE_1H` Acc `77.6%`, Macro-AUC `0.954`, ECE `0.017–0.032`. `Front Trigger + Override`: F1 `0.880` (`FAR JJA 0.7%`, JJA giorni `Rec 100% 6/6`). Routing `v6.1`: `99.1%` Maestrale, `100%` biforc., `16/16` Giugno, `8/8` campioni, `5/5` invarianti. RAM `24.6 MB`, `545 ms`. |
| **T03b** | Ablazione Layer 0 (`+3/4` punti esterni + 2° modello `ECMWF IFS`) | `task/T03b-layer0-ablation` | Helium · Alto | T03 (`514ddd0`) | `merged` | Commit `a85818e` unito su `main` (`docs/handoffs/T03b.md`): **NO punti extra** (`EXP_A` degrada `LIVE_1H`). **SÌ `ECMWF IFS` su `12pt` (`EXP_B_ECMWF_FULL_12PT`)**: `T_2200` Acc `75.4%` (`+3.3%`, `p=1.00`), `T_0830` Acc `75.8%` (`+2.2%`), LL `0.664` (`-0.064`, `4/4` stagioni), `R3=0.906, R4=0.958, R5=0.951`, `100%` Maestrale/`100%` biforc./`8/8` (`38/40` fin.). 1 sola chiamata HTTP (`43.5 ms`, `1.54%` quota). |
| **T04** | Specialista R2: aggancio `Front Dynamics Tracker` ↔ campi 2D NWP (`Δt_m`, offset, trust weight) | `task/T04-front-nwp-coupling` | Punta · Medio/Alto | T01 (`e91ccb6`) | `merged` | Commit `5c35a4f` unito su `main` (`ba28d62`, `docs/handoffs/T04.md`): 4 modelli NWP (`15×20` → `191×267`). Fronte `31/12`: `+51..+72 min`, `ICON-2I` best (`w=0.288`, `r: 0.736→0.762`). Calmo `01/01`: `0/4` falsi allarmi, pesi neutri `0.250`. RSS `241.2 MB` (`23.5%` di `1Gi`). |
| **T04b** | Validazione vento reale `R2` + allineamento 6 CFR & proxy in `front_tracker` | `task/T04b-r2-wind-validation` | Punta · Medio/Alto | T03, T04 | `merged` | Commit `245fb56` unito su `main` (`d6d4041`, `docs/handoffs/T04b.md`): **`GATE 2 PASS`** (`R2FrontWindSpecialist` in prod, `T04` warp in Shadow Mode). Blind 2026 `R2`: `2.755 kn` (`T_0830`) / `2.566` (`NOW +1h`) vs `v6.1 3.206` (`-14.1%`) e `AR25 3.609` (`-23.7%`), Dir `18.4°`, WG `3.464 kn`, Timing `78m` (`-23.2%`), `C50/C80 45.8/77.5%`. `31/12`: `1.75 kn`. Zero-reg `0.000 kn`, `6/6` CFR+proxy OK, `1.08 MB`, `7.8 MB` RAM. |
| **T05** | Specialista R3 (Libeccio / Ponente) | `task/T05-specialist-libeccio` | Punta · Medio/Alto | T02, T03 | `merged` | Commit `222fd4e` unito in fast-forward su `main` (`docs/handoffs/T05.md`): Blind 2026 `R3` strategico `1.715 kn` (`T_0830`) / `1.674` (`T_1100`) vs `v6.1 1.824` e `AR25 2.160` (`4/4` stagioni; `R2→R3 -0.45 kn`). Dir `14.8°`, Raffiche `1.985 kn`. Nowcast batte `v6.1` in `DJF/SON/R2→R3/+4h`. Zero-reg `R1`, `5/5` invarianti, `2.47 MB`, `46.1 MB` RAM. |
| **T06** | Specialista R4 (Scirocco / Ostro) | `task/T06-specialist-scirocco` | Punta · Medio/Alto | T02, T03 | `merged` | Commit `323369a` unito su `main` (`11a26ff`, `docs/handoffs/T06.md`): **`PROMOTION_GATE_PASS`**. Blind 2026 `R4`: `1.68 kn` (`T_0830`, bias `0.00`) / `1.62` (`T_1100`) vs `v6.1 1.92` (`-12.7%`) e `AR25 2.49` (`-32.6%`), `4/4` stagioni. Dir `13.8°` (`-44.7%`), Raffiche `1.95 kn` (`-32.9%`), Nowcast `+1h 1.71` (`C50/C80 49.8/81.6%`), Onset `R5→R4` `42 min` (`-62.9%`), `Prefrontal AUC 0.864`. Zero-reg `8/8` (`0.0000 kn`), `6/6` invarianti, `0.93 MB`, `7.8 MB` RAM, `374 ms`. |
| **T07** | Specialista R5 (Grecale / Tramontana) | `task/T07-specialist-grecale` | Punta · Medio/Alto | T02, T03 | `merged` | Commit `b06529d` unito su `main` (`d289111`, `docs/handoffs/T07.md`): **`OVERALL_PROMOTION_GATE_PASS`** (`8/8` criteri, `5/5` invarianti). Blind 2026 `R5_synoptic_aut_inv`: `1.70 kn` (`T_0830`, bias `+0.08`) / `1.65` (`T_2200`) / `1.70` (`LIVE_1H`) vs `v6.1 2.53` (`-32.9%`) e `AR25 2.91` (`-41.6%`); 3h `1.20 kn` (`-41.6%`); Dir `14.4°` (`-38.7%`), WG `2.12 kn` (`-40%`), gsp `1.16 kn`. Vince su tutti gli strati (`R5_router_active 1.76/1.72` vs `2.97`, `LIVE_1H` vs `v6.1 St3 1.75` vs `1.95` e `Cov 54.6/83.4%` vs `27.4/28.9%`). Zero-reg `0.0000 kn` su `16/16` Giugno, `8/8` campioni e biforcazioni (`08/05, 22/04, 03/07`). `1.50 MB`, `11.8 MB` RAM, `467 ms`. |
| **T08** | Integrazione Layer 0 + Specialisti in `cloud_run_v61/` e dashboard multi-regime | `task/T08-cloud-run-integration` | Punta · Alto | T03, T03b, T04, T04b, T05, T06, T07 | `ready` | Pronto al lancio (`Layer 0 v1.1` `T03+T03b` + Specialisti `R2/R3/R4/R5` + `T04` Shadow Mode + 6 CFR + Quercianella `TOS11000513`). |

---

## 4. Gate di Validazione & Raffinamenti Concordati (Pre-Produzione)

1. **Benchmark Unico 4-Stagioni (blind 2026):** nessuno specialista (`R2` vento, `R3`, `R4`, `R5`) viene promosso in `cloud_run_v61/` se non batte su blind 2026 sia i modelli NWP grezzi sia `Unified v6.1` sul proprio regime (`MAE vento kn`, `errore direzione °`, `timing rotazione min`), mantenendo zero regressione su `R1` (`GEMINI.md`).
2. **Validazione Vento `R2` + Shadow Mode live:** prima di promuovere `T04` in produzione, verificare l'impatto reale del time-warping sul MAE vento di Vada 3950 sui fronti storici (es. `31/12/2026` + fronti `R2` 2025–2026) e accumulare log in **shadow mode** su Firestore sui prossimi fronti reali con radar/satellite live.
3. **Ablazione Layer 0 (dopo `T03`):** testare l'aggiunta di `+3/4` punti sinottici esterni (`ANCONA/VENEZIA`, `MENORCA`, `CORSICA_W`, `LIONE`) e del 2° modello `ECMWF IFS` su Open-Meteo; promuovere solo se migliorano le metriche blind 2026 (specie `R3`/`R4`/`R5`).
4. **Allineamento Stazioni CFR + Cloudflare Worker (in `T08`):** unificare le 6 CFR (`Gorgona`, `Volterra`, `Cecina`, `Montecatini V.C.`, `Castellina M.ma`, `Santermo`) + aggiungere **CFR Quercianella (`TOS11000513`, anemo + termo, `T07`)** + valutare logging passivo su Firestore delle 3 sentinelle sopravvento SW–S (`Capraia TOS03003145`, `Monte Perone Elba TOS11000511`, `Populonia TOS03002300`, tutte live 15m senza auth su CFR, ma su MeteoHub solo dal 2026) dietro `_toscana_get`, con 1 solo fetch ogni 15m e piena compatibilità con `Unified v6.1`.

---

## 5. Note / Task Paralleli di Manutenzione Live
- Verificare ritorno online di `www.lamma.toscana.it` → controllo `/api/day` (`v15.source` via Cloudflare Worker).
- Dopo la conferma live: rimuovere il fallback `github_lamma_csv` in `cloud_run_v61/stations_live.py` e disattivare il commit CSV di `vada_lamma_15m.yml`.


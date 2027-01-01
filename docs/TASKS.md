# TASKS.md — Regia Multi-Regime Vento Vada (Livello 1)

> **Ultimo aggiornamento:** 2027-01-01 (`Etc/GMT-1`)
> **Base `main`:** `ba28d62` (`cloud_run_v61` live su `b1f0502`, `T01` `e91ccb6`, `T02` `c04c74e`, `T04` `5c35a4f`/`ba28d62`)
> **Convenzione:** ogni chat di Livello 2 lavora su un proprio branch `task/TXX-nome`, salva il report in `docs/handoffs/TXX.md` e chiede conferma prima di `git push`. Non toccare `src/` né `cloud_run_v61/` finché la chat di regia non approva la promozione.

---

## 1. Stato di Riferimento (Acquisito)

- **Produzione (`cloud_run_v61/`)**: live su `https://vento-vada.cloud.run` (`europe-west1`, Always Free Tier, `min=0, max=1, 1Gi`).
  - Scheduler (3/3 slot gratuiti occupati, `Etc/GMT-1`): `vada-stations-15m` (`1,16,31,46 6-20`), `vada-nwp-07-22` (`10 7,22`), `vada-nwp-08-11` (`25 8,11`).
  - Proxy Cloudflare Worker attivo per CFR Toscana e LaMMA 3950 (`www.lamma.toscana.it` down dal `2026-12-31 12:30`, fallback CSV GitHub ancora presente).
  - Firestore Native `((default))` in `europe-west1`: `days/{YYYY-MM-DD}` e `days/{YYYY-MM-DD}/snapshots/{HHMM}`.
- **Modello congelato (`Unified v6.1`)**: 5 classi sbilanciate sul Maestrale (`altri_regimi`, `maestrale_debole`, `maestrale_forte`, `maestrale_rotazione`, `no_rotazione`).
- **Front Dynamics Tracker (prototipo osservativo 15m)**: validato sul fronte del `31/12/2026` e sul live `01/01/2027` (`NESSUN_FRONTE_ATTIVO`). Da verificare presenza del push remoto su `task/T01-front-tracker`.

---

## 2. Architettura Concordata — Cervello Centrale (Layer 0)

- **Granularità:** classificazione **per finestra temporale / oraria** (non singola etichetta giornaliera), così una giornata ibrida (es. Ostro/Scirocco prefrontale → Fronte → Libeccio post-frontale) transita in modo morbido.
- **Input principali (0 €, strettamente causali in `Etc/GMT-1`):**
  - Stagionalità fisica: `sin(DOY)`, `cos(DOY)`, clear-sky, $\Delta T_{\text{land-sea}}$ (entroterra toscano vs Tirreno/Gorgona).
  - Griglia sinottica leggera NW-Med (9–12 punti fissi via Open-Meteo batch: MSLP, $\Delta P_{\text{N-S}}$, $\Delta P_{\text{E-W}}$, vento/T 925 & 850 hPa, geopotenziale 500 hPa, precip/CAPE).
  - Verifica real-time anti-deragliamento: anello 26 METAR + 4 CFR Toscana + Vada 3950.
- **Macro-regimi target (da validare empiricamente su dati storici in `T02`):**
  - **R1 — Maestrale / Termico & Biforcazione:** instradato a `Unified v6.1` intatto (garantisce zero regressione su `GEMINI.md`).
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
| **T03** | Prototipo Cervello Centrale (Layer 0 router a finestre + front trigger + safety override) | `task/T03-central-brain-router` | Punta · Alto | T02 (`c04c74e`) | `ready` | — |
| **T04** | Specialista R2: aggancio `Front Dynamics Tracker` ↔ campi 2D NWP (`Δt_m`, offset, trust weight) | `task/T04-front-nwp-coupling` | Punta · Medio/Alto | T01 (`e91ccb6`) | `merged` | Commit `5c35a4f` unito su `main` (`ba28d62`, `docs/handoffs/T04.md`): 4 modelli NWP (`15×20` → `191×267`). Fronte `31/12`: `+51..+72 min`, `ICON-2I` best (`w=0.288`, `r: 0.736→0.762`). Calmo `01/01`: `0/4` falsi allarmi, pesi neutri `0.250`. RSS `241.2 MB` (`23.5%` di `1Gi`). |
| **T05** | Specialista R3 (Libeccio / Ponente) | `task/T05-specialist-libeccio` | Punta · Medio/Alto | T02, T03 | `backlog` | — |
| **T06** | Specialista R4 (Scirocco / Ostro) | `task/T06-specialist-scirocco` | Punta · Medio/Alto | T02, T03 | `backlog` | — |
| **T07** | Specialista R5 (Grecale / Tramontana) | `task/T07-specialist-grecale` | Punta · Medio/Alto | T02, T03 | `backlog` | — |
| **T08** | Integrazione Layer 0 + Specialisti in `cloud_run_v61/` e dashboard multi-regime | `task/T08-cloud-run-integration` | Punta · Alto | T03, T04 | `backlog` | — |

---

## 4. Note / Task Paralleli di Manutenzione Live
- Verificare ritorno online di `www.lamma.toscana.it` → controllo `/api/day` (`v15.source` via Cloudflare Worker).
- Dopo la conferma live: rimuovere il fallback `github_lamma_csv` in `cloud_run_v61/stations_live.py` e disattivare il commit CSV di `vada_lamma_15m.yml`.

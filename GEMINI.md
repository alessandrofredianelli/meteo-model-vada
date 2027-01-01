# GEMINI.md — Regole del Progetto Meteo Vada

Queste regole definiscono i vincoli operativi e di validazione per il progetto **Detector Deragliamento Vento Vada (3 Modelli)**.

## 1. Fuso Orario
- Usa sempre l'**ora solare italiana (`Etc/GMT-1`)**, mai UTC o ora legale (CEST).

## 2. Regole di Validazione
- Non promuovere mai una modifica al **Detector**, al **Correttore** o al **Nowcaster** se:
  - peggiora la baseline **Detector v3.5** (`AR25: ROC-AUC 0.980, FAR Netto 0.0%` | `ICON: ROC-AUC 0.969, FAR Netto 3.1%`), oppure
  - peggiora sulle **16 giornate di Maestrale di Giugno 2026** rispetto a **Correttore AI (`MM_HGBR`: MAE 2.27 kn)** e **Nowcaster Stage 2 v3 (`+1h: 1.71 kn`, `+2h: 2.14 kn`, `+3h: 2.27 kn`)**, oppure
  - non supera il controllo sugli **8 giorni campione**: `02/05`, `07/05`, `08/05`, `17/05`, `18/05`, `22/06`, `31/07`, `08/10`.

## 3. Gestione Dati e Git
- Non caricare mai i CSV pesanti di `data_lake/` su GitHub (devono restare esclusi tramite `.gitignore`).
- Chiedi sempre conferma esplicita prima di eseguire `git push`.

## 4. Divieto di Decisioni Silenziose
- Esplicita sempre eventuali assunzioni, soglie o parametri prima di modificare gli script.

## 5. Coordinamento Multi-Chat (Branch & Handoff)
- Ogni macro-task operativo (Livello 2) lavora su un branch dedicato `task/TXX-nome-task`, mai direttamente su `main`.
- Al completamento o a un checkpoint di prototipo, salva un report sintetico in `docs/handoffs/TXX.md` (scelte, file toccati, metriche vs baseline, dubbi aperti) e chiedi conferma prima di `git push`.
- Non modificare `src/` o `cloud_run_v61/` in produzione senza esplicita validazione della chat di regia (`docs/TASKS.md`).


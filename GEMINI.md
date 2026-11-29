# GEMINI.md — Regole del Progetto Meteo Vada

Queste regole definiscono i vincoli operativi e di validazione per il progetto **Detector Deragliamento Vento Vada (3 Modelli)**.

## 1. Fuso Orario
- Usa sempre l'**ora solare italiana (`Etc/GMT-1`)**, mai UTC o ora legale (CEST).

## 2. Regole di Validazione
- Non promuovere mai una modifica al **Detector** o al **Correttore** se:
  - peggiora la baseline **v3.1** (`ROC-AUC: 0.964`, `FAR Netto: 3.3%`), oppure
  - non supera il controllo sugli **8 giorni campione**: `02/05`, `07/05`, `08/05`, `17/05`, `18/05`, `22/06`, `31/07`, `08/10`.

## 3. Gestione Dati e Git
- Non caricare mai i CSV pesanti di `data_lake/` su GitHub (devono restare esclusi tramite `.gitignore`).
- Chiedi sempre conferma esplicita prima di eseguire `git push`.

## 4. Divieto di Decisioni Silenziose
- Esplicita sempre eventuali assunzioni, soglie o parametri prima di modificare gli script.

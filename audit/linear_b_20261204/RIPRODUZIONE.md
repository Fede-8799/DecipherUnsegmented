# Riprodurre l’audit

L’audit fissa l’inventario delle run al **4 dicembre 2026, 16:21 UTC**. Il pacchetto contiene risultati aggregati, digest e script. I pesi, i dati di risposta e le matrici grezze rimangono negli archivi originali. I download da GitHub Actions richiedono accesso al repository e sono soggetti alla retention dei workflow. I risultati versionati e le quattro figure restano utilizzabili dopo la scadenza degli archivi.

## Ambiente

Partire dalla radice del checkout che contiene questa directory. Le sorgenti scientifiche sono quelle del commit `2be0400774eccab9832ab57cc6e3dee50d2ae786`. Le altre due teste dei workflow sono `5a1e1c79031b15a867213ef796035a08364b0a41` e `649b0f18d18dbfe05f328ae8feb2faaee85a1afa`. L’audit ha riutilizzato un interprete CPU Python 3.8.20 con PyTorch 1.13.1+cpu e NumPy 1.23.5. Ha caricato una copia privata di xib alla revisione `50dd1d4133ad154d89f37c476ad7a4adff06e970` con tutte e tre le patch del repository, dev_misc `8cb3c73bebe444dd22da25e44a3fe05d13aff8c5`, OR-Tools 9.10.4067 e RapidFuzz 3.9.7. Il checkpoint verifica questi file tramite la propria identità. [Installatore](../../reproduction/install_tacl.sh) · [azione di ambiente delle campagne](../../.github/actions/linear-b-frozen-runtime/action.yml)

Su Linux x86_64, con Python 3.8.20 disponibile come `python3.8`, Git, GitHub CLI autenticata e una directory nuova per gli input temporanei, il seguente esempio ricostruisce l’ambiente. Per scaricare gli artefatti si può anche usare la connessione GitHub di Work e verificarne i digest. Per le figure serve un interprete dotato di pandas e matplotlib.

```bash
set -euo pipefail
audit_dir="$PWD/audit/linear_b_20261204"
audit_work="$(mktemp -d)"
export PYTHON38=python3.8
bash reproduction/install_tacl.sh "$audit_work/tacl"
source "$audit_work/tacl/activate-tacl.sh"
py="$audit_work/tacl/venv/bin/python"
"$py" -m pip install --no-deps ortools==9.10.4067 rapidfuzz==3.9.7
export PYTHONPATH="$PWD/reproduction:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
evidence="$audit_work/evidence"
out="$audit_work/results"
mkdir -p "$evidence" "$out"
git clone --no-checkout https://github.com/j-luo93/NeuroDecipher.git "$audit_work/original19"
git -C "$audit_work/original19" checkout --detach 480bad2487820e3737fecfdd108214efa769e34b
```

## Ricostruzione

`restore_evidence.py` apre solo le risorse elencate nei due manifest e verifica gli SHA-256. La fase di preparazione estrae dal primo archivio soltanto train, dev e vocabolario. Del file storico MIT, la colonna delle risposte viene interpretata solo sulle 92 righe ammesse. Le tre liste e le etichette dev hanno digest attesi incorporati nello script. Per la lettura dei segni si usa solo il dizionario `linb2syl` del notebook originale.

```bash
"$py" "$audit_dir/restore_evidence.py" "$evidence"
"$py" "$audit_dir/prepare_dev.py" "$evidence"
"$py" reproduction/linear_b_long_10pct.py sample "$evidence" "$evidence/sample10"
"$py" reproduction/linear_b_long_10pct.py freeze \
  "$evidence/lag1-2650" "$evidence/sample10" 2650 "$evidence/milestone-2650"
"$py" "$audit_dir/controls.py" "$out/controls.json"
"$py" "$audit_dir/structural_test.py" "$evidence" "$out/structural.json"
"$py" "$audit_dir/reading_oracle.py" "$evidence" "$audit_work/original19" "$out/reading_oracle.json"
"$py" "$audit_dir/frozen_audit.py" "$evidence" "$out"
"$py" "$audit_dir/checkpoint_probe.py" "$evidence" "$out"
"$py" "$audit_dir/gradient_probe.py" "$evidence" "$out/gradients.json"
"$py" "$audit_dir/edge_probe.py" "$evidence" "$out/edge_probe.json"
"$py" "$audit_dir/comparators.py" "$evidence" "$out/comparisons.json"
"$py" -m pytest -q -p no:cacheprovider reproduction/mit2019 reproduction/frozen_flow/test_diagnostic.py
```

La suite eseguita nell’ambiente fissato ha dato **16 passed**. Include ripresa esatta con due e quattro thread, scoring di parola intera in training/inferenza, formula della loss e solver. Un ambiente con due sole patch non soddisfa il contratto `alignment_band`. Per alcune operazioni il logger di xib richiede una working directory dentro il repository Git. Il replay Lag1 2.650 ha manifest e digest separati, verificabili contro [la copia archiviata nell’audit](lag1_2650_manifest.json). Il replay e gli interventi su grafo e gradienti non aggiornano i pesi.

Per rigenerare le figure dai CSV appena calcolati, copiare lo script nella directory dei risultati ed eseguirlo con l’interprete grafico. L’audit ha esportato le quattro figure in PNG a 170 dpi con Python 3.12.16, Matplotlib 3.10.8 e pandas 2.2.3.

```bash
cp "$audit_dir/plot.py" "$out/plot.py"
python3 "$out/plot.py"
```

## Lettura delle tabelle

| File | Unità di osservazione |
|---|---|
| [artifacts.csv](artifacts.csv), [gothic_artifacts.csv](gothic_artifacts.csv) | Run, ID dell’artefatto, nome e SHA-256 dell’archivio scaricato. |
| [metrics.csv](metrics.csv) | Una riga per configurazione e update. I campi `lexicalK` e `expected_editK` sono conteggi su 92. `global1` conta gli assegnati corretti. |
| [frozen_analysis.csv](frozen_analysis.csv) | Uno snapshot ricalcolato da logits, assi, alias e predizioni. Le statistiche di rango e probabilità sono calcolate sulle 80 forme raggiungibili. |
| [decoder_cross.csv](decoder_cross.csv) | Ogni combinazione tra un checkpoint gap e uno dei cinque pesi di decisione. |
| [checkpoints.csv](checkpoints.csv), [phone_correspondences.csv](phone_correspondences.csv) | Stato del trainer e misure per singola corrispondenza fonema/segno. Il riferimento casuale esclude DELETE dagli esiti selezionabili e conserva la massa che il modello assegna a DELETE. |
| [training_logs.csv](training_logs.csv) | Update di training realmente presenti nei log dei checkpoint scaricati, con round, epoca, loss, NLL, penalità e norma del gradiente. |
| [controls.json](controls.json), [structural.json](structural.json), [reading_oracle.json](reading_oracle.json) | Fixture e controlli con informazioni fornite espressamente al componente da verificare. |
| [edge_probe.json](edge_probe.json), [gradients.json](gradients.json) | Interventi su due checkpoint veri a pesi congelati. |
| [comparisons.json](comparisons.json) | Metriche aggregate gotiche e quattro seed della precedente campagna Lineare B a train intero. |

I codici interni `w000`, `w025`, `D`, `w075`, `A` indicano i coefficienti gap 0, 0,25, 0,5, 0,75, 1. `lag1` usa la penalità posizionale a passo uno. La domanda del flusso finale dev è sempre 46. Per riesaminare le nuove run dopo il cutoff, salvare una seconda fotografia con un manifest distinto e conservarne l’ora.

## Estensione alla chiusura delle campagne

La fotografia delle 16:21 è riproducibile con i comandi precedenti. Per riprodurre anche i quattro stati successivi, il lettore seguente aggiunge dieci archivi delle campagne e i due archivi greci sintetici. Gli altri pilot sono consultati attraverso i soli riepiloghi aggregati dei job. Il loro archivio con le singole righe gotiche non serve. L’esecuzione richiede gli stessi due interpreti già descritti. Usare l’interprete grafico dotato di pandas e Matplotlib per l’ultimo comando.

```bash
"$py" "$audit_dir/restore_evidence.py" "$evidence" --closing
"$py" reproduction/linear_b_long_10pct.py freeze \
  "$evidence/lag1-2750" "$evidence/sample10" 2750 "$evidence/milestone-2750"
mkdir -p "$out/chiusura"
cp "$audit_dir/chiusura/nuovi_artefatti.csv" "$audit_dir/chiusura/pilot_archivi.csv" "$out/chiusura/"
"$py" "$audit_dir/snapshot_chiusura.py" "$evidence" "$audit_work/serie-complete" "$out/chiusura"
"$py" "$audit_dir/rileggi_pilot.py" "$out/chiusura/pilot_aggregati.json"
python3 "$audit_dir/plot.py" --source "$audit_work/serie-complete" --out "$out/chiusura"
```

Il controllo sul ripristino da cache verifica tutti i 204 archivi Lineare B dei due manifest e i due stati Lag1 usati per inferenza locale. Gli aggregati esterni sono riproducibili finché GitHub conserva i job log. Il caso `full` ancora in corso al cutoff dei pilot è escluso. I tre workflow delle campagne lunghe sono chiusi con esito `cancelled`. [Risultati di chiusura](CHIUSURA.md) · [162 valutazioni](chiusura/metriche_complete.csv)

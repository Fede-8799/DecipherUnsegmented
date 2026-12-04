# Punto di ripresa dell’audit di Lineare B

Base scientifica del branch `2be0400774eccab9832ab57cc6e3dee50d2ae786`. Prima fotografia salvata con `310888c943e46208300a15a2dae3a0ebdb5b9ce7`. Le tabelle, i controlli e le prime tre figure sono stati versionati con [e829863](https://github.com/Fede-8799/DecipherUnsegmented/commit/e8298633f055c732caf570bbcdc6348f3234ddf5). Il report finale aggiunge la matrice delle 40 corrispondenze. Inventario finale dei risultati pubblicati **4 dicembre 2026, 16:21 UTC**.

| Fase | Verifica completata | Evidenza o prossima azione |
|---|---|---|
| Fonti | ACL 2019, TACL 2021, release NeuroDecipher `480bad2`, release TACL `3cdd0f4`, xib `50dd1d4` e i tre workflow. | Confronto nel [report](README.md). |
| Integrità e dati | Identificate sorgenti dei checkpoint e SHA. Usati i 92 ID dev ammessi e le sole liste blind. | [Manifest Lineare B](artifacts.csv), [preparazione dev](prepare_dev.py). |
| Scorer | 13/13 sintetici, 80/80 dev raggiungibili con logits oracle e 46/46 con flow oracle. | [Controlli](controls.json), [tetti](structural.json). |
| Linguistica | 60/60 letture Unicode e MIT concordanti. L’oracle con letture note ottiene 86/88 Top 10. | [Risultati oracle](reading_oracle.json). |
| Scoring effettivo | 158 coppie configurazione/update, 37 matrici grezze, 129 × 5 decodifiche dei gap. | [Serie blind](metrics.csv), [matrici](frozen_analysis.csv), [decoder](decoder_cross.csv). |
| Addestramento | Verificati hash e identità di 27 stati, 2.250 update nei log e 40 coppie fonema/segno. Ricostruita localmente anche l’inferenza Lag1 2.650. | [Stati](checkpoints.csv), [manifest dell’inferenza](lag1_2650_manifest.json), [gradienti a pesi fissi](gradients.json). |
| Intervento sul grafo | Fixture CV 1/16 → 16/16 Top 1 con DELETE a −3. Su Gap 0,50 a 2.500 e Lag1 a 2.650 il solo cambio di grafo dà 1/92 Top 10 in entrambi, come il grafo addestrato. | [Ablazione](edge_probe.json). |
| Gotico | Riletti gli aggregati di cinque artefatti esistenti. | [Digest](gothic_artifacts.csv), [confronto](comparisons.json). |
| Ripresa | Per aggiornamenti successivi, mantenere questo cutoff, aggiungere solo nuovi ID e uno snapshot distinto. Per verificare il risultato MIT serve ricostruire la configurazione ACL originaria. | [Comandi](RIPRODUZIONE.md) e piano in fondo al [report](README.md). |

Il test finale resta sigillato. Tutti gli interventi diagnostici sono locali. Non sono stati avviati job.

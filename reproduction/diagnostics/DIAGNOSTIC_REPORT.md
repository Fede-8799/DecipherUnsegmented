# Lineare B · Diagnosi sperimentale

Branch di partenza `reproduction/linear-b-validation` al commit `dfcf9a9`.
Corpus lessicale NeuroDecipher 2019, SHA256
`0e8099cd9f02c36fc14599d9bc12836489816c0b1d17f471e723b98c978b10fa`.
Motore TACL `xib` al commit `50dd1d4133ad154d89f37c476ad7a4adff06e970`,
con ambiente Python 3.8.20 e PyTorch 1.13.1+cpu.

## Test 1 · Limite degli allineamenti

**Ipotesi.** La banda ±2 elimina una quota sostanziale degli abbinamenti
corretti prima che intervenga il punteggio del modello.

**Metodo.** Ricostruzione dello split con chiavi di uguaglianza opache per
raggruppare le forme greche condivise. Sono state rese disponibili allo
script diagnostico soltanto le associazioni di train e dev e il vocabolario
greco non abbinato, già previsto dal protocollo. Nessun file gold finale è
stato creato o aperto. Lunghezze misurate con le unità di `IpaSequence` sul
greco e con i segni atomici del `CharSet` ortografico sulla Lineare B.
La copertura strutturale richiede un segno noto, lunghezze 2–20 e un cammino
nella DP `one2two` del pilota. Il conteggio «sola banda» guarda soltanto la
differenza di lunghezza al termine della parola.

**Risultato.** La sola banda ±2 esclude 1.050/1.282 coppie (81,90%) su train
e dev e 117/132 (88,64%) su dev. Con tutti i vincoli strutturali, 661/827
forme (79,93%) restano senza alcun candidato corretto, comprese 80/92
(86,96%) su dev. Per 95/1.418 forme greche la lunghezza IPA differisce dal
numero di caratteri della grafia greca.

| Banda | Coppie che passano la sola banda, train + dev | Coppie raggiungibili, train + dev | Parole raggiungibili, train + dev | Parole raggiungibili, dev |
| --- | ---: | ---: | ---: | ---: |
| ±2 | 232/1.282 | 230/1.282 | 166/827 (20,07%) | 12/92 (13,04%) |
| ±3 | 567/1.282 | 564/1.282 | 395/827 (47,76%) | 38/92 (41,30%) |
| ±4 | 931/1.282 | 927/1.282 | 635/827 (76,78%) | 72/92 (78,26%) |
| ±5 | 1.168/1.282 | 1.164/1.282 | 773/827 (93,47%) | 88/92 (95,65%) |
| Illimitata | 1.282/1.282 | 1.278/1.282 | 825/827 (99,76%) | 91/92 (98,91%) |

Distribuzione di `unità IPA greche − segni Lineare B` su 1.282 coppie.
−2 → 1, −1 → 6, 0 → 11, +1 → 53, +2 → 161, +3 → 335,
+4 → 364, +5 → 237, +6 → 85, +7 → 16, +8 → 11, +9 → 2.
Dettaglio per split nel [JSON](test01_alignment_limits.json) e nel [log](test01_alignment_limits.log).

**Esito.** Ipotesi confermata sul piano strutturale. A ±2 il tetto
teorico su dev è 12/92 per qualsiasi Top-k su parola intera.

**Limiti.** Questo è un tetto di raggiungibilità con quella
rappresentazione. Il punteggio appreso e la decisione del decoder
richiedono verifiche separate. Una forma di train eccede i limiti di
lunghezza ammessi e una forma dev contiene un segno assente dal train.

**Esperimento successivo.** Confrontare l'implementazione nativa della DP
con costi e percorsi sintetici calcolati indipendentemente.

Riproduzione da root con l'ambiente generato da
`reproduction/install_tacl.sh` attivo e `PYTHONPATH` esteso con
`$PWD/reproduction`.

```bash
python reproduction/diagnostics/benchmark_inputs.py corpus.cog /tmp/lb-train-dev.json
python reproduction/diagnostics/test01_alignment_limits.py /tmp/lb-train-dev.json /tmp/lb-test01.json
```

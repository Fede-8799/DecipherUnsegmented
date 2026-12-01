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
richiedono verifiche separate. Una forma di train è fuori dai limiti di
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

## Test 2 · Correttezza della DP nativa

**Ipotesi.** La ricorrenza originale produce costi errati anche quando
la transizione che dovrebbe spiegare la corrispondenza è consentita.

**Metodo.** Esecuzione di `ExtractModelV2._get_matches` e `_update_fs`
direttamente dal checkout upstream senza patch. Tredici casi fissano costi
a mano per identità, sostituzione, inserimenti, cancellazioni, compressione
sillabica ed espansione. Due oracoli indipendenti enumerano i cammini per
il minimo duro e applicano la media locale pesata con `exp(−costo)` per
la modalità softmin effettivamente attiva nel pilota.

**Risultato.** 294 celle controllate, errore assoluto massimo sulle celle
raggiungibili 0,000001405. Le celle senza stato restituiscono esattamente la
sentinella 9999,9 rappresentabile in float32 (9999,900390625).
Nel caso alfabetico inserimento e cancellazione costano 3 ciascuno.
Due unità greche verso un segno costano 2,5 tramite sostituzione e
cancellazione. Una unità greca verso due segni costa 1 tramite
sostituzione seguita da inserimento. Invertire l'ordine favorevole nel
caso sintetico porta il minimo a 24. Tre segni contro sei unità greche
restituiscono la sentinella per la banda ±2.
[JSON](test02_native_dp.json) e [log](test02_native_dp.log).

**Esito.** Ipotesi falsificata per i casi controllati. La banda, l'ordine
dell'inserimento combinato e l'assenza di una transizione che consumi due
unità greche per un segno sono proprietà della ricorrenza. Il softmin
nativo è una media locale di costi con pesi softmax sui loro opposti.

**Limiti.** Costi forniti direttamente e fixture singole. Il confronto
non verifica la stima dei costi neurali, il raggruppamento di input
eterogenei in batch o la logica CTC del decoder.

**Esperimento successivo.** Confrontare sul dev la selezione nativa e il
ranking a parola intera del run GitHub Actions esistente.

Con l'ambiente TACL attivo, anteporre la directory
`upstream/xib` dell'installazione a `PYTHONPATH` ed eseguire
`python reproduction/diagnostics/test02_native_dp.py /tmp/lb-test02.json`.

## Test 3 · Filtro di estrazione al passo 500

**Ipotesi.** Il decoder scarta parole intere con almeno un candidato
corretto raggiungibile. Forzare la valutazione della parola intera può
rivelare quanto resta attribuibile al ranking.

**Metodo.** Analisi dell'[artefatto](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46706891147/artifacts/15520400395)
del [run riuscito](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46706891147).
Verificati SHA256 dell'archivio, commit e passo del checkpoint sorgente e
hash del corpus, del vocabolario e delle etichette train/dev contro il
manifest originale. Ricalcolo indipendente dei ranking sulle 92 forme dev,
a partire dai punteggi ordinati esportati dal workflow. L'inferenza
originale è stata riutilizzata.

**Risultato.** Il decoder nativo estrae 7/92 parole intere. Esclude tutte
le 12 parole con un candidato corretto raggiungibile, pari a 15 coppie
corrette. Le 12 parole e le 15 coppie coincidono con i valori del Test 1.

| Metrica su 92 parole dev | Decoder nativo | Parola intera forzata | Attesa casuale tra i candidati raggiungibili |
| --- | ---: | ---: | ---: |
| Top 1 | 0 | 1 (1,09%) | 0,12% |
| Top 5 | 0 | 1 (1,09%) | 0,57% |
| Top 10 | 0 | 1 (1,09%) | 1,13% |
| Top 50 | — | 5 (5,43%) | 5,12% |
| Top 100 | — | 8 (8,70%) | 8,65% |

La baseline forzata campiona senza ripetizione tra i candidati raggiungibili
di ogni parola e assegna zero ai casi senza un candidato corretto. Tra le 12
parole raggiungibili, 11 hanno il primo candidato corretto oltre il decimo posto.
[JSON](test03_extraction_audit.json) e [log](test03_extraction_audit.log).

**Esito.** Esclusione confermata. Escludendo la decisione del decoder si
recupera un solo risultato corretto in Top 10. Il ranking resta debole
sul checkpoint analizzato.

**Limiti.** La parola intera forzata è una misura diagnostica sul dev a
500 step con vocabolario chiuso, banda originale e ordine lessicale
deterministico per gli omofoni. La baseline descrive l'ordine casuale
possibile e non dimostra significatività statistica.

**Esperimento successivo.** Misurare la penalità biunivoca su matrici con
cardinalità e direzioni controllate.

Ripetere l'audit da root con `PYTHONPATH=reproduction`, passando allo script
`test03_extraction_audit.py` lo ZIP del run, il JSON train/dev preparato
per il Test 1, il JSON dei risultati del Test 1 e il percorso di output.

## Test 4 · Regolarizzazione biunivoca

**Ipotesi.** Il termine biunivoco penalizza relazioni sillabiche utili
quando concentrano la massa su pochi segni o ne lasciano altri scoperti.

**Metodo.** Invocato l'`ExtractAnalyzer` originale su 11 matrici sintetiche.
Nella configurazione del pilota, le righe rappresentano le unità IPA greche,
le colonne i segni Lineare B, compresa la colonna riservata `<DELETE>`.
Per somme di colonna `s_j`, il termine `square` è la somma dei quadrati
di `s_j − 1`. La derivata rispetto a ogni cella della colonna è
`2(s_j − 1)`. Il trainer divide per il numero di segni sorgente del
batch e moltiplica il termine per 100.

| Matrice | Somme di colonna | Penalità grezza |
| --- | --- | ---: |
| Uno a uno, identità o permutazione | 1, 1 | 0 |
| Uno a due, distribuzione 50/50 | 0,5, 0,5 | 0,50 |
| Uno a due, distribuzione 90/10 | 0,9, 0,1 | 0,82 |
| Due a uno | 2 | 1 |
| Due a uno con una colonna inutilizzata | 2, 0 | 2 |
| Relazioni multiple bilanciate | 1, 1, 1 | 0 |
| Matrice uniforme 2×2 | 1, 1 | 0 |

**Risultato.** Valori e gradienti coincidono con la formula in 11 casi
su 11. Per una matrice con `m` righe normalizzate e `n` colonne,
la massa totale è `m`. Per Cauchy–Schwarz la penalità minima è
`(m − n)²/n`, raggiunta quando ogni colonna ha massa `m/n`. La piccola
costante aggiunta dal modello a ciascuna cella sposta la massa totale
di `mn × 10⁻⁸`.
[JSON](test04_bijective_regularizer.json) e [log](test04_bijective_regularizer.log).

**Esito.** Confermata la penalizzazione degli sbilanciamenti locali.
Falsificata l'ipotesi più forte secondo cui la funzione penalizza tutte
le relazioni multiple. Penalizza masse di colonna lontane da 1 e può
premiare la diffusione senza migliorare alcuna associazione linguistica.

**Limiti.** Le matrici sono sintetiche. Il test isola il termine quadratico
e lascia indeterminata la sua responsabilità nello score a 500 step.

**Esperimento successivo.** Verificare le unità, gli ID e le collisioni
fonetiche effettivamente prodotti dall'adattatore.

Con l'ambiente TACL attivo, anteporre la directory `upstream/xib`
dell'installazione a `PYTHONPATH` ed eseguire
`python reproduction/diagnostics/test04_bijective_regularizer.py /tmp/lb-test04.json`.

## Test 5 · Rappresentazione del corpus

**Ipotesi.** Errori negli ID, segni sconosciuti, omofonie introdotte
dall'adattatore o perdita di contrasti fonetici possono limitare il pilota.

**Metodo.** Inizializzazione dell'adattatore originale e del vocabolario
del motore con input ciechi. Verifica di andata e ritorno degli ID con il
`CharSet` e `AlignedTextBatch` nativi, verifica che i casi non supportati
si arrestino prima dell'inferenza e confronto delle sequenze greche su tre
livelli. Grafia, unità IPA e vettori realmente usati dal modello.
Sono stati consultati la preparazione upstream del benchmark e testi
di riferimento per distinguere una trascrizione approssimata da un
inventario fonologico miceneo.

**Risultato.**

- **ID sorgente.** Tutte le 735 forme di train conservano la sequenza
  ortografica. Tutte le 91 forme dev supportate si ricostruiscono
  esattamente dagli ID. I 69 segni del train hanno ID distinti da
  `<DELETE>` (ID 0). Il segno `𐁅` manca dal train e causa l'astensione
  per una forma dev. Anche i due controlli di lunghezza inammissibile
  si arrestano prima del forward.
- **IPA e omofoni.** 1.418 forme greche diventano 1.416 ID di riferimento.
  Tutte le grafie restano recuperabili. Le due collisioni sono
  `ε/η` e `ο/ω`. Nessuna forma dev ha una grafia concorrente non gold
  sotto lo stesso ID IPA. Il segmentatore non aggiunge collisioni rispetto
  alla mappa greca dell'adattatore. Conta ciascuna aspirata come un'unità
  e divide `ξ`, `ψ` e `ζ` in due unità.
- **Contrasti persi.** Nel modello in modalità valutazione i vettori di
  `k/kʰ`, `p/pʰ` e `t/tʰ` sono identici. La pipeline di feature del
  pilota conserva i tre contrasti negli ID IPA ma non nei vettori. Ciò
  non aggiunge collisioni tra forme intere in questo vocabolario.
- **Adeguatezza storica.** La mappa neutralizza la quantità vocalica e,
  per `ε/η` e `ο/ω`, ogni eventuale contrasto di timbro. La presenza
  delle aspirate è coerente con il miceneo, mentre `ζ → [zd]` è una
  scelta di trascrizione la cui pertinenza dipende dalla fase linguistica.
  Il benchmark upstream ha già rimosso segni diacritici. L'adattatore
  interpreta anche `f`, `h` e `y` rispettivamente come `[w]`,
  `[h]` e `[y]`. La provenienza precisa del marcatore `y` nelle
  due forme interessate resta da verificare.
  [Preparazione upstream](https://github.com/j-luo93/NeuroDecipher/blob/480bad2487820e3737fecfdd108214efa769e34b/notebooks/Linear_b_simplified.ipynb),
  [Van Beek, Greek](https://doi.org/10.1017/9781108758666.011),
  [Cambridge Grammar of Classical Greek, §1.18–19](https://assets.cambridge.org/97805211/98608/excerpt/9780521198608_excerpt.pdf)
  e [Miller, §5.1](https://dinitrandu.com/wp-content/uploads/2018/12/296021624-Ancient-Greek-Dialects-and-Early-Authors.pdf#page=70).

Le dimensioni reali del termine biunivoco sono 24 × 70, inclusi gli ID
riservati. Il limite inferiore grezzo del Test 4 è quindi circa 30,23 per
questa geometria, prima della normalizzazione per il batch.

**Esito.** Ipotesi degli errori negli ID indebolita. Perdita dei contrasti
fonetici confermata. Le due collisioni IPA e il singolo segno sconosciuto
hanno un impatto diretto limitato sul dev. L'effetto delle feature sul
ranking rimane indeterminato.
[JSON](test05_corpus_representation.json) e [log](test05_corpus_representation.log).

**Limiti.** Il controllo è condotto sull’adattatore con configurazione FinalPgm
inizializzato senza checkpoint. L'uguaglianza dei vettori per le
aspirate segue dalle feature selezionate, che sono identiche per le
tre coppie. Questo controllo non ricostruisce la pronuncia parola per
parola.

**Esperimento successivo.** Verificare se la funzione obiettivo può
migliorare mentre le associazioni supervisionate peggiorano o restano
al livello casuale.

Con l'ambiente TACL attivo, estendere `PYTHONPATH` con il percorso
assoluto di `reproduction`. Dal checkout TACL, eseguire
`test05_corpus_representation.py` con il JSON degli input del Test 1
e il percorso di output.

## Test 6 · Funzione obiettivo

**Ipotesi.** Una diminuzione della loss del pilota implica che il modello
migliori il ranking delle corrispondenze corrette.

**Metodo.** Un input di due segni, una sola parola intera ammissibile e
due candidati, di cui uno corretto per costruzione. I punteggi di matching
e le matrici 2 × 2 sono fissati per isolare il comportamento del CTC,
dell'analizzatore e del trainer originali. La probabilità nativa per un
segno non abbinato usa i 70 ID sorgente del pilota. La selezione dello
span e la scelta del candidato usano la modalità `old`. L'ottimizzatore
è sostituito con uno stub e il test controlla l'identità dei parametri
prima e dopo. La configurazione `FinalPgm`, confermata dal log del run
46706891147, imposta `main_loss_hyper=0`. Il trainer combina la penalità
a barriera sulle estrazioni, il termine sulle probabilità degli span e
la regolarizzazione biunivoca.

| Caso sintetico | Loss nativa | Posizione corretta | Top 1 nativo |
| --- | ---: | ---: | ---: |
| Candidato corretto preferito, matrice bilanciata | −60,9223 | 1 | Sì |
| Candidati scambiati, matrice bilanciata | −60,9223 | 2 | No |
| Candidato errato ancora più favorito | −69,7241 | 2 | No |
| Candidato corretto preferito, matrice sbilanciata | −11,9223 | 1 | Sì |

**Risultato.** Il CTC seleziona la parola intera in tutti e quattro i
controlli. Scambiare due candidati mantiene la loss identica e inverte
il Top 1. Aumentare la fiducia nella risposta sbagliata porta la loss
da −60,9223 a −69,7241 e il candidato corretto dal primo al secondo
posto. Anche redistribuire la massa tra colonne può ridurre la loss
indipendentemente dall'identità del candidato preferito.
[JSON](test06_objective.json) e [log](test06_objective.log).

**Esito.** Implicazione falsificata. Questa loss può premiare sicurezza
e bilanciamento senza garantire un progresso linguistico.

**Limiti.** Punteggi e matrici prescritti. Questo controesempio passa
attraverso il loss e il decoder nativi e non identifica quale termine
abbia causato il malfunzionamento del checkpoint reale.

**Esperimento successivo.** Sullo stesso checkpoint congelato, variare
solo la banda in inferenza (±2, ±4, ±5). Misurare separatamente la
raggiungibilità, il ranking a parola intera e il risultato del decoder
sul dev, confrontando il ranking con la baseline condizionata ai
candidati raggiungibili. Questo confronto isola il guadagno immediato
di copertura prima di qualsiasi nuovo addestramento.

Con l'ambiente TACL attivo, anteporre la directory `upstream/xib`
dell'installazione a `PYTHONPATH` ed eseguire
`python reproduction/diagnostics/test06_objective.py /tmp/lb-test06.json`.

## Conclusione

Nel dev dello step 500 si osservano tre effetti distinti. La banda
lascia un candidato corretto raggiungibile per 12 parole su 92. Il
decoder scarta tutte e 12. Il ranking forzato porta un solo candidato
corretto in Top 10. Anche la rappresentazione perde alcuni contrasti
fonetici e la loss può scendere in presenza di un errore di ranking.
Questi ultimi due effetti sono verificati in isolamento. La loro
incidenza sul checkpoint rimane da misurare.

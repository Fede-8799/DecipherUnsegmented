# Confronto cieco sulla Lineare B a pesi congelati

Il confronto usa i dodici checkpoint a 50 aggiornamenti della campagna [46772130483](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46772130483) e la revisione di training `079f158`. Le varianti sono TACL, Lag1 e Lag2. I quattro semi sono 74823–74826. Il test finale resta sigillato. Il ranking archiviato rimane disponibile per ciascuna replica.

## Ingressi e unità

Le 735 forme di training, le 92 forme dev e il vocabolario greco sono ricostruiti dai soli input non appaiati presenti nel checkpoint Lag1 74825 e dalle chiavi dei ranking ciechi già pubblicati. I tre SHA-256 sono fissati in `protocol.py`. Durante la ripresa, lo stato del modello, Adam, flusso, campionatore e generatori casuali è ripristinato dal trainer originale. Ogni job avanza al massimo di dieci aggiornamenti. Per i due job ancora attivi la ripresa attende uno stato terminale verificato del job originale. Un checkpoint con ranking finale verificato passa direttamente alla diagnosi.

## Predizioni preregistrate

1. Si ripete l'inferenza in modalità valutazione e si esportano i punteggi lessicali a parola intera, prima di troncare la lista. Si registrano l'ordine del vocabolario IPA, le grafie greche associate, i punteggi grezzi e i confronti con le liste archiviate. Un segno sconosciuto o uno span inammissibile produce un'astensione in tutti i metodi.
2. Per ciascuna riga ammissibile si normalizzano i logit su tutto il supporto IPA finito in float64. Per un candidato di unità IPA `y`, il costo è la somma su tutte le forme `z` di `q(z|x) × Levenshtein(z,y) / (1 + min(len(z),len(y)))`. L'ordinamento locale usa i costi continui. Il rango lessicale usa i logit in ordine decrescente. Le parità conservano l'ordine IPA e gli alias originali.
3. Sulla stessa matrice si esegue il solver integrato con capacità unitarie e domanda **46**, intero più vicino a `92 × 368 / 735`. La quantizzazione, l'unione globale delle cinque colonne migliori per riga e la gestione della fattibilità vengono dalla funzione già usata nel training. Il seme del solver coincide con il seme della replica. Il limite sul numero di colonne del solver interviene dopo il calcolo della distanza attesa su tutto il supporto. Ogni assegnazione globale ha un solo tipo IPA. Si conservano tutti i suoi alias.

Questa è un'inferenza congiunta sulle forme dev con pesi fissi. Il flusso di training ha un altro asse sorgente. L'algoritmo 1 del 2019 restituisce il flusso con decadimento sul vocabolario dell'esperimento. La nuova assegnazione dev è un singolo matching senza decadimento. Il modello 2021 fornisce probabilità lessicali su un vocabolario chiuso, mentre il generatore 2019 assegna probabilità a sequenze di caratteri. Questi scarti impediscono di interpretare la prova come replica diretta della percentuale pubblicata su Linear B/names. Riferimenti [Luo et al. 2019](https://aclanthology.org/P19-1303/), [Luo et al. 2021](https://aclanthology.org/2021.tacl-1.5/) e [audit dei sorgenti](../MIT2019_LINEAR_B.md).

## Valutazione

La fase di scoring richiede dodici bundle con identità distinte e SHA-256 validi. Soltanto dopo questa verifica ricostruisce il dev già fissato. Per i due ranking completi si contano A@1/5/10 e MRR@10 su tutte le 92 forme, insieme all'attesa casuale sull'insieme di grafie raggiungibili. Per il matching globale si contano i successi su 92 e sulle stesse 46 righe selezionate. Per queste 46 si riportano anche i risultati lessicali, le scelte locali a distanza attesa e il minimo locale sul costo quantizzato. Il primo alias è la previsione ortografica Top 1 per ogni metodo. I successi sull'intero gruppo IPA sono riportati a parte. Non si costruiscono un Top 5 o un Top 10 dal matching sparso.

Un cambio di scelta a parità di costo quantizzato va distinto dal pagamento di un costo maggiore per rispettare la capacità globale. L'ordine in coda può differire fra CPU. Il replay verifica l'insieme di candidati e misura esplicitamente l'accordo Top 10, l'accordo sui ranking completi e quello sul decoder nativo. I tre metodi condividono i logit estratti nella stessa esecuzione. Non si selezionano iperparametri o semi dai risultati del dev.

## Prova locale a etichette chiuse

Le verifiche sui cinque checkpoint già completi sono registrate in [blind-pilot.json](blind-pilot.json). Il seed Lag1 74825 riproduce integralmente tutte le liste. Per i quattro controlli TACL ogni Top 10 e ogni lista nativa coincide con l'archivio. Tre controlli presentano differenze oltre il decimo posto. Il fascicolo del workflow include per ciascuna replica anche la matrice grezza e tutte le predizioni. La copertura e la diversità di scelta si possono misurare prima di conoscere la correttezza.

## Riscontro indipendente sui runner e sensibilità alle parità

Nel [run 46861691124](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46861691124) i primi cinque bundle sono stati ricalcolati sui runner, scaricati e verificati con i digest GitHub. In tutti e cinque i casi coincidono con il replay locale i Top 10 lessicali e per distanza attesa di tutte le 92 righe, inclusa l'astensione. Per Lag1 e tre dei quattro TACL coincidono anche tutte le assegnazioni e le astensioni del flusso. Le misure sotto sono calcolate sulle predizioni cieche pubblicate.

| Variante e seme | Cambi del primo candidato con la distanza attesa, su 91 | Assegnazioni globali fuori dalla Top 10 lessicale, su 46 | Peggior rango lessicale scelto | Peggior rango per distanza attesa scelto |
| --- | ---: | ---: | ---: | ---: |
| Lag1 74825 | 83 | 23 | 223 | 7 |
| TACL 74823 | 47 | 13 | 54 | 8 |
| TACL 74824 | 43 | 10 | 54 | 9 |
| TACL 74825 | 51 | 11 | 55 | 9 |
| TACL 74826 | 41 | 11 | 39 | 7 |

**TACL 74824.** I due replay hanno lo stesso hash del checkpoint e gli stessi assi. Su 128.799 archi raggiungibili lo scarto massimo del costo continuo è inferiore a 0,00000077. Tre costi attraversano una soglia di quantizzazione. Su un solo arco la variazione da 0,6599999487 a 0,6600001875 cambia il costo intero da 65 a 66 e riduce l'unione dei candidati da 87 a 86. Sostituire quella sola cella nella matrice locale riproduce esattamente il matching del runner. La sostituzione inversa riproduce esattamente il matching locale. La colonna interessata non riceve flusso in nessuno dei due casi.

I due matching condividono 39 delle 46 coppie. Cambia l'uscita su 8 delle 92 parole, incluse due transizioni fra assegnazione e astensione. Entrambe le soluzioni sono ammissibili in entrambi i grafi e hanno costo intero totale 2389 su entrambe le matrici. Questo isola una scelta fra ottimi multipli, amplificata dalla costruzione del grafo. Non misura la correttezza linguistica delle coppie. La valutazione preregistrata usa il bundle del runner per ogni seme.

Il [riscontro numerico](tacl-74824-sensitivity.json) conserva hash, costi continui e controprove. Il [grafo di riproduzione](tacl-74824-quantized.csv) conserva i costi interi sulle colonne appartenenti all'unione dei due grafi. La prima riga contiene gli ID originali delle colonne, le successive seguono l'ordine delle sorgenti ammissibili e −1 indica un arco irraggiungibile. Il test indipendente ricostruisce entrambi i matching dal solo grafo e verifica gli hash di tutte le coppie.

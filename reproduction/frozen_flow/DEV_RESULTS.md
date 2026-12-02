# Lineare B · Esito delle dodici repliche a 50 aggiornamenti

Il 2 dicembre 2026 alle 16:16 GMT si è concluso lo scoring del dev. I dodici checkpoint sono distinti. Le predizioni di tutti i semi erano già congelate all'apertura delle etichette. Il ricalcolo offline ha riprodotto byte per byte il registro dei congelamenti, i dodici risultati del confronto e i dodici risultati del valutatore storico. Il test finale resta sigillato. [Run e job](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46861691124) · [Archivio ufficiale dei punteggi](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46861691124/artifacts/15630952092) · [Protocollo preregistrato](PROTOCOL.md)

## Risultati preregistrati

Le tre varianti classificano le stesse 92 parole in ciascuno dei quattro semi 74823–74826. Per 91 parole esiste almeno un cognato accettato nel supporto del ranking a parola intera. La precisione del flusso riguarda le 46 parole che il solver assegna per replica. Una singola grafia greca basta per un successo se è fra le risposte accettate per quella parola. Le colonne Top 1, 5 e 10 riportano successi cumulativi. Le quattro ripetizioni danno 368 osservazioni parola–seme e 184 assegnazioni per variante.

| Variante | Lessicale Top 1 / 5 / 10 su 368 | Distanza attesa Top 1 / 5 / 10 su 368 | MRR@10 lessicale / distanza | Flusso Top 1 su 184 | Distanza locale Top 1 sulle stesse 184 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TACL 2021 | 2 / 4 / 6 | 2 / 4 / 4 | 0,00891 / 0,00770 | 0 | 0 |
| Integrato Lag1 | 1 / 2 / 5 | 1 / 1 / 2 | 0,00521 / 0,00299 | 0 | 1 |
| Integrato Lag2 | 2 / 5 / 12 | 2 / 2 / 4 | 0,01066 / 0,00623 | 2 | 2 |

| Variante | Seme | Lessicale Top 1 / 5 / 10 su 92 | Distanza attesa Top 1 / 5 / 10 su 92 | Flusso Top 1 su 46 |
| --- | ---: | ---: | ---: | ---: |
| TACL | 74823 | 1 / 1 / 2 | 1 / 1 / 1 | 0 |
| TACL | 74824 | 1 / 1 / 1 | 1 / 1 / 1 | 0 |
| TACL | 74825 | 0 / 1 / 2 | 0 / 0 / 1 | 0 |
| TACL | 74826 | 0 / 1 / 1 | 0 / 0 / 1 | 0 |
| Lag1 | 74823 | 0 / 0 / 0 | 0 / 0 / 0 | 0 |
| Lag1 | 74824 | 0 / 0 / 0 | 0 / 0 / 1 | 0 |
| Lag1 | 74825 | 0 / 1 / 1 | 1 / 1 / 1 | 0 |
| Lag1 | 74826 | 1 / 1 / 4 | 0 / 0 / 0 | 0 |
| Lag2 | 74823 | 1 / 3 / 7 | 1 / 1 / 3 | 1 |
| Lag2 | 74824 | 0 / 0 / 1 | 0 / 0 / 0 | 0 |
| Lag2 | 74825 | 1 / 2 / 3 | 1 / 1 / 1 | 1 |
| Lag2 | 74826 | 0 / 0 / 1 | 0 / 0 / 0 | 0 |

I due successi del flusso Lag2 riguardano due parole diverse. Entrambe avevano già la grafia corretta al primo posto per distanza attesa. Su Lag1 il solver perde una risposta corretta del minimo locale al seme 74825. Sulle 552 assegnazioni delle tre varianti il passaggio dal minimo locale al flusso conserva due successi, ne perde uno e ne introduce zero. Il confronto con il minimo locale quantizzato dà gli stessi conteggi. Confrontando invece il flusso con la scelta lessicale sulle stesse righe Lag2, una risposta corretta è comune, una si perde e una si guadagna. Accettare tutti gli alias del tipo IPA assegnato dà gli stessi successi del primo alias in ogni replica.

Tutti e dodici i solver dev hanno soddisfatto la domanda di 46 con capacità unitaria, utilizzando l'unione dei candidati prevista dal protocollo. Le unioni contenevano da 86 a 208 colonne e in ciascun caso erano sufficienti. In modalità di segmentazione nativa il controllo TACL accetta rispettivamente 1, 1, 0 e 1 parole intere. Le otto repliche integrate ne accettano zero. I Top 1, 5 e 10 del decoder nativo danno zero successi in tutte le repliche. Il ranking a parola intera permette di verificare quali cognati il modello sappia proporre anche quando il decoder si astiene.

Il controllo di sensibilità su TACL 74824 aveva congelato due matching di costo 2389, con 39 coppie comuni su 46. Dopo lo scoring abbiamo ricostruito entrambi dal grafo pubblicato, verificato gli hash delle coppie e ricondotto le colonne IPA alle grafie del bundle. Entrambi ottengono **0/46**, anche accettando tutti gli alias. Su questo checkpoint la scelta fra i due ottimi cambia le predizioni e lascia invariato il conteggio dei successi. [Grafo e hash fissati prima dello scoring](tacl-74824-sensitivity.json)

## Dove si perde il segnale

In Lag2 il punteggio lessicale colloca un cognato nella Top 10 in **12 osservazioni su 368**, corrispondenti a **11 parole distinte**. Il riordinamento per distanza attesa conserva 3 di quei successi, ne perde 9 e ne introduce 1. Il saldo è 4 su 368. Fra i quattro semi i successi lessicali sono 7, 1, 3 e 1. La flessione precede il vincolo globale ed è misurata a parità di pesi e di candidati. Individua una perdita nella decisione a vocabolario chiuso al passo 50. Rimane aperta la causa del debole ordinamento lessicale iniziale.

L'ordine uniforme delle grafie raggiungibili, controllo preregistrato, produrrebbe in media 3,69 successi Top 10 su 368 per variante. Abbiamo aggiunto un confronto esplorativo che mantiene le liste previste e permuta gli insiemi delle risposte fra le 91 parole ammissibili dello stesso numero di segni. Per ogni lista si conta in quale frazione delle permutazioni potrebbe contenere una risposta corretta. Sommando tali frazioni si ottiene l'attesa esatta. Una classe di una sola parola conserva necessariamente la propria etichetta. Le quattro repliche riutilizzano lo stesso dev. Le attese descrivono due diversi riferimenti casuali e non attribuiscono significatività statistica alla differenza.

| Variante | Top 10 lessicale osservata / attesa a lunghezza fissa | Top 10 distanza osservata / attesa | Flusso Top 1 osservato / atteso |
| --- | ---: | ---: | ---: |
| TACL | 6 / 4,07 | 4 / 4,27 | 0 / 0,27 |
| Lag1 | 5 / 4,05 | 2 / 3,02 | 0 / 0,12 |
| Lag2 | 12 / 7,17 | 4 / 4,48 | 2 / 1,19 |

I quattro checkpoint Lag2 permettono ora anche di chiudere il controllo cieco della stabilità fra quarto e quinto round. Fra le parole assegnate in entrambi i round Lag2 conserva 94 coppie su 942 osservazioni (9,98%), Lag1 11 su 804 (1,37%). Per l'ultima replica Lag2 sono 16 su 231. Il solver cambia domanda da 296 a 368 fra i due round. La maggiore persistenza osservata in Lag2 convive con la bassa precisione sul dev. [Metodo di ricostruzione del flusso](INTERIM_AGREEMENT.md)

Il modello del 2019 genera sequenze con una LSTM e restituisce un flusso sul lessico dell'esperimento. Qui il motore 2021 attribuisce punteggi a un vocabolario greco chiuso e il solver ricava una nuova assegnazione sul dev. I risultati riguardano questa integrazione e questo budget. Il confronto con il 2019 richiede il suo generatore, la sua direzione di probabilità e lo stesso protocollo lessicale. [Audit tecnico e matematico](../MIT2019_LINEAR_B.md)

## Riproduzione

L'archivio ufficiale dei punteggi ha SHA-256 `c30fec0816d5541ff69177e4d39861ba51b5cb76cfb488b517d37e493e8e61fb`. I comandi presuppongono i dodici bundle `frozen-*` espansi e la partizione dev prodotta dal passo di scoring del workflow. Il controllo sul dev opera dopo la verifica dei congelamenti. Il test sintetico del riferimento a lunghezza fissa enumera tutte le permutazioni di un piccolo gruppo con alias e astensioni.

```bash
export PYTHONPATH=reproduction
python reproduction/frozen_flow/score.py "$ARTIFACT_ROOT" --out "$RESULTS"
python reproduction/frozen_flow/score.py "$ARTIFACT_ROOT" --dev "$DEV_LABELS" --out "$RESULTS"
python reproduction/frozen_flow/dev_overlap.py "$ARTIFACT_ROOT" "$DEV_LABELS" "$RESULTS/overlap.json"
python -m unittest discover -s reproduction/frozen_flow -p test_dev_overlap.py
```

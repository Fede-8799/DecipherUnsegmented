# Lineare B · Stabilità delle corrispondenze a 50 aggiornamenti

Il 2 dicembre 2026 alle 15:50 GMT erano congelate undici repliche su dodici. Tutte e quattro le repliche Lag1, tutte e quattro le TACL e tre Lag2 disponevano di predizioni per le stesse 92 parole dev. In ogni replica il ranking a parola intera produce candidati per 91 parole e il flusso ne assegna 46. I dati di questo rapporto sono ciechi. L'accuratezza richiede lo scoring previsto dopo il dodicesimo congelamento, Lag2 74826. [Run GitHub](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46861691124) · [Protocollo](PROTOCOL.md)

## Persistenza durante il training

Fra il quarto e il quinto round aumentano le assegnazioni richieste da 296 a 368, entrambe basate sulla distanza attesa. Il trainer reinizializza i parametri fra i round e conserva il flusso con momentum. Per ciascuna parola in Lineare B assegnata in entrambi i round si verifica se il solver sceglie lo stesso tipo IPA greco. La tabella descrive le due decisioni binarie del solver prima dell'aggiornamento con momentum.

| Variante | Seme | Parole assegnate in entrambi i round | Abbinamenti identici | Colonne greche aggiunte al round 5, su 368 |
| --- | ---: | ---: | ---: | ---: |
| Lag1 | 74823 | 202 | 4 | 47 |
| Lag1 | 74824 | 176 | 0 | 85 |
| Lag1 | 74825 | 204 | 2 | 75 |
| Lag1 | 74826 | 222 | 5 | 177 |
| Lag2 | 74823 | 249 | 33 | 0 |
| Lag2 | 74824 | 226 | 5 | 128 |
| Lag2 | 74825 | 236 | 40 | 0 |

Nei quattro Lag1 la stessa forma greca ricompare **11 volte su 804** osservazioni parola–replica, pari all'1,37%. Considerando i tre semi con entrambe le varianti, Lag1 conserva 6 abbinamenti su 582 osservazioni (1,03%) e Lag2 ne conserva 78 su 711 (10,97%). Lag2 conserva una quota maggiore in ciascuno dei tre confronti. L'ampiezza della differenza varia fra i semi. Le parole che ricevono un'assegnazione possono cambiare fra varianti. Il confronto riguarda una fase con domanda crescente e reset periodico. Per attribuire le differenze a uno specifico meccanismo occorre un confronto controllato.

Quando l'unione dei cinque candidati migliori per parola contiene meno colonne della domanda, il solver estrae a sorte le colonne mancanti. Con 368 colonne disponibili, domanda 368 e capacità unitaria, ogni colonna aggiunta deve ricevere un abbinamento. Nelle sette repliche integrate della tabella il solver ha trovato una soluzione sul grafo così costruito. Nel Lag1 74826 le 177 aggiunte rappresentano il 48,1% delle colonne usate nell'ultimo round. Nei Lag1 74824, 74825 e 74826 i primi quattro round hanno richiesto zero aggiunte. Solo i flussi dei round precedenti entrano negli aggiornamenti successivi dei pesi. Negli undici matching dev da 46 assegnazioni il numero di colonne aggiunte è zero. [Costruzione del grafo e capacità](https://github.com/Fede-8799/DecipherUnsegmented/blob/ba33d1f143d981d0061dff9517d7f0c16b0e1ae7/reproduction/mit2019/flow.py#L65-L102)

## Concordanza sulle parole dev

Si conta una coppia quando la stessa parola in Lineare B riceve la stessa prima grafia greca nel protocollo congelato. Un'astensione comune non vale come concordanza. Nel confronto fra Lag1 e Lag2 allo stesso seme si osserva quanto segue.

| Seme | Stessa prima scelta lessicale su 91 | Stessa prima scelta per distanza attesa su 91 | Parole assegnate da entrambi | Coppie identiche nel flusso |
| --- | ---: | ---: | ---: | ---: |
| 74823 | 11 | 14 | 31 | 4 |
| 74824 | 1 | 1 | 21 | 0 |
| 74825 | 0 | 2 | 29 | 1 |

Nelle quattro repliche Lag1 si osservano 184 assegnazioni dev. **178 coppie compaiono una volta e 3 coppie due volte**. Nelle tre Lag2 le 138 assegnazioni danno 134 coppie viste una volta e due coppie viste due volte. Nei sei confronti fra semi Lag1 il ranking lessicale dà la stessa prima scelta su 0–6 parole delle 91 classificabili. Nei sei confronti TACL l'intervallo è 26–38 su 91. Il flusso ripete da 0 a 1 coppie nei confronti Lag1 e da 5 a 9 nei confronti TACL. In tutte le sette repliche integrate disponibili il decoder nativo accetta zero parole intere su 92. Nel controllo TACL ne accetta zero o una.

Come riferimento descrittivo si può permutare l'assegnazione alle parole all'interno di ciascuna lunghezza, mantenendo le frequenze osservate dei candidati e delle astensioni. Se due repliche scelgono una grafia rispettivamente a e b volte in un gruppo di n parole, il numero atteso di concordanze per quella grafia è a × b / n. Sommando su grafie e lunghezze, le concordanze lessicali attese per coppia di semi sono 1,50–5,59 in Lag1 e 11,07–13,90 in TACL. Questo riferimento misura l'accordo fra predizioni a lunghezza fissata. Una stima di accuratezza richiede il confronto con i cognati accettati. I sei confronti di ogni famiglia riutilizzano gli stessi semi e le stesse parole.

## Campagna separata al 10% del corpus

Il primo fascicolo cieco del run da 3.000 aggiornamenti è disponibile al passo 50. Il campione deterministico di 74 su 735 parole contiene 57 segni distinti, contro i 69 delle 735 parole. Per le stesse 92 parole dev il ranking lessicale produce candidati in 80 casi, contro 91 al seme Lag1 74824 sul corpus completo. In entrambi i checkpoint l'insieme esatto delle righe senza candidati coincide con l'insieme delle parole contenenti almeno un segno assente dalle rispettive forme di training. Con il campione e la gestione dei segni attuali, le dodici parole escluse rimangono fuori anche prolungando gli aggiornamenti.

Al passo 50 i due modelli danno la stessa prima scelta lessicale per 4 delle 80 parole classificabili da entrambi e la stessa prima scelta per distanza attesa per 12. Entrambi i flussi dev assegnano 46 parole, con 26 parole in comune e una coppia identica. Questo è un confronto descrittivo fra campagne. Oltre al campione cambiano la domanda di training (37 contro 368) e il calendario. Il manifest del fascicolo è stato verificato contro il checkpoint e i digest dei quattro file di predizione. [Fascicolo cieco del passo 50](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46901648187/artifacts/15624168840) · [Checkpoint del passo 50](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46901648187/artifacts/15623822375)

## Verifica e riproduzione

Per ogni archivio è stato verificato il digest SHA-256 fornito da GitHub. Il controllo offline verifica inoltre l'identità del checkpoint, gli hash delle predizioni, gli assi e la lista nativa archiviata. Per le sette repliche integrate le 32 storie binarie possibili di un arco nei cinque round danno valori distinti del flusso finale con momentum 0,9. Per ogni cella si può quindi identificare la storia esatta. La ricostruzione riproduce la matrice finale bit per bit e soddisfa capacità e domanda in tutti i round. Per Lag2 74825 la matrice ricostruita al round 4 coincide bit per bit anche con il checkpoint indipendente all'aggiornamento 47. [Checkpoint intermedio](https://github.com/Fede-8799/DecipherUnsegmented/actions/runs/46861691124/artifacts/15614401799) · [Conteggi, hash e confronti per seme](interim-agreement.json)

Il comando usa gli archivi espansi `frozen-*`, `resume-3-*` e l'originale `evidence-lag1-74825`. La directory facoltativa del prefisso contiene lo stato Lag2 74825 all'aggiornamento 47. Il primo comando verifica su dati sintetici l'inversione del momentum, i vincoli del solver e il conteggio delle astensioni.

```bash
PYTHONPATH=reproduction python -m unittest discover -s reproduction/frozen_flow -p 'test_replica_agreement.py'
PYTHONPATH=reproduction python reproduction/frozen_flow/replica_agreement.py "$ARTIFACT_ROOT" result.json --prefix "$ARTIFACT_ROOT/resume-2-lag2-74825"
```

# Lineare B nel motore TACL con il flusso del 2019

## Esito e perimetro

L'implementazione parte da `2a3cd82c5b9fd789864ca06332e3017bd8edceca`. Il comando `python -m mit2019.run` carica i due vocabolari disaccoppiati, costruisce il modello TACL con prior IPA e addestra il modello lessicale per round. La loss di flusso agisce sui parametri durante la retropropagazione. I punteggi della segmentazione nativa restano privi di bias di flusso e di penalità Lag2. Si possono quindi confrontare con il punteggio lessicale a parola intera sulle stesse rappresentazioni.

I test usano dati sintetici. Il preflight sul corpus storico ha inizializzato il modello e calcolato punteggi in sola lettura su tre forme. Non è stata misurata accuratezza linguistica e non è stato avviato un addestramento esteso.

## Fonti e cronologia

- Luo, Cao e Barzilay (ACL 2019), §§ 3–4 per il modello e algoritmo 1, § 5 per corpus e iperparametri, tabella 4 per i benchmark. [Paper 2019](https://aclanthology.org/P19-1303/)
- Luo, Hartmann, Santus, Barzilay e Cao (TACL 2021), §§ 3.1–3.4 per IPA, allineamento, obiettivo e segmentazione, appendici A.1–A.3 per DP, dati e addestramento. [Paper 2021](https://aclanthology.org/2021.tacl-1.5/)
- Audit di NeuroDecipher a `480bad2487820e3737fecfdd108214efa769e34b`. `nd/train/trainer.py` definisce E-step, M-step, normalizzazione e reset. `nd/model/decipher.py` definisce la generazione LSTM e l'attenzione. `nd/model/modules.py` contiene inventario e controllo della norma. `nd/model/trie.py` raccoglie le probabilità lessicali, incluso EOW, e implementa Lag1. `nd/flow/min_cost_flow.py`, `edit_dist.py` e `flow.py` definiscono rispettivamente solver, costo e decadimento. `nd/main.py`, `nd/config/decipher_config.py` e `nd/dataset/data_loader.py` distinguono default, configurazione ugaritica e campionamento. [Sorgente NeuroDecipher fissato](https://github.com/j-luo93/NeuroDecipher/tree/480bad2487820e3737fecfdd108214efa769e34b/nd)
- I tre branch pubblici NeuroDecipher, `master`, `iberian`, `gothic`, contengono 25 commit distinti e nessun tag. L'inizializzazione pubblica del giugno 2019 include Lag1 e la configurazione ugaritica. `399b251` imposta `momentum=0.9` nel preset iberico. `b32dcb5` aggiunge dati grezzi di Lineare B. Il preset o il comando effettivo dell'esperimento Lineare B, inclusi `names`, non emerge da questi riferimenti pubblici. Il repository pubblicato nel tempo non prova che i sorgenti eseguiti per il paper fossero identici. [Cronologia](https://github.com/j-luo93/NeuroDecipher/commits/master/) · [Commit 399b251](https://github.com/j-luo93/NeuroDecipher/commit/399b251067d1cee640dd86f255892aa5771e37a7) · [Commit b32dcb5](https://github.com/j-luo93/NeuroDecipher/commit/b32dcb5688ad8ecf38fbfa179eb39be4a381bcd0)
- Il motore caricato viene dal ramo `xib/tacl` a `50dd1d4133ad154d89f37c476ad7a4adff06e970`, con `dev_misc` a `8cb3c73bebe444dd22da25e44a3fe05d13aff8c5` e le patch compatibili già presenti nel repository. L'installatore verifica anche la pubblicazione TACL a `3cdd0f42572a6af5f4c386a09f322d8fbf3b8347`. Nei commit applicativi sono incluse solo implementazioni locali. Le revisioni di riferimento consultate di NeuroDecipher, xib e DecipherUnsegmented non espongono un file di licenza del codice a livello di repository. Il copyright delle fonti resta dei rispettivi titolari. [xib TACL fissato](https://github.com/j-luo93/xib/tree/50dd1d4133ad154d89f37c476ad7a4adff06e970) · [DecipherUnsegmented fissato](https://github.com/j-luo93/DecipherUnsegmented/tree/3cdd0f42572a6af5f4c386a09f322d8fbf3b8347)

### Iperparametri e qualità della prova

| Parametro | Paper ACL 2019 per Lineare B | Codice pubblico 2019 | Integrazione |
| --- | --- | --- | --- |
| Inventario e dimensioni | 100 prototipi, embedding e stato LSTM 250 | Default 50 e 250 | 100 righe, dimensione decisa dal compositore IPA TACL |
| Allineamento e norma | Lag2, coefficiente 0,5, rapporto 0,2 | Lag1, default 1,0 e 0,2 | Lag2 di default, Lag1 come controllo con maschera, 0,5 e tetto normativo 0,2 |
| Ottimizzatore e clipping | Adam. LR e clipping specifici assenti dal paper | LR 0,005, clipping globale 5 | Adam a 0,005 e clipping 5, con LR configurabile |
| Momentum e candidati | 0,9 per Lineare B, 0,25 per ugaritico. Cinque candidati per riga | Default 0,25. `n_similar` configurabile. Il preset ugaritico usa 5 | 0,9, unione globale dei cinque a costo quantizzato minore |
| Capacità, domanda e warm-up | Unitaria come modello. Crescita della domanda dove ci sono molte forme senza cognato. Incrementi e durata specifici non riportati | Default capacità 1, incremento 50, warm-up 1. Preset ugaritico capacità 3 e warm-up 5 | Capacità 1. Domanda finale, incremento e warm-up richiesti dal comando |
| Round, epoche e batch | Reset periodico e restart selezionati con l'obiettivo. Conteggi, batch e semi Lineare B non documentati | Default 3 round, 5 epoche per M-step, seme 1234. Batch assente dal default, quindi intero lessico noto | Round, epoche e seme espliciti. Batch noto intero di default o permutato in mini-batch |
| Ugaritico | Il 10% di training e la capacità 3 appartengono alla discussione ugaritica | Preset piccolo con 221 cognati richiesti, 150 epoche, 10 round, batch 500, dropout 0,3 | Il comando usa tutto `train.json`; nessun trasferimento automatico del preset |

In `Trainer._do_E_step` la prima iterazione inizializza il flusso uniforme. Con `warm_up_steps=1`, il primo aggiornamento effettivo usa già la distanza edit. La fase lessicale richiesta è presente se il warm-up è almeno 2. Il valore effettivamente usato dagli autori per Lineare B resta ignoto. Il notebook e i dati mostrano la preparazione del lessico. Non costituiscono una configurazione di training.

## Operazioni fedeli alla formulazione pubblicata

### Likelihood condizionata al flusso

Per una matrice congelata \(F\), le righe sono forme perdute \(x_i\) e le colonne forme note \(y_j\). Nel batch noto \(m_j=\sum_i F_{ij}\) e \(M=\sum_j m_j\). Il trainer pubblico minimizza

\[
-\frac{1}{M}\sum_{j:m_j>0}m_j\operatorname{LSE}_i
    \big[\ell_{ij}+\log(F_{ij}+10^{-8})\big]
  +\frac{0.5}{M}\sum_i \Omega_i .
\]

L'integrazione conserva orientamento, epsilon, masse, normalizzatore e addendo separato di allineamento. Le colonne prive di massa sono ininfluenti. Il calcolo esclude una colonna di massa zero prima del LogSumExp e rifiuta un'intera colonna attiva senza alcun punteggio raggiungibile. Il flusso è esterno al gradiente. La loss deriva prima rispetto alla tabella dei punteggi e alla somma di regolarizzazione. Il trainer riproduce poi ciascun blocco sullo stesso stato RNG di dropout per la retropropagazione. La regola della catena consente di tenere un singolo blocco della DP in memoria.

### Controllo relativo

Il residuo usa \(c+g h\), con \(g=\min(1,0.2\Vert c\Vert_2/\Vert h\Vert_2)\) per \(h\ne0\). Ne segue \(\Vert gh\Vert_2=\min(\Vert h\Vert_2,0.2\Vert c\Vert_2)\). Per \(h=0\) il contributo è zero. Per \(c=0\), anche il contributo del contesto è zero. In TACL V2 il vettore locale è l'embedding IPA della posizione nota, e quello contestuale è l'uscita della convoluzione che entra nella stessa proiezione. Il limite si applica alle due emissioni contestuali, sostituzione e secondo simbolo di inserzione. La penalità additiva di inserzione e i coefficienti dell'inventario restano indipendenti dal limite.

### Inizializzazione, alternanza e solver

\(F^{(0)}_{ij}=N/(|X||Y|)\) con domanda finale \(N\). Dopo ogni M-step il solver impone \(D_r=\min(r\,\Delta,N)\). Il primo costo è \(-\ell\) se il warm-up include almeno due round. Al termine del warm-up il costo diventa la distanza attesa. I costi si troncano dopo moltiplicazione per 100. L'unione dei cinque migliori candidati per riga è un insieme di colonne comune, con capacità 1 in ingresso e in uscita. Il supplemento casuale del sorgente è deterministico a seme fissato. Dopo il solver, \(F^{(r)}=0.9F^{(r-1)}+0.1\widetilde F^{(r)}\). La domanda vale per il flusso binario del solver. Il flusso smussato ha massa pari alla media esponenziale delle domande.

Il trainer pubblico carica tutte le forme perdute a ogni batch noto. Il comando riprende questa struttura. Un'epoca esaurisce i batch del lessico noto, un aggiornamento esegue un passo di Adam e un round termina dopo più epoche e una soluzione del flusso. A ogni round successivo parametri e Adam ripartono da una nuova inizializzazione con RNG in prosecuzione. Si conserva il modello dell'ultimo round insieme all'ultimo flusso, come previsto dall'uscita dell'algoritmo 1. I conteggi di epoche e aggiornamenti sono separati nel checkpoint.

## Adattamenti al motore 2021

| Meccanismo | MIT 2019 | MIT 2021 | Implementazione integrata |
| --- | --- | --- | --- |
| Direzione e generazione | LSTM da perduto a noto, attenzione e fine parola | Emissioni da noto a perduto, DP di allineamento e segmentazione | \(q_\theta(y\mid x)=\operatorname{softmax}_y(s_{2021}(x,y))\) sul lessico noto. Prior uniforme sui tipi IPA. Rimane il generatore di punteggi del 2021 |
| Obiettivo | Likelihood lessicale condizionata a \(F\) | Qualità ed estrazione delle parole, copertura e inventario fonetico | Loss 2019 con \(\ell=\log q_\theta\) sulle forme presegmentate. La segmentazione 2021 rimane disponibile con i suoi punteggi nativi |
| Inventario | \(E_x=W_xU,\ E_y=W_yU\), con mappe apprese su entrambi i lati | I simboli noti combinano tratti IPA e quelli perduti si esprimono nel loro spazio | \(U=[E_\text{IPA};U_\text{libero}]\), \(W_y=[I,0]\), \(W_x\) appresa senza vincolo di positività come nel codice pubblico. Le righe IPA partecipano a entrambi i lati e conservano la struttura per tratti |
| Norma | Embedding perduto mediato dall'attenzione più uscita LSTM | Embedding locale noto più contesto convoluzionale riscalato a una norma prefissata | Stessa disuguaglianza del 2019 applicata al contesto convoluzionale prima della proiezione. Cambiano direzione e sorgente del contesto |
| Lag | Eq. 5 Lag2 per Lineare B. Lag1 nel sorgente pubblico | Monotonia imposta dal grafo DP | Per ogni coppia si ottiene \(p_t\) da una softmax sulle posizioni perdute dei costi di sostituzione native. Si calcola la penalità separatamente e si media su \(q_\theta(y\mid x)\) per ottenere \(\Omega_i\) |
| Distanza attesa | Campioni di caratteri prodotti dalla LSTM, terminati a EOW, deduplicati | Il decoder valuta forme già nel lessico | Somma esatta \(\sum_z q_\theta(z\mid x_i)d(z,y_j)/(1+\min(|z|,|y_j|))\) su tutte le forme IPA, incluse le code e lo zero della forma stessa |
| Addestramento | Adam, Xavier per matrici, bias dei forget gate a uno | Il paper usa SGD con LR 0,2, 3.000 update, annealing ed estrazione | Adam, clipping 5. Xavier esteso ai kernel Conv1d e bias convoluzionali inizializzati a zero. Temperatura TACL 0,2 e costo di inserzione fisso 3,5 di default |

### Condizioni al contorno di Lag2 e Lag1

- In Eq. 5 la relazione è \(p_t-p_{t-2}=1\). La forma sillabica ideale \((0,0,1,1,2,2)\) dà zero, quella a scorrimento unitario dà quattro. Poiché il paper non specifica un valore pre-iniziale per l'indice negativo, il codice valuta solo \(t\ge2\) a indici zero-based. Un termine è valido se entrambe le posizioni esistono nella forma nota. Le forme di uno o due elementi non hanno contributo Lag2.
- Il sorgente di Lag1 prepende \(-1\), e attenua ogni termine con \(\operatorname{clamp}(L_x-1-p_{t-1},0,1)\). La modalità di confronto conserva sentinella, taper e loro gradienti, aggiungendo una maschera per ogni lunghezza nota. Il sorgente pubblico poteva decodificare fino alla lunghezza massima del batch noto e non mascherava il padding nello stesso modo.
- Le posizioni oltre la lunghezza perduta hanno probabilità zero. Le posizioni oltre la lunghezza nota hanno penalità e gradiente zero. La normalizzazione finale è per massa del flusso, come nel trainer pubblico, senza normalizzazione per lunghezza. Il modello induce posizioni locali dai costi di sostituzione. Queste posizioni non sono margini congiunti dei percorsi della DP. L'opzione sperimentale pregressa `lag2_reverse`, che aggiunge una transizione DP, resta fuori dalla configurazione integrata.

### Differenze inevitabili e limiti

1. Il generatore LSTM del 2019 può produrre forme fuori lessico e campionare il termine della sequenza. L'aspettativa TACL ha supporto lessicale finito, temperatura nativa e nessun campione artificiale. L'unità di distanza è il segmento IPA. Le grafie con la stessa sequenza IPA sono alias e conservano la loro mappatura nel checkpoint.
2. Un arco reso irraggiungibile dalla DP resta escluso anche dopo l'introduzione della distanza. Se l'unione ridotta rende impossibile soddisfare la domanda, il solver riprova sul grafo raggiungibile completo. Se anche quello è infeasible, la domanda resta visibile nell'errore. Quantizzazione e capacità restano le stesse al secondo tentativo. L'ordinamento a parità di costo è stabile, mentre l'implementazione pubblica usa `argpartition` e un insieme di colonne.
3. Il compositore IPA è quello del 2021. Il numero 250 descrive la rappresentazione LSTM del 2019; aggiungere due proiezioni per riprodurre la sola dimensionalità ne altererebbe la geometria senza ricreare quella architettura. Il dropout delle rappresentazioni note avanza per blocco di parole perdute. Il piano di blocchi, la dimensione dei batch, il numero di thread e l'identità del codice sono inclusi nelle verifiche di ripresa.
4. Il lessico storico contiene parole isolate. La loss lessicale usa le forme intere, come nel 2019. Le prove di estrazione possono comunque chiamare la DP di segmentazione del 2021 con le stesse rappresentazioni, ma il nuovo trainer non ottimizza il termine di copertura del testo del 2021. I risultati di questi due tipi di inferenza vanno riportati distintamente.
5. Il benchmark full usa il vocabolario greco chiuso del protocollo esistente. I nomi e il test aperto richiedono un proprio protocollo. I dati del paper 2019, il vocabolario effettivo del codice e l'unità di valutazione hanno denominatori differenti. Le percentuali pubblicate del 2019 non sono una soglia di equivalenza per questo ibrido.

## Verifica eseguita

- Ambiente fissato Python 3.8.20, PyTorch 1.13.1 CPU, NumPy 1.23.5, OR-Tools 9.10.4067 e RapidFuzz 3.9.7. I 13 test passano. Coprono loss, gradiente analitico, massa nulla, stabilità con log-probabilità estreme, norma e `gradcheck`, inventario, maschere, Lag1/Lag2, Levenshtein, confronto esaustivo del solver, infeasibilità e calendario dei round.
- Il replay a blocchi restituisce esattamente perdita, gradiente e stato del generatore della retropropagazione completa in un controllo con dropout. Su xib nativo il test integrato esegue quattro update e due E-step sintetici. Per ognuna delle configurazioni a due e quattro thread, ripresa e prosecuzione continua coincidono esattamente per pesi, Adam, flusso, generatori, batch pendenti e cronologia. La prova verifica un reset di Adam, input alterato rifiutato, SHA256 del checkpoint e indipendenza da file di etichette deliberatamente illeggibili. Non è una prova di uguaglianza numerica fra diverse configurazioni di thread.
- Il test di compatibilità TACL confronta il punteggio a parola intera con la stessa cella nel modello di segmentazione nativo e ottiene la stessa distribuzione normalizzata.
- Un preflight in sola lettura sullo split storico ha contato 735 forme perdute e 1.418 grafie note, raggruppate in 1.416 forme IPA. L'inventario ha 69 segni osservati in training e un simbolo strutturale di cancellazione. Tutte le righe e colonne hanno almeno un arco strutturalmente raggiungibile a banda 20. Sono raggiungibili 1.040.211 coppie su 1.040.760. Lo score nativo su tre forme, inclusi gli estremi di lunghezza, ha raggiunto rispettivamente 1.416, 1.393 e 1.416 candidati e ha normalizzato la massa a 1 entro l'errore float32. Non sono stati aperti file di etichette dal comando di training né aggiornati pesi in questo preflight.

Per ripetere le verifiche da un checkout, predisporre una directory nuova e utilizzare il binding di OR-Tools senza risolvere l'intero pacchetto, perché le dipendenze pandas/protobuf del pacchetto completo confliggono con il lock legacy. La suite esercita il binding effettivamente importato.

```bash
PYTHON38="$(uv python find 3.8.20)" bash reproduction/install_tacl.sh /tmp/tacl-mit2019
source /tmp/tacl-mit2019/activate-tacl.sh
python -m pip install --no-deps ortools==9.10.4067 rapidfuzz==3.9.7
export PYTHONPATH="$PWD/reproduction:$PYTHONPATH"
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q reproduction/mit2019
```

## Campagna proposta

1. Congelare lo split e il lessico del preflight. Preparare solo `train.json` e `candidate_vocabulary.json` per i processi di addestramento. Fissare prima dei risultati **74823, 74824, 74825, 74826** come semi e registrare ogni esito.
2. Profilare un update e un E-step lessicale a due e quattro thread con lo stesso seme, registrando tempo, picco RAM, copertura e divergenze numeriche. Usare quattro thread se il vantaggio osservato giustifica il costo e la ripresa a quattro thread coincide con la prosecuzione in quella configurazione. La campagna deve ripartire da zero dopo il profilo.
3. Proposta di prova breve su lessico intero, cinque round, dieci epoche complete per round e batch noto intero. Sono 50 update per seme, non i 3.000 step del TACL. Fissare due round di warm-up, richiesta 368 a partire da \(\lceil735/2\rceil\), senza consultare il numero di traduzioni abbinate, e incremento 74. Le domande sono 74, 148, 222, 296, 368. Questi valori, il costo di inserzione fisso e la banda 20 sono scelte del protocollo integrato.
4. Eseguire per gli stessi semi almeno due controlli: Lag1 con il medesimo modello e loss, e obiettivo nativo TACL con il protocollo preesistente. Misurare massa del flusso, copertura e rango a parola intera. Conservare gli output grezzi e gli alias prima di aprire le etichette. Se serve un singolo restart per variante, congelarlo mediante lo stesso obiettivo non supervisionato sul lessico di training con dropout disattivato, a parità di domanda e protocollo. Conservare comunque tutti i risultati per stimare la dispersione.
5. Solo dopo il congelamento confrontare A@1, A@5, A@10, MRR@10 e copertura nel dev; il test finale resta sigillato fino al confronto prestabilito. Se si desidera una stima di accuratezza per `names`, congelarne prima vocabolario, unità di valutazione e protocollo. Qualunque estensione a 3.000 update richiede in anticipo un budget e una scelta di epoche, round e domanda.

Il comando seguente documenta la configurazione di addestramento. `--until-update N` consente una pausa riproducibile e `--resume` riprende con argomenti identici e la stessa directory di output.

```bash
PYTHONHASHSEED=0 python -m mit2019.run \
  --blind /path/to/blind --out /path/to/run-74823 \
  --rounds 5 --epochs-per-round 10 --seed 74823 --threads 4 \
  --final-demand 368 --increment 74 --warmup-rounds 2 \
  --learning-rate 0.005 --lag lag2 --source-chunk-size 8
```

### Esecuzione su GitHub Actions

Il workflow `linear-b-mit2019-campaign.yml` verifica i test sintetici e profila un update completo e un E-step lessicale a due e quattro thread. Usa il valore più rapido fra le configurazioni che rientrano nel budget di memoria. Conserva anche la differenza massima assoluta dei pesi fra le due configurazioni. I modelli di campagna iniziano da zero.

Il workflow esegue Lag2, Lag1 e il controllo TACL per ciascuno dei quattro semi. Il controllo TACL conserva il training nativo, i limiti di lunghezza del suo adapter, il raggruppamento dei microbatch a ogni update e i parametri di annealing predisposti per 3.000 update. Usa 50 update e quattro thread. Uguagliare il numero di update non uguaglia il campionamento, il numero di parole viste o il calcolo fra i due obiettivi. Gli artefatti di ripresa sono salvati a 10 e 30 update, seguiti dal checkpoint finale e dai ranghi ciechi. Il job di scoring si avvia dopo il congelamento di tutti i ranghi, valuta solo il dev e riporta tutti i semi senza sceglierne uno a posteriori.

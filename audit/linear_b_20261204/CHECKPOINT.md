# Punto di ripresa dell’audit indipendente

Branch diagnostico aperto dal commit `2be0400774eccab9832ab57cc6e3dee50d2ae786`. Il confronto delle sei configurazioni fissa l’inventario dei workflow al **4 dicembre 2026, ore 15:50 UTC**.

| Fase | Evidenza verificata | Passo successivo |
|---|---|---|
| Fonti | [ACL 2019, tabella 3](https://aclanthology.org/P19-1303.pdf), [codice MIT 2019 `480bad2`](https://github.com/j-luo93/NeuroDecipher/tree/480bad2487820e3737fecfdd108214efa769e34b), [TACL 2021](https://aclanthology.org/2021.tacl-1.5.pdf), xib `50dd1d4`; run della replica `2be0400`, `5a1e1c7`, `649b0f1`. | Matrice di confronto nel report. |
| Scorer | SHA-256 dev `23dd896a0f5ecd7d078caeb2a06dbec238e06ede23b764de7cf26ce0a93047a4`. Suite nativa 16/16. Oracle sintetico 13/13 per lessico, distanza e flusso. Oracle dev sulla maschera congelata 80/80 e 46/46. | Confrontare i tre output sulle stesse forme. |
| Corpus e DP | 74 tipi su 735, 282 occorrenze di segno, 57 segni osservati. Dodici righe dev contengono almeno un segno fuori inventario. A emissioni uniformi i primi candidati hanno in media 3,54 fonemi, contro i 7,14 della variante gold più corta. | Collegare la preferenza di lunghezza alle matrici salvate. |
| Checkpoint | 23 stati già analizzati prima dell’aggiornamento delle 15:50. Lag1 a 2.650, SHA-256 `1455ff47479ad182c0bdf23c64ccb995b872e661c427724e2fb0ac9d88daffcf`, riprodotto localmente in inferenza. Un centro su 92 a Top 1, 5 e 10. | Aggiungere Gap 0,25 a 2.700 e Gap 1 a 2.600; consolidare figure e tabelle. |

Gli artefatti già scaricati sono nella stessa Work, in `linearb-evidence/artifacts/`. Codice e tabelle sono in `linearb-audit/audit/linear_b_20261204/`. I log locali sono in `linearb-evidence/sources/`. I job scientifici e il test finale sono rimasti intatti.
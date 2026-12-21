# TICKET_01 – Step 2: varianti omogenee dei backbone (controllo dell'eterogeneità)

**Data:** 11/12/2026, rivisto il 20/12/2026 (smoke test sul server: 20/12/2026) · **Esito:** ✅ superato

## Revisione del 20/12/2026

Nell'incontro con Giovanni del 17/12/2026 sono state concordate due correzioni a questo step.

1. **Smoke test a 700 geni.** Il ticket originale chiede uno smoke test di 2 epoche **a 700 geni** sullo split 43, con il conteggio dei parametri rispetto alla versione eterogenea. La riformulazione del ticket indicava per errore 20 geni. Il primo smoke test (15/12) era stato eseguito comunque sia a 20 sia a 700 geni, quindi il caso richiesto era già coperto. Da ora lo smoke test si esegue solo a 700 geni.
2. **Una variante omogenea per ogni backbone.** In `BACKBONES` non si aggiunge più solo la variante di HeteroSAGE, scelto a priori come "vincente", ma **una variante omogenea per ciascuno dei tre backbone** del progetto: `homo_sage`, `homo_rgcn` e `homo_hgt`. Non serve quindi più scegliere un backbone vincente prima dello Step 3. Il controllo dell'eterogeneità diventa un confronto per ogni backbone.

## Obiettivo

Lo Step 2 prepara il controllo (a) del §5.2 del ticket, che risponde alla domanda *"l'eterogeneità paga?"*. Per **ognuno dei tre backbone** si costruisce una **variante omogenea**, cioè una sua versione **cieca ai tipi di arco**: il message passing tratta tutti gli archi allo stesso modo, mentre tutto il resto del modello resta invariato. Le varianti vanno poi verificate con uno smoke test (2 epoche, **700 geni**, split 43), confrontandone il numero di parametri con quello della versione eterogenea.

## Implementazione

**File modificato:** `src/multiomics_kg_hgnn/models/hetero_gnn.py`. I backbone esistenti `hgt`, `hetero_sage` e `rgcn` **non sono stati toccati**. Gli elementi nuovi sono:

- le funzioni `_homogenize` e `_split_back`, che passano dal grafo tipizzato alla sua vista omogenea e viceversa, e sono comuni alle tre varianti;
- le classi `_HomoSAGEStack`, `_HomoRGCNStack` e `_HomoHGTStack`, con i rispettivi builder;
- le voci `"homo_sage"`, `"homo_rgcn"` e `"homo_hgt"` nel dizionario `BACKBONES`.

Il codice di `homo_sage`, aggiunto l'11/12, è stato riscritto per usare le due funzioni comuni. Il suo comportamento e i nomi dei suoi pesi non cambiano.

| Backbone | Variante omogenea | Che cosa resta | Che cosa sparisce |
|---|---|---|---|
| `hetero_sage`: un `SAGEConv` per tipo di arco, sommati per nodo di destinazione | `homo_sage`: **un solo `SAGEConv`** per strato | operatore GraphSAGE, profondità, larghezza, dropout | pesi e medie separati per relazione |
| `rgcn`: `RGCNConv` con una matrice di pesi per relazione (`num_relations` = 12) | `homo_rgcn`: lo **stesso** `RGCNConv` con `num_relations=1` | operatore RGCN, profondità, larghezza, dropout | una matrice per relazione |
| `hgt`: `HGTConv` con proiezioni K/Q/V per tipo di nodo e attenzione, messaggio e priorità per relazione | `homo_hgt`: lo **stesso** `HGTConv` su **un solo tipo di nodo e una sola relazione** | operatore HGT, teste di attenzione, profondità, larghezza, dropout | parametri specifici per tipo di nodo e per relazione |

In tutte e tre le coppie restano invariati l'encoder per tipo, il readout multi-scala, il classificatore e la ricetta di addestramento. **Ogni variante usa il config congelato del backbone che controlla** (Step 1): `homo_sage` usa `config_kg_hgnn_sage.yml`, `homo_rgcn` usa `config_kg_hgnn_rgcn.yml` e `homo_hgt` usa `config_kg_hgnn_hgt.yml`.

Grazie al dizionario `BACKBONES`, ogni variante si lancia con gli script esistenti scegliendola per nome, per esempio `BACKBONE=homo_rgcn bash train_and_eval.sh ...`. I risultati vanno in una cartella separata, `results/<esperimento>_homo_rgcn/`.

### HeteroSAGE e `homo_sage`

#### Che cos'è `SAGEConv`

È la classe di PyTorch Geometric (`torch_geometric.nn.SAGEConv`) che implementa un singolo strato di **GraphSAGE** (Hamilton, Ying e Leskovec, 2017; il nome sta per *SAmple and aggreGatE*). È il mattone elementare di message passing di `hetero_sage` e `homo_sage`: aggiorna la rappresentazione di ogni nodo combinando quella attuale con la media di quelle dei suoi vicini. Per un nodo $i$ con embedding $h_i \in \mathbb{R}^{256}$ e vicini $\mathcal{N}(i)$:

$$
h_i' = W_1\, h_i \;+\; W_2 \cdot \frac{1}{|\mathcal{N}(i)|}\sum_{j \in \mathcal{N}(i)} h_j \;+\; b
$$

- $W_1 h_i$ è la **radice**: conserva l'informazione del nodo stesso;
- $W_2 \cdot \text{mean}(h_j)$ porta l'informazione del **vicinato**.

Le due matrici sono distinte perché essere il nodo ed essere un suo vicino sono ruoli diversi. È questa la "coppia di matrici di pesi" a cui si riferisce il documento. Nel paper originale la formula è scritta come $W \cdot [h_i \,\|\, \text{mean}(h_j)]$, con concatenazione e un'unica matrice: le due scritture sono equivalenti. In PyG c'è un solo bias, sulla trasformazione dei vicini, da cui i 131.328 parametri per strato calcolati più avanti. ReLU e dropout non fanno parte di `SAGEConv`: li applica lo stack di strati che lo contiene.

*Esempio minimo* (dimensione 2 invece di 256): un nodo con $h_i = (1, 0)$ ha due vicini, $(0, 2)$ e $(2, 0)$, la cui media è $(1, 1)$. Con $W_1 = I$, $W_2 = 0{,}5 \cdot I$ e $b = 0$, il nuovo embedding è $(1, 0) + (0{,}5,\ 0{,}5) = (1{,}5,\ 0{,}5)$: il nodo mantiene la propria identità e assorbe una versione riscalata del contesto. Con tre strati impilati l'informazione arriva fino ai vicini a distanza 3.

*Perché conta quanti `SAGEConv` ci sono.* In `hetero_sage` PyG crea un `SAGEConv` separato per **ogni tipo di arco** (sorgente, relazione, destinazione), nella sua versione bipartita: i vicini vengono solo dal tipo sorgente di quella relazione, la radice è il nodo di destinazione, e ogni relazione ha le proprie $W_1$, $W_2$ e $b$. I contributi delle relazioni che arrivano allo stesso nodo vengono poi sommati. In `homo_sage` c'è invece **un solo** `SAGEConv` per strato, con una sola terna di pesi e una media calcolata su tutti i vicini mescolati. Da qui vengono le 36 convoluzioni contro 3 e il rapporto 12× nei parametri del backbone.

#### Come funziona `homo_sage`

1. **Riunisce i nodi di tutti i tipi in un unico spazio di indici**, nell'ordine fisso di `metadata[0]`, come già fa `_RGCNStack`. È solo un'operazione di **indicizzazione**: nessun nodo viene fuso con un altro, e ognuno conserva il vettore che gli ha assegnato l'encoder. Per esempio, nel grafo sintetico dei test i 20 geni prendono gli indici 0-19, i 5 miRNA gli indici 20-24, e così via con TF, pathway, GO term e malattie. *Perché serve:* il `SAGEConv` omogeneo accetta un'unica matrice di nodi e archi che ne indicano le righe. Nel grafo eterogeneo ogni tipo ha invece una numerazione propria che parte da 0 ("gene 7" e "miRNA 7" sono nodi diversi): senza il tipo sull'arco quel "7" sarebbe ambiguo, mentre con indici globali ogni numero identifica un solo nodo. L'impilamento è possibile perché, dopo l'encoder, tutti i nodi hanno vettori della stessa lunghezza (256).
2. **Unisce gli archi di tutte le relazioni in un solo insieme, senza etichetta di tipo.** Ogni arco viene riscritto con i nuovi indici: un arco "miRNA 2 → gene 7" diventa semplicemente "nodo 22 → nodo 7", senza più alcuna traccia della relazione `targets`.
3. **Applica un solo `SAGEConv` per strato**: un'unica coppia di matrici di pesi e un'unica media su tutti i vicini.
4. **Ridivide il risultato per tipo di nodo**, invertendo l'indicizzazione del passo 1: la matrice viene tagliata lungo gli stessi intervalli (geni → righe 0-19, miRNA → righe 20-24, …) e si torna a un dizionario con una matrice per tipo. Nessun valore cambia, cambia solo l'organizzazione. *Perché serve:* il readout lavora tipo per tipo (media dei soli geni, dei soli pathway, dei soli GO term e delle sole malattie), e tutti i backbone devono restituire i dati nella stessa forma. Così readout e classificatore funzionano senza modifiche, e le due versioni differiscono **solo** nel message passing.

**Da dove viene l'omogeneità.** Riunire i nodi, da solo, non rende il modello omogeneo. Lo fa anche `_RGCNStack`, che resta eterogeneo perché mantiene un'etichetta di tipo su ogni arco. I passi 1, 2 e 4 sono gli stessi per tutte e tre le varianti, raccolti nelle funzioni `_homogenize` e `_split_back`. L'omogeneità viene **esclusivamente dagli archi**: perdono l'etichetta della relazione (passo 2) e vengono elaborati tutti dallo stesso `SAGEConv` (passo 3). È quanto chiede il ticket per HeteroSAGE: un solo `SAGEConv` su tutti gli archi. Un test unitario conferma che `homo_sage` dà esattamente lo stesso risultato di un GraphSAGE applicato alla vista omogenea costruita in modo standard da PyG (`HeteroData.to_homogeneous`).


### RGCN e `homo_rgcn`

`RGCNConv` aggiorna ogni nodo con una matrice di pesi **diversa per ogni relazione** $r$, più un termine per il nodo stesso:

$$
h_i' = W_0\, h_i \;+\; \sum_{r} \frac{1}{|\mathcal{N}_r(i)|} \sum_{j \in \mathcal{N}_r(i)} W_r\, h_j \;+\; b
$$

`_RGCNStack` lavora già sulla vista omogenea del grafo, ma assegna a ogni arco l'identificativo della sua relazione (12 relazioni, quindi 12 matrici $W_r$). `homo_rgcn` usa **esattamente lo stesso codice** (la classe eredita da `_RGCNStack`), con due differenze: tutte le relazioni ricevono lo stesso identificativo 0, e `RGCNConv` viene creato con `num_relations=1`. La somma su $r$ si riduce così a un solo termine, con una sola matrice $W$ condivisa da tutti gli archi e una media su tutti i vicini. È quanto indica il ticket: "per RGCN basta `num_relations=1`".

### HGT e `homo_hgt`

`HGTConv` usa l'attenzione, e i suoi parametri dipendono sia dai **tipi di nodo** sia dalle **relazioni**:

- per ogni tipo di nodo ci sono proiezioni proprie per query, key e value, una proiezione di uscita e un peso per la connessione residua;
- per ogni relazione ci sono matrici proprie per l'attenzione e per il messaggio, più una priorità appresa.

`homo_hgt` applica lo **stesso `HGTConv`**, con le stesse teste di attenzione, alla vista omogenea del grafo, dichiarata come **un solo tipo di nodo e una sola relazione**. Tutte quelle proiezioni e matrici diventano quindi **condivise**. L'attenzione continua a pesare ogni vicino in base al suo contenuto, ma non può più usare né il tipo del nodo né quello dell'arco.

Rispetto alle altre due varianti, `homo_hgt` rinuncia anche alle **proiezioni per tipo di nodo**, oltre che ai pesi per relazione. Il motivo è che in HGT le due cose non si possono separare: la tipizzazione è intrinseca all'operatore. Il confronto `hgt` / `homo_hgt` misura quindi il contributo dell'**intera tipizzazione dentro l'operatore**. Encoder e readout restano comunque per tipo, come nelle altre coppie.

### Limiti da tenere presenti nell'interpretazione

- La cecità riguarda **solo il message passing**. L'encoder (pesi per tipo di nodo, embedding per i tipi senza feature) e il readout (media per tipo) usano ancora il tipo di nodo, come previsto dal ticket. Il controllo misura quindi il contributo della **tipizzazione degli archi**, non di ogni informazione sul tipo.
- Ogni variante usa gli iperparametri trovati **per il suo backbone** e non viene ritunata. L'esempio che segue riguarda la coppia HeteroSAGE / `homo_sage`, ma lo stesso ragionamento vale per `homo_rgcn` e `homo_hgt`. Se dovesse perdere di poco, una parte della differenza potrebbe dipendere dal fatto che quella configurazione non è ottimale per lei. È un problema di **equità del confronto**: un modello è stato ottimizzato, l'altro no.
  - *Da dove nasce lo squilibrio.* La configurazione di `config_kg_hgnn_sage.yml` (trial 4, val macro-F1 0,7505) è la migliore trovata *per* un backbone con un `SAGEConv` per relazione e circa 4,7 milioni di parametri. `homo_sage` la eredita così com'è, ma è un modello diverso. Ha circa 394 mila parametri nel backbone, dodici volte meno, e aggrega con una media unica invece di dodici medie separate. Non c'è motivo di aspettarsi che il suo punto ottimo sia lo stesso. Per esempio, dropout (0,1) e weight decay (5·10⁻⁴) sono dosati per regolarizzare il modello più grande, e per quello più piccolo il dosaggio giusto potrebbe essere diverso. Anche il learning rate (5·10⁻⁴) potrebbe non essere ideale: un unico insieme di pesi che riceve i gradienti di tutti gli archi può avere una dinamica di ottimizzazione diversa da dodici insiemi che ne ricevono ciascuno una parte.
  - *Un fattore confondente.* Nel confronto cambiano insieme due cose: la cecità ai tipi di arco, che si vuole misurare, e l'ottimalità della configurazione, che cambia involontariamente. Se `homo_sage` ottiene una macro-F1 più bassa, la differenza osservata è la somma dei due effetti, e dai soli risultati non si possono separare.
  - *Perché "di poco".* La distorsione va in una sola direzione, perché sfavorisce sempre la variante omogenea. Quindi:
    - se `homo_sage` **perde di molto**, una configurazione subottimale difficilmente spiega un divario ampio, e la conclusione "l'eterogeneità paga" è solida;
    - se **pareggia o vince**, la conclusione opposta è ancora più forte, perché ci riesce nonostante lo svantaggio;
    - se **perde di misura**, il caso è ambiguo: una parte della differenza, o anche tutta, potrebbe dipendere dalla configurazione e non dall'assenza dei tipi di arco.
  - *Perché allora non la si rituna.* È la logica dell'ablazione: si cambia un solo elemento del modello e si lascia identico tutto il resto, ricetta di addestramento compresa. Così il confronto resta controllato dal lato dell'architettura e la variante non ha bisogno di un suo budget di tuning. Il prezzo è questo limite, che va tenuto presente quando si leggeranno i risultati dello Step 3.


## Verifica del codice (test unitari)

Lo script [`scripts/backbone_comparison/check_homo_backbones.py`](../../scripts/backbone_comparison/check_homo_backbones.py) sostituisce `check_homo_sage.py` e verifica le tre varianti su un **grafo sintetico** con lo stesso schema di quello reale: 6 tipi di nodo e le 7 relazioni di `build_hetero_graph.py`, rese bidirezionali da `ToUndirected`, per un totale di 12 tipi di arco. Non richiede dati e gira in pochi secondi su CPU:

```bash
conda run -n gnn python scripts/backbone_comparison/check_homo_backbones.py
```

Eseguito con torch 2.7.0 e torch_geometric 2.7.0, le stesse versioni dell'ambiente del progetto. Esito: **18 controlli su 18 superati**. Il 21/12/2026 lo script è stato rieseguito **sul server**, nell'ambiente `gnn` del cluster, con lo stesso esito (`OVERALL: PASS (18/18 checks)`; output in [`step2_check_homo_backbones_output_server.txt`](step2_check_homo_backbones_output_server.txt)).

| Controllo | `homo_sage` | `homo_rgcn` | `homo_hgt` |
|---|---|---|---|
| Registrata in `BACKBONES` | PASS | PASS | PASS |
| Modello completo: passaggio in avanti su un batch di 4 grafi (logits 4 × 27) e all'indietro con gradienti finiti | PASS | PASS | PASS |
| Restituisce tutti i 6 tipi di nodo con le dimensioni originali | PASS | PASS | PASS |
| Coincide con l'operatore di riferimento di PyG (`SAGEConv`, `RGCNConv`, `HGTConv`) applicato alla vista omogenea `HeteroData.to_homogeneous()`, con gli stessi pesi (differenza 0) | PASS | PASS | PASS |
| Nel caso degenere coincide con il suo backbone, con gli stessi pesi | PASS (una relazione) | PASS (una relazione) | PASS (una relazione e un tipo di nodo) |
| Un solo insieme di pesi di relazione per strato, contro i 12 del backbone | PASS | PASS | PASS |

Il quarto e il quinto controllo sono i più importanti. Insieme mostrano che ogni variante è **esattamente** il suo backbone senza tipizzazione: quando c'è un solo tipo le due versioni sono identiche, e con più tipi l'unica differenza è che la variante li ignora.

## Smoke test e conteggio dei parametri

**Script:** [`scripts/backbone_comparison/smoke_test.sh`](../../scripts/backbone_comparison/smoke_test.sh). Si lancia dalla radice della repo, tramite Slurm sul cluster:

```bash
sbatch --time=02:00:00 ~/mokg_slurm/mokg_gpu.sbatch bash scripts/backbone_comparison/smoke_test.sh
```

Lo script esegue quattro operazioni:

1. verifica che gli split congelati nello Step 1 siano intatti (`freeze_splits.py`);
2. crea una configurazione di smoke per ciascun backbone, **identica** al suo config congelato tranne `num_epochs: 2` e il nome dell'esperimento (`ticket01_smoke`), così i run di prova non si mescolano con quelli veri;
3. lancia, attraverso la pipeline normale (`train_and_eval.sh` → selezione delle feature → template del grafo → `train.py`), un run per ciascuno dei **sei modelli** (`hetero_sage`, `homo_sage`, `rgcn`, `homo_rgcn`, `hgt`, `homo_hgt`) a **700 geni**, sullo split 43 con seed del modello 2025;
4. chiama [`scripts/backbone_comparison/count_params.py`](../../scripts/backbone_comparison/count_params.py), che controlla i criteri di superamento e conta i parametri dei run a 700 geni.

**Criteri di superamento dello smoke test**, controllati da `count_params.py` per ogni run:

- ci sono tutti i file che un run scrive (`model_best.pt`, `config.json`, `history.csv`, `metrics.json`, `graph_info.json`, `confusion_matrix.csv`);
- sono state eseguite 2 epoche su 2;
- loss e metriche sono numeri finiti.

La macro-F1 di questi run **non ha significato** e non va riportata.

**Conteggio dei parametri.** Il numero di parametri non dipende dall'addestramento: cambiano i loro valori, non quanti sono. Per questo viene letto **in modo esatto** dal checkpoint di ogni run (`model_best.pt`) e diviso in encoder, backbone e classificatore. La colonna "Pesi per relazione" riporta quanti insiemi di pesi di relazione ha il primo strato: 12 per i backbone e 1 per le varianti. La tabella finisce in `docs/ticket01/step2_param_counts.md`.

**Valori attesi.** Sono stati calcolati da `count_params.py` su checkpoint di prova, costruiti con i config reali dei tre backbone su un grafo con lo stesso schema (12 tipi di arco) e con le stesse dimensioni delle feature di quello reale: 2 per geni e TF, 1 per i miRNA. Per la coppia SAGE coincidono esattamente con quelli misurati sul server il 15/12, e lo smoke test del 20/12 li ha confermati per tutti e sei i modelli.

| Modello | Pesi per relazione | Encoder | Backbone | Classificatore | Totale |
|---|---|---|---|---|---|
| `hetero_sage` | 12 | 2.816 | 4.727.808 | 269.339 | 4.999.963 |
| `homo_sage` | 1 | 2.816 | 393.984 | 269.339 | 666.139 |
| `rgcn` | 12 | 704 | 106.624 | 18.203 | 125.531 |
| `homo_rgcn` | 1 | 704 | 16.512 | 18.203 | 35.419 |
| `hgt` | 12 | 2.816 | 1.775.718 | 269.339 | 2.047.873 |
| `homo_hgt` | 1 | 2.816 | 279.561 | 269.339 | 551.716 |

I rapporti fra backbone e variante sono **12,0×** per SAGE, **6,5×** per RGCN e **6,4×** per HGT sul solo backbone, e rispettivamente 7,51×, 3,54× e 3,71× sul modello intero. Per RGCN e HGT il rapporto sul backbone è minore di 12 perché parte dei loro parametri non dipende dalle relazioni: il termine del nodo stesso $W_0$ in RGCN, le proiezioni per tipo di nodo in HGT. I numeri di RGCN sono più piccoli perché il suo config usa una dimensione nascosta di 64 invece di 256.

## Risultati sul server

### Smoke test delle sei configurazioni (700 geni)

Lo smoke test è stato eseguito il 20/12/2026 sul cluster iknos come job Slurm **15061**, con le stesse risorse del primo smoke test (1 GPU, 4 core, 24 GB, limite di 2 ore):

```bash
sbatch --time=02:00:00 ~/mokg_slurm/mokg_gpu.sbatch bash scripts/backbone_comparison/smoke_test.sh
```

Il job è terminato con stato **`COMPLETED`** (`ExitCode 0:0`) in **7 min 35 s**. Le tabelle seguenti sono quelle stampate da `count_params.py` e salvate in `docs/ticket01/step2_param_counts.md`.

#### Smoke test

| Modello | Geni | Split | Epoche (eseguite/attese) | s/epoca | Tipi di arco | Esito |
|---|---|---|---|---|---|---|
| hetero_sage | 700 | 43 | 2/2 | 27,2 / 27,0 | 12 | PASS |
| homo_sage | 700 | 43 | 2/2 | 16,0 / 15,8 | 12 | PASS |
| rgcn | 700 | 43 | 2/2 | 7,1 / 6,9 | 12 | PASS |
| homo_rgcn | 700 | 43 | 2/2 | 6,8 / 6,7 | 12 | PASS |
| hgt | 700 | 43 | 2/2 | 23,1 / 23,0 | 12 | PASS |
| homo_hgt | 700 | 43 | 2/2 | 22,9 / 22,8 | 12 | PASS |

**Esito:** `OVERALL smoke test: PASS (6 run)`. Tutti e sei i run hanno attraversato l'intera pipeline: template del grafo `g700_tf200_mi100_go3`, dataset con 5613 / 1871 / 1871 pazienti e 27 classi, addestramento su GPU, valutazione e salvataggio dei risultati. Le macro-F1 ottenute con 2 epoche non hanno significato e non vengono riportate.

#### Numero di parametri (dal checkpoint)

| Modello | Pesi per relazione (strato 1) | Encoder | Backbone | Classificatore | Totale |
|---|---|---|---|---|---|
| hetero_sage | 12 | 2.816 | 4.727.808 | 269.339 | 4.999.963 |
| homo_sage | 1 | 2.816 | 393.984 | 269.339 | 666.139 |
| rgcn | 12 | 704 | 106.624 | 18.203 | 125.531 |
| homo_rgcn | 1 | 704 | 16.512 | 18.203 | 35.419 |
| hgt | 12 | 2.816 | 1.775.718 | 269.339 | 2.047.873 |
| homo_hgt | 1 | 2.816 | 279.561 | 269.339 | 551.716 |

**Rapporti backbone / variante omogenea:**

| Coppia | Solo backbone | Modello intero |
|---|---|---|
| hetero_sage / homo_sage | 12,0× | 7,51× |
| rgcn / homo_rgcn | 6,5× | 3,54× |
| hgt / homo_hgt | 6,4× | 3,71× |

#### Lettura dei risultati

- **I conteggi coincidono esattamente con i valori attesi** per tutti e sei i modelli. Il grafo reale ha 12 tipi di arco, e ogni variante ha un solo insieme di pesi di relazione per strato, contro i 12 del suo backbone.
- **Encoder e classificatore sono identici all'interno di ogni coppia**, quindi tutta la differenza di capacità fra backbone e variante sta nel message passing. Fra coppie diverse invece cambiano, perché i config dei backbone hanno dimensioni nascoste diverse (64 per RGCN, 256 per SAGE e HGT).
- **Tempi per epoca a 700 geni:** circa 27 s per HeteroSAGE e 16 s per `homo_sage`, 7 s per entrambi i modelli RGCN, 23 s per entrambi i modelli HGT. Per RGCN e HGT la variante omogenea non è più veloce, a differenza di SAGE. In RGCN e HGT il costo è dominato dal calcolo su ogni arco, che resta lo stesso; in HeteroSAGE invece pesano le 12 convoluzioni separate per strato.
- **Stima per lo Step 3.** Un run che arrivasse a tutte le 300 epoche richiederebbe circa 2 h 15 min per HeteroSAGE, 1 h 55 min per i due HGT, 1 h 20 min per `homo_sage` e 35 min per i due RGCN, più i tempi di caricamento. Sono tutti sotto le 3 ore richieste per task nel job array, che l'early stopping accorcerà ulteriormente. I run di prova dello Step 3 daranno le durate reali.

#### Conclusione

Le tre varianti omogenee funzionano sull'intera pipeline reale e sono pronte per lo Step 3. Ciascuna ha un solo insieme di pesi di relazione per strato, e da 6,4 a 12 volte meno parametri del suo backbone nel message passing. Questa differenza di capacità andrà tenuta presente nell'interpretazione dei risultati, come discusso nei limiti.

### Primo smoke test (15/12/2026, coppia SAGE a 20 e 700 geni)

Questo primo smoke test riguardava solo la coppia HeteroSAGE / `homo_sage`, eseguita sia a 20 sia a 700 geni. I suoi run a 700 geni coprono già il caso richiesto dal ticket per questa coppia. Lo smoke test delle sei configurazioni li ripete comunque, così i tempi di tutti i modelli sono misurati nelle stesse condizioni.

Lo smoke test è stato eseguito il 15/12/2026 sul cluster iknos come job Slurm **14164**, con 1 GPU, 4 core, 24 GB e un limite di 2 ore:

```bash
sbatch --time=02:00:00 ~/mokg_slurm/mokg_gpu.sbatch bash scripts/backbone_comparison/smoke_test.sh
```

Il job è terminato con stato **`COMPLETED`** (`ExitCode 0:0`) in **6 min 41 s**. La colonna `MaxRSS` di `sacct` è risultata vuota, perché il cluster non registra il consumo di memoria. La memoria richiesta è comunque bastata, visto che il job è terminato senza errori. Le tabelle seguenti sono quelle stampate da `count_params.py` e salvate in `docs/ticket01/step2_param_counts.md`.

#### Smoke test

| Backbone | Geni | Split | Epoche (eseguite/attese) | s/epoca | Tipi di arco | Esito |
|---|---|---|---|---|---|---|
| hetero_sage | 20 | 43 | 2/2 | 11,3 / 10,9 | 12 | PASS |
| homo_sage | 20 | 43 | 2/2 | 5,0 / 4,8 | 12 | PASS |
| hetero_sage | 700 | 43 | 2/2 | 27,6 / 27,3 | 12 | PASS |
| homo_sage | 700 | 43 | 2/2 | 16,3 / 15,9 | 12 | PASS |

**Esito:** `OVERALL smoke test: PASS (4 run)`. Tutti e quattro i run hanno attraversato l'intera pipeline: feature selection, template del grafo (`g700_tf200_mi100_go3` a 700 geni), dataset con 5613 / 1871 / 1871 pazienti e 27 classi, addestramento su GPU, valutazione e salvataggio dei risultati. Le macro-F1 ottenute con 2 epoche non hanno significato e non vengono riportate.

#### Numero di parametri (dal checkpoint)

| Geni | Backbone | SAGEConv | Encoder | Backbone | Classificatore | Totale |
|---|---|---|---|---|---|---|
| 20 | hetero_sage | 36 | 2.816 | 4.727.808 | 269.339 | 4.999.963 |
| 20 | homo_sage | 3 | 2.816 | 393.984 | 269.339 | 666.139 |
| 700 | hetero_sage | 36 | 2.816 | 4.727.808 | 269.339 | 4.999.963 |
| 700 | homo_sage | 3 | 2.816 | 393.984 | 269.339 | 666.139 |

**Rapporti hetero/omogeneo**, uguali a 20 e a 700 geni: **12,0×** sul backbone e **7,51×** sul modello intero.

#### Lettura dei risultati

- **Il grafo reale ha 12 tipi di arco a entrambi i livelli**, come lo schema del codice. I parametri del backbone coincidono quindi esattamente con i valori attesi (4.727.808 contro 393.984).
- **Encoder e classificatore sono identici nelle due versioni** e non cambiano fra 20 e 700 geni. I loro parametri dipendono dalla dimensione delle feature di ciascun nodo (2 per geni e TF, 1 per i miRNA) e dalla dimensione del readout, non dal numero di nodi. Tutta la differenza di capacità fra le due versioni sta nel backbone.
- **Tempi per epoca a 700 geni:** 27,5 s per HeteroSAGE, in linea con la stima del ticket (20-30 s), e circa 16 s per la variante omogenea. Per lo Step 3 vale questo tetto: un run di HeteroSAGE a 700 geni che arrivasse a tutte le 300 epoche durerebbe circa 2 h 20 min, prima dei tempi di caricamento. L'early stopping lo ridurrà, ma i limiti di tempo dei job dovranno tenerne conto.

## Prossimo passo

Step 3, solo a 700 geni: un run di prova per ciascuno dei sei modelli KG per stimare i tempi, poi i 60 run del regime KG (tre backbone e le loro tre varianti omogenee, sugli split 43-52), seguiti dai 10 run di SH-kg.

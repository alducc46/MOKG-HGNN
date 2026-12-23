# TICKET_01 – Step 3: esecuzione della griglia di confronto

**Data:** 17/12/2026, aggiornato il 20/12 (varianti omogenee per tutti i backbone), il 21/12 (solo 700 geni) e il 22/12/2026 (reti omogenee native, griglia a 90 run) · **Stato:** run di prova dei primi 6 modelli e di SH-kg completati; prima griglia (6 modelli + SH-kg) lanciata il 22/12; modelli nativi `homo_gcn` e `homo_gt` da aggiungere

## Obiettivo

Lo Step 3 è la **fase di misura**. Si eseguono gli addestramenti completi su cui si baserà l'analisi statistica dello Step 4:

- **80 run del regime KG**, a **700 geni** sugli split 43-52:
  - i tre backbone eterogenei: HeteroSAGE, RGCN e HGT;
  - le tre **reti omogenee native** da cui derivano: GraphSAGE (`homo_sage`), GCN (`homo_gcn`) e Graph Transformer (`homo_gt`);
  - le due **varianti omogenee derivate**: `homo_rgcn` e `homo_hgt` (Step 2);
- **10 run di SH-kg**: l'MLP solo sulle feature, senza grafo, a 700 geni sugli stessi split.

**Reti omogenee native (revisione del 22/12/2026).** Su indicazione di Giovanni, il riferimento principale per la domanda "l'eterogeneità paga?" è la rete omogenea **nativa** da cui deriva ogni backbone. `homo_sage` è insieme la rete nativa di HeteroSAGE e la sua variante derivata. Le varianti derivate `homo_rgcn` e `homo_hgt` restano nella griglia come controllo di coerenza. A griglia finita si sceglierà insieme a Giovanni quali tenere nella tesi.

**Un solo livello di geni.** La riformulazione del ticket prevedeva due livelli, 700 e 20 geni. Su decisione di Giovanni, gli addestramenti dello Step 3 si eseguono **solo a 700 geni**, come lo smoke test dello Step 2. Il livello a 20 geni, con cui si voleva verificare se il backbone conta di più quando le feature sono povere, è quindi fuori da questa griglia.

Prima del lancio completo si esegue un **run di prova per ogni modello a 700 geni**, per misurare i tempi reali.

## La griglia

| Modello | Geni | Split | Run | Config (congelato, Step 1) |
|---|---|---|---|---|
| Gruppo | Modello | Run | Config (congelato, Step 1) |
|---|---|---|---|
| Eterogenei | `hetero_sage` | 10 | `configs/config_kg_hgnn_sage.yml` |
| | `rgcn` | 10 | `configs/config_kg_hgnn_rgcn.yml` |
| | `hgt` | 10 | `configs/config_kg_hgnn_hgt.yml` |
| Omogenei nativi | `homo_sage` (GraphSAGE) | 10 | `configs/config_kg_hgnn_sage.yml` |
| | `homo_gcn` (GCN) | 10 | `configs/config_kg_hgnn_rgcn.yml` |
| | `homo_gt` (Graph Transformer) | 10 | `configs/config_kg_hgnn_hgt.yml` |
| Varianti derivate | `homo_rgcn` | 10 | `configs/config_kg_hgnn_rgcn.yml` |
| | `homo_hgt` | 10 | `configs/config_kg_hgnn_hgt.yml` |
| Senza grafo | `sh_kg` (MLP solo feature) | 10 | quello del run `hetero_sage` della stessa cella |
| **Totale** | | **90** | |

Tutti i run sono a 700 geni sugli split 43-52. Ogni modello omogeneo usa il config congelato del backbone di riferimento.

Ogni combinazione (modello, livello, split) è una **cella** e corrisponde a un run. Lo split fissa i pazienti di training, validation e test, cioè quelli congelati nello Step 1 e verificati con il manifest prima di ogni cella. Per ogni split, il pannello di geni e il grafo vengono ricostruiti usando solo i pazienti di training.

Tutti i run hanno in comune:
- **seed del modello 2025**, il default di `train_and_eval.sh`;
- **300 epoche al massimo, con early stopping a pazienza 50** sulla macro-F1 di validation, secondo i config.

## Il codice

Tutti gli script sono in `scripts/backbone_comparison/`:

| Script | Che cosa fa |
|---|---|
| [`run_cell.sh`](../../scripts/backbone_comparison/run_cell.sh) | Esegue **una cella**: `bash run_cell.sh MODELLO LIVELLO SPLIT`. Per i modelli KG chiama `train_and_eval.sh` con il config congelato del backbone, cambiando solo il nome dell'esperimento (`ticket01_kg`): così i run del ticket finiscono in cartelle proprie, `results/ticket01_kg_<modello>/`, e non si mescolano con quelli del paper. Per `sh_kg` chiama `run_sh_kg.py`. Accetta solo gli split 43-52. |
| [`run_sh_kg.py`](../../scripts/backbone_comparison/run_sh_kg.py) | Esegue un run di SH-kg **appaiato** al run `hetero_sage` della stessa cella (dettagli più avanti). |
| [`grid_status.py`](../../scripts/backbone_comparison/grid_status.py) | Mostra l'avanzamento della griglia: celle completate, epoche effettive, secondi per epoca, minuti di addestramento, run interrotti. **Non mostra le metriche di test**, che si leggono una sola volta, nello Step 4. |

Fuori dalla repo, in `~/mokg_slurm/`, c'è il job Slurm `ticket01_grid.sbatch`: un **job array** in cui ogni task esegue una cella con `run_cell.sh`. La repo resta così indipendente dal cluster. I numeri dei task corrispondono alle celle in questo modo:

| Task | Celle |
|---|---|
| 0-59 | `hetero_sage`, `homo_sage`, `rgcn`, `homo_rgcn`, `hgt`, `homo_hgt` × 10 split; **0-5** = split 43, run di prova |
| 60-69 | SH-kg (60 = split 43, run di prova; 69 = split 52) |
| 70-89 | `homo_gcn`, `homo_gt` × 10 split; **70-71** = split 43, run di prova |

I task 0-69 hanno lo stesso significato della prima versione del job: i due modelli nativi aggiunti il 22/12 occupano i task 70-89 in coda, così i run già lanciati restano validi.

**Ripresa automatica.** `run_cell.sh` usa l'opzione `--resume` di `train_and_eval.sh`, e `run_sh_kg.py` fa lo stesso controllo. Una cella già completata con lo stesso config viene saltata, e un task interrotto e rimesso in coda da Slurm rifà solo il run che mancava.

**I run di prova contano nella griglia.** Hanno esattamente la configurazione dei run definitivi, quindi le celle di prova (task 0-5, 60, 70-71) restano valide e non vengono ripetute.

## SH-kg: appaiamento per costruzione

SH-kg è il braccio `sh_kg` dello studio fattoriale (`scripts/four_arms/`): il ramo shallow di MOGNN-TF da solo (`HeteroShallowOnly` in `scripts/four_arms/models.py`), addestrato dal **runner originale di MOKG-HGNN** con la classe del modello sostituita per la durata del run. `run_sh_kg.py` usa **lo stesso modello e lo stesso runner**, con una differenza voluta.

Gli script di `four_arms` costruiscono pannelli e grafi con un proprio percorso, pensato per gli split 42-46. Usarli avrebbe richiesto di verificare a posteriori che i pannelli coincidessero con quelli di `train_and_eval.sh`. `run_sh_kg.py` prende invece **tutto dal run `hetero_sage` della stessa cella**: split, template del grafo, file dei nodi (cioè il pannello) e ricetta. Cambiano solo il nome dell'esperimento (`ticket01_shkg`) e un'etichetta registrata (`model.arm: sh_kg`). Il pannello è quindi **identico per costruzione**.

Alla fine di ogni run, `run_sh_kg.py` scrive nella cartella del run il file `panel_check.json`, che confronta con il run `hetero_sage` appaiato:
- la cartella dello split;
- il template del grafo;
- l'impronta SHA-256 di ogni file del pannello;
- tutto il config, esclusi nome ed etichetta.

L'esito è `PAIRED` solo se tutto coincide.

**Ricetta.** Il config del run `hetero_sage` è `configs/config_kg_hgnn_sage.yml`, che è identico a `configs/best_model_config.yml` (la ricetta di SH-kg in `four_arms`), a parte il nome dell'esperimento e la riga `num_workers: 0`, che è già il valore di default. La ricetta di SH-kg è quindi quella dello studio fattoriale.

Di conseguenza, una cella SH-kg si può eseguire solo **dopo** la cella `hetero_sage` corrispondente. In caso contrario lo script si ferma con un messaggio esplicito.

## Confronti previsti (fissati prima di vedere i risultati)

Come chiesto da Giovanni, l'elenco dei confronti è scritto **prima** di guardare le metriche di test: durante lo Step 3 `grid_status.py` mostra solo epoche e tempi. Tutti i confronti usano la **macro-F1 di test**, appaiata per split (10 differenze per coppia). Per ogni confronto si applicano il Wilcoxon appaiato, la correzione di Holm **all'interno della sua famiglia** con α = 0,05, e le etichette fissate dal ticket il 12/11/2026 (§5.1):

- **materiale**: differenza media in valore assoluto ≥ 0,02, stesso segno in almeno 8 split su 10 e Wilcoxon significativo dopo Holm;
- **parità**: differenza media in valore assoluto < 0,01;
- **non conclusivo**: tutti gli altri casi.

| Famiglia | Domanda | Confronti (A − B) | Holm su |
|---|---|---|---|
| **F1. Backbone** | I tre backbone differiscono? | Friedman su `hetero_sage`, `rgcn`, `hgt`; poi `hetero_sage − rgcn`, `hetero_sage − hgt`, `rgcn − hgt` | 3 confronti |
| **F2. Eterogeneità** (principale) | La tipizzazione paga rispetto alla rete omogenea nativa? | `hetero_sage − homo_sage`, `rgcn − homo_gcn`, `hgt − homo_gt` | 3 confronti |
| **F3. Coerenza** | E rispetto alla variante derivata, che toglie solo i tipi? | `rgcn − homo_rgcn`, `hgt − homo_hgt` | 2 confronti |
| **F4. Grafo contro feature** | Quanto aggiunge il grafo alle sole feature? | `hetero_sage − sh_kg`, `rgcn − sh_kg`, `hgt − sh_kg` | 3 confronti |

**Analisi descrittive**, riportate senza etichetta:
- Friedman su tutti gli 8 modelli KG, per avere un quadro d'insieme;
- `homo_rgcn − homo_sage`: sono **lo stesso operatore** (si veda il report dello Step 2), quindi la loro differenza misura solo l'effetto dei due config, RGCN e SAGE;
- accuracy, weighted-F1, numero di parametri, tempo per epoca ed epoche effettive per ogni modello, come chiesto dal §6.1 del ticket.

**Come leggere F2 rispetto a F3.** In F3 la coppia differisce **solo** per la tipizzazione degli archi. In F2, per RGCN e HGT, la rete nativa ha anche un **operatore diverso**: GCN usa la normalizzazione simmetrica con self-loop invece del termine del nodo e della media per relazione di RGCN; `TransformerConv` non ha le proiezioni per tipo di nodo né i pesi per relazione di HGT. Una differenza in F2 può quindi dipendere sia dai tipi sia dall'operatore. Il confronto con F3 aiuta a separare i due effetti. Per SAGE le due famiglie coincidono, perché la rete nativa e la variante derivata sono lo stesso modello (`homo_sage`).

## Procedura sul cluster

Tutti i comandi vanno lanciati dalla radice della repo (`~/Projects/MOKG-HGNN`).

**Prima griglia (6 modelli + SH-kg)**, già eseguita o lanciata:

```bash
mkdir -p logs/slurm
sbatch --array=0-5%3 ~/mokg_slurm/ticket01_grid.sbatch                                      # run di prova
sbatch --array=60 --time=00:30:00 --dependency=afterok:<JOBID>_0 ~/mokg_slurm/ticket01_grid.sbatch
sbatch --array=6-59%3 --time=02:00:00 ~/mokg_slurm/ticket01_grid.sbatch                     # griglia
sbatch --array=61-69%3 --time=00:30:00 --dependency=afterany:<JOBID> ~/mokg_slurm/ticket01_grid.sbatch
```

**Reti omogenee native (`homo_gcn`, `homo_gt`)**, da lanciare a prima griglia finita, dopo smoke test e commit dei due modelli:

```bash
sbatch --array=70-71 ~/mokg_slurm/ticket01_grid.sbatch                                      # run di prova
conda run -n gnn python scripts/backbone_comparison/grid_status.py --cells                  # tempi
sbatch --array=72-89%3 --time=02:00:00 ~/mokg_slurm/ticket01_grid.sbatch                    # resto
```

Il `--time` di 2 ore viene dai run di prova dei primi 6 modelli (sezione "Risultati sul server"). Per `homo_gcn` e `homo_gt` va confermato con i loro run di prova.

**Controllo finale.** `grid_status.py` deve riportare `90/90 cells done`. Inoltre ogni run SH-kg deve avere `"paired": true` nel suo `panel_check.json`.

## Verifica del codice (test su dati sintetici)

Il codice è stato provato su una copia della repo con un grafo sintetico che ha lo stesso schema di quello reale (6 tipi di nodo, 12 tipi di arco), con torch 2.7.0 e PyG 2.7.0:

| Controllo | Esito |
|---|---|
| La corrispondenza fra task e celle copre le 90 celle, ciascuna una sola volta; i task 0-69 hanno lo stesso significato della prima versione | OK |
| `run_cell.sh` (in modalità di prova, `DRY_RUN=1`) genera il config derivato, con solo `experiment_name` cambiato, e il comando `train_and_eval.sh` atteso; ogni modello omogeneo, nativo o derivato, usa il config del suo backbone | OK |
| `run_cell.sh` rifiuta uno split fuori da 43-52 (es. 42) | OK |
| `run_sh_kg.py` trova il run `hetero_sage` appaiato e si ferma con un messaggio chiaro se manca | OK |
| `run_sh_kg.py` costruisce `HeteroShallowOnly` con gli stessi argomenti del runner reale, che produce i logit (3 × 27) su un batch | OK |
| `panel_check.json` risulta `PAIRED` (stesso split, template, file del pannello e ricetta) | OK |
| Un secondo lancio riconosce il run già fatto e lo salta; la classe originale del modello viene ripristinata | OK |
| `grid_status.py` riporta celle completate, tempi e run interrotti, senza metriche di test | OK |

Restano da provare sul cluster l'addestramento completo, la costruzione dei grafi per gli split 44-52 e il comportamento dei job array su Slurm.

## Risultati sul server

### Run di prova dei primi 6 modelli e di SH-kg (21/12/2026)

Job 15491 (task 0-5) e 15499 (task 60), split 43, 700 geni: tutti e 7 i task `COMPLETED` con `ExitCode 0:0`.

| Modello | Epoche effettive (su 300) | s/epoca | Addestramento | Durata del task |
|---|---|---|---|---|
| hetero_sage | 82 | 28,2 | 39 min | 39 min 33 s |
| homo_sage | 81 | 22,7 | 31 min | 34 min 57 s |
| rgcn | 82 | 13,0 | 18 min | 19 min 00 s |
| homo_rgcn | 86 | 7,2 | 10 min | 11 min 05 s |
| hgt | 82 | 23,6 | 32 min | 32 min 58 s |
| homo_hgt | 96 | 25,4 | 41 min | 42 min 01 s |
| sh_kg | 66 | 5,7 | 6 min | 6 min 56 s |

- L'early stopping è intervenuto fra l'epoca 66 e la 96: con pazienza 50, la migliore validation è stata raggiunta fra l'epoca 16 e la 46.
- Il run più lungo è durato 42 minuti. Per la griglia completa è stato scelto `--time=02:00:00`, quasi tre volte il massimo osservato.
- SH-kg: `panel check: PAIRED`.
- I tempi per epoca sono in parte più alti di quelli dello smoke test, perché i task sono finiti su nodi con GPU diverse.
- Le cartelle dei run di `homo_sage`, `rgcn` e `homo_hgt` hanno nel nome un orario anticipato di un'ora: probabilmente quei nodi hanno l'orologio in UTC. Sui risultati non ha effetto.

### Reti omogenee native e griglia completa

*Da compilare: run di prova di `homo_gcn` e `homo_gt` (task 70-71), avanzamento finale (`grid_status.py`), esito dei `panel_check.json`.*

## Prossimo passo

Step 4: aggregazione e test statistici secondo i confronti fissati sopra (famiglie F1-F4 e analisi descrittive), con la tabella modello × split della macro-F1 di test. A griglia finita, tabelle e grafici si discutono con Giovanni per scegliere quali varianti tenere nella tesi.

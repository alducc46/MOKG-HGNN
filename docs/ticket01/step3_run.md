# TICKET_01 – Step 3: esecuzione della griglia di confronto

**Data:** 17/12/2026, aggiornato il 20/12/2026 (varianti omogenee per tutti i backbone) e il 21/12/2026 (solo 700 geni) · **Stato:** codice pronto e testato su dati sintetici; run di prova e griglia completa da eseguire sul cluster

## Obiettivo

Lo Step 3 è la **fase di misura**. Si eseguono gli addestramenti completi su cui si baserà l'analisi statistica dello Step 4:

- **60 run del regime KG**: HeteroSAGE, RGCN e HGT, più le loro varianti omogenee `homo_sage`, `homo_rgcn` e `homo_hgt` (Step 2), a **700 geni**, sugli split 43-52;
- **10 run di SH-kg**: l'MLP solo sulle feature, senza grafo, a 700 geni sugli stessi split.

**Un solo livello di geni.** La riformulazione del ticket prevedeva due livelli, 700 e 20 geni. Su decisione di Giovanni, gli addestramenti dello Step 3 si eseguono **solo a 700 geni**, come lo smoke test dello Step 2. Il livello a 20 geni, con cui si voleva verificare se il backbone conta di più quando le feature sono povere, è quindi fuori da questa griglia.

Prima del lancio completo si esegue un **run di prova per ogni modello a 700 geni**, per misurare i tempi reali.

## La griglia

| Modello | Geni | Split | Run | Config (congelato, Step 1) |
|---|---|---|---|---|
| `hetero_sage` | 700 | 43-52 | 10 | `configs/config_kg_hgnn_sage.yml` |
| `homo_sage` (controllo, Step 2) | 700 | 43-52 | 10 | `configs/config_kg_hgnn_sage.yml` |
| `rgcn` | 700 | 43-52 | 10 | `configs/config_kg_hgnn_rgcn.yml` |
| `homo_rgcn` (controllo, Step 2) | 700 | 43-52 | 10 | `configs/config_kg_hgnn_rgcn.yml` |
| `hgt` | 700 | 43-52 | 10 | `configs/config_kg_hgnn_hgt.yml` |
| `homo_hgt` (controllo, Step 2) | 700 | 43-52 | 10 | `configs/config_kg_hgnn_hgt.yml` |
| `sh_kg` (MLP solo feature) | 700 | 43-52 | 10 | quello del run `hetero_sage` della stessa cella |
| **Totale** | | | **70** | |

Ogni variante omogenea usa il config congelato del backbone che controlla, così la coppia differisce solo nella tipizzazione degli archi.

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
| 0-5 | i 6 modelli KG sullo split 43: **i run di prova** |
| 0-59 | tutte le celle KG (6 modelli × 10 split) |
| 60-69 | SH-kg (60 = split 43; 69 = split 52) |

**Ripresa automatica.** `run_cell.sh` usa l'opzione `--resume` di `train_and_eval.sh`, e `run_sh_kg.py` fa lo stesso controllo. Una cella già completata con lo stesso config viene saltata, e un task interrotto e rimesso in coda da Slurm rifà solo il run che mancava.

**I run di prova contano nella griglia.** Hanno esattamente la configurazione dei run definitivi, quindi le celle 0-5 restano valide e non vengono ripetute.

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

## Procedura sul cluster

Tutti i comandi vanno lanciati dalla radice della repo (`~/Projects/MOKG-HGNN`).

**1. Run di prova** (6 task, uno per modello, 700 geni, split 43):

```bash
mkdir -p logs/slurm
sbatch --array=0-5%3 ~/mokg_slurm/ticket01_grid.sbatch
```

**2. Prova di SH-kg**, accodata subito ma in partenza solo dopo il task 0 (`hetero_sage`):

```bash
sbatch --array=60 --time=00:30:00 --dependency=afterok:<JOBID>_0 ~/mokg_slurm/ticket01_grid.sbatch
```

**3. Lettura dei tempi:**

```bash
conda run -n gnn python scripts/backbone_comparison/grid_status.py --cells
sacct -j <JOBID> --format=JobID,Elapsed,State
```

Questi dati servono a fissare il `--time` della griglia completa. Il default del job è 3 ore. Dallo smoke test, a 700 geni HeteroSAGE impiega 27,5 s per epoca: con tutte le 300 epoche servirebbero circa 2 h 20 min. Gli altri tempi si misurano qui (lo smoke test dello Step 2 ne dà già una prima stima per epoca). Se un run di prova finisse in `TIMEOUT`, andrà chiesto a Giovanni qual è il tempo massimo consentito nella coda `low`.

**4. Griglia completa**, al massimo 3 task alla volta come negli script di Giovanni:

```bash
sbatch --array=6-59%3 --time=<dai run di prova> ~/mokg_slurm/ticket01_grid.sbatch
```

Quando le celle `hetero_sage` sono complete, si lancia SH-kg:

```bash
sbatch --array=61-69%3 --time=00:30:00 ~/mokg_slurm/ticket01_grid.sbatch
```

**5. Controllo finale.** `grid_status.py` deve riportare `70/70 cells done`. Inoltre ogni run SH-kg deve avere `"paired": true` nel suo `panel_check.json`.

## Verifica del codice (test su dati sintetici)

Il codice è stato provato su una copia della repo con un grafo sintetico che ha lo stesso schema di quello reale (6 tipi di nodo, 12 tipi di arco), con torch 2.7.0 e PyG 2.7.0:

| Controllo | Esito |
|---|---|
| La corrispondenza fra task e celle copre le 70 celle, ciascuna una sola volta, e i task 0-5 sono i run di prova | OK |
| `run_cell.sh` (in modalità di prova, `DRY_RUN=1`) genera il config derivato, con solo `experiment_name` cambiato, e il comando `train_and_eval.sh` atteso; ogni variante omogenea usa il config del suo backbone | OK |
| `run_cell.sh` rifiuta uno split fuori da 43-52 (es. 42) | OK |
| `run_sh_kg.py` trova il run `hetero_sage` appaiato e si ferma con un messaggio chiaro se manca | OK |
| `run_sh_kg.py` costruisce `HeteroShallowOnly` con gli stessi argomenti del runner reale, che produce i logit (3 × 27) su un batch | OK |
| `panel_check.json` risulta `PAIRED` (stesso split, template, file del pannello e ricetta) | OK |
| Un secondo lancio riconosce il run già fatto e lo salta; la classe originale del modello viene ripristinata | OK |
| `grid_status.py` riporta celle completate, tempi e run interrotti, senza metriche di test | OK |

Restano da provare sul cluster l'addestramento completo, la costruzione dei grafi per gli split 44-52 e il comportamento dei job array su Slurm.

## Risultati sul server

*Da compilare: tempi dei run di prova (epoche effettive, s/epoca, durata per backbone), `--time` scelto per la griglia, avanzamento finale (`grid_status.py`), esito dei `panel_check.json`.*

## Prossimo passo

Step 4: aggregazione e test statistici. Si costruisce la tabella modello × split (700 geni) della macro-F1 di test, poi si applicano Friedman, Wilcoxon con correzione di Holm e le etichette materiale / parità / non conclusivo. I contrasti dell'eterogeneità diventano tre, uno per backbone: ogni backbone contro la sua variante omogenea.

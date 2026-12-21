## Smoke test

| Backbone | Geni | Split | Epoche (eseguite/attese) | s/epoca | Relazioni | Esito | Run |
|---|---|---|---|---|---|---|---|
| hetero_sage | 700 | 43 | 2/2 | 27.2/27.0 | 12 | PASS | `results/ticket01_smoke_hetero_sage/20261220_190055` |
| homo_sage | 700 | 43 | 2/2 | 16.0/15.8 | 12 | PASS | `results/ticket01_smoke_homo_sage/20261220_190239` |
| rgcn | 700 | 43 | 2/2 | 7.1/6.9 | 12 | PASS | `results/ticket01_smoke_rgcn/20261220_190350` |
| homo_rgcn | 700 | 43 | 2/2 | 6.8/6.7 | 12 | PASS | `results/ticket01_smoke_homo_rgcn/20261220_190439` |
| hgt | 700 | 43 | 2/2 | 23.1/23.0 | 12 | PASS | `results/ticket01_smoke_hgt/20261220_190530` |
| homo_hgt | 700 | 43 | 2/2 | 22.9/22.8 | 12 | PASS | `results/ticket01_smoke_homo_hgt/20261220_190656` |

## Numero di parametri (dal checkpoint)

| Geni | Modello | Pesi per relazione (strato 1) | Encoder | Backbone | Classificatore | Totale |
|---|---|---|---|---|---|---|
| 700 | hetero_sage | 12 | 2,816 | 4,727,808 | 269,339 | 4,999,963 |
| 700 | homo_sage | 1 | 2,816 | 393,984 | 269,339 | 666,139 |
| 700 | rgcn | 12 | 704 | 106,624 | 18,203 | 125,531 |
| 700 | homo_rgcn | 1 | 704 | 16,512 | 18,203 | 35,419 |
| 700 | hgt | 12 | 2,816 | 1,775,718 | 269,339 | 2,047,873 |
| 700 | homo_hgt | 1 | 2,816 | 279,561 | 269,339 | 551,716 |

Rapporti:

- 700 geni, hetero_sage / homo_sage: backbone 12.0x; modello intero 7.51x
- 700 geni, rgcn / homo_rgcn: backbone 6.5x; modello intero 3.54x
- 700 geni, hgt / homo_hgt: backbone 6.4x; modello intero 3.71x
